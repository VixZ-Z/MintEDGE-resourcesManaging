"""Plot MintEDGE simulation CSVs.

One CSV produces a time-series figure. Two or more CSVs also produce a bar
chart comparing rejection rate, deadline-miss rate, mean delay, and energy.

Examples
--------
python plot_results.py results.csv
python plot_results.py greedy.csv ours.csv --labels greedy ours
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

POWER_COLUMNS = ("dynamic_W_servers", "idle_W_servers", "W_links")
ROLLING_SECONDS = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot MintEDGE result CSVs into PNG figures."
    )
    parser.add_argument("csvs", nargs="+", type=Path, help="Result CSV files")
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Legend name for each CSV, in the same order. Defaults to the file name.",
    )
    parser.add_argument(
        "--service",
        default="connected_vehicles",
        help="Service used for rejection, deadline, and delay metrics.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("plots"),
        help="Directory where the figures are written.",
    )
    args = parser.parse_args()
    if args.labels is not None and len(args.labels) != len(args.csvs):
        parser.error("pass one --labels name per CSV")
    return args


def load_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise SystemExit(f"No rows in {path}")
    for column in frame.columns:
        if column != "time":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def columns_for(frame: pd.DataFrame, prefix: str, service: str) -> dict[str, str]:
    """Map a base-station name to the column that records `prefix` for `service`."""
    suffix = f"_{service}"
    found: dict[str, str] = {}
    for column in frame.columns:
        if column.startswith(prefix) and column.endswith(suffix):
            base_station = column[len(prefix) : -len(suffix)]
            if base_station:
                found[base_station] = column
    return found


def per_second(frame: pd.DataFrame, service: str) -> pd.DataFrame:
    request_cols = columns_for(frame, "requests_", service)
    rejected_cols = columns_for(frame, "rejected_req_", service)
    delay_cols = columns_for(frame, "delay_", service)
    unsatisfied_col = f"unsatisf_req_{service}"

    if not request_cols:
        available = [c for c in frame.columns if c.startswith("unsatisf_req_")]
        available_text = ", ".join(available) if available else "none"
        raise SystemExit(
            f"No request columns for service '{service}'. "
            f"Deadline columns in this file: {available_text}."
        )

    requests = frame[list(request_cols.values())].fillna(0).sum(axis=1)
    if rejected_cols:
        rejected = frame[list(rejected_cols.values())].fillna(0).sum(axis=1)
    elif "total_rejected" in frame.columns:
        rejected = frame["total_rejected"].fillna(0)
    else:
        rejected = pd.Series(0.0, index=frame.index)

    if unsatisfied_col in frame.columns:
        unsatisfied = frame[unsatisfied_col].fillna(0)
    else:
        unsatisfied = pd.Series(0.0, index=frame.index)

    weighted_delay = pd.Series(0.0, index=frame.index)
    delay_weight = pd.Series(0.0, index=frame.index)
    for base_station, request_col in request_cols.items():
        delay_col = delay_cols.get(base_station)
        if delay_col is None:
            continue
        req = frame[request_col].fillna(0)
        delay = frame[delay_col]
        known = delay.notna() & (req > 0)
        weighted_delay = weighted_delay + req.where(known, 0) * delay.fillna(0)
        delay_weight = delay_weight + req.where(known, 0)

    power = pd.Series(0.0, index=frame.index)
    for column in POWER_COLUMNS:
        if column in frame.columns:
            power = power + frame[column].fillna(0)

    time = frame["time"] if "time" in frame.columns else pd.Series(range(len(frame)))
    if "active_servers" in frame.columns:
        servers_on = frame["active_servers"]
    else:
        servers_on = pd.Series(float("nan"), index=frame.index)
    return pd.DataFrame(
        {
            "time": time.to_numpy(),
            "servers_on": servers_on.to_numpy(),
            "requests": requests.to_numpy(),
            "rejected": rejected.to_numpy(),
            "unsatisfied": unsatisfied.to_numpy(),
            "weighted_delay": weighted_delay.to_numpy(),
            "delay_weight": delay_weight.to_numpy(),
            "power_w": power.to_numpy(),
        }
    )


def step_seconds(second: pd.DataFrame) -> float:
    diffs = second["time"].diff().dropna()
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return 1.0
    return float(diffs.median())


def rolling_ratio(numerator: pd.Series, denominator: pd.Series, window: int) -> pd.Series:
    rolled_num = numerator.rolling(window, min_periods=1).sum()
    rolled_den = denominator.rolling(window, min_periods=1).sum()
    return rolled_num / rolled_den.where(rolled_den > 0)


def summarize(second: pd.DataFrame) -> dict[str, float]:
    requests = float(second["requests"].sum())
    rejected = float(second["rejected"].sum())
    unsatisfied = float(second["unsatisfied"].sum())
    delay_weight = float(second["delay_weight"].sum())
    dt = step_seconds(second)
    energy_j = float((second["power_w"] * dt).sum())
    return {
        "requests": requests,
        "rejection_rate": rejected / requests if requests else float("nan"),
        "miss_rate": unsatisfied / requests if requests else float("nan"),
        "delay_s": (
            float(second["weighted_delay"].sum()) / delay_weight
            if delay_weight
            else float("nan")
        ),
        "energy_wh": energy_j / 3600.0,
        "mean_power_w": float(second["power_w"].mean()),
        "servers_on": float(second["servers_on"].mean()),
    }


def display_window(n_rows: int) -> int:
    if n_rows < ROLLING_SECONDS * 2:
        return 1
    return ROLLING_SECONDS


def run_colors(n: int) -> list:
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


def plot_timeseries(runs: list[tuple[str, pd.DataFrame]], service: str, out: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    colors = run_colors(len(runs))
    panels = (
        (axes[0, 0], "rejection", "Rejected tasks", "Share of tasks"),
        (axes[0, 1], "miss", "Deadline misses", "Share of tasks"),
        (axes[1, 0], "delay", "Mean delay", "Delay (ms)"),
        (axes[1, 1], "power", "Infrastructure power", "Power (W)"),
    )

    for color, (label, second) in zip(colors, runs):
        window = display_window(len(second))
        time = second["time"]
        rejection = rolling_ratio(second["rejected"], second["requests"], window)
        miss = rolling_ratio(second["unsatisfied"], second["requests"], window)
        delay_ms = (
            rolling_ratio(second["weighted_delay"], second["delay_weight"], window)
            * 1000.0
        )
        power = second["power_w"].rolling(window, min_periods=1).mean()
        series = {
            "rejection": rejection,
            "miss": miss,
            "delay": delay_ms,
            "power": power,
        }
        for ax, key, _title, _ylabel in panels:
            ax.plot(time, series[key], label=label, color=color, linewidth=1.5)

    window_note = (
        f"{ROLLING_SECONDS} s rolling window"
        if display_window(max(len(s) for _, s in runs)) > 1
        else "per second"
    )
    for ax, _key, title, ylabel in panels:
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Simulated time (s)")
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_ylim(bottom=0)
    axes[1, 0].set_ylim(bottom=0)
    axes[1, 1].set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"{service} ({window_note})")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=max(1, len(runs)),
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / "timeseries.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_comparison(
    summaries: list[tuple[str, dict[str, float]]], service: str, out: Path
) -> Path:
    labels = [label for label, _ in summaries]
    metrics = (
        ("rejection_rate", "Rejected tasks", 100.0, "% of tasks"),
        ("miss_rate", "Deadline misses", 100.0, "% of tasks"),
        ("delay_s", "Mean delay", 1000.0, "Delay (ms)"),
        ("energy_wh", "Energy", 1.0, "Energy (Wh)"),
    )
    if all(pd.notna(summary["servers_on"]) for _, summary in summaries):
        metrics += (("servers_on", "Servers on (mean)", 1.0, "Servers"),)
    fig, axes = plt.subplots(1, len(metrics), figsize=(3 * len(metrics), 4))
    x = range(len(labels))
    colors = run_colors(len(labels))
    for ax, (key, title, scale, ylabel) in zip(axes, metrics):
        values = [summary[key] * scale for _, summary in summaries]
        bars = ax.bar(x, values, color=colors)
        ax.set_xticks(list(x), labels, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
        finite = [v for v in values if pd.notna(v)]
        top = max(finite) if finite else 0
        ax.set_ylim(0, top * 1.2 if top else 1)
        for bar, value in zip(bars, values):
            if pd.isna(value):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + top * 0.02,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle(service)
    fig.tight_layout()
    path = out / "comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def print_summary(summaries: list[tuple[str, dict[str, float]]]) -> None:
    print(
        f"{'run':<20} {'requests':>12} {'rejected':>10} {'missed':>10} "
        f"{'delay_ms':>10} {'energy_Wh':>10} {'servers_on':>11}"
    )
    for label, summary in summaries:
        delay_ms = summary["delay_s"] * 1000.0
        print(
            f"{label:<20} {summary['requests']:12.0f} "
            f"{summary['rejection_rate'] * 100:9.2f}% "
            f"{summary['miss_rate'] * 100:9.2f}% "
            f"{delay_ms:10.3f} {summary['energy_wh']:10.3f} "
            f"{summary['servers_on']:11.1f}"
        )


def main() -> None:
    args = parse_args()
    labels = args.labels or [path.stem for path in args.csvs]
    runs: list[tuple[str, pd.DataFrame]] = []
    summaries: list[tuple[str, dict[str, float]]] = []
    for label, path in zip(labels, args.csvs):
        second = per_second(load_csv(path), args.service)
        runs.append((label, second))
        summaries.append((label, summarize(second)))

    args.out.mkdir(parents=True, exist_ok=True)
    written = [plot_timeseries(runs, args.service, args.out)]
    if len(runs) > 1:
        written.append(plot_comparison(summaries, args.service, args.out))

    print_summary(summaries)
    for path in written:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
