"""Plot a run_experiments.py sweep: each metric against the swept parameter.

Example
-------
python plot_sweep.py results/sweep
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import load_csv, per_second, run_colors, summarize

NAME = re.compile(
    r"(?P<strategy>.+)_cars(?P<cars>\d+)_share(?P<share>[\d.]+)_seed(?P<seed>\d+)\.csv$"
)
PARAMS = {"cars": "Number of cars", "share": "Share of BSs with a server"}
METRICS = (
    ("rejection_rate", "Rejected tasks", 100.0, "% of tasks"),
    ("miss_rate", "Deadline misses", 100.0, "% of tasks"),
    ("energy_wh", "Energy", 1.0, "Energy (Wh)"),
    ("servers_on", "Servers on (mean)", 1.0, "Servers"),
)


def collect(folder: Path, service: str) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.csv")):
        match = NAME.match(path.name)
        if match is None:
            continue
        summary = summarize(per_second(load_csv(path), service))
        rows.append(
            {
                "strategy": match["strategy"],
                "cars": int(match["cars"]),
                "share": float(match["share"]),
                "seed": int(match["seed"]),
                **summary,
            }
        )
    if not rows:
        raise SystemExit(f"No sweep results in {folder}")
    frame = pd.DataFrame(rows)
    return frame.groupby(["strategy", "cars", "share"], as_index=False).mean(
        numeric_only=True
    )


def plot_param(table: pd.DataFrame, param: str, service: str, out: Path) -> Path | None:
    other = "share" if param == "cars" else "cars"
    if table[param].nunique() < 2:
        return None
    fixed = table[other].mode().iloc[0]
    subset = table[table[other] == fixed]
    if subset[param].nunique() < 2:
        return None

    strategies = sorted(subset["strategy"].unique(), key=lambda s: (s != "greedy", s))
    colors = run_colors(len(strategies))
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.2 * len(METRICS), 3.6))
    for ax, (key, title, scale, ylabel) in zip(axes, METRICS):
        for color, strategy in zip(colors, strategies):
            rows = subset[subset["strategy"] == strategy].sort_values(param)
            ax.plot(
                rows[param], rows[key] * scale, marker="o", color=color, label=strategy
            )
        ax.set_title(title)
        ax.set_xlabel(PARAMS[param])
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fixed_text = f"{fixed:g}" if other == "share" else f"{int(fixed)}"
    fig.suptitle(f"{service}, {PARAMS[other]} = {fixed_text}")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(strategies),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / f"sweep_{param}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results/sweep"))
    parser.add_argument("--service", default="connected_vehicles")
    parser.add_argument("--out", type=Path, default=Path("plots"))
    args = parser.parse_args()

    table = collect(args.folder, args.service)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "sweep_summary.csv", index=False)

    shown = table.assign(
        rejection_pct=table["rejection_rate"] * 100,
        miss_pct=table["miss_rate"] * 100,
        delay_ms=table["delay_s"] * 1000,
    )[["strategy", "cars", "share", "rejection_pct", "miss_pct", "delay_ms", "energy_wh", "servers_on"]]
    print(shown.sort_values(["cars", "share", "strategy"]).round(2).to_string(index=False))

    for param in PARAMS:
        path = plot_param(table, param, args.service, args.out)
        if path is not None:
            print(f"Wrote {path}")
    print(f"Wrote {args.out / 'sweep_summary.csv'}")


if __name__ == "__main__":
    main()
