"""Run MintEDGE over a grid of strategies, vehicle counts, and server shares.

Each combination is a separate MintEDGE.py process, because settings.py is
module-level state. Existing result files are skipped, so an interrupted sweep
can be resumed.

Example
-------
python run_experiments.py --time 600 --cars 1000 2500 5000 --server-share 0.5
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strategies", nargs="+", default=["greedy", "deadline"])
    parser.add_argument("--cars", nargs="+", type=int, default=[2500])
    parser.add_argument("--server-share", nargs="+", type=float, default=[0.5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--time", type=int, default=600, help="simulated seconds")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results/sweep"))
    return parser.parse_args()


def result_name(strategy: str, cars: int, share: float, seed: int) -> str:
    return f"{strategy}_cars{cars}_share{share:g}_seed{seed}.csv"


def run_one(args: argparse.Namespace, strategy: str, cars: int, share: float, seed: int) -> str:
    output = args.out / result_name(strategy, cars, share, seed)
    if output.exists():
        return f"skip {output.name}"
    log = output.with_suffix(".log")
    cmd = [
        sys.executable,
        "MintEDGE.py",
        "--simulation-time", str(args.time),
        "--seed", str(seed),
        "--output", str(output),
        "--strategy", strategy,
        "--cars", str(cars),
        "--server-share", str(share),
    ]
    with log.open("w") as handle:
        result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    status = "ok" if result.returncode == 0 else f"FAILED ({result.returncode}), see {log}"
    return f"{status} {output.name}"


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = list(product(args.strategies, args.cars, args.server_share, args.seeds))
    print(f"{len(jobs)} runs, {args.workers} at a time")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, args, *job) for job in jobs]
        for future in futures:
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
