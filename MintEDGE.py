import argparse
import sys
import time

import mintedge
import settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--simulation-time", required=True, help="time to be simulated"
    )
    parser.add_argument(
        "--seed", required=True, help="seed for the random generator"
    )
    parser.add_argument("--output", required=True, help="output file path")
    parser.add_argument(
        "--strategy",
        choices=sorted(mintedge.STRATEGIES),
        help="allocation strategy (overrides ALLOCATION_STRATEGY in settings.py)",
    )
    parser.add_argument(
        "--cars", type=int, help="overrides NUMBER_OF_CARS in settings.py"
    )
    parser.add_argument(
        "--server-share",
        type=float,
        help="overrides SHARE_OF_SERVERS in settings.py",
    )

    args = sys.argv[1:]
    args = parser.parse_args(args)

    if args.strategy is not None:
        settings.ALLOCATION_STRATEGY = args.strategy
    if args.cars is not None:
        settings.NUMBER_OF_CARS = args.cars
    if args.server_share is not None:
        settings.SHARE_OF_SERVERS = args.server_share

    sim_time = int(args.simulation_time)
    output = args.output
    seed = int(args.seed)

    # Record the start time
    start_time = time.time()

    sim = mintedge.Simulation(sim_time, output, seed)
    sim.run()

    # Record the end time
    end_time = time.time()

    # Calculate the execution time
    execution_time = end_time - start_time
    print(f"Execution Time: {execution_time:.2f} seconds")
