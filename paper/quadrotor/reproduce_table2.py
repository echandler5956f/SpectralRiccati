#!/usr/bin/env python3
"""Reproduce the closed-loop quadrotor tracking errors of Table II in deterministic lock-step simulation.

Each run replays a configuration from Section VIII-B by advancing the simulated flight clock on every replan by the
median wall-clock solve latency measured on the benchmark hardware. The resulting tracking errors remain independent of
the host machine's speed or background load.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from recorded import TRACKING_ERRORS, flights  # noqa: E402

TABLE = {"acados": (10, 90, 100, 150), "crocoddyl": (10, 100, 110, 140), "sre": (16, 48, 64, 128, 1024)}
# The recorded real-time flights replanned at 1 kHz and sampled state 0.07 ms into each 0.1 ms command period.
PLAN_PERIOD, MEASUREMENT_OFFSET = "0.001", "0.00007"


def recorded_rows(solvers, everything):
    return [row | {"solver": solver, "grid": grid} for (solver, grid), row in sorted(flights().items())
            if solver in solvers and (everything or grid in TABLE[solver])]


def fly(build, row):
    program = build / "paper" / "quadrotor" / row["solver"] / f"fly_{row['solver']}"
    solve_time = f"{row['solve_ms_median'] / 1e3:.7f}"
    run = subprocess.run([program, str(row["grid"]), "--plan-period", PLAN_PERIOD, "--solve-time", solve_time,
                          "--measurement-offset", MEASUREMENT_OFFSET], capture_output=True, text=True)
    if run.returncode != 0:
        return run.stderr.strip()
    return [float(re.search(rf"{name} (\S+)", run.stdout)[1]) for name in TRACKING_ERRORS]


def show(row, errors):
    print(f"{row['solver']:<10}{row['grid']:>5}{row['solve_ms_median']:>9.3f} ms", end="")
    if isinstance(errors, str):
        print(f"  {errors}", flush=True)
        return
    print("".join(f"{error:>12.3g} /{row[column]:>9.3g}" for error, column in zip(errors, TRACKING_ERRORS.values())),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build", type=Path)
    parser.add_argument("--all", action="store_true", help="run the full grid sweep instead of only Table II rows")
    parser.add_argument("--jobs", type=int, default=4,
                        help="concurrent CPU shooting flights (GPU SRE flights run serially)")
    parser.add_argument("--solvers", nargs="+", choices=TABLE, default=list(TABLE))
    options = parser.parse_args()

    print(f"{'solver':<10}{'grid':>5}{'solve':>12}" + "".join(
        f"{name:>23}" for name in ("position [m]", "attitude [rad]", "velocity [m/s]", "body rate [rad/s]")))
    print(" " * 27 + "".join(f"{'here / recorded':>23}" for _ in TRACKING_ERRORS))
    rows = recorded_rows(options.solvers, options.all)
    for jobs, on_gpu in ((options.jobs, False), (1, True)):
        batch = [row for row in rows if (row["solver"] == "sre") == on_gpu]
        with ThreadPoolExecutor(jobs) as pool:
            for row, errors in zip(batch, pool.map(lambda row: fly(options.build.resolve(), row), batch)):
                show(row, errors)


if __name__ == "__main__":
    main()
