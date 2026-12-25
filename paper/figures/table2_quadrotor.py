#!/usr/bin/env python3
"""Table II summarizes closed-loop 1 kHz quadrotor tracking errors, Krylov iterations, and solve times."""

from recorded import TRACKING_ERRORS, flights

ROWS = (("acados", (10, 90, 100, 150)), ("crocoddyl", (10, 100, 110, 140)), ("sre", (16, 48, 64, 128, 1024)))


def main():
    print(f"{'solver':<10}{'grid':>6}{'pos [m]':>12}{'ori [rad]':>12}{'vel [m/s]':>12}{'rate [rad/s]':>15}"
          f"{'Krylov':>8}{'med. [ms]':>11}{'p99 [ms]':>10}")
    recorded = flights()
    for solver, grids in ROWS:
        for grid in grids:
            row = recorded[solver, grid]
            position, attitude, velocity, rate = (f"{row[column]:.2e}" for column in TRACKING_ERRORS.values())
            steps = round(row["krylov_median"]) if solver == "sre" else "--"
            print(f"{solver:<10}{grid:>6}{position:>12}{attitude:>12}{velocity:>12}{rate:>15}{steps:>8}"
                  f"{row['solve_ms_median']:>11.2f}{row['solve_ms_p99']:>10.2f}")


if __name__ == "__main__":
    main()
