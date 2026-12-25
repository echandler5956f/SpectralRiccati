#!/usr/bin/env python3
"""Reproduce the orbital-transfer solves of Table I across SRE, Birkhoff, and CGPOPS alongside the Section VIII-A logs.

Iteration counts should match the archived runs while wall-clock times reflect the local hardware.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ORBIT = Path(__file__).resolve().parent
sys.path.insert(0, str(ORBIT.parent / "figures"))
from recorded import birkhoff_solves, cgpops_solves, read_birkhoff, read_cgpops, read_sre  # noqa: E402
from recorded import reference_objective, sre_solves  # noqa: E402

TABLE = {"sre": [2**exponent for exponent in range(12, 23, 2)], "birkhoff": [2**14, 2**16, 2**18], "cgpops": [4100]}
RECORDED = {"sre": sre_solves, "birkhoff": birkhoff_solves, "cgpops": lambda: cgpops_solves("stock")}


def run_logged(command, log, **options):
    with log.open("w") as output:
        return subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, **options).returncode


def solve_sre(build, stages, logs):
    log = logs / f"s{stages:07d}.log"
    status = run_logged([build / "applications" / "solve_orbit", str(stages)], log)
    return (read_sre(log), log) if status == 0 else (None, log)


def solve_birkhoff(build, stages, logs):
    exponent = stages.bit_length() - 1
    log = logs / f"N{exponent}.log"
    status = run_logged([build / "paper" / "orbit" / "birkhoff" / "solve_orbit_transfer", str(exponent),
                         logs / f"N{exponent}_history.csv"], log)
    return (read_birkhoff(log), log) if status == 0 else (None, log)


def available_gib():
    line = next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable"))
    return int(line.split()[1]) >> 20


def solve_cgpops(build, stages, logs, points=50, tolerance="1e-6"):
    intervals, reserve_gib = stages // points, 2
    memory_gib = min(24, available_gib() - reserve_gib)
    environment = {**os.environ, "BUILD_DIR": str(build), "CGPOPS_RUNS": str(logs)}
    subprocess.run([ORBIT / "cgpops" / "scripts" / "run.sh", "stock", str(memory_gib), str(intervals), str(points),
                    tolerance], env=environment, stdout=subprocess.DEVNULL)
    log = logs / "stock" / f"tol{tolerance}" / f"{intervals}x{points}.log"
    solved = log.exists() and "EXIT: Optimal Solution Found." in log.read_text()
    return (read_cgpops(log), log) if solved else (None, log)


SOLVE = {"sre": solve_sre, "birkhoff": solve_birkhoff, "cgpops": solve_cgpops}


def krylov(solve):
    if not solve.krylov_steps:
        return ""
    if len(solve.krylov_steps) <= 6:
        return " ".join(str(count) for count in solve.krylov_steps)
    return f"{min(solve.krylov_steps)}-{max(solve.krylov_steps)} over {len(solve.krylov_steps)} QPs"


def show(solve, reference):
    error = abs(solve.objective - reference) / reference
    memory = f"{solve.gpu_gib:>6.2f} GiB" if solve.gpu_gib else f"{'--':>10}"
    return f"{solve.seconds:>10.3f} s {error:>8.1e} {memory}  {krylov(solve)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("build", type=Path)
    parser.add_argument("--solvers", nargs="+", choices=TABLE, default=["sre"])
    parser.add_argument("--all", action="store_true", help="run all 86 stage counts of Fig. 3")
    parser.add_argument("--stages", type=int, nargs="+", help="explicit stage counts to run")
    parser.add_argument("--logs", type=Path, default=Path("table1-logs"),
                        help="output directory for solver logs (default: table1-logs)")
    options = parser.parse_args()

    reference = reference_objective()
    print("time, relative error of J*, GPU memory and the Krylov steps of each QP")
    for solver in options.solvers:
        recorded = {solve.stages: solve for solve in RECORDED[solver]()}
        logs = (options.logs / solver).resolve()
        logs.mkdir(parents=True, exist_ok=True)
        for stages in options.stages or (list(recorded) if options.all else TABLE[solver]):
            solve, log = SOLVE[solver](options.build.resolve(), stages, logs)
            print(f"{solver:<9}{stages:>9,}  here      " +
                  (show(solve, reference) if solve else f"no solution: see {log}"))
            print(f"{'':>18}  recorded  {show(recorded[stages], reference)}", flush=True)


if __name__ == "__main__":
    main()
