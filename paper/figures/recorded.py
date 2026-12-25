import csv
from dataclasses import dataclass
from pathlib import Path
import re
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"
ORBIT, QUADROTOR = DATA / "orbit", DATA / "quadrotor"
TRACKING_ERRORS = {"position": "position_m", "attitude": "attitude_rad", "velocity": "velocity_mps",
                   "body rate": "body_rate_radps"}


@dataclass(frozen=True)
class OrbitSolve:
    stages: int
    seconds: float
    objective: float
    krylov_steps: tuple[int, ...] | None = None
    gpu_gib: float | None = None


def number(pattern, log):
    return float(re.search(pattern, log)[1])


def sre_solves():
    return [read_sre(path) for path in sorted((ORBIT / "sre").glob("s*.log"))]


def read_sre(path):
    log = path.read_text()
    # The final iteration-table row only prints terminal residuals at the converged iterate.
    steps = [int(count) for count in re.findall(r"Krylov +(\d+) +alpha", log)[:-1]]
    return OrbitSolve(int(number(r"FP64, s = (\d+) ", log)), number(r"\nsolve (\S+) s", log),
                      number(r"J\* = ([^,]+),", log), tuple(steps), number(r"GPU memory (\S+) GiB", log))


def birkhoff_solves():
    return [read_birkhoff(ORBIT / "birkhoff" / f"N{exponent}.log") for exponent in range(14, 19)]


def read_birkhoff(path):
    log = path.read_text()
    totals = [int(total) for total in re.findall(r"^ +\d+ .* \d+/(\d+) +\S+$", log, re.MULTILINE)]
    steps = tuple(after - before for before, after in zip(totals, totals[1:]))
    memory = number(r"in use (\S+) GiB at its peak", log) - number(r"(\S+) GiB before the solver", log)
    return OrbitSolve(2 ** int(number(r"N = 2\^(\d+)", log)), number(r", solve (\S+) s", log),
                      number(r"J\* = (\S+)", log), steps, memory)


def cgpops_solves(kind):
    solves = [read_cgpops(path) for path in (ORBIT / "cgpops" / kind).glob("*.log")
              if "EXIT: Optimal Solution Found." in path.read_text()]
    return sorted(solves, key=lambda solve: solve.stages)


def read_cgpops(path):
    log = path.read_text()
    return OrbitSolve(int(number(r"orbit: s = (\d+),", log)), number(r"OverallAlgorithm.* wall: +([\d.]+)", log),
                      number(r"Objective\.+: +\S+ +(\S+)", log))


def reference_objective():
    log = (ORBIT / "reference" / "shooting.log").read_text()
    return float(re.findall(r"^128-bit.* J = ([^,]+),", log, re.MULTILINE)[-1])


def flights():
    """Load the archived quadrotor flights and take the median of every measurement over each solver's grid."""
    with (QUADROTOR / "flights.csv").open() as source:
        rows = [{key: value if key == "solver" else float(value or "nan") for key, value in row.items()}
                for row in csv.DictReader(source)]
    repeats = {}
    for row in rows:
        repeats.setdefault((row.pop("solver"), int(row.pop("grid"))), []).append(row)
    return {point: {key: median(row[key] for row in group) for key in group[0]} for point, group in repeats.items()}
