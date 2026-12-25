#!/usr/bin/env python3
"""One summary line per CGPOPS log reports IPOPT status, iterations, objective error against J^*, timings, and peak memory."""
import re
import sys
from pathlib import Path

REFERENCE_OBJECTIVE = 2.5350848466898716e-4


def last(pattern, text):
    return (re.findall(pattern, text, re.M) or ["?"])[-1]


for path in map(Path, sys.argv[1:]):
    text = path.read_text()
    objective = last(r"^Objective\.+: +\S+ +(\S+)", text)
    difference = "?" if objective == "?" else f"{float(objective) / REFERENCE_OBJECTIVE - 1:.2e}"
    print(f"{path.parent.parent.name}/{path.parent.name}/{path.stem}: {last(r'^EXIT: (.*)', text)}"
          f" iterations {last(r'^Number of Iterations[.]+: ([0-9]+)', text)}, J {objective} ({difference} from the reference),"
          f" solve {last(r'^OverallAlgorithm.*wall: +([0-9.]+)', text)} s,"
          f" factorization {last(r'^ LinearSystemFactorization.*wall: +([0-9.]+)', text)} s,"
          f" peak {last(r'peak memory ([0-9]+)', text)} kB; {last(r'^outcome: ([^;]*)', text)}", flush=True)
