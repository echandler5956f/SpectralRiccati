#!/usr/bin/env python3
"""Compare a Birkhoff SQP history CSV for a given grid exponent against the archived 17-digit trace."""

import csv
from pathlib import Path
import sys

RECORDED = Path(__file__).resolve().parents[2] / "data" / "orbit" / "birkhoff"


def rows(path):
    with open(path, newline="") as file:
        return list(csv.DictReader(file))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    recorded, here = rows(RECORDED / f"N{sys.argv[1]}_history.csv"), rows(sys.argv[2])
    columns = [column for column in here[0] if column in recorded[0] and column != "seconds"]
    for iteration, (old, new) in enumerate(zip(recorded, here)):
        different = [column for column in columns if old[column] != new[column]]
        if different:
            print(f"the runs part at SQP iteration {iteration}:")
            for column in different:
                print(f"  {column:<18} recorded {old[column]}, here {new[column]}")
            sys.exit(1)
    print(f"{min(len(recorded), len(here))} rows agree in every digit; recorded {len(recorded)}, here {len(here)}")
    sys.exit(len(recorded) != len(here))


if __name__ == "__main__":
    main()
