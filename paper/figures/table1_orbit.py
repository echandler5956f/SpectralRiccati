#!/usr/bin/env python3
"""Table I summarizes computational scaling across CGPOPS, Birkhoff pseudospectral, and SRE on the orbital transfer."""

from recorded import birkhoff_solves, cgpops_solves, sre_solves

COLUMNS = [2**exponent for exponent in range(12, 23, 2)]


def nearest(solves, stages):
    """Multi-interval 50-point CGPOPS meshes approximate power-of-two stage counts within one percent."""
    return next((solve for solve in solves if abs(solve.stages / stages - 1) < .01), None)


def span(steps):
    low, high = min(steps), max(steps)
    return f"{low}" if low == high else f"{low}-{high}"


ROWS = (
    ("CGPOPS multi-interval [s]", cgpops_solves("stock"), lambda solve: f"{solve.seconds:.1f}"),
    ("CGPOPS global [s]", cgpops_solves("global"), lambda solve: f"{solve.seconds:.1f}"),
    ("Birkhoff solve time [s]", birkhoff_solves(), lambda solve: f"{solve.seconds:,.1f}"),
    ("Birkhoff Krylov steps/QP", birkhoff_solves(), lambda solve: span(solve.krylov_steps)),
    ("Birkhoff GPU memory [GiB]", birkhoff_solves(), lambda solve: f"{solve.gpu_gib:.1f}"),
    ("SRE solve time [s]", sre_solves(), lambda solve: f"{solve.seconds:.3g}"),
    ("SRE Krylov steps/QP", sre_solves(), lambda solve: span(solve.krylov_steps)),
    ("SRE GPU memory [GiB]", sre_solves(), lambda solve: f"{solve.gpu_gib:.1f}"),
)


def main():
    print(f"{'Stages s':<27}" + "".join(f"{stages:>10,}" for stages in COLUMNS))
    for name, solves, show in ROWS:
        cells = [nearest(solves, stages) for stages in COLUMNS]
        print(f"{name:<27}" + "".join(f"{show(solve) if solve else '--':>10}" for solve in cells))
    print("-- : no solution, because the solve failed or ran out of memory (../data/README.md)")


if __name__ == "__main__":
    main()
