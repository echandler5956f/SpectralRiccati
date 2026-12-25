#!/usr/bin/env python3
"""Big-endian IEEE-754 double files LGR_<N>_PTS.bin extend CGPOPS above 50 points per interval.
Each file concatenates the N nodes, N weights, N x (N + 1) interior differentiation matrix, N x N integration matrix, and endpoint differentiation row.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

Extended = np.longdouble
TableReal = ">f8"


def legendre(x, count):
    previous, current = np.zeros_like(x), np.ones_like(x)
    for k in range(count):
        yield current
        previous, current = current, ((2 * k + 1) * x * current - k * previous) / (k + 1)


def last_two(x, n):
    previous, current = np.ones_like(x), x.copy()
    for k in range(1, n):
        previous, current = current, ((2 * k + 1) * x * current - k * previous) / (k + 1)
    return previous, current


def points(n):
    if n == 1:
        return np.array([-1], dtype=Extended)
    k = np.arange(n - 1, dtype=float)
    diagonal = 1 / ((2 * k + 1) * (2 * k + 3))
    k = k[1:]
    off_diagonal = np.sqrt(k * (k + 1)) / (2 * k + 1)
    x = eigh_tridiagonal(diagonal, off_diagonal, eigvals_only=True).astype(Extended)
    for _ in range(3):
        previous, current = last_two(x, n)
        before = ((2 * n - 1) * x * previous - n * current) / (n - 1)
        slope = (n * (previous - x * current) + (n - 1) * (before - x * previous)) / (1 - x * x)
        x -= (previous + current) / slope
    return np.concatenate([np.array([-1], dtype=Extended), x])


def table(n):
    x = points(n)
    previous, _ = last_two(x, n)
    weights = (1 - x) / (Extended(n) * previous) ** 2
    nodes = np.append(x, Extended(1))
    # Accumulating barycentric weights in log magnitude avoids IEEE-754 overflow and underflow at large N.
    logs = np.empty(n + 1, dtype=Extended)
    for j in range(n + 1):
        difference = np.abs(nodes[j] - nodes)
        difference[j] = 1
        logs[j] = -np.log(difference).sum()
    signs = np.where(np.arange(n + 1) % 2 == 0, 1, -1)
    derivative = np.empty((n + 1, n + 1))
    for i in range(n + 1):
        difference = nodes[i] - nodes
        difference[i] = 1
        row = signs * signs[i] * np.exp(logs - logs[i]) / difference
        row[i] = 0
        row[i] = -row.sum()
        derivative[i] = row
    ends = nodes[1:]
    integrals = np.empty((n, n))
    integrals[0] = (ends + 1) / 2
    two_before = before = None
    for k, values in enumerate(legendre(ends, n + 1)):
        if k >= 2:
            integrals[k - 1] = (values - two_before) / 2
        two_before, before = before, values
    series = np.empty((n, n))
    for k, values in enumerate(legendre(x, n)):
        series[k] = values * weights
    integration = integrals.T @ series
    return x.astype(float), weights.astype(float), derivative[:n], integration, derivative[n]


def check(directory):
    worst = [0.0] * 5
    for n in range(1, 51):
        shipped = np.fromfile(directory / f"LGR_{n}_PTS.bin", dtype=TableReal)
        ours = table(n)
        offset = 0
        for part, values in enumerate(ours):
            theirs = shipped[offset:offset + values.size].reshape(values.shape)
            offset += values.size
            worst[part] = max(worst[part], float(np.abs(values - theirs).max() / np.abs(theirs).max()))
        assert offset == shipped.size
    for name, error in zip(("points", "weights", "differentiation", "integration", "end derivative"), worst):
        print(f"{name}: largest difference from the release, relative to the largest entry, {error:.1e}")
    return max(worst) < 1e-12


def main():
    if sys.argv[1] == "--check":
        sys.exit(0 if check(Path(sys.argv[2])) else 1)
    directory = Path(sys.argv[1])
    for n in map(int, sys.argv[2:]):
        path = directory / f"LGR_{n}_PTS.bin"
        if path.exists():
            continue
        partial = path.with_suffix(".partial")
        with partial.open("wb") as file:
            for part in table(n):
                part.astype(TableReal).tofile(file)
        partial.rename(path)


if __name__ == "__main__":
    main()
