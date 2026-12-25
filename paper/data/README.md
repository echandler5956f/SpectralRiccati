# Archived Benchmark Data

This directory holds the raw solver logs and flight records behind Tables I and II and Figs. 3 and 4, preserved as the
benchmark programs wrote them. Only the scripts in [`../figures/`](../figures/README.md) read these files. Every run was
recorded on one laptop with an Intel Core Ultra 9 275HX CPU, 32 GB of RAM, and an NVIDIA GeForce RTX 5090 Laptop GPU
with 24 GB of VRAM. Running `sha256sum -c SHA256SUMS` inside this directory verifies every file.

## `orbit/`

| Path | Runs | Date |
|---|---|---|
| `sre/s*.log` | SRE across 86 stage counts from 3,200 to 4,194,304 (`rho = 2`, `s_j = 16`, GMRES tolerance 1e-7), the median of three runs by solve time | 2026-12-24 |
| `birkhoff/N*.log`, `N*_history.csv` | Birkhoff GPU baseline on `2^N` global points from `u = 0` for `N` = 14..18 (`N` = 19, 20 exceed 24 GB) | 2026-11-24 |
| `cgpops/stock/<intervals>x50.log` | Unmodified CGPOPS at its 50-point interval cap (328 intervals exceed 24 GB) | 2026-12-19 |
| `cgpops/global/1x<points>.log` | Single-interval CGPOPS with the 50-point cap lifted (4,096 fails in restoration, 16,384 exceeds 20 GiB) | 2026-12-19 |
| `reference/shooting.log` | Indirect shooting refined to 128-bit precision for the reference optimum `J*` | 2026-12-19 |

All reported solve times exclude setup. SRE logs `solve`, Birkhoff logs `solve`, and CGPOPS logs IPOPT's
`OverallAlgorithm` wall time.

Fig. 3(c) and Table I report GMRES iterations per linearized QP. In the Birkhoff baseline, each composite-step SQP
iteration solves multiple KKT systems, and the `linsys` log column accumulates GMRES steps across all of them.

Stock CGPOPS logs at 50 points per interval end with exit status 134 after IPOPT finishes. Once IPOPT prints its
solution, CGPOPS attempts a mesh error check at 51 points, for which the stock release has no quadrature table.

## `quadrotor/`

`flights.csv` records three real-time 1 kHz flights per grid on 2026-12-24. Acados (GL4) and Crocoddyl (RK4, quadratic
controls) span 10 to 150 shooting intervals, while SRE (`rho = 2`, `s_j = 16`, Riccati–Kalman form) spans 16 to 1,024
Gauss–Legendre stages. Table II and Fig. 4 report the per-grid median of each column.

Every flight tracks the Lissajous trajectory with the programs of [`../quadrotor/`](../quadrotor/README.md) under the
flags listed there, requesting a new plan every 1 ms, or immediately after completion when a solve takes longer. Errors
are RMS values in SI units over three steady 3 s cycles. The `solve_ms_*` columns record the full planning call,
including reference evaluation, SQP step, gain chart synthesis, and policy update.

To remove operating-system jitter entirely, [`../quadrotor/reproduce_table2.py`](../quadrotor/README.md) re-flies every
grid in deterministic lock step.
