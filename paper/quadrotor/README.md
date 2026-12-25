# Closed-Loop Quadrotor Tracking Comparison

This directory implements the closed-loop flight benchmark of Section VIII-B (Table II and Fig. 4). A rigid-body
quadrotor tracks an aggressive three-dimensional Lissajous trajectory under three model-predictive controllers (SRE on
the GPU, alongside Acados [3] and Crocoddyl [21] on the CPU). The three programs (`fly_sre`, `fly_acados`, and
`fly_crocoddyl`) share the vehicle model, RK4 plant simulator, differentially flat reference, tracking cost, clock
harness, and scoring code, differing only in the controller.

| Controller | Grid | Discretization | Work per replan | Inter-plan feedback |
|---|---|---|---|---|
| SRE | Single polynomial of `s` Gauss nodes | `rho = 2`, `s_j = 16` | One Gauss–Newton SQP step, GMRES to 4e-4 | Rational HJB gain chart (49) |
| Acados | `N` shooting intervals | GL4, zero-order hold | One SQP-RTI step via HPIPM | Solver sensitivities |
| Crocoddyl | `N` shooting intervals | RK4, quadratic controls | One Box-FDDP step | DDP Riccati gains |

## Building

```bash
cmake -B build -DSRE_PAPER_PARTS="sre;acados;crocoddyl" -DACADOS_ROOT=/path/to/acados
cmake --build build --target fly_sre fly_acados fly_crocoddyl
```

List only the targets you wish to build. `fly_sre` requires only Eigen3 beyond the core library. The paper's runs used
Acados with its bundled host BLASFEO and HPIPM alongside Crocoddyl 3.0.1 and Pinocchio 3.7.0.

## Flying

```bash
build/paper/quadrotor/sre/fly_sre 128
```

Each run flies a 4 s entry ramp from hover, one 3 s warm-up lap, and three scored 3 s cycles, then prints the columns
of Table II. Running a binary without arguments lists all command-line flags.

Two simulation clocks are supported. Under the default lock-step clock, the vehicle waits for each plan and advances
flight time by a fixed `--solve-time` delay per solve, making tracking errors independent of host speed or load. Under
the real-time clock (`--clock real`), the vehicle integrates continuously on its own thread while the controller solves
in parallel, capturing true hardware latency. Both real-time threads spin-wait and should be pinned to separate physical
cores with `--vehicle-cpu` and `--controller-cpu`.

A new 1 s plan begins every `--plan-period` (1 ms by default), or immediately when an overrun solve returns. Between
plans, the active feedback policy commands the vehicle every 0.1 ms (10 kHz).

Under either clock, `--measurement-offset` sets how far into each 0.1 ms command interval the state is sampled. Real
sensors and actuators do not align their clocks, and at nanometer tracking errors that phase offset is measurable. The
archived flights sampled 0.07 ms into each period, where SRE at `s = 128` achieves 2.9e-9 m position RMSE in lock step
versus 8.9e-9 m on the period boundary. The archived real-time flights used the flags below.

```bash
build/paper/quadrotor/sre/fly_sre 128 --clock real --measurement-offset 0.00007 \
    --vehicle-cpu 4 --controller-cpu 5
```

## Deterministic Reproduction of Table II

```bash
python3 reproduce_table2.py build
python3 reproduce_table2.py build --all --solvers acados crocoddyl
```

`reproduce_table2.py` flies the archived grids in lock step at their recorded median solve latencies and prints the
errors beside the archived real-time values.

Two physical behaviors appear when comparing lock-step runs. First, a shooting controller's error varies
non-monotonically with replanning frequency as interval knots shift along the curve. Crocoddyl at `N = 100`, for
instance, achieves 4e-4 m RMSE at its 3.3 ms solve latency versus 3.7e-3 m when replanning instantaneously every 1 ms.
Second, SRE's few-nanometer error floor in lock step comes solely from the plant's 50 us RK4 step and the 0.1 ms
command hold, whereas the archived real-time flights include operating-system scheduling jitter.

## Problem Equivalence

Tests in [`tests/`](tests) evaluate each controller's native dynamics and cost callbacks against a single independent
definition of the vehicle and tracking objective in [`tests/common_problem.hpp`](tests/common_problem.hpp). SRE
represents pose with unit dual quaternions under the equivalent quadratic tracking metric and enforces actuator limits
with the softplus barrier of Section VIII-B, while Acados and Crocoddyl enforce box bounds directly.

## Directory Layout

| Directory | Contents |
|---|---|
| [`flight/vehicle/`](flight/vehicle), [`flight/reference/`](flight/reference) | Rigid-body dynamics and differentially flat Lissajous reference |
| [`flight/simulation/`](flight/simulation) | 50 us RK4 simulator alongside lock-step and real-time drivers |
| [`flight/control/`](flight/control), [`flight/shooting/`](flight/shooting) | Controller interface and shared shooting grid helpers |
| [`flight/scoring/`](flight/scoring), [`flight/program/`](flight/program) | RMSE and latency scoring plus command-line driver |
| [`sre/`](sre), [`acados/`](acados), [`crocoddyl/`](crocoddyl) | Controller implementations for SRE, Acados, and Crocoddyl |
