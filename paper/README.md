# Paper Benchmarks and Figures

This directory holds the benchmarks, archived data, and reproduction scripts behind Section VIII and Figs. 1–4 of *The
Spectral Riccati Equations of Optimal Control* (Fig. 5's complex-time flight continuation lives in a separate tool). It
includes the external baseline harnesses, the 128-bit indirect shooting reference solver, the archived benchmark logs,
cross-solver equivalence tests, and the scripts that render the tables and figures.

| Paper item | Archived data | Reproduction |
|---|---|---|
| Table I, Fig. 3 (orbital transfer) | [`data/orbit/`](data/README.md) | [`orbit/reproduce_table1.py`](orbit/reproduce_table1.py), [`orbit/birkhoff/`](orbit/birkhoff/README.md), [`orbit/cgpops/`](orbit/cgpops/README.md) |
| Reference objective `J*` | [`data/orbit/reference/`](data/README.md) | [`orbit/reference/`](orbit/reference/README.md) |
| Table II, Fig. 4 (quadrotor tracking) | [`data/quadrotor/`](data/README.md) | [`quadrotor/`](quadrotor/README.md) |
| Figs. 1 and 2 (KKT structure and gain portraits) | Computed directly | [`figures/`](figures/README.md) |

## Installing the Benchmarks

```bash
pip install "spectral-riccati[benchmarks]"
python -m spectral_riccati_benchmarks table1                           # SRE beside its Table I records
python -m spectral_riccati_benchmarks table1 --solvers birkhoff --stages 65536
python -m spectral_riccati_benchmarks table2                           # Flights of all three controllers
python -m spectral_riccati_benchmarks fly_sre 128 --trace flight.csv   # One program with its own options
```

The benchmark wheel bundles this directory's scripts and archived logs alongside precompiled binaries for SRE,
Birkhoff, Acados, Crocoddyl, and the 128-bit indirect shooting reference. Running `table1` or `table2` executes live
solves and flights beside their archived values from the paper. Invoking `python -m spectral_riccati_benchmarks` without
arguments lists every available subcommand.

Because CGPOPS is proprietary software, its baseline compiles locally against your own licensed copy. One command
verifies the release against the paper's SHA-256 checksums and builds both the stock and global-degree binaries.

```bash
pip install "spectral-riccati-benchmarks[cgpops]"
python -m spectral_riccati_benchmarks cgpops /path/to/CGPOPS-Release-2026
python -m spectral_riccati_benchmarks table1 --solvers cgpops
```

## Running Without a GPU

All tables and figures can be regenerated from the archived runs using Python 3 alone.

```bash
cd figures && python3 table1_orbit.py && python3 table2_quadrotor.py && python3 fig3_orbit_scaling.py
```

The CPU shooting baselines, their lock-step flights, and the 128-bit indirect shooting solver also run without a GPU,
though configuring the build still requires the CUDA Toolkit.

## Building Comparison Targets

The core GPU solver and SRE applications need only CUDA, while `-DSRE_BACKENDS=cpu` builds the standalone CPU backend
without CUDA. Each comparison target in `SRE_PAPER_PARTS` configures under the CUDA build and brings its own external
libraries, installed by the scripts in [`environment/`](../environment/README.md).

| Part | Role | Dependencies |
|---|---|---|
| `birkhoff` | GPU Chebyshev–Birkhoff pseudospectral baseline [19] | BLASFEO, Intel oneMKL |
| `cgpops` | Multi-interval and global LGR harnesses for CGPOPS [20] | Licensed CGPOPS copy, IPOPT, MUMPS |
| `shooting` | 128-bit indirect shooting solver for the reference `J*` | Boost, GCC `libquadmath` |
| `sre` | Closed-loop quadrotor flights with SRE | Eigen3 |
| `acados` | Closed-loop quadrotor flights with Acados (GL4, SQP-RTI) [3] | Eigen3, Acados |
| `crocoddyl` | Closed-loop quadrotor flights with Crocoddyl (RK4, Box-FDDP) [21] | Eigen3, Crocoddyl 3.0.1, Pinocchio 3.7.0 |

```bash
cmake -B build -DSRE_PAPER_PARTS="shooting;sre;acados"
cmake --build build
```

All baseline harnesses are frozen with the exact configurations and compiler flags used for the paper.

## Orbital Transfer Scaling

`solve_orbit` accepts either a power-of-two exponent or an explicit stage count.

```bash
build/applications/solve_orbit 14          # 2^14 = 16,384 stages
build/applications/solve_orbit 4194304     # explicit stage count
```

Each run prints its SQP history, the converged objective, pure solve time without graph-capture setup, and GPU memory
usage. The finest grid in Table I (`2^22` stages) uses 19 GB of VRAM. `reproduce_table1.py` compares live runs directly
against the archived logs.

```bash
python3 orbit/reproduce_table1.py ../build                          # Table I stage counts with SRE
python3 orbit/reproduce_table1.py ../build --all                    # All 86 stage counts in Fig. 3
python3 orbit/reproduce_table1.py ../build --solvers birkhoff cgpops
```

## Problem Equivalence Tests

When `SRE_BUILD_TESTS_AND_BENCHES` is enabled (the default), every built comparison part also compiles an equivalence
test under `orbit/tests/` or `quadrotor/tests/`. Each test queries the solver's own dynamics, costs, and initial state
through its native callbacks and checks them against a single independent specification of the problem.

```bash
ctest --test-dir build -R "problem|birkhoff|lockstep"
```
