# The C++ Library

## Requirements

Building the GPU backend and applications requires an NVIDIA GPU, the CUDA Toolkit, a C++20 compiler, and CMake 3.24 or
newer. Building the CPU backend (`-DSRE_BACKENDS=cpu`) requires only a C++20 compiler and CMake 3.24 or newer.
Development and benchmarks used CUDA 13.4 and GCC 13.3, and building the test suite also requires GoogleTest and
Eigen3.

Neither backend depends on external linear algebra libraries. The solvers compared in Section VIII of the paper bring
their own dependencies, documented in [`paper/`](../paper/README.md) and pinned in
[`environment/`](../environment/README.md).

## Building the C++ Library

```bash
cmake -B build -DSRE_BUILD_TESTS_AND_BENCHES=OFF
cmake --build build --target solve_orbit
build/applications/solve_orbit 14
```

State dimensions, local view resolution, and view integration depth are fixed at compile time so the entire SQP solve
can be captured as a single CUDA Graph. Running the orbital transfer at 16,384 stages (`2^14`) prints the iteration
history and summary.

```
lattice FP64, s = 16384 (2^14.00), s_j = 16, rho = 2: 6 SQP steps, Krylov 1-2, J* = 2.535084847641e-04, C 4.74e-10, G 5.52e-09
solve 0.047 s (setup and first run 0.111 s), GPU memory 0.33 GiB
```

Solve times depend on your GPU, while iteration counts and residuals match the paper. Raise the exponent up to `22`
(4,194,304 stages, 19 GB of VRAM) to watch the Krylov count fall to zero.

Passing `-DSRE_BACKENDS=cpu` builds the CPU backend, the quadrotor MPC scorecard, and the CPU test suite without CUDA.
`rti_scorecard_cpu` flies four closed-loop reference trajectories and reports tracking errors and planning latencies
for a chosen thread count and one or more `(s, rho, s_j)` configurations.

```bash
cmake -B build-cpu -DSRE_BACKENDS=cpu
cmake --build build-cpu
build-cpu/applications/rti_scorecard_cpu 4 16,2,16
```

## Defining a Problem in C++

A problem type satisfies `IsOptimalControlProblem` in
[`include/sre/problem/stage_model.hpp`](sre/problem/stage_model.hpp). It evaluates the dynamics, running cost,
and derivatives at a single collocation node together with the terminal cost at the endpoint.
[`applications/astrodynamics/orbit_transfer.cuh`](../applications/astrodynamics/orbit_transfer.cuh) states the complete
orbital transfer benchmark in under 150 lines.

```cpp
struct MyProblem
{
    static constexpr int State = 4, Control = 1;
    struct Data { /* parameters shared across all nodes */ };
    template <int W> struct Work { explicit Work(TeamArena<W> &) {} };

    template <int W> static void linearize(const Team<W> &, const Data &, ..., const StageArrays<4, 1> &, Work<W> &);
    template <class Real> static StageValue<4, Real> evaluate(const Data &, ...);
    template <class Real> static Real terminalCost(const Data &, ...);
    template <int W> static void terminal(const Team<W> &, const Data &, ..., const TerminalArrays<4> &, Work<W> &);
};
```

`NewtonSqp` pairs the Gauss–Legendre rule with the problem definition and keeps the entire solve on the GPU.

```cpp
const GaussLegendreRule rule(stages);
const auto transform = makeLegendreTransform(rule, /* rho */ 2);
const NodeGeometry geometry{stages, rule.get_nodes(), rule.get_complements(), rule.get_weights(),
                            rule.get_view_widths()};
NewtonSqp<MyProblem, /* rho */ 2, /* s_j */ 16> sqp(geometry, *transform, /* batch */ 1, settings, data);
// Upload the initial guess into sqp.get_storage(), then run the captured graph.
sqp.run(stream);
```

[`applications/astrodynamics/solve_orbit_instance.cu`](../applications/astrodynamics/solve_orbit_instance.cu) shows
initial-guess setup, graph capture, and iteration history readout. External CMake projects can add this repository via
`add_subdirectory` and link against `sre_legendre`.

[`CpuNewtonSqp`](sre/cpu/sqp/cpu_newton_sqp.hpp) runs the same problem definition in host memory across a pool
of worker threads.

```cpp
const HostLegendre legendre(stages, /* rho */ 2);
cpu::CpuNewtonSqp<MyProblem, 2, 16, /* lattice */ float> sqp(
    legendre.geometry(), legendre.tables(), /* batch */ 1, settings, data, /* threads */ 4);
sqp.run();
```

## One Mathematical Text Across Languages and Devices

GPU warps and CPU vector registers execute the same C++20 header text under [`include/sre/`](sre), differing
only in how a `Team` maps lanes to hardware and how a mapping dispatches independent node or view loops. Python
executes that C++20 solver directly rather than reimplementing it. The wheel ships the headers, and NVRTC or the system
C++ compiler builds the exact phases of Algorithm 3 at runtime for each problem dimension and target device. Adding a
field to `SqpSettings::forEachSetting` exposes a new solver option automatically, and registering a buffer in
`listFields` inside [`include/sre/recording/list_fields.hpp`](sre/recording/list_fields.hpp) makes it
accessible from Python by name. As verified in [`tests/solver/`](../tests/solver) and [`tests/cpu/`](../tests/cpu), each
runtime-compiled solver produces the same iterates, bit for bit, as its ahead-of-time counterpart, `NewtonSqp` on the
GPU and `CpuNewtonSqp` on the CPU.

## Scaling in State Dimension

High-dimensional systems execute the same solver phases on wider teams, sized from the state dimension `N` in
[`team_width.hpp`](sre/team/team_width.hpp) and [`banded_view_team.cuh`](sre/banded/banded_view_team.cuh). View
condensation fits in a single warp up to 16 states (for `rho <= 2`), while node kernels and temporal scans stay within
a warp up to 32 states. Larger systems span a multi-warp thread block (`include/sre/team/team_block_*.cuh`),
multiplying, inverting, and counting inertia in registers while staging panels through shared memory. On the CPU, large
single-problem solves also distribute their W-transforms, chunked temporal scans, and node loops across the worker
threads.

One GPU thread block inverts matrices up to 256 rows in single precision and 160 rows in wider scalars. Because
rational-chart inversion factors `N × N` double-precision blocks while superblock condensation pivots on
`N * max(1, rho - 1)` rows, the GPU supports up to 160 states for `rho <= 2`. For `rho > 2`, the GPU cap becomes
`256 / (rho - 1)` states with a single-precision lattice and `160 / (rho - 1)` in wider precisions, while the CPU
backend imposes no state-dimension limit. Single-precision lattice and Krylov fields (`LatticeReal = float`,
`K = float`) suit real-time receding-horizon control at high state counts.

## Reading the Code Alongside the Paper

To read the mathematics in code before navigating CUDA teams and graph capture, start with the one-page NumPy
implementations of Sections II through V in [`collocation.py`](../paper/figures/collocation.py) and
[`scalar_regulator.py`](../paper/figures/scalar_regulator.py). From there, follow the paper's three algorithms through
Algorithm 1 in [`spectral_riccati.cuh`](sre/riccati/spectral_riccati.cuh) and
[`spectral_riccati_solve.cuh`](sre/riccati/spectral_riccati_solve.cuh), Algorithm 2 and the rational gain chart (49)
in [`banded_spectral_riccati.cuh`](sre/banded/banded_spectral_riccati.cuh),
[`lattice_phases.cuh`](sre/lattice/lattice_phases.cuh), and [`chart_phases.cuh`](sre/gains/chart_phases.cuh), and
Algorithm 3 in [`newton_step.cuh`](sre/sqp/newton_step.cuh) and [`newton_sqp.cuh`](sre/sqp/newton_sqp.cuh).

Five implementation choices go beyond what appears in the paper's text. First, instead of storing the unsymmetric
Hamiltonian `H` of (17) and return-path matrix `G_k` of (25) directly (calligraphic `H` and `G_k` in the paper,
distinct from the nodal constraint blocks `G^x, G^u` of (5)), the Riccati headers work with the symmetric matrices
`-H J` and `J G_k`. Inside [`RiccatiKalmanStep`](sre/riccati/spectral_riccati.cuh), we factor `Q_hat^{-1}` out of the
Kalman update (22g)–(22i) so we can handle singular or indefinite `Q_hat` from unpenalized states or exact Hessians, and
in [`BandedSpectralRiccati`](sre/banded/banded_spectral_riccati.cuh) we group oscillatory modes into superblocks of
width `max(1, rho - 1)` so banded time variation (42)–(45) stays block-tridiagonal.

Second, while Algorithm 2 in the paper sweeps every view from a given depth `s_j`,
[`depth_certificate.cuh`](sre/banded/depth_certificate.cuh) and [`depth_bound.hpp`](sre/banded/depth_bound.hpp) can
certify a shallower truncation depth on gentle views using an upward-rounded FP32 M-matrix backward-error bound after
diagonal symplectic balancing. Third, to globalize Newton–Krylov SQP on nonconvex problems with indefinite Lagrangian
Hessians, [`morse_index.cuh`](sre/lattice/morse_index.cuh) counts each view's Haynsworth inertia contribution to the
reduced-Hessian Morse index, [`shift.cuh`](sre/sqp/shift.cuh) regularizes `Q` and `R` until that index reaches zero,
and [`filter.cuh`](sre/sqp/filter.cuh) accepts trial steps through a Wächter–Biegler filter line search with
feasibility restoration.

Fourth, on throughput GPUs with throttled FP64 units, [`double_float.hpp`](sre/linalg/double_float.hpp) supplies
~48-bit float-pair arithmetic for line search, optional lattice sweeps, and the 1D fast multipole Hale–Townsend
transform in [`src/legendre/fast/`](../src/legendre/fast) used above 2,048 stages. Fifth, every solver phase is written
against [`IsMapping`](sre/mapping/mapping.hpp) so the same code runs as device-wide grid launches, persistent
per-problem block or cluster kernels, AVX2 worker-thread loops, or a single-thread NVRTC dry run in
[`LaunchRecorder`](sre/recording/launch_recorder.cuh) that records the CUDA Graph at runtime.

## From the Paper to the Code

Headers under [`include/sre/`](sre) follow the progression of the paper from Legendre quadrature to
Newton–Krylov SQP.

| Paper | Code |
|---|---|
| Legendre integration matrix (8) and Jacobi matrix (41) | [`include/sre/legendre/legendre_constants.hpp`](sre/legendre/legendre_constants.hpp) |
| Dense and fast W-transforms and local view projection | [`include/sre/legendre/legendre_transform.hpp`](sre/legendre/legendre_transform.hpp), [`src/legendre/`](../src/legendre) |
| Spectral Riccati Equations (22) and Hamiltonian resolvent (26) | [`include/sre/riccati/spectral_riccati.cuh`](sre/riccati/spectral_riccati.cuh), [`include/sre/riccati/return_path.cuh`](sre/riccati/return_path.cuh) |
| Algorithm 1, the Spectral Riccati Recursion | [`include/sre/riccati/spectral_riccati_solve.cuh`](sre/riccati/spectral_riccati_solve.cuh) |
| Folding banded time variation across degrees (42)–(45) | [`include/sre/banded/banded_spectral_riccati.cuh`](sre/banded/banded_spectral_riccati.cuh), [`include/sre/banded/cross_elimination.cuh`](sre/banded/cross_elimination.cuh) |
| Local view projections (46) | [`include/sre/lattice/view_stencil.cuh`](sre/lattice/view_stencil.cuh), [`include/sre/lattice/view_fields.cuh`](sre/lattice/view_fields.cuh) |
| Opposing Riccati and Kalman recursions in time (48) | [`include/sre/lattice/scan_policies.cuh`](sre/lattice/scan_policies.cuh), [`include/sre/scan/`](sre/scan) |
| Per-residual affine scans (Algorithm 2, lines 8–12) | [`include/sre/lattice/affine_sweep.cuh`](sre/lattice/affine_sweep.cuh) |
| Algorithm 2, the Spectral Riccati lattice | [`include/sre/lattice/lattice_phases.cuh`](sre/lattice/lattice_phases.cuh), [`include/sre/lattice/spectral_riccati_lattice.cuh`](sre/lattice/spectral_riccati_lattice.cuh) |
| Dual Hamiltonian charts and rational HJB gains (35), (49) | [`include/sre/gains/chart_phases.cuh`](sre/gains/chart_phases.cuh), [`include/sre/gains/rational_chart.cuh`](sre/gains/rational_chart.cuh), [`include/sre/gains/chart_queries.cuh`](sre/gains/chart_queries.cuh), [`include/sre/gains/gain_table.hpp`](sre/gains/gain_table.hpp) |
| Spectral feedback policy (38) | [`applications/quadrotor/controller/feedback_policy.hpp`](../applications/quadrotor/controller/feedback_policy.hpp), [`python/spectral_riccati/policy.py`](../python/spectral_riccati/policy.py) |
| Global collocation operator (51) | [`include/sre/collocation/collocation_operator.cuh`](sre/collocation/collocation_operator.cuh) |
| Right-preconditioned FGMRES from the initial sweep (52) | [`include/sre/krylov/fgmres.cuh`](sre/krylov/fgmres.cuh) |
| Algorithm 3, Spectral Newton–Krylov SQP | [`include/sre/sqp/newton_step.cuh`](sre/sqp/newton_step.cuh), [`include/sre/sqp/newton_sqp.cuh`](sre/sqp/newton_sqp.cuh) |
| Sections II–V in standalone NumPy (Figs. 1 and 2) | [`paper/figures/collocation.py`](../paper/figures/collocation.py), [`paper/figures/scalar_regulator.py`](../paper/figures/scalar_regulator.py) |

The production extensions summarized above live in the headers below.

| Production solver layer | Code |
|---|---|
| Certified adaptive view truncation and symplectic balancing | [`include/sre/banded/depth_certificate.cuh`](sre/banded/depth_certificate.cuh), [`include/sre/banded/depth_bound.hpp`](sre/banded/depth_bound.hpp), [`include/sre/banded/symplectic_balance.cuh`](sre/banded/symplectic_balance.cuh) |
| Reduced-Hessian Morse index and primal-dual inertia shifts | [`include/sre/lattice/morse_index.cuh`](sre/lattice/morse_index.cuh), [`include/sre/sqp/shift.cuh`](sre/sqp/shift.cuh) |
| Wächter–Biegler filter line search and feasibility restoration | [`include/sre/sqp/filter.cuh`](sre/sqp/filter.cuh), [`include/sre/sqp/line_search.cuh`](sre/sqp/line_search.cuh), [`include/sre/sqp/merit.cuh`](sre/sqp/merit.cuh) |
| Extended ~48-bit float-pair arithmetic and 1D-FMM transforms | [`include/sre/linalg/double_float.hpp`](sre/linalg/double_float.hpp), [`src/legendre/fast/`](../src/legendre/fast) |
| Mapped GPU/CPU execution and NVRTC graph recording | [`include/sre/mapping/`](sre/mapping), [`include/sre/cpu/mapping/`](sre/cpu/mapping), [`include/sre/recording/`](sre/recording) |

## Repository Layout

| Directory | Contents |
|---|---|
| [`include/sre/`](sre), [`src/legendre/`](../src/legendre) | Header-only solver layers and compiled quadrature and transform backends |
| [`include/sre/cpu/`](sre/cpu) | AVX2 row kernels, worker-thread pool, and host mapping for CPU execution |
| [`src/solver/`](../src/solver), [`python/`](../python) | Runtime solver compilation and Python package |
| [`examples/`](../examples) | Python orbital transfer, 1 kHz quadrotor MPC, and interactive notebook |
| [`applications/`](../applications) | Low-thrust orbital transfer solver and real-time quadrotor MPC library |
| [`tests/`](../tests), [`bench/`](../bench) | Oracle verification suite and component microbenchmarks |
| [`paper/`](../paper/README.md) | External baselines, 128-bit indirect shooting reference, archived logs, and figure scripts |
| [`environment/`](../environment/README.md) | Pinned dependency commits, install scripts, and Docker container |

## Tests

```bash
cmake -B build && cmake --build build && ctest --test-dir build
python3 -m pytest tests/python        # with the Python package installed
```
