<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="media/hero-still.webp">
  <img src="media/hero.webp" width="100%" alt="Spectral Riccati Equations, showing the complex-plane phase portrait of the rational feedback gain across 24 Gauss–Legendre stages with maximum gain error below 1e-14.">
</picture>

<p align="center">
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#feedback-gains">Feedback gains</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="examples">Examples</a> &nbsp;·&nbsp;
  <a href="#c">C++</a> &nbsp;·&nbsp;
  <a href="#reproducing-the-paper">Benchmarks</a>
</p>

`spectral-riccati` is a C++20 and Python library for nonlinear optimal control on GPUs and CPUs, implementing *The
Spectral Riccati Equations of Optimal Control* by Ethan Chandler and Guanrui Li. Piecewise shooting factors a horizon
in O(N) time by splitting it into N segments joined by state continuity alone. Trajectory derivatives remain
discontinuous across segments, capping accuracy at algebraic convergence. Global Gauss–Legendre collocation represents
the entire trajectory as a single polynomial for spectral accuracy, yet couples all s stages into a dense O(s³)
optimality system in temporal coordinates.

Expressing that global polynomial in shifted Legendre coordinates eliminates the O(s³) bottleneck. On time-invariant
subproblems, the complete Gauss–Legendre optimality system is block-tridiagonal in polynomial degree. Dynamic
programming in degree yields the *Spectral Riccati Equations* (SRE), an O(s) Hamiltonian recursion coupling a regulator
Riccati step and a Kalman filter update at every degree. Pairing the backward regulator with the forward filter recovers
continuous-time Hamilton–Jacobi–Bellman (HJB) feedback gains superexponentially fast. When the problem data vary in
time, folding local variation across the Gauss nodes forms the *Spectral Riccati lattice*, an optimal continuous-time
preconditioner for collocation. Inside Newton–Krylov SQP, inner GMRES counts shrink as s grows and vanish past a finite
stage count, so higher accuracy can make nonlinear solves *faster*.

<img src="media/results.svg" width="100%" alt="Benchmark comparisons on an NVIDIA GeForce RTX 5090 Laptop GPU, showing SRE 4,840 times faster than Birkhoff pseudospectral collocation on the 775.6-revolution orbital transfer and 64,900 times more accurate than Crocoddyl on 1 kHz closed-loop quadrotor flight.">

<p align="center"><sub>Both benchmarks run the same GPU solver on an NVIDIA GeForce RTX 5090 Laptop GPU. On the
775.6-revolution low-thrust orbital transfer (left), SRE solves 65,536 stages in 0.117 s compared with 566.8 s at
Birkhoff's fastest grid and scales to 4,194,304 stages in 6.55 s. In 1 kHz closed-loop quadrotor flight (right),
increasing s from 16 to 128 reduces position RMSE to 2.86 nm and median solve time to 0.75 ms.</sub></p>

## Quickstart

```bash
pip install "spectral-riccati[gpu]"     # NVIDIA GPU, no CUDA Toolkit needed
pip install spectral-riccati            # CPU only
```

A `Problem` states continuous-time dynamics and costs in standard NumPy operations, differentiates them symbolically,
and compiles a native solver for the target device. The example below solves a 775.6-revolution low-thrust spiral from
radius r = 1 to r = 6 on a single global polynomial, initialized by integrating the dynamics at `u = 0`.

```python
import numpy as np
import spectral_riccati as sre

T, thrust = 12_000, 5e-5

def dynamics(x, u):
    r, vr, vt, theta = x
    return [vr, vt**2 / r - 1 / r**2 + thrust * np.sin(u[0]),
            -vr * vt / r + thrust * np.cos(u[0]), vt / r]

transfer = sre.Problem(
    states=4, controls=1, dynamics=dynamics,
    running_cost=lambda x, u: 0.1 / T * (1 - np.cos(u[0])),
    terminal_cost=lambda x: ((x[0] / 6 - 1)**2 + x[1]**2 + (np.sqrt(6) * x[2] - 1)**2) / 2)

start = [1, 0, 1, 0]
coast = sre.rollout(transfer, start, T)
for stages in (2**12, 2**14, 2**20):
    # Fine grids converge in 0-1 GMRES steps, avoiding the memory cost of a 50-vector basis.
    restart = 50 if stages <= 2**16 else 4
    solution = sre.solve(transfer, start, T, stages, guess=coast, krylov_cycle_length=restart)
    ms, J = 1e3 * solution.solve_seconds, solution.objective
    print(f"{stages:>9,} stages {ms:6.0f} ms   J = {J:.9e}   Krylov {solution.krylov_steps}")
```

```
    4,096 stages     90 ms   J = 2.542754879e-04   Krylov [ 4 18 12 16 14 15]
   16,384 stages     58 ms   J = 2.535084848e-04   Krylov [1 2 2 2 2 2]
1,048,576 stages   1657 ms   J = 2.535084848e-04   Krylov [0 0 0 0 0 0]
```

At 4,096 stages (5.3 nodes per revolution), the solve takes 90 ms and attains two digits of the optimal objective
J* = 2.535084846690e-4. Raising the polynomial degree to 16,384 stages reduces wall time to 58 ms while recovering nine
digits of J*. Sequential quadratic programming (SQP) converges in six full Newton steps on all three grids, and
`krylov_steps` records the inner GMRES iterations per linearized subproblem. Because the Spectral Riccati lattice
preconditions the collocation operator more accurately as s increases, total GMRES iterations fall from 79 at 4,096
stages to 11 at 16,384. At 1,048,576 stages, the initial lattice sweep satisfies the 10<sup>−7</sup> relative residual
tolerance directly on all six subproblems.

## Feedback Gains

Alongside the optimal trajectory, `sre.solve` returns `solution.policy`, a continuous-time feedback law defined across
the entire horizon. Approximating the feedback gain by a single polynomial might seem natural when the state and control
are polynomials, yet even a strictly convex time-invariant regulator can develop poles in complex time. Although the
state-costate Hamiltonian flow is entire, the Riccati matrix P(t) projects its Lagrangian subspace onto state space and
blows up wherever that projection loses rank in complex time. These *complex conjugate points* lie off the real horizon
yet bound the ellipse of analyticity, capping every polynomial gain approximation at a fixed geometric rate. SRE avoids
interpolating P(t) directly by combining the backward regulator with a forward Kalman filter covariance into bounded,
entire dual coordinates at the Gauss nodes. Taking the quotient of their polynomial interpolants yields a rational gain
whose denominator places poles on the conjugate points, achieving superexponential convergence.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="media/race-still.webp">
  <img src="media/race.webp" width="100%" alt="Complex-plane phase portraits comparing the exact HJB gain on a convex scalar regulator against Spectral Riccati Equations, a polynomial interpolant, and multiple shooting from 2 to 24 stages, with SRE reaching error below 1e-14 at 24 stages.">
</picture>

<p align="center"><sub>Feedback gain in the complex time plane on a convex scalar regulator from s = 2 to 24 stages,
with maximum uniform error on [0, 1] reported below each panel. Hue indicates phase, contours step by powers of two in
magnitude, and open circles mark the two complex conjugate points off the real axis. Piecewise shooting fractures
analyticity into vertical strips, and polynomial interpolation stalls before the twin poles. The SRE rational chart
places denominator poles on those singularities.</sub></p>

```python
u = solution.policy(t, x)               # closed loop at any time and any measured state
K = solution.policy.gain(t)             # the gain itself, anywhere on the horizon

controller = sre.Controller(problem, horizon, stages=64)
policy = controller.plan(t, x, reference)     # one SQP step from the previous plan
```

For real-time receding-horizon control, `sre.Controller` warm-starts each cycle from the shifted polynomial of the
previous plan and executes one Newton–Krylov SQP step. We evaluate it on a simulated 3D rigid-body quadrotor with smooth
softplus control limits, replanning a 1 s horizon at 1 kHz with 10 kHz rational HJB feedback along an aggressive
Lissajous reference. At 16 stages, a median of two GMRES steps per tick gives a 0.89 ms solve time. Raising the
resolution to 128 stages eliminates Krylov corrections on 97.9% of ticks, reducing median solve time to 0.75 ms and
position RMSE to 2.86 nm. Discontinuous derivatives across shooting segments stall Crocoddyl at 0.186 mm in 4.92 ms and
Acados at 1.42 mm in 8.87 ms. At 128 stages, SRE reduces position error by 64,900× and 494,000× while running 7× and 12×
faster.

<img src="media/flight-gain.webp" width="100%" alt="Feedback gain from lateral body velocity to thrust on the hardest turn of the simulated quadrotor flight, showing complex-time phase portraits above and the real-horizon trace below for the exact HJB gain, SRE at 128 stages, Crocoddyl at 20 intervals, and Acados at 20 intervals.">

<p align="center"><sub>Feedback gain from lateral body velocity to thrust (N s/m) on the sharpest turn of the 1 s
Lissajous horizon, continued into complex time (top) above its real-axis trace on [0, 1] (bottom). Each 0.75 ms SRE
solve recovers the continuous-time HJB gain on [0, 1] and resolves its off-axis poles and branch cuts in another 0.1 ms.
Piecewise shooting fractures the gain into vertical strips.</sub></p>

## Capabilities

| Capability | Interface |
|---|---|
| **Batched solves** | `sre.solve(problem, initial_states, ...)` solves a batch of initial states in parallel, one per row |
| **Receding-horizon MPC** | `sre.Controller(problem, horizon, stages).plan(t, x)` advances a receding horizon with one SQP step per tick |
| **Time-varying data** | `sre.Problem(..., parameters=q)` samples a q-dimensional signal `p(t)` along the nodes and endpoint |
| **Actuator limits** | `sre.softplus_barrier(u, lower, upper)` adds a smooth softplus box barrier on controls to the running cost |
| **Continuation** | `sre.solve(..., guess=solution)` resamples a primal-dual solution onto any stage count or sharper barrier |
| **CPU execution** | `sre.solve(..., device="cpu", threads=8)` runs the same solver on AVX2 worker threads up to 2,048 stages |
| **Direct solver access** | `sre.Solver` exposes all C++ solver settings, precision options, and zero-copy device arrays |

The Python package runs on Linux. Each new problem compiles to native device or host kernels in under a minute on first
use and is cached on disk. GPU execution requires a Turing or newer NVIDIA GPU with driver 580 or newer, using bundled
CUDA runtime wheels with no local CUDA Toolkit installation. CPU execution requires an x86-64 processor with AVX2 and a
system C++20 compiler. On small grids where GPU kernel-launch latency exceeds arithmetic cost, four CPU cores replan the
16-stage quadrotor in 0.31 ms. Complete examples are provided in [`orbit_transfer.py`](examples/orbit_transfer.py),
[`quadrotor_tracking.py`](examples/quadrotor_tracking.py), and
[`spectral_riccati.ipynb`](examples/spectral_riccati.ipynb).

## How It Works

An s-stage Gauss–Legendre collocation scheme represents the state and control on one global polynomial, but in nodal
Lagrange coordinates its Butcher integration matrix is dense. Every stage equation couples to all others, direct
factorization scales as O(s³), and the absence of Markovian structure precludes a Riccati recursion in time. Hairer and
Wanner's W-transform expresses the stage equations in shifted orthonormal Legendre polynomials ordered by degree.
Integration becomes tridiagonal because the integral of mode k ≥ 1 projects solely onto degrees k − 1 and k + 1. Stiff
ODE solvers have exploited that tridiagonal Jacobian structure for decades, yet stiff integration involves neither an
objective nor costates. In optimal control, changing coordinates helps only when the surrounding variational terms
preserve that sparsity. By Parseval's identity, the W-transform maps the quadrature-weighted running cost into an
unweighted block-diagonal Hessian across degrees. Every oscillatory mode k ≥ 1 integrates to zero across the horizon, so
both the initial state and the terminal cost enter only the degree-0 mean mode. Time-invariant subproblems collapse into
a block-tridiagonal KKT system in polynomial degree. Chebyshev collocation admits no such tridiagonal structure in any
basis.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="media/collapse-still.webp">
  <img src="media/collapse.webp" width="100%" alt="Animation of the W-transform mapping a 10-stage linear time-invariant Gauss–Legendre optimality matrix from dense O(s³) coupling in nodal Lagrange polynomials L1 through L10 to block-tridiagonal O(s) coupling in shifted Legendre polynomials P0 through P9.">
</picture>

<p align="center"><sub>Transforming a 10-stage time-invariant optimality matrix from nodal Lagrange polynomials (L₁
through L₁₀) to shifted Legendre polynomials (P₀ through P₉) converts dense O(s³) stage coupling into a
block-tridiagonal O(s) chain. Dynamics blocks A and B couple adjacent degrees, running-cost blocks Q and R remain
diagonal, and the terminal Hessian Qf enters only the mean mode P₀.</sub></p>

Generic block elimination could factor this tridiagonal chain in O(s) operations, but its pivots would carry no
variational meaning for feedback control. Unlike Markovian shooting, where decisions at step k cannot alter constraint
k − 1, Legendre integration couples consecutive degrees in both directions. Degree k − 1 supplies an incoming
*forward-feed* state to degree k, whereas integrating degree k + 1 subtracts higher-degree velocity from degree k
through a non-causal *back-feed*. Dualizing that reverse coupling via a Legendre–Fenchel transform replaces the primal
velocity with its conjugate costate, turning the Lagrangian running cost into a continuous-time Hamiltonian. Dynamic
programming from degree s − 1 down to 0 becomes a min–max saddle recursion on 2n-dimensional phase space. At each
degree, condensing higher modes updates an effective 2n × 2n Hamiltonian through a regulator Riccati step coupled with a
Kalman filter update. Whereas classical duality separates regulation and filtering into backward and forward time,
non-causal integration intertwines them at every polynomial degree in the Spectral Riccati Equations.

When dynamics and costs vary along the horizon, multiplication by the problem data no longer commutes with integration,
recoupling the polynomial degrees. Between adjacent Gauss–Legendre nodes, however, smooth data vary gently enough for a
few local Legendre modes to capture the change. Without splitting the global polynomial, we project the linearized
Hamiltonian onto all s + 1 inter-node *views* and fold every view downward in degree in parallel. Across the nodes,
causality separates the recursion back into time. Parallel O(log s) scans propagate the regulator backward from T and
the Kalman filter forward from 0 to form the *Spectral Riccati lattice*. The lattice supplies both the time-varying
rational HJB policy and a right preconditioner for Newton–Krylov SQP whose collocation residual decays as O(1/s²),
matching exact continuous-time integration. Outer SQP counts stay invariant to s, while inner GMRES iterations shrink
with resolution and vanish on fine grids.

## C++

GPU warps and AVX2 vector lanes execute the same C++20 header templates alongside a small compiled library for
Gauss–Legendre quadrature and fast Legendre transforms, with no external linear-algebra dependencies. From Python, each
problem compiles those same headers at runtime and reproduces the ahead-of-time C++ iterates bit for bit on the same
device. [`include/`](include/README.md) documents compile-time problem definitions, CUDA Graph capture, and the headers
corresponding to the main equations and algorithms of the paper.

```bash
cmake -B build && cmake --build build --target solve_orbit
build/applications/solve_orbit 22          # 4,194,304 stages
```

## Reproducing the Paper

[`paper/`](paper/README.md) contains the benchmark harnesses, external baselines, 128-bit indirect shooting reference,
figure scripts, and archived logs for Tables I and II and Figures 1–4. Pinned dependency commits and container recipes
are documented in [`environment/`](environment/README.md). The `benchmarks` extra reruns Tables I and II from the
command line beside the archived logs and compiles the CGPOPS harness whenever a licensed copy is available.

```bash
pip install "spectral-riccati[benchmarks]"
python -m spectral_riccati_benchmarks table1
```

## Citation

```bibtex
@misc{chandler2027spectral,
  title  = {The Spectral Riccati Equations of Optimal Control},
  author = {Chandler, Ethan and Li, Guanrui},
  year   = {2027},
  note   = {Preprint}
}
```

Released under the [MIT License](LICENSE).
