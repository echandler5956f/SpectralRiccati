# Chebyshev–Birkhoff Pseudospectral Baseline

This directory produces the "Birkhoff" entries in Table I and Fig. 3. It solves the 775.6-revolution low-thrust orbital
transfer on a single global Chebyshev grid of `N = 2^k` intervals by the method of Javeed et al. [19]. Because [19]
provides no source code, we implement their method in C++ and CUDA. A Trilinos ROL composite-step SQP loop drives GPU
discrete cosine transforms, batched CUDA linear algebra, and GMRES preconditioned by the Birkhoff operator.

## Building and Running

In addition to CUDA, this target requires BLASFEO (in `/opt/blasfeo`, or set via `-DBLASFEO_INCLUDE_DIR` and
`-DBLASFEO_LIBRARY`) and Intel oneMKL (`$MKLROOT` or `/opt/intel/oneapi/mkl/latest`) for its FFTW3 host transform
interface.

```bash
cmake -B build -DSRE_PAPER_PARTS=birkhoff
cmake --build build --target solve_orbit_transfer
taskset -c 8-23 build/paper/orbit/birkhoff/solve_orbit_transfer 16 history.csv
```

The first argument is the grid exponent `k`, and the optional second argument writes the iteration trace to CSV with 17
significant digits. The solver prints its composite-step SQP table followed by the final objective, solve time without
setup, and incremental peak GPU memory. The table below summarizes the runs recorded on the RTX 5090 Laptop GPU.

| `k` | SQP iterations | KKT solves | GMRES steps | Solve [s] | Peak memory [GiB] |
|---|---|---|---|---|---|
| 14 | 31 | 458 | 11,246 | 1,361.7 | 1.1 |
| 15 | 38 | 619 | 15,345 | 644.5 | |
| 16 | 36 | 552 | 12,468 | 566.8 | 4.1 |
| 17 | 25 | 342 | 8,160 | 776.3 | |
| 18 | 32 | 466 | 11,306 | 1,396.4 | 12.3 |

Exponents `19` and `20` exceed 24 GB of VRAM. Preconditioning the collocation constraints alone leaves the surrounding
optimality system poorly conditioned, keeping GMRES counts in the hundreds per KKT solve.

## Reproducing Iterations to the Last Digit

Because the KKT systems are ill-conditioned, a single-ulp difference can branch onto a nearby trust-region path with a
different iteration count and the same six-digit objective. [`compare_history.py`](compare_history.py) compares a run
against the archived trace in all 17 digits and names the iteration where they part.

```bash
python3 compare_history.py 16 history.csv
```

Built against the original libraries on the benchmark laptop, this program repeats every digit of all five grids. Under
a fresh [`environment/`](../../../environment/README.md) build on the same machine, it repeats `k = 14, 15, 17, 18`
identically. At `k = 16` initial heap layout steers iteration 29 onto an adjacent path of 37 iterations, 578 KKT
solves, and 13,272 GMRES steps (`J* = 2.5350851957e-04` against `2.5350862359e-04`). Work buffers
in `MeritWork` and `TangentialStep::compute` preserve the allocation order needed by the archived path.

Bitwise agreement also requires matching floating-point contractions. The benchmark used GCC 13.3 with
`-O3 -march=native` on an AVX2/FMA CPU alongside the pinned BLASFEO, oneMKL, and cuFFT builds. Step-length norms use
explicit `std::fma`, and fused contractions are disabled in
[`kkt/hessenberg_least_squares.cpp`](kkt/hessenberg_least_squares.cpp).

## Directory Layout

| Directory | Contents |
|---|---|
| [`linalg/`](linalg) | Host vectors and stage-wise matrix blocks in BLASFEO storage |
| [`grid/`](grid) | Chebyshev–Gauss–Lobatto grid, DCT-I wrapper, and Birkhoff integration operators |
| [`transfer/`](transfer) | Low-thrust orbital dynamics, objective, derivatives, and cold start |
| [`kkt/`](kkt) | GPU augmented-KKT operator, Birkhoff preconditioner, and GMRES solver |
| [`sqp/`](sqp) | Composite-step trust-region SQP loop and merit model |
| [`tests/`](tests) | Operator, derivative, and dense-factorization verification tests |
