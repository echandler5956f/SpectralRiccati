# CGPOPS Collocation Baseline

This directory produces the "CGPOPS" entries in Table I and Fig. 3. It solves the single-phase 775.6-revolution
orbital transfer on fixed Legendre–Gauss–Radau meshes in CGPOPS [20], using either 50-point intervals or one global
polynomial with that cap lifted. All resulting nonlinear programs are solved on the CPU with IPOPT and MUMPS.

CGPOPS is licensed software and is not distributed here. This directory provides our orbital-transfer callbacks,
SHA-256 checksums for the CGPOPS release used in the paper, and the build and execution scripts, one of which lifts the
50-point interval cap in a local copy. Running this baseline requires your own licensed copy of CGPOPS.

## Building and Running

```bash
export CGPOPS_DIR=/path/to/CGPOPS-Release-2026
paper/orbit/cgpops/scripts/check_release.sh     # Verify checksums of the CGPOPS release
paper/orbit/cgpops/scripts/build_ipopt.sh       # Build IPOPT 3.14.20 and MUMPS 3.0.15 with oneMKL into third-party/
paper/orbit/cgpops/scripts/prepare_cgpops.sh    # Create the patched global-degree copy under third-party/

cmake -B build -DSRE_PAPER_PARTS=cgpops -DCGPOPS_DIR=$CGPOPS_DIR
cmake --build build --target solve_orbit_cgpops_stock solve_orbit_cgpops_global
paper/orbit/cgpops/scripts/run.sh stock 24 82 50 1e-6      # <mode> <mem_cap_GiB> <intervals> <points> <tol>
paper/orbit/cgpops/scripts/summary.py build/cgpops-runs/stock/tol1e-6/*.log
```

`run.sh` binds each solve to CPU cores 0–7 with eight BLAS threads inside a `systemd` scope enforcing a hard memory
limit, so out-of-memory runs terminate cleanly in isolation. The table below summarizes the recorded runs at IPOPT
tolerance `1e-6`.

| Mesh | Points | Solve [s] | Objective |
|---|---|---|---|
| 82 intervals of 50 | 4,100 | 98.3 | 2.5444698311329094e-04 |
| 164 intervals of 50 | 8,200 | 55.8 | 2.5350673309795194e-04 |
| 1 interval of 256 | 256 | 3.6 | 1.2170191177742393e-04 |
| 1 interval of 512 | 512 | 15.1 | 1.3559980221470626e-04 |
| 1 interval of 1,024 | 1,024 | 214.1 | 1.4920748868276683e-04 |

Against the true optimum `2.535084846690e-04`, the global LGR grids that fit in memory under MUMPS are far too coarse
for 775.6 revolutions.

Logs of `stock` runs at 50 points per interval end with exit status 134 after IPOPT finishes. Once IPOPT returns its
optimum and runtime, CGPOPS attempts a mesh-error estimate at 51 points, which is absent from the stock quadrature
tables. `run.sh` notes this on the final line of the log.
