# Software Environment

The GPU solver and its applications require only CUDA, a C++20 compiler, and CMake, while the CPU backend
(`-DSRE_BACKENDS=cpu`) requires only a C++20 compiler and CMake. The external baselines in Section VIII bring
additional libraries, and on long or ill-conditioned horizons a solver's trailing digits depend on how its linear
algebra stack was compiled. This directory pins the exact versions used for the paper and provides scripts to install
them natively or in a container.

| Component | Version or commit | Used by |
|---|---|---|
| Ubuntu | 24.04 | Base system |
| GCC | 13.3.0 | All targets |
| CUDA Toolkit | 13.4.2 (`nvcc` 13.4.92) | GPU backend, GPU applications, `birkhoff` |
| BLASFEO | `fb39d77a` (Haswell target) | `birkhoff` |
| Intel oneMKL | 2026.1 | `birkhoff`, `cgpops` |
| Acados | `198dac52` (host BLASFEO, AVX HPIPM) | `acados` |
| Crocoddyl, Pinocchio, Coal | `df21e153` (3.0.1), `bb565841` (3.7.0), `29a13335` (3.0.1) | `crocoddyl` |
| IPOPT, MUMPS | 3.14.20, 3.0.15 | `cgpops` (built in [`paper/orbit/cgpops`](../paper/orbit/cgpops/README.md)) |
| Eigen, GoogleTest, Boost, Assimp, OctoMap | Ubuntu 24.04 packages | Tests, `sre`, `acados`, `crocoddyl`, `shooting` |

[`versions.sh`](versions.sh) stores the pinned commit hashes. Built with these scripts on a clean Ubuntu 24.04 host
with the same processor, Acados and Crocoddyl fly the same `N = 40` lap as the paper's installation, bit for bit.

## Native Installation

Each script under [`install/`](install) installs one dependency group. Run only the scripts needed for the targets you
plan to build.

```bash
sudo environment/install/packages.sh       # Ubuntu packages
sudo environment/install/onemkl.sh         # Intel oneMKL into /opt/intel/oneapi
sudo environment/install/blasfeo.sh        # BLASFEO into /opt/blasfeo
sudo environment/install/acados.sh         # Acados into /opt/acados
sudo environment/install/crocoddyl.sh      # Coal, Pinocchio, and Crocoddyl into /usr/local
```

Set `PREFIX` to change the install prefix for the last three scripts, and set `JOBS` to control build parallelism.

## Container Build

```bash
docker build -t spectral-riccati environment
docker run --rm -it --gpus all -v "$PWD":/SpectralRiccati spectral-riccati
```

The image includes every dependency except CGPOPS, which requires a license and uses host `systemd` scopes to cap
per-run memory. The repository is mounted rather than copied, so configure and build inside the container with
`-DSRE_PAPER_PARTS="birkhoff;shooting;sre;acados;crocoddyl"`. GPU execution requires the NVIDIA Container Toolkit. On a
machine without an NVIDIA GPU, omit `--gpus all`, set a target architecture such as `-DCMAKE_CUDA_ARCHITECTURES=120`,
and run the CPU baselines.

Acados compiles BLASFEO for the host instruction set during image build, so build the image on the machine that will run
it. For accurate closed-loop flight latencies, build and run natively on an otherwise idle machine rather than inside a
container.

## Building the Python Wheels

[`build_wheels.sh`](build_wheels.sh) builds the `spectral-riccati` wheels and source distribution into `dist/` inside
the standard manylinux image, so they run on any Linux distribution with glibc 2.28 or newer.

```bash
docker run --rm -v "$PWD":/SpectralRiccati quay.io/pypa/manylinux_2_28_x86_64 \
    /SpectralRiccati/environment/build_wheels.sh
```

The `spectral-riccati-benchmarks` wheel bundles the baselines as installed on the build machine, so it builds on Ubuntu
24.04 and carries that system's glibc tag.

```bash
paper/orbit/cgpops/scripts/build_ipopt.sh
pip wheel ./paper --no-deps --wheel-dir dist
python3 -m wheel tags --remove --platform-tag manylinux_2_39_x86_64 dist/spectral_riccati_benchmarks-*-linux_x86_64.whl
```

`twine check dist/*` validates both packages, and `twine upload dist/*` publishes them.
