#!/bin/bash
# Native BLASFEO micro-kernels and AVX HPIPM Riccati kernels replace the generic scalar fallback during benchmark builds.
source "$(dirname "$0")/common.sh"
fetch acados https://github.com/acados/acados.git "$acados_commit" external/blasfeo external/hpipm external/qpoases
build acados -DCMAKE_INSTALL_PREFIX="${PREFIX:-/opt/acados}" -DBLASFEO_TARGET=X64_AUTOMATIC -DHPIPM_TARGET=AVX \
    -DACADOS_WITH_QPOASES=ON -DACADOS_WITH_OPENMP=ON -DACADOS_NUM_THREADS=1
