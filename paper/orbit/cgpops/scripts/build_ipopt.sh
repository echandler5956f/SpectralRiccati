#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
ipopt_version=3.14.20
mumps_version=3.0.15
prefix=$root/third-party/install
mkl=${MKL_ROOT:-/opt/intel/oneapi/mkl/2026.1}
lapack="-L$mkl/lib -Wl,-rpath,$mkl/lib -lmkl_rt -lpthread -lm -ldl"
mkdir -p "$root/third-party/src"
cd "$root/third-party/src"
[ -d Ipopt ] || git clone -q --depth 1 -b "releases/$ipopt_version" https://github.com/coin-or/Ipopt.git
[ -d Mumps ] || git clone -q --depth 1 -b "releases/$mumps_version" https://github.com/coin-or-tools/ThirdParty-Mumps.git Mumps
[ -d Mumps/MUMPS ] || (cd Mumps && ./get.Mumps)
(mkdir -p Mumps/build && cd Mumps/build &&
    ../configure -q --prefix="$prefix" --with-lapack-lflags="$lapack" --with-metis-lflags="-lmetis" ADD_FFLAGS=-O3 ADD_CFLAGS=-O3 &&
    make -s -j6 && make -s install)
(mkdir -p Ipopt/build && cd Ipopt/build &&
    PKG_CONFIG_PATH="$prefix/lib/pkgconfig" ../configure -q --prefix="$prefix" --with-lapack-lflags="$lapack" \
        --disable-java --disable-sipopt --without-asl &&
    make -s -j6 && make -s install)
