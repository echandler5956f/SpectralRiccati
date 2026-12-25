#!/bin/bash
# The Birkhoff baseline links a static Haswell AVX2 build of BLASFEO.
source "$(dirname "$0")/common.sh"
fetch blasfeo https://github.com/giaf/blasfeo.git "$blasfeo_commit"
build blasfeo -DCMAKE_INSTALL_PREFIX="${PREFIX:-/opt/blasfeo}" -DTARGET=X64_INTEL_HASWELL -DBUILD_SHARED_LIBS=OFF \
    -DBLASFEO_EXAMPLES=OFF
