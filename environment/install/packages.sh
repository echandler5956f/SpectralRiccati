#!/bin/bash
set -euo pipefail
apt-get update
apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl git gpg ninja-build \
    libeigen3-dev libgtest-dev libboost-all-dev \
    libassimp-dev liboctomap-dev \
    gfortran libmetis-dev patch pkg-config time wget \
    python3-matplotlib python3-numpy python3-scipy
