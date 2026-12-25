#!/bin/bash
# Wheels built inside quay.io/pypa/manylinux_2_28_x86_64 run on every Linux distribution with glibc 2.28 or newer.
set -euo pipefail
cd "$(dirname "$0")/.."

curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo \
    -o /etc/yum.repos.d/cuda-rhel8.repo
dnf -y install cuda-minimal-build-13-4 cuda-nvrtc-devel-13-4 libcufft-devel-13-4
export PATH=/usr/local/cuda-13.4/bin:$PATH

# The stable ABI covers Python 3.12 and newer with one wheel, and a shared build directory compiles the GPU code once.
for python in cp310-cp310 cp311-cp311 cp312-cp312; do
    "/opt/python/$python/bin/pip" wheel . --no-deps --wheel-dir /tmp/wheels --config-settings build-dir=/tmp/build
done

# NVIDIA's Python wheels supply the CUDA libraries at run time.
auditwheel repair /tmp/wheels/*.whl --wheel-dir dist \
    --exclude "libcudart.so.*" --exclude "libcufft.so.*" --exclude "libnvrtc.so.*"
uv build --sdist --out-dir dist
