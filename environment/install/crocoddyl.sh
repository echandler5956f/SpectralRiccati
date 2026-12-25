#!/bin/bash
source "$(dirname "$0")/common.sh"
prefix=${PREFIX:-/usr/local}
options=(-DCMAKE_INSTALL_PREFIX="$prefix" -DCMAKE_PREFIX_PATH="$prefix" -DBUILD_PYTHON_INTERFACE=OFF
    -DBUILD_TESTING=OFF)
fetch coal https://github.com/coal-library/coal.git "$coal_commit" cmake
# Pinocchio still resolves collision targets through legacy HPP-FCL CMake aliases.
build coal "${options[@]}" -DCOAL_BACKWARD_COMPATIBILITY_WITH_HPP_FCL=ON
fetch pinocchio https://github.com/stack-of-tasks/pinocchio.git "$pinocchio_commit" cmake
build pinocchio "${options[@]}" -DBUILD_WITH_COLLISION_SUPPORT=ON -DBUILD_WITH_URDF_SUPPORT=OFF
fetch crocoddyl https://github.com/loco-3d/crocoddyl.git "$crocoddyl_commit" cmake
build crocoddyl "${options[@]}" -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARK=OFF -DBUILD_WITH_IPOPT=OFF \
    -DBUILD_WITH_MULTITHREADS=ON -DBUILD_WITH_NTHREADS=1
