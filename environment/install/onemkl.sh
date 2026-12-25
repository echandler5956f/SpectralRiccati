#!/bin/bash
source "$(dirname "$0")/common.sh"
key=/usr/share/keyrings/oneapi-archive-keyring.gpg
curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB | gpg --dearmor --yes -o "$key"
echo "deb [signed-by=$key] https://apt.repos.intel.com/oneapi all main" > /etc/apt/sources.list.d/oneAPI.list
apt-get update
apt-get install -y --no-install-recommends "intel-oneapi-mkl-devel-$onemkl_version"
