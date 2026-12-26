#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

# cuFFT is part of the pytorch module, not of the cuda module.
site_packages="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cufft="$site_packages/nvidia/cufft"

nvcc -O3 -std=c++17 -arch=sm_70 --shared \
    -Xcompiler -fPIC,-fopenmp,-mavx2,-mfma \
    -I"$cufft/include" solver.cu -o liblegacyflow.so \
    -lcublas -lgomp -Xlinker "$cufft/lib/libcufft.so.11" -Xlinker -rpath="$cufft/lib"
