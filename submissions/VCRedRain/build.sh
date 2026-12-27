#!/usr/bin/env bash
# LF_FLAGS can hold tuning overrides, e.g. LF_FLAGS="-DLF_TIME_BLOCK=6 -DLF_TILE_H=80".
set -euo pipefail
cuda_root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
nvcc -O3 -std=c++17 -arch=sm_70 --shared -Xcompiler -fPIC,-O3,-march=native,-fopenmp ${LF_FLAGS:-} \
  kernel.cu -o libkernel.so -lcublas -lgomp -Xlinker -rpath -Xlinker "$cuda_root/lib64"
