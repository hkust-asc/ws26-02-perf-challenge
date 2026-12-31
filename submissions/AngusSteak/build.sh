#!/usr/bin/env bash
# Extra nvcc flags can be passed through LF_FLAGS, e.g. LF_FLAGS="-DXFER64 -DTILE_K=0"
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
cuda_root="$(dirname "$(dirname "$(command -v nvcc)")")"
tmp="$(mktemp -d ./build.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT
g++ -O3 -march=native -std=c++17 -fPIC -fopenmp -c host.cpp -o "$tmp/host.o"
nvcc -O3 -std=c++17 -arch=sm_70 --shared -Xcompiler -fPIC ${LF_FLAGS:-} \
  kernel.cu "$tmp/host.o" -o "$tmp/libkernel.so" -lcublas -lgomp \
  -Xlinker -rpath -Xlinker "$cuda_root/lib64"
mv -f "$tmp/libkernel.so" libkernel.so
