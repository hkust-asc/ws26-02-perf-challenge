#!/usr/bin/env bash
set -euo pipefail

NVCC_BIN="$(command -v nvcc)"
CUDA_ROOT="${CUDA_HOME:-$(cd "$(dirname "$NVCC_BIN")/.." && pwd)}"
if [ -d "$CUDA_ROOT/targets/x86_64-linux/lib" ]; then
  CUDA_LIB="$CUDA_ROOT/targets/x86_64-linux/lib"
else
  CUDA_LIB="$CUDA_ROOT/lib64"
fi

g++ -O3 -march=native -fPIC -std=c++17 -pthread -c osoo_host.cpp -o osoo_host.o
nvcc -O3 -arch=sm_70 -std=c++17 -Xptxas=-v \
  -Xcompiler "-O3 -fPIC -pthread" -c osoo_cuda.cu -o osoo_cuda.o
nvcc -shared -arch=sm_70 osoo_host.o osoo_cuda.o -lcublas \
  -Xcompiler "-pthread" \
  -Xlinker -rpath,"$CUDA_LIB" \
  -o _osoo_flow.so
rm -f osoo_host.o osoo_cuda.o
