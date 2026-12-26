#!/usr/bin/env bash
set -euo pipefail

NVCC_BIN="$(command -v nvcc)"
CUDA_ROOT="${CUDA_HOME:-$(cd "$(dirname "$NVCC_BIN")/.." && pwd)}"
if [ -d "$CUDA_ROOT/targets/x86_64-linux/lib" ]; then
  CUDA_LIB="$CUDA_ROOT/targets/x86_64-linux/lib"
else
  CUDA_LIB="$CUDA_ROOT/lib64"
fi
GOMP_DIR="$(dirname "$(g++ -print-file-name=libgomp.so)")"

g++ -O3 -march=native -fopenmp -fPIC -std=c++17 -c host_transfer.cpp -o host_transfer.o
nvcc -O3 -arch=sm_70 -std=c++17 -Xcompiler "-O3 -march=native -fopenmp -fPIC" -c legacyflow.cu -o legacyflow.o
nvcc -shared -arch=sm_70 host_transfer.o legacyflow.o -lcublas \
  -Xcompiler "-fopenmp" \
  -Xlinker -rpath,"$CUDA_LIB" \
  -Xlinker -rpath,"$GOMP_DIR" \
  -o _legacyflow.so
rm -f host_transfer.o legacyflow.o
