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
PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
NP_INC="$(python3 -c 'import numpy; print(numpy.get_include())')"

g++ -O3 -march=native -fopenmp -fPIC -std=c++17 -c host_transfer.cpp -o host_transfer.o
g++ -O3 -march=native -fPIC -std=c++17 -I"$PY_INC" -I"$NP_INC" -c pywrap.cpp -o pywrap.o
nvcc -O3 -arch=sm_70 -std=c++17 -Xcompiler "-O3 -fopenmp -fPIC" -c legacyflow.cu -o legacyflow.o
nvcc -shared -arch=sm_70 host_transfer.o pywrap.o legacyflow.o -lcublas \
  -Xcompiler "-fopenmp" \
  -Xlinker -rpath,"$CUDA_LIB" \
  -Xlinker -rpath,"$GOMP_DIR" \
  -o _legacyflow.so
rm -f host_transfer.o pywrap.o legacyflow.o
