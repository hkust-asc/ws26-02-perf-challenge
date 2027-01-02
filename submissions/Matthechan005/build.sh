#!/usr/bin/env bash
# Build hook: compile the custom CUDA kernels for sm_70 when nvcc is available.
set -euo pipefail
cd "$(dirname "$0")"
if command -v nvcc >/dev/null 2>&1 && [ -f kernel.cu ]; then
  nvcc -O3 -std=c++17 -gencode arch=compute_70,code=sm_70 \
    --shared -Xcompiler -fPIC kernel.cu -o liblegacyflow_kernels.so
  echo "[build.sh] built liblegacyflow_kernels.so"
else
  echo "[build.sh] nvcc not found or kernel.cu missing; skipping native build"
fi
