#!/usr/bin/env bash
# Build kernels.cu + attn_tc.cu -> libkernels.so for V100 (sm_70). gcc/13 is nvcc's host compiler.
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC -o libkernels.so kernels.cu attn_tc.cu
