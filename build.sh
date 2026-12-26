#!/usr/bin/env bash
# Optional build hook invoked automatically by eval.py before importing solution.py.
# If you write C/C++/OpenMP or CUDA extensions, put your gcc/nvcc compile commands here.
# Example:
#   gcc -O3 -march=native -fopenmp -shared -fPIC kernel.c -lm -o libkernel.so
#   nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC kernel.cu -o libkernel.so
set -euo pipefail
exit 0
