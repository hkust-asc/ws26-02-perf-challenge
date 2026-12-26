#!/usr/bin/env bash
set -euo pipefail
nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC \
    kernel.cu -lcublas -o libkernel.so
