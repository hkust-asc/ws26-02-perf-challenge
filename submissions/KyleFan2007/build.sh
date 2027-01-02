#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp ./liblf.XXXXXXXX)
trap 'rm -f "$out"' EXIT
nvcc -O3 -std=c++17 -arch=sm_70 --shared -Xcompiler=-fPIC,-fopenmp \
    kernel.cu -lcublas -lgomp -o "$out"
mv -f "$out" liblf.so
