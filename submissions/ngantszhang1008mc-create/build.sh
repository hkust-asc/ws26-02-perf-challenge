#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v nvcc >/dev/null; then
    flags=-fPIC,-ffp-contract=off,-fopenmp
    if [[ $(uname -m) == x86_64 ]]; then
        flags+=,-mavx2,-mfma,-mprefer-vector-width=256
    fi
    nvcc -O3 -std=c++17 -arch=sm_70 -DFLOW_CUDA -shared \
        -Xcompiler="$flags" host.cpp kernel.cu -lcublas -o libflow.so
elif [[ $(uname -s) == Darwin ]]; then
    c++ -O3 -std=c++17 -ffp-contract=off -fPIC -dynamiclib host.cpp \
        -DACCELERATE_NEW_LAPACK -framework Accelerate -o libflow.so
else
    c++ -O3 -std=c++17 -ffp-contract=off -fPIC -shared host.cpp -lblas -o libflow.so
fi
