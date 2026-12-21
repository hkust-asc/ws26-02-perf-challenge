#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v nvcc >/dev/null; then
    nvcc -O3 -std=c++17 -arch=sm_70 -DFLOW_CUDA -shared \
        -Xcompiler=-fPIC,-ffp-contract=off host.cpp kernel.cu -lcublas -o libflow.so
elif [[ $(uname -s) == Darwin ]]; then
    c++ -O3 -std=c++17 -ffp-contract=off -fPIC -dynamiclib host.cpp \
        -DACCELERATE_NEW_LAPACK -framework Accelerate -o libflow.so
else
    c++ -O3 -std=c++17 -ffp-contract=off -fPIC -shared host.cpp -lblas -o libflow.so
fi
