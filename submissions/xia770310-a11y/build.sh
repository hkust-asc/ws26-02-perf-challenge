#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -arch=sm_70 --shared -Xcompiler -fPIC kernel.cu -o liblegacyflow.so
