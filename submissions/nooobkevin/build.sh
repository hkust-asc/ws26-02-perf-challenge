#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"

if [[ -z "${CUDA_HOME:-}" ]]; then
  echo "CUDA_HOME is not set; run 'module load cuda/12.4' first." >&2
  exit 1
fi

rm -f _legacyflow.so _lf_pywrap*.so
libdir="$CUDA_HOME/lib64"
[[ -d "$libdir" ]] || libdir="$CUDA_HOME/lib"
"${CXX:-g++}" -O3 -std=c++14 -march=x86-64-v3 -fopenmp -fPIC -c host_cast.cpp -o host_cast.o
"$CUDA_HOME/bin/nvcc" -O3 -std=c++14 -shared -Xcompiler -fPIC,-march=x86-64-v3,-fopenmp,-pthread -arch=sm_70   -Xptxas -v -lineinfo -o _legacyflow.so legacyflow.cu host_cast.o   -L"$libdir" -lcudart -lcublas -lgomp
py_inc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
np_inc=$(python3 -c 'import numpy; print(numpy.get_include())')
"${CXX:-g++}" -O3 -std=c++14 -shared -fPIC -march=x86-64-v3   -I"$py_inc" -I"$np_inc" pywrap.cpp -ldl -o _lf_pywrap.so
echo "built _legacyflow.so and _lf_pywrap.so"
