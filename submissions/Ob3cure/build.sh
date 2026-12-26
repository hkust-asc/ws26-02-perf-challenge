#!/bin/bash

module load python/3.12-sc
module load cuda/12.4

nvcc -O3 -arch=sm_70 -shared -Xcompiler -fPIC kernel.cu -o libkernel.so

if [ $? -eq 0 ]; then
    echo "✅ Build successful: libkernel.so generated."
else
    echo "❌ Build failed!"
    exit 1
fi