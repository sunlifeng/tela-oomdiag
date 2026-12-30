#!/bin/bash
set -e
cd /work
NVCC=/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc
echo "=== Building tma_runtime_test_v4 ==="
"$NVCC" -gencode arch=compute_110a,code=sm_110a \
    -I/opt/cu135/root/usr/local/cuda-13.5/include \
    tma_runtime_test_v4.cu -o tma_runtime_test_v4 \
    -L/opt/cu135/root/usr/local/cuda-13.5/lib64 -lcuda -lcudart
rc=$?
if [ $rc -eq 0 ] && [ -f tma_runtime_test_v4 ]; then
    echo "BUILD SUCCESS: tma_runtime_test_v4"
    ls -la tma_runtime_test_v4
else
    echo "BUILD FAILED rc=$rc"
    exit 1
fi
