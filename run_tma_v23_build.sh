#!/bin/bash
# Build both v2 and v3 TMA runtime tests in the jp7.2.1-thor container.
set -e
cd /work
NVCC=/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc
for V in v2 v3; do
    echo "=== Building tma_runtime_test_${V} on sm_110a ==="
    "$NVCC" -gencode arch=compute_110a,code=sm_110a \
        -I/opt/cu135/root/usr/local/cuda-13.5/include \
        tma_runtime_test_${V}.cu -o tma_runtime_test_${V} \
        -L/opt/cu135/root/usr/local/cuda-13.5/lib64 -lcuda -lcudart
    rc=$?
    if [ $rc -eq 0 ] && [ -f tma_runtime_test_${V} ]; then
        echo "BUILD SUCCESS: tma_runtime_test_${V}"
        ls -la tma_runtime_test_${V}
    else
        echo "BUILD FAILED rc=$rc for ${V}"
        exit 1
    fi
    echo
done
echo "=== both built ==="
