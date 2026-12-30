#!/bin/bash
# Build the standalone TMA runtime test in the jp7.2.1-thor container (same as tela build).
set -e
cd /work
NVCC=/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc
echo "=== Building tma_runtime_test on sm_110a ==="
"$NVCC" -gencode arch=compute_110a,code=sm_110a \
    -I/opt/cu135/root/usr/local/cuda-13.5/include \
    tma_runtime_test.cu -o tma_runtime_test \
    -L/opt/cu135/root/usr/local/cuda-13.5/lib64 -lcuda -lcudart
rc=$?
if [ $rc -eq 0 ] && [ -f tma_runtime_test ]; then
    echo "BUILD SUCCESS"
    ls -la tma_runtime_test
    echo "=== cubin arch verification ==="
    "$NVCC" -gencode arch=compute_110a,code=sm_110a -ptx tma_runtime_test.cu -o /tmp/tma_test.ptx 2>/dev/null
    grep -c 'cp.async.bulk.tensor' /tmp/tma_test.ptx 2>/dev/null && echo "TMA PTX present"
    grep '.target' /tmp/tma_test.ptx 2>/dev/null | head -1
else
    echo "BUILD FAILED rc=$rc"
    exit 1
fi
