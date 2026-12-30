#!/bin/bash
# TMA compile test inside the jp7.2.1-thor container (same as tela build)
cd /work
echo "=== TMA compile test on sm_110a (3 variants) ==="
/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc -gencode arch=compute_110a,code=sm_110a -c tma_compile_test.cu -o tma_test.o 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -f tma_test.o ]; then
    echo "COMPILE SUCCESS — TMA PTX accepted by ptxas for sm_110a"
    echo "=== verify cubin arch ==="
    /opt/cu135/root/usr/local/cuda-13.5/bin/nvcc -gencode arch=compute_110a,code=sm_110a -ptx tma_compile_test.cu -o tma_test.ptx 2>&1 | head -5
    grep -c 'cp.async.bulk.tensor' tma_test.ptx 2>/dev/null && echo "TMA PTX present in output" || echo "no PTX file"
    grep 'sm_' tma_test.ptx 2>/dev/null | head -3
else
    echo "COMPILE FAILED — rc=$rc"
fi
