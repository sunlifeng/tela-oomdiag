#!/bin/bash
# Verify the TMA test binary: dependencies + cubin content
cd /work
echo "=== ldd (dynamic dependencies) ==="
ldd tma_runtime_test 2>&1 | head -10
echo
echo "=== cuobjdump: cubin arch list ==="
/opt/cu135/root/usr/local/cuda-13.5/bin/cuobjdump --list-elf tma_runtime_test 2>&1
echo
echo "=== cuobjdump: SASS for tma_test_kernel (grep TMA instructions) ==="
/opt/cu135/root/usr/local/cuda-13.5/bin/cuobjdump --dump-sass tma_runtime_test 2>&1 | grep -i 'bulk\|tensor\|mbarrier\|cp.async' | head -15
echo
echo "=== file type ==="
file tma_runtime_test 2>&1
