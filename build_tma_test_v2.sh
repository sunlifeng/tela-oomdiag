#!/bin/bash
set -uo pipefail
export PATH=/opt/cu135/root/usr/local/cuda-13.5/bin:$PATH
export LD_LIBRARY_PATH=/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib

echo "=== Building TMA test v2 ==="
/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc -gencode=arch=compute_110a,code=sm_110a -O2 -std=c++20 \
  -I/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/include \
  /work/src/tela-oomdiag/test_tma_sm110a_v2.cu \
  -o /work/tela-out/test_tma_sm110a_v2 \
  -lcuda 2>&1
rc=$?
echo "=== nvcc rc=$rc ==="
ls -la /work/tela-out/test_tma_sm110a_v2 2>&1
exit $rc
