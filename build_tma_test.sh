#!/bin/bash
# Build and verify the TMA test on 103's container, output to /work/tela-out.
set -uo pipefail
export PATH=/opt/cu135/root/usr/local/cuda-13.5/bin:$PATH
export LD_LIBRARY_PATH=/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib

echo "=== Building TMA test ==="
/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc -arch=sm_110a -O2 -std=c++20 \
  -I/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/include \
  /work/src/tela-oomdiag/test_tma_sm110a.cu \
  -o /work/tela-out/test_tma_sm110a \
  -lcuda 2>&1
rc=$?
echo "=== nvcc rc=$rc ==="
ls -la /work/tela-out/test_tma_sm110a 2>&1
exit $rc
