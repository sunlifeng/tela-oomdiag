#!/bin/bash
set -uo pipefail
export PATH=/opt/cu135/root/usr/local/cuda-13.5/bin:$PATH
export LD_LIBRARY_PATH=/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib

echo "=== Building cta_group::2 TMEM alloc test ==="
/opt/cu135/root/usr/local/cuda-13.5/bin/nvcc -gencode=arch=compute_110a,code=sm_110a -O2 -std=c++20 \
  -I/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/include \
  /work/src/tela-oomdiag/test_cta2_tmem_sm110a.cu \
  -o /work/tela-out/test_cta2_tmem_sm110a \
  -lcuda 2>&1
rc=$?
echo "=== nvcc rc=$rc ==="
ls -la /work/tela-out/test_cta2_tmem_sm110a 2>&1
exit $rc
