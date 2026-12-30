#!/bin/bash
set -uo pipefail
DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq patchelf pkg-config >/dev/null 2>&1
export PATH=/opt/cu135/root/usr/local/cuda-13.5/bin:$PATH
export LD_LIBRARY_PATH=/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib

echo "=== nm check: quantize_activations_fast in binary? ==="
nm /work/tela-out/v061-oomdiag-tcgen05/test_kernels_linear_nvfp4 2>/dev/null | grep -i 'quantize_activations_fast\|quantize_120a\|launch_quantize' | head -10

echo "=== cuobjdump list-elf (sm_110a cubins) ==="
cuobjdump --list-elf /work/tela-out/v061-oomdiag-tcgen05/test_kernels_linear_nvfp4 2>&1 | grep sm_110 | head -5

echo "=== spill check on test binary ==="
python3 /work/src/tela-oomdiag/scripts/check_spills.py /work/tela-out/v061-oomdiag-tcgen05/test_kernels_linear_nvfp4 --strict-hot 2>&1 | tail -40

echo "=== done ==="
