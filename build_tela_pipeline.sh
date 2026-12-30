#!/bin/bash
set -uo pipefail
DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq cmake ninja-build patchelf pkg-config >/dev/null 2>&1
export PATH=/opt/cu135/root/usr/local/cuda-13.5/bin:$PATH
export LD_LIBRARY_PATH=/opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib

echo "=== ninja build tela (pipeline) ==="
ninja -C /work/tela-out/v061-oomdiag-tcgen05 tela -j 8 2>&1
rc=$?
echo "=== ninja rc=$rc ==="
ls -la /work/tela-out/v061-oomdiag-tcgen05/tela 2>&1
exit $rc
