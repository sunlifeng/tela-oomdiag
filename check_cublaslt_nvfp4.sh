#!/bin/bash
# Check cuBLASLt availability + NVFP4 support inside the build container.
NERDCTL=/zeekr_data/build/thor-container/bin/nerdctl
CENV="CONTAINERD_ADDRESS=/zeekr_data/build/thor-container/data/state2/containerd.sock CONTAINERD_SNAPSHOTTER=overlayfs CONTAINERD_NAMESPACE=default PATH=/zeekr_data/build/thor-container/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
echo nvidia | sudo -S -p '' env $CENV "$NERDCTL" run --rm --net=host \
  -v /zeekr_data/build/cu135:/opt/cu135 \
  -v /zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag:/work/src/tela-oomdiag \
  whitesscott/l4t-jetpack:jp7.2.1-thor \
  /bin/bash -c '
    echo "=== /opt/cu135 symlinks ==="
    ls -la /opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/lib/libcublasLt.so* 2>/dev/null
    echo "=== container cuda libs ==="
    ls -la /usr/local/cuda/lib64/libcublasLt.so* 2>/dev/null
    ls -la /usr/local/cuda-13.2/lib64/libcublasLt.so* 2>/dev/null
    ls -la /usr/local/cuda-13.5/lib64/libcublasLt.so* 2>/dev/null
    echo "=== find all cublasLt ==="
    find / -name "libcublasLt.so*" 2>/dev/null | head -10
    echo "=== strings nvfp4 ==="
    for lib in /usr/local/cuda/lib64/libcublasLt.so /usr/local/cuda-13.2/lib64/libcublasLt.so /usr/local/cuda-13.5/lib64/libcublasLt.so; do
      if [ -e "$lib" ]; then
        echo "--- $lib ---"
        strings "$lib" 2>/dev/null | grep -i "nvfp4\|fp4\|ue4m3\|e2m1\|Nvfp4Matmul" | head -5
        strings "$lib" 2>/dev/null | grep -i "cublasLt.*version\|CUBLAS_LT" | head -3
      fi
    done
    echo "=== header check ==="
    find / -name cublasLt.h 2>/dev/null | head -5
    for h in /usr/local/cuda/include/cublasLt.h /opt/cu135/root/usr/local/cuda-13.5/targets/sbsa-linux/include/cublasLt.h; do
      if [ -e "$h" ]; then
        echo "--- $h ---"
        grep -ci "nvfp4\|Nvfp4Matmul\|UE4M3\|E2M1\|FP4" "$h" 2>/dev/null
        head -5 "$h"
      fi
    done
  '
