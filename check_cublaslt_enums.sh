#!/bin/bash
# Check cublasLt.h and cublas_api.h inside the container for FP4 enum values.
NERDCTL=/zeekr_data/build/thor-container/bin/nerdctl
CENV="CONTAINERD_ADDRESS=/zeekr_data/build/thor-container/data/state2/containerd.sock CONTAINERD_SNAPSHOTTER=overlayfs CONTAINERD_NAMESPACE=default PATH=/zeekr_data/build/thor-container/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
echo nvidia | sudo -S -p '' env $CENV "$NERDCTL" run --rm --net=host \
  whitesscott/l4t-jetpack:jp7.2.1-thor \
  /bin/bash -c '
    echo "=== cublas_api.h FP4 enums ==="
    grep -n "CUDA_R_4F\|CUDA_R_8F\|E2M1\|E4M3\|FP4\|nv_fp4" /usr/local/cuda/include/cublas_api.h 2>/dev/null | head -20
    echo "=== cublasLt.h FP4 enums ==="
    grep -n "CUDA_R_4F\|CUDA_R_8F\|E2M1\|E4M3\|FP4\|nv_fp4\|Nvfp4\|NVFP4" /usr/local/cuda/include/cublasLt.h 2>/dev/null | head -20
    echo "=== cudaDataType_t enum ==="
    grep -n "cudaDataType_t" /usr/local/cuda/include/cublas_api.h 2>/dev/null | head -5
    awk "/enum cudaDataType_t/,/};/" /usr/local/cuda/include/cublas_api.h 2>/dev/null | head -40
    echo "=== cublasComputeType_t enum ==="
    awk "/cublasComputeType_t/,/};/" /usr/local/cuda/include/cublas_api.h 2>/dev/null | head -30
    echo "=== cublasLt.h line count ==="
    wc -l /usr/local/cuda/include/cublasLt.h 2>/dev/null
    echo "=== cublasLt.h matmul-related ==="
    grep -c "Matmul\|matmul" /usr/local/cuda/include/cublasLt.h 2>/dev/null
    echo "=== cublasLt header tail ==="
    tail -20 /usr/local/cuda/include/cublasLt.h 2>/dev/null
  '
