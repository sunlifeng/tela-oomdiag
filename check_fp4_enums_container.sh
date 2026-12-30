#!/bin/bash
# Check cuda_runtime_api.h / driver_types.h inside container for cudaDataType_t FP4 enums.
NERDCTL=/zeekr_data/build/thor-container/bin/nerdctl
CENV="CONTAINERD_ADDRESS=/zeekr_data/build/thor-container/data/state2/containerd.sock CONTAINERD_SNAPSHOTTER=overlayfs CONTAINERD_NAMESPACE=default PATH=/zeekr_data/build/thor-container/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
echo nvidia | sudo -S -p '' env $CENV "$NERDCTL" run --rm --net=host \
  whitesscott/l4t-jetpack:jp7.2.1-thor \
  /bin/bash -c '
    echo "=== cudaDataType_t in cuda_runtime_api.h ==="
    grep -n "cudaDataType_t" /usr/local/cuda/include/cuda_runtime_api.h 2>/dev/null | head -3
    awk "/typedef enum cudaDataType_t/,/} cudaDataType_t/" /usr/local/cuda/include/cuda_runtime_api.h 2>/dev/null
    echo "=== OR in driver_types.h ==="
    grep -n "cudaDataType_t" /usr/local/cuda/include/driver_types.h 2>/dev/null | head -3
    awk "/typedef enum.*cudaDataType/,/} cudaDataType/" /usr/local/cuda/include/driver_types.h 2>/dev/null | head -40
    echo "=== FP4/E2M1 in ALL headers ==="
    grep -rn "4F_E2M1\|R_4F\|nv_fp4\|__nv_fp4" /usr/local/cuda/include/ 2>/dev/null | head -20
    echo "=== cublasComputeType_t full enum ==="
    awk "/typedef enum.*cublasComputeType_t/,/} cublasComputeType_t/" /usr/local/cuda/include/cublas_api.h 2>/dev/null
    echo "=== cublasLtMatmul signature in header ==="
    grep -A5 "cublasLtMatmul(" /usr/local/cuda/include/cublasLt.h 2>/dev/null | head -10
    echo "=== CUBLASLT_MATMUL_MATRIX_SCALE ==="
    grep -n "CUBLASLT_MATMUL_MATRIX_SCALE" /usr/local/cuda/include/cublasLt.h 2>/dev/null | head -10
    echo "=== library exported matmul symbols ==="
    nm -D /usr/local/cuda/lib64/libcublasLt.so 2>/dev/null | grep -i "matmul\|nvfp4" | head -20
  '
