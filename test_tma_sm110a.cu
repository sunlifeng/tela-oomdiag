// TMA availability test for sm_110a (Thor).
// Uses the exact PTX patterns from tela's tma.cuh but compiles for sm_110a
// (removing the __CUDA_ARCH__ >= 1200 guard that causes __trap()).
// TMA hardware exists since sm_90 (Hopper). sm_110 should have it.
// The >= 1200 guard in tma.cuh is conservatively written for sm_120 desktop.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

extern "C" CUresult cuTensorMapEncodeTiled(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
    const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

// TMA load + mbarrier wait, compiled for sm_110a (no arch guard).
__device__ __forceinline__ void tma_load_2d(void* smem_dst, const void* desc_ptr,
                                            uint64_t* mbar, int coord0, int coord1) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n" ::"r"(dst),
        "l"(desc_ptr), "r"(bar), "r"(coord0), "r"(coord1)
        : "memory");
}

__device__ __forceinline__ void mbarrier_init_cta(uint64_t* mbar, int count) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "$L_mbar_wait_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, 0x400;\n"
        "@!p bra $L_mbar_wait_%=;\n"
        "}\n" ::"r"(addr),
        "r"(phase)
        : "memory");
}

__global__ void tma_test_kernel(CUtensorMap tma_desc, int* result) {
    extern __shared__ char smem[];
    // Layout: [0..127] = mbarrier space, [128..] = TMA data destination
    uint64_t* mbar = reinterpret_cast<uint64_t*>(smem);
    void* data_dst = smem + 128;

    mbarrier_init_cta(mbar, 1);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    // Tile: 32 cols × 64 rows × 1 byte/elem = 2048 bytes
    const uint32_t tx_bytes = 32 * 64;
    mbarrier_arrive_expect_tx(mbar, tx_bytes);
    tma_load_2d(data_dst, &tma_desc, mbar, 0, 0);

    mbarrier_wait_parity(mbar, 0);

    // Check first 4 bytes
    const uint32_t* data = reinterpret_cast<const uint32_t*>(data_dst);
    uint32_t val = data[0];
    atomicExch(result, (val == 0xDEADBEEF) ? 1 : -1);
}

int main() {
    int dev = 0;
    cudaGetDevice(&dev);
    int cc_major, cc_minor;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    printf("Device %d: sm_%d%d\n", dev, cc_major, cc_minor);

    const int rows = 128, cols = 128;
    const size_t total_bytes = (size_t)rows * cols;
    void* h_src = calloc(rows * cols, 1);
    for (int i = 0; i < 4; i++) ((uint32_t*)h_src)[i] = 0xDEADBEEF;

    void* d_src;
    cudaMalloc(&d_src, total_bytes);
    cudaMemcpy(d_src, h_src, total_bytes, cudaMemcpyHostToDevice);

    alignas(128) CUtensorMap tma_desc{};
    cuuint64_t global_dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t global_stride[1] = {(cuuint64_t)cols};
    cuuint32_t box_dim[2] = {32, 64};
    cuuint32_t elem_stride[2] = {1, 1};

    CUresult rc = cuTensorMapEncodeTiled(
        &tma_desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, d_src,
        global_dim, global_stride, box_dim, elem_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    printf("cuTensorMapEncodeTiled rc=%d\n", rc);
    if (rc != 0) { printf("TMA desc creation FAILED\n"); return 1; }
    printf("TMA descriptor created OK\n");

    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    cudaMemset(d_result, 0, sizeof(int));

    const size_t smem_bytes = 4096;
    cudaFuncSetAttribute(tma_test_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

    printf("Launching TMA test kernel on sm_%d%d...\n", cc_major, cc_minor);
    tma_test_kernel<<<1, 32, smem_bytes>>>(tma_desc, d_result);

    cudaError_t err = cudaGetLastError();
    printf("cudaGetLastError: %d (%s)\n", err, cudaGetErrorString(err));
    if (err != cudaSuccess) {
        printf("TMA launch FAILED — cp.async.bulk.tensor traps on sm_%d%d\n", cc_major, cc_minor);
        printf("TMA NOT available. Warp-spec via TMA BLOCKED.\n");
        return 2;
    }

    err = cudaDeviceSynchronize();
    printf("cudaDeviceSynchronize: %d (%s)\n", err, cudaGetErrorString(err));
    if (err != cudaSuccess) {
        printf("TMA execution FAILED — trap during cp.async.bulk.tensor on sm_%d%d\n", cc_major, cc_minor);
        printf("TMA NOT available. Warp-spec via TMA BLOCKED.\n");
        return 3;
    }

    int h_result = 0;
    cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    printf("Result: %d (1=pass, -1=mismatch, 0=not set)\n", h_result);
    if (h_result == 1) printf("TMA WORKS on sm_%d%d! Warp-spec via TMA is viable.\n", cc_major, cc_minor);
    else printf("TMA ran but data mismatch — partial support.\n");

    cudaFree(d_src); cudaFree(d_result); free(h_src);
    return 0;
}
