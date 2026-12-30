// TMA availability test for sm_110a (Thor) — CORRECTED v2.
// Fixes v1 bug: box_dim[0]=32 with SWIZZLE_64B violated the ≥64-byte rule.
// v2 uses box_dim[0]=64 (64 bytes for UINT8, meets SWIZZLE_64B minimum).
// Also tests SWIZZLE_NONE as a fallback if SWIZZLE_64B still traps.
//
// Addresses dispatcher concerns (msg_707943ec8f8a):
// (1) mbarrier::complete_tx::bytes + arrive_expect_tx  — correct, kept
// (2) shared::cta (not cluster), no cluster attribute   — correct, kept
// (3) box_dim/swizzle match                              — FIXED (32→64)
// (4) commit_group not used (mbarrier path)              — correct, kept
// (5) sm_110a compile target                             — correct, kept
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

// Kernel: TMA copy a 64×64 UINT8 tile (4096 bytes), then scan for pattern.
__global__ void tma_test_kernel(CUtensorMap tma_desc, int* result) {
    extern __shared__ char smem[];
    uint64_t* mbar = reinterpret_cast<uint64_t*>(smem);
    void* data_dst = smem + 128;

    mbarrier_init_cta(mbar, 1);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

    // box_dim = {64, 64} × UINT8 = 4096 bytes
    const uint32_t tx_bytes = 64 * 64;
    mbarrier_arrive_expect_tx(mbar, tx_bytes);
    tma_load_2d(data_dst, &tma_desc, mbar, 0, 0);

    mbarrier_wait_parity(mbar, 0);

    // Scan first 256 bytes for 0xDEADBEEF (swizzle may relocate it)
    const uint32_t* data = reinterpret_cast<const uint32_t*>(data_dst);
    int found = 0;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        if (data[i] == 0xDEADBEEF) { found = 1; break; }
    }
    atomicExch(result, found);
}

int main() {
    int dev = 0;
    cudaGetDevice(&dev);
    int cc_major, cc_minor;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    printf("Device %d: sm_%d%d\n", dev, cc_major, cc_minor);

    // Source: 128×128 UINT8, first 4 bytes = 0xDEADBEEF
    const int rows = 128, cols = 128;
    const size_t total_bytes = (size_t)rows * cols;
    uint8_t* h_src = (uint8_t*)calloc(rows * cols, 1);
    *(uint32_t*)h_src = 0xDEADBEEF;

    void* d_src;
    cudaMalloc(&d_src, total_bytes);
    cudaMemcpy(d_src, h_src, total_bytes, cudaMemcpyHostToDevice);

    // --- Test 1: SWIZZLE_64B with box_dim[0]=64 (FIXED, meets ≥64B rule) ---
    printf("\n=== Test 1: SWIZZLE_64B, box_dim={64,64} ===\n");
    {
        alignas(128) CUtensorMap tma_desc{};
        cuuint64_t global_dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        cuuint64_t global_stride[1] = {(cuuint64_t)cols};
        cuuint32_t box_dim[2] = {64, 64};  // FIXED: 64×1=64 bytes, meets SWIZZLE_64B minimum
        cuuint32_t elem_stride[2] = {1, 1};

        CUresult rc = cuTensorMapEncodeTiled(
            &tma_desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, d_src,
            global_dim, global_stride, box_dim, elem_stride,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        printf("cuTensorMapEncodeTiled rc=%d\n", rc);
        if (rc != 0) { printf("desc creation FAILED\n"); goto test2; }

        int* d_result;
        cudaMalloc(&d_result, sizeof(int));
        cudaMemset(d_result, 0, sizeof(int));
        const size_t smem_bytes = 4096 + 128;
        cudaFuncSetAttribute(tma_test_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

        printf("Launching TMA kernel...\n");
        tma_test_kernel<<<1, 32, smem_bytes>>>(tma_desc, d_result);
        cudaError_t err = cudaGetLastError();
        printf("cudaGetLastError: %d (%s)\n", err, cudaGetErrorString(err));
        if (err != cudaSuccess) {
            printf("LAUNCH FAILED — TMA traps on sm_%d%d (SWIZZLE_64B)\n", cc_major, cc_minor);
            cudaFree(d_result);
            goto test2;
        }
        err = cudaDeviceSynchronize();
        printf("cudaDeviceSynchronize: %d (%s)\n", err, cudaGetErrorString(err));
        if (err != cudaSuccess) {
            printf("EXEC FAILED — TMA traps at runtime on sm_%d%d (SWIZZLE_64B)\n", cc_major, cc_minor);
            printf("TMA NOT available with SWIZZLE_64B.\n");
            cudaFree(d_result);
            goto test2;
        }
        int h_result = 0;
        cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
        printf("Result: %d (1=pattern found, 0=not found)\n", h_result);
        if (h_result == 1)
            printf("TMA WORKS with SWIZZLE_64B on sm_%d%d!\n", cc_major, cc_minor);
        else
            printf("TMA completed without trap but pattern not found (swizzle relocation).\n");
        cudaFree(d_result);
    }

test2:
    // --- Test 2: SWIZZLE_NONE with box_dim={32,64} (most permissive) ---
    printf("\n=== Test 2: SWIZZLE_NONE, box_dim={32,64} ===\n");
    {
        alignas(128) CUtensorMap tma_desc{};
        cuuint64_t global_dim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        cuuint64_t global_stride[1] = {(cuuint64_t)cols};
        cuuint32_t box_dim[2] = {32, 64};
        cuuint32_t elem_stride[2] = {1, 1};

        CUresult rc = cuTensorMapEncodeTiled(
            &tma_desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, d_src,
            global_dim, global_stride, box_dim, elem_stride,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        printf("cuTensorMapEncodeTiled rc=%d\n", rc);
        if (rc != 0) { printf("desc creation FAILED\n"); goto done; }

        int* d_result;
        cudaMalloc(&d_result, sizeof(int));
        cudaMemset(d_result, 0, sizeof(int));
        const size_t smem_bytes = 4096 + 128;
        cudaFuncSetAttribute(tma_test_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

        printf("Launching TMA kernel...\n");
        tma_test_kernel<<<1, 32, smem_bytes>>>(tma_desc, d_result);
        cudaError_t err = cudaGetLastError();
        printf("cudaGetLastError: %d (%s)\n", err, cudaGetErrorString(err));
        if (err != cudaSuccess) {
            printf("LAUNCH FAILED — TMA traps on sm_%d%d (SWIZZLE_NONE)\n", cc_major, cc_minor);
            cudaFree(d_result);
            goto done;
        }
        err = cudaDeviceSynchronize();
        printf("cudaDeviceSynchronize: %d (%s)\n", err, cudaGetErrorString(err));
        if (err != cudaSuccess) {
            printf("EXEC FAILED — TMA traps at runtime on sm_%d%d (SWIZZLE_NONE)\n", cc_major, cc_minor);
            printf("TMA NOT available on sm_%d%d. Hardware block confirmed.\n", cc_major, cc_minor);
            cudaFree(d_result);
            goto done;
        }
        int h_result = 0;
        cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
        printf("Result: %d (1=pattern found, 0=not found)\n", h_result);
        if (h_result == 1)
            printf("TMA WORKS with SWIZZLE_NONE on sm_%d%d!\n", cc_major, cc_minor);
        else
            printf("TMA completed without trap but pattern not found.\n");
        cudaFree(d_result);
    }

done:
    cudaFree(d_src);
    free(h_src);
    return 0;
}
