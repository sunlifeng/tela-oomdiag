#include <cuda_runtime.h>
#include <cstdint>
#include <cuda.h>

// Minimal TMA compile test: does cp.async.bulk.tensor.2d PTX compile on sm_110a?
// Tests the EXACT variant pico-thor uses (line 4498 of muse/kernels.cu).
__device__ __forceinline__ void tma_load_2d(void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar)) & 0xFEFFFFFFu;
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(sa), "l"(ta), "r"(c0), "r"(c1), "r"(ma) : "memory");
}

// Also test the plain (non-cta_group::2) variant — what tela's GEMM path uses
__device__ __forceinline__ void tma_load_2d_plain(void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(sa), "l"(ta), "r"(c0), "r"(c1), "r"(ma) : "memory");
}

// Test L2::cache_hint variant (pico-thor line 4505)
__device__ __forceinline__ void tma_load_2d_hint(void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t policy) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t ma = static_cast<uint32_t>(__cvta_generic_to_shared(mbar)) & 0xFEFFFFFFu;
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                 :: "r"(sa), "l"(ta), "r"(c0), "r"(c1), "r"(ma), "l"(policy) : "memory");
}

__global__ void tma_test_kernel(const CUtensorMap* tmap, void* smem, uint64_t* mbar) {
    tma_load_2d(smem, tmap, mbar, 0, 0);
    tma_load_2d_plain(smem, tmap, mbar, 0, 0);
    tma_load_2d_hint(smem, tmap, mbar, 0, 0, 0);
}

// Also test cuTensorMapEncodeTiled host-side call compiles
int main() {
    return 0;
}
