// tma_runtime_test.cu
// Standalone TMA hardware execution test for sm_110a (Thor).
// Proves whether cp.async.bulk.tensor.2d actually RUNS on 109 hardware,
// isolating the question from tela's __trap() software guards (which fire
// on __CUDA_ARCH__ >= 1200, excluding sm_110a == 1100).
//
// This test uses tela's EXACT mbarrier/TMA PTX patterns but with guard >= 1100
// (matching pico-thor's guard), so success means tela's code (with the guard fix)
// would work identically.
//
// Hang-safe: bounded mbarrier wait loop (1M iterations, ~1s max). No GPU hang risk.
// Self-verifying: loads a known pattern via TMA, compares SMEM result to source.
//
// Build (103 container):
//   /opt/cu135/root/usr/local/cuda-13.5/bin/nvcc -gencode arch=compute_110a,code=sm_110a \
//     tma_runtime_test.cu -o tma_runtime_test -lcuda
// Run (109):
//   ./tma_runtime_test
//
// Output:
//   "PASS: ..."  — TMA executes correctly on sm_110a (vid_19 REOPENED, hardware confirmed)
//   "FAIL: TIMEOUT" — mbarrier never signaled (TMA load did not fire/complete)
//   "FAIL: TRAP" — kernel hit an illegal instruction (cudaError from sync)
//   "FAIL: MISMATCH" — TMA ran but data is wrong
//   "FAIL: ..." — setup/launch error

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---- Dimensions (UINT8, SWIZZLE_NONE for simplest byte-exact verification) ----
constexpr int SRC_COLS = 128;          // bytes per row (UINT8 = 1 byte/elem)
constexpr int SRC_ROWS = 256;
constexpr int SRC_BYTES = SRC_COLS * SRC_ROWS;      // 32 KB
constexpr int TILE_COLS = 128;         // box width (bytes)
constexpr int TILE_ROWS = 128;         // box height (rows)
constexpr int TILE_BYTES = TILE_COLS * TILE_ROWS;   // 16 KB
constexpr int SMEM_DST_BYTES = TILE_BYTES;
constexpr int SMEM_TOTAL = SMEM_DST_BYTES + 16;     // + mbarrier (8B) + pad

// status codes written by the kernel
constexpr int ST_NEVER = 0;     // kernel never reached the status write (trap/crash)
constexpr int ST_STARTED = 2;   // kernel running, about to issue TMA
constexpr int ST_TIMEOUT = -2;  // mbarrier did not complete in bounded loop
constexpr int ST_TMA_DONE = 3;  // mbarrier completed, about to verify data
constexpr int ST_PASS = 1;      // data verified correct

// ---- mbarrier helpers (tela pattern, guard >= 1100 for sm_110a) ----
__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1100
    uint32_t a = (uint32_t)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory");
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1100
    uint32_t a = (uint32_t)__cvta_generic_to_shared(mbar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
#endif
}

// Non-blocking parity check (tela's timed form, 0x400 timeout, in a bounded loop).
__device__ __forceinline__ bool mbarrier_try_wait(uint64_t* mbar, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1100
    uint32_t a = (uint32_t)__cvta_generic_to_shared(mbar);
    uint32_t done = 0;
    asm volatile(
        "{ .reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x400;\n"
        "@p mov.u32 %0, 1;\n"
        "@!p mov.u32 %0, 0;\n"
        "}\n"
        : "=r"(done) : "r"(a), "r"(phase) : "memory");
    return done != 0;
#else
    return false;
#endif
}

// ---- TMA load (plain .tile variant, pico-thor pattern, NO cta_group::2, NO cache_hint) ----
__device__ __forceinline__ void tma_load_tile_plain(void* smem_dst, const CUtensorMap* tmap,
                                                    uint64_t* mbar, int c0, int c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1100
    uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    uint32_t bar = (uint32_t)__cvta_generic_to_shared(mbar);
    uint64_t ta = reinterpret_cast<uint64_t>(tmap);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(ta), "r"(c0), "r"(c1), "r"(bar) : "memory");
#endif
}

// ---- Test kernel (single CTA, 256 threads, no cluster) ----
__global__ void tma_test_kernel(const CUtensorMap* tmap_dev, uint8_t* result, int* status) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem_dst = smem_raw;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(smem_raw + SMEM_DST_BYTES);

    const int tid = threadIdx.x;

    // Signal "kernel is running" before any TMA op (distinguishes trap from timeout)
    if (tid == 0) *status = ST_STARTED;
    __syncthreads();

    // mbarrier setup (tela pattern: init count=1, fence, arrive_expect_tx)
    mbarrier_init(mbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // Issue TMA load: tile (0,0), TILE_BYTES into smem_dst, signal mbar on completion
    mbarrier_arrive_expect_tx(mbar, TILE_BYTES);
    tma_load_tile_plain(smem_dst, tmap_dev, mbar, 0, 0);

    // Bounded wait (NO hang risk — at most ~1M tries, completes in <10 if TMA works)
    bool ok = false;
    for (int i = 0; i < 1000000; ++i) {
        if (mbarrier_try_wait(mbar, 0)) { ok = true; break; }
    }

    if (!ok) {
        if (tid == 0) *status = ST_TIMEOUT;
        return;
    }

    if (tid == 0) *status = ST_TMA_DONE;

    // Copy SMEM -> global result (256 threads × 64 bytes = 16KB)
    for (int i = tid; i < TILE_BYTES; i += blockDim.x) {
        result[i] = smem_dst[i];
    }
    __syncthreads();
    if (tid == 0) *status = ST_PASS;
}

int main(int argc, char** argv) {
    // 0. Device info (self-documenting)
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    printf("=== TMA runtime test on sm_110a (Thor) ===\n");
    printf("Device: %s (compute capability %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("Arch guard: __CUDA_ARCH__ = %d (need >= 1100 for TMA code path)\n",
           prop.major * 100 + prop.minor * 10);
    printf("Variant: plain .tile (no cta_group::2, no cache_hint)\n\n");

    // Ensure context is active for driver API
    cudaSetDevice(dev);

    // 1. Source buffer with known pattern (byte i = i & 0xFF)
    uint8_t* src_host = (uint8_t*)malloc(SRC_BYTES);
    for (int i = 0; i < SRC_BYTES; ++i) src_host[i] = (uint8_t)(i & 0xFF);

    uint8_t* src_dev;
    cudaMalloc(&src_dev, SRC_BYTES);
    cudaMemcpy(src_dev, src_host, SRC_BYTES, cudaMemcpyHostToDevice);

    // 2. Result + status buffers
    uint8_t* result_dev;
    int* status_dev;
    cudaMalloc(&result_dev, TILE_BYTES);
    cudaMalloc(&status_dev, sizeof(int));
    cudaMemset(status_dev, 0, sizeof(int));
    cudaMemset(result_dev, 0xFF, TILE_BYTES);  // poison (detect un-touched)

    // 3. Build TMA descriptor (host-side driver API, then copy to device global)
    CUtensorMap tmap_host{};
    const uint64_t gd[2] = {(uint64_t)SRC_COLS, (uint64_t)SRC_ROWS};
    const uint64_t gs[1] = {(uint64_t)SRC_COLS};  // row pitch (bytes)
    const uint32_t bd[2] = {(uint32_t)TILE_COLS, (uint32_t)TILE_ROWS};
    const uint32_t es[2] = {1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        &tmap_host, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u,
        src_dev, gd, gs, bd, es,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        const char* errname = nullptr;
        cuGetErrorName(r, &errname);
        printf("FAIL: cuTensorMapEncodeTiled returned %d (%s)\n", (int)r, errname ? errname : "?");
        return 1;
    }
    printf("[OK] cuTensorMapEncodeTiled succeeded (host-side descriptor built)\n");

    CUtensorMap* tmap_dev;
    cudaMalloc(&tmap_dev, sizeof(CUtensorMap));
    cudaMemcpy(tmap_dev, &tmap_host, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
    printf("[OK] descriptor copied to device global memory\n");

    // 4. Launch (1 CTA, 256 threads, SMEM = tile + mbarrier)
    tma_test_kernel<<<1, 256, SMEM_TOTAL>>>(tmap_dev, result_dev, status_dev);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("FAIL: kernel launch error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    printf("[OK] kernel launched, waiting for completion...\n");
    cudaError_t sync_err = cudaDeviceSynchronize();
    printf("[OK] cudaDeviceSynchronize returned: %s\n",
           cudaGetErrorString(sync_err));

    // 5. Read status — distinguishes trap (sync error + status 0) from timeout (status -2)
    int status_host = ST_NEVER;
    cudaMemcpy(&status_host, status_dev, sizeof(int), cudaMemcpyDeviceToHost);

    if (sync_err != cudaSuccess) {
        printf("\nFAIL: TRAP — kernel hit an illegal/fatal instruction during sync (status=%d)\n",
               status_host);
        printf("  This is the SAME failure mode tela saw in vid_19. If status==%d (ST_STARTED),\n",
               ST_STARTED);
        printf("  the trap occurred at the TMA load itself. If status==%d, before status write.\n",
               ST_NEVER);
        printf("  Interpretation: hardware TMA may genuinely be unavailable, OR a descriptor/\n");
        printf("  swizzle config issue. Compare with pico-thor's working setup.\n");
        return 1;
    }

    if (status_host == ST_TIMEOUT) {
        printf("\nFAIL: TIMEOUT — mbarrier did not complete in 1M tries. TMA load did not fire\n");
        printf("  or did not signal complete_tx. Likely the cp.async.bulk.tensor instruction\n");
        printf("  is a no-op on this hardware, or the descriptor is invalid at runtime.\n");
        return 1;
    }

    if (status_host == ST_NEVER) {
        printf("\nFAIL: kernel never wrote status (status==0 after clean sync). Unexpected.\n");
        return 1;
    }

    if (status_host != ST_PASS) {
        printf("\nFAIL: unexpected status=%d (expected %d=PASS, %d=TIMEOUT, or sync error)\n",
               status_host, ST_PASS, ST_TIMEOUT);
        return 1;
    }

    // 6. Verify data (tile (0,0) of a 128×128 source → result[i] == src[i])
    uint8_t* result_host = (uint8_t*)malloc(TILE_BYTES);
    cudaMemcpy(result_host, result_dev, TILE_BYTES, cudaMemcpyDeviceToHost);

    int mismatches = 0;
    int first_mismatch = -1;
    for (int i = 0; i < TILE_BYTES; ++i) {
        uint8_t expected = src_host[i];
        if (result_host[i] != expected) {
            if (mismatches < 8) {
                printf("MISMATCH at byte %d: got 0x%02X, expected 0x%02X\n",
                       i, result_host[i], expected);
            }
            if (first_mismatch < 0) first_mismatch = i;
            ++mismatches;
        }
    }

    if (mismatches == 0) {
        printf("\nPASS: TMA cp.async.bulk.tensor.2d (.tile, plain) executed correctly on sm_110a\n");
        printf("  Loaded %d bytes (128x128 UINT8 tile via TMA), all %d bytes match source\n",
               TILE_BYTES, TILE_BYTES);
        printf("  mbarrier completed (complete_tx::bytes signal received from TMA unit)\n");
        printf("  CONCLUSION: hardware TMA WORKS on sm_110a. vid_19 REOPENED.\n");
        printf("  tela's __trap() was tela's own guard (__CUDA_ARCH__>=1200), not hardware.\n");
        return 0;
    } else {
        printf("\nFAIL: %d/%d byte mismatches (TMA ran but data wrong, first at byte %d)\n",
               mismatches, TILE_BYTES, first_mismatch);
        printf("  Possible: swizzle mode mismatch, OOB fill, or descriptor misconfiguration.\n");
        return 1;
    }
}
