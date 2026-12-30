// Hardware gate test: does tcgen05.alloc.cta_group::2 work on sm_110a (Thor)?
// This is the critical feasibility check before committing to the M=256 cta_group::2 rewrite.
// If this traps (rc=700), cta_group::2 TMEM allocation is硬件-unavailable on Thor,
// and vid_20 M=256 is blocked (same as TMA). If rc=0, proceed with the kernel rewrite.
//
// The test does:
// 1. Launch cluster(2,1,1) — 2 CTAs per cluster
// 2. Both CTAs issue tcgen05.alloc.cta_group::2 (512 columns) — coordinated alloc
// 3. Both CTAs issue tcgen05.dealloc.cta_group::2
// 4. cudaDeviceSynchronize — check rc
//
// Per CUTLASS Allocator2Sm (tmem_allocator_sm100.hpp):
//   - alloc must be issued by one fully active warp (threads 0-31) per CTA
//   - both CTAs must provide the exact same dst_ptr (same SMEM offset)
//   - the 2 warps from participating CTAs have the same logical warp ID
//   - num_columns must be 32 <= n <= 512, power of 2
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

// Cluster launch attribute setup
__device__ __forceinline__ void tmem_alloc_2cta(uint32_t* tmem_addr) {
  if (threadIdx.x < 32) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(tmem_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(addr), "r"(512) : "memory");
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__device__ __forceinline__ void tmem_dealloc_2cta(uint32_t addr) {
  __syncthreads();
  if (threadIdx.x < 32) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                 :: "r"(addr), "r"(512) : "memory");
  }
}

__device__ __forceinline__ void tcgen05_commit_2cta(uint64_t* mbar) {
  if (threadIdx.x == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(addr) : "memory");
  }
}

__cluster_dims__(2, 1, 1)
__global__ void tmem_cta2_test_kernel(int* result) {
  extern __shared__ char smem[];
  // Layout matches tela: tmem_addr at a known offset, mbar after
  uint32_t* tmem_addr_ptr = reinterpret_cast<uint32_t*>(smem);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(smem + 32);

  // Init mbarrier for cluster sync
  if (threadIdx.x == 0) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(1) : "memory");
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();

  // --- TEST 1: alloc 512 cols under cta_group::2 ---
  tmem_alloc_2cta(tmem_addr_ptr);
  uint32_t tmem_base = *tmem_addr_ptr;

  // Record the allocated base address (each CTA reads its own)
  if (threadIdx.x == 0) {
    atomicExch(result, int(tmem_base));
  }

  // --- TEST 2: dealloc ---
  tmem_dealloc_2cta(tmem_base);

  __syncthreads();
}

int main() {
  int dev = 0;
  cudaGetDevice(&dev);
  int cc_major, cc_minor;
  cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
  printf("Device %d: sm_%d%d\n", dev, cc_major, cc_minor);

  // Check cluster launch support
  int cluster_support = 0;
  cudaDeviceGetAttribute(&cluster_support, cudaDevAttrClusterLaunch, dev);
  printf("cudaDevAttrClusterLaunch: %d\n", cluster_support);

  int* d_result;
  cudaMalloc(&d_result, sizeof(int));
  cudaMemset(d_result, 0, sizeof(int));

  const int threads = 128;  // 4 warps
  const int smem_bytes = 256;
  cudaFuncSetAttribute(tmem_cta2_test_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
  cudaFuncSetAttribute(tmem_cta2_test_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);

  printf("\n=== Launching cta_group::2 TMEM alloc/dealloc test ===\n");
  printf("cluster(2,1,1), 1 cluster (2 CTAs = 2 blocks), %d threads/CTA, %d smem bytes\n", threads, smem_bytes);

  // cluster(2,1,1) needs gridDim.x to be a multiple of 2
  tmem_cta2_test_kernel<<<2, threads, smem_bytes>>>(d_result);
  cudaError_t err = cudaGetLastError();
  printf("cudaGetLastError: %d (%s)\n", err, cudaGetErrorString(err));
  if (err != cudaSuccess) {
    printf("LAUNCH FAILED — cta_group::2 TMEM alloc not supported on sm_%d%d\n", cc_major, cc_minor);
    printf("vid_20 M=256 path BLOCKED at hardware level.\n");
    cudaFree(d_result);
    return 1;
  }

  err = cudaDeviceSynchronize();
  printf("cudaDeviceSynchronize: %d (%s)\n", err, cudaGetErrorString(err));
  if (err != cudaSuccess) {
    printf("EXEC FAILED — tcgen05.alloc.cta_group::2 TRAPS at runtime on sm_%d%d\n", cc_major, cc_minor);
    printf("vid_20 M=256 path BLOCKED at hardware level (TMEM alloc cta_group::2 unavailable).\n");
    cudaFree(d_result);
    return 1;
  }

  int h_result = 0;
  cudaMemcpy(&h_result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
  printf("\n=== SUCCESS ===\n");
  printf("tcgen05.alloc.cta_group::2(512) WORKS on sm_%d%d!\n", cc_major, cc_minor);
  printf("Allocated TMEM base address: 0x%x\n", h_result);
  printf("dealloc.cta_group::2 also succeeded (no trap).\n");
  printf("vid_20 M=256 cta_group::2 path is HARDWARE-FEASIBLE. Proceed with kernel rewrite.\n");

  cudaFree(d_result);
  return 0;
}
