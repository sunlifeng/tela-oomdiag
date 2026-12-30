// Test tcgen05 cta_group::2 availability on sm_110a (Thor).
// TMA (cp.async.bulk.tensor) trapped on sm_110. Does cta_group::2 work?
// Also tests cluster launch (required for cta_group::2).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

__global__ __cluster_dims__(2, 1, 1)
void cta2_test_kernel(int* result) {
    extern __shared__ char smem[];
    const int tid = threadIdx.x;
    const int cta_id = blockIdx.x;

    // Allocate TMEM with cta_group::2
    uint32_t* tmem_addr = reinterpret_cast<uint32_t*>(smem);
    if (tid < 32) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"((uint32_t)__cvta_generic_to_shared(tmem_addr)),
                        "r"(128)  // 128 TMEM cols
                     : "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    // Read the allocated TMEM address
    uint32_t tmem_base = tmem_addr[0];

    // Try a tcgen05.cp with cta_group::2 (scale factor copy)
    if (tid == 0) {
        // Just test that the instruction is accepted; use a dummy smem descriptor
        uint64_t dummy_desc = 0;
        asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"
                     :: "r"(tmem_base), "l"(dummy_desc) : "memory");
    }
    __syncthreads();

    // Try tcgen05.commit with cta_group::2
    if (tid == 0) {
        uint64_t* mbar = reinterpret_cast<uint64_t*>(smem + 64);
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"((uint32_t)__cvta_generic_to_shared(mbar)) : "memory");
    }
    __syncthreads();

    // Dealloc
    if (tid < 32) {
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"
                     :: "r"(tmem_base), "r"(128) : "memory");
    }
    __syncthreads();

    if (tid == 0) atomicExch(result, cta_id + 1);
}

int main() {
    int dev = 0;
    cudaGetDevice(&dev);
    int cc_major, cc_minor;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    printf("Device %d: sm_%d%d\n", dev, cc_major, cc_minor);

    // Check cluster support
    int max_cluster_x;
    cudaDeviceGetAttribute(&max_cluster_x, cudaDevAttrClusterLaunch, dev);
    printf("Cluster launch supported: %d\n", max_cluster_x);

    int* d_result;
    cudaMalloc(&d_result, sizeof(int) * 2);
    cudaMemset(d_result, 0, sizeof(int) * 2);

    const size_t smem_bytes = 256;
    cudaFuncSetAttribute(cta2_test_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

    printf("Launching cta_group::2 test kernel (2 CTAs, cluster 2x1x1)...\n");
    cta2_test_kernel<<<2, 128, smem_bytes>>>(d_result);

    cudaError_t err = cudaGetLastError();
    printf("cudaGetLastError: %d (%s)\n", err, cudaGetErrorString(err));
    if (err != cudaSuccess) {
        printf("cta_group::2 launch FAILED on sm_%d%d\n", cc_major, cc_minor);
        printf("cta_group::2 NOT available. vid_20 BLOCKED.\n");
        return 2;
    }

    err = cudaDeviceSynchronize();
    printf("cudaDeviceSynchronize: %d (%s)\n", err, cudaGetErrorString(err));
    if (err != cudaSuccess) {
        printf("cta_group::2 execution FAILED — trap on sm_%d%d\n", cc_major, cc_minor);
        printf("cta_group::2 NOT available. vid_20 BLOCKED.\n");
        return 3;
    }

    int h_result[2] = {0, 0};
    cudaMemcpy(h_result, d_result, sizeof(int) * 2, cudaMemcpyDeviceToHost);
    printf("Results: CTA0=%d CTA1=%d (expect 1 and 2)\n", h_result[0], h_result[1]);

    if (h_result[0] == 1 && h_result[1] == 2) {
        printf("cta_group::2 WORKS on sm_%d%d! vid_20 is viable.\n", cc_major, cc_minor);
    } else {
        printf("cta_group::2 ran but unexpected results.\n");
    }

    cudaFree(d_result);
    return 0;
}
