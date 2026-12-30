#include "kernels/common/prefetch.cuh"

#include "core/check.h"
#include "core/os.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"
#include "tela_cuda_archs.h"

#include <cstdint>
#include <cstddef>
#include <cstdlib>

namespace tela::kernels {

namespace {

// Env-gated so the prefetch can be disabled for A/B testing (TELA_L2_PREFETCH=0).
bool prefetch_enabled() {
  static const bool on = [] {
    const char* env = std::getenv("TELA_L2_PREFETCH");
    return env == nullptr || env[0] != '0';  // default on
  }();
  return on;
}

// Stream weight data through L2 with evict_last policy. No compute, no output.
// PDL-aware: pdl_wait at start (overlap with preceding op tail),
// pdl_launch_dependents at end (let next GEMM start early).
__global__ void prefetch_l2_kernel(const void* __restrict__ data, std::size_t bytes) {
  pdl_wait();

  const std::uint64_t pol = l2::policy<l2::Evict::last>();
  const std::byte* base = static_cast<const std::byte*>(data);
  const std::size_t vecs = bytes / 16;
  const std::uint32_t stride = gridDim.x * blockDim.x;
  const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

  for (std::size_t i = tid; i < vecs; i += stride) {
    // ld_stream: ld.global.nc.L1::no_allocate.L2::cache_hint — fills L2 with evict_last,
    // bypasses L1, discards to register. The volatile asm ensures the load is not eliminated.
    const uint4 sink = l2::ld_stream<l2::Evict::last>(base + i * 16, pol);
    (void)sink;
  }

  pdl_launch_dependents();
}

}  // namespace

void launch_prefetch_l2(const void* data, std::size_t bytes, cudaStream_t stream) {
  if (!prefetch_enabled() || !data || bytes < 16) return;
  constexpr int kThreads = 256;
  // 40 blocks = 2 blocks/SM on 20-SM Thor for full DRAM/L2 bandwidth.
  const int blocks = 40;
  const bool pdl = device_supports_pdl();
  CUDA_CHECK(pdl_launch(prefetch_l2_kernel, dim3(blocks), dim3(kThreads), 0, stream, pdl, data, bytes));
}

}  // namespace tela::kernels
