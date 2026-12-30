#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace tela::kernels {

// Pure L2 prefetch: stream weight data through L2 with evict_last policy.
// No compute, no output. Warms L2 so the subsequent GEMM's weight loads hit L2
// instead of DRAM. PDL-aware (overlaps with preceding op's tail via griddepcontrol).
//
// Controlled by env TELA_L2_PREFETCH (1=on default, 0=off for A/B test).
void launch_prefetch_l2(const void* data, std::size_t bytes, cudaStream_t stream);

}  // namespace tela::kernels
