// sm_110a CUDA-core NVFP4 GEMV path (path B).
// Decodes NVFP4 (e2m1 + UE4M3 block scale + per-row global scale) on the fly
// with cvt.rn.f16x2.e2m1x2 where available and accumulates in FP32.
// Intended for small-batch decode; keeps the SM120 tcgen05/MMA master loop untouched.

#include "kernels/linear/nvfp4_internal.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/norm/find_mod.cuh"
#include "kernels/common/launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::linear::nvfp4::detail {

namespace {

__device__ __forceinline__ void decode_e2m1x8_sm110(std::uint32_t w, float (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1100
  std::uint32_t h0, h1, h2, h3;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "mov.b32 {b0, b1, b2, b3}, %4;\n"
      "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w));
  __half2 p0, p1, p2, p3;
  std::memcpy(&p0, &h0, sizeof(p0));
  std::memcpy(&p1, &h1, sizeof(p1));
  std::memcpy(&p2, &h2, sizeof(p2));
  std::memcpy(&p3, &h3, sizeof(p3));
  const float2 f0 = __half22float2(p0), f1 = __half22float2(p1);
  const float2 f2 = __half22float2(p2), f3 = __half22float2(p3);
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    out[j] = decode_e2m1(static_cast<std::uint8_t>((w >> (j * 4)) & 0xFu));
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask);
  return v;
}

__device__ __forceinline__ void load_block16(const std::uint8_t* codes, int row, int kb, int row_bytes,
                                             float (&out)[16]) {
  const std::uint8_t* ptr = codes + std::size_t(row) * row_bytes + std::size_t(kb) * 8;
  std::uint32_t w0, w1;
  std::memcpy(&w0, ptr, sizeof(w0));
  std::memcpy(&w1, ptr + 4, sizeof(w1));
  float q0[8], q1[8];
  decode_e2m1x8_sm110(w0, q0);
  decode_e2m1x8_sm110(w1, q1);
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[j] = q0[j];
    out[8 + j] = q1[j];
  }
}

__device__ __forceinline__ float block_scale(const std::uint32_t* packed, int row, int kb, int stride, float s2) {
  const std::uint32_t p = packed[std::size_t(kb >> 2) * stride + row];
  const std::uint8_t sf = static_cast<std::uint8_t>((p >> ((kb & 3) * 8)) & 0xFFu);
  return decode_ue4m3(sf) * s2;
}

struct GemvArgs {
  const std::uint8_t* q_x;
  const std::uint32_t* s_x_u32;
  const float* x_scale_2;
  const std::uint8_t* q_w;
  const std::uint32_t* s_w_u32;
  const float* w_scale_2;
  const __nv_bfloat16* lora_t;
  const __nv_bfloat16* lora_up;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  SwiGLUBranch branches[k_max_swiglu_branches];
  int branch_count;
  int M, N, K, s_x_stride, s_w_stride, rank;
};

constexpr int k_mb = 16;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch>
__global__ void nvfp4_gemv_sm110_kernel(GemvArgs a) {
  constexpr bool k_dual = (Epilogue == EpilogueKind::dual_swiglu);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int out_cols = k_dual ? (a.N >> 1) : a.N;
  const int n = blockIdx.x * k_warps + warp;
  if (n >= out_cols) return;

  const int row_bytes = a.K >> 1;
  const int k_blocks = a.K >> 4;  // K is divisible by 64
  const float w_s2 = *a.w_scale_2;
  const int up_row = k_dual ? (n + out_cols) : n;

  for (int mb = 0; mb < a.M; mb += k_mb) {
    const int mcnt = min(k_mb, a.M - mb);
    float acc[k_mb];
    float acc_up[k_mb];
    #pragma unroll
    for (int mi = 0; mi < k_mb; ++mi) {
      acc[mi] = 0.0f;
      acc_up[mi] = 0.0f;
    }

    // Each lane walks a strided subset of 16-element K blocks; the same A block
    // is shared across the warp and hits L1.
    float lane_sum_g[k_mb];
    float lane_sum_u[k_mb];
    #pragma unroll
    for (int mi = 0; mi < k_mb; ++mi) {
      lane_sum_g[mi] = 0.0f;
      lane_sum_u[mi] = 0.0f;
    }

    for (int kb = lane; kb < k_blocks; kb += 32) {
      float wq[16], uq[16];
      load_block16(a.q_w, n, kb, row_bytes, wq);
      const float ws = block_scale(a.s_w_u32, n, kb, a.s_w_stride, w_s2);
      if constexpr (k_dual) {
        load_block16(a.q_w, up_row, kb, row_bytes, uq);
      }
      const float us = k_dual ? block_scale(a.s_w_u32, up_row, kb, a.s_w_stride, w_s2) : 0.0f;

      for (int mi = 0; mi < mcnt; ++mi) {
        const int m = mb + mi;
        float xq[16];
        load_block16(a.q_x, m, kb, row_bytes, xq);
        const float xs = block_scale(a.s_x_u32, m, kb, a.s_x_stride, a.x_scale_2[m]);
        float pg = 0.0f, pu = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float xv = xq[j] * xs;
          pg = fmaf(wq[j] * ws, xv, pg);
          if constexpr (k_dual) pu = fmaf(uq[j] * us, xv, pu);
        }
        lane_sum_g[mi] += pg;
        lane_sum_u[mi] += pu;
      }
    }

    #pragma unroll
    for (int mi = 0; mi < mcnt; ++mi) {
      acc[mi] = warp_sum(lane_sum_g[mi]);
      if constexpr (k_dual) acc_up[mi] = warp_sum(lane_sum_u[mi]);
    }
    if (lane != 0) continue;

    // Low-rank correction (rank 32), matching add_svd_r32 in the SM120 kernel.
    if (a.rank == k_default_rank && a.lora_t && a.lora_up) {
      const int R = a.rank;
      for (int mi = 0; mi < mcnt; ++mi) {
        const int m = mb + mi;
        const __nv_bfloat16* t_ptr = a.lora_t + std::size_t(m) * R;
        const __nv_bfloat16* u_ptr = a.lora_up + std::size_t(k_dual ? up_row : n) * R;
        float lg = 0.0f, lu = 0.0f;
        for (int r = 0; r < R; ++r) {
          const float tv = __bfloat162float(t_ptr[r]);
          const float uv = __bfloat162float(u_ptr[r]);
          lg = fmaf(tv, uv, lg);
          if constexpr (k_dual) lu = fmaf(tv, __bfloat162float(u_ptr[std::size_t(out_cols) * R + r]), lu);
        }
        acc[mi] += lg;
        if constexpr (k_dual) acc_up[mi] += lu;
      }
    }

    // SwiGLU branch corrections, matching add_branches_bf16 in int4_common.cuh.
    if constexpr (HasBranch) {
      for (int b = 0; b < a.branch_count; ++b) {
        const SwiGLUBranch& br = a.branches[b];
        const int R = br.rank;
        if (!br.mid || !br.up || R <= 0) continue;
        for (int mi = 0; mi < mcnt; ++mi) {
          const int m = mb + mi;
          const __nv_bfloat16* t_ptr = br.mid + std::size_t(m) * R;
          const __nv_bfloat16* u_ptr = br.up + std::size_t(k_dual ? up_row : n) * R;
          float bg = 0.0f, bu = 0.0f;
          for (int r = 0; r < R; ++r) {
            const float tv = __bfloat162float(t_ptr[r]);
            const float uv = __bfloat162float(u_ptr[r]);
            bg = fmaf(tv, uv, bg);
            if constexpr (k_dual) bu = fmaf(tv, __bfloat162float(u_ptr[std::size_t(out_cols) * R + r]), bu);
          }
          acc[mi] += bg;
          if constexpr (k_dual) acc_up[mi] += bu;
        }
      }
    }

    for (int mi = 0; mi < mcnt; ++mi) {
      const int m = mb + mi;
      float v = acc[mi];
      if constexpr (HasBias) v += __bfloat162float(a.bias[n]);
      if constexpr (k_dual) {
        v = v / (1.0f + __expf(-v)) * acc_up[mi];
        a.y[std::size_t(m) * out_cols + n] = __float2bfloat16_rn(v);
      } else if constexpr (Epilogue == EpilogueKind::gate) {
        const int g_row = a.gate.begin + m;
        const int mod = norm::find_mod(a.gate.ranges, a.gate.count, a.gate.row_mod, g_row);
        const float gv = a.gate.table[std::size_t(mod) * a.gate.stride + n];
        __nv_bfloat16* h_ptr = a.gate.h + std::size_t(g_row) * out_cols + n;
        const float hv = __bfloat162float(*h_ptr) + v * gv;
        *h_ptr = __float2bfloat16_rn(hv);
      } else {
        a.y[std::size_t(m) * out_cols + n] = __float2bfloat16_rn(v);
      }
    }
  }
}

template <EpilogueKind Epilogue, bool HasBias, bool HasBranch>
void launch_typed(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, const SwiGLUBranch* branches,
                  int branch_count, cudaStream_t stream) {
  GemvArgs args{};
  args.q_x = static_cast<const std::uint8_t*>(x.codes);
  args.s_x_u32 = reinterpret_cast<const std::uint32_t*>(x.block_scale);
  args.x_scale_2 = x.scale;
  args.q_w = static_cast<const std::uint8_t*>(w.codes);
  args.s_w_u32 = reinterpret_cast<const std::uint32_t*>(w.block_scale);
  args.w_scale_2 = w.scale;
  args.lora_t = x.lora_t;
  args.lora_up = w.lora_up;
  args.bias = w.bias;
  args.y = y;
  args.gate = gate;
  args.branch_count = branch_count;
  if constexpr (HasBranch)
    for (int i = 0; i < branch_count; ++i) args.branches[i] = branches[i];
  args.M = x.rows;
  args.N = w.rows;
  args.K = w.cols;
  args.s_x_stride = x.scale_stride > 0 ? x.scale_stride : scale_row_stride(x.rows);
  args.s_w_stride = w.scale_stride > 0 ? w.scale_stride : scale_row_stride(w.rows);
  args.rank = w.rank;

  const int out_cols = (Epilogue == EpilogueKind::dual_swiglu) ? (w.rows >> 1) : w.rows;
  const dim3 grid((out_cols + k_warps - 1) / k_warps);
  nvfp4_gemv_sm110_kernel<Epilogue, HasBias, HasBranch><<<grid, k_threads, 0, stream>>>(args);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

// Same signature as the SM120 GEMM entry point so nvfp4_quant.cu needs no changes.
void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path, const SwiGLUBranch* branches, int branch_count) {
  if (path != Path::base)
    throw std::runtime_error("nvfp4 gemv sm110a: only Path::base is implemented (w4a8 pending)");
  if (x.rows < 0 || w.rows < 0 || w.cols <= 0)
    throw std::invalid_argument("nvfp4 gemv: invalid dimensions");
  if (branch_count < 0 || branch_count > k_max_swiglu_branches || (branch_count > 0 && !branches))
    throw std::invalid_argument("nvfp4 gemv: invalid branch count");
  if (x.cols != w.cols)
    throw std::runtime_error("nvfp4 gemv: activations have " + std::to_string(x.cols) + " cols, weight has " +
                             std::to_string(w.cols));
  if (x.hadamard != w.hadamard)
    throw std::invalid_argument("nvfp4 gemv: activation hadamard disagrees with weight hadamard");
  if (epilogue == EpilogueKind::dual_swiglu && w.bias)
    throw std::invalid_argument("nvfp4 gemv: DualSwiGLU does not support bias");
  if (x.rows == 0 || w.rows == 0) return;
  if (w.cols % k_mma_k != 0)
    throw std::runtime_error("nvfp4 gemv: cols (" + std::to_string(w.cols) + ") must be divisible by 64");
  if (w.rows % 8 != 0)
    throw std::runtime_error("nvfp4 gemv: rows (" + std::to_string(w.rows) + ") must be divisible by 8");
  if (epilogue == EpilogueKind::dual_swiglu && (w.rows % 16) != 0)
    throw std::runtime_error("nvfp4 gemv: DualSwiGLU rows must be divisible by 16");
  if (w.scale_stride != 0 && (w.scale_stride < w.rows || (w.scale_stride % 4) != 0))
    throw std::invalid_argument("nvfp4 gemv: invalid weight scale_stride");
  if (!x.codes || !x.block_scale || !x.scale || !w.codes || !w.block_scale || !w.scale)
    throw std::invalid_argument("nvfp4 gemv: null operand or scale pointer");
  if (x.group_size != 0 && x.group_size != k_block_elems)
    throw std::invalid_argument("nvfp4 gemv: expected NVFP4 coded activations (group_size=16)");
  if (!is_aligned_16(x.codes) || !is_aligned_16(w.codes) || !is_aligned_16(x.block_scale) ||
      !is_aligned_16(w.block_scale))
    throw std::invalid_argument("nvfp4 gemv: operand codes and block_scale must be 16-byte aligned");
  if (w.rank != 0) {
    if (w.rank != k_default_rank)
      throw std::invalid_argument("nvfp4 gemv: unsupported rank " + std::to_string(w.rank));
    if (x.rank != w.rank || !x.lora_t || !w.lora_up || !is_aligned_16(x.lora_t) || !is_aligned_16(w.lora_up))
      throw std::invalid_argument("nvfp4 gemv: rank-32 weight requires matching aligned x.lora_t and w.lora_up");
  }
  const int s_x_stride = x.scale_stride > 0 ? x.scale_stride : scale_row_stride(x.rows);
  if (s_x_stride < x.rows || (s_x_stride % 4) != 0)
    throw std::invalid_argument("nvfp4 gemv: invalid activation scale_stride");
  if (epilogue == EpilogueKind::gate) {
    if (!gate.h || !gate.table || (!gate.ranges && !gate.row_mod) || gate.count < 0 || gate.begin < 0 ||
        (gate.stride % 8) != 0)
      throw std::invalid_argument("nvfp4 gemv: invalid gate epilogue arguments");
    if (!is_aligned_16(gate.h) || !is_aligned_16(gate.table))
      throw std::invalid_argument("nvfp4 gemv: gate h and table must be 16-byte aligned");
    if (w.bias) launch_typed<EpilogueKind::gate, true, false>(x, w, y, gate, nullptr, 0, stream);
    else launch_typed<EpilogueKind::gate, false, false>(x, w, y, gate, nullptr, 0, stream);
  } else {
    if (!y) throw std::invalid_argument("nvfp4 gemv: null output pointer");
    if (!is_aligned_16(y)) throw std::invalid_argument("nvfp4 gemv: output y must be 16-byte aligned");
    if (epilogue == EpilogueKind::dual_swiglu) {
      if (branch_count > 0)
        launch_typed<EpilogueKind::dual_swiglu, false, true>(x, w, y, gate, branches, branch_count, stream);
      else
        launch_typed<EpilogueKind::dual_swiglu, false, false>(x, w, y, gate, nullptr, 0, stream);
    } else {
      if (w.bias) launch_typed<EpilogueKind::plain, true, false>(x, w, y, gate, nullptr, 0, stream);
      else launch_typed<EpilogueKind::plain, false, false>(x, w, y, gate, nullptr, 0, stream);
    }
  }
}

}  // namespace tela::linear::nvfp4::detail
