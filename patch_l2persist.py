#!/usr/bin/env python3
"""vid_18b: L2 persist set-aside + PTX-level per-load evict policies.

cudaLimitPersistingL2CacheSize EXISTS (enum 0x06). Stream-level API does NOT.
Pivot to: cudaDeviceSetLimit + tela::l2 per-load Evict::last/first policies.
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

# Part A: l2persist namespace.
HELPER_ANCHOR = "constexpr int k_max_branches = 4;\n"
HELPER_CODE = '''constexpr int k_max_branches = 4;

// vid_18b: L2 persist set-aside for A (activations). Thor 32 MiB L2.
namespace l2persist {
static std::once_flag s_init_flag;
static bool s_set_aside_ok = false;

static inline void init_set_aside() {
  std::call_once(s_init_flag, [] {
    const std::size_t l2 = kernels::device_l2_bytes();
    if (l2 == 0) return;
    for (std::size_t frac : {std::size_t(l2 * 3 / 4), std::size_t(l2 / 2), std::size_t(l2 / 4)}) {
      if (frac == 0) continue;
      if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, frac) == cudaSuccess) {
        s_set_aside_ok = true;
        break;
      }
    }
  });
}
}  // namespace l2persist
'''
assert src.count(HELPER_ANCHOR) == 1
src = src.replace(HELPER_ANCHOR, HELPER_CODE)
print("[OK] Added l2persist namespace")

# Part B: pol_a/pol_b + first A call (appears in 2 kernels, replaceAll OK).
# Exact 6-space indent for the lambda, 6-space for the cp call.
POL_A1_OLD = (
    "    auto issue_a = [&](int kt, int st) {\n"
    "      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);\n"
    "      const int k_off = kt * k_bk_bytes;\n"
    "      w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0, c_valid ? (a_row0 + k_off) : a.q_x, a_v0 && c_valid);"
)
POL_A1_NEW = (
    "    // vid_18b: L2 evict policies - A: evict_last (persist), B: evict_first (streaming).\n"
    "    const uint64_t pol_a = tela::l2::policy<tela::l2::Evict::last>();\n"
    "    const uint64_t pol_b = tela::l2::policy<tela::l2::Evict::first>();\n"
    "    auto issue_a = [&](int kt, int st) {\n"
    "      const bool c_valid = (ab_c < 2) || ((kt * 2 + 1) < num_k64);\n"
    "      const int k_off = kt * k_bk_bytes;\n"
    "      tela::l2::cp_async16<tela::l2::Evict::last>(sm.main.A[st] + ab_sm0, c_valid ? (a_row0 + k_off) : a.q_x,\n"
    "                                                   (a_v0 && c_valid) ? 16 : 0, pol_a);"
)
cnt = src.count(POL_A1_OLD)
assert cnt == 2, f"POL_A1 count={cnt}"
src = src.replace(POL_A1_OLD, POL_A1_NEW)
print(f"[OK] pol_a/pol_b + first A call ({cnt})")

# Part C: second A call (replaceAll).
A2_OLD = "      w4a8::detail::cp_async_l2(sm.main.A[st] + ab_sm0 + 4096, c_valid ? (a_row1 + k_off) : a.q_x, a_v1 && c_valid);"
A2_NEW = (
    "      tela::l2::cp_async16<tela::l2::Evict::last>(sm.main.A[st] + ab_sm0 + 4096, c_valid ? (a_row1 + k_off) : a.q_x,\n"
    "                                                   (a_v1 && c_valid) ? 16 : 0, pol_a);"
)
cnt2 = src.count(A2_OLD)
assert cnt2 == 2, f"A2 count={cnt2}"
src = src.replace(A2_OLD, A2_NEW)
print(f"[OK] second A call ({cnt2})")

# Part D: issue_b01 — 2 cp_async_l2 calls. Each call spans 2 lines.
# Continuation line has 32 spaces (aligns with sm.main.B after cp_async_l2()
# Use a helper to match individual 2-line calls.
def replace_b_call(src, b_expr, vmask_bit, label):
    mask_c = f"{1 << vmask_bit}u"
    old = (
        f"      w4a8::detail::cp_async_l2(sm.main.B[st] + ab_sm0{b_expr}, c_valid ? (b_row[{vmask_bit}] + k_off) : a.q_w,\n"
        f"                                ((b_vmask & {mask_c}) != 0u) && c_valid);"
    )
    new = (
        f"      tela::l2::cp_async16<tela::l2::Evict::first>(sm.main.B[st] + ab_sm0{b_expr}, c_valid ? (b_row[{vmask_bit}] + k_off) : a.q_w,\n"
        f"                                                    (((b_vmask & {mask_c}) != 0u) && c_valid) ? 16 : 0, pol_b);"
    )
    c = src.count(old)
    assert c == 2, f"{label} count={c} expected 2"
    return src.replace(old, new), c

src, c0 = replace_b_call(src, "", 0, "B[0]")
src, c1 = replace_b_call(src, " + 4096", 1, "B[1]")
src, c2 = replace_b_call(src, " + 8192", 2, "B[2]")
src, c3 = replace_b_call(src, " + 12288", 3, "B[3]")
print(f"[OK] B calls ({c0}+{c1}+{c2}+{c3})")

# Part E: init_set_aside before tcgen05 launch (unique, 1 match).
LAUNCH_OLD = (
    "      const int sm_count = kernels::device_sm_count();\n"
    "      const int grid = std::min(total_tiles, sm_count);\n"
    "      CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_tcgen05_kernel<Epilogue, HasBias, HasBranch>, dim3(grid),\n"
    "                                     dim3(k_threads), k_tcgen_bytes, stream, pdl, args));\n"
    "      return;"
)
LAUNCH_NEW = (
    "      const int sm_count = kernels::device_sm_count();\n"
    "      const int grid = std::min(total_tiles, sm_count);\n"
    "      // vid_18b: reserve L2 persist set-aside (Thor 32MB L2, 75% default).\n"
    "      l2persist::init_set_aside();\n"
    "      CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_tcgen05_kernel<Epilogue, HasBias, HasBranch>, dim3(grid),\n"
    "                                     dim3(k_threads), k_tcgen_bytes, stream, pdl, args));\n"
    "      return;"
)
cnt5 = src.count(LAUNCH_OLD)
assert cnt5 == 1, f"launch count={cnt5}"
src = src.replace(LAUNCH_OLD, LAUNCH_NEW)
print("[OK] init_set_aside before tcgen05 launch")

with open(SRC, "w") as f:
    f.write(src)
print(f"[DONE] Patched {SRC}")
