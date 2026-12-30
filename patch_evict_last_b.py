#!/usr/bin/env python3
"""evict_last L2 hint for tcgen05 weight B loads.

The tcgen05 kernel (109's production NVFP4 path) uses w4a8::detail::cp_async_l2
for weight B, which issues cp.async.cg.shared.global.L2::128B (burst hint only,
no eviction policy). The kernel is persistent (each CTA loops over multiple tiles,
reloading B for M-tiles sharing an N-tile). Adding l2::Evict::last keeps B in
32MB L2 for cross-tile/cross-CTA reuse. The sm_120 TMA-ws path already does this
(line 1472); tcgen05 was missing it.

Changes:
1. Add cp_async_b_last helper (mirrors cp_async_l2 signature, adds evict_last policy)
2. Replace w4a8::detail::cp_async_l2(sm.main.B with cp_async_b_last(sm.main.B
   (only the 4 B-load call sites in issue_b01/issue_b23; A loads in issue_a unchanged)

No control flow change. No numerics change (cache hint only). ~12 LoC.

Reversible: python3 revert_evict_last.py
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

# Backup
with open(SRC + ".bak_evict_last", "w") as f:
    f.write(src)
print(f"[OK] backup -> {SRC}.bak_evict_last")

changes = []

# Patch 1: add helper function after tcgen05_detail namespace close
P1_OLD = "} // namespace tcgen05_detail\n"
P1_NEW = (
    "} // namespace tcgen05_detail\n\n"
    "// evict_last L2 cache hint for weight B: keeps B in L2 across persistent-kernel\n"
    "// tile iterations for cross-tile/cross-CTA reuse. Mirrors cp_async_l2 signature\n"
    "// but adds l2::Evict::last policy (the sm_120 TMA-ws path already uses this for B).\n"
    "__device__ __forceinline__ void cp_async_b_last(void* smem_ptr, const void* gmem_ptr, bool pred) {\n"
    "  const int src_size = pred ? 16 : 0;\n"
    "  l2::cp_async16<l2::Evict::last>(smem_ptr, gmem_ptr, src_size, l2::policy<l2::Evict::last>());\n"
    "}\n"
)
c1 = src.count(P1_OLD)
assert c1 == 1, f"[ERROR] namespace close found {c1}x, expected 1"
src = src.replace(P1_OLD, P1_NEW)
changes.append("added cp_async_b_last helper after tcgen05_detail namespace")

# Patch 2: replace B loads in issue_b01/issue_b23 (replaceAll: sm.main.B is unique to tcgen05 B path)
P2_OLD = "w4a8::detail::cp_async_l2(sm.main.B"
P2_NEW = "cp_async_b_last(sm.main.B"
c2 = src.count(P2_OLD)
assert c2 == 8, f"[ERROR] B-load pattern found {c2}x, expected 8 (2 tile-mapping branches x 4 B loads each)"
src = src.replace(P2_OLD, P2_NEW)
changes.append(f"replaced {c2} B-load calls with cp_async_b_last (both tile-mapping branches)")

with open(SRC, "w") as f:
    f.write(src)
for c in changes:
    print(f"[OK] {c}")
print(f"\nTotal: {len(changes)} patches applied")
