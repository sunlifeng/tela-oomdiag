#!/usr/bin/env python3
"""vid_18a: Remove redundant tcgen05.fence::after_thread_sync between cp_sf and mma_fp4.

PTX 9.7.16.6.2: tcgen05.cp and tcgen05.mma issued by the SAME thread are implicitly
well-ordered — no fence needed between them for visibility. Both cp_sf (tcgen05.cp)
and mma_fp4 (tcgen05.mma) are inside `if (tid == 0)` — same thread.

The fence (fence_after_sync = tcgen05.fence::after_thread_sync) is a ZERO-SASS
code-motion barrier (cicuvc/nvidia-sass-document). It does NOT wait on TMEM writes.
ThunderKittens 2.0 removed this exact fence + recovered ~20-30 TFLOP/s on NVFP4.

Surgical: remove ONLY the fence between cp_sf and mma_fp4 (line ~1162).
KEEP:
  - fence at line ~1146 (before cp_sf, between __syncthreads and tcgen05.cp —
    cross-proxy SMEM visibility, conservative)
  - fence at line ~1186 (cross-warp MMA→epilogue handoff — different warps,
    DeepGEMM/FlashInfer keep this one)
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

# Unique context: the fence_after_sync() BETWEEN the last cp_sf call and the
# mma_fp4 setup (da = make_smem_desc). This is inside `if (tid == 0)`.
OLD = """                make_sf_smem_desc(&sm.main.sB[st][1][128], 16, 128, 0));
          fence_after_sync();
          const uint64_t da = make_smem_desc(sm.main.A[st]);"""

NEW = """                make_sf_smem_desc(&sm.main.sB[st][1][128], 16, 128, 0));
          // vid_18a: removed tcgen05.fence::after_thread_sync here (between cp_sf
          // and mma_fp4, both on tid==0). PTX 9.7.16.6.2 implicit cp<->mma pipeline
          // ordering makes it redundant; zero-SASS code-motion barrier (TK 2.0).
          const uint64_t da = make_smem_desc(sm.main.A[st]);"""

count = src.count(OLD)
if count != 1:
    print(f"[ERROR] found {count} matches for cp_sf->mma fence (expected 1)")
    sys.exit(1)
src = src.replace(OLD, NEW)
print("[OK] Removed fence_after_sync between cp_sf and mma_fp4 (tid==0 same-thread)")

# Verify we did NOT touch the cross-warp MMA->epilogue fence (line ~1186).
# That one is: __syncthreads();\n        fence_after_sync();\n\n      }
# (after mma_phase[st] ^= 1, before the epilogue ld_c8 block)
epi_check = """        mma_phase[st] ^= 1;
        __syncthreads();
        fence_after_sync();

      }"""
if epi_check not in src:
    print("[ERROR] cross-warp MMA->epilogue fence unexpectedly changed — ABORT")
    sys.exit(1)
print("[OK] Cross-warp MMA->epilogue fence preserved (line ~1186)")

# Verify line 1146 fence (before cp_sf) preserved
pre_check = """        if (tid == 0) {
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          const uint32_t sfa_base = (kt & 1) ? kTmemColsSFA2 : kTmemColsSFA;"""
if pre_check not in src:
    print("[ERROR] pre-cp_sf fence (line ~1146) unexpectedly changed — ABORT")
    sys.exit(1)
print("[OK] Pre-cp_sf fence preserved (line ~1146, conservative)")

with open(SRC, "w") as f:
    f.write(src)
print(f"[DONE] Patched {SRC}")
