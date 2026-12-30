#!/usr/bin/env python3
"""vid_20: cta_group::2 + cluster(2,1,1) + M-split epilogue fix.

Under cta_group::2, MMA M=128 splits: CTA0=rows 0-63, CTA1=rows 64-127.
Each CTA's TMEM is local (rows 0-63 per CTA).
The epilogue must offset M addressing by +64 for CTA1.

Changes:
1. Kernel: __cluster_dims__(2,1,1)
2. All tcgen05: cta_group::1 → cta_group::2 (alloc, cp_sf, commit, dealloc, mma)
3. Tile mapping: cta_id = blockIdx.x >> 1 (cluster pair = same tile)
4. Grid: total_tiles * 2 (2 CTAs per tile), rounded to even
5. Epilogue M-offset: cta_m_off = (blockIdx.x & 1) * 64
   - Pass bm + cta_m_off to scale_fp4_acc, add_svd_r32, add_branches, store_epilogue
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

changes = []

# 1. Add __cluster_dims__(2,1,1) to the tcgen05 kernel
KERNEL_OLD = "__global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_tcgen05_kernel(TELA_GRID_CONSTANT GemmArgs a) {"
KERNEL_NEW = "__cluster_dims__(2, 1, 1) __global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_tcgen05_kernel(TELA_GRID_CONSTANT GemmArgs a) {"
if KERNEL_OLD not in src:
    print("[ERROR] kernel declaration not found")
    sys.exit(1)
src = src.replace(KERNEL_OLD, KERNEL_NEW)
changes.append("Added __cluster_dims__(2,1,1)")

# 2. Change all cta_group::1 → cta_group::2 in tcgen05 instructions
replacements = [
    ('"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"',
     '"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"'),
    ('"tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"',
     '"tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"'),
    ('"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"',
     '"tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"'),
    ('"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"',
     '"tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"'),
    ('"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\\n\\t"',
     '"tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\\n\\t"'),
]
for old, new in replacements:
    count = src.count(old)
    if count == 0:
        print(f"[WARN] not found: {old[:60]}...")
        continue
    src = src.replace(old, new)
    changes.append(f"cta_group::1→2: {old[1:50]}...")

# 3. Tile mapping: cta_id = blockIdx.x >> 1 (after the early-exit check)
#    Change: "if (int(blockIdx.x) >= total_tiles) return;"
#    To:     "if ((int(blockIdx.x) >> 1) >= total_tiles) return;"
EARLY_EXIT_OLD = "  if (int(blockIdx.x) >= total_tiles) return;\n\n  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();\n  const int k_bytes = a.K >> 1;\n  const int num_k64 = a.K >> 6;\n  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;"
# This pattern appears once in tcgen05 kernel (line ~1001) and once in the a8 kernel (line ~1250)
# We need to be specific — only change the FIRST occurrence (tcgen05 kernel)
# Let's find it by context

# The tcgen05 kernel's early exit is right after the kernel signature + smem setup
TCGEN05_EARLY_EXIT = """  if (int(blockIdx.x) >= total_tiles) return;

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();
  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;"""

TCGEN05_EARLY_EXIT_NEW = """  if ((int(blockIdx.x) >> 1) >= total_tiles) return;

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();
  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;
  // vid_20: cta_group::2 M-split — CTA1 owns M rows 64..127
  const int cta_m_off = (int(blockIdx.x) & 1) * 64;"""

# Check if this exact text appears (might have slight whitespace diffs)
if TCGEN05_EARLY_EXIT not in src:
    # Try to find just the early exit line in the tcgen05 kernel
    # Look for the pattern near line 1001
    idx = src.find("  if (int(blockIdx.x) >= total_tiles) return;")
    if idx == -1:
        print("[ERROR] early exit not found")
        sys.exit(1)
    # Check if the next few lines match
    snippet = src[idx:idx+300]
    if "warp_coord<2>" in snippet and "num_k64" in snippet:
        # This is the tcgen05 kernel's early exit
        src = src[:idx] + TCGEN05_EARLY_EXIT_NEW + src[idx+len(TCGEN05_EARLY_EXIT):]
        changes.append("Tile mapping: blockIdx.x >> 1 + cta_m_off")
    else:
        print("[ERROR] early exit context doesn't match tcgen05 kernel")
        print(f"Snippet: {snippet[:200]}")
        sys.exit(1)
else:
    src = src.replace(TCGEN05_EARLY_EXIT, TCGEN05_EARLY_EXIT_NEW, 1)
    changes.append("Tile mapping: blockIdx.x >> 1 + cta_m_off")

# 4. Fix the tile loop: "for (int cta_id = int(blockIdx.x); cta_id < total_tiles; cta_id += int(gridDim.x))"
# Change to: "for (int cta_id = int(blockIdx.x) >> 1; cta_id < total_tiles; cta_id += int(gridDim.x) >> 1)"
LOOP_OLD = "  for (int cta_id = int(blockIdx.x); cta_id < total_tiles; cta_id += int(gridDim.x)) {\n    int tile_m = 0, tile_n = 0;\n    if (a.m_major) map_cta_group(cta_id, n_tiles, m_tiles, a.grp_n, tile_n, tile_m);\n    else map_cta_group(cta_id, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);\n\n    const int bm = tile_m * k_bm;\n    const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);"

LOOP_NEW = "  for (int cta_id = int(blockIdx.x) >> 1; cta_id < total_tiles; cta_id += int(gridDim.x) >> 1) {\n    int tile_m = 0, tile_n = 0;\n    if (a.m_major) map_cta_group(cta_id, n_tiles, m_tiles, a.grp_n, tile_n, tile_m);\n    else map_cta_group(cta_id, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);\n\n    const int bm = tile_m * k_bm + cta_m_off;\n    const int bn = k_dual ? (tile_n * 128) : (tile_n * k_bn);"

if LOOP_OLD not in src:
    print("[ERROR] tile loop not found")
    # Try to find the loop
    idx = src.find("for (int cta_id = int(blockIdx.x); cta_id < total_tiles;")
    if idx >= 0:
        print(f"Found at offset {idx}, but context doesn't match exactly")
        print(src[idx:idx+300])
    sys.exit(1)
src = src.replace(LOOP_OLD, LOOP_NEW, 1)
changes.append("Tile loop: blockIdx.x >> 1 + bm += cta_m_off")

# 5. Grid: total_tiles * 2
GRID_OLD = "      const int sm_count = kernels::device_sm_count();\n      const int grid = std::min(total_tiles, sm_count);"
GRID_NEW = "      const int sm_count = kernels::device_sm_count();\n      // vid_20: cluster(2,1,1) — 2 CTAs per tile\n      int grid = std::min(total_tiles * 2, sm_count);\n      if (grid & 1) grid += 1;  // round up for cluster pair"
if GRID_OLD not in src:
    print("[ERROR] grid declaration not found")
    sys.exit(1)
src = src.replace(GRID_OLD, GRID_NEW)
changes.append("Grid: total_tiles * 2, rounded to even")

# 6. Fix the a_v0/a_v1 M-bound checks to use the CTA-local bm (without cta_m_off)
# Currently: "const bool a_v0 = (bm + ab_r0) < a.M;" — bm now includes cta_m_off, so this is correct
# But we need to make sure the A load addresses also use the correct M row.
# a_row0 = a.q_x + wide_off(min(bm + ab_r0, a.M - 1), ...) — with bm including cta_m_off, this is correct.
# No change needed — the bm offset propagates correctly through a_v0/a_v1/a_row0/a_row1.

# 7. The epilogue functions (scale_fp4_acc, add_svd_r32, add_branches, store_epilogue)
# are called with `bm` which now includes cta_m_off. So they'll use the correct M offset.
# scale_fp4_acc(acc, ..., a.M, bm, wm, gid) — bm already offset, correct.
# add_svd_r32(smem_raw, ..., a.M, a.N, bm, bn, acc) — bm already offset, correct.
# store_epilogue(..., a.M, a.N, bm, bn, ...) — bm already offset, correct.

# Report
for c in changes:
    print(f"[OK] {c}")
print(f"\nTotal changes: {len(changes)}")

with open(SRC, "w") as f:
    f.write(src)
print(f"[DONE] Patched {SRC}")
