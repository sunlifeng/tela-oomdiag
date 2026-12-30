#!/usr/bin/env python3
"""vid_20 v3: M=256 cta_group::2 cooperative tile-mapping rewrite.

Key design: M=256 cluster tile (each CTA owns 128 rows, cluster covers 256).
This structurally avoids the v2 M=128 failure (64-row-per-CTA epilogue garbage)
because per-CTA work is identical to cta_group::1 — the epilogue reads the full
128 rows per CTA, all valid.

Hardware-verified: tcgen05.alloc.cta_group::2(512) works on sm_110 (test passed).
TMEM/SMEM budget fits (512-col cap, 227KB smem cap, 18KB headroom).

Changes (all in nvfp4_gemm_120a.cu, tcgen05 path only):
 1. MmaAtom: SM100_MMA_MXF4_SS<128> → SM100_MMA_MXF4_2x1SM_SS<256>
 2-6. Five tcgen05 PTX strings: cta_group::1 → cta_group::2
 7. Kernel: add __cluster_dims__(2,1,1)
 8. tcgen05 kernel body: m_tiles=(M+255)/256, early exit blockIdx>>1,
    cta_m_off=(blockIdx&1)*128, tile loop blockIdx>>1 stride gridDim>>1,
    bm=tile_m*256+cta_m_off
 9. Loop-end sync: stride gridDim>>1
 10. Launch function: m_tiles=(x.rows+255)/256
 11. Launch grid: total_tiles*2, rounded to even
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

changes = []

# --- 1. MmaAtom typedef ---
OLD = "using MmaAtom = SM100_MMA_MXF4_SS<float_e2m1_t, float_e2m1_t, float, float_ue4m3_t,\n                                  128, 128, 16, UMMA::Major::K, UMMA::Major::K>;"
NEW = "using MmaAtom = SM100_MMA_MXF4_2x1SM_SS<float_e2m1_t, float_e2m1_t, float, float_ue4m3_t,\n                                        256, 128, 16, UMMA::Major::K, UMMA::Major::K>;"
assert OLD in src, "[ERROR] MmaAtom not found"
src = src.replace(OLD, NEW)
changes.append("MmaAtom: SS<128> -> 2x1SM_SS<256>")

# --- 2. cp_sf PTX ---
OLD = '"tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"'
NEW = '"tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"'
assert OLD in src, "[ERROR] cp_sf PTX not found"
src = src.replace(OLD, NEW)
changes.append("cp_sf: cta_group::1 -> 2")

# --- 3. tmem_alloc PTX ---
OLD = '"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"'
NEW = '"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"'
assert OLD in src, "[ERROR] tmem_alloc PTX not found"
src = src.replace(OLD, NEW)
changes.append("tmem_alloc: cta_group::1 -> 2")

# --- 4. tmem_dealloc PTX ---
OLD = '"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"'
NEW = '"tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"'
assert OLD in src, "[ERROR] tmem_dealloc PTX not found"
src = src.replace(OLD, NEW)
changes.append("tmem_dealloc: cta_group::1 -> 2")

# --- 5. tcgen05_commit PTX ---
OLD = '"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"'
NEW = '"tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"'
assert OLD in src, "[ERROR] tcgen05_commit PTX not found"
src = src.replace(OLD, NEW)
changes.append("tcgen05_commit: cta_group::1 -> 2")

# --- 6. mma_fp4 PTX ---
OLD = '"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\\n\\t"'
NEW = '"tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%5], [%6], p;\\n\\t"'
assert OLD in src, "[ERROR] mma_fp4 PTX not found"
src = src.replace(OLD, NEW)
changes.append("mma_fp4: cta_group::1 -> 2")

# --- 7. Kernel declaration: add __cluster_dims__(2,1,1) ---
OLD = "__global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_tcgen05_kernel(TELA_GRID_CONSTANT GemmArgs a) {"
NEW = "__cluster_dims__(2, 1, 1) __global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_tcgen05_kernel(TELA_GRID_CONSTANT GemmArgs a) {"
assert OLD in src, "[ERROR] kernel declaration not found"
src = src.replace(OLD, NEW)
changes.append("kernel: added __cluster_dims__(2,1,1)")

# --- 8. Big block in tcgen05 kernel body ---
# This block is unique because it contains mma_phase[k_stages], which only
# exists in the tcgen05 kernel (not the a8 or tma_ws kernels).
BIG_OLD = """  const int m_tiles = (a.M + k_bm - 1) / k_bm;
  const int total_tiles = m_tiles * n_tiles;
  if (int(blockIdx.x) >= total_tiles) return;

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();
  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;

  const int ab_r0 = tid >> 2;
  const int ab_c = tid & 3;
  const int ab_sm0 = int4::detail::swizzle64_offset(ab_r0, ab_c);
  const bool is_sf_a = tid < 64;
  const bool is_sf_b = (tid >= 64) && (tid < 192);
  const int sa_sub = tid >> 5;
  const int sa_r = (tid & 31) * 4;
  const int t_sb = tid - 64;
  const int sb_sub = t_sb >> 6;
  const int sb_r = (t_sb & 63) * 4;

  kernels::pdl_wait();

  using namespace tcgen05_detail;
  mbarrier_init_imm<1>(&mbar_full[0]);
  mbarrier_init_imm<1>(&mbar_full[1]);
  mbarrier_init_imm<1>(&mbar_full[2]);
  fence_mbarrier_init();
  tmem_alloc(tmem_addr_ptr);
  const uint32_t tmem_base = *tmem_addr_ptr;
  const uint64_t idesc[2] = {make_idesc(0), make_idesc(0)};
  uint32_t mma_phase[k_stages] = {0, 0, 0};

  for (int cta_id = int(blockIdx.x); cta_id < total_tiles; cta_id += int(gridDim.x)) {
    int tile_m = 0, tile_n = 0;
    if (a.m_major) map_cta_group(cta_id, n_tiles, m_tiles, a.grp_n, tile_n, tile_m);
    else map_cta_group(cta_id, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);

    const int bm = tile_m * k_bm;"""

BIG_NEW = """  const int m_tiles = (a.M + 255) / 256;
  const int total_tiles = m_tiles * n_tiles;
  if ((int(blockIdx.x) >> 1) >= total_tiles) return;

  const auto [tid, warp, lane, wm, wn, gid, t4] = int4::detail::warp_coord<2>();
  const int k_bytes = a.K >> 1;
  const int num_k64 = a.K >> 6;
  const int num_k_tiles = (a.K + k_bk - 1) / k_bk;
  const int cta_m_off = (int(blockIdx.x) & 1) * 128;

  const int ab_r0 = tid >> 2;
  const int ab_c = tid & 3;
  const int ab_sm0 = int4::detail::swizzle64_offset(ab_r0, ab_c);
  const bool is_sf_a = tid < 64;
  const bool is_sf_b = (tid >= 64) && (tid < 192);
  const int sa_sub = tid >> 5;
  const int sa_r = (tid & 31) * 4;
  const int t_sb = tid - 64;
  const int sb_sub = t_sb >> 6;
  const int sb_r = (t_sb & 63) * 4;

  kernels::pdl_wait();

  using namespace tcgen05_detail;
  mbarrier_init_imm<1>(&mbar_full[0]);
  mbarrier_init_imm<1>(&mbar_full[1]);
  mbarrier_init_imm<1>(&mbar_full[2]);
  fence_mbarrier_init();
  tmem_alloc(tmem_addr_ptr);
  const uint32_t tmem_base = *tmem_addr_ptr;
  const uint64_t idesc[2] = {make_idesc(0), make_idesc(0)};
  uint32_t mma_phase[k_stages] = {0, 0, 0};

  for (int cta_id = int(blockIdx.x) >> 1; cta_id < total_tiles; cta_id += int(gridDim.x) >> 1) {
    int tile_m = 0, tile_n = 0;
    if (a.m_major) map_cta_group(cta_id, n_tiles, m_tiles, a.grp_n, tile_n, tile_m);
    else map_cta_group(cta_id, m_tiles, n_tiles, a.grp_n, tile_m, tile_n);

    const int bm = tile_m * 256 + cta_m_off;"""

assert BIG_OLD in src, "[ERROR] tcgen05 kernel body block not found"
src = src.replace(BIG_OLD, BIG_NEW)
changes.append("tcgen05 body: m_tiles=(M+255)/256, early exit blockIdx>>1, cta_m_off, tile loop blockIdx>>1, bm=tile_m*256+cta_m_off")

# --- 9. Loop-end sync (unique via tmem_dealloc context) ---
SYNC_OLD = """    if (cta_id + int(gridDim.x) < total_tiles) __syncthreads();
  }
  tmem_dealloc(tmem_base);"""
SYNC_NEW = """    if (cta_id + (int(gridDim.x) >> 1) < total_tiles) __syncthreads();
  }
  tmem_dealloc(tmem_base);"""
assert SYNC_OLD in src, "[ERROR] loop-end sync block not found"
src = src.replace(SYNC_OLD, SYNC_NEW)
changes.append("loop-end sync: stride gridDim>>1")

# --- 10. Launch function m_tiles ---
LAUNCH_MTILES_OLD = "    const int m_tiles = (x.rows + k_bm - 1) / k_bm;"
LAUNCH_MTILES_NEW = "    const int m_tiles = (x.rows + 255) / 256;"
assert LAUNCH_MTILES_OLD in src, "[ERROR] launch m_tiles not found"
src = src.replace(LAUNCH_MTILES_OLD, LAUNCH_MTILES_NEW)
changes.append("launch m_tiles: (x.rows+255)/256")

# --- 11. Launch function grid (unique via tcgen05_kernel context) ---
GRID_OLD = """      const int sm_count = kernels::device_sm_count();
      const int grid = std::min(total_tiles, sm_count);
      CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_tcgen05_kernel"""
GRID_NEW = """      const int sm_count = kernels::device_sm_count();
      int grid = std::min(total_tiles * 2, sm_count);
      if (grid & 1) grid += 1;
      CUDA_CHECK(kernels::pdl_launch(nvfp4_gemm_tcgen05_kernel"""
assert GRID_OLD in src, "[ERROR] launch grid block not found"
src = src.replace(GRID_OLD, GRID_NEW)
changes.append("launch grid: total_tiles*2, rounded to even")

# --- Write output ---
for c in changes:
    print(f"[OK] {c}")
print(f"\nTotal changes: {len(changes)}")

with open(SRC, "w") as f:
    f.write(src)
print(f"[DONE] Patched {SRC}")
