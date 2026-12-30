#!/usr/bin/env python3
"""vid_20: cta_group::2 + cluster(2,1,1) on sm_110a tcgen05 kernel.

Minimal change: switch all tcgen05 cta_group::1 → cta_group::2 and add
__cluster_dims__(2,1,1) to the kernel. This shares TMEM across 2 CTAs
in a cluster pair, enabling 2-accumulator ping-pong (unblocks 512-col cap).

Changes:
1. Kernel attribute: __cluster_dims__(2, 1, 1)
2. tmem_alloc: tcgen05.alloc.cta_group::1 → cta_group::2
3. cp_sf: tcgen05.cp.cta_group::1 → cta_group::2
4. tcgen05_commit: tcgen05.commit.cta_group::1 → cta_group::2
5. tmem_dealloc: tcgen05.dealloc.cta_group::1 → cta_group::2
6. Grid: ensure even (round up if odd, last cluster has 1 idle CTA)

NOTE: The kernel's tcgen05.mma instruction doesn't have a cta_group modifier
— it operates on whatever TMEM was allocated. With cta_group::2, each CTA's
mma result is automatically routed to its half of the shared TMEM (rows
0..M/2-1 for CTA0, rows M/2..M-1 for CTA1).
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

# Track changes
changes = []

# 1. Add __cluster_dims__(2,1,1) to the tcgen05 kernel template.
# The kernel declaration is:
# template <EpilogueKind Epilogue, bool HasBias, bool HasBranch = false>
# __global__ void nvfp4_gemm_tcgen05_kernel(
# Find it and add __cluster_dims__ before __global__.
KERNEL_OLD = "__global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_tcgen05_kernel(TELA_GRID_CONSTANT GemmArgs a) {"

KERNEL_NEW = "__cluster_dims__(2, 1, 1) __global__ void __launch_bounds__(k_threads, 1) nvfp4_gemm_tcgen05_kernel(TELA_GRID_CONSTANT GemmArgs a) {"

if KERNEL_OLD not in src:
    print(f"[ERROR] kernel declaration not found")
    sys.exit(1)
src = src.replace(KERNEL_OLD, KERNEL_NEW)
changes.append("Added __cluster_dims__(2,1,1) to nvfp4_gemm_tcgen05_kernel")

# 2-5. Change all cta_group::1 → cta_group::2 in tcgen05 instructions.
# These appear in: tcgen05.alloc, tcgen05.cp, tcgen05.commit, tcgen05.dealloc
# Pattern: "cta_group::1" in tcgen05-related asm strings.

replacements = [
    # tmem_alloc
    ('"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"',
     '"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;"'),
    # cp_sf
    ('"tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;"',
     '"tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;"'),
    # tcgen05_commit
    ('"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"',
     '"tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.b64 [%0];"'),
    # tmem_dealloc
    ('"tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"',
     '"tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;"'),
]

for old, new in replacements:
    count = src.count(old)
    if count != 1:
        # Some might appear 0 times if already changed or in comments
        if count == 0:
            print(f"[WARN] pattern not found (already changed?): {old[:60]}...")
            continue
        print(f"[WARN] pattern found {count} times (expected 1): {old[:60]}...")
    src = src.replace(old, new)
    changes.append(f"Changed {old[1:50]}... → cta_group::2")

# 6. Grid: ensure even for cluster(2,1,1). The grid is:
#   const int grid = std::min(total_tiles, sm_count);
# Need to round up to even (CUDA requires grid.x to be multiple of cluster.x=2).
GRID_OLD = """      const int sm_count = kernels::device_sm_count();
      const int grid = std::min(total_tiles, sm_count);"""

GRID_NEW = """      const int sm_count = kernels::device_sm_count();
      // vid_20: cluster(2,1,1) requires even grid.x.
      int grid = std::min(total_tiles, sm_count);
      if (grid & 1) grid += 1;  // round up for cluster pair"""

if GRID_OLD not in src:
    print(f"[ERROR] grid declaration not found")
    sys.exit(1)
src = src.replace(GRID_OLD, GRID_NEW)
changes.append("Grid rounded up to even for cluster(2,1,1)")

# Also need to add cluster synchronization after the kernel attributes.
# The kernel needs to use cluster::this_grid().sync() or cluster.sync()
# at key points. But for the minimal test, the hardware handles TMEM sharing
# automatically — no explicit cluster sync needed for tcgen05 instructions.

# The tcgen05_commit already uses .shared::cluster scope, which works with
# cta_group::2.

for c in changes:
    print(f"[OK] {c}")

with open(SRC, "w") as f:
    f.write(src)
print(f"[DONE] Patched {SRC}")
