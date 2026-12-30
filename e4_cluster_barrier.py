#!/usr/bin/env python3
"""E4: add cluster-scope barrier between K-tiles for cooperative MMA accumulate.

Hypothesis: under cta_group::2, the TMEM C accumulator is shared/coordinated
across the cluster. The per-CTA mbar+syncthreads between K-tiles does NOT ensure
the partner CTA's prior-tile MMA is committed before this CTA starts accumulating
the next tile. A cluster-scope barrier (barrier.cluster.arrive+wait, the CUTLASS
cluster_sync() pattern from cute/arch/cluster_sm90.hpp) between K-tiles fixes this.

Hang-safe: both CTAs in a cluster(2,1,1) execute the same num_k_tiles iterations
(same a.K), so both reach the barrier the same number of times."""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

OLD = """        mma_phase[st] ^= 1;
        __syncthreads();
        fence_after_sync();

      }"""

NEW = """        mma_phase[st] ^= 1;
        __syncthreads();
        fence_after_sync();
        // E4: cluster-scope barrier between K-tiles for cooperative MMA accumulate
        asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");

      }"""

if OLD not in src:
    print("[ERROR] kt-loop-end block not found")
    # diagnostic
    idx = src.find("mma_phase[st] ^= 1;")
    if idx >= 0:
        print(src[idx:idx+120])
    sys.exit(1)

count = src.count(OLD)
if count != 1:
    print(f"[ERROR] kt-loop-end block found {count} times, expected 1")
    sys.exit(1)

src = src.replace(OLD, NEW)
with open(SRC, "w") as f:
    f.write(src)
print("[OK] E4: cluster barrier (arrive+wait) added between K-tiles")
