#!/usr/bin/env python3
"""Approach A: in-kernel early L2 prefetch of weight B (ThorInfer's proven pattern).

At tcgen05 kernel start, before the PDL wait, stream weight B (a.q_w) through L2
with evict_last policy. The load overlaps with the PREVIOUS kernel's tail CTAs via
PDL (the griddepcontrol.launch_dependents from the preceding kernel lets this
kernel's CTAs start early). Replace plain pdl_wait() with pdl_wait_fenced(0) to
prevent ptxas from sinking the prefetch loads past the wait.

Each CTA prefetches its own slice of weight B: CTA i covers bytes
[i*chunk, (i+1)*chunk) for chunk = min(weight_bytes, 4MB) / gridDim.x.
The cap (4MB) limits L2 pressure; 40 blocks × ~100KB/CTA = 4MB total.

No new kernel args. No orchestration change. No GEMM dispatch change.
Stacks with evict_last B hint (different timescale: A = cross-op prefetch,
evict_last = cross-tile retain).

Reversible: python3 revert_approach_a.py
"""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

# Backup
with open(SRC + ".bak_approach_a", "w") as f:
    f.write(src)
print(f"[OK] backup -> {SRC}.bak_approach_a")

changes = []

# Patch: replace pdl_wait() in tcgen05 kernel with per-CTA L2 prefetch + pdl_wait_fenced.
# The patch target is UNIQUE to the tcgen05 kernel: the pdl_wait at line 1027 sits
# between "const int sb_r = (t_sb & 63) * 4;" and "using namespace tcgen05_detail;".
# The non-tcgen05 kernel (line 1249) has a DIFFERENT context (b_off0/sfa_lane/sfb_lane).
P_OLD = (
    "  const int sb_r = (t_sb & 63) * 4;\n\n"
    "  kernels::pdl_wait();\n\n"
    "  using namespace tcgen05_detail;"
)
P_NEW = (
    "  const int sb_r = (t_sb & 63) * 4;\n\n"
    "  // Approach A: in-kernel early L2 prefetch of weight B (ThorInfer pattern).\n"
    "  // Stream a.q_w through L2 with evict_last BEFORE pdl_wait, overlapping with\n"
    "  // the previous kernel's tail CTAs via PDL. pdl_wait_fenced keeps the loads\n"
    "  // ahead of the wait (prevents ptxas sinking). Cap 4MB to limit L2 pressure.\n"
    "  if (tid < 128) {\n"
    "    const std::size_t wb = std::size_t(a.N) * std::size_t(a.K) / 2;\n"
    "    const std::size_t cap = std::size_t(4) * 1024 * 1024;\n"
    "    const std::size_t pf = wb < cap ? wb : cap;\n"
    "    const std::size_t vecs = pf / 16;\n"
    "    const std::uint64_t pol = l2::policy<l2::Evict::last>();\n"
    "    const auto* base = a.q_w;\n"
    "    for (std::size_t i = tid; i < vecs; i += 128) {\n"
    "      const uint4 sink = l2::ld_stream<l2::Evict::last>(base + i * 16, pol);\n"
    "      (void)sink;\n"
    "    }\n"
    "  }\n"
    "  kernels::pdl_wait_fenced(0);\n\n"
    "  using namespace tcgen05_detail;"
)
c = src.count(P_OLD)
assert c == 1, f"[ERROR] approach A target found {c}x, expected 1 (tcgen05 kernel pdl_wait at line 1027)"
src = src.replace(P_OLD, P_NEW)
changes.append("replaced tcgen05 pdl_wait with early L2 prefetch + pdl_wait_fenced(0)")

with open(SRC, "w") as f:
    f.write(src)
for ch in changes:
    print(f"[OK] {ch}")
print(f"\nTotal: {len(changes)} patch applied")
