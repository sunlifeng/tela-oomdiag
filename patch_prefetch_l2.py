#!/usr/bin/env python3
"""Track 2 Tier A: insert cross-op L2 weight prefetch nodes into H3 DiT.

Approach B (graph-level prefetch nodes): inserts lightweight prefetch kernel
launches between GEMM nodes in run_block_impl. The prefetch warms L2 with the
NEXT op's weight codes (evict_last policy), so the GEMM's weight loads hit L2
instead of DRAM. PDL-aware (overlaps with preceding op's tail via griddepcontrol).

Two insertion points:
  1. After qkv+attention (g0.release), before out GEMM: prefetch block.out codes
  2. After out GEMM (ref_post.norm), before mlp GEMM: prefetch block.fc1 codes

Gated on:
  - !linear_ring (graph-capture/all-resident path only; ring path has D2D copy warming)
  - linear::is_quantized(blk_fmt) (nvfp4/int4/int8 only; bf16 weights are smaller/different)

Capped at 4MB per prefetch to avoid L2 thrashing (32MB L2 budget).
Env-gated: TELA_L2_PREFETCH=0 disables at runtime for A/B testing.

Reversible: run revert_prefetch.py to restore .bak_prefetch.
"""
import sys

DIT = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/models/h3/dit.cpp"

with open(DIT, "r") as f:
    src = f.read()

backup = DIT + ".bak_prefetch"
with open(backup, "w") as f:
    f.write(src)
print(f"[OK] backup -> {backup}")

changes = []

# --- Patch 1: add include ---
P1_OLD = '#include "kernels/attn/attn.h"\n#include "kernels/attn/chunked.h"\n'
P1_NEW = P1_OLD + '#include "kernels/common/prefetch.cuh"\n'
c1 = src.count(P1_OLD)
assert c1 == 1, f"[ERROR] include pattern found {c1}x, expected 1"
src = src.replace(P1_OLD, P1_NEW)
changes.append("added #include prefetch.cuh")

# --- Patch 2: prefetch block.out after g0.release, before fuse_gate ---
P2_OLD = (
    "  g0.release();\n\n"
    "  const bool fuse_gate = should_fuse_gate(model.profile) && (liteca == nullptr);"
)
P2_NEW = (
    "  g0.release();\n\n"
    "  // L2 weight prefetch: warm out-projection weights during attention->out transition.\n"
    "  if (!linear_ring && linear::is_quantized(blk_fmt)) {\n"
    "    const std::size_t elems = std::size_t(block.out.rows) * block.out.cols;\n"
    "    const std::size_t out_bytes = blk_fmt == linear::Format::int8 ? elems : elems / 2;\n"
    "    kernels::launch_prefetch_l2(block.out.codes,"
    " std::min(out_bytes, std::size_t(4) * 1024 * 1024), stream);\n"
    "  }\n\n"
    "  const bool fuse_gate = should_fuse_gate(model.profile) && (liteca == nullptr);"
)
c2 = src.count(P2_OLD)
assert c2 == 1, f"[ERROR] g0.release pattern found {c2}x, expected 1"
src = src.replace(P2_OLD, P2_NEW)
changes.append("inserted block.out prefetch after g0.release")

# --- Patch 3: prefetch block.fc1 after ref_post.norm, before mlp block ---
P3_OLD = (
    "  ref_post.norm = &norm2;\n\n"
    "  {\n"
    "    Ring::DualGuard g23;"
)
P3_NEW = (
    "  ref_post.norm = &norm2;\n\n"
    "  // L2 weight prefetch: warm fc1 weights during out->mlp transition.\n"
    "  if (!linear_ring && linear::is_quantized(blk_fmt)) {\n"
    "    const std::size_t elems = std::size_t(block.fc1.rows) * block.fc1.cols;\n"
    "    const std::size_t fc1_bytes = blk_fmt == linear::Format::int8 ? elems : elems / 2;\n"
    "    kernels::launch_prefetch_l2(block.fc1.codes,"
    " std::min(fc1_bytes, std::size_t(4) * 1024 * 1024), stream);\n"
    "  }\n\n"
    "  {\n"
    "    Ring::DualGuard g23;"
)
c3 = src.count(P3_OLD)
assert c3 == 1, f"[ERROR] ref_post.norm pattern found {c3}x, expected 1"
src = src.replace(P3_OLD, P3_NEW)
changes.append("inserted block.fc1 prefetch after ref_post.norm")

with open(DIT, "w") as f:
    f.write(src)
for c in changes:
    print(f"[OK] {c}")
print(f"\nTotal: {len(changes)} patches applied to dit.cpp")
