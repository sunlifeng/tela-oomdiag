#!/usr/bin/env python3
"""E5: disable SF double-buffering — force SF to always use the kTmemColsSFA/
SFB0/SFB1 columns (no alternation to SFA2/SFB02/SFB12).

Semantically safe: kt's cp_sf fires AFTER (kt-1)'s MMA is done (mbar_wait +
fence), so overwriting the same TMEM SF columns each tile is a valid
single-buffer scheme. Hang-safe."""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

changes = []

# Pattern 1: SFA alternation (appears 2x: cp_sf block + mma loop)
P1_OLD = "(kt & 1) ? kTmemColsSFA2 : kTmemColsSFA"
P1_NEW = "kTmemColsSFA"
c1 = src.count(P1_OLD)
assert c1 == 2, f"[ERROR] SFA pattern found {c1}x, expected 2"
src = src.replace(P1_OLD, P1_NEW)
changes.append(f"SFA: removed alternation ({c1}x)")

# Pattern 2: SFB0 alternation (appears 2x)
P2_OLD = "(kt & 1) ? kTmemColsSFB02 : kTmemColsSFB0"
P2_NEW = "kTmemColsSFB0"
c2 = src.count(P2_OLD)
assert c2 == 2, f"[ERROR] SFB0 pattern found {c2}x, expected 2"
src = src.replace(P2_OLD, P2_NEW)
changes.append(f"SFB0: removed alternation ({c2}x)")

# Pattern 3: SFB1 alternation (appears 2x)
P3_OLD = "(kt & 1) ? kTmemColsSFB12 : kTmemColsSFB1"
P3_NEW = "kTmemColsSFB1"
c3 = src.count(P3_OLD)
assert c3 == 2, f"[ERROR] SFB1 pattern found {c3}x, expected 2"
src = src.replace(P3_OLD, P3_NEW)
changes.append(f"SFB1: removed alternation ({c3}x)")

with open(SRC, "w") as f:
    f.write(src)
for c in changes:
    print(f"[OK] {c}")
print(f"\nTotal: {c1+c2+c3} ternary expressions collapsed to single-buffer")
