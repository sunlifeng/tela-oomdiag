#!/usr/bin/env python3
"""E2: force accum=false on all kt in mma_fp4 call (diagnostic, overwrite mode)."""
SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"
with open(SRC, "r") as f:
    src = f.read()
OLD = "              mma_fp4(c_addr, da + sub * 2, db + sub * 2, idesc[0], sfa, sfb, (kt > 0) || (sub > 0));"
NEW = "              mma_fp4(c_addr, da + sub * 2, db + sub * 2, idesc[0], sfa, sfb, false); /* E2 accum forced false */"
assert OLD in src, "[ERROR] mma_fp4 call not found"
src = src.replace(OLD, NEW)
with open(SRC, "w") as f:
    f.write(src)
print("[OK] E2: accum forced false (overwrite mode, no accumulate)")
