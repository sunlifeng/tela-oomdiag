#!/usr/bin/env python3
"""Revert evict_last B hint from nvfp4_gemm_120a.cu."""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"
BAK = SRC + ".bak_evict_last"

with open(BAK, "r") as f:
    src = f.read()
with open(SRC, "w") as f:
    f.write(src)
print("[OK] nvfp4_gemm_120a.cu restored from .bak_evict_last")
