#!/usr/bin/env python3
"""Revert Track 2 Tier A L2 prefetch patches from dit.cpp."""
import sys

DIT = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/models/h3/dit.cpp"
BAK = DIT + ".bak_prefetch"

with open(BAK, "r") as f:
    src = f.read()
with open(DIT, "w") as f:
    f.write(src)
print("[OK] dit.cpp restored from .bak_prefetch")
