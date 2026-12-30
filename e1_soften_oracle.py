#!/usr/bin/env python3
"""E1: soften test_gemm_shapes oracle to print all cases without aborting.
Replaces the require() with a print-only that records failures, so we see all 5
oracle cases (k=64/192/256/512/5376) in one run for both paths."""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/tests/l0/kernels_linear_nvfp4.cpp"

with open(SRC, "r") as f:
    src = f.read()

OLD = '''        std::printf("  [%-7s h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " GEMM oracle mismatch on " + c.name + ": rel_l2=" + std::to_string(rel));
      }
}'''

NEW = '''        std::printf("  [%-7s h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        if (rel >= 5.0e-3)
          std::printf("  !!! FAIL [%-7s h=%-2d %-14s] rel_l2=%.3e (threshold 5e-3)\\n", path_tag(path), hadamard, c.name, rel);
      }
}'''

assert OLD in src, "[ERROR] oracle require block not found"
src = src.replace(OLD, NEW)
with open(SRC, "w") as f:
    f.write(src)
print("[OK] E1: oracle require softened to print-and-continue")
