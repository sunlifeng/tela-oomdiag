#!/usr/bin/env python3
"""Revert E1 test softening back to original require."""
SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/tests/l0/kernels_linear_nvfp4.cpp"
with open(SRC, "r") as f:
    src = f.read()
OLD = '''        std::printf("  [%-7s h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        if (rel >= 5.0e-3)
          std::printf("  !!! FAIL [%-7s h=%-2d %-14s] rel_l2=%.3e (threshold 5e-3)\\n", path_tag(path), hadamard, c.name, rel);
      }
}'''
NEW = '''        std::printf("  [%-7s h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " GEMM oracle mismatch on " + c.name + ": rel_l2=" + std::to_string(rel));
      }
}'''
if OLD in src:
    src = src.replace(OLD, NEW)
    with open(SRC, "w") as f:
        f.write(src)
    print("[OK] test file reverted to original require")
elif NEW in src:
    print("[OK] test file already original")
else:
    print("[ERROR] could not find softened or original block")
