#!/usr/bin/env python3
"""Fix make_idesc: M=128 -> M=256 in instruction descriptor.
This is the critical fix — without it, cta_group::2 runs with M=128 descriptor
(cluster M=128, 64 rows/CTA) instead of M=256 (cluster M=256, 128 rows/CTA)."""
import sys

SRC = "/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native/src/kernels/linear/nvfp4_gemm_120a.cu"

with open(SRC, "r") as f:
    src = f.read()

OLD = """  return make_runtime_instr_desc_block_scaled<
      float_e2m1_t, float_e2m1_t, float, float_ue4m3_t,
      128, 128, UMMA::Major::K, UMMA::Major::K>(
      UMMA::make_instr_desc_block_scaled<float_e2m1_t, float_e2m1_t, float, float_ue4m3_t,
                                         128, 128, UMMA::Major::K, UMMA::Major::K>(),
      (sf_id << 30), (sf_id << 30));"""

NEW = """  return make_runtime_instr_desc_block_scaled<
      float_e2m1_t, float_e2m1_t, float, float_ue4m3_t,
      256, 128, UMMA::Major::K, UMMA::Major::K>(
      UMMA::make_instr_desc_block_scaled<float_e2m1_t, float_e2m1_t, float, float_ue4m3_t,
                                         256, 128, UMMA::Major::K, UMMA::Major::K>(),
      (sf_id << 30), (sf_id << 30));"""

if OLD not in src:
    print("[ERROR] make_idesc block not found")
    # Try to find what's there
    idx = src.find("make_runtime_instr_desc_block_scaled")
    if idx >= 0:
        print(f"Found at offset {idx}:")
        print(src[idx:idx+400])
    sys.exit(1)

count = src.count(OLD)
if count != 1:
    print(f"[ERROR] make_idesc block found {count} times, expected 1")
    sys.exit(1)

src = src.replace(OLD, NEW)
with open(SRC, "w") as f:
    f.write(src)
print("[OK] make_idesc: M=128 -> M=256 in instruction descriptor")
