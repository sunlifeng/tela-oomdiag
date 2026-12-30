# README-DEV — tela-oomdiag local fork (Hermes dev overlay)

This file documents **this local fork's** additions on top of upstream tela v0.6.1.
Upstream [`README_TELA.md`](README_TELA.md) (1028 lines, sfumato-ai marketing + docs) is kept pristine.

- **Source tree origin:** `/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/` on a tegra-ubuntu compile host, tarball-extracted (non-git). Downloaded to Windows via pscp 2026-12-30; `md5(tela-oomdiag.tar)=c0fc7a5b1364b28fbae4fe0377655b1f`.
- **Pristine upstream reference** (NOT in this repo): `tela-0.6.1-clean/` on the compile host.
- **Full 22-stage optimization history:** [`E:\nfs_share\workflow\TELA-OPTIMIZATION-SUMMARY.md`](E:\nfs_share\workflow\TELA-OPTIMIZATION-SUMMARY.md) (vid_10 39.8s → config 2 22.29s, 44% faster; NVFP4 DiT 18.10s beats INT4 W4A4 26.66s by 32%).
- **Build env:** nerdctl + `whitesscott/l4t-jetpack:jp7.2.1-thor` container, CUDA 13.5 toolkit, `-DCMAKE_CUDA_ARCHITECTURES=110a -DTELA_NVFP4_TCGEN05_SM110A=ON`. Compile is host-side (no GPU on the compile host); unit tests run on the Thor runtime host.
- **Runtime:** AGX Thor p3960-0010, sm_110a, 58 GB UMA, custom automotive kernel 6.1.119-rt45-prod-rt-tegra, cuda-compat-orin-13.5 forward-compat (native libcuda = CUDA 12.8, too old for 13.5).

---

## Production state (`:8767`)

| Item | Value |
|---|---|
| Port | `:8767` (HTTP server, warm serve) |
| Binary | `tela.bulkprefetch` md5 `90306aac` (this tree + PR #565 p1+p2+p3 + bulk_prefetch_l2 + skipevict) |
| Checkpoint | **ref2va-nvfp4** (see table below) |
| Default LoRA | **none at serve level**; pika ref2va LoRA available per-request via HTTP body |
| Config | config 2 ceiling: 22.29s wall / 18.10s DiT / 850 graph nodes (pure, no LoRA) |
| Rollback binary | `tela.bulkprefetch-pre565` md5 `29df3d3a` (pre-PR565, skipevict only) |

Rollback to fl2va-nvfp4 (full command in MEMORY.md):
```
source /zeekr_data/feature/tela-test/env.sh
tela.bulkprefetch serve --models /zeekr_data/feature/h3/int4 \
  --checkpoint minimax-h3-fl2va-nvfp4.safetensors \
  --tokenizer /zeekr_data/feature/h3/int4/tokenizer \
  --cuda-graph on --vram-budget auto --ram-budget auto \
  --spill-dir /zeekr_data/feature/h3/int4/spill \
  --listen 0.0.0.0:8767
```

---

## NVFP4 checkpoints (runtime host)

All under `/zeekr_data/feature/h3/`. Sizes verified 2026-12-30.

| Checkpoint | Path | Size (bytes) | md5 | Role | Status |
|---|---|---|---|---|---|
| **ref2va-nvfp4** | `ref2va-nvfp4/minimax-h3-ref2va-nvfp4.safetensors` | 12,827,373,912 (12.83 GB) | `5f0bf66c` | **8767 production** — supports `--ref` character locking / multi-ref fusion (novel2video character consistency) | ✅ live |
| fl2va-nvfp4 | `nvfp4/diffusion_models/minimax-h3-fl2va-nvfp4.safetensors` | ~12.83 GB | — | Rollback target (config 2 ceiling baseline). Same architecture as ref2va when no `--ref` supplied (ref cross-attn layers inert, +0 cost). | 🅿️ rollback |
| minimax-h3-image-nvfp4 | `image-nvfp4/minimax-h3-image-nvfp4.safetensors` | 12,831,826,776 (12.83 GB) | — | True path-A H3-Image T2I (16.82 MP, 6-step PDD, 2D Image VAE, no patch seams) | ⏸️ ckpt downloaded; 2D Image VAE incomplete (see VAE table) |
| hybrid C1 (b25-49) | `hybrid-quantize/minimax_h3_hybrid_b25-49-nvfp4-c1.safetensors` | ~12 GB | — | Hybrid FL2VA-base + Ref2VA-adaln (blocks 25-49) merge experiment; proven format+render-viable but runtime-host-resource-capped | 🅿️ parked (not lost) |

**Decommissioned (NOT on the runtime host, cold backup only):**
- `minimax-h3-fl2va-int4.safetensors` (11.77 GB) — INT4 W4A4 weights for the old 8766 path. Owner directive "如果nvfp4 可以正常生产视频就不回int4了" → 8766 INT4 W4A4 decommissioned; fl2va-int4 backed up to `E:\nfs_share\backups\` on Windows, deleted from the runtime host.

---

## LoRAs (runtime host)

All real files at `/zeekr_data/feature/h3/nvfp4/loras/` (canonical), symlinked into serve roots as needed. tela LoRA loading rules: **NVFP4/W4A8 → `:branch`** (folding into 4-bit requantizes delta away); **INT8/BF16 → `:fold`** (0 ms runtime). Per-request via HTTP body `"lora":"<file>:<strength>:<mode>"` — no serve restart needed for A/B testing.

| LoRA | Size | Steps | adaln coverage | Role | Status |
|---|---|---|---|---|---|
| **pika_h3_flex_ref2va_v1_bf16** | 1,956,172,304 (1.82 GB) | 6 | **208 pairs, 0 skip** (full adaln coverage — ref2va-dedicated, no cross-ckpt gap) | **ref2va-nvfp4 production pair** | ✅ tested warm 26.30s/22.13s DiT/16.58GiB/1200 nodes; MP4 `h3nvfp4_ref2va_pika_8767.mp4` awaiting owner quality verdict |
| minimax_h3_turbo_v4_step600_ema | 779,849,816 (779 MB) | 4/6/8 | 208 pairs, **102 adaln_proj skipped** (structural to NVFP4+:branch, not version) | larryvrh v4 — author's current recommended; item-6 production tier @ 6-step on fl2va-nvfp4 (24.40s wall); 8-step best quality but 31.17s | 🅿️ item-8 deferred (long-video test) |
| lightx2v_fl2va_8step_v1.2_768p_bf16 | 1,543,291,302 (1.54 GB) | 8 | 312 adapters, **150 adaln ATTACHED** (.alpha scaled — attaches where larryvrh rank-32 didn't) | lightx2v official ⭐best 8-step; first to attach adaln on NVFP4 | 🅿️ item-8 deferred |
| drbaph_vdn-h3_dmd_fl2va_8step_pruned | 2,285,989,092 (2.29 GB) | 8 | 259 adapters + **51 adaln FOLDED** (shadow-folded linears, first LoRA to fold adaln on NVFP4) | DMD distillation method, different quality character | 🅿️ item-8 deferred |
| drbaph_taomate_fl2va_3step_ema_comfyui | 2,480,997,424 (2.48 GB) | 3 | 624 adapters, 0 adaln in file | **fastest** — 3-step wall 17.01s/DiT 10.60s beats v4 4-step with fewer steps; quality unverified | 🅿️ item-8 deferred |
| alibaba-pai_fl2va_acc_8step | 1,372,450,680 (1.37 GB) | 8 | 100 adaln (rank 64 kohya) | **INCOMPATIBLE** — weight-override LoRA needs unquantized DiT base; `:fold`/`:branch` both rejected on NVFP4 | ❌ eliminated (kept for record) |
| minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16 | (symlink) | 8 | — | ComfyUI-format 8-step turbo, tela loads `:fold` (BF16); pre-dates the candidate sweep | 🅿️ legacy |

**Deleted (superseded):** `minimax_h3_turbo_4step_ema_ckpt500.safetensors` (v1-500, larryvrh earliest ~500-step preview, author self-describes "softer, can show ghosting") — replaced by v4-600-EMA. Broken symlink may remain in `int4/loras/`.

**Item-8 red line:** owner directive "先都保留后面在进行长视频测试效果" — all candidates (lightx2v/taomate/dmd + v4) kept for deferred long-video LoRA comparison test; do NOT delete. Final LoRA choice deferred to long-video testing (short-clip differences too small to decide).

---

## VAEs (runtime host)

| VAE | Path | Size | Role |
|---|---|---|---|
| minimax_h3_video_vae_int8_convrot | `int4/vae/` | 2.81 GB | **tela default** — our 3.98s decode IS INT8 ConvRot (fastest option) |
| minimax_h3_video_vae_fp16 | `int4/vae/` + `nvfp4/vae/` | 5.21 GB | FP16 video VAE (higher quality, slower) |
| minimax_h3_audio_vae_fp32 | `int4/vae/` + `nvfp4/vae/` | 605 MB | BigVGAN FP32, sub-second audio decode |
| ostris_h3_image_vae_fp16 | `image-nvfp4/` | **0 bytes (download failed, wget rc=1)** | 2D Image VAE for true H3-Image path-A (16.82 MP, no patch seams) — **needs re-download** |

**Implication:** the runtime host has NO working 2D Image VAE. `/v1/images/generations` on ref2va-nvfp4/fl2va-nvfp4 decodes single frame via 3D Video VAE fallback — skill `t2i.md` warns "3D Video VAE decoder creates visible 16-pixel patch seams on high-resolution stills" (≥8 MP risk).

---

## tela LoRA loading modes (reference)

| Mode | Use when | Behavior |
|---|---|---|
| `:branch` | **NVFP4 / W4A8** (4-bit main weights) | LoRA runs as SVDQuant rank-32 BF16 branch GEMM alongside main; delta NOT requantized. Current 8767 + pika setup. |
| `:fold` | INT8 / BF16 main weights | LoRA delta folded into base at load time, 0 ms runtime. |
| `:ref` | CodecOPSD reference-row LoRAs | Separate path. |
| LyCORIS LoKr `:branch` | direct 2D factors | Supported. |

CLI: `--lora <file>:<strength>:<mode>`; HTTP body: `"lora":"<file>:<strength>:<mode>"`.

---

## Disk state (/zeekr_data)

- **2.4 GB free** (96 GB used of 104 GB, 98%) — very tight.
- H3-Image 2D VAE re-download (1.09 GB) fits but leaves <1.5 GB margin.
- Persistent `:8769` serve for H3-Image would require deleting hybrid C1 (12 GB) to fit.
- Red lines: `/ddi` (34 GB) + `/ota_cache` (7.6 GB) = factory区, never touch.

---

## See also

- `E:\nfs_share\workflow\TELA-OPTIMIZATION-SUMMARY.md` — 22-stage optimization history (vid_10 → config 2 ceiling).
- `native/src/kernels/linear/nvfp4_gemm_120a.cu` — tcgen05 NVFP4 kernel main battlefield; 31 `.bak_*` patch-history files alongside (roofline → pipeline → cta2 v1/v2/v3 → evict_last → l2pre → config4 → sf_diag …) preserve the optimization lineage.
- Git history of this repo (commit `9a81a9f` initial import, `f365567` TMA cleanup) preserves the deleted Hermes dev artifacts (patch scripts, test kernels, PR #565 patch files) as recoverable history if ever needed.

**Note on cleanup:** repo-root Hermes dev辅助文件 (TMA investigation, cta_group::2 experiment, kernel patch/revert scripts, build/run helpers, diagnostics) were removed in later commits as dead-end or already-applied. The tela upstream tree (`native/`, `scripts/`, `skills/`, `comfyui/`, `docs/`, `tools/`, upstream root files) is untouched. PR #565 (p1+p2+p3) is applied to `native/` sources; pre-patch state preserved in `.bak_*` files and as `tela.bulkprefetch-pre565` binary on the runtime host. Full optimization narrative lives in the external TELA-OPTIMIZATION-SUMMARY.md.
