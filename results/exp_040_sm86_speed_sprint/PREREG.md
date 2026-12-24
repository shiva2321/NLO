# Pre-Registration: `exp_040_sm86_speed_sprint`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_040_sm86_speed_sprint`
**Status:** FROZEN **before** editing any optimization kernel or running any `exp_040` benchmark.
**Parent Commit:** `ecce2a8` (`exp_039a/039b`)

---

## 1. Purpose, Pre-Run Profile & Claim

`exp_039a` (`u18`: `29.84 ms`, `u19`: `29.54 ms` GPU-only on `TEST_SEEDS_EXP25`) and `exp_039b` (`u18`: `26.99 ms`, `u19`: `27.11 ms`, `T9`: `22.17 ms` GPU-only on `2048-spp` external suite) showed that image quality already sits within `0.005–0.010` SSIM of `512-spp` offline MC (`0.8102` internal, `0.9054` external). Frame time is now the #1 gap to `16–22 ms` (`45–60+ FPS` @ `1280×720` on RTX 3060).

### Measured Pre-Run `NLO_PROF_SUB=1` Steady-State Breakdown (`fi = 9`, `u18`, ms)

| Stage | `CrytekSponza` | `CyberHallPBR` | `Colonnade1M` | `FireMirrorsRoom` | `LatticePavilion` | Root Cause |
|---|---:|---:|---:|---:|---:|---|
| `gbuf` | `1.198` | `1.093` | `1.024` | `1.023` | `0.962` | Primary HWRT + shade (near floor) |
| `v5_tr` (`nrc_train`, 4 steps) | `8.243` | `5.327` | `5.443` | `5.131` | `3.927` | 4 online steps/frame × `2048` rays |
| `v5_ev` (primary eval) | `1.958` | `1.953` | `1.928` | `2.354` | `1.945` | 921K primary WMMA queries |
| `SUB_SUN_TOTAL` | `1.522` (`sun=T`) | **`1.252` (`sun=F`)** | `1.584` (`sun=T`) | **`1.344` (`sun=F`)** | `1.432` (`sun=T`) | Runs even when `has_sun == false` |
| `rs_em` (ReSTIR spatial emit) | `3.000` | `2.276` | `2.308` | `2.174` | `1.798` | Writes `3×W×H` rays even w/o godrays, no `__ldg`, redundant syncs |
| `4a` (`fin_restir + emit_b1`) | `1.792` | `1.698` | `1.740` | `2.376` | `1.657` | Hidden inside old `svgf_ms` subtraction residual |
| `b1_vk + mb_b1` | `3.131` | `3.606` | `2.797` | `3.126` | `2.339` | `1.26M–1.75M` bounce-1 rays |
| `mb_b2 + mb_b3 + mb_sh` | `2.417` | `4.759` | `1.779` | `2.922` | `1.429` | Bounce-2/3 + shadow ray copy/trace/shade |
| `ev_fin` (`accum_sh + fin_cv + eval_cv`) | `4.162` | `6.548` | `4.064` | `6.747` | `4.226` | Unsplit: atomics + finalize + `1.26M–1.75M` WMMA evals |
| `kpcn_reproj + kpcn_blend` | **`1.909`** | **`2.000`** | **`1.801`** | **`2.359`** | **`1.837`** | Writes `152 B/px` dead buffers + reads `144 B/px` back (`u18/u19` unused!) |
| `SOLV` (`p0+p1+p2`) | `1.469` | `0.936` | `0.853` | `1.273` | `0.879` | Already fast tiled SMEM |
| `TAA` | `0.274` | `0.268` | `0.273` | `0.271` | `0.268` | Already near floor |
| `SUB_READBACK` (PCIe, not in `gpu_only_ms`) | `1.384` | `2.042` | `1.366` | `1.367` | `1.655` | Falsely charged to old `svgf_ms` residual |

- **Claim (one sentence):** Eliminating provably dead work in `OPT-1`–`OPT-4` (skipping Stage 2S when `!has_sun`, fusing `kpcn_reproject` + `kpcn_blend` for `NoSplitFixedEMA`, leaning `restir_spatial_emit` + removing redundant `stream.synchronize()` calls, and adding block-level skip guards to `hash_nbsrf_v5_eval_cv_bounce_kernel` plus fixing `svgf_ms` accounting) yields a **strictly quality-neutral speedup** (`|Δtm_mse| < 1.5%`, `|Δtm_ssim| < 0.003`, `|Δe_ratio| < 0.005`) while dropping `gpu_only_ms` on `u18`/`u19` by `>= 3.0 ms`; separately, testing online training amortization (`OPT-5`: `train_steps=2`, `train_rays=1024`, `train_every=2`) and ray-coverage (`OPT-6`: `tau ∈ {0.0, 0.55, 1.0}`) measures the exact speed/quality Pareto frontier toward `16–20 ms`.

---

## 2. Frozen Optimization Arms & Ablation Protocol

**Part A — Exact / Quality-Neutral Kernel Optimizations (isolated via `fast_flags` / env-free config toggle for A/B comparison against `ecce2a8` Anchor in the SAME script!):**
- `Anchor_u18` (`ecce2a8` unoptimized code path, `tau=1.0`, `steps=4`, `rays=2048`)
- `Anchor_u19` (`ecce2a8` unoptimized code path, `tau=1.0`, `steps=4`, `rays=2048`)
- `Opt_u18_Exact` (`OPT-1 + OPT-2 + OPT-3 + OPT-4`, `tau=1.0`, `steps=4`, `rays=2048`)
- `Opt_u19_Exact` (`OPT-1 + OPT-2 + OPT-3 + OPT-4`, `tau=1.0`, `steps=4`, `rays=2048`)
- `Opt_T9_Exact` (`OPT-1 + OPT-2 + OPT-3 + OPT-4`, `tau=0.0`, `steps=4`, `rays=2048`)
- `Opt_T19_Exact` (`OPT-1 + OPT-2 + OPT-3 + OPT-4`, `tau=0.0`, `steps=4`, `rays=2048`)

*(Parity gate BEFORE benchmark: verify `Opt_u18_Exact` vs `Anchor_u18` and `Opt_u19_Exact` vs `Anchor_u19` match on `TexturedVilla`, `CyberHallPBR`, `CrytekSponza`, `FireMirrorsRoom` to `mean_abs <= 1e-4` / `|Δtm_mse| <= 1e-6`, `|Δe_ratio| <= 1e-4`.)*

**Part B — Isolated Training Amortization & Ray-Coverage Frontier (evaluated cleanly on `TEST_SEEDS_EXP25` `n=40`, `2048-spp` 10-scene mean, dynamic `SkinnedArena 24f`, AND `exp_039b` external `n=20` `2048-spp` suite!):**
- `Opt_u18_s2_r2048` (`train_steps=2, train_rays=2048` every frame)
- `Opt_u18_s4_r1024` (`train_steps=4, train_rays=1024` every frame)
- `Opt_u18_te2_s4` (`train_steps=4, train_rays=2048` every 2nd frame, `fi % 2 == 0`, always on `fi <= 1`)
- `Opt_u19_s2_r2048` (`u19` + `train_steps=2, train_rays=2048`)
- `Opt_u18_tau055_s2` (`u18` + `tau=0.55`, `train_steps=2, train_rays=2048`)
- `Opt_T9_s2_r2048` (`T9` + `train_steps=2, train_rays=2048`)
- `Opt_T19_s2_r2048` (`T19` + `train_steps=2, train_rays=2048`)
- Baselines / Controls (same run): `ReBLUR_Fixed_MIS (m17)`, `Null_BlindZero_u18`.

**Important:** Clean up `svgf_ms` reporting so `svgf_ms` measures real reconstruction kernels (`reproj_blend + solver + taa`, excluding `fin_restir`, `emit_b1`, and `readback_hdr`), while ALSO reporting `gpu_only_ms` and `total_ms` verbatim so comparisons with `exp_039a`/`039b` remain apples-to-apples.

---

## 3. Disjoint Seeds, Metrics & Tuning Budget

- **Internal suite:** `TEST_SEEDS_EXP25` (`n = 40`: `10` families × `4` seeds, `1280×720`, `512-spp` MC ref + `10`-scene clean `2048-spp` diagnostic + `SkinnedArena 24f`).
- **External suite:** `exp_039b` (`n = 20`: `4` unseen `.obj/.mtl` families × `5` disjoint views, `1280×720`, clean `2048-spp` MC ref).
- **Oracles / Offline data:** None (`0`).
- **Tuning budget:** `0` tuned quality parameters; exact fixed candidate configs listed above.
- **Primary metrics:** Paired 10-family cluster bootstrap (`B = 10,000`) on `gpu_only_ms`, `tm_mse`, `hdr_mse`, `tm_ssim`, `grad_l1`, `e_ratio`, `f2f`, plus exact per-stage CUDA-event breakdowns (`gbuf, restir, nrc_train, nrc_eval, svgf, solver, taa, readback`).

---

## 4. Falsifiers (Frozen)

1. **Falsifier 1 (Quality-neutral exact opts, `Opt_u18_Exact` vs `Anchor_u18` & `Opt_u19_Exact` vs `Anchor_u19`):** **REFUTED** if on `n=40` mean `|Δtm_mse| >= 1.5%`, `|Δtm_ssim| >= 0.003`, or `|Δe_ratio| >= 0.005`, OR if `Opt_u18_Exact` fails to reduce mean `gpu_only_ms` by `>= 3.0 ms` (`CI95` excl. `0`).
2. **Falsifier 2 (Training amortization, `s2_r2048` / `s4_r1024` / `te2_s4` vs `Opt_u18_Exact`):** **REFUTED** for any config that exceeds `|Δtm_mse| >= 1.5%`, `|Δtm_ssim| >= 0.003`, `|Δe_ratio| >= 0.005` on `n=40` **or** regresses `SkinnedArena 24f` `tm_mse` by `>= 2.0%` (lag check!), **or** fails to save `>= 1.5 ms` mean `gpu_only_ms`.
3. **Falsifier 3 (Target frame-time gate):** Report honestly whether **`HighCov` (`u18`/`u19`)** reaches `<= 20.0 ms` (`>= 50 FPS`) GPU-only and **`Tiled` (`T9`/`T19`)** reaches `<= 16.0 ms` (`>= 62.5 FPS`) GPU-only on idle RTX 3060 across both `TEST_SEEDS_EXP25` (`n=40`) and `exp_039b` (`n=20`); miss by any margin is reported as `REFUTED`.
4. **Falsifier 4 (Baselines & external parity):** Winner must keep beating `ReBLUR_Fixed_MIS (m17)` on all 4 quality metrics (`CI95` excl. `0`) **and** now beat `m17` cleanly in `gpu_only_ms` (`40/40` on `Tiled`, report exact `/40` on `HighCov`).
