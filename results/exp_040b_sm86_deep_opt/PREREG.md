# Pre-Registration: `exp_040b_sm86_deep_opt`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_040b_sm86_deep_opt`
**Status:** FROZEN **before** editing any `exp_040b` optimization kernel.
**Parent Commit:** `017d620` (`exp_040`)

---

## 1. Pre-Run Measured Sub-Profile & Claim

`exp_040` (`017d620`) lowered `Opt_u18_Exact` to `26.94 ms` (`n=40`) / `25.97 ms` (`ext n=20`) and `svgf_ms` to `2.23 ms`. Follow-up `NLO_PROF_TRAIN=1` CUDA-event profiling on `FireMirrorsRoom` / `TexturedVilla` exposed why `nrc_train` (`4.98 ms`) and `nrc_eval` (`11.86 ms`) stayed high:

- **`hash_nbsrf_v5_eval_tail_kernel` (`OPT-5a`):** `0.251 ms/step × 4 = 1.00 ms/frame` for only `2,048` rays (`384 B` local stack frame, `95` regs, scalar FP32 matmul).
- **`hash_nbsrf_v5_eval_primary_kernel` (`OPT-5b`):** `1.956 ms/frame`, `35,744 B` SMEM (`> 32 KB`, leaving `28 KB` L1). Reusing `s_wt[2304]` cuts SMEM to `31,136 B` (`< 32 KB`), enabling `64 KB SMEM / 64 KB L1` (`2` blocks/SM + `2.28×` L1).
- **`hash_nbsrf_v5_train_head_wmma_kernel`:** `0.354–0.514 ms/step × 4 = 1.4–2.0 ms/frame`; `collect_v5_train` = `0.340–0.410 ms/step`.
- **`exp_040` cold-start artifact:** `s2_r2048` and `te2_s4` passed `Dyn24f` lag (`+0.36% / -0.16%`) but regressed `+4.76% to +9.88%` on 16-frame cold starts (`32` total updates).

- **Claim (one sentence):** Rewriting `eval_tail` onto FP16 WMMA (`OPT-5a`, bit `16`) and applying `s_wt[2304]` + `CARVEOUT=50` to `eval_primary` (`OPT-5b`, bit `32`) delivers an exact quality-neutral `>= 0.90 ms` speedup; separately, **warmup-then-amortize training** (`4` steps on frames `0..11`, then `1–2` steps steady-state, evaluated at steady-state frame `47` + `Dyn24f`) plus optional checkerboard `eval_primary` (bit `64`) and `cv_max_levels = 8` push `HighCov` toward `<= 20.0 ms` and `Tiled` toward `<= 16.0 ms` without cold-start under-training.

---

## 2. Frozen Arms & Protocol

- **Internal suite:** `TEST_SEEDS_EXP25` (`n = 40`: `10` families × `4` seeds, `1280×720`, **`48` frames** so frames `0..11` warm up and steady-state `gpu_only_ms` averages frames `32..47`; `512-spp` MC ref + `10`-scene clean `2048-spp` diag). Also runs `SkinnedArena 24f` dynamic lag test (`warmup_frames = 8` then steady-state steps).
- **External suite:** `exp_039b` (`n = 20`: `4` unseen `.obj/.mtl` families × `5` views, `1280×720`, **`48` frames**, clean `2048-spp` MC ref).
- **Bitmask (`fast_opts`):** `15` = `exp_040` baseline, `+16` = `eval_tail_wmma` (`OPT-5a`), `+32` = `eval_primary_lean` (`OPT-5b`), `+64` = checkerboard `eval_primary` (`OPT-6a`, alternating parity on `frame_idx >= 1`, copies neighbor pixel on skipped parity).
- **New config fields:** `warmup_frames: int = 0`, `steady_steps: int = 0` (`0` = disabled, else use `train_steps` for `fi < warmup_frames` and `steady_steps` for `fi >= warmup_frames`), `cv_max_levels: int = 0` (`0` = use `max_hash_levels`).
- **Frozen Arms:**
  1. `Anchor40_u18` (`fo=15, s=4`)
  2. `Opt40b_u18_Exact` (`fo=63, s=4`)
  3. `Opt40b_u19_Exact` (`fo=63, s=4`)
  4. `Opt40b_u18_W12_s2` (`fo=63, warm=12, steady=2`)
  5. `Opt40b_u18_W12_s1` (`fo=63, warm=12, steady=1`)
  6. `Opt40b_u19_W12_s2` (`fo=63, warm=12, steady=2`)
  7. `Opt40b_u18_W12_s2_Chkr` (`fo=127, warm=12, steady=2`)
  8. `Opt40b_u18_W12_s1_Chkr_L8` (`fo=127, warm=12, steady=1, cv_max_levels=8`)
  9. `Opt40b_T9_W12_s2` (`tau=0, fo=63, warm=12, steady=2`)
  10. `Opt40b_T19_W12_s2` (`tau=0, fo=63, warm=12, steady=2`)
  11. `Opt40b_T9_W12_s1_Chkr_L8` (`tau=0, fo=127, warm=12, steady=1, cv_max_levels=8`)
  12. `ReBLUR_Fixed_MIS` (`m17, fo=0, s=4`)
  13. `Null_BlindZero_u18` (`fo=63, blind_zero=True`)
- **Tuning budget:** `0`. **Oracles / Offline data:** `0`.
- **Statistics:** Paired 10-family cluster bootstrap (`B = 10,000`) on `gpu_only_ms`, `tm_mse`, `hdr_mse`, `tm_ssim`, `grad_l1`, `e_ratio`.

---

## 3. Falsifiers (Frozen)

1. **F1 (Exact opts `Opt40b_u18_Exact` vs `Anchor40_u18`):** **REFUTED** if `|Δtm_mse| >= 1.5%`, `|Δtm_ssim| >= 0.003`, `|Δe_ratio| >= 0.005`, OR mean `gpu_only_ms` delta fails to clear `<= -0.90 ms` (`CI95` excl. `0`).
2. **F2 (Warmup-then-amortize `W12_s2` / `W12_s1` vs `Opt40b_u18_Exact`):** **REFUTED** per arm if steady-state frame `47` `|Δtm_mse| >= 1.5%`, `|Δtm_ssim| >= 0.003`, `|Δe_ratio| >= 0.005`, OR `Dyn24f` `tm_mse` regresses `>= 2.0%`, OR mean `gpu_only_ms` saves `< 1.5 ms`.
3. **F3 (Target frame-time gate):** Report honestly whether any `HighCov` arm hits `<= 20.0 ms` and any `Tiled` arm hits `<= 16.0 ms` across BOTH internal `n=40` and external `n=20`; miss by any margin is `REFUTED`.
4. **F4 (Non-exact `Chkr` / `L8` & `m17` baseline):** Any promoted non-exact arm (`Chkr`, `L8`) must hold `|Δtm_mse| < 3.0%` vs `Opt40b_u18_Exact` and beat `ReBLUR_Fixed_MIS (m17)` on all 4 quality metrics AND `gpu_only_ms` (`CI95` excl. `0`).
