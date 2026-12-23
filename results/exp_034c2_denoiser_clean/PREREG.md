# Pre-Registration: `exp_034c2_denoiser_clean`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_034c2_denoiser_clean`
**Status:** FROZEN before removing `cap_d` and running `exp_034c2`.
**Parent Evidence:** [exp_034c SUMMARY.md](../exp_034c_denoiser_fix/SUMMARY.md) (halted pre-run after `task-10270` showed `cap_d = 16*mean+6` caused `CrytekSponza e_ratio = 0.658`), [exp_034b SUMMARY.md](../exp_034b_split_residual/SUMMARY.md), [exp_034a SUMMARY.md](../exp_034a_spec_unbiased_mb/SUMMARY.md).

## 1. One-Sentence Claim
Identical to `exp_034c_denoiser_fix` with the biased demodulated-irradiance `cap_d` clamp removed: restoring `(1, 3, 7)` diffuse à-trous dilation, caching `C_hat` once per pixel, raising temporal caps (`N_max = 24` diffuse/direct, `16` mirrors, `min(10 + 48*rough, 24)` glossy) with calmer `dg` reset thresholds (`0.55 / 0.60`), and adding a hit-distance-gated `3×3` pass-0 mirror filter (`rough < 0.055`) alongside the roughness-adaptive `3×3` specular filter **preserves energy (`e_ratio` in `[0.93, 1.03]`, `CrytekSponza >= 0.81`) while improving `tm_mse`, `hdr_mse`, `tm_ssim`, `grad_l1`, `f2f`, and `dn_ms` over `exp_034b`, and cleanly isolates `SplitRes` and `EMAGuide` in a 3-way ablation (`guide_mode = 0` vs `guide_mode = 1` vs `Ablation_NoSplit`)**.

## 2. Frozen Protocol
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Zero test-set tuning.
- **Unchanged from `exp_034a`:** All `tlas_trace.cu` `MB3` ray tracing (`p_d_min=0.28`, `p_s_min=0.30`), `cap_l = 16.0 * mean_8nbr + 6.0` on `rough >= 0.08` specular. Zero `cap_d` diffuse neighbor-ratio clamp.
- **3-way `gi_mode == 19` ablation (+ standard baselines):**
  - `SplitRes_NoGuide` (`unc_mode = 4`: `split_mode = 1, guide_mode = 0`)
  - `SplitRes_EMAGuide` (`unc_mode = 1`: `split_mode = 1, guide_mode = 1`)
  - `Ablation_NoSplit` (`unc_mode = 5`: `split_mode = 2, guide_mode = 0`)
  - `Null_BlindZero_V5` (`unc_mode = 4, blind_zero = True`)
  - Baselines: `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).

## 3. Falsifiers
1. **Falsifier 1 (Recovery & `m17`/`m10`/`m11` comparison):** **REFUTED** if neither `SplitRes_NoGuide` nor `SplitRes_EMAGuide` beats `exp_034b` (`tm_mse = 0.00342`, `hdr_mse = 0.2275`) AND achieves `tm_mse <= 0.00315` with paired `95% CI < 0` on `hdr_mse` vs all three (`m17`, `m10`, `m11`) and `tm_mse` vs `m11`.
2. **Falsifier 2 (`f2f`, `grad_l1`, `tm_ssim`):** **REFUTED** if best `SplitRes` fails to cut `f2f < 0.0024` (vs `exp_034b 0.00360`), `grad_l1 < 0.0285` (vs `0.03071`), or `tm_ssim > 0.700`.
3. **Falsifier 3 (Dynamic `SkinnedArena` ghosting guard & energy):** **REFUTED** if `SkinnedArena` 24-frame dynamic `tm_mse > 0.00075` OR 40-scene `e_ratio` leaves `[0.93, 1.03]` OR `CrytekSponza` `e_ratio < 0.81`.
4. **Falsifier 4 (`C_hat` cache latency win):** **REFUTED** if `SplitRes_NoGuide` vs `Ablation_NoSplit` split overhead exceeds `+0.35 ms` (vs `exp_034b +0.987 ms`).
5. **Falsifier 5 (Clean 3-way attribution):** Diagnostic outcome reported honestly (`EMAGuide` vs `NoGuide`, `SplitRes_NoGuide` vs `Ablation_NoSplit`); winning variant promotes to `exp_036`.
6. **Falsifier 6 (`CyberHallPBR` & `CathedralVault` clean `2048-spp`):** **REFUTED** if `CathedralVault` `2048-spp` `tm_ssim < 0.7492` OR `CyberHallPBR` `2048-spp` `tm_ssim < 0.600`.
