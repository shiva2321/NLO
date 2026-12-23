# Pre-Registration: `exp_034a_spec_unbiased_mb`

**Date (UTC):** 2026-12-22
**Experiment ID:** `exp_034a_spec_unbiased_mb`
**Status:** FROZEN before running `scripts/run_exp034a.py` (`n=40`).
**Parent Evidence:** [exp_033b SUMMARY.md](../exp_033b_restir_mis_fix/SUMMARY.md), [exp_034 halted SUMMARY.md](../exp_034_glossy_multibounce/SUMMARY.md), Step 0 [step0_ref_audit.json](../exp_034_glossy_multibounce/step0_ref_audit.json), [GEMINI.md](../../GEMINI.md).

## 1. Exact Code Changes (Exclusive to `gi_mode == 19` / KPCN-WMMA)

1. **`tlas_trace.cu` + `hash_nbsrf_v5.cu` + `hash_nbsrf_v6.cu`:** Fixed `cv_pix_kind` pixel mask `0x0FFFFFFFU → 0x07FFFFFFU` and enabled multi-bounce glossy specular continuation (`b_ext = 2, 3` whenever `m_cur.spec_frac > 0.20 && m_cur.rough < 0.42 && max3(w_cur) > 0.05`, using SW `tlas_intersect_closest` inside `tlas_v5_gi_shade_hits_kernel`) gated exclusively via bit `0x08000000U` on `gi_mode == 19` specular rays (`m17`, `m10`, `m11` untouched).
2. **`kpcn_wmma.cu` (`144-156, 526-531, 700`):** Removed premature `fmaxf(..., 0.0f)` clamping on the signed zero-mean specular control-variate estimator in `spec_cur_clean`, `spec_hist_out`, and `kpcn_convex_spatial_kernel` (clamping only at final `kpcn_composite_kernel:734`, matching diffuse), and widened the rough-specular outlier cap from `4.5 * mean_8nbr + 0.60` to `16.0 * mean_8nbr + 6.0`.

## 2. One-Sentence Claim

Combining 3-bounce glossy specular continuation (`0x08000000U`) with signed unbiased specular CV filtering in `kpcn_wmma.cu` **restores accurate colored metallic ceiling reflections across `CyberHallPBR`, `BotanicalAtrium`, and `NordicFoundry` and lifts 40-scene whole-image energy ratio closer to `1.00` (and cuts `CyberHallPBR` `tm_mse` vs `exp_033b`'s `0.01299`)**, at a known SW-BVH latency cost and temporary 1-spp specular variance increase pending `exp_034b` (Split-Residual Filtering + adaptive `α`).

## 3. Frozen Protocol & Falsifiers

- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` 6-bounce MC ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate diagnostic table compares 10 scenes (1 per family) against a `2048-spp` clean reference (and reports `ref512_vs_2k` noise ceiling). Zero test-set tuning.
- **Methods:** `UnbiasedGeo_MB3_Signed` (`m19, unc=1`), `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `Null_BlindZero_V5` (`m19, blind_zero=True`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).
- **Falsifiers:**
  1. **Falsifier 1 (`CyberHallPBR` quality & ceiling color):** **REFUTED** if `CyberHallPBR` 4-seed mean `tm_mse > 0.0120` (vs `exp_033b` `0.01299`) OR `tm_ssim <= 0.54` (vs `0.5190`).
  2. **Falsifier 2 (Whole-image energy):** **REFUTED** if 40-scene mean `e_ratio` leaves `[0.95, 1.03]` (vs `exp_033b` `0.952`).
  3. **Falsifier 3 (40-scene `hdr_mse` vs `m17`/`m10`/`m11`):** **REFUTED** if paired `95% CI` for `hdr_mse` delta vs any of `m17`, `m10`, `m11` crosses `0`.
  4. **Falsifier 4 (40-scene `tm_mse` vs `m17` & `exp_033b`):** Explicitly track whether added 1-spp glossy variance causes `tm_mse > 0.00325` or fails to beat `m17` — if so, report honestly as `REFUTED` (motivates `exp_034b` Split-Residual Filtering directly).
  5. **Falsifier 5 (Dynamic safety & latency disclosure):** Report `SkinnedArena` 24-frame `tm_mse` (refuted if `> 0.00090`) and uncontended `720p` mean/median/max `total_ms` honestly (expected `~31–36 ms` before `exp_036` HWRT bounce-2+ speed sprint).
