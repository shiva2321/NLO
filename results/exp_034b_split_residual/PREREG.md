# Pre-Registration: `exp_034b_split_residual`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_034b_split_residual`
**Status:** FROZEN before editing `kpcn_wmma.cu` or running `exp_034b`.
**Parent Evidence:** [exp_034a SUMMARY.md](../exp_034a_spec_unbiased_mb/SUMMARY.md), [exp_033b SUMMARY.md](../exp_033b_restir_mis_fix/SUMMARY.md), [GEMINI.md](../../GEMINI.md).

## 1. Root Cause From `exp_034a`
`exp_034a_spec_unbiased_mb` restored colored metallic/wet-floor reflections across `CyberHallPBR`, `BotanicalAtrium`, `NordicFoundry`, `BunnyTeapotGallery`, and `SkinnedArena_DynamicFast` (`hdr_mse = 0.1990`, `e_ratio = 0.954`, `tm_mse = 0.00324`), **but** missed Falsifier #4 because:
1. `kpcn_wmma.cu` filtered the **combined sum** `C_hat + R_ind` (smearing `N-BSRF 5.0`'s smooth detail instead of keeping `C_hat` unfiltered).
2. Fixed temporal blend `α = 0.15 / 0.25 / 0.20` averaged only `4.0` effective specular frames and `6.7` diffuse frames, letting `1-spp` glossy bounce-2/3 noise spike (`grad_l1 = 0.03174`, `f2f = 0.00361`).
3. Tiny 5-tap specular cross filter with rigid `nd >= 0.85` dropped bump-mapped neighbors on `CyberHallPBR`'s hex ceiling/walls and `NordicFoundry`'s glossy tiles.

## 2. One-Sentence Claim
Upgrading `gi_mode == 19` (`unc_mode == 1`) with **exact Split-Residual Filtering** (`C_hat` unfiltered + `SpatTempFilter(raw - C_hat)`), a **strictly lagged frame `t-1` EMA `N-BSRF 5.0` neural luminance guide** (decoupled from current-frame MC noise), **history-counted adaptive temporal `α_t`** (`N_max = 16` diffuse/direct, `min(6 + 40·rough, 16)` glossy specular, `4` mirrors, with neural-guide-shift reactive reset), and a **roughness-adaptive `3×3` cascaded specular filter** (`nd` softened smoothly on bumpy `rough >= 0.14` surfaces while `dp` preserves 3D flutes) **eliminates the 1-spp specular grain and `CrytekSponza` curtain blotches, dropping `grad_l1` to `≤ 0.0265`, `f2f` to `≤ 0.0014`, and 40-scene `tm_mse` to `≤ 0.00295` while strictly beating `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5` (`m10`), `Muller` (`m11`), and the noisy-luma-guide null control on `n=40`**.

*(All `exp_034a` `MB3` ray tracing and `cap_l = 16*mean+6` remain unchanged — pure denoiser upgrade, so latency stays near `~32.7 ms` pending `exp_036`'s HWRT bounce-2+ speed sprint.)*

## 3. Frozen Protocol & Controls
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Zero test-set tuning.
- **Modes on `gi_mode == 19` (clean single-factor ablations/controls in the same script!):**
  - `SplitRes_EMAGuide` (`unc_mode = 1`): Full `exp_034b` (Split-Residual + lagged `t-1` EMA neural guide + adaptive `α_t` + `3×3` spec).
  - `Null_NoisyLumaGuide` (`unc_mode = 2`): Identical Split-Residual + adaptive `α_t` + `3×3` spec, but replaces the noise-free `t-1` EMA neural guide with **current-frame noisy luma** (`kpcn_luma3(raw)`).
  - `Ablation_NoSplit` (`unc_mode = 3`): Identical lagged `t-1` EMA neural guide + adaptive `α_t` + `3×3` spec, but filters combined `C_hat + R_ind` instead of keeping `C_hat` unfiltered.
  - `Null_BlindZero_V5` (`unc_mode = 1, blind_zero = True`).
- **Baselines:** `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).

## 4. Falsifiers
1. **Falsifier 1 (40-scene `tm_mse` & `hdr_mse` vs `m17`/`m10`/`m11`):** **REFUTED** if `SplitRes_EMAGuide` has mean `tm_mse > 0.00295` OR fails paired `95% CI < 0` on `tm_mse` and `hdr_mse` vs **all three** (`m17`, `m10`, `m11`).
2. **Falsifier 2 (Noise & stability targets):** **REFUTED** if `grad_l1 > 0.0265` OR `f2f > 0.0014` OR `tm_ssim <= 0.700` (vs `exp_034a` `0.6889`).
3. **Falsifier 3 (Neural guide null control):** **REFUTED** if `SplitRes_EMAGuide` fails to beat `Null_NoisyLumaGuide` (`unc_mode = 2`) on `hdr_mse` AND `e_ratio` bias (`|e - 1|`).
4. **Falsifier 4 (Split-residual ablation):** **REFUTED** if `SplitRes_EMAGuide` fails to beat `Ablation_NoSplit` (`unc_mode = 3`) on paired `tm_mse` or `tm_ssim`.
5. **Falsifier 5 (Dynamic safety & energy):** **REFUTED** if `SkinnedArena` 24-frame dynamic `tm_mse > 0.00075` (ghosting guard!) OR 40-scene `e_ratio` leaves `[0.93, 1.03]`.
6. **Falsifier 6 (`CyberHallPBR` clean rainbow ceiling):** **REFUTED** if `CyberHallPBR` 4-seed `tm_mse > 0.0095` (vs `exp_034a` `0.01168`) OR `tm_ssim <= 0.60` (vs `0.5443`).
