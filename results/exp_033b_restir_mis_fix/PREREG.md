# Pre-Registration: `exp_033b_restir_mis_fix`

**Date (UTC):** 2026-12-22
**Experiment ID:** `exp_033b_restir_mis_fix`
**Status:** FROZEN before editing `tlas_trace.cu` or running `exp_033b`.
**Parent Evidence:** [exp_033a SUMMARY.md](../exp_033a_oracle_decomp_audit/SUMMARY.md), [GEMINI.md](../../GEMINI.md), [docs/CLAIMS.md](../../docs/CLAIMS.md)

## 1. Root Cause Proven in `exp_033a` + Diagnostic Probes

1. In `tlas_restir_spatial_finish_kernel` (SW line 1276/1308, HWRT line 2786/2818), **`direct_diff` lacked the balance-heuristic MIS weight `w_mis_d = p_mix^2 / (p_mix^2 + pdf_diff^2)`**, even though `direct_spec` had `w_mis_s` and bounce-1 diffuse rays in `tlas_v5_gi_shade_hits_kernel` also accumulated emissive/sun hits with MIS! Pixels close to area lights (`d^2 -> 0`, e.g. `CathedralVault px(84,8)`) exploded to `raw_dir = 11,188.29`, `pred_dd = 4,178.86` (vs `gt_dd = 0.069`), inflating `dir_diff` `e_ratio` to **`1.31–1.77×`** across 6 families (`1.83–2.03×` even with `ReSTIR=OFF`).
2. In `tlas_v5_gi_shade_hits_kernel` (lines 5159–5185), bounce-1 emissive/sun hits assumed `p_sun = 0.35`, mismatching `separate_sun = 1` in ReSTIR DI (`p_sun = 0.0` for area lights, `1.0` for sun).

## 2. One-Sentence Claim

Adding exact complementary diffuse MIS (`w_mis_d`) to `tlas_restir_spatial_finish_kernel` (SW & HWRT, `gi_mode` `7..11, 17..19`) and matching `separate_sun = 1` (`p_sun = 0` for area lights, `1` for sun) in `tlas_v5_gi_shade_hits_kernel` **eliminates the `dir_diff = 1.31–1.77×` overbrightness / `4,178` wall-sconce singularities**, bringing `dir_diff` `e_ratio` into `[0.90, 1.15]` across all 10 families and strictly improving `UnbiasedGeo_Fixed`'s `tm_mse`, `tm_ssim`, and `InstancedColonnade1M` quality vs `exp_032`.

## 3. Frozen Protocol & Falsifiers

- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, `512-spp` split MC oracle ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Zero tuning.
- **Methods evaluated (same fix applied fairly to all shared baselines):**
  - `UnbiasedGeo_Fixed` (`m19, unc=1`)
  - `ReBLUR_Fixed_MIS` (`m17, unc=1`)
  - `NBSRF5_NoShadowHead_HWRT` (`m10`)
  - `MullerNRC_SVGF_HWRT` (`m11`)
  - `Null_BlindZero_V5` (`m19, unc=1, blind_zero=True`)
  - `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`)
- **Falsifiers:**
  1. **Falsifier 1 (`dir_diff` conservation):** **REFUTED** if mean `dir_diff` `e_ratio` of `UnbiasedGeo_Fixed` on ANY of `{InstancedColonnade1M, CathedralVault, CyberHallPBR, BotanicalAtrium, NordicFoundry, BunnyTeapotGallery}` falls outside `[0.90, 1.15]` (was `1.31–1.77` in `exp_033a`).
  2. **Falsifier 2 (`exp_033b` vs `exp_032` `UnbiasedGeo_Fixed`):** **REFUTED** if mean `tm_mse >= 0.00333` OR mean `tm_ssim <= 0.6909` across `n=40`.
  3. **Falsifier 3 (Paired vs `ReBLUR_Fixed_MIS` `m17`):** **REFUTED** if `UnbiasedGeo_Fixed` loses paired `hdr_mse` CI vs `m17` (must remain strictly `< 0`).
  4. **Falsifier 4 (Dynamic safety):** **REFUTED** if `SkinnedArena` 24-frame dynamic `tm_mse` increases by `> 0.0001` vs `exp_032` (`0.00073`).
