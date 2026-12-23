# Pre-Registration: `exp_033a_oracle_decomp_audit`

**Date (UTC):** 2026-12-22
**Experiment ID:** `exp_033a_oracle_decomp_audit`
**Status:** FROZEN before running `exp_033a`. Strictly read-only diagnostic audit (ZERO modifications to production rendering kernels or weights).
**Parent Rules:** [GEMINI.md](../../GEMINI.md), [docs/CLAIMS.md](../../docs/CLAIMS.md)

## 1. Scientific Goal

Before modifying shaders for Path 1 (`SR-NIVT`: Split-Residual NIRC + NVC + PSR/EnvBRDF + `sm_86` speed sprint), measure with ground-truth exactness across `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`):
1. **Error decomposition (`tm_mse`, `hdr_mse`, `tm_ssim`, `e_ratio`):** How much of `UnbiasedGeo_Fixed`'s gap to `512-spp` 6-bounce MC ref comes from **(a) `dir_diff` (direct diffuse + cast shadows)**, **(b) `ind_diff` (indirect diffuse GI)**, **(c) `all_spec` (direct + indirect glossy/mirror specular)**, **(d) `emit_vol` (emissives/sky/godrays)**, and **(e) primary-visibility AA/jitter mismatch** (`pred` unjittered G-buffer albedo/normal vs `512-spp` jittered GT).
2. **Energy-loss localization:** Per-component `e_ratio` (`raw` vs `denoised`) to locate exactly where `CrytekSponza`'s `e_ratio = 0.845` deficit and `CyberHallPBR`'s `hdr_mse = 1.2743` come from.
3. **Effective spatial support (`N_eff`):** Per-family mean and p10 `N_eff = (sum w)^2 / sum(w^2)` of `UnbiasedGeo_Fixed`'s strict geometric filter (especially on fluted `InstancedColonnade1M`, `CathedralVault`, `BotanicalAtrium`, `NordicFoundry`).
4. **Full-pipeline timing breakdown:** Log `gbuf_ms`, `restir_ms`, `nrc_train_ms`, `nrc_eval_ms`, `svgf_ms`, and `total_ms` for `UnbiasedGeo_Fixed`, `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), and `MullerNRC_SVGF_HWRT` (`m11`) to account for the `~7.75 ms` unlogged slice in `exp_032`.

## 2. One-Sentence Claim & Decision Criterion

This is a **measurement/diagnostic audit** (no new algorithm claimed). Key quantitative checks:
- **Exact split conservation check (PASS/FAIL):** Reconstructed `pred_dir_diff + pred_ind_diff + pred_all_spec + pred_emit_vol` must match `UnbiasedGeo_Fixed`'s actual `hdr` output (`max_abs_err < 1e-3`), and `gt_dir_diff + gt_ind_diff + gt_dir_spec + gt_ind_spec + gt_emit_vol` must match `ref_hdr` (`max_abs_err < 1e-3`, verified directly inside `tlas_pure_mc_decomp_kernel`).
- **Decision rule for `exp_033b`–`exp_035`:** Prioritize whichever component swap yields the largest paired `Δtm_ssim` / `Δtm_mse` recovery on the 4 weakest families (`CrytekSponza`, `CyberHallPBR`, `NordicFoundry`, `InstancedColonnade1M`), and target systems optimization at the largest measured stage in `{gbuf_ms, restir_ms, nrc_train_ms, nrc_eval_ms, svgf_ms}`.

## 3. Frozen Protocol

- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, `512-spp` 6-bounce MC ref), zero tuning.
- **Baselines timed identically:** `UnbiasedGeo_Fixed` (`m19, unc=1`), `ReBLUR_Fixed_MIS` (`m17, unc=1`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`).
- **Falsifier (diagnostic integrity):** Audit is invalid if either split conservation error exceeds `1e-3` on any scene or if `UnbiasedGeo_Fixed` metrics deviate significantly from `exp_032` (`|Δmean tm_mse| > 0.0002`).
