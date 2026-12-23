# Pre-Registration: `exp_035b_unbiased_taa_envbrdf`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_035b_unbiased_taa_envbrdf`
**Status:** FROZEN before editing `svgf_dual.cu`, `tlas_trace.cu`, `kpcn_wmma.cu`, or `cuda_aaa_gi.rs`.
**Parent Evidence:** [exp_035a SUMMARY.md](../exp_035a_taa_parity/SUMMARY.md) (`HighCov_TAA` hit `tm_mse=0.00283, tm_ssim=0.7159, grad_l1=0.02639, f2f=0.00088, 2048-spp=0.8014`, but Karis TAA's concave `tonemap_karis` blending jumped `hdr_mse` `0.2320 → 0.3494` and dropped `e_ratio` `0.955 → 0.920`; `SkinnedArena 24f` regressed from `exp_034a 0.000723` to `0.001066`).

## 1. One-Sentence Claim
Replacing concave Karis-space TAA blending with **unbiased linear-HDR YCoCg variance-clipped TAA (`kpcn_taa_unbiased_kernel`, `unc_mode = 6`)**, adding **analytic Karis/Lazarov + Turquin MS-GGX `EnvBRDF(F0, sf, rough, NdotV)` specular demodulation (`unc_mode = 7`)**, and restoring **responsive temporal history caps (`n_d <= 12, n_s <= 8..16` with all-roughness `dg_s` reset, `unc_mode = 8`)** on top of `exp_035a`'s pure-HWRT MB3 tiled `SplitRes_NoGuide` pipeline (`m19`) **eliminates the `+50.6%` Jensen `hdr_mse` crush and restores `e_ratio >= 0.95` while preserving/improving `tm_mse`, `tm_ssim`, `grad_l1`, `f2f`, and dynamic `SkinnedArena` — strictly beating `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5` (`m10`), `Muller-2021` (`m11`), `Karis TAA` (`unc_mode = 4`), and `Null_BlindZero_V5` on `TEST_SEEDS_EXP25` (`n = 40 @ 1280×720`)**.

*(Scope note: `PSR rough < 0.08` requires altering primary G-buffer hits & motion vectors inside Vulkan `hw_rt_wavefront.comp` and is intentionally excluded from `exp_035b` to keep Phase 1 completion surgical and unconfounded.)*

## 2. Frozen Protocol
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Separate 3-seed `readback_hdr=False` pure-GPU latency diagnostic (does not replace frozen table). Zero test-set tuning.
- **Baselines untouched:** `svgf_taa_resolve_kernel`, `gi_mode = 17/10/11`, and `gi_mode = 19, unc_mode = 0..5` remain unchanged.
- **New `gi_mode = 19` modes (clean 3-step single-factor ablation ladder):**
  - `HighCov_KarisTAA` (`unc_mode = 4, tau_unc = 1.0`): exact `exp_035a` control.
  - `HighCov_LinTAA` (`unc_mode = 6, tau_unc = 1.0`): + `kpcn_taa_unbiased_kernel` (linear-HDR bilinear fetch, linear 3×3 YCoCg `mu ± 1.65*sig` clamp, linear HDR blend).
  - `HighCov_LinTAA_EnvBRDF` (`unc_mode = 7, tau_unc = 1.0`): + exact matching `kpcn_env_brdf_sk(sa, sf, rough, ndotv)` (`floor = 0.025f`) across `emit_rays`, `mb3_shade_b1`, `mb3_shade_bnext`, `mb3_finalize_cv`, `kpcn_eval_v5_chat`, and `kpcn_spatial_p2_composite`.
  - `HighCov_LinTAA_EnvBRDF_Resp` (`unc_mode = 8, tau_unc = 1.0`): + responsive caps (`n_d <= 12`, `n_s <= 8` for `rough < 0.14`, `min(8 + 24*rough, 16)` otherwise, `dg_s > 0.60` active for all roughness).
  - `Tiled_LinTAA_EnvBRDF_Resp` (`unc_mode = 8, tau_unc = 0.0`): speed-tier (`p_d/p_s = 0.28/0.30`).
  - `Null_BlindZero_V5` (`unc_mode = 8, tau_unc = 1.0, blind_zero = True`).
  - Baselines: `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).

## 3. Falsifiers
1. **Falsifier 1 (Linear-HDR TAA Jensen fix):** **REFUTED** if `HighCov_LinTAA` (`u6`) fails paired `95% CI < 0` on `hdr_mse` vs `HighCov_KarisTAA` (`u4`) OR fails `hdr_mse <= 0.250` OR fails `e_ratio` in `[0.94, 1.02]` (or `CrytekSponza e_ratio < 0.80`).
2. **Falsifier 2 (`EnvBRDF` ablation):** **REFUTED** if `HighCov_LinTAA_EnvBRDF` (`u7`) fails to improve `hdr_mse` or `tm_mse` vs `HighCov_LinTAA` (`u6`) (reported honestly either way).
3. **Falsifier 3 (Final `HighCov` vs `m17`/`m10`/`m11`):** **REFUTED** if best `u6/u7/u8` (headline `u8`, reported alongside `u6`/`u7`) fails paired `95% CI < 0` on `tm_mse`, `hdr_mse`, and `grad_l1` (and `CI > 0` on `tm_ssim`) vs **all three** (`m17`, `m10`, `m11`), OR `f2f > 0.0012`, OR `tm_ssim <= 0.720`.
4. **Falsifier 4 (`Tiled_LinTAA_EnvBRDF_Resp` speed & quality vs `m17`):** **REFUTED** if `Tiled` fails `40/40` faster than `m17` (`<= 27.5 ms`), OR fails paired `95% CI < 0` on `hdr_mse` vs `m17`, OR fails `e_ratio >= 0.94`.
5. **Falsifier 5 (Dynamic `SkinnedArena` & `2048-spp`):** **REFUTED** if `u8` `SkinnedArena 24f` `tm_mse > 0.00085` (target `<= 0.00080`) OR 10-scene `2048-spp` `tm_ssim < 0.805`.
6. **Falsifier 6 (Neural value control):** **REFUTED** if `u8` fails to beat `Null_BlindZero_V5` (`u8`) with paired `95% CI` excluding 0 on `tm_mse`, `hdr_mse`, `tm_ssim`, and `grad_l1`.
