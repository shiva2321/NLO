# Pre-Registration: `exp_032_unbiased_geo_filter`

**Date (UTC):** 2026-12-21
**Experiment ID:** `exp_032_unbiased_geo_filter`
**Status:** FROZEN before editing `kpcn_wmma.cu` or running `exp_032`.
**Parent Rules:** [GEMINI.md](../../GEMINI.md), [docs/CLAIMS.md](../../docs/CLAIMS.md)

## 1. Scientific Motivation (Measured Directly in `exp_031`)

`exp_031_kpcn_wmma` discovered two decisive facts:
1. Removing noisy-luminance bilateral self-rejection (`Null_UniformKernel_KPCN`) **cut `hdr_mse` by `-41.5%` (`0.3452 → 0.2019`)**, recovered `CrytekSponza` energy (`0.721 → 0.845`), beat `ReBLUR_Fixed_MIS` (`m17`) on `BunnyTeapotGallery`, `SkinnedArena`, `CrytekSponza`, and `CyberHallPBR`, and ran **faster** (`28.12 ms` vs `29.75 ms`).
2. However, the overly permissive geometry mask (`nd >= 0.40, d_ptol = 0.22 * depth`, no normal-dot falloff) smeared fluted vertical marble/concrete ridges on `CathedralVault`, `BotanicalAtrium`, `NordicFoundry`, and `InstancedColonnade1M` (`SSIM -0.11 to -0.13`), while `exp_031` trained `KPCN_WMMA` still suffered `2×2` `PixelShuffle(2)` stipple and `11.92 ms` denoiser latency.

## 2. One-Sentence Claim

Replacing `kpcn_convex_spatial_kernel`'s flat `nd >= 0.40` box mask with **strict unbiased geometric edge-stopping** (`powf(nd, 64) * expf(-dp / sigma_p)` for diffuse, `powf(nd, 128) * expf(-dp / sigma_ps)` for specular/direct, `same_mat` gating, **ZERO noisy-luminance self-rejection**) produces **`UnbiasedGeo_Fixed` (`gi_mode = 19, unc_mode = 1`, zero offline data, no `PixelShuffle` stipple)** that **strictly beats `ReBLUR_Fixed_MIS` (`m17`), `N-BSRF 5.0` (`m10`), and `MullerNRC_SVGF_HWRT` (`m11`) on `tm_mse`, `hdr_mse`, `tm_ssim`, AND `total_ms` (`<= 28.0 ms`)** across `TEST_SEEDS_EXP25` (`n = 40`, `1280×720`).

*(Also evaluated honestly in the same script: `KPCN_WMMA_StrictGeo` reusing the existing `exp_031` weights under the fixed mask, to verify whether those weights beat `UnbiasedGeo_Fixed` — no new training yet so this is a pure single-factor ablation!)*

## 3. Frozen Protocol & Falsifiers

- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720` vs `512-spp` 6-bounce MC ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Zero tuning.
- **Baselines & Nulls:** `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `KPCN_WMMA_StrictGeo` (`m19, unc=0`), `Null_BlindZero_V5` (`m17` blind), `PureMC_1spp`, `PureMC_EqualTime`.
- **Falsifiers:**
  1. **Falsifier 1 (Quality vs `m17`):** **REFUTED** if paired `95% CI` for `UnbiasedGeo_Fixed - ReBLUR_Fixed_MIS` is not strictly `< 0` on `tm_mse` AND `hdr_mse`, OR not strictly `> 0` on `tm_ssim`.
  2. **Falsifier 2 (Quality vs `m10` & `m11`):** **REFUTED** if `UnbiasedGeo_Fixed` fails to beat both `m10` and `m11` on paired `tm_mse`, `hdr_mse`, and `tm_ssim`.
  3. **Falsifier 3 (Speed):** **REFUTED** if mean `720p total_ms > 28.0 ms` OR not faster than `m17`.
  4. **Falsifier 4 (Energy & Fluted Walls):** **REFUTED** if `CathedralVault` or `BotanicalAtrium` `tm_ssim` drops below `0.64`.
