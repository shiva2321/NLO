# Pre-Registration: `exp_034_glossy_multibounce`

**Date (UTC):** 2026-12-22
**Experiment ID:** `exp_034_glossy_multibounce`
**Status:** FROZEN before editing `tlas_trace.cu` or running `exp_034`.
**Parent Evidence:** [exp_033b SUMMARY.md](../exp_033b_restir_mis_fix/SUMMARY.md), `task-9863` bounce-depth curve (`CyberHallPBR` `1b=0.01378 → 2b=0.00322 → 3b=0.00099`, `512-spp` self-noise `CrytekSponza=0.5588`, `NordicFoundry=0.7551`, `BotanicalAtrium=0.8386`, `CyberHallPBR=0.8881`), [GEMINI.md](../../GEMINI.md).

## 1. Root Cause Proven in `exp_033b` + `task-9863`

1. In `tlas_v5_gi_shade_hits_kernel` (line 5203), bounce-2+ continuation ran **only** for `is_mirror_direct && m1.spec_frac > 0.25 && m1.rough < 0.055`. On glossy metallic corridors (`CyberHallPBR rough=0.15..0.35, sf=0.84..0.93`, `BotanicalAtrium rough=0.27, sf=0.86`, `NordicFoundry`), **84% of the colored ceiling reflections are bounce 2+**. Stopping at bounce 1 caused `UnbiasedGeo_Fixed` (`tm_mse = 0.01299` on `CyberHallPBR`, **40% of our entire 40-scene `tm_mse`!**) to match **1-bounce MC (`0.01378`)** instead of 6-bounce MC, turning vivid green/cyan/magenta neon ceiling reflections into muddy yellow-gray.
2. Separately, our `task-9863` self-noise audit revealed that comparing against a `512-spp` reference imposes a hard noise ceiling (`CrytekSponza = 0.5588`, `NordicFoundry = 0.7551`, `BotanicalAtrium = 0.8386`, `CyberHallPBR = 0.8881`).

## 2. One-Sentence Claim

Adding general-purpose **multi-bounce glossy specular continuation** (up to 3 total bounces inside `tlas_v5_gi_shade_hits_kernel`, continuing whenever `m_cur.spec_frac > 0.20 && m_cur.rough < 0.42 && max3(w_cur) > 0.05`, gated via unused `cv_pix_kind` bit `0x08000000U` exclusively on `gi_mode == 19` so `m10`/`m17`/`m11` remain untouched) **eliminates the 1-bounce glossy ceiling failure on `CyberHallPBR`, `NordicFoundry`, and `BotanicalAtrium`**, cutting **`CyberHallPBR` `tm_mse` by ≥ 25% (from `0.01299` to `≤ 0.00974`)** and **40-scene mean `tm_mse` to `≤ 0.00280`** while keeping mean `720p` latency `≤ 31.0 ms`.

*(Zero change to the frozen `512-spp` headline benchmark! As a strictly separate extra diagnostic table, we also evaluate 10 scenes — 1 per family — against a `2048-spp` clean reference to report real progress free of `512-spp` ref noise.)*

## 3. Frozen Protocol & Falsifiers

- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, `512-spp` 6-bounce MC ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Zero tuning.
- **Methods:** `UnbiasedGeo_MB3` (`m19, unc=1`, with `0x08000000U` glossy MB3), `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `Null_BlindZero_V5` (`m19, blind_zero=True`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).
- **Falsifiers:**
  1. **Falsifier 1 (`CyberHallPBR` ceiling):** **REFUTED** if `CyberHallPBR` 4-seed mean `tm_mse > 0.00974` (`-25%` vs `exp_033b`'s `0.01299`) OR `CyberHallPBR` `tm_ssim <= 0.55`.
  2. **Falsifier 2 (40-scene headline vs `m17`/`m10`/`m11`):** **REFUTED** if `UnbiasedGeo_MB3` fails to achieve paired `95% CI < 0` on `tm_mse` AND `hdr_mse` vs **all three** (`m17`, `m10`, `m11`), OR mean `tm_mse > 0.00280`.
  3. **Falsifier 3 (Speed):** **REFUTED** if mean `720p total_ms > 31.0 ms` on uncontended RTX 3060.
  4. **Falsifier 4 (Energy & Dynamic safety):** **REFUTED** if mean `e_ratio` leaves `[0.93, 1.03]` OR `SkinnedArena` dynamic `tm_mse > 0.00083`.
