# Pre-Registration: `exp_029_nbsrf61_sh2_clean`

**Date (UTC):** 2026-12-20
**Experiment ID:** `exp_029_nbsrf61_sh2_clean`
**Status:** FROZEN before editing/running `exp_029` validation or held-out test.
**Integrity rule:** Zero offline trained weights, zero synthetic training datasets, zero RGB hallucination, zero tuning on `TEST_SEEDS_EXP25` or unseen families (`BotanicalAtrium`, `NordicFoundry`, `CathedralVault`).

## 1. Motivation (Measured Directly in `exp_028`)

`exp_028_nbsrf6_sh_cv` established two strong verified wins and three exact fixable bugs:
- **Verified Wins:** (1) `SH2-CV` beat `SH0` on `10/10` scene families in raw pre-denoiser `tm_mse` (`-12.3%` mean, `-18.1%` vs `N-BSRF 5.0`); (2) HWRT live diffuse harvesting + persistent GPU ring replay beat `NoReplay` (`0.00364 @ 32.01 ms` vs `0.00382 @ 33.18 ms`, `tr=4.87` vs `5.56 ms`).
- **Three Exact Bugs Isolated by `exp_028`:**
  1. **Luma-only `l_cap` blue/magenta HDR spike (`hdr_mse = 116.0` in `RawCV`):** `lk_l = 0.2126*r + 0.7152*g + 0.0722*b <= 80.0` let pure blue/magenta neon reach `3,791` HDR on `CyberHallPBR` (`44.1`), `3,042` on `CathedralVault` (`8.53`), and `1,540` on `BotanicalAtrium` (`3.87`), vs `m10` (`mx=95..156`). Raising diffuse `l_cap` from `24.0` to `32.0` also overshot bright sunlit scenes (`Colonnade e=1.04`, `Cathedral e=1.02`).
  2. **Loosened specular firefly cap smeared metallic reflections:** Loosening `cap_l`/`s_firefly` from `4.5x + 0.60` to `8.5–9.0x + 1.50–1.80` smeared those specular spikes across `CyberHallPBR` neon ceilings and `NordicFoundry` wet floors, causing `m18` (`0.00364`) to trail `m17` (`0.00339`).
  3. **Redundant `SH2` work (`+2.40 ms` overhead):** `eval_primary` evaluated `27×48` scalar FP32 dot products unconditionally even on sky/metal threads, and `bs2` (`sync_f16` on `params_ema`) ran inside every step instead of once after the training loop.

## 2. One-Sentence Claim

`NBSRF61_SH2_Clean` (`gi_mode = 18` after the 3 isolated fixes: **per-channel peak HDR clamping + restored `l_cap = 24.0` diffuse**, **diffuse-only gentle EC ReBLUR keeping `m17`'s crisp specular filter**, and **active-thread/half SH2 eval + post-loop EMA FP16 sync**) simultaneously beats `ZeroData_ReBLUR_Fixed` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), and `MullerNRC_SVGF_HWRT` (`m11`) on `tm_mse`, `hdr_mse`, and `tm_ssim` while keeping `SH2-CV`'s raw pre-denoiser advantage across `TEST_SEEDS_EXP25` (`n = 40`, `1280×720`) with zero offline training data.

## 3. Headline Metrics & Falsifiers

- **Primary metric:** Paired 10-family cluster bootstrap `tm_mse` (`B = 10,000`, lower is better) on `TEST_SEEDS_EXP25` (`n = 40`, `1280×720` vs `512-spp` 6-bounce MC ref).
- **Co-primary Path B metric:** Raw pre-denoiser `SH2_RawCV` vs `SH0_RawCV` and `NBSRF5_RawCV` (`tm_mse` and `hdr_mse`).
- **Secondary metrics:** `hdr_mse`, `tm_ssim`, `grad_l1`, `total_ms` (target `<= 28.0 ms`), `energy_ratio` (overall and `CrytekSponza`), `f2f`, `Unseen3` (`n=12`), `CathedralVault` (`n=4`), and `SkinnedArena` 24-frame dynamic stress test.
- **Falsifiers:**
  1. **Falsifier 1 (Baseline Superiority):** **REFUTED** if paired 10-family bootstrap `95% CI` for `NBSRF61_SH2_Clean - ZeroData_ReBLUR_Fixed` (`m17`) is not strictly `< 0` on `tm_mse` (or fails to beat `m10` and `m11`).
  2. **Falsifier 2 (Raw HDR Spike Cure):** **REFUTED** if `NBSRF61_SH2_RawCV` `hdr_mse` fails to drop dramatically from `exp_028`'s `115.98` (target `< 5.0` mean across `n=40`).
  3. **Falsifier 3 (Speed):** **REFUTED** if mean `720p total_ms > 28.0 ms`.
  4. **Falsifier 4 (SH2 Raw Advantage & Null Controls):** **REFUTED** if `SH2_RawCV` fails to beat `SH0_RawCV` or if `NBSRF61_SH2_Clean` fails to beat `Null_Untrained_V6`, `Null_BlindZero_V6`, `PureMC_EqualTime`, and `PureMC_1spp`.

## 4. Frozen Split & Tuning Budget

- **Validation (tuning ONLY):** `VAL_SEEDS_EXP25` (`n = 21`, legacy 7 families only; max `6` configs covering `train_steps` in `{6, 8, 12}` and `lr`/`ema_decay`).
- **Test (frozen, 1 run):** `TEST_SEEDS_EXP25` (`n = 40`, `10` families × `4` seeds @ `1280×720`, identical seeds/refs to `exp_025–028`), writing compliant `_meta` via `write_results(path, payload, meta)`.
- **Baselines re-run in same script:** `ZeroData_ReBLUR_Fixed` (`m17, unc=1`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `NBSRF5_RawCV`, `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime`.
- **Ablations & Nulls:** `NBSRF61_SH0_Clean` (`m18, unc=1`), `NBSRF61_SH2_RawCV` (`m18, unc=5`), `NBSRF61_SH0_RawCV` (`m18, unc=7`), `Null_Untrained_V6` (`m18, unc=6`), `Null_BlindZero_V6`.
