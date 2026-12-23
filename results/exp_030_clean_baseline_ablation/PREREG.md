# Pre-Registration: `exp_030_clean_baseline_ablation`

**Date (UTC):** 2026-12-21
**Experiment ID:** `exp_030_clean_baseline_ablation`
**Status:** FROZEN before editing `tlas_trace.cu` or running `exp_030`.
**Integrity rule:** Zero offline trained weights, zero synthetic training datasets, zero RGB hallucination, zero tuning on `TEST_SEEDS_EXP25` or unseen families. Zero changes to `exp_027–029` historical records.

## 1. Purpose

Close the two open confounds discovered after `exp_029_nbsrf61_sh2_clean`:
1. **Unconfounded `m17` baseline (`do_spec_mis` bug fix):** Add `gi_mode == 17` to the 6 SW+HWRT `rad_sp`/`nd_min`/`rz_max`/`sp_iters`/`do_spec_mis`/`do_spec_mis_s` sites in `tlas_trace.cu` (`1216–1310`, `2651–2820`), so `m17` no longer double-counts direct specular highlights (`CyberHallPBR` `max_hdr = 92.1` in `exp_029`).
2. **Isolate the `m18` grain / `tm_ssim` drop (`ec_mode = 0` vs `ec_mode = 1`):** Compare `NBSRF61_SH2_OldReBLUR` (`m18, unc=4, ec_mode=0`) against `NBSRF61_SH2_EC` (`m18, unc=0, ec_mode=1`), where `ec_mode` is the **only** difference (`cuda_aaa_gi.rs:7010`).

## 2. One-Sentence Claim

With `gi_mode == 17`'s `do_spec_mis` bug fixed and `ec_mode = 0` restored on `N-BSRF 6.1`, `NBSRF61_SH2_OldReBLUR` (`m18, unc=4`) recovers the `-0.011` to `-0.021` `tm_ssim` lost in `exp_029` (removing the `NordicFoundry`/`CrytekSponza`/`SkinnedArena` grain), matches or beats the bug-fixed `ReBLUR_Fixed_MIS` (`m17`) baseline on `tm_mse`, `hdr_mse`, and `tm_ssim`, and retains `SH2-CV`'s raw pre-denoiser advantage across `TEST_SEEDS_EXP25` (`n = 40`, `1280×720`).

## 3. Frozen Protocol

- **Hyperparameters (ZERO new tuning):**
  - `m18` variants: frozen `exp_029` selected config (`train_steps=12, train_rays=2048, lr=0.012, ema_decay=0.88, tau_unc=0.04`).
  - `m17`, `m10`, `m11` baselines: frozen standard config (`train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, tau_unc=0.0`).
- **Evaluation:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720` vs `512-spp` 6-bounce MC ref, identical seeds/refs to `exp_025–029`) + 24-frame fast-motion `SkinnedArena` dynamic stress test.
- **Statistics:** Paired 10-family cluster bootstrap (`B = 10,000`) via `paired_cluster_bootstrap`.
- **Methods (13):** `NBSRF61_SH2_EC`, `NBSRF61_SH2_OldReBLUR`, `NBSRF61_SH0_EC`, `NBSRF61_SH2_RawCV`, `NBSRF61_SH0_RawCV`, `Null_Untrained_V6`, `Null_BlindZero_V6`, `ReBLUR_Fixed_MIS`, `NBSRF5_NoShadowHead_HWRT`, `NBSRF5_RawCV`, `MullerNRC_SVGF_HWRT`, `PureMC_1spp`, `PureMC_EqualTime`.

## 4. Falsifiers

1. **Falsifier 1 (`ec_mode` diagnosis):** **REFUTED** if `NBSRF61_SH2_OldReBLUR` (`ec_mode=0`) does **not** beat `NBSRF61_SH2_EC` (`ec_mode=1`) on paired `tm_ssim` (`CI95` strictly `> 0`) and `tm_mse` (`CI95` strictly `< 0`).
2. **Falsifier 2 (Unconfounded `m17` superiority):** **REFUTED** if `NBSRF61_SH2_OldReBLUR` fails to match or beat bug-fixed `ReBLUR_Fixed_MIS` (`m17`) on paired `tm_mse` (`CI95` strictly `< 0` for superiority) and `tm_ssim`.
3. **Falsifier 3 (Raw `SH2-CV` reproducibility):** **REFUTED** if `NBSRF61_SH2_RawCV` fails to beat `NBSRF61_SH0_RawCV` and `NBSRF5_RawCV` on paired `tm_mse`.
4. **Falsifier 4 (Speed):** **REFUTED** if mean `720p total_ms > 28.0 ms`.
5. **Falsifier 5 (Null Controls):** **REFUTED** if `NBSRF61_SH2_OldReBLUR` fails to beat `Null_Untrained_V6`, `Null_BlindZero_V6`, `PureMC_EqualTime`, and `PureMC_1spp`.
