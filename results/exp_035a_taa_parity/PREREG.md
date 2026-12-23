# Pre-Registration: `exp_035a_taa_parity`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_035a_taa_parity`
**Status:** FROZEN before editing `cuda_aaa_gi.rs` or running `exp_035a`.
**Parent Evidence:** [exp_036 SUMMARY.md](../exp_036_hwrt_mb3_tiled/SUMMARY.md) (found `m17`, `m10`, and `m11` all execute `svgf_taa_resolve_kernel` at `cuda_aaa_gi.rs:5225, 8196`, whereas `m19` did not).

## 1. One-Sentence Claim
Enabling the **exact same `svgf_taa_resolve_kernel` (`Karis-tonemapped 3×3 YCoCg variance-clip TAA`)** already executed by `m17`, `m10`, and `m11` on top of `exp_036`'s `SplitRes_NoGuide` (`m19, unc_mode = 4`) pure-HWRT MB3 tiled pipeline **(single-factor parity fix, zero denoiser/ray changes)** eliminates `m19`'s period-2 Halton-2 jitter sawtooth and cuts `grad_l1`, `f2f`, and `InstancedColonnade1M` fluted aliasing — pushing **`HWRT_MB3_Tiled_HighCov_TAA` (`1.0`) to strictly beat `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5` (`m10`), `Muller-2021` (`m11`), and `Null_BlindZero_V5` across `tm_mse`, `hdr_mse`, `tm_ssim`, and `grad_l1` (and pushing `HWRT_MB3_Tiled_TAA` (`0.28/0.30`) strictly faster than `m17` `40/40` while beating it on `hdr_mse`, `tm_ssim`, and `grad_l1`)**.

## 2. Frozen Protocol
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Zero test-set tuning.
- **Single-factor edit:** Inside `run_kpcn_wmma_and_composite` (`unc_mode == 4`), `kpcn_spatial_p2_composite_kernel` outputs to `self.d_taa_raw` (`out_rgba8 = 0`), then launches `kernels.fn_taa_resolve` identically to `m17`/`m10`/`m11`. Zero changes to `tlas_trace.cu`, `kpcn_wmma.cu`, `svgf_dual.cu`, or any baseline.
- **Variants:**
  - `Tiled_TAA` (`m19, unc_mode=4, tau_unc=0.0`): exact `exp_036 Tiled` + TAA parity.
  - `HighCov_TAA` (`m19, unc_mode=4, tau_unc=1.0`): exact `exp_036 HighCov` + TAA parity.
  - `Null_BlindZero_V5` (`m19, unc_mode=4, tau_unc=1.0, blind_zero=True`): + TAA parity.
  - Baselines: `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).

## 3. Falsifiers
1. **Falsifier 1 (`HighCov_TAA` vs `m17`/`m10`/`m11`):** **REFUTED** if `HighCov_TAA` fails paired `95% CI < 0` on `tm_mse`, `hdr_mse`, and `grad_l1` (and `95% CI > 0` on `tm_ssim`) vs **all three** (`m17`, `m10`, `m11`), OR `f2f > 0.0014`, OR `tm_ssim <= 0.720`.
2. **Falsifier 2 (`Tiled_TAA` speed & quality vs `m17`):** **REFUTED** if `Tiled_TAA` fails to beat `m17` on speed (`40/40`, `<= 27.5 ms`), `hdr_mse`, and `tm_ssim`.
3. **Falsifier 3 (Dynamic `SkinnedArena` & energy):** **REFUTED** if `HighCov_TAA` `SkinnedArena` 24-frame dynamic `tm_mse > 0.00080` OR 40-scene `e_ratio` leaves `[0.93, 1.03]`.
4. **Falsifier 4 (`HighCov_TAA` clean `2048-spp`):** **REFUTED** if 10-scene `2048-spp` `tm_ssim < 0.800` (vs `exp_036 0.7854`, `m17 0.7792`).
5. **Falsifier 5 (Neural value control):** **REFUTED** if `HighCov_TAA` fails to beat `Null_BlindZero_V5` (`tau_unc = 1.0`) on paired `tm_mse`, `hdr_mse`, `tm_ssim`, and `grad_l1` (`95% CI`).
