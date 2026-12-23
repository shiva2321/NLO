# Pre-Registration: `exp_034c_denoiser_fix`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_034c_denoiser_fix`
**Status:** FROZEN before editing `kpcn_wmma.cu` or running `exp_034c`.
**Parent Evidence:** [exp_034b SUMMARY.md](../exp_034b_split_residual/SUMMARY.md), [exp_034a SUMMARY.md](../exp_034a_spec_unbiased_mb/SUMMARY.md), diagnostic probe `task-10232` (`hist_len`, `dg_d`/`dg_s` reset %, spikes, and `CathedralVault #33009` emerald/ruby mirror confetti).

## 1. Root Cause Isolated by `exp_034b` + Probe `task-10232`
1. **Diffuse `(1, 2, 4)` + zero diffuse firefly guard** cut spatial reach from `±11 px` to `±7 px` while raw `diff_raw*dk` hit `61.246` on `CrytekSponza #33000` (`max_hdr = 147.9` on `#33020`) and `38.246` on `InstancedColonnade1M #33002`.
2. **Smooth-mirror confetti & low temporal cap:** `rough < 0.06` mirrors (`CathedralVault #33009` `[629,495]` `rough = 0.0300`, `CyberHallPBR #33005` `4.3%` px) were capped at `n_s_cap = 4.0` (`hist_len_s mean = 3.96`) with `do_sp = false`, exposing raw 1-spp ruby/emerald stained-lancet reflections (`[0.9722, 3.4694, 2.2637]` vs `[5.5, 19.0, 12.0]` emerald lancet in `tlas_bvh.rs:2303`) as green/pink/gray confetti on the white choir-screen reflection.
3. **Online neural-guide jitter resets:** `dg_d > 0.25` / `dg_s > 0.30` reset `3.70%` diffuse and `2.47%` specular on static `CyberHallPBR` (`glossy hist_len_s mean = 7.97`), and `1.82% / 3.20%` on `InstancedColonnade1M` (`hist_len_d mean = 8.21`).
4. **Redundant per-neighbor `kpcn_eval_v5_chat`:** cost `+0.987 ms` (`dn = 8.508 ms`) across 18 taps/pixel.
5. **Missing `guide_mode = 0` control:** `exp_034b` compared EMA guide vs noisy luma (`40/40` win), but never isolated `guide_mode = 1` vs pure geometry (`guide_mode = 0`).

## 2. One-Sentence Claim
On top of identical `exp_034a` `MB3` ray tracing, restoring `(1, 3, 7)` diffuse à-trous dilation with a wide `16 * mean_8nbr + 6.0` diffuse outlier guard, caching `C_hat` once per pixel, raising temporal caps (`N_max = 24` diffuse/direct, `16` mirrors, `min(10 + 48*rough, 24)` glossy) with calmer `dg` reset thresholds (`0.55 / 0.60`), and adding a hit-distance-gated `3×3` pass-0 mirror filter for `rough < 0.055` alongside the roughness-adaptive `3×3` specular filter **recovers `exp_034a`'s `tm_mse`/`hdr_mse`/`SkinnedArena` dynamic wins while cutting `f2f`, `grad_l1`, `CathedralVault` mirror confetti, and `dn_ms` (`~1.0 ms`), and cleanly isolates `SplitRes` and `EMAGuide` in a 3-way ablation (`guide_mode = 0` vs `guide_mode = 1` vs `Ablation_NoSplit`)**.

## 3. Frozen Protocol & Clean 3-Way Ablation
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Zero test-set tuning.
- **Unchanged from `exp_034a`:** All `tlas_trace.cu` `MB3` ray tracing (`p_d_min=0.28`, `p_s_min=0.30`), `cap_l = 16.0 * mean_8nbr + 6.0` on `rough >= 0.08` specular.
- **3-way `gi_mode == 19` ablation (+ standard baselines):**
  - `SplitRes_NoGuide` (`unc_mode = 4`: `split_mode = 1, guide_mode = 0`, pure geometry weights)
  - `SplitRes_EMAGuide` (`unc_mode = 1`: `split_mode = 1, guide_mode = 1`, lagged `t-1` EMA neural guide)
  - `Ablation_NoSplit` (`unc_mode = 5`: `split_mode = 2, guide_mode = 0`, no split subtraction, pure geometry weights)
  - `Null_BlindZero_V5` (`unc_mode = 4, blind_zero = True`)
  - Baselines: `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).

*(Backward compatibility preserved: `unc_mode=0` legacy KPCN-WMMA, `unc_mode=2` `Null_NoisyLumaGuide`, `unc_mode=3` `Ablation_NoSplit_EMAGuide`.)*

## 4. Falsifiers
1. **Falsifier 1 (Recovery & `m17`/`m10`/`m11` comparison):** **REFUTED** if neither `SplitRes_NoGuide` nor `SplitRes_EMAGuide` beats `exp_034b` (`tm_mse = 0.00342`, `hdr_mse = 0.2275`) AND achieves `tm_mse <= 0.00315` with paired `95% CI < 0` on `hdr_mse` vs all three (`m17`, `m10`, `m11`) and `tm_mse` vs `m11` (report `m17`/`m10` `tm_mse` CI honestly either way).
2. **Falsifier 2 (`f2f` & `grad_l1` improvement):** **REFUTED** if best `SplitRes` fails to cut `f2f` below `0.0024` (vs `exp_034b 0.00360`, `-33%`) OR fails to cut `grad_l1` below `0.0285` (vs `0.03071`) OR `tm_ssim <= 0.700`.
3. **Falsifier 3 (Dynamic `SkinnedArena` ghosting guard & energy):** **REFUTED** if `SkinnedArena` 24-frame dynamic `tm_mse > 0.00075` (recovering from `exp_034b 0.000928`) OR 40-scene `e_ratio` leaves `[0.93, 1.03]` (or `CrytekSponza` `e_ratio < 0.80`).
4. **Falsifier 4 (`C_hat` cache latency win):** **REFUTED** if `SplitRes_NoGuide` fails to beat `exp_034b`'s `SplitRes_EMAGuide` vs `Ablation_NoSplit` split overhead (`+0.987 ms` → must be `<= +0.35 ms`).
5. **Falsifier 5 (Clean 3-way attribution):** Pre-registered diagnostic outcome — report honestly whether `EMAGuide (u1)` beats `NoGuide (u4)` and whether `SplitRes_NoGuide (u4)` beats `Ablation_NoSplit (u5)` on paired `tm_mse` and `tm_ssim`; the winning variant promotes to `exp_036`.
6. **Falsifier 6 (`CyberHallPBR` & `CathedralVault` visual check):** **REFUTED** if `CathedralVault` `2048-spp` `tm_ssim` drops below `exp_034b` (`0.7492`) OR `CyberHallPBR` `2048-spp` `tm_ssim` drops below `0.600` (vs `0.6134`).
