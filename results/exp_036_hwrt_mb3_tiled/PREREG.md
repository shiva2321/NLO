# Pre-Registration: `exp_036_hwrt_mb3_tiled`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_036_hwrt_mb3_tiled`
**Status:** FROZEN before editing `tlas_trace.cu`, `kpcn_wmma.cu`, `cuda_aaa_gi.rs`, or `hybrid_gi.rs`.
**Parent Evidence:** [exp_034c2 SUMMARY.md](../exp_034c2_denoiser_clean/SUMMARY.md) (`SplitRes_NoGuide`, `gi_mode = 19, unc_mode = 4`: `tm_mse = 0.00338`, `hdr_mse = 0.2347`, `tm_ssim = 0.6974`, `grad_l1 = 0.02996`, `e_ratio = 0.949`, `f2f = 0.00317`, `total_ms = 34.34` [`gbuf=1.019, restir=5.694, train=5.087, eval=14.865, dn=7.676`]; `CyberHallPBR = 46.47 ms`).

## 1. Motivation (Measured Bottlenecks)
1. **`nrc_eval_ms = 14.865 ms` (`43.3%` of frame; `CyberHallPBR ~28 ms`):** `tlas_v5_gi_shade_hits_kernel` executes **software-BVH** `tlas_intersect_closest` for `do_mb3_cont` bounce-2/3 **and** SW-BVH `tlas_occluded` inside `sample_nee_tlas` for every bounce-1/2/3 hit.
2. **`dn_ms = 7.676 ms` (`22.4%` of frame):** `kpcn_convex_spatial_kernel` reads unpacked `16 B` `float4` G-buffers and `float4` radiance buffers across 3 full-screen global-memory passes plus a separate `kpcn_composite_kernel`.
3. **Upstream `10–13×` variance inflation:** `tlas_v5_gi_emit_rays_kernel` thins diffuse rays to `p_d_min = 0.28` and specular rays to `p_s_min = 0.30` (`3.3–3.6×` throughput multiplier), driving `CrytekSponza` curtain blotches (`max_hdr = 84.3`), `grad_l1 = 0.02996`, and `f2f = 0.00317`.

## 2. One-Sentence Claim
Moving `gi_mode == 19` bounce-2/3 closest-hit rays and **all** bounce-1/2/3 NEE shadow rays onto compacted Vulkan HWRT queues (`hw_rt_wavefront.comp` modes `1`/`2`, zero SW-BVH during real-time HWRT frames) **and** packing the promoted `exp_034c2` `SplitRes_NoGuide` spatial filter into a `16 B/px` G-buffer + `half4` ping-pong + `18×18` shared-memory tiled pass-0 + fused pass-2+composite **(A) cuts 40-scene mean latency from `34.34 ms` to `≤ 24.0 ms` (`dn ≤ 4.0 ms`, `CyberHallPBR ≤ 29.0 ms`) at quality parity (`|Δtm_mse| ≤ 0.00010`), and (B) when reinvesting freed HWRT budget to raise `p_d_min = p_s_min = 1.0` (`HighCov100`), strictly beats `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5` (`m10`), `Muller-2021` (`m11`), and `Null_BlindZero_V5` on `tm_mse`, `hdr_mse`, and `tm_ssim` (`≥ 0.720`) while dropping `grad_l1 ≤ 0.0275` and `f2f ≤ 0.0018` in `≤ 28.0 ms`**.

## 3. Frozen Protocol (Clean Two-Stage Ablation on Identical Build)
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Zero test-set tuning.
- **Note on `tau_unc` ray-coverage knob (`gi_mode == 19`, `unc_mode == 4`):** `tau_unc <= 0.0` retains `exp_034a/c2` default `p_d_min=0.28, p_s_min=0.30`; `tau_unc > 0.0` overrides `p_d_min = p_s_min = clamp(tau_unc, 0.20, 1.0)`.
- **Variants:**
  - `HWRT_MB3_Tiled` (`m19, unc_mode=4, tau_unc=0.0`): pure speed/parity test (`p_d_min=0.28, p_s_min=0.30`, zero SW-BVH, packed tiled filter + fused pass-2+composite).
  - `HWRT_MB3_Tiled_HighCov` (`m19, unc_mode=4, tau_unc=1.0`): identical pipeline with `p_d = p_s = 1.0` (`1-spp` diffuse + `1-spp` specular for every active pixel; zero sparse-ray variance multiplier!).
  - `Null_BlindZero_V5` (`m19, unc_mode=4, tau_unc=1.0, blind_zero=True`).
  - Baselines: `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`).

*(SW-BVH path `use_hwrt = false` remains intact for `test_kpcn_wmma_parity_and_controls` SW-vs-HWRT parity check!)*

## 4. Falsifiers
1. **Falsifier 1 (Pure Speed & Parity of `HWRT_MB3_Tiled`):** **REFUTED** if `HWRT_MB3_Tiled` (`tau_unc = 0.0`) exceeds `24.0 ms` mean (`CyberHallPBR > 29.0 ms`, `dn > 4.0 ms`) OR deviates from `exp_034c2` `0.00338` by `> 0.00015` `tm_mse` OR `> 0.005` `tm_ssim`.
2. **Falsifier 2 (`HighCov100` beats `m17`/`m10`/`m11`):** **REFUTED** if `HWRT_MB3_Tiled_HighCov` (`tau_unc = 1.0`) fails paired `95% CI < 0` on `tm_mse` AND `hdr_mse` vs all three (`m17`, `m10`, `m11`), OR `tm_ssim <= 0.720`, OR `grad_l1 > 0.0275`, OR `f2f > 0.0018`, OR `total_ms > 28.0 ms`.
3. **Falsifier 3 (Dynamic `SkinnedArena` & energy):** **REFUTED** if `HighCov` `SkinnedArena` 24-frame dynamic `tm_mse > 0.00080` OR 40-scene `e_ratio` leaves `[0.93, 1.03]` OR `CrytekSponza` `e_ratio < 0.84`.
4. **Falsifier 4 (`HighCov` clean `2048-spp`):** **REFUTED** if 10-scene `2048-spp` `tm_ssim` fails to beat `m17` (`0.7792`) and reach `>= 0.800` (with `CyberHallPBR >= 0.650`, `CrytekSponza >= 0.680`).
5. **Falsifier 5 (Neural value control):** **REFUTED** if `HWRT_MB3_Tiled_HighCov` fails to beat `Null_BlindZero_V5` (`tau_unc = 1.0`) on paired `tm_mse`, `hdr_mse`, and `tm_ssim` (`95% CI`).
