# Pre-Registration: `exp_035c_syncfix_final`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_035c_syncfix_final`
**Status:** FROZEN before building the `hybrid_gi.rs` sync fix or running `exp_035c`.
**Parent Evidence:** [exp_035b SUMMARY.md](../exp_035b_unbiased_taa_envbrdf/SUMMARY.md) (found missing `CUDA → Vulkan` `stream.synchronize()` in `hybrid_gi.rs:902` causing race corruption under GPU load on `#33016, #33025, #33036, #34004`, and refuted `EnvBRDF` `u7` vs `u6`).

## 1. One-Sentence Claim
With the **`CUDA → Vulkan` `stream.synchronize()` race fix** added inside `hybrid_gi.rs::dispatch_hwrt` and refuted `EnvBRDF` dropped (`unc_mode = 9`: `SplitRes_NoGuide + Pure-HWRT MB3 + Packed 18×18 Tiled + Linear-HDR TAA + Responsive caps n_d<=12, n_s<=8..16`), **`HighCov_LinTAA_Resp` (`1.0`) locks in clean, race-free Phase 1 headline superiority over `ReBLUR_Fixed_MIS` (`m17`), `NBSRF5` (`m10`), `Muller-2021` (`m11`), `HighCov_KarisTAA` (`u4`, on `hdr_mse`), `Null_BlindZero_V5`, and `PureMC_EqualTime` (`4-spp`) across `TEST_SEEDS_EXP25` (`n = 40 @ 1280×720`) — and `Tiled_LinTAA_Resp` (`0.28/0.30`) beats `m17` on speed (`<= 27.5 ms`), `hdr_mse` (`40/40`), and `e_ratio`**.

## 2. Frozen Protocol
- **Split:** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`). Separate 10-scene `2048-spp` clean-ref diagnostic table. Zero test-set tuning.
- **Sync fix:** `self.cu_eng.stream.synchronize()?` at top of `VkCudaHybridGiEngine::dispatch_hwrt` (`hybrid_gi.rs:907`). Preserves `unc_mode = 0..8`; adds `unc_mode = 9` (`LinTAA + Resp`, `use_envbrdf = 0`).
- **Variants:**
  - `HighCov_LinTAA_Resp` (`m19, u9, tau_unc = 1.0`)
  - `Tiled_LinTAA_Resp` (`m19, u9, tau_unc = 0.0`)
  - `HighCov_KarisTAA` (`m19, u4, tau_unc = 1.0`)
  - `ReBLUR_Fixed_MIS` (`m17, u1, tau_unc = 0.0`)
  - `NBSRF5_NoShadowHead_HWRT` (`m10, u0, tau_unc = 0.0`)
  - `MullerNRC_SVGF_HWRT` (`m11`)
  - `Null_BlindZero_V5` (`m19, u9, tau_unc = 1.0, blind_zero = True`)
  - `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`)

## 3. Falsifiers
1. **Falsifier 1 (Sync-fix regression check):** **REFUTED** if idle `ObjMuseum #33016` `e_ratio < 0.85` OR `CyberHallPBR #33025` `tm_ssim < 0.58` OR `dispatch_hwrt` sync adds `> 1.5 ms` vs `exp_035a` median (`26.99 / 30.99 ms`).
2. **Falsifier 2 (`HighCov_LinTAA_Resp` vs `m17`/`m10`/`m11`):** **REFUTED** if `HighCov_LinTAA_Resp` fails paired `95% CI < 0` on `tm_mse`, `hdr_mse`, and `grad_l1` (and `CI > 0` on `tm_ssim`) vs **all three** (`m17`, `m10`, `m11`), OR `f2f > 0.0012`, OR `tm_ssim <= 0.720`.
3. **Falsifier 3 (`Tiled_LinTAA_Resp` speed & quality vs `m17`):** **REFUTED** if `Tiled_LinTAA_Resp` fails `40/40` faster than `m17` (`<= 27.5 ms`), OR fails `hdr_mse` (`40/40`), OR `e_ratio < 0.94`.
4. **Falsifier 4 (Dynamic `SkinnedArena` & `2048-spp`):** **REFUTED** if `HighCov_LinTAA_Resp` `SkinnedArena 24f` `tm_mse > 0.00095` (beats `m17 0.00097`) OR 10-scene `2048-spp` `tm_ssim < 0.805`.
5. **Falsifier 5 (Neural value control):** **REFUTED** if `HighCov_LinTAA_Resp` fails to beat `Null_BlindZero_V5` (`u9`) with `CI95` excluding 0 on `tm_mse`, `hdr_mse`, `tm_ssim`, and `grad_l1`.
