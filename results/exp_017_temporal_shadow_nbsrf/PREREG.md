# Pre-registration: exp_017_temporal_shadow_nbsrf

Written BEFORE any validation tuning (`VAL_SEEDS_EXP17`) or held-out test run (`TEST_SEEDS_EXP17`). Changing anything below after seeing test results requires a NEW experiment ID (`GEMINI.md` §2.2).

- **Claim (one sentence):** Upgrading `CV-NBSRF` (`gi_mode = 6`) with temporal sun-visibility and direct-shadow SVGF accumulation (`3x3` variance-box anti-ghosting clamping), variance-stabilized CV importance weights (`eff_p = max(p, 0.30)`), mirror checkerboard reconstruction (`need_cb_recon`), all-roughness neural specular GI, a 4-pass diffuse à-trous filter, and Karis-YCoCg HDR TAA (`CV-NBSRF_TAA`) on zero-copy Vulkan Hardware Ray Tracing (`VK_KHR_ray_query`) achieves lower `1280x720` Reinhard-tonemapped MSE (`tm_mse`), higher `tm_ssim`, lower temporal flicker (`f2f`), and faster steady-state render latency across all 7 procedural/OBJ AAA scenes (`n = 28`) and unseen external `.obj/.mtl` meshes than `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_EqualTime`, ray-budget-matched `Null_UniformCV`, and all neural/zero null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`).

- **Headline task metrics (and directions):**
  1. `tm_mse` (lower is better) against converged `512-spp` 8-bounce unbiased Pure MC references at `1280x720` (`n = 28`).
  2. `tm_ssim` (higher is better) against converged `512-spp` 8-bounce unbiased Pure MC references at `1280x720` (`n = 28`).
  3. Frame-to-frame temporal flicker `f2f` (`mean(|HDR[f] - HDR[f-1]|)` on static camera segment, lower is better) compared side-by-side against `N-BSRF_Gated_ep15`, `SingleHead_NRC_Split`, and `ReSTIR_GI`.
  4. End-to-end `total_ms` / FPS (`720p` and `1080p`), HW RT vs SW TLAS speedup (`CrytekSponza` `262K` tris and `InstancedColonnade1M` `1.01M` tris), and adaptive bounce ray reduction fraction (`skipped / (skipped + traced)`).
  5. Out-of-distribution arbitrary `.obj/.mtl` generalization (`tm_mse` and `tm_ssim` vs `256-spp` Pure MC on an unseen procedural courtyard+bridge `.obj` mesh outside all 7 presets).

- **Falsifier (results that would refute the claim):**
  1. `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`) fails to achieve `mean tm_mse < 0.0040` or `mean tm_ssim > 0.72` at `720p` over `TEST_SEEDS_EXP17` (`n = 28`), OR fails to achieve lower mean `tm_mse` and higher mean `tm_ssim` than `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_EqualTime`, and ALL 5 null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`, `Null_UniformCV`).
  2. Uncertainty + crevice CV allocation (`CV-NBSRF_TAA_HWRT`) fails to beat ray-budget-matched `Null_UniformCV` (`gi_mode = 6, unc_mode = 3`) in mean `tm_mse` or `tm_ssim` over `TEST_SEEDS_EXP17`, or `sigma_spec` fails to positively correlate (`Pearson r > 0.10`) with held-out glossy pixel error.
  3. `CV-NBSRF_TAA_HWRT` fails to beat `CV-NBSRF_TAA_SW` in mean `total_ms` on large-triangle scenes (`CrytekSponza` and `InstancedColonnade1M`), OR fails to sustain `mean total_ms <= 33.3 ms` (`>= 30 FPS` at `720p`). *(Concurrent external GPU processes reported via `nvidia-smi` at start and end of run will be recorded explicitly without terminating external user jobs; any `> 33.3 ms` timing will be marked `REFUTED` on the speed sub-criterion.)*
  4. Unseen out-of-distribution external `.obj/.mtl` check fails `tm_mse < 0.003` or `tm_ssim > 0.85` against a `256-spp` unbiased Pure MC reference.

## Frozen protocol
- **Environment & Physics:** Identical frozen `nlo_core::tlas_bvh` + `nlo_core::benchmarks_obj` two-level SAH TLAS/BLAS engine (`exp_015`/`exp_016` scenes preserved unchanged for apples-to-apples physics comparison across all 7 AAA scene families: `CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`).
- **Inputs / Oracles:** Zero offline pretraining dataset; zero scene/light oracle inputs beyond standard G-buffer hit tensors.
- **Training objective & budget:** Online self-consistent 3-bounce suffix targets feeding symmetric Dual-Head `N-BSRF` (`334,280` FP32 params: shared 5-level hash grid + `MLP_diff` `32->32->32->4` + `MLP_spec` `32->32->32->4`) live on `sm_86` FP16 WMMA Tensor Cores.
- **Evaluation size & protocol:** 16-frame sweep (`dx=0.14, dz=0.06`; `SkinnedArena`/`CrytekSponza`/`BunnyTeapotGallery` animated at `0.05s/frame`) at `1280x720`, evaluating final frame against `512-spp` 8-bounce unbiased Pure MC reference (`1920x1080` throughput table also measured across all 7 families). Static temporal flicker `f2f` measured on 4 additional stationary camera frames (`frames 16..19`) after convergence.
- **Disjoint splits:**
  - `VAL_SEEDS_EXP17 = 16000..16020` (`n = 21`, 3 per family)
  - `TEST_SEEDS_EXP17 = 17000..17027` (`n = 28`, 4 per family) — touched ONCE for frozen evaluation.

## Controls and baselines (all run in the exact same script on `TEST_SEEDS_EXP17`)
- **Primary system & architecture variants:**
  1. `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`, `unc_mode = 0`, Vulkan `VK_KHR_ray_query` HW RT)
  2. `CV-NBSRF_TAA_SW` (`gi_mode = 6`, `unc_mode = 0`, CUDA SW TLAS)
  3. `N-BSRF_Gated_ep15` (`gi_mode = 4`, `tau_unc = 0.70`, `unc_mode = 0`, SW TLAS)
- **Competitive Baselines:**
  4. `SingleHead_NRC_Split` (`gi_mode = 2`)
  5. `SingleHead_NRC_ZeroInd` (`gi_mode = 0`)
  6. `ReSTIR_GI` (`gi_mode = 3`)
  7. `PureMC_1spp` and `PureMC_EqualTime`
- **Mandatory Null Controls:**
  8. `Null_UniformCV` (`gi_mode = 6, unc_mode = 3`, uniform random ray probability matched per scene to `CV-NBSRF_TAA_HWRT` total bounce trace fraction)
  9. `Null_NoNRC` (`use_nrc = False`, `train_steps = 0`)
  10. `Null_Untrained` (`use_nrc = True`, `train_steps = 0`)
  11. `Null_BlindZero` (`blind_zero = True`)
  12. `Null_StaticWrong` (trained on dim/cyan mismatched lighting, frozen, evaluated on true scene)

## Tuning budget
- Maximum **6** candidate configurations on `VAL_SEEDS_EXP17` (`16000..16020`, `640x360`, `128-spp` refs) tuning `(train_steps, train_rays, lr, ema_decay)`.
- Selection criterion: lowest validation `mean_tm_mse` subject to real-time validation latency budget.
- Log file: `results/exp_017_temporal_shadow_nbsrf/tuning_log.json`

## Reporting
- Results file with `_meta`: `results/exp_017_temporal_shadow_nbsrf/results.json`
- Ledger rows to update: `docs/CLAIMS.md` -> `C44..C46` (`OBSERVED`, `CONTROLLED`, `REFUTED` per §9/§14).
