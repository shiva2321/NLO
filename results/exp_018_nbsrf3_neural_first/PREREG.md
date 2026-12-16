# Pre-registration: exp_018_nbsrf3_neural_first

Written BEFORE any validation tuning (`VAL_SEEDS_EXP18`) or held-out test run (`TEST_SEEDS_EXP18`). Changing anything below after seeing test results requires a NEW experiment ID (`GEMINI.md` §2.2).

- **Claim (one sentence):** Upgrading `N-BSRF` to `N-BSRF 3.0 Neural-First` (`gi_mode = 7`: `48`-wide Triple-Head FP16 WMMA MLPs over a shared `L2`-resident `5`-level `F=4` spatial hash grid plus a dedicated `4`-level `F=2` shadow/AO hash grid, `Head 3 (MLP_shad)` online neural sun-visibility + `0.90 m` Contact-AO trained on `4,096` stratified probes/frame with `3x3` spatial consensus sun-ray skipping, pure full-res `rough < 0.055` mirror reflections with 2-sample NEE on rough mirror hits and virtual-parallax + curved-surface temporal fallback, unbiased exact-`p` CV normalization, and a 3-pass diffuse / 2-pass direct SVGF + Karis TAA pipeline) on Vulkan Hardware Ray Tracing (`VK_KHR_ray_query`) achieves lower `1280x720` Reinhard-tonemapped MSE (`tm_mse`), higher `tm_ssim`, lower temporal flicker (`f2f`), and faster or lower-ray render latency across all 7 procedural/OBJ AAA scenes (`n = 28`) and unseen external `.obj/.mtl` meshes than `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`, `exp_017`), `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_EqualTime`, `Ablation_NoShadowHead`, ray-budget-matched `Null_UniformCV`, and all neural/zero null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`).

- **Headline task metrics (and directions):**
  1. `tm_mse` (lower is better) against converged `512-spp` 8-bounce unbiased Pure MC references at `1280x720` (`n = 28`).
  2. `tm_ssim` (higher is better) against converged `512-spp` 8-bounce unbiased Pure MC references at `1280x720` (`n = 28`).
  3. Frame-to-frame temporal flicker `f2f` (`mean(|HDR[f] - HDR[f-1]|)` on static camera segment, lower is better) compared against `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`), `N-BSRF_Gated_ep15`, `SingleHead_NRC_Split`, and `ReSTIR_GI`.
  4. End-to-end `total_ms` / FPS (`720p` and `1080p`), HW RT vs SW TLAS speedup (`CrytekSponza` and `InstancedColonnade1M`), neural sun-shadow ray skip fraction (`shad_skip = shad_rays_skipped / (shad_rays_skipped + shad_rays_traced)`), and neural bounce ray reduction fractions (`diff_skip`, `spec_skip`).
  5. Out-of-distribution arbitrary `.obj/.mtl` generalization (`tm_mse` and `tm_ssim` vs `256-spp` Pure MC on an unseen procedural courtyard+bridge `.obj` mesh outside all 7 presets).

- **Falsifier (results that would refute the claim):**
  1. `NBSRF3_HWRT` (`gi_mode = 7`) fails to achieve `mean tm_mse < 0.0033` AND strictly lower `mean tm_mse` than `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`), `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_EqualTime`, and ALL null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`, `Null_UniformCV`) over `TEST_SEEDS_EXP18` (`n = 28`).
  2. `NBSRF3_HWRT` fails to achieve `mean tm_ssim > 0.720` at `720p` over `TEST_SEEDS_EXP18` (`n = 28`), or fails to exceed `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`) in mean `tm_ssim`.
  3. `Head 3 (MLP_shad)` fails to save `>= 25%` of primary sun-shadow rays on sunlit scenes (`CrytekSponza`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `ObjMuseum`) while preserving `tm_mse <= Ablation_NoShadowHead + 0.0005`, OR `NBSRF3_HWRT` fails to beat `Null_UniformCV` (`gi_mode = 7, unc_mode = 3`) in `tm_mse` or `tm_ssim`.
  4. `NBSRF3_HWRT` fails to sustain `mean total_ms <= 33.3 ms` (`>= 30 FPS` at `720p`) or fails to beat `NBSRF3_SW` (`gi_mode = 7`) on large-triangle scenes (`CrytekSponza`, `InstancedColonnade1M`). *(Idle/external GPU state logged via `nvidia-smi`.)*
  5. Unseen out-of-distribution external `.obj/.mtl` check fails `tm_mse < 0.003` or `tm_ssim > 0.85` against a `256-spp` unbiased Pure MC reference.

## Frozen protocol
- **Environment & Physics:** Frozen `nlo_core::tlas_bvh` + `nlo_core::benchmarks_obj` two-level SAH TLAS/BLAS engine across all 7 AAA scene families (`CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`) with architectural basalt/slate `TEX_WET_OBSIDIAN_TILE` (`rough >= 0.085`, seam `0.38`).
- **Inputs / Oracles:** Zero offline pretraining dataset; zero scene/light oracle inputs beyond standard G-buffer hit tensors and `4,096` online stratified shadow/AO probes per frame.
- **Training objective & budget:** Online self-consistent 3-bounce suffix targets feeding symmetric 3-Head `N-BSRF 3.0` (`801,132` FP32 params: shared `5`-level `F=4` spatial grid + `4`-level `F=2` shadow/AO grid + three `48->48->48->4` heads `MLP_diff`, `MLP_spec`, `MLP_shad`) executed via `sm_86` FP16 Tensor-Core WMMA (`run_v3_head_wmma_256` & `hash_nbsrf_v3_train_head_wmma_kernel`).
- **Evaluation size & protocol:** 16-frame sweep (`dx=0.14, dz=0.06`; `SkinnedArena`/`CrytekSponza`/`BunnyTeapotGallery` animated at `0.05s/frame`) at `1280x720`, evaluating final frame against `512-spp` 8-bounce unbiased Pure MC reference (`1920x1080` throughput table also measured across all 7 families). Static temporal flicker `f2f` measured on 4 stationary camera frames (`frames 16..19`).
- **Disjoint splits:**
  - `VAL_SEEDS_EXP18 = 18000..18020` (`n = 21`, 3 per family)
  - `TEST_SEEDS_EXP18 = 19000..19027` (`n = 28`, 4 per family) — untouched until frozen evaluation.

## Controls and baselines (all run in the exact same script on `TEST_SEEDS_EXP18`)
- **Primary system & ablations:**
  1. `NBSRF3_HWRT` (`gi_mode = 7`, `use_shadow_head = True`, Vulkan `VK_KHR_ray_query` HW RT)
  2. `NBSRF3_SW` (`gi_mode = 7`, `use_shadow_head = True`, CUDA SW TLAS)
  3. `Ablation_NoShadowHead` (`gi_mode = 7`, `use_shadow_head = False`, HWRT — isolates `Head 3` shadow savings & micro-contact grounding)
- **Prior Neural & Classical Baselines:**
  4. `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`, `exp_017` champion on HWRT)
  5. `N-BSRF_Gated_ep15` (`gi_mode = 4`, `tau_unc = 0.70`, `unc_mode = 0`)
  6. `SingleHead_NRC_Split` (`gi_mode = 2`)
  7. `SingleHead_NRC_ZeroInd` (`gi_mode = 0`)
  8. `ReSTIR_GI` (`gi_mode = 3`)
  9. `PureMC_1spp` and `PureMC_EqualTime`
- **Mandatory Null Controls:**
  10. `Null_UniformCV` (`gi_mode = 7, unc_mode = 3`, uniform random ray probability matched per scene to `NBSRF3_HWRT` total bounce trace fraction)
  11. `Null_NoNRC` (`gi_mode = 7, use_nrc = False, train_steps = 0`)
  12. `Null_Untrained` (`gi_mode = 7, use_nrc = True, train_steps = 0`)
  13. `Null_BlindZero` (`gi_mode = 7, blind_zero = True`)
  14. `Null_StaticWrong` (trained on mismatched dim cyan scene, frozen, evaluated on true scene)

## Tuning budget
- Maximum **6** candidate configurations on `VAL_SEEDS_EXP18` (`18000..18020`, `640x360`, `128-spp` refs) tuning `(train_steps, train_rays, lr, ema_decay)`.
- Selection criterion: lowest validation `mean_tm_mse` subject to real-time validation latency budget (`< 12 ms` @ `360p` / `< 30 ms` @ `720p`).
- Log file: `results/exp_018_nbsrf3_neural_first/tuning_log.json`

## Reporting
- Results file with `_meta`: `results/exp_018_nbsrf3_neural_first/results.json`
- Ledger rows to update: `docs/CLAIMS.md` -> `C47..C50` (lowest evidenced level per §9/§14).
