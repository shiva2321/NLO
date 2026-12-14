# Pre-registration: exp_016_nbsrf_shadow_gi

Written BEFORE any validation tuning (`VAL_SEEDS_EXP16`) or held-out test run (`TEST_SEEDS_EXP16`). Changing anything below after seeing test results requires a NEW experiment ID (`GEMINI.md` §2.2).

- **Claim (one sentence):** A zero-offline-data Dual-Head Control-Variate Neural Bidirectional Split-Lobe Radiance Field (`CV-NBSRF`, `gi_mode = 6`, symmetric `334,280`-param Dual-Head `N-BSRF` predicting `(L_diff, sigma_diff)` and `(L_spec, sigma_spec)` for zero-bias control-variate ray allocation `L_hat + (L_ray - L_hat) / p` refined by depth-Laplacian + corner-fold crevice detection) paired with dedicated 1-spp soft-disk sun shadow rays, a 2-pass PCSS blocker-penumbra bilateral filter, and isolated volumetric shafts on zero-copy unified Vulkan Hardware Ray Tracing (`VK_KHR_ray_query`) achieves lower `1280x720` Reinhard-tonemapped MSE (`tm_mse`) and higher `tm_ssim` against converged `512-spp` unbiased Monte Carlo references than `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_EqualTime`, equal-ray-budget `Null_UniformCV` (`gi_mode = 6, unc_mode = 3`), and all neural/zero null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`), while generalizing cleanly to unseen external `.obj/.mtl` scenes outside all 7 presets.

- **Headline task metrics (and directions):**
  1. `tm_mse` (lower is better) against converged `512-spp` 8-bounce unbiased Pure MC references at `1280x720` (`n = 28`).
  2. `tm_ssim` (higher is better) against converged `512-spp` 8-bounce unbiased Pure MC references at `1280x720` (`n = 28`).
  3. End-to-end `total_ms` / FPS (`720p` and `1080p`), HW RT vs SW TLAS speedup (`CrytekSponza` `262K` tris and `InstancedColonnade1M` `1.01M` tris), and adaptive diffuse + glossy bounce ray reduction fraction (`skipped / (skipped + traced)`).
  4. Out-of-distribution arbitrary `.obj/.mtl` generalization (`tm_mse` and `tm_ssim` vs `256-spp` Pure MC on an unseen procedural courtyard+bridge `.obj` mesh outside all 7 presets).

- **Falsifier (results that would refute the claim):**
  1. `CV-NBSRF_HWRT` (`gi_mode = 6`) fails to achieve `mean tm_mse < 0.0055` or `mean tm_ssim > 0.65` at `720p` over `TEST_SEEDS_EXP16` (`n = 28`), OR fails to achieve lower mean `tm_mse` than `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_EqualTime`, and ALL 5 null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`, `Null_UniformCV`).
  2. Uncertainty + crevice CV allocation (`CV-NBSRF_HWRT` / `CV-NBSRF_SW`) fails to beat ray-budget-matched `Null_UniformCV` (`gi_mode = 6, unc_mode = 3`, uniform drop probability matched to observed CV trace fraction) in mean `tm_mse` or `tm_ssim` over `TEST_SEEDS_EXP16`, or `sigma_spec` fails to positively correlate (`Pearson r > 0.10`) with held-out glossy pixel error against `512-spp` references.
  3. `CV-NBSRF_HWRT` fails to beat `CV-NBSRF_SW` in mean `total_ms` on large-triangle scenes (`CrytekSponza` and `InstancedColonnade1M`), OR fails to sustain interactive real-time performance (`mean total_ms <= 33.3 ms`, `>= 30 FPS` at `720p`). *(Concurrent host GPU load observed via `nvidia-smi` will be logged explicitly without altering/killing external processes.)*
  4. Unseen out-of-distribution external `.obj/.mtl` check fails `tm_mse < 0.005` or `tm_ssim > 0.85` against a `256-spp` unbiased Pure MC reference.

## Frozen protocol
- **Environment & Physics:** Two-level SAH TLAS/BLAS engine (`nlo_core::tlas_bvh` + `nlo_core::benchmarks_obj`) with physically calibrated PBR albedos (`0.52–0.64`), crisp solar disk (`sun_cos_half = 0.9985`), Rayleigh+Mie atmospheric sky, Turquin (2019) multiple-scattering GGX energy compensation, and 2-bone LBS skinning + refit across 7 scene families:
  1. `CrytekSponza` (`262,314`+ tris, courtyard sun elevation `1.06 rad`, `4` upper arch sconces, volumetric shafts)
  2. `BunnyTeapotGallery` (`Stanford Bunny` `69,451` faces x 2 + `Utah Teapot` `6,320` faces, off-axis directional key + cool rim)
  3. `InstancedColonnade1M` (`1,012,680` effective instanced tris, `1,536` dynamic emissive lanterns)
  4. `TexturedVilla` (`6cm` interior partition wall, fluted colonnade, wet obsidian inlay, sunlit skylight)
  5. `SkinnedArena` (live 2-bone LBS animated knight + asymmetric key/rim spotlights)
  6. `CyberHallPBR` (`360` neon tris + mirrors + wet obsidian floor + brushed gold torus knot)
  7. `ObjMuseum` (`.obj/.mtl` marble/brick/oak gallery + moving off-axis track luminaire)
- **Inputs / Oracles:** Zero offline pretraining dataset; zero scene/light oracle inputs beyond standard hit G-buffer tensors (`pos, wo, n, alb, spec_alb, rough, spec_frac`).
- **Training objective & budget:** Online self-consistent 3-bounce suffix targets feeding symmetric Dual-Head `N-BSRF` (`334,280` FP32 params: shared 5-level hash grid + `MLP_diff` `32->32->32->4` + `MLP_spec` `32->32->32->4`) supervising BOTH `(L_diff, sigma_diff)` (`r_s < 0.75`) and `(L_spec, sigma_spec)` (`r_s > 0.25`) live on `sm_86` FP16 WMMA Tensor Cores.
- **Evaluation size & protocol:** 16-frame camera/animation sweep (`dx=0.14, dz=0.06` sweep; SkinnedArena/CrytekSponza/BunnyTeapotGallery animated at `0.05s/frame`) at `1280x720`, evaluating final frame against `512-spp` 8-bounce unbiased Pure MC reference (`1920x1080` throughput table also measured across all 7 families). Steady-state timings averaged over frames `8..15`.
- **Disjoint splits:**
  - `VAL_SEEDS_EXP16 = 14000..14020` (`n = 21`, 3 per family)
  - `TEST_SEEDS_EXP16 = 15000..15027` (`n = 28`, 4 per family) — touched ONCE for frozen evaluation.

## Controls and baselines (all run in the exact same script on `TEST_SEEDS_EXP16`)
- **Primary system & architecture variants:**
  1. `CV-NBSRF_HWRT`: Dual-Head `CV-NBSRF` + Decoupled Soft-Sun PCSS Shadows + Isolated Volumetrics (`gi_mode = 6`, `unc_mode = 0`) on Zero-Copy Vulkan `VK_KHR_ray_query` HW RT.
  2. `CV-NBSRF_SW`: Identical `gi_mode = 6` on CUDA SW TLAS (isolates HW RT speedup & parity).
  3. `N-BSRF_Gated_ep15`: Previous `exp_015` method (`gi_mode = 4`, `tau_unc = 0.70`, no decoupled PCSS shadows / diffuse CV).
- **Competitive Baselines:**
  4. `SingleHead_NRC_Split` (`gi_mode = 2`)
  5. `SingleHead_NRC_ZeroInd` (`gi_mode = 0`, 0-ray baseline)
  6. `ReSTIR_GI` (`gi_mode = 3`)
  7. `PureMC_1spp` and `PureMC_EqualTime`
- **Mandatory Null Controls:**
  8. `Null_UniformCV` (`gi_mode = 6, unc_mode = 3`, uniform random CV ray allocation at the EXACT total bounce ray trace probability measured per scene from `CV-NBSRF_HWRT`)
  9. `Null_NoNRC` (`use_nrc = False`, `train_steps = 0`)
  10. `Null_Untrained` (`use_nrc = True`, `train_steps = 0`)
  11. `Null_BlindZero` (`blind_zero = True`)
  12. `Null_StaticWrong` (trained on mismatched dim/cyan lighting, frozen, applied to true scene)

## Tuning budget
- Maximum **8** candidate configurations on `VAL_SEEDS_EXP16` (`14000..14020`, `640x360`, `128-spp` refs) tuning `(train_steps, train_rays, lr, ema_decay)` for `CV-NBSRF` (`gi_mode = 6`).
- Log file: `results/exp_016_nbsrf_shadow_gi/tuning_log.json`

## Reporting
- Results file with `_meta`: `results/exp_016_nbsrf_shadow_gi/results.json`
- Ledger rows to update: `docs/CLAIMS.md` -> `C41..C43` (`IMPLEMENTED`, `OBSERVED`, `REFUTED` per §9/§14).
