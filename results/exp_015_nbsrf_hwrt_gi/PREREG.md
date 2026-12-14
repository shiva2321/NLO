# Pre-registration: exp_015_nbsrf_hwrt_gi

Written BEFORE any validation tuning or held-out test run. Changing anything below after seeing test results requires a NEW experiment ID (`GEMINI.md` §2.2).

- **Claim (one sentence):** A zero-offline-data Dual-Head Neural Bidirectional Split-Lobe Radiance Field (`N-BSRF`: strictly view-independent diffuse head + reflection-conditioned specular head with online aleatoric residual uncertainty gating) paired with zero-copy unified Vulkan Hardware Ray Tracing (`VK_KHR_ray_query` + `VK_KHR_external_memory_win32`) achieves lower `1280x720` Reinhard-tonemapped MSE (`tm_mse`) and higher `tm_ssim` against converged `512-spp` unbiased Monte Carlo references than Single-Head Hash-NRC, Spatiotemporal ReSTIR GI, equal-time Pure MC, and matched-ray-budget random ray-dropping, while sustaining real-time speed (`<= 22 ms/frame`, `>= 45 FPS`) at `720p` across standard third-party graphics benchmarks (`CrytekSponza` `262K` tris, `Stanford Bunny + Utah Teapot` `149K` tris) and `1.01M`-tri instanced/skinned PBR scenes.
- **Headline task metrics (and directions):**
  1. `tm_mse` (lower is better) against converged `512-spp` unbiased Pure MC reference at `1280x720`.
  2. `tm_ssim` (higher is better) against converged `512-spp` unbiased Pure MC reference at `1280x720`.
  3. End-to-end `total_ms` / FPS (lower ms / higher FPS is better) at `1280x720` and `1920x1080`, plus adaptive glossy ray reduction fraction (`skipped / (skipped + traced)`).
- **Falsifier (results that would refute the claim):**
  1. `N-BSRF_Unified_HWRT` fails to achieve `mean tm_mse < 0.0045` or `mean tm_ssim > 0.72` at `720p` over `TEST_SEEDS_EXP15` (`n = 28`), OR fails to achieve lower mean `tm_mse` than `ReSTIR_GI`, `PureMC_EqualTime`, and ALL 5 null controls (`Null_NoNRC`, `Null_Untrained`, `Null_BlindZero`, `Null_StaticWrong`, `Null_RandomRayDrop`).
  2. Dual-Head `N-BSRF_FullSpec` fails to beat `SingleHead_NRC_Split` (`exp_014`) on glossy/specular scenes (`CyberHallPBR` + `BunnyTeapotGallery`) in `tm_mse` or `tm_ssim`.
  3. Learned aleatoric uncertainty gating (`N-BSRF_Unified_HWRT` / `N-BSRF_SW_TLAS`) fails to beat ray-budget-matched `Null_RandomRayDrop` in `tm_mse` on `BunnyTeapotGallery` + `CyberHallPBR` + `ObjMuseum`, or its predicted `sigma_spec` fails to positively correlate (`Pearson r > 0.10`) with actual specular residual error.
  4. `N-BSRF_Unified_HWRT` fails to beat `N-BSRF_SW_TLAS` in mean `total_ms` on large-triangle scenes (`CrytekSponza` `262K` tris and `InstancedColonnade1M` `1.01M` tris), or fails to sustain `< 22 ms/frame` (`>= 45 FPS`) mean `720p` frame time.

## Frozen protocol
- **Environment & Physics:** Two-level SAH TLAS/BLAS engine (`nlo_core::tlas_bvh` + `nlo_core::benchmarks_obj`) with procedural `256x256` RGBA8 PBR albedo/roughness/normal/metallic atlas, Rayleigh+Mie atmospheric sky, Turquin (2019) multiple-scattering GGX energy compensation, and 2-bone LBS vertex skinning + refit across 7 scene families:
  1. `CrytekSponza` (`262,267`+ faces, official `.obj`, Venetian banners + 4 atrium braziers + shadowed volumetric sun god-rays)
  2. `BunnyTeapotGallery` (`Stanford Bunny` `69,451` faces x 2 + `Utah Teapot` `6,320` faces in PBR Cornell studio)
  3. `InstancedColonnade1M` (`1,012,680` effective instanced tris, `1,536` dynamic emissive lanterns)
  4. `TexturedVilla` (2-room `6cm` partition wall, sunlit volumetric shaft + dark interior bounce)
  5. `SkinnedArena` (live 2-bone LBS animated knight + orbiting arena spotlights)
  6. `CyberHallPBR` (`360` neon tubes + mirror spheres + wet obsidian floor + brushed gold torus knot)
  7. `ObjMuseum` (`.obj/.mtl` marble/brick/oak gallery + moving track luminaire)
- **Inputs / Oracles:** Zero offline pretraining dataset; zero scene/light oracle inputs beyond standard geometric/BSDF hit buffers (`pos, wo, n, alb, rough, spec_frac`). Scene-space normalization box (`world_box`) computed once per static scene bounds (and checked for 6cm thin-wall anti-leak separation).
- **Training objective & budget:** Online self-consistent 3-bounce suffix targets with `N-BSRF` split-lobe unbiased estimators (`E[(1-r_s)G]` for matte/diffuse Head 1 and `E[r_s G]` for glossy/specular Head 2) + online residual-variance supervision (`(sigma_spec - sg(|pred-tgt|/(|tgt|+0.08)))^2`), trained live per frame via `sm_86` FP16 WMMA Tensor Cores on RTX 3060 (`2048` 3-bounce paths/step).
- **Evaluation size & protocol:** 16-frame smooth camera/animation sequence (`dx=0.14, dz=0.06` sweep; SkinnedArena animated at `0.05s/frame`) at `1280x720`, evaluating final frame against `512-spp` 8-bounce unbiased Pure MC reference (computed with identical Rayleigh+Mie sky, Turquin MS-GGX, and 4-step volumetric sun shafts). Steady-state timings averaged over frames `8..15`. Plus `1920x1080` throughput table across all 7 families.
- **Disjoint splits:**
  - `VAL_SEEDS_EXP15 = 12000..12020` (`n = 21`, 3 per family)
  - `TEST_SEEDS_EXP15 = 13000..13027` (`n = 28`, 4 per family) — touched ONCE for frozen evaluation.

## Controls and baselines (all run in the exact same script on `TEST_SEEDS_EXP15`)
- **Primary system & architecture variants:**
  1. `N-BSRF_Unified_HWRT`: Dual-Head `N-BSRF` + Uncertainty Gate + Dual SVGF + Unified Zero-Copy Vulkan `VK_KHR_ray_query` HW RT.
  2. `N-BSRF_SW_TLAS`: Exact same Dual-Head `N-BSRF` + Uncertainty Gate on CUDA SW TLAS (isolates HW RT speedup & verifies parity).
  3. `N-BSRF_FullSpec`: Dual-Head `N-BSRF` with `tau_unc = 0.0` (no adaptive ray skipping; isolates Dual-Head vs Single-Head quality).
- **Competitive Baselines:**
  4. `SingleHead_NRC_Split` (`gi_mode = 2`, `exp_014` baseline).
  5. `SingleHead_NRC_ZeroInd` (`gi_mode = 0`, Müller-style 0-ray baseline).
  6. `ReSTIR_GI` (`gi_mode = 3`, Ouyang et al. 2021-style spatiotemporal indirect resampling with Jacobian + identical ReSTIR DI + Dual SVGF).
  7. `PureMC_EqualTime` (unbiased Pure MC matched to `N-BSRF_Unified_HWRT` frame time, `>= 2 spp`) and `PureMC_1spp`.
- **Mandatory Null Controls:**
  8. `Null_NoNRC` (`use_nrc = False`, `train_steps = 0`)
  9. `Null_Untrained` (`use_nrc = True`, `train_steps = 0`)
  10. `Null_BlindZero` (`blind_zero = True`)
  11. `Null_StaticWrong` (trained on mismatched dim/cyan-tinted lighting, then frozen and applied to true scene)
  12. `Null_RandomRayDrop` (`unc_mode = 2`, drops glossy rays randomly at the exact same mean drop fraction measured by `N-BSRF_Unified_HWRT`!)

## Tuning budget
- Maximum **8** candidate configurations on `VAL_SEEDS_EXP15` (`12000..12020`, `640x360`, `128-spp` refs) tuning `(train_steps, train_rays, lr, ema_decay, tau_unc)`.
- Log file: `results/exp_015_nbsrf_hwrt_gi/tuning_log.json`

## Reporting
- Results file with `_meta`: `results/exp_015_nbsrf_hwrt_gi/results.json`
- Ledger rows to update: `docs/CLAIMS.md` -> `C38..C40` (`IMPLEMENTED`, `OBSERVED`, `REFUTED` per §9/§14).
