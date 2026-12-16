# Pre-registration: exp_022_nbsrf5_neural_first

Written BEFORE any validation tuning or held-out test run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** `N-BSRF 5.0 Neural-First` (`gi_mode = 10`) — combining material-demodulated `da`/`sa` online training (`Head 0 MLP_diff` on `mat.alb`, `Head 1 MLP_spec` on `mat.spec_alb`), online **von Mises-Fisher Neural Path Guiding** (`MLP_guide` predicting radiance-weighted incoming flow `(mu_dir, conf)` for exact unbiased folded-vMF hemisphere mixture sampling), sun-gated cached `Head 2 (MLP_shad)` (`1x/frame` probe trace + multi-step cached WMMA updates when `has_sun`, zero cost when `!has_sun`), unclipped 2-bounce mirror-into-mirror refinement + low-roughness TAA preservation, and 3-pass `3x3` cross-bilateral SVGF — achieves **`<= 25.0 ms` (`>= 40.0 FPS`) @ `1280x720`** while beating `NBSRF3_HWRT`, `NBSRF35_HWRT`, `NBSRF4_HWRT`, `CV-NBSRF_TAA_HWRT`, `Ablation_NoGuide`, `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, `ReSTIR_GI`, and `PureMC_EqualTime` on `tm_mse` (**`<= 0.00375`, `tm_ssim >= 0.708`**), restoring **`>= 30%` sunlit shadow skip**, and keeping `max_hdr < 200` on all `n = 28` held-out scenes.
- **Headline task metric (and direction):** `tm_mse` (ACES tonemapped RGB MSE vs `512-spp` 8-bounce Pure MC reference, lower is better), alongside `tm_ssim` (higher is better), `total_ms` (`<= 25.0 ms` @ `720p`, lower is better), `f2f_hdr` temporal flicker (lower is better), and ray skipping fractions (`diff_skip`, `spec_skip`, `shad_skip_sunlit`).
- **Falsifier (result that would refute the claim):** On held-out `TEST_SEEDS_EXP22` (`n=28`, `1280x720`), ANY of:
  1. `NBSRF5_HWRT` fails to beat `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, or `PureMC_EqualTime` on `tm_mse`;
  2. Mean `720p` `total_ms > 25.0 ms` (`< 40.0 FPS`) OR slower than `NBSRF3_HWRT`;
  3. Mean `tm_mse > 0.00375` OR `tm_ssim < 0.708` OR fails to beat `NBSRF3_HWRT` & `NBSRF35_HWRT` on `tm_mse`;
  4. `Ablation_NoGuide` (`unc_mode = 5`, vMF guiding disabled) matches or beats `NBSRF5_HWRT` on aggregate `tm_mse`;
  5. `diff_skip < 55%` OR `spec_skip < 60%` OR `shad_skip_sunlit < 30%`;
  6. Any scene exhibits non-finite output or `max_hdr >= 200.0`.

## Frozen protocol
- Data / environment / constants: 7 procedural PBR + `.obj` scene families (`CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`), ACES tonemapping (`exposure = 1.0`), camera sweep `n_frames = 16` (`dx = 0.14`, `dz = 0.06`), evaluation resolution `1280x720`, reference `512-spp` 8-bounce Pure MC (`use_alias_table = True`). Dynamic animation active on `SkinnedArena`, `CrytekSponza`, `BunnyTeapotGallery`.
- Inputs / sensors / features (and which are oracles): Primary hit geometry/materials via Vulkan `VK_KHR_ray_query` (`NBSRF5_HWRT`, `NBSRF35_HWRT`, `NBSRF3_HWRT`, `NBSRF4_HWRT`, `CV-NBSRF_TAA_HWRT`) or CUDA SW TLAS (`NBSRF5_SW`, older SW baselines); online self-supervised 3-bounce training paths + sun-gated `1x/frame` `4,096` shadow/AO probes (`has_sun` only). **Zero test-camera or reference MC oracle information** enters any online predictor.
- Reward / loss / objective: Relative-L2 + aleatoric uncertainty for `Head 0 (MLP_diff, mat.alb)` and `Head 1 (MLP_spec, mat.spec_alb)`, radiance-weighted directional cosine/L2 guiding loss on `W2_guide` predicting `(g_dir, g_conf)` for exact folded-vMF bounce sampling, plus `(V_sun, AO_contact, V_area, sigma_shad)` loss for `Head 2 (MLP_shad)` updated via fused FP16 `sm_86` WMMA AdamW + EMA, denoised via 3-pass `3x3` `svgf_v4_fused_recon_kernel` (`step = 1, 3, 7`) + 2-pass `3x3` `svgf_v4_direct_recon_kernel` (`step = 1, 3`) + mirror-aware Karis-YCoCg HDR TAA.
- Training budget: `train_steps`, `train_rays`, `lr`, and `ema_decay` fixed strictly on `VAL_SEEDS_EXP22` (`tuning_log.json`).
- Evaluation size and success criterion: `n = 28` held-out seeds (4 per family x 7 families), plus `1920x1080` throughput, `6 cm` thin-wall separation (`> 2.0x`), unseen OOD `.obj/.mtl` courtyard (`tm_mse < 0.005`), Vulkan zero-copy parity, and closed-room Fire + 5 Mirrors audit.
- Seeds: `train = online per-frame seed (seed*31 + f)`; `validation = [26000..26020]` (`n=21`, ref MC seed `260000 + seed`); `test = [27000..27027]` (`n=28`, ref MC seed `270000 + seed`); disjoint from `exp_015..exp_021`.

## Controls and baselines (run BEFORE the headline)
- Null controls: `Null_UniformCV` (matched bounce ray fraction, `unc_mode = 3`), `Null_Untrained` (`train_steps = 0`), `Null_BlindZero` (`blind_zero = True`), `Null_StaticWrong` (trained on mismatched dim cyan illumination, frozen `train_steps = 0`), `Null_NoNRC` (`use_nrc = False, use_shadow_head = False, train_steps = 0`).
- Structural ablations: `Ablation_NoGuide` (`gi_mode = 10, unc_mode = 5` — disables vMF guiding while keeping `da`/`sa` demodulation & mirror fixes), `Ablation_NoShadowHead` (`gi_mode = 10, use_shadow_head = False`).
- Baselines (same 28 scenes, same script): `NBSRF35_HWRT` (`gi_mode = 9`), `NBSRF3_HWRT` (`gi_mode = 7`), `NBSRF4_HWRT` (`gi_mode = 8`), `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`), `NBSRF5_SW` (`gi_mode = 10, use_hwrt = False`), `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_1spp`, `PureMC_EqualTime`.

## Tuning budget
- Configurations allowed on validation data: Up to 6 candidate configurations on `VAL_SEEDS_EXP22` (`640x360`, `128-spp` ref).
- Log file: `results/exp_022_nbsrf5_neural_first/tuning_log.json`

## Reporting
- Results file with run metadata: `results/exp_022_nbsrf5_neural_first/results.json` (use `.integrity/results_meta.py`)
- Showcases (all `720p` visually verified): `results/exp_022_nbsrf5_neural_first/exp022_official_showcase.png` + 5 MP4/GIF comparison reels under `results/exp_022_nbsrf5_neural_first/videos/`.
- Ledger row to update: `docs/CLAIMS.md` -> `C59..C61`
