# Pre-registration: exp_020_nbsrf4_self_reliant

Written BEFORE any validation tuning or held-out test run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** `N-BSRF 4.0 Self-Reliant Neural Engine` (`gi_mode = 8`) — combining demodulated incoming `NIRC` (`mat.alb`/`mat.spec_alb` separation) with textured reflected radiance proxies, cone-prefiltered multi-res hash grids, neural `d_hit` mirror warping, signed penumbra `d_occ` + camera-frustum near-field hash + area-visibility `V_area` skipping, confidence-split Two-Level GI, and a fused cross-bilateral neural reconstruction pass — achieves **`<= 20.0 ms` (`>= 50 FPS`) @ `1280x720`** with **`>= 75%` diffuse/specular bounce skip** and **`>= 60%` sunlit shadow skip**, while achieving lower `tm_mse` (`< 0.0045`, `tm_ssim >= 0.70`) than `NBSRF3_HWRT` (`gi_mode=7`), `CV-NBSRF_TAA_HWRT` (`gi_mode=6`), `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, `ReSTIR_GI`, and `PureMC_EqualTime`, and keeping `max_hdr < 200` on all `n = 28` held-out scenes.
- **Headline task metric (and direction):** `tm_mse` (ACES tonemapped RGB MSE vs `512-spp` 8-bounce Pure MC reference, lower is better), alongside `tm_ssim` (higher is better), `total_ms` (`<= 20.0 ms` @ `720p`), `f2f_hdr` temporal flicker (lower is better), and ray skipping fractions (`diff_skip`, `spec_skip`, `shad_skip_sunlit`).
- **Falsifier (result that would refute the claim):** On held-out `TEST_SEEDS_EXP20` (`n=28`, `1280x720`), ANY of:
  1. `NBSRF4_HWRT` fails to beat `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, or `PureMC_EqualTime` on `tm_mse`;
  2. Mean `720p` `total_ms > 20.0 ms` (`< 50.0 FPS`);
  3. Mean `tm_mse > 0.0045` or `tm_ssim < 0.700`;
  4. `diff_skip < 75%` or `spec_skip < 75%` or `shad_skip_sunlit < 60%`;
  5. `Ablation_NoMirrorWarp` (`d_hit` mirror proxy disabled) beats `NBSRF4_HWRT` on specular-heavy families (`BunnyTeapotGallery`, `SkinnedArena`, `CyberHallPBR`);
  6. Any scene exhibits non-finite output or `max_hdr >= 200.0`.

## Frozen protocol
- Data / environment / constants: 7 procedural PBR + `.obj` scene families (`CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`), ACES tonemapping (`exposure = 1.0`), camera sweep `n_frames = 16` (`dx = 0.14`, `dz = 0.06`), evaluation resolution `1280x720`, reference `512-spp` 8-bounce Pure MC (`use_alias_table = True`). Dynamic animation active on `SkinnedArena`, `CrytekSponza`, `BunnyTeapotGallery`.
- Inputs / sensors / features (and which are oracles): Primary hit geometry/materials via Vulkan `VK_KHR_ray_query` (`NBSRF4_HWRT`, `NBSRF3_HWRT`, `CV-NBSRF_TAA_HWRT`) or CUDA SW TLAS (`NBSRF4_SW`, `V1/V2/V3` SW baselines); online self-supervised 3-bounce training paths + `4,096` shadow/AO probes (`seed + frame*17`). **Zero test-camera or reference MC oracle information** enters any online predictor.
- Reward / loss / objective: Demodulated Relative-L2 + aleatoric residual uncertainty for `Head 0 (MLP_diff, +L_scene)` and `Head 1 (MLP_spec, +log1p_dhit, +sigma_dhit)`, plus `(V_sun, d_occ_norm, AO_contact, V_area, sigma_shad, sigma_area)` loss for `Head 2 (MLP_shad)` updated via fused FP16 `sm_86` WMMA AdamW + EMA.
- Training budget: `train_steps`, `train_rays`, `lr`, `ema_decay`, and `tau_unc` fixed strictly on `VAL_SEEDS_EXP20` (`tuning_log.json`).
- Evaluation size and success criterion: `n = 28` held-out seeds (4 per family x 7 families), plus `1920x1080` throughput, `6 cm` thin-wall separation (`> 2.0x`), unseen OOD `.obj/.mtl` courtyard (`tm_mse < 0.020`), and Vulkan zero-copy parity.
- Seeds: `train = online per-frame seed (seed*31 + f)`; `validation = [22000..22020]` (`n=21`); `test = [23000..23027]` (`n=28`, ref MC seed `230000 + seed`); disjoint from `exp_015..exp_019`.

## Controls and baselines (run BEFORE the headline)
- Null controls: `Null_UniformCV` (matched bounce ray count, `unc_mode=3`), `Null_Untrained` (`train_steps=0`), `Null_BlindZero` (`blind_zero=True`), `Null_StaticWrong` (trained on mismatched dim cyan illumination, frozen `train_steps=0`), `Null_NoNRC` (`use_nrc=False, use_shadow_head=False, train_steps=0`).
- Structural ablations: `Ablation_NoShadowHead` (`use_shadow_head=False`), `Ablation_NoMirrorWarp` (`tau_unc = -1.0` sentinel or dedicated `no_mirror_warp` toggle / `gi_mode=8` without `d_hit` proxy).
- Baselines (same 28 scenes, same script): `NBSRF3_HWRT` (`gi_mode=7`), `CV-NBSRF_TAA_HWRT` (`gi_mode=6`), `NBSRF4_SW` (`gi_mode=8, use_hwrt=False`), `N-BSRF_Gated_ep15` (`gi_mode=4`), `SingleHead_NRC_Split` (`gi_mode=2`), `SingleHead_NRC_ZeroInd` (`gi_mode=0`), `ReSTIR_GI` (`gi_mode=3`), `PureMC_1spp`, `PureMC_EqualTime`.

## Tuning budget
- Configurations allowed on validation data: Up to 6 candidate configurations on `VAL_SEEDS_EXP20` (`640x360`, `128-spp` ref).
- Log file: `results/exp_020_nbsrf4_self_reliant/tuning_log.json`

## Reporting
- Results file with run metadata: `results/exp_020_nbsrf4_self_reliant/results.json` (use `.integrity/results_meta.py`)
- Showcases (all `720p` visually verified): `results/exp_020_nbsrf4_self_reliant/exp020_official_showcase.png` + 5 MP4/GIF comparison reels under `results/exp_020_nbsrf4_self_reliant/videos/`.
- Ledger row to update: `docs/CLAIMS.md` -> `C53..C55`
