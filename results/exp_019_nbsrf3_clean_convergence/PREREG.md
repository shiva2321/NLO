# Pre-registration: exp_019_nbsrf3_clean_convergence

Written BEFORE any validation tuning or held-out test run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** With continuous temporal sun visibility scaling, `256^3` stochastic shadow grid (`Head 2`), unbiased `inv_sp` tail bootstrap, bounded non-negative SVGF specular edge-stopping (`sigma_l >= 0.04`, firefly gate), and pixel-indexed GI RNG, `N-BSRF 3.0 Neural-First` (`gi_mode = 7`, Vulkan HW RT) achieves lower tonemapped MSE against `512-spp` 8-bounce Pure MC than `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`), `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, and equal-time Pure MC on held-out `1280x720` scenes (`n=28`), without negative-luma SVGF blowups (`max_hdr < 200`) or binary shadow polka-dots (`|sh1 - sh0|` tonemapped MAE `< 0.015`).
- **Headline task metric (and direction):** `tm_mse` (ACES tonemapped RGB MSE vs `512-spp` 8-bounce Pure MC reference, lower is better), backed by `tm_ssim` (higher is better), `f2f_hdr` temporal flicker (lower is better), `total_ms` wall time, and ray reduction (`shad_skip`, `diff_skip`, `spec_skip`).
- **Falsifier (result that would refute the claim):** On held-out `TEST_SEEDS_EXP19` (`n=28`, `1280x720`), `NBSRF3_HWRT` fails to beat `Null_UniformCV`, `Null_Untrained`, `Null_BlindZero`, or `PureMC_EqualTime` on `tm_mse`, or exhibits a positive `tm_mse` CI gap against `CV-NBSRF_TAA_HWRT` / `Ablation_NoShadowHead > 0.003`, or produces non-finite / `> 200` HDR SVGF explosions.

## Frozen protocol
- Data / environment / constants: 7 procedural PBR + `.obj` scene families (`CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`), ACES tonemapping (`exposure = 1.0`), camera sweep `n_frames = 16` (`dx = 0.14`, `dz = 0.06`), evaluation resolution `1280x720`, reference `512-spp` 8-bounce Pure MC (`use_alias_table = True`). Dynamic skeletal/object animation enabled for `SkinnedArena`, `CrytekSponza`, `BunnyTeapotGallery`.
- Inputs / sensors / features (and which are oracles): Primary hit geometry/materials via Vulkan `VK_KHR_ray_query` (`NBSRF3_HWRT`, `CV-NBSRF_TAA_HWRT`) or CUDA SW TLAS (`NBSRF3_SW`, `V2/V1` SW baselines); online self-supervised 3-bounce training paths + `4,096` shadow/AO probes (`seed + frame*17`). **Zero test-camera or reference MC oracle information** enters any online predictor.
- Reward / loss / objective: Relative-L2 radiance loss + aleatoric residual uncertainty loss for `Head 0 (MLP_diff)` and `Head 1 (MLP_spec)`, plus visibility/AO L2 + uncertainty loss for `Head 2 (MLP_shad)` updated via fused FP16 `sm_86` WMMA AdamW + EMA.
- Training budget: Per-frame `train_steps` and `train_rays` fixed solely from validation tuning log (`VAL_SEEDS_EXP19`).
- Evaluation size and success criterion (absolute, not relative to a baseline failing): `n = 28` held-out seeds (4 per family x 7 families); `NBSRF3_HWRT` mean `tm_mse < 0.030`, `tm_ssim > 0.72`, `shad_skip > 25%` (`> 35%` sunlit), `diff_skip > 45%`, `max_hdr < 200` on all 28 scenes, plus `1920x1080` throughput, `6cm` thin-wall separation (`contrast_ratio > 2.0`), OOD `.obj/.mtl` generalization (`tm_mse < 0.025`), and Vulkan-CUDA zero-copy parity (`max_diff == 0`).
- Seeds: `train = online per-frame seed (seed*31 + f)`; `validation = [20000..20020]` (`n=21`); `test = [21000..21027]` (`n=28`, test ref MC seed `210000 + seed`); disjoint across splits and disjoint from `exp_015..exp_018`.

## Controls and baselines (run BEFORE the headline)
- Null controls:
  - `Null_UniformCV`: `N-BSRF 3.0` with `unc_mode=3` uniform random CV trace probability matching each scene's adaptive bounce trace fraction.
  - `Null_Untrained`: `N-BSRF 3.0` (`train_steps=0`).
  - `Null_BlindZero`: `N-BSRF 3.0` with `blind_zero=True` (hash/geometry inputs zeroed).
  - `Null_StaticWrong`: weights trained on mismatched dim cyan illumination, frozen (`train_steps=0`) at evaluation.
  - `Null_NoNRC`: `use_nrc=False`, `use_shadow_head=False`, `train_steps=0`.
- Baselines (same 28 scenes, same script): `Ablation_NoShadowHead` (`gi_mode=7, use_shadow_head=False`), `CV-NBSRF_TAA_HWRT` (`gi_mode=6`), `NBSRF3_SW` (`gi_mode=7, use_hwrt=False`), `NBSRF_Adp_SW` (`gi_mode=4`), `SplitLobe_SW` (`gi_mode=2`), `ZeroInd_SW` (`gi_mode=0`), `ReSTIR_GI_SW` (`gi_mode=3`), `PureMC_1spp`, `PureMC_EqualTime`.

## Tuning budget
- Configurations allowed on validation data: Up to 4 candidate configurations (`train_steps in {2, 3, 4}`, `train_rays=2048`, `lr`, `ema_decay`) on `VAL_SEEDS_EXP19` (`640x360`, `128-spp` ref).
- Log file: `results/exp_019_nbsrf3_clean_convergence/tuning_log.json`

## Reporting
- Results file with run metadata: `results/exp_019_nbsrf3_clean_convergence/results.json` (via `.integrity/results_meta.py`)
- Visual showcases (all `720p` inspected via `read_file`): `results/exp_019_nbsrf3_clean_convergence/exp019_official_showcase.png` and 5 MP4/GIF comparison reels under `results/exp_019_nbsrf3_clean_convergence/videos/`.
- Ledger row to update: `docs/CLAIMS.md` -> `C50..C52`
