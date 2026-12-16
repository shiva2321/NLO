# Pre-registration: exp_021_nbsrf35_hybrid

Written BEFORE any validation tuning or held-out test run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** `N-BSRF 3.5 Hybrid` (`gi_mode = 9`) — pairing `N-BSRF 3.0`'s `801,132`-param L2-resident triple-head (`48->48->48->4`) FP16 WMMA neural field (with `step == 0` 1x/frame `4,096` shadow/AO probes), `3.0`'s unbiased stochastic Control-Variate GI emitter + full-res mirrors, and `N-BSRF 4.0`'s 3-pass contiguous `3x3` cross-bilateral SVGF + 2-pass `3x3` direct shadow reconstruction — achieves **`<= 25.0 ms` (`>= 40.0 FPS`) @ `1280x720`** (strictly faster than `NBSRF3_HWRT`) while preserving `N-BSRF 3.0`-tier quality (**`tm_mse <= 0.0042`, `tm_ssim >= 0.700`**), beating `NBSRF4_HWRT`, `CV-NBSRF_TAA_HWRT`, `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, `ReSTIR_GI`, and `PureMC_EqualTime`, and keeping `max_hdr < 200` on all `n = 28` held-out scenes.
- **Headline task metric (and direction):** `tm_mse` (ACES tonemapped RGB MSE vs `512-spp` 8-bounce Pure MC reference, lower is better), alongside `tm_ssim` (higher is better), `total_ms` (`<= 25.0 ms` @ `720p`, lower is better), `f2f_hdr` temporal flicker (lower is better), and ray skipping fractions (`diff_skip`, `spec_skip`, `shad_skip_sunlit`).
- **Falsifier (result that would refute the claim):** On held-out `TEST_SEEDS_EXP21` (`n=28`, `1280x720`), ANY of:
  1. `NBSRF35_HWRT` fails to beat `Null_UniformCV`, `Null_BlindZero`, `Null_Untrained`, `Null_StaticWrong`, `Null_NoNRC`, or `PureMC_EqualTime` on `tm_mse`;
  2. Mean `720p` `total_ms > 25.0 ms` (`< 40.0 FPS`) OR `NBSRF35_HWRT` fails to beat `NBSRF3_HWRT` in `total_ms`;
  3. Mean `tm_mse > 0.0042` OR `tm_ssim < 0.700` OR regresses by `> +0.0003` `tm_mse` vs `NBSRF3_HWRT`;
  4. `diff_skip < 55%` OR `spec_skip < 60%` OR `shad_skip_sunlit < 30%`;
  5. `NBSRF4_HWRT` (`gi_mode = 8`) matches or beats `NBSRF35_HWRT` on `tm_mse`;
  6. Any scene exhibits non-finite output or `max_hdr >= 200.0`.

## Frozen protocol
- Data / environment / constants: 7 procedural PBR + `.obj` scene families (`CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`), ACES tonemapping (`exposure = 1.0`), camera sweep `n_frames = 16` (`dx = 0.14`, `dz = 0.06`), evaluation resolution `1280x720`, reference `512-spp` 8-bounce Pure MC (`use_alias_table = True`). Dynamic animation active on `SkinnedArena`, `CrytekSponza`, `BunnyTeapotGallery`.
- Inputs / sensors / features (and which are oracles): Primary hit geometry/materials via Vulkan `VK_KHR_ray_query` (`NBSRF35_HWRT`, `NBSRF3_HWRT`, `NBSRF4_HWRT`, `CV-NBSRF_TAA_HWRT`) or CUDA SW TLAS (`NBSRF35_SW`, older SW baselines); online self-supervised 3-bounce training paths + `4,096` shadow/AO probes (`step == 0` 1x/frame for `gi_mode = 9`). **Zero test-camera or reference MC oracle information** enters any online predictor.
- Reward / loss / objective: Relative-L2 + aleatoric uncertainty for `Head 0 (MLP_diff)` and `Head 1 (MLP_spec)`, plus `(V_sun, AO_contact, V_area, sigma_shad)` loss for `Head 2 (MLP_shad)` updated via fused FP16 `sm_86` WMMA AdamW + EMA, denoised via 3-pass `3x3` `svgf_v4_fused_recon_kernel` (`step = 1, 3, 7`) + 2-pass `3x3` `svgf_v4_direct_recon_kernel` (`step = 1, 3`) + Karis-YCoCg HDR TAA.
- Training budget: `train_steps`, `train_rays`, `lr`, and `ema_decay` fixed strictly on `VAL_SEEDS_EXP21` (`tuning_log.json`).
- Evaluation size and success criterion: `n = 28` held-out seeds (4 per family x 7 families), plus `1920x1080` throughput, `6 cm` thin-wall separation (`> 2.0x`), unseen OOD `.obj/.mtl` courtyard (`tm_mse < 0.005`), and Vulkan zero-copy parity.
- Seeds: `train = online per-frame seed (seed*31 + f)`; `validation = [24000..24020]` (`n=21`, ref MC seed `240000 + seed`); `test = [25000..25027]` (`n=28`, ref MC seed `250000 + seed`); disjoint from `exp_015..exp_020`.

## Controls and baselines (run BEFORE the headline)
- Null controls: `Null_UniformCV` (matched bounce ray fraction, `unc_mode = 3`), `Null_Untrained` (`train_steps = 0`), `Null_BlindZero` (`blind_zero = True`), `Null_StaticWrong` (trained on mismatched dim cyan illumination, frozen `train_steps = 0`), `Null_NoNRC` (`use_nrc = False, use_shadow_head = False, train_steps = 0`).
- Structural ablation: `Ablation_NoShadowHead` (`gi_mode = 9, use_shadow_head = False`).
- Baselines (same 28 scenes, same script): `NBSRF3_HWRT` (`gi_mode = 7`), `NBSRF4_HWRT` (`gi_mode = 8`), `CV-NBSRF_TAA_HWRT` (`gi_mode = 6`), `NBSRF35_SW` (`gi_mode = 9, use_hwrt = False`), `N-BSRF_Gated_ep15` (`gi_mode = 4`), `SingleHead_NRC_Split` (`gi_mode = 2`), `SingleHead_NRC_ZeroInd` (`gi_mode = 0`), `ReSTIR_GI` (`gi_mode = 3`), `PureMC_1spp`, `PureMC_EqualTime`.

## Tuning budget
- Configurations allowed on validation data: Up to 6 candidate configurations on `VAL_SEEDS_EXP21` (`640x360`, `128-spp` ref).
- Log file: `results/exp_021_nbsrf35_hybrid/tuning_log.json`

## Reporting
- Results file with run metadata: `results/exp_021_nbsrf35_hybrid/results.json` (use `.integrity/results_meta.py`)
- Showcases (all `720p` visually verified): `results/exp_021_nbsrf35_hybrid/exp021_official_showcase.png` + 5 MP4/GIF comparison reels under `results/exp_021_nbsrf35_hybrid/videos/`.
- Ledger row to update: `docs/CLAIMS.md` -> `C56..C58`
