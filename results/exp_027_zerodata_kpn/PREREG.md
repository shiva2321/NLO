# Pre-registration: exp_027_zerodata_kpn

Written BEFORE any validation tuning or test run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** `ZeroData_N2N_KPN` (`gi_mode = 17`) — coupling `N-BSRF 5.0` online FP16 WMMA dual-head NRC + Folded-vMF guiding + exact wet-floor specular bounce with a zero-offline-data online *Nonlinear Noise2Noise* Kernel-Predicting ReBLUR filter (18,376-param hash-MLP predicting strictly positive convex multipliers over tangent-plane, Karis-YCoCg, and specular hit-distance stopping invariants using 512 unbiased split targets/frame) — improves 720p photorealism (`tm_mse`, `tm_ssim`, `hdr_mse`, and Sobel edge `grad_l1`) over `ZeroData_ReBLUR_Fixed` (fixed `ctrl = 1.0`, zero KPN), `NBSRF5_NoShadowHead_HWRT` (`gi_mode = 10`), and faithful `MullerNRC_SVGF_HWRT` (`gi_mode = 11`) without offline training data or RGB hallucination.
- **Headline task metrics (and direction):**
  - `tm_mse`: ACES-simple tonemapped MSE (`x/(1+x)`) vs 512-spp 6-bounce MC reference (lower is better).
  - `tm_ssim`: Tonemapped SSIM vs 512-spp MC reference (higher is better).
  - `hdr_mse`: Unclipped linear HDR MSE vs 512-spp MC reference (lower is better).
  - `grad_l1`: Mean L1 difference of finite-difference tonemapped image gradients vs 512-spp MC reference (lower is better; penalizes over-blurring).
  - `f2f`: Mean frame-to-frame tonemapped MSE across steady-state frames `10..15` (lower is better).
  - `total_ms`: Mean steady-state `1280x720` frame time across frames `8..15` (lower is better).
- **Falsifiers (results that would refute the claim):**
  1. **Null-Control Falsifier:** `ZeroData_N2N_KPN` fails to clearly beat `Null_BlindZero_KPN`, `Null_UniformKernel`, `PureMC_1spp`, or `PureMC_EqualTime`, OR `Null_Untrained_KPN` matches or beats `ZeroData_N2N_KPN`.
  2. **Online KPN Utility Falsifier:** `ZeroData_N2N_KPN` (`unc_mode = 0`) fails to outperform `ZeroData_ReBLUR_Fixed` (`unc_mode = 1`, identical ReBLUR invariants with fixed `ctrl = 1.0`) under 10-family paired cluster bootstrap on `n = 40`.
  3. **Baseline Superiority & Speed Falsifier:** `ZeroData_N2N_KPN` fails to beat both `NBSRF5_NoShadowHead_HWRT` (`gi_mode = 10`) and `MullerNRC_SVGF_HWRT` (`gi_mode = 11`) on paired 10-family `tm_mse` and `tm_ssim` (including `Unseen3` `{BotanicalAtrium, NordicFoundry, CathedralVault}`), OR `total_ms > 28.0 ms`.
  4. **Dynamic Motion Falsifier:** On a fast dynamic-object/camera-motion stress sequence (`SkinnedArena` 24 frames), dynamic lag degrades `tm_mse` by `> 25%` vs `MullerNRC_SVGF_HWRT` or leaves visible ghosting upon image inspection.

## Frozen protocol
- **Data / environment / constants:** Zero offline weights (`.bin`), zero synthetic training datasets. Resolution `1280x720`, Vulkan Hardware RT (`VK_KHR_ray_query`) + zero-copy CUDA shading (`use_vk_hw_rt = True`), `n_frames = 16` camera sweep (`dx = 0.14, dz = 0.06`), reference rendered on frame 15 (`animate_scene(15 * 0.05)` when animated) at `512-spp`, `6` bounces (`use_alias_table = True`, `seed = 330000 + seed`). Steady-state latency & stage timings averaged over frames `8..15`. Thermal guard pauses 4s if GPU temp `>= 83C`.
- **Inputs / sensors / features (and oracles):** Strictly causal online G-Buffer (world position `g_pos_t`, normal+roughness `g_norm_r`, material ID, specular albedo, motion vectors), sparse `3x3` variance, previous history length, and 2-level spatial hash features (`20` inputs total). Independent online KPN training targets come solely from live unbiased 2-bounce split samples traced via `tlas_kpn_n2n_collect_targets_kernel` (`512` pixels/frame) on independent RNG streams (Noise2Noise; zero test-reference oracle).
- **Reward / loss / objective:** Stop-gradient relative Karis-YCoCg L2 + HDR relative L2 Noise2Noise loss across the `3x3` spatial/temporal ReBLUR kernel (`online_kpn_reblur.cu`), plus existing `N-BSRF 5.0` online FP16 WMMA loss (`hash_nbsrf_v5.cu`).
- **Training budget:** Zero offline pretraining. Online adaptation runs `train_steps` × `2,048` V5 probes + `1 × 512` N2N KPN split targets per rendered frame (starting fresh from deterministic init on each scene reset).
- **Evaluation size and success criterion:** `n = 40` held-out test instances (`10` scene families × `4` seeds, including unseen `BotanicalAtrium`, `NordicFoundry`, and `CathedralVault`), plus 24-frame fast-motion `SkinnedArena` dynamic stress test and OOD `.obj/.mtl` check (`tests/test_aaa_gi.py`).
- **Seeds:**
  - `train`: none (zero-offline-data online system)
  - `validation`: `VAL_SEEDS_EXP25` (`32000..32020`, `n = 21`, original 7 scene families `EXP15_FAMILIES`, strictly disjoint from test seeds and unseen families)
  - `test`: `TEST_SEEDS_EXP25` (`33000..33039`, `n = 40`, `EXP25_FAMILIES` 10 families × 4 seeds; frozen)

## Controls and baselines (run BEFORE/WITH the headline in `run_exp027.py`)
- **Ablation & Null controls:**
  - `ZeroData_ReBLUR_Fixed` (`gi_mode = 17, unc_mode = 1`): identical ReBLUR invariants with fixed `ctrl = 1.0` and `0` KPN prediction/training.
  - `Null_Untrained_KPN` (`gi_mode = 17, unc_mode = 2`): randomized `OnlineKPN` weights (`randomize_kpn_weights`), `0` KPN training steps.
  - `Null_UniformKernel` (`gi_mode = 17, unc_mode = 3`): ReBLUR spatial pass replaced with uniform spatial averaging (same ray budget `v5_unc_i = 0`).
  - `Null_BlindZero_KPN` (`gi_mode = 17, blind_zero = True`): neural inputs zeroed.
- **Baselines:**
  - `NBSRF5_NoShadowHead_HWRT` (`gi_mode = 10`, frozen optimal config from `exp_023`: `train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, use_shadow_head=False`)
  - `MullerNRC_SVGF_HWRT` (`gi_mode = 11`, faithful Müller 2021 `4x64` area-spread + SVGF)
  - `PureMC_1spp` (1-spp unbiased Monte Carlo)
  - `PureMC_EqualTime` (matched to `ZeroData_N2N_KPN` steady-state ms)

## Tuning budget
- **Configurations allowed on validation data:** `4` configurations on `VAL_SEEDS_EXP25` (`n = 21`) sweeping `(lr, ema_decay, train_steps, tau_unc)` (`scripts/tune_exp027.py`).
- **Log file:** `results/exp_027_zerodata_kpn/tuning_log.json`

## Reporting
- **Results files:** `results/exp_027_zerodata_kpn/results.json`, `results/exp_027_zerodata_kpn/paired_analysis.json`, and 2×2 renders in `results/exp_027_zerodata_kpn/renders/`.
- **Ledger rows to update:** `docs/CLAIMS.md` -> `C72+` (`IMPLEMENTED` / `OBSERVED` / `REFUTED` strictly matching evidence).
