# Pre-Registration: `exp_024_pure_neural_vs_offline_gen`

- **Experiment ID:** `exp_024_pure_neural_vs_offline_gen`
- **Date:** 2026-12-16
- **Headline Claim (1 sentence):** Replacing per-pixel Control Variate bounce rays (`657k–879k` rays/f) and hand-crafted multi-pass SVGF + Karis TAA with two neural engines — **Option 1 (`PureNeural_Online`, `gi_mode = 12`)** combining an upgraded `64`-wide demodulated self-bootstrapped `NeuralField64+` with an online leave-one-out self-supervised spatial/temporal `NeuralRecon_Online`, and **Option 3 (`OfflineGen_ZeroShot` / `OfflineGen_OnlineAdapt`, `gi_mode = 13 / 14`)** using a 3-scale CUDA/PyTorch `OfflineGen_UNet` trained offline on `120` disjoint procedural 4-frame scenes against `256-spp` MC — delivers cleaner `1280×720` HDR/tonemapped GI at lower latency (`<= 20.0 ms`, `>= 50 FPS`) using only `1/16` (`57,600`) sparse indirect probes per frame, while beating faithful `MullerNRC_SVGF_HWRT` (`gi_mode = 11`) on never-tuned unseen scene families (`BotanicalAtrium` and `NordicFoundry`).
- **Headline Task Metrics & Direction:**
  1. `tm_mse` (↓), `hdr_mse` (↓), and `tm_ssim` (↑) against converged `512-spp` 6-bounce unbiased Monte Carlo references at `1280×720` (`8`-family & `9`-family cluster-bootstrapped 95% CIs across `10,000` replicates).
  2. `total_ms` (↓, target `<= 20.0 ms`, i.e., `>= 50.0 FPS`) and `bounce_rays_per_frame` (`~57.6k` sparse probes vs `657k` in `NBSRF5` and `879k` in `MullerNRC_SVGF`).
  3. Static/temporal frame-to-frame shimmer `f2f` (↓).

- **Falsifiers (declared in advance — if any fails, report `REFUTED` cleanly):**
  1. **Option 1 (`PureNeural_Online`) Falsifier:** Fails if `PureNeural_Online` (`gi_mode = 12`, zero offline data, zero SVGF, zero TAA, zero ReSTIR spatial reuse, zero CV bounce rays) fails to match or beat `MullerNRC_SVGF_HWRT` on either `total_ms <= 20.0 ms` OR `tm_mse` paired delta across `TEST_SEEDS_EXP24`, OR fails to clear any of `Null_Untrained_PureNeural`, `Null_BlindZero_PureNeural`, `Null_NoRecon_NeuralFieldOnly`, or `Null_RawSparseNoNet`.
  2. **Option 3 Zero-Shot (`OfflineGen_ZeroShot`) Falsifier:** Fails if `OfflineGen_ZeroShot` (`gi_mode = 13`, zero online weight updates, zero SVGF, zero TAA, zero ReSTIR spatial, `1/16` sparse probes) fails to generalize zero-shot cleanly below `Null_Untrained_OfflineGen`, `Null_BlindZero_OfflineGen`, and `Null_RawSparseNoNet` on BOTH `n = 36` overall AND the never-tuned unseen subset (`BotanicalAtrium` + `NordicFoundry`, `n = 8`), OR trails `MullerNRC_SVGF_HWRT` on `tm_mse`/`tm_ssim` across `TEST_SEEDS_EXP24`.
  3. **Option 3 Adapted (`OfflineGen_OnlineAdapt`) Falsifier:** Fails if combining offline-pretrained `OfflineGen_UNet` with online `NeuralField64+` hash adaptation (`gi_mode = 14`) fails to beat BOTH `PureNeural_Online` (`gi_mode = 12`) AND `MullerNRC_SVGF_HWRT` (`gi_mode = 11`) on `tm_mse`/`tm_ssim` across `n = 36` AND the unseen 2-family subset (`BotanicalAtrium` + `NordicFoundry`).

- **Frozen Protocol:**
  - **Resolution & Hardware:** `1280×720` (`36` held-out scenes = `9` families × `4` seeds, RTX 3060 `sm_86`, Vulkan `VK_KHR_ray_query` primary + sparse probes).
  - **9 Held-Out Families (`EXP24_FAMILIES`):** `TexturedVilla`, `InstancedColonnade1M`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`, `CrytekSponza`, `BunnyTeapotGallery`, `BotanicalAtrium` (unseen in `exp_023`, zero tuning), **`NordicFoundry`** (brand-new never-tuned 9th family added in `exp_024`).
  - **Disjoint Offline Dataset (`OfflineGen`):** `120` synthetic scenes (`AaaSceneFamily::SyntheticTrainRoom`, seeds `70000..70119`, `4`-frame trajectories @ `640×360` with `256-spp` 6-bounce MC targets) + `16` disjoint offline validation scenes (`seeds 70200..70215`), zero overlap with any test scene generator or seed.
  - **Disjoint Validation Seeds (Option 1 hyperparameter selection):** `VAL_SEEDS_EXP24 = 29000..29013` (`7` original families × `2` seeds = `14` scenes; **zero tuning on `BotanicalAtrium` or `NordicFoundry`**).
  - **Frozen Test Seeds:** `TEST_SEEDS_EXP24 = 30000..30035` (`9` families × `4` seeds = `36` scenes; `16`-frame camera sweep per scene; metrics computed on final `16`th frame + static `f2f` on frames `16..18`).
  - **Tuning Budget:** Max `6` validation configs for `PureNeural_Online` logged in `tuning_log.json`; max `1` offline `OfflineGen_UNet` training schedule chosen on `70200..70215` validation loss before freezing weights into `data/offline_gen_recon.bin`.

- **Architecture & Classical-Crutch Removal:**
  - In `gi_mode = 12, 13, 14`: `use_svgf = false` (`svgf_dual.cu` never invoked), `taa_resolve_kernel` never invoked, `use_restir = false` (1-sample raw MIS + 1 sun shadow ray directly into `NeuralRecon`), ZERO Control Variate bounce rays (`1/16` jittered sparse multi-bounce path probes only = max `57,600` paths/frame @ `720p`).
  - PyTorch ↔ CUDA `neural_recon_unet.cu` parity strictly unit-tested (`max_abs_diff < 2e-3`) prior to benchmarking.

- **Baselines & Mandatory Null Controls (`run_exp024.py`):**
  - `PureNeural_Online` (`gi_mode = 12`, Option 1)
  - `OfflineGen_ZeroShot` (`gi_mode = 13`, Option 3 strict zero-shot `0`-grad)
  - `OfflineGen_OnlineAdapt` (`gi_mode = 14`, Option 3 + Option 1 hybrid)
  - `NBSRF5_NoShadowHead_HWRT` (`gi_mode = 10`, `use_shadow_head = False`, prior best)
  - `MullerNRC_SVGF_HWRT` (`gi_mode = 11`, faithful Müller-2021 `4×64` + `c=0.01` + SVGF)
  - `PureMC_1spp` & `PureMC_EqualTime`
  - Null Controls: `Null_Untrained_PureNeural`, `Null_BlindZero_PureNeural`, `Null_NoRecon_NeuralFieldOnly`, `Null_Untrained_OfflineGen`, `Null_BlindZero_OfflineGen`, `Null_RawSparseNoNet`.
