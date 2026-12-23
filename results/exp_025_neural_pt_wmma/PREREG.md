# Pre-Registration: `exp_025_neural_pt_wmma` (FP16 WMMA Tensor-Core Recurrent Neural Path Reconstruction + Hybrid Hardware Specular/Sparse-Bounce Caching)

**Status:** FROZEN BEFORE DATA COLLECTION, TUNING, OR EVALUATION (`2026-12-17`)  
**Parent Rules:** [GEMINI.md](../../GEMINI.md), [docs/CLAIMS.md](../../docs/CLAIMS.md)

## 1. Hypothesis & Claims Under Test
In `exp_024_pure_neural_vs_offline_gen`, removing SVGF, TAA, ReSTIR spatial reuse, and per-pixel CV bounce rays exposed three structural bottlenecks: (1) FP32 NCHW `OfflineGenUNet` (`22.9 ms`) and spilled `nf_train_step_kernel` (`4.2 KB` spill) missed `<= 20.0 ms`; (2) `PureNeural_Online` (`0.00787`) had `4×4` probe sparkles & glossy HDR spikes (`hdr_mse = 67.25`); and (3) `OfflineGen_ZeroShot` (`0.00894`) had `4×4` probe blotches and `OfflineGen_OnlineAdapt` (`0.15934`) blew out when feeding dense `NeuralField64+` irradiance into a sparse-trained `expm1` network.

We pre-register **`NeuralPT_WMMA` (`gi_mode = 15`)**, pairing:
1. **Zero hand-crafted SVGF passes & zero hand-crafted Karis TAA passes** (`0` SVGF, `0` TAA, `0` ReSTIR spatial reuse).
2. **Spill-eliminated `NeuralField64+`** (`672,390` params, FP16 WMMA) trained online on `1/8` jittered `4`-bounce sparse diffuse probes + **1-spp HWRT adaptive specular/mirror rays** (`rough < 0.30`, `~1/2` checkerboard + full-res smooth mirrors -> `< 2.5 ms`).
3. **`NeuralReconWMMA` (`~160k–220k` params, FP16 NHWC Tensor Cores via `sm_86` `wmma`):** PixelUnshuffle (`2×2` -> `640×360`), `1×1` WMMA pointwise + `3×3` NHWC depthwise multi-scale U-Net with an **8-channel warped recurrent temporal hidden state** and **bounded log-domain residual prediction** around `(direct + NeuralField64+ + specular/probe)`, trained strictly offline via 4-frame truncated BPTT on **`SyntheticTrainWorld`** (disjoint 4-archetype procedural scenes with real online `NeuralField64+` warmup during capture).

- **Claim 1 (Headline Quality & Generalization vs SVGF Baselines):** Across `TEST_SEEDS_EXP25` (`40` held-out `1280×720` scenes = `10` families × `4` seeds including unseen `BotanicalAtrium`, `NordicFoundry`, and brand-new never-tuned 10th family **`CathedralVault`**), `NeuralPT_WMMA` (`gi_mode = 15`) achieves lower or equal paired `tm_mse`, lower bounded `hdr_mse`, and higher `tm_ssim` than `NBSRF5_NoShadowHead_HWRT` (`gi_mode = 10`) and `MullerNRC_SVGF_HWRT` (`gi_mode = 11`), including on the 3-family unseen subset (`n = 12`).
- **Claim 2 (Throughput):** Mean `720p` steady frame time `<= 22.0 ms` (`>= 45.5 FPS`), faster than both `NBSRF5_NoShadowHead_HWRT` and `MullerNRC_SVGF_HWRT`, with Tensor-Core `NeuralReconWMMA` forward `<= 5.0 ms`.
- **Claim 3 (Null Controls & Component Ablations):** `NeuralPT_WMMA` strictly beats `Null_BlindZero_WMMA`, `Null_Untrained_WMMA`, `Null_NoOnlineNF_WMMA` (ablation without online `NeuralField64+`), `Null_NoSpecRay_WMMA` (ablation without adaptive specular ray), `PureMC_1spp`, and `PureMC_EqualTime`, with bounded `max_hdr < 200` on every scene (no `m14`/`m12` blowout).

## 2. Falsifiers
- **Falsifier 1 (Quality vs SVGF):** Claim 1 fails if `NeuralPT_WMMA` (`gi_mode = 15`) loses on paired `tm_mse` (`95%` 10-family cluster bootstrap CI > 0) or `tm_ssim` vs `NBSRF5_NoShadowHead_HWRT` or `MullerNRC_SVGF_HWRT`, or fails to improve on the unseen 3-family subset (`BotanicalAtrium + NordicFoundry + CathedralVault`).
- **Falsifier 2 (Speed):** Claim 2 fails if mean `720p` steady `total_ms > 22.0 ms` or `NeuralPT_WMMA` fails to run faster than `NBSRF5_NoShadowHead_HWRT`.
- **Falsifier 3 (Controls/Blowout):** Claim 3 fails if any null control/ablation matches `NeuralPT_WMMA` within CI or if any scene exceeds `max_hdr >= 200` / diverges.

## 3. Frozen Disjoint Splits & Budgets
- **Offline Dataset (`NeuralReconWMMA`):** `AaaSceneFamily::SyntheticTrainWorld`, `OFFLINE_TRAIN_SEEDS_EXP25 = 71000..71239` (`240` scenes × `6` frames = `1,440` train frames @ `640×360` against `256-spp` 6-bounce MC); `OFFLINE_VAL_SEEDS_EXP25 = 71300..71323` (`24` disjoint validation scenes × `6` frames = `144` frames, `>= 20` seeds for `.integrity` compliance).
- **Online Validation Tuning:** `VAL_SEEDS_EXP25 = 32000..32020` (`21` seeds across the `7` original families × `3` seeds; zero tuning on `BotanicalAtrium`, `NordicFoundry`, or `CathedralVault`; `>= 20` seeds). Max `6` online hyperparameter configs logged to `tuning_log.json`.
- **Frozen Held-Out Test Set:** `TEST_SEEDS_EXP25 = 33000..33039` (`40` disjoint scenes = `10` families × `4` seeds @ `1280×720`, `16`-frame sweep, vs `512-spp` 6-bounce MC ref), `10,000`-replicate 10-family paired cluster bootstrap (`results.json`, `paired_analysis.json`).
