# Pre-Registration: `exp_031_kpcn_wmma` (Pre-Trained Convex Spatiotemporal Kernel-Predicting Tensor-Core Reconstructor)

**Date (UTC):** 2026-12-21
**Experiment ID:** `exp_031_kpcn_wmma`
**Status:** FROZEN before implementing, capturing training data, training, or evaluating `exp_031`.
**Parent Rules:** [GEMINI.md](../../GEMINI.md), [docs/CLAIMS.md](../../docs/CLAIMS.md)

## 1. Motivation & Design

Prior experiments (`exp_024–030`) established four concrete facts:
1. Pure zero-data online learning (`m17` bug-fixed ReBLUR, `exp_030`) tops out at `tm_mse = 0.00338`, `hdr_mse = 0.3452`, `tm_ssim = 0.6945`, `total_ms = 30.03 ms` (`svgf_ms = 8.34 ms`), with `-28%` diffuse darkening on `CrytekSponza` curtains (`e = 0.72`).
2. `exp_025` (`NeuralPT_WMMA`) ran its FP16 NHWC Tensor-Core U-Net in `~2.54 ms` (`CudaGraph`), **but** lost accuracy by discarding full-res direct lighting and forcing an `H/2→H/8→H/2` bottleneck to synthesize RGB.
3. `exp_026` (`NeuralPT_Res`) failed because unconstrained additive RGB residuals learned a biased green tint from synthetic scenes and crushed physical weights.
4. `exp_027` (`OnlineKPN`) failed because a tiny online MLP with noisy 1-spp N2N targets only scaled 8 analytical scalars.

**`KPCN_WMMA` (`gi_mode = 19`)** combines the exact strengths of both worlds while eliminating every prior failure mode:
- **Neural Engine #1 (Online, zero-data):** `N-BSRF 5.0` FP16 WMMA hash-MLP cache + Folded-vMF guiding + exact `do_spec_mis` ReSTIR DI + wet-floor exact bounce (same raw signal path as bug-fixed `m17`).
- **Neural Engine #2 (Pre-trained offline, FP16 WMMA Tensor-Core `CudaGraph`):** **`KPCN-WMMA`** (`~65.6K` params, `112→48→64→96→64→48→128` NHWC PixelUnshuffle recurrent U-Net with `16`-ch warped hidden state) trained end-to-end via 4-frame truncated BPTT **strictly offline on disjoint `SyntheticTrainWorld` sequences** against `256-spp` 6-bounce MC ground truth.
- **Strictly Convex, Zero-Hallucination Output (`28` pixel ch + `16` hidden ch):** Predicts ONLY normalized non-negative `softmax` spatial filter weights (`9` diff `s=1`, `9` diff `s=3`/`s=7`, `5` spec axis/diag cross) and temporal blend gates (`alpha_d`, `alpha_s`, `alpha_dir`, `beta_d7`, `beta_dir`). **Zero additive RGB residuals** — mathematically impossible to invent colors, produce a green tint, wash out neon hues, or exceed input HDR bounds. Completely replaces ReBLUR's 10-pass hand-coded denoiser + separate TAA pass.

## 2. One-Sentence Claim

`KPCN_WMMA` (`gi_mode = 19`, zero RGB hallucination, offline-trained on disjoint `SyntheticTrainWorld`) outperforms bug-fixed `ReBLUR_Fixed_MIS` (`m17`), `N-BSRF 5.0` (`m10`), and `MullerNRC_SVGF_HWRT` (`m11`) on paired `tm_mse`, `tm_ssim`, `hdr_mse`, and `720p` frame time (`<= 27.0 ms`) across `TEST_SEEDS_EXP25` (`n = 40`, `10` families × `4` seeds, including unseen `BotanicalAtrium`, `NordicFoundry`, and `CathedralVault`).

## 3. Frozen Disjoint Splits & Budgets

- **Offline Training Data (`SyntheticTrainWorld` — 100% disjoint from all 10 held-out test families):**
  - Train: `OFFLINE_TRAIN_SEEDS_EXP25` (`71000..71239`, `240` scenes × `4` frames @ `384×224`, `256-spp` 6-bounce MC GT, live online `m17` `N-BSRF` running during capture).
  - Val (model/checkpoint selection ONLY): `OFFLINE_VAL_SEEDS_EXP25` (`71300..71323`, `24` disjoint scenes × `4` frames @ `384×224`, `256-spp` MC GT).
  - Temp memmap cache stored on `D:\Neural_fluids\scratch\kpcn_cache_exp031` (or artifact scratch) and deleted after training; trained weights saved to `data/kpcn_wmma.bin`.
- **Training Loss:** `ACES-tonemapped L1 + 0.35*(1 - SSIM) + 0.15*grad_L1 + 0.10*rel_hdr_L1(eps=0.05) + 0.08*energy_mean_L1(diff)` evaluated strictly after convex filtering + exact albedo remodulation.
- **No test-set tuning:** Checkpoint selected strictly by lowest `OFFLINE_VAL_SEEDS_EXP25` validation `tm_mse`. Zero online tuning on `TEST_SEEDS_EXP25`.
- **Frozen Held-Out Test Set (1 run):** `TEST_SEEDS_EXP25` (`n = 40`, `10` families × `4` seeds @ `1280×720`, `16`-frame sweep, `512-spp` 6-bounce MC ref) + `SkinnedArena` 24-frame dynamic stress test + `10,000`-replicate 10-family paired cluster bootstrap.
- **Baselines & Null Controls (re-run in same script):**
  - `ReBLUR_Fixed_MIS` (`m17`, bug-fixed analytical ReBLUR + TAA)
  - `NBSRF5_NoShadowHead_HWRT` (`m10`, SVGF + TAA)
  - `MullerNRC_SVGF_HWRT` (`m11`, faithful Müller 2021 + SVGF)
  - `Null_Untrained_KPCN` (`m19`, fresh random weights)
  - `Null_UniformKernel_KPCN` (`m19`, uniform `1/9` spatial weights, no learned kernels)
  - `Null_BlindZero_KPCN` (`m19`, zeroed network inputs)
  - `PureMC_1spp`, `PureMC_EqualTime` (`4-spp`)

## 4. Falsifiers

1. **Falsifier 1 (Quality vs bug-fixed `m17`):** **REFUTED** if paired 10-family bootstrap `95% CI` for `KPCN_WMMA - ReBLUR_Fixed_MIS` is not strictly `< 0` on `tm_mse` OR not strictly `> 0` on `tm_ssim`.
2. **Falsifier 2 (Quality vs `m10` and `m11`):** **REFUTED** if `KPCN_WMMA` fails to beat both `NBSRF5_NoShadowHead_HWRT` (`m10`) and `MullerNRC_SVGF_HWRT` (`m11`) on paired `tm_mse` and `tm_ssim`.
3. **Falsifier 3 (Speed):** **REFUTED** if mean `720p total_ms > 27.0 ms` OR `KPCN_WMMA` is not strictly faster than `ReBLUR_Fixed_MIS` (`m17`) on paired `total_ms`.
4. **Falsifier 4 (Energy / No Hallucination):** **REFUTED** if `max_hdr >= 100` mean or if any scene exhibits color-tint blowout or worse `hdr_mse` than `m17` (`CI95` strictly `> 0`).
5. **Falsifier 5 (Null Controls):** **REFUTED** if `KPCN_WMMA` fails to beat `Null_Untrained_KPCN`, `Null_UniformKernel_KPCN`, `Null_BlindZero_KPCN`, `PureMC_EqualTime`, and `PureMC_1spp`.
