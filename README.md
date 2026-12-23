# Neural Light Optimizer (Online N-BSRF + Unified Vulkan HW RT)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

An online-trained (zero offline dataset) real-time Global Illumination & Radiative Transfer engine implemented from scratch in Rust, `sm_86` CUDA PTX/CUBIN kernels, and Vulkan SPIR-V (`VK_KHR_ray_query`), paired with a pre-registered falsifier ledger ([docs/CLAIMS.md](docs/CLAIMS.md)).

- **Full Technical Paper (Markdown):** [docs/PAPER_NBSRF.md](docs/PAPER_NBSRF.md)
- **LaTeX Preprint Source:** [docs/paper/nbsrf_gi.tex](docs/paper/nbsrf_gi.tex)
- **Claim Ledger & Refuted Hypotheses:** [docs/CLAIMS.md](docs/CLAIMS.md)
- **Zero-SVGF/TAA FP16 Tensor-Core Recurrent `NeuralPT_WMMA` (`exp_025`, `n = 40` across `10` families incl. never-tuned `CathedralVault`):** [PREREG.md](results/exp_025_neural_pt_wmma/PREREG.md) — Couples online `NeuralField64+` + adaptive 1-spp specular/mirror + `1/16` diffuse probe HWRT (`269.4k` bounce rays/f, `0` SVGF/Karis TAA/ReSTIR passes) with a `61,728`-param FP16 NHWC Tensor-Core `CudaGraph` recurrent `NeuralReconWMMA` (`4.06 ms` isolated U-Net @ `720p`) trained via 4-frame BPTT solely on `240+24` disjoint `SyntheticTrainWorld` sequences: reaches `tm_mse = 0.00596` (`-33%` vs `exp_024` `OfflineGen_ZeroShot`), bounded `hdr_mse = 0.3233`, `tm_ssim = 0.6038`, `25.22 ms` (`39.7 FPS` w/ D2H readback — `-7.83 ms` faster than `MullerNRC_SVGF` and `-1.01 ms` vs `NBSRF5_NoShad`), cuts `tm_mse` `-84.30%` vs `PureMC_EqualTime`, clears all 5 null controls (`40/40`), and misses SVGF-parity/`<= 22.0 ms` PREREG targets (`C70: REFUTED`).
- **Zero-Crutch Pure-Neural Exploration (`exp_024`, `n = 36` across `9` families incl. never-tuned `NordicFoundry`):** [PREREG.md](results/exp_024_pure_neural_vs_offline_gen/PREREG.md) — Strips SVGF, TAA, ReSTIR spatial reuse, and per-pixel CV rays down to `1/16` jittered probes (`55,062` GI rays/f, `16×` fewer than Müller NRC) across **Option 1 (`PureNeural_Online`, `gi_mode = 12`):** `tm_mse = 0.00787`, `33.44 ms` (`4.26×` better than `PureMC_EqualTime`, clears all 4 nulls), **Option 3 (`OfflineGen_ZeroShot`, `gi_mode = 13`):** `tm_mse = 0.00894`, `hdr_mse = 0.4461`, `30.73 ms` (`-3.52 ms` faster than Müller NRC), and **Option 3+ (`OfflineGen_OnlineAdapt`, `gi_mode = 14`):** `tm_mse = 0.15934` (`C67: REFUTED` input blowout). Classical SVGF+CV baselines remain `~2×` sharper (`NBSRF5_NoShad 0.00385`, `MullerNRC_SVGF 0.00406`).
- **Prior Consolidation Audit (`exp_023`, `n = 32` @ `720p`):** [PREREG.md](results/exp_023_consolidation_audit/PREREG.md) — Drops `Head 2` by default (`use_shadow_head = false`: `24.76 ms` / `40.4 FPS`, `tm_mse = 0.00377`, `tm_ssim = 0.7060`), benchmarks a faithful Müller et al. (2021) `4×64` Area-Spread NRC + SVGF baseline (`gi_mode = 11`: `31.91 ms`, `tm_mse = 0.00400`, `tm_ssim = 0.7112`), and evaluates a never-tuned 8th held-out family (`BotanicalAtrium`) with 8-family paired cluster bootstrap.
- **Engine (`exp_022`, N-BSRF 5.0, `gi_mode = 10`):** [PREREG.md](results/exp_022_nbsrf5_neural_first/PREREG.md) — `tm_ssim = 0.7096`, `f2f = 0.0325`, `25.35 ms` (`39.5 FPS`) @ `720p`. Paired audit (`analyze_exp022_paired.py`) finds `tm_mse` (`0.00394`) is statistically tied with `NBSRF3_HWRT` (`0.00393`, `-3.68 ms` faster) while `Ablation_NoShadowHead` outperforms `Head 2` on both MSE (`0.00390`) and frame time (`24.62 ms`).
- **Pareto Hybrid Baseline (`exp_021`, N-BSRF 3.5 Hybrid, `gi_mode = 9`):** [PREREG.md](results/exp_021_nbsrf35_hybrid/PREREG.md) (`tm_mse = 0.00383`, `26.76 ms` / `37.4 FPS` @ `720p`, `C57`/`C58`)
- **Prior Baseline (`exp_019`, N-BSRF 3.0, `gi_mode = 7`):** [PREREG.md](results/exp_019_nbsrf3_clean_convergence/PREREG.md) (`29.02 ms`, `C50`–`C52`)
- **High-Throughput Zero-CV Variant (`exp_020`, N-BSRF 4.0, `gi_mode = 8`):** [PREREG.md](results/exp_020_nbsrf4_self_reliant/PREREG.md) (`23.12 ms` / `43.2 FPS` in `exp_022`, `C55: REFUTED` on MSE/skip targets)

---

## Visual Showcases (`1280×720` — `N-BSRF 3.0 Neural-First`, `gi_mode = 7`, `exp_019`)

![Official 7-Family 720p N-BSRF 3.0 Showcase](results/exp_019_nbsrf3_clean_convergence/exp019_official_showcase.png)
*7-family `1280×720` comparison against converged `512-spp` 8-bounce unbiased Monte Carlo references (`exp_019_nbsrf3_clean_convergence`): Crytek Sponza (`262,314` tris), Stanford Bunny + Utah Teapot (`145,342` tris), `InstancedColonnade1M` (`1,012,680` effective tris), `TexturedVilla` (`6 cm` partition), 2-bone LBS `SkinnedArena`, `CyberHallPBR` (`360` neon tubes), and `ObjMuseum`.*

![720p N-BSRF 3.0 Showcase Reels](results/exp_019_nbsrf3_clean_convergence/videos/exp019_contact_sheet.png)
*Frames sampled from 5 generated `1280×720` showcase reels (`scripts/make_exp019_showcases.py`), comparing `Pure MC 1-spp`, `CV-NBSRF + TAA (m6)`, and `Single-Head Split (m2)` against `N-BSRF 3.0 Clean Convergence + Head 3 Shad + HWRT` (`exp019_contact_sheet.png`).*

---

## Core Architecture (Latest: N-BSRF 5.0, `gi_mode = 10`)

N-BSRF acts as a fast online neural radiance cache + path-guiding estimator backed by hardware ray tracing, control-variate (CV) Monte Carlo correction, and SVGF/TAA denoising:

1. **801,328-Parameter L2-Resident Neural Field (`hash_nbsrf_v5.cu`, ~3.06 MB):**
   - **Shared 5-Level Normal-Biased Spatial Hash Grid** (`16³..384³`, `T = 32,768`, `F = 4`) maintaining `4.82×` separation across `6 cm` interior partitions (`TexturedVilla`), paired with a sun-gated 4-level shadow grid (`16,384 × 2`).
   - **Material-Demodulated Diffuse & Specular Heads:** Two `48→48→48→4` FP16 Tensor-Core WMMA heads trained online (`4 × 2,048` 3-bounce paths/frame) strictly on diffuse albedo `mat.alb` (`Head 0`) and specular reflectance `mat.spec_alb` (`Head 1`), plus a linear **Folded-vMF Path Guiding** probe (`W2_guide[4×48]`) on `Head 0` with zero backprop interference into radiance weights (`wf_g <= 1.82`).
   - **Sun-Gated Shadow Head (`Head 2`) Dropped by Default (`use_shadow_head = false`):** Disabled by default (`AaaGiConfig::default()`) after `exp_022` and `exp_023` paired ablations proved `VK_KHR_ray_query` primary shadow rays are both faster and lower-MSE (`24.76 vs 25.74 ms`, `-3.82%` time; `0.00377 vs 0.00382 tm_mse`, `-1.33%` MSE) than maintaining `Head 2`'s 4,096 probes + 4D hash/WMMA pass (still selectable via `use_shadow_head = true`).
2. **2-Bounce Mirror Tracing, Contiguous 3×3 SVGF & Karis TAA (`tlas_trace.cu`, `svgf_dual.cu`):**
   - Full-resolution mirror tracing (`sf > 0.25 && rough < 0.055`) includes a secondary mirror-into-mirror bounce and unclipped `80.0` mirror HDR cap, denoised via 3-pass `3×3` cross-bilateral GI SVGF, 2-pass `3×3` direct shadow reconstruction, and mirror-aware Karis-YCoCg TAA (`alpha >= 0.34` on mirrors).
3. **Custom `.obj`/`.mtl` Loader & Zero-Copy Vulkan HW RT (`nlo_core`, `nlo_vk`):**
   - Persistent `VkCudaHybridGiEngine::reload_scene` supports arbitrary `TlasScene::from_obj_file` / `from_obj_str` meshes (`set_env_sun`) over a `VK_KHR_external_memory_win32` + `cuImportExternalMemory` bridge.

---

## Headline Empirical Results (`exp_019_nbsrf3_clean_convergence`, `n = 28` @ `720p` vs `512-spp` Ref)

| Method | `tm_mse` (↓) ± 95% CI | `tm_ssim` (↑) ± 95% CI | Static `f2f` (↓) | `720p` Frame Time (`ms`) | Notes |
|---|---|---|---|---|---|
| **NBSRF3_HWRT (Ours, `gi_mode=7`)** | **`0.00401 ± 0.00190`** | `0.7048 ± 0.0609` | `0.0350 ± 0.0185` | `29.70` (`33.7 FPS`) | Real-time `720p`; `max_hdr <= 54.63`; `34.2%` sunlit `shad_skip` |
| `NBSRF3_SW` (CUDA SW TLAS) | **`0.00401 ± 0.00190`** | `0.7049 ± 0.0608` | — | `33.77` (`29.6 FPS`) | Exact quality parity; `1080p` HW `1.82×` Sponza, `1.23×` Colonnade |
| `Ablation_NoShadowHead` (`gi_mode=7`) | `0.00398 ± 0.00189` | `0.7057 ± 0.0605` | — | `28.41` (`35.2 FPS`) | `Head 3` skips `34.2%` sunlit rays within `+0.00003` MSE |
| `CV-NBSRF_TAA_HWRT` (`exp_017`, `gi_mode=6`) | `0.00417 ± 0.00185` | **`0.7065 ± 0.0597`** | **`0.0339 ± 0.0182`** | `25.66` (`39.0 FPS`) | Higher `tm_mse` (`+4.0%`), `0%` shadow ray skipping |
| `N-BSRF_Gated_ep15` (`gi_mode=4`) | `0.00558 ± 0.00202` | `0.6808 ± 0.0642` | `0.0473 ± 0.0228` | `20.79` (`48.1 FPS`) | Prior `exp_015` architecture (`1.39×` higher MSE) |
| `SingleHead_NRC_Split` (`gi_mode=2`) | `0.00491 ± 0.00188` | `0.6946 ± 0.0637` | `0.0515 ± 0.0233` | `19.79` (`50.5 FPS`) | Higher MSE (`+22.4%`) & `+47%` shimmer vs `NBSRF3` |
| `SingleHead_NRC_ZeroInd` (`gi_mode=0`) | `0.00856 ± 0.00448` | `0.6635 ± 0.0670` | — | `16.70` (`59.9 FPS`) | 0-bounce termination (`2.13×` higher MSE) |
| `ReSTIR_GI` (Ouyang'21 baseline) | `0.01007 ± 0.00351` | `0.6093 ± 0.0704` | `0.0503 ± 0.0258` | `22.97` (`43.5 FPS`) | `2.51×` higher MSE & `+44%` shimmer vs `NBSRF3` |
| `PureMC_EqualTime` | `0.03103 ± 0.00967` | `0.3334 ± 0.0795` | — | `51.60` (`19.4 FPS`) | `7.74×` higher MSE |
| `Null_UniformCV` (matched bounce ratio) | `0.00412 ± 0.00197` | `0.7017 ± 0.0617` | — | `29.19` (`34.3 FPS`) | Overlapping CI; lower mean MSE & higher SSIM on `NBSRF3_HWRT` |
| `Null_NoNRC` / `Untrained` / `StaticWrong` / `BlindZero` | `0.01173` / `0.01124` / `0.01011` / `0.00649` | `0.620`–`0.656` | — | `22.4`–`27.1` | `1.62×`–`2.93×` higher MSE than `NBSRF3_HWRT` |

- **Pre-Registered Falsifier Audit (`C52: REFUTED`):** Following [docs/CLAIMS.md](docs/CLAIMS.md), `exp_019` explicitly reports all narrow falsifier misses alongside its stability & accuracy wins: (1) `tm_ssim = 0.7048` missed `> 0.720`; (2) `shad_skip = 24.42%` overall / `34.19%` sunlit missed `> 25%` / `> 35%` (3 area-light-only scenes have `0%` sun); (3) `CyberHallPBR` (`0.01604`) still narrowly trailed `m6` (`0.01582`), and `Null_UniformCV` (`0.00412`) sits inside the 95% CI; (4) `verify_vk_zero_copy` measured `max_channel_diff_u8 = 1` (`mean = 7.23e-6`) vs strict `0`, and `1080p` ran at `15.4–20.1 FPS`. Prior `exp_018` remains archived on record at [results/exp_018_nbsrf3_neural_first/results.json](results/exp_018_nbsrf3_neural_first/results.json).

### `exp_020_nbsrf4_self_reliant` (`N-BSRF 4.0`, `gi_mode = 8`, `C53`–`C55`, `n = 28` @ `720p`)

![Official 7-Family 720p N-BSRF 4.0 Showcase](results/exp_020_nbsrf4_self_reliant/exp020_official_showcase.png)
![720p N-BSRF 4.0 Showcase Reels](results/exp_020_nbsrf4_self_reliant/videos/exp020_contact_sheet.png)

- **What improved (`C54: OBSERVED`):** Adding demodulated NIRC (`hash_nbsrf_v4.cu`), register cone-prefiltered specular + mirror `d_hit` warping, camera-frustum near-field shadow hashing, two-level zero-CV smooth interiors, and 3-pass contiguous `3×3` SVGF cut `720p` frame time by **`15.7%`** (`24.39 ms` / `41.0 FPS` vs `NBSRF3_HWRT 28.94 ms` / `34.6 FPS` in the same run; `nrc_train -35.8%`, `svgf -27.9%`), reached `19.47 ms` (`51.4 FPS`) on `ObjMuseum`, lifted diffuse ray skipping from `57.3% → 74.8%` (`96.9%–98.4%` on indoor scenes), lowered static flicker (`f2f = 0.0316`), and cleared all 5 null controls (`Null_UniformCV 0.00594`, `BlindZero 0.00748`, `Untrained 0.01197`, `NoNRC 0.01255`, `StaticWrong 0.02060`) + `PureMC_EqualTime` (`0.03011`).
- **Pre-Registered Falsifiers (`C55: REFUTED`):** `NBSRF4_HWRT` missed its strict `PREREG.md` targets (`<= 20.0 ms`, `tm_mse < 0.0045` beating `N-BSRF 3.0`, `>= 75%` bounce / `>= 60%` sunlit shadow skip, mirror warp beating no-warp): `tm_mse = 0.00536 ± 0.00224` (`tm_ssim = 0.6917 ± 0.0653`) regressed vs `NBSRF3_HWRT` (`0.00399`, `0.7039`) on outdoor/multi-bounce scenes (`InstancedColonnade1M 0.00506 vs 0.00203`), mean `spec_skip = 65.9%` and `shad_skip_sunlit = 23.3%`, and `Ablation_NoMirrorWarp` (`0.00539`) matched `NBSRF4_HWRT` within noise (`0.00324 vs 0.00326` on `BunnyTeapotGallery`). ([results.json](results/exp_020_nbsrf4_self_reliant/results.json))

### `exp_021_nbsrf35_hybrid` (`N-BSRF 3.5 Hybrid`, `gi_mode = 9`, `C56`–`C58`, `n = 28` @ `720p`)

![Official 7-Family 720p N-BSRF 3.5 Hybrid Showcase](results/exp_021_nbsrf35_hybrid/exp021_official_showcase.png)
![720p N-BSRF 3.5 Hybrid Showcase Reels](results/exp_021_nbsrf35_hybrid/videos/exp021_contact_sheet.png)

- **Pareto Improvement (`C57: OBSERVED`):** Pairing `N-BSRF 3.0`'s `801,132`-param `4`-output WMMA neural field (`step == 0` 1×/frame `4,096` shadow probes) + unbiased CV bounce emitter with `N-BSRF 4.0`'s 3-pass contiguous `3×3` cross-bilateral SVGF + 2-pass `3×3` direct shadow reconstruction (`svgf_v4_fused_recon_kernel` + `svgf_v4_direct_recon_kernel`) achieves **`tm_mse = 0.00383 ± 0.00173` (`tm_ssim = 0.7065 ± 0.0592`)** — matching `NBSRF3_HWRT` (`0.00383` / `0.7069`) while **cutting `720p` frame time by `12.8%` (`26.76 ms` / `37.4 FPS` vs `30.68 ms` / `32.6 FPS`: `svgf -29.1%`, `nrc_train -16.3%`)**, lowering static flicker (`f2f = 0.0315`), and beating `NBSRF4_HWRT` (`0.00533`, `-28.1%` MSE), `CV-NBSRF_TAA_HWRT` (`0.00423`), `PureMC_EqualTime` (`0.03046`, `7.95×`), and all 5 null controls (`Null_UniformCV 0.00396`).
- **Pre-Registered Sub-Criteria Refuted (`C58: REFUTED`):** `NBSRF35_HWRT` (`26.76 ms` / `37.4 FPS`) beat `NBSRF3_HWRT` (`30.68 ms`) cleanly but missed strict `<= 25.0 ms` (`>= 40.0 FPS`) by `+1.76 ms`, and `1×/frame` shadow probing reduced `shad_skip_sunlit` from `33.9%` (`3.0`) to `17.6%` (`< 30%`, `67.6%` on `CrytekSponza`). ([results.json](results/exp_021_nbsrf35_hybrid/results.json))

### `exp_022_nbsrf5_neural_first` (`N-BSRF 5.0 Neural-First`, `gi_mode = 10`, `C59`–`C61`, `n = 28` @ `720p`)

![Official 7-Family 720p N-BSRF 5.0 Showcase](results/exp_022_nbsrf5_neural_first/exp022_official_showcase.png)
![720p N-BSRF 5.0 Showcase Reels](results/exp_022_nbsrf5_neural_first/videos/exp022_contact_sheet.png)

- **Architectural Upgrades (`hash_nbsrf_v5.cu`, `801,328` FP32 params, `C59`):** (1) **Material-Demodulated Online Fields** (`Head 0 MLP_diff` trained on `mat.alb`, `Head 1 MLP_spec` on `mat.spec_alb`); (2) **Online Folded-vMF Neural Path Guiding** (`W2_guide[4×48]` + `B2_guide[4]` over `Head 0 s_a2` with zero gradient interference into radiance) driving exact unbiased folded-vMF + cosine mixture bounce sampling (`wf_g <= 1.82`); (3) **Sun-Gated Cached `Head 2 (MLP_shad)`** (skipped cleanly on `!has_sun` scenes; `1×/frame` cached `4,096` probes trained across all `train_steps` on sunlit scenes); and (4) **2-Bounce Mirror-into-Mirror + Unclipped Mirror HDR (`80.0`)** + mirror-aware Karis TAA (`alpha >= 0.34`).
- **Empirical Findings (`C60: OBSERVED`):** On `TEST_SEEDS_EXP22` (`n = 28` @ `1280×720` vs `512-spp` MC ref, `v5_s4_r2048_lr16_e86`), **`NBSRF5_HWRT`** achieves the **highest `tm_ssim = 0.7096 ± 0.0602`** and **lowest static flicker `f2f = 0.0325 ± 0.0171`** across all `19` evaluated systems at **`25.35 ms` (`39.5 FPS`, `-12.6%` vs `NBSRF3_HWRT 29.02 ms`)** with **`tm_mse = 0.00394 ± 0.00183`** (`NBSRF5_SW = 0.00394`), restoring **`shad_skip_sunlit = 33.2%`** (`75.7%` `CrytekSponza`, `36.8%` `SkinnedArena`, `27.4%` `InstancedColonnade1M`, `26.4%` `TexturedVilla`; vs `NBSRF35_HWRT 18.5%`) alongside `diff_skip = 58.4%`, `spec_skip = 64.9%`, and `4.82×` `6 cm` thin-wall separation. Beats `Ablation_NoGuide` (`0.00396`, `SSIM 0.7092`, `f2f 0.0326`), `NBSRF35_HWRT` (`0.00395`), `NBSRF4_HWRT` (`0.00548`), `CV-NBSRF_TAA_HWRT` (`0.00436`), `ReSTIR_GI` (`0.01002`), `PureMC_EqualTime` (`0.03131`, `7.95×`), all `5` null controls (`Null_UniformCV 0.00414`, `BlindZero 0.00642`, `StaticWrong 0.01049`, `Untrained 0.01143`, `NoNRC 0.01193`), OOD external `.obj/.mtl` (`0.00207`, `42.2%` `shad_skip`), and leads a closed-room Fire + 5 Mirrors test (`tm_mse = 0.00042`, `SSIM = 0.9637`, `hdr_mse = 0.0739`, `24.02 ms = 41.6 FPS` vs `512-spp` MC ref `7076 ms`).
- **`NBSRF5_HWRT` vs `NBSRF3_HWRT` Paired Analysis (`scripts/analyze_exp022_paired.py`):** Per-scene paired deltas with 10,000-sample 7-family cluster bootstrap show `NBSRF5_HWRT` and `NBSRF3_HWRT` are statistically tied on `tm_mse` (`mean_delta = +0.000007`, `95% CI = [-0.000093, +0.000084]`, `2/7` families) while `NBSRF5_HWRT` wins consistently on `tm_ssim` (`+0.00440`, `CI = [+0.00028, +0.00979]`, `6/7` families) and frame time (`-3.68 ms`, `CI = [-4.24, -3.12] ms`, `7/7` families). Meanwhile `NBSRF5_HWRT` beats `Null_UniformCV` on `26/28` scenes (`7/7` families, MSE `CI = [-0.00046, -0.00004]`), and `Ablation_NoShadowHead` outperforms `NBSRF5_HWRT` (`-0.000037` MSE, `-0.73 ms`).
- **Pre-Registered Falsifiers (`C61: REFUTED`):** Strictly reports that `NBSRF5_HWRT` missed `PREREG <= 25.0 ms` (`>= 40.0 FPS`) by `+0.35 ms` (`25.35 ms` / `39.5 FPS`) and missed `<= 0.00375` MSE (`0.00394`, trailing `NBSRF3_HWRT 0.00393` by `+0.00001` despite leading on `SSIM`, `f2f`, and speed). ([results.json](results/exp_022_nbsrf5_neural_first/results.json))

### `exp_023_consolidation_audit` (8-Family Paired Bootstrap + Faithful Müller 2021 NRC Baseline, `n = 32` @ `720p`)

![Official 8-Family 720p Consolidation Audit Showcase](results/exp_023_consolidation_audit/exp023_official_showcase.png)
*8-family `1280×720` comparison including the never-tuned 8th held-out family `BotanicalAtrium` (`n = 32` across `TEST_SEEDS_EXP23`), comparing `NBSRF5_NoShadowHead_HWRT`, `MullerNRC_SVGF_HWRT` (`gi_mode = 11`), `NBSRF3_NoShad_HWRT`, and `Null_UniformCV_NoShad` against `512-spp` MC references.*

| Method (`exp_023`, `n = 32`) | `tm_mse` (↓) ± 95% CI | `hdr_mse` (↓) | `tm_ssim` (↑) | `720p` Frame Time (`ms`) | Notes |
|---|---|---|---|---|---|
| **`NBSRF5_NoShadowHead_HWRT` (Default)** | **`0.00377 ± 0.00157`** | **`0.45570`** | `0.7060 ± 0.0517` | `24.76 ± 0.95` (`40.4 FPS`) | `Head 2` off; `-0.98 ms` & `-1.33%` MSE vs `Head 2` on |
| `NBSRF5_WithShadowHead_HWRT` | `0.00382 ± 0.00157` | `0.45651` | `0.7053 ± 0.0519` | `25.74 ± 1.09` (`38.8 FPS`) | `25.3%` shad skip, slower than `VK_KHR_ray_query` |
| `NBSRF3_NoShad_HWRT` | `0.00381 ± 0.00158` | `0.46676` | `0.7021 ± 0.0517` | `27.97 ± 0.95` (`35.8 FPS`) | Dropping `Head 2` improves v3 too (`-1.27 ms`) |
| `NBSRF3_HWRT` | `0.00384 ± 0.00158` | `0.46744` | `0.7013 ± 0.0519` | `29.24 ± 1.02` (`34.2 FPS`) | Prior default `3.0` |
| `MullerNRC_SVGF_HWRT` (`gi_mode = 11`) | `0.00400 ± 0.00162` | `0.46773` | **`0.7112 ± 0.0487`** | `31.91 ± 1.70` (`31.3 FPS`) | Faithful Müller'21 `4×64` Area-Spread + SVGF |
| `SingleHead_NRC_Old` | `0.03912 ± 0.01376` | `0.70719` | `0.3659 ± 0.0735` | `13.79 ± 0.37` (`72.5 FPS`) | Old 1-head ablation baseline |
| `Null_UniformCV_NoShad` (`422k` rays) | `0.00422 ± 0.00179` | `0.49810` | `0.6939 ± 0.0542` | `22.92 ± 0.62` (`43.6 FPS`) | Uncalibrated `tau_unc=0.25` (fewer rays than `657k`) |
| `Null_Untrained_V5` / `Untrained_Muller` / `BlindZero_Muller` | `0.01160` / `0.00811` / `0.00642` | `0.497`–`0.562` | `0.605`–`0.673` | `18.1`–`31.1` | Null controls verified |
| `PureMC_1spp` / `PureMC_EqualTime` | `0.04228` / `0.03214` | `2.333` / `1.155` | `0.271` / `0.310` | `25.15` / `49.05` | `8.53×`–`11.2×` higher MSE |

- **Paired 8-Family Cluster Bootstrap & Never-Tuned `BotanicalAtrium` (`C63` / `C64`):**
  - Dropping `Head 2` wins on **all 4 metrics** across 8 families (`tm_mse -0.000051`, 95% CI `[-0.000099, -0.000015]`, `24/32`; `hdr_mse -0.000809`; `tm_ssim +0.00070`; `-0.98 ms`, `CI [-1.43, -0.44] ms`, `29/32`, `4/4` on `BotanicalAtrium`).
  - `NBSRF5_NoShadowHead_HWRT` beats `NBSRF3_HWRT` on `tm_ssim` (`+0.00473`, `CI [+0.00087, +0.00904]`) and speed (`-4.47 ms`, `-15.3%`, `32/32`) while `tm_mse` (`-0.000065`, `CI [-0.000159, +0.000020]`) spans zero.
  - Against faithful `MullerNRC_SVGF_HWRT`, `NBSRF5_NoShadowHead_HWRT` is **`-7.14 ms` faster (`-22.4%`, `40.4 vs 31.3 FPS`, `CI [-9.44, -4.97] ms`, `32/32`)** with lower `hdr_mse` (`-0.01203`, `CI [-0.02891, -0.00084]`), **but Falsifier `C64: REFUTED` holds cleanly:** `tm_mse` ties within bootstrap CI (`-0.000232`, `CI [-0.000548, +0.000016]`, `16/32`), `MullerNRC_SVGF_HWRT` scores higher `tm_ssim` (`0.7112 vs 0.7060`, `23/32`), and on **never-tuned `BotanicalAtrium` (`n = 4`)**, `MullerNRC_SVGF_HWRT` leads on both `tm_mse` (`0.00305 vs 0.00320`, `4/4`) and `tm_ssim` (`0.6840 vs 0.6721`, `4/4`). ([results.json](results/exp_023_consolidation_audit/results.json), [paired_audit.json](results/exp_023_consolidation_audit/paired_audit.json))

### `exp_025_neural_pt_wmma` (FP16 Tensor-Core `NeuralPT_WMMA`, `n = 40` across `10` Families @ `720p`)

![Never-Tuned CathedralVault 2x2 Comparison](results/exp_025_neural_pt_wmma/renders/CathedralVault_compare_2x2.png)
*Native `1280×720` side-by-side quad on brand-new never-tuned 10th family `CathedralVault` (`TEST_SEEDS_EXP25`): `PureMC_1spp`, `N-BSRF 5.0 NoShad (m10)`, `NeuralPT_WMMA (m15, 0 SVGF/TAA)`, and `512-spp` 6-Bounce MC Ref.*

| Method (`exp_025`, `n = 40`) | `tm_mse` (↓) ± 95% CI | `hdr_mse` (↓) | `tm_ssim` (↑) | `720p` Frame Time (`ms`) | Notes |
|---|---|---|---|---|---|
| **`NBSRF5_NoShadowHead_HWRT` (`m10`)** | **0.00370 ± 0.00127** | 0.3632 | 0.6880 | 26.24 ± 0.89 | `714.8k` rays/f; `Unseen3 = 0.00341` (`CathedralVault = 0.00240`) |
| **`MullerNRC_SVGF_HWRT` (`m11`)** | 0.00395 ± 0.00127 | 0.3740 | **0.6916** | 33.05 ± 1.39 | `882.8k` rays/f; `Unseen3 = 0.00367` (`CathedralVault = 0.00290`) |
| **`NeuralPT_WMMA` (`m15`, 0 SVGF/TAA)** | 0.00596 ± 0.00141 | **0.3233** | 0.6038 | **25.22 ± 0.63** | `269.4k` rays/f (`61.7k` `CudaGraph` FP16 U-Net); `Unseen3 = 0.00634`, beats `NBSRF5` `4/4` on `BunnyTeapotGallery` |
| `Null_NoOnlineNF_WMMA` / `NoSpecRay` | `0.00995 / 0.01345` | `0.4110 / 0.5555` | `0.5539 / 0.5485` | `20.98 / 21.50` | Both online NF (`40/40`, `-40.1%`) & spec HWRT (`39/40`, `-55.7%`) earn their place |
| `Null_Untrn` / `BlindZero` / `Raw` | `0.03761 / 0.04294 / 0.06148` | `0.66–335.4` | `0.221–0.368` | `13.78–23.50` | Cleared on `40/40` scenes (`10/10` families) |
| `PureMC_1spp` / `PureMC_EqualTime` | `0.04995 / 0.03795` | `2.437 / 1.221` | `0.240 / 0.277` | `25.28 / 49.28` | `6.37×` higher `tm_mse` than `NeuralPT_WMMA` (`40/40`) |

- **What Worked & What Failed (`C68`–`C70`):**
  - `NeuralPT_WMMA` (`gi_mode = 15`) cures `exp_024` `OfflineGen_OnlineAdapt`'s HDR blowout (`0.3233` vs `5.15e8`), improves `tm_mse` by `-33%` over `OfflineGen_ZeroShot` (`0.00596 vs 0.00894`), runs `-7.83 ms` faster than `MullerNRC_SVGF_HWRT` (`40/40`) and `-1.01 ms` faster than `NBSRF5` (`27/40`), and both `NeuralField64+` (`-40.1%`, `40/40`) and adaptive specular HWRT (`-55.7%`, `39/40`) generalize across all 10 families (`Unseen3` + `CathedralVault`).
  - **PREREG Falsifiers (`C70: REFUTED`):** Still trails `NBSRF5` on `tm_mse` (`+0.00226`, `CI [+0.00129, +0.00321]`, `4/40` wins) and `tm_ssim` (`-0.08416`, `0/40` wins) and misses `<= 22.0 ms` (`25.22 ms` w/ D2H readback). Full-res direct+indirect decoding through a `2×2` U-Net softens direct shadow contrast (`CrytekSponza`) and shifts warm indirect bounce tones (`CathedralVault`). ([results.json](results/exp_025_neural_pt_wmma/results.json), [paired_analysis.json](results/exp_025_neural_pt_wmma/paired_analysis.json))

### `exp_024_pure_neural_vs_offline_gen` (Zero-Crutch Pure-Neural Online vs Offline U-Net, `n = 36` @ `720p`)

![Official 9-Family 720p Pure-Neural vs OfflineGen Showcase](results/exp_024_pure_neural_vs_offline_gen/exp024_official_showcase.png)
*9-family `1280×720` comparison (`n = 36` across `TEST_SEEDS_EXP24` including unseen `BotanicalAtrium` and never-tuned `NordicFoundry`), comparing `PureMC_1spp`, `MullerNRC_SVGF_HWRT (m11)`, `NBSRF5_NoShad (m10)`, `Opt1: PureNeural_Online (m12)`, `Opt3: OfflineGen_ZeroShot (m13)`, and `Opt3+: OfflineGen+Adapt (m14)` against `512-spp` MC references.*

| Method (`exp_024`, `n = 36`) | `tm_mse` (↓) ± 95% CI | `hdr_mse` (↓) | `tm_ssim` (↑) | `720p` Frame Time (`ms`) | Notes |
|---|---|---|---|---|---|
| **`NBSRF5_NoShadowHead_HWRT` (`m10`)** | **0.00385 ± 0.00138** | **0.3790** | 0.6896 | **27.34 ± 1.18** | `683.2k` rays/f; leads `NordicFoundry` (`0.00461 vs 0.00504`) |
| **`MullerNRC_SVGF_HWRT` (`m11`)** | 0.00406 ± 0.00138 | 0.3877 | **0.6944** | 34.25 ± 1.67 | `880.5k` rays/f; faithful Müller-21 + Dual SVGF |
| **`PureNeural_Online` (`m12`, Opt1)** | 0.00787 ± 0.00323 | 67.2536 | 0.5930 | 33.44 ± 1.53 | `55.1k` probes/f (`16×` fewer), 0 SVGF/TAA; `4.26×` vs EqualTime MC |
| **`OfflineGen_ZeroShot` (`m13`, Opt3)** | 0.00894 ± 0.00274 | 0.4461 | 0.5614 | 30.73 ± 0.60 | `55.1k` probes/f; `74.2k` U-Net trained only on `SyntheticTrainRoom`; `-3.52 ms` vs Müller |
| `OfflineGen_OnlineAdapt` (`m14`, Opt3+) | 0.15934 ± 0.04032 | `5.15e8` | 0.3732 | 44.66 ± 0.69 | **REFUTED (`C67`)**: dense input sum shifts frozen sparse-trained U-Net |
| Null Controls (`NoRecon / Blind / Untrn / Raw`) | `0.00873–0.08364` | `0.76–417.4` | `0.237–0.544` | `16.65–30.36` | Both Opt1 & Opt3 clear all null controls on `32–36/36` scenes |
| `PureMC_1spp` / `PureMC_EqualTime` | `0.04342 / 0.03352` | `2.160 / 1.084` | `0.257 / 0.296` | `25.22 / 49.55` | `4.26×` higher `tm_mse` than `PureNeural_Online` |

- **What Worked & What Failed (`C66` / `C67`):**
  - Both pure-neural modes genuinely reconstruct multi-bounce GI from `55.1k` sparse `1/16` probes with zero SVGF/TAA/ReSTIR reuse, beating equal-time MC (`4.26×`) and every null control (`PureNeural_Online` beats `Null_NoRecon_NeuralFieldOnly` `-9.84%`, `29/36`; `OfflineGen_ZeroShot` beats `Null_Untrained_OfflineGen` `-89.3%`, `36/36`).
  - **All 3 PREREG Falsifiers (`C67: REFUTED`):** Neither pure-neural architecture matched SVGF baselines on `tm_mse` (`0/36` wins) or hit `<= 20.0 ms`, `PureNeural_Online` exhibited specular/probe HDR outlier spikes (`hdr_mse = 67.25` on `CyberHallPBR`), `OfflineGen_ZeroShot` showed `4×4`/`8×8` patchy probe-grid artifacts, and naive `OfflineGen_OnlineAdapt` (`gi_mode = 14`) blew out (`tm_mse = 0.15934`). ([results.json](results/exp_024_pure_neural_vs_offline_gen/results.json), [paired_analysis.json](results/exp_024_pure_neural_vs_offline_gen/paired_analysis.json))

---

## Repository Layout

- `rust/crates/nlo_core/` — SAH TLAS/BLAS engine, `.obj/.mtl` loader (`from_obj_file`/`from_obj_str`), 2-bone LBS skinning, procedural PBR textures, 2D/3D radiative transfer CPU solvers.
- `rust/crates/nlo_cuda/` — `sm_86` CUDA kernels (`neural_recon_wmma.cu`, `hash_neural_field.cu`, `neural_recon_unet.cu`, `hash_nbsrf_v5.cu`, `hash_nbsrf_v4.cu`, `hash_nbsrf_v3.cu`, `hash_nrc_muller.cu`, `hash_nbsrf.cu`, `hash_nrc_wmma.cu`, `tlas_trace.cu`, `svgf_dual.cu`, plus 2D/3D FNO & MC kernels) compiled via `build.rs`.
- `rust/crates/nlo_vk/` — Vulkan 1.3 `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` wavefront tracer (`hybrid_gi.rs`, `hw_rt_wavefront.comp`) + zero-copy Win32 live swapchain viewer (`interop_viewer.rs`).
- `rust/crates/nlo_py/` — PyO3 Python bindings (`nlo_rs`, including `load_obj_file`, `load_obj_str`, `set_env_sun`, `set_wmma_unet_weights`, `run_wmma_unet_forward`, `capture_wmma_unet_sample`).
- `src/nlo/` & `scripts/` — Python visualizations (`InteractiveLightApp`), `NeuralReconWMMA` 4-frame BPTT trainer (`src/nlo/neural_recon_wmma.py`), pre-registered benchmarks (`exp_001`–`exp_025`), paired family-cluster bootstrap scripts, and showcase generators.

---

## Quickstart & Reproduction

### Prerequisites
- Windows 11 + NVIDIA RTX GPU (`sm_86` or compatible) + CUDA Toolkit (`nvcc`)
- Vulkan SDK (`glslangValidator` / `glslc`, `VK_KHR_ray_query` driver)
- Rust toolchain (`cargo`), Python 3.12+ (`numpy`, `maturin`, `pytest`, `pillow`), `ffmpeg` (optional for showcase MP4/GIF generation)

### 1. Download Public `.obj` Benchmark Meshes (Crytek Sponza, Stanford Bunny, Utah Teapot)
```powershell
python scripts/download_benchmarks.py
```

### 2. Build & Test All Native Rust Crates (`nlo_core`, `nlo_cuda`, `nlo_vk`, `nlo_cli`)
```powershell
cargo build --manifest-path rust/Cargo.toml --release -p nlo_cli
cargo test --manifest-path rust/Cargo.toml --workspace --release -- --test-threads=1
```

### 3. Run Native CLI, Load Any External `.obj`, or Launch Live Vulkan Viewer
```powershell
# Render Crytek Sponza at 720p using N-BSRF 3.0 Neural-First (gi_mode = 7)
.\rust\target\release\nlo_cli.exe --aaa CrytekSponza 1280 720 7 results/exp_018_nbsrf3_neural_first/cli_sponza.png

# Open live interactive CUDA <-> Vulkan swapchain viewer
.\rust\target\release\nlo_cli.exe --vk-live SkinnedArena 1280 720 7
```

### 4. Build Python Bindings, Run Pytest & Integrity Gates, Reproduce `exp_023`
```powershell
maturin build --manifest-path rust/crates/nlo_py/Cargo.toml --release
pip install --no-deps --force-reinstall rust/crates/nlo_py/target/wheels/nlo_rs-*.whl

pytest -v tests
python .integrity/run_gates.py

# Reproduce frozen exp_025 NeuralPT_WMMA 10-family 720p benchmark + paired bootstrap
python scripts/train_neural_pt_wmma.py --cleanup-cache
python scripts/tune_exp025.py
python scripts/run_exp025.py
python scripts/analyze_exp025_paired.py

# Reproduce frozen exp_024 pure-neural vs offline-UNet benchmark + paired bootstrap
python scripts/train_offline_unet.py
python scripts/tune_exp024.py
python scripts/run_exp024.py
python scripts/analyze_exp024_paired.py

# Reproduce frozen exp_023 8-family consolidation audit + paired bootstrap
python scripts/run_exp023.py
python scripts/analyze_exp023_paired.py
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Third-party benchmark models fetched by `scripts/download_benchmarks.py` remain subject to their upstream open repositories (`jimmiebergmann/Sponza`, `alecjacobson/common-3d-test-models`) and are excluded from git via `.gitignore`.
