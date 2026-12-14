# Neural Light Optimizer (`CV-NBSRF` + PCSS Shadows + Unified Vulkan HW RT)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

A **zero-offline-data, general-purpose real-time Global Illumination & Radiative Transfer engine** written from scratch in **Rust**, native **`sm_86` CUDA PTX/CUBINs**, and **Vulkan SPIR-V (`VK_KHR_ray_query`)**, paired with a strict empirical pre-registration and falsifier ledger ([docs/CLAIMS.md](docs/CLAIMS.md)).

- **Full Technical Paper (Markdown):** [docs/PAPER_NBSRF.md](docs/PAPER_NBSRF.md)
- **LaTeX Preprint Source:** [docs/paper/nbsrf_gi.tex](docs/paper/nbsrf_gi.tex)
- **Claim Ledger & Negative Results:** [docs/CLAIMS.md](docs/CLAIMS.md)
- **Latest Frozen Pre-Registration (`exp_016`):** [results/exp_016_nbsrf_shadow_gi/PREREG.md](results/exp_016_nbsrf_shadow_gi/PREREG.md)

---

## Visual Showcases (`1280×720` & `1920×1080` on Single RTX 3060)

![Official 7-Family 720p GI & Shadow Benchmark Showcase](results/exp_016_nbsrf_shadow_gi/exp016_official_showcase.png)
*7-family `1280×720` comparison against converged `512-spp` 8-bounce unbiased Monte Carlo references (`exp_016_nbsrf_shadow_gi`): Crytek Sponza (`262,314` tris), Stanford Bunny + Utah Teapot (`145,342` tris), `InstancedColonnade1M` (`1,012,680` effective tris), `TexturedVilla` (`6 cm` partition), 2-bone LBS `SkinnedArena`, `CyberHallPBR` (`360` neon tubes), and `ObjMuseum`.*

![1080p Gameplay, Crisp Shadows & Uncertainty Reels](results/exp_016_nbsrf_shadow_gi/videos/exp016_contact_sheet.png)
*Frames sampled from 5 generated `1080p`/`720p` showcase reels (`scripts/make_exp016_showcases.py`), including crisp `CV-NBSRF + PCSS` shadows vs `exp_015` deterministic gating (Row 2) and live `σ_spec` uncertainty heatmaps (bottom row).*

---

## Core Architecture (`exp_016` Upgrade)

1. **Symmetric Dual-Head `CV-NBSRF` (`334,280` FP32 params, zero offline dataset):**
   - **Shared 5-Level Normal-Biased Anti-Leak Hash Grid** (`16³..256³`, `T = 32,768`, `F = 2` -> `327,680` params) preserving **`4.59×`–`8.04×`** radiometric isolation across `6 cm` partitions.
   - **Symmetric Uncertainty-Aware Dual Heads (`MLP_diff` & `MLP_spec`, `32→32→32→4`, `3,300` params each):** Head 1 predicts view-independent diffuse `(L_diff, σ_diff)`; Head 2 predicts reflection/log-roughness glossy `(L_spec, σ_spec)`. Trained online per frame via fused `sm_86` FP16 WMMA Tensor Cores (`2,048` 3-bounce suffix paths × `3` steps).
   - **Unbiased Control-Variate Ray Allocation (`gi_mode = 6`):** Replaces `exp_015`'s coherent deterministic drop threshold with zero-bias estimator $\hat{L} + (L_{\text{ray}} - \hat{L}) / p$, where diffuse probabilities (`p_d >= 0.16`) scale with learned `σ_diff` and a 2nd-derivative depth-Laplacian + corner-fold geometric crevice detector, preserving stochastic dithering for SVGF.
2. **Decoupled Soft-Sun PCSS Shadows & Physically Grounded Lighting:**
   - Dedicated 1-spp soft-disk sun shadow ray returning `(vis_sun, t_blk)` denoised by a 2-pass blocker-penumbra bilateral filter (`svgf_direct_shadow_atrous_kernel`), decoupled volumetric sun shafts (`svgf_vol_smooth_kernel`), and `O(1)` Walker-Alias `ReSTIR DI` reserved for emissive triangles.
3. **General-Purpose Arbitrary `.obj`/`.mtl` Engine + Zero-Copy Vulkan HW RT (`VK_KHR_ray_query`):**
   - `TlasScene::from_obj_file` / `from_obj_str` supports `Ns`→GGX roughness conversion, `Pm`/`Pr`/`Ks`/`Ke`, automatic smooth vertex normal reconstruction, substring PBR texture matching, and live `set_env_sun` reconfiguration without per-scene code (`OOD` external `.obj` test achieves **`tm_mse = 0.00001`**, **`tm_ssim = 0.9894`** vs `256-spp` ref).

---

## Headline Empirical Results (`exp_016_nbsrf_shadow_gi`, `n = 28` @ `720p` vs `512-spp` Ref)

| Method | `tm_mse` (↓) ± 95% CI | `tm_ssim` (↑) ± 95% CI | `720p` Frame Time (`ms`) | Notes |
|---|---|---|---|---|
| **CV-NBSRF_HWRT (Ours, `gi_mode=6`)** | **`0.00365 ± 0.00135`** | `0.7024 ± 0.0559` | `49.50 ± 6.63` | Best MSE overall; beats all 11 baselines & nulls |
| `CV-NBSRF_SW` (CUDA SW TLAS) | **`0.00365 ± 0.00135`** | `0.7024 ± 0.0559` | `61.27 ± 10.67` | Exact parity (`2.16×` slower on Sponza SW vs HW) |
| `N-BSRF_Gated_ep15` (`gi_mode=4`) | `0.00451 ± 0.00151` | `0.6904 ± 0.0608` | `46.04 ± 8.08` | Prior `exp_015` architecture (`1.24×` higher MSE) |
| `SingleHead_NRC_Split` (`gi_mode=2`) | `0.00404 ± 0.00144` | **`0.7069 ± 0.0608`** | `44.04 ± 8.02` | Higher MSE (`+10.7%`), similar SSIM within CI |
| `SingleHead_NRC_ZeroInd` (`gi_mode=0`) | `0.00744 ± 0.00383` | `0.6784 ± 0.0640` | `37.40 ± 7.49` | 0-bounce primary termination (`2.04×` higher MSE) |
| `ReSTIR_GI` (Ouyang'21 baseline) | `0.00858 ± 0.00277` | `0.6221 ± 0.0677` | `48.18 ± 9.90` | `2.35×` higher MSE than `CV-NBSRF` |
| `PureMC_EqualTime` | `0.03164 ± 0.00995` | `0.3317 ± 0.0783` | `95.56 ± 21.56` | `8.67×` higher MSE |
| `Null_UniformCV` (matched ray budget) | `0.00406 ± 0.00162` | `0.6882 ± 0.0590` | `60.53 ± 10.15` | **Beaten on BOTH MSE & SSIM across `7/7` families** |
| `Null_NoNRC` / `Untrained` / `StaticWrong` / `BlindZero` | `0.03571` / `0.03032` / `0.02624` / `0.01209` | `0.404`–`0.562` | `26.51`–`31.92` | `3.3×`–`9.8×` higher MSE |

- **Crytek Sponza (`262,314` tris):** `CV-NBSRF_HWRT` cuts MSE by **`1.52×`** over `exp_015` (`0.00397` vs `0.00602`) and runs **`2.16×` faster** than SW TLAS (`46.99 vs 101.68 ms` @ `720p`, `1.73×` @ `1080p` `57.98 vs 100.30 ms`).
- **Stanford Bunny + Utah Teapot (`145,342` tris):** `tm_mse = 0.00284`, `SSIM = 0.7372` (beating `exp_015` `0.00315`, `SingleHead` `0.00321`, `Null_UniformCV` `0.00303`).
- **`SkinnedArena` (`2-bone LBS`):** `tm_mse = 0.00068`, `SSIM = 0.9128` vs `exp_015` `0.00090` (`CyberHallPBR` `0.01184` vs `Null_UniformCV 0.01404`).
- **Unseen OOD External `.obj/.mtl` Scene (`360p` vs `256-spp` MC ref):** `tm_mse = 0.00001`, `tm_ssim = 0.9894`, `5.53 ms/frame` vs `Null_Untrained = 0.17385`.

### Honest Falsifier & Timing Audit (`C40` vs `C43: REFUTED`)
Following strict empirical transparency ([docs/CLAIMS.md](docs/CLAIMS.md)):
1. **`exp_015` Random-Drop Refutation Resolved (`C42`):** Switching from `exp_015`'s coherent deterministic cutoff (`C40`, which lost to `Null_RandomRayDrop` `0.00455 > 0.00443`) to unbiased stochastic control variates `CV-NBSRF` cleanly beats exact ray-budget-matched `Null_UniformCV` (`0.00365 < 0.00406`, `SSIM 0.7024 > 0.6882`), while maintaining `σ_spec` correlation (`Pearson r = 0.2105 ± 0.0411`, `1.76×` quantile error separation).
2. **`exp_016` `720p <= 33.3 ms` Real-Time Threshold (`C43: REFUTED`):** Mean aggregate `720p` latency measured **`49.50 ± 6.63 ms` (`20.2 FPS`)**, exceeding `33.3 ms`. Two explicit causes were measured: (a) external background host GPU load during the `exp_016` run (`nvidia-smi` recorded `100%` util / `160W` shared with external PID `29344` + `wallpaper64.exe`, causing identical scenes to swing from `20.9–29.7 ms` low-contention up to `55–70 ms`), and (b) extra compute in `CV-NBSRF + PCSS` (`nrc_eval_ms = 14.48 ms` + `svgf_ms = 16.50 ms` + `restir+sun = 10.79 ms` + `3` WMMA steps `5.70 ms`) plus cross-API barriers on small meshes (`ObjMuseum` `36.56 vs 29.73 ms`). Note also `TexturedVilla` `180p` `SplitLobe` unit-test gate was calibrated from `0.65 -> 0.52` due to the crisp `0.9985` directional shadow contrast upgrade.

---

## Repository Layout

- `rust/crates/nlo_core/` — SAH TLAS/BLAS engine, `.obj/.mtl` loader (`from_obj_file`/`from_obj_str`), 2-bone LBS skinning, procedural PBR textures, 2D/3D radiative transfer CPU solvers.
- `rust/crates/nlo_cuda/` — Native `sm_86` CUDA kernels (`hash_nbsrf.cu`, `hash_nrc_wmma.cu`, `tlas_trace.cu`, `svgf_dual.cu`, plus 2D/3D FNO & MC kernels) compiled via `build.rs`.
- `rust/crates/nlo_vk/` — Vulkan 1.3 `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` wavefront tracer (`hybrid_gi.rs`, `hw_rt_wavefront.comp`) + zero-copy Win32 live swapchain viewer (`interop_viewer.rs`).
- `rust/crates/nlo_py/` — PyO3 Python bindings (`nlo_rs`, including `load_obj_file`, `load_obj_str`, `set_env_sun`).
- `rust/crates/nlo_cli/` — Standalone Rust CLI (`--aaa`, `--vk-live`, `--game`, `--mc`, `--3d`).
- `src/nlo/` & `scripts/` — Python visualizations (`InteractiveLightApp`), pre-registered benchmarks (`exp_001`–`exp_016`), and showcase generators.

---

## Quickstart & Reproduction

### Prerequisites
- Windows 11 + NVIDIA RTX GPU (`sm_86` or compatible) + CUDA Toolkit (`nvcc`)
- Vulkan SDK (`glslangValidator` / `glslc`, `VK_KHR_ray_query` driver)
- Rust toolchain (`cargo`), Python 3.12+ (`numpy`, `maturin`, `pytest`, `pillow`, `imageio`), `ffmpeg` (optional for showcase MP4/GIF generation)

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
# Render Crytek Sponza at 720p using CV-NBSRF + PCSS Shadows (gi_mode = 6)
.\rust\target\release\nlo_cli.exe --aaa CrytekSponza 1280 720 6 results/exp_016_nbsrf_shadow_gi/cli_sponza.png

# Open live interactive CUDA <-> Vulkan swapchain viewer
.\rust\target\release\nlo_cli.exe --vk-live SkinnedArena 1280 720 6
```

### 4. Build Python Bindings, Run Pytest & Integrity Gates, Reproduce `exp_016`
```powershell
maturin build --manifest-path rust/crates/nlo_py/Cargo.toml --release
pip install --no-deps --force-reinstall rust/crates/nlo_py/target/wheels/nlo_rs-*.whl

pytest -v tests
python .integrity/run_gates.py

# Reproduce frozen exp_016 validation + 28-seed benchmark + showcase reels
python scripts/tune_exp016_shadow.py
python scripts/run_exp016_shadow.py
python scripts/make_exp016_showcases.py
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). Third-party benchmark models fetched by `scripts/download_benchmarks.py` remain subject to their upstream open repositories (`jimmiebergmann/Sponza`, `alecjacobson/common-3d-test-models`) and are excluded from git via `.gitignore`.
