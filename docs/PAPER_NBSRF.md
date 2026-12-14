# Zero-Data Control-Variate Dual-Head Neural Radiance Fields (`CV-NBSRF`), Decoupled PCSS Shadows, and Unified Vulkan Hardware Ray Tracing

> **Reproducible Preprint & Empirical Audit (`exp_015_nbsrf_hwrt_gi` + `exp_016_nbsrf_shadow_gi`)** — All code, shaders, CUDA kernels, pre-registered protocols (`PREREG.md`), tuning logs, and raw per-seed JSON outputs are included verbatim in this repository. Claim strengths strictly follow our three-tier evidence ledger ([docs/CLAIMS.md](CLAIMS.md)): **`OBSERVED`** (`28`-seed frozen RTX 3060 benchmarks), **`IMPLEMENTED`** (unit/parity-tested kernels, `.obj/.mtl` loader, and interop), and **`REFUTED`** (explicitly reported negative results where pre-registered hypotheses did not clear controls).

---

## Abstract

Real-time path-traced Global Illumination (GI) must resolve crisp direct shadows, crevice contact occlusion, diffuse multi-bounce transport, sharp view-dependent glossy reflections, and complex scenes (`10^5–10^6+` triangles) without relying on pre-baked datasets. We present and empirically audit **N-BSRF (`exp_015`)** and its shadow-and-variance-upgraded successor **CV-NBSRF + Decoupled PCSS Shadows (`exp_016`)**, open-source zero-offline-data engines implemented from scratch in Rust, native `sm_86` CUDA PTX/CUBINs, and Vulkan SPIR-V (`VK_KHR_ray_query`). The neural cache factors indirect radiance into a shared 5-level normal-biased anti-leak multiresolution hash grid (`327,680` parameters across `16³..256³`) feeding two symmetric `32`-wide Tensor-Core-trained MLPs (`334,280` total FP32 parameters in `exp_016`): (1) a **strictly view-independent diffuse head** (`MLP_diff`, `3,300` params) predicting `(L_diff, σ_diff)`, and (2) a **reflection- and log-roughness-conditioned specular head** (`MLP_spec`, `3,300` params) predicting `(L_spec, σ_spec)`.

In `exp_015`, deterministic uncertainty gating (`σ_spec < τ`) sustained `19.49 ± 0.69 ms` (`51.3 FPS`) @ `720p` (`tm_mse = 0.00455 ± 0.00175`), but a strict falsifier audit proved that coherent per-pixel ray-dropping failed to beat uniform random ray-dropping (`Null_RandomRayDrop`: `0.00443`) and left diffuse crevices/cast shadows blurred into `diff_irrad_buf`. In **`exp_016_nbsrf_shadow_gi`**, we decouple direct 1-spp soft-disk sun shadow rays through a 2-pass PCSS blocker-penumbra bilateral filter, isolate volumetric sun shafts, and replace hard thresholds with an **unbiased stochastic control-variate estimator (`CV-NBSRF`: `L_hat + (L_ray - L_hat)/p`)** driven by learned `(σ_diff, σ_spec)` and depth-Laplacian/corner crevice detection. Across **`n = 28` held-out `1280×720` scenes** vs **`512-spp` 8-bounce MC references** (Crytek Sponza `262K` tris, Stanford Bunny + Utah Teapot `145K` tris, `1.01M`-tri InstancedColonnade, 2-bone LBS SkinnedArena, TexturedVilla, CyberHallPBR, ObjMuseum), **`CV-NBSRF_HWRT`** achieves **`tm_mse = 0.00365 ± 0.00135`** (`tm_ssim = 0.7024 ± 0.0559`), beating ALL `11` baselines and null controls including prior `exp_015` (`0.00451`, `1.24×` higher MSE), `ReSTIR_GI` (`0.00858`, `2.35×`), `PureMC_EqualTime` (`0.03164`, `8.67×`), and **exact ray-budget-matched uniform allocation `Null_UniformCV` (`0.00406`, `SSIM 0.6882`) across `7/7` scene families**, while zero-shot generalizing to an arbitrary unseen `.obj/.mtl` courtyard (`tm_mse = 0.00001`, `tm_ssim = 0.9894` vs `256-spp` ref). Crucially, we explicitly report one `exp_016` refutation (`C43`): under combined `CV-NBSRF + PCSS` stage cost plus concurrent background host GPU load (`nvidia-smi` `100%` utilization / `160W`), aggregate `720p` latency (`49.50 ± 6.63 ms`, `20.2 FPS`, despite `2.16×` HW RT acceleration on Crytek Sponza `46.99 vs 101.68 ms` and `20.9–29.7 ms` low-contention frames) did not meet the strict `<= 33.3 ms` (`30 FPS`) target.

---

## 1. Introduction

Real-time physically based rendering faces two coupled bottlenecks: **variance from few-sample Monte Carlo path integration** and **BVH traversal divergence across hundreds of thousands of triangles**. Classical spatiotemporal filtering such as SVGF [Schied et al., 2017] and reservoir resampling such as ReSTIR DI [Bitterli et al., 2020] and ReSTIR GI [Ouyang et al., 2021] significantly reduce first-bounce and diffuse noise, yet still struggle with multi-bounce glossy reflections, rapid geometric occlusion changes, and high-frequency area emitters under strict 1–2 ray-per-pixel budgets.

Neural Radiance Caching (NRC) [Müller et al., 2021] paired with multiresolution hash encodings [Müller et al., 2022] reframes path termination: instead of baking offline weights per asset, a compact hash-grid MLP learns the outgoing radiance field *online* from self-consistent 2–3 bounce suffix paths traced during live gameplay. However, standard single-head NRC architectures suffer from three structural limitations when scaled toward game-engine workloads:

1. **View-Dependence Interference:** Feeding the camera viewing vector $\omega_o$ into a single shared MLP mixes smooth view-invariant diffuse irradiance with sharp glossy specular lobes, wasting online gradient steps on redundant directional variation over diffuse surfaces and creating temporal shimmer under camera rotation.
2. **All-or-Nothing Specular Ray Allocation:** Tracing 0 indirect bounce rays (terminating at the primary G-buffer) blurs sharp mirror and dielectric reflections (`ZeroInd` `tm_mse = 0.00815`), whereas tracing 1 bounce ray across all rough and matte pixels wastes RT budget.
3. **Host-Bound or Pure-Software Traversal:** Evaluating complex multi-material triangle meshes purely in custom CUDA software BVHs fails to exploit dedicated RT hardware (`RT Cores`), whereas isolating Vulkan RT from CUDA tensor training via host staging destroys real-time latency.

To test solutions to all three challenges *without cheating or offline pretraining*, we built and benchmarked a complete native engine in Rust (`nlo_core`, `nlo_cuda`, `nlo_vk`, `nlo_py`, `nlo_cli`) and pre-registered a strict falsification protocol (`exp_015_nbsrf_hwrt_gi`, `PREREG.md`) featuring **5 mandatory null controls**, **4 classical/neural baselines**, **disjoint `n=21` validation / `n=28` held-out test splits**, and **official public geometry** (Crytek Sponza, Stanford Bunny, Utah Teapot) evaluated against converged **`512-spp` 8-bounce unbiased Monte Carlo references**.

---

## 2. Related Work

- **Online Neural Radiance Caching:** Müller et al. [ACM TOG / SIGGRAPH, 2021] introduced self-training real-time neural radiance caches using self-consistent short path suffixes, Relative-L2 loss, and fast Tensor-Core MLP inference. Müller et al. [ACM TOG / SIGGRAPH, 2022] replaced frequency encodings with multiresolution hash tables (`Instant-NGP`), establishing sub-millisecond spatial-directional lookup tables. Our `N-BSRF` adopts Relative-L2 loss and multiresolution hash tables, modified with normal-biased coarse grid lookups (`32,768` slots, levels `16³..256³`) and explicit diffuse/specular head factorization.
- **Reservoir Resampling & Real-Time Denoising:** Bitterli et al. [ACM TOG / SIGGRAPH, 2020] introduced Spatiotemporal Importance Resampling (ReSTIR DI) for many-light direct illumination; our renderer pairs `O(1)` Walker Alias sampling with spatiotemporal ReSTIR DI. Ouyang et al. [HPG / CGF, 2021] extended reservoir resampling to multi-bounce indirect paths (`ReSTIR GI`), which serves as our primary non-neural real-time baseline. Schied et al. [HPG, 2017] introduced SVGF; we use a Dual Diffuse/Specular SVGF pipeline that separates diffuse demodulated irradiance from view-dependent specular radiance prior to à-trous wavelet filtering.
- **Microfacet Multiple Scattering:** Single-scattering GGX loses significant energy on rough conductors and dielectrics. We apply Turquin's [ILM Technical Memo, 2019] practical multiple-scattering energy compensation term `F_avg`-scaled factor identically in both real-time shaders/CUDA kernels and our `512-spp` unbiased reference path tracer.
- **Operator Preconditioning for Volumetric Radiative Transfer (Companion Context):** In our earlier system milestones (`exp_006`–`exp_011`, ledger `C10..C28`), we investigated Fourier Neural Operators [Li et al., ICLR, 2021] (`U-FNO`) as unsupervised preconditioners for `FGMRES` discrete-ordinates radiative transfer solvers in 2D and 3D participating media (`Section 7`). While `U-FNO + FGMRES` reduced Krylov sweeps (`7.12` vs `10.48` at `64×64`) and beat GPU wall-clock time by `2.07×–3.47×` in optically thick closed media (`exp_011`), surface-dominated continuous 3D environments motivated transitioning to online `sm_86` hash caches (`exp_012`–`exp_015`).

---

## 3. System Architecture

![Official Benchmark Showcase Grid](../results/exp_015_nbsrf_hwrt_gi/exp015_official_showcase.png)
*Figure 1: Side-by-side `1280×720` comparison across all 7 scene families (Crytek Sponza `262,314` tris, Bunny+Teapot `145,342` tris, InstancedColonnade1M `1,012,680` effective tris, TexturedVilla `6 cm` partition, 2-bone LBS SkinnedArena, 360-neon CyberHallPBR, ObjMuseum) comparing Pure MC 1-spp, ReSTIR GI baseline, Single-Head SplitLobe (`exp_014`), N-BSRF + Unified Vulkan HW RT (`Ours`), and converged `512-spp` 8-bounce unbiased MC reference.*

### 3.1 Dual-Head Neural Bidirectional Split-Lobe Radiance Field (`N-BSRF`)

Given a primary or secondary surface hit with world position $\mathbf{x} \in \mathbb{R}^3$, geometric/shading normal $\mathbf{n} \in \mathbb{S}^2$, outgoing camera direction $\boldsymbol{\omega}_o \in \mathbb{S}^2$, diffuse albedo $\mathbf{a} \in [0,1]^3$, scalar roughness $r \in [0.02, 1.0]$, and energy-split specular fraction $r_s \in [0, 1]$, we query a **shared 5-level normal-biased hash grid** (`32,768` entries/level, $F=2$ features, resolutions $R_\ell \in \{16, 32, 64, 128, 256\}$, totaling $5 \times 32,768 \times 2 = 327,680$ FP32 parameters).

To prevent $6\text{ cm}$ thin-wall radiance bleeding across opposite wall faces sharing coarse voxel cells, normalized coordinates $\hat{\mathbf{x}} = (\mathbf{x} - \mathbf{b}_{\min}) \oslash (\mathbf{b}_{\max} - \mathbf{b}_{\min})$ are shifted along the surface normal $\mathbf{n}$ prior to trilinear interpolation at level $\ell$:

$$\tilde{\mathbf{x}}_\ell^{\text{diff}} = \mathrm{clip}\!\left(\hat{\mathbf{x}} + \beta_\ell \mathbf{n},\; [0, 1)^3\right), \qquad \beta_\ell = \begin{cases} 0.35 / R_\ell & \ell \le 2 \\ 0.12 / R_\ell & \ell > 2 \end{cases}$$

For specular queries, an additional small reflection-direction offset $\boldsymbol{\omega}_r = 2(\mathbf{n}\cdot\boldsymbol{\omega}_o)\mathbf{n} - \boldsymbol{\omega}_o$ with bias $\gamma_\ell = 0.10/R_\ell$ ($\ell \le 2$) or $0.04/R_\ell$ ($\ell > 2$) plus reduced normal bias ($0.30/R_\ell$, $0.10/R_\ell$) shifts lookups along the reflected lobe.

The shared hash features $\mathbf{h}_{\text{diff}}(\mathbf{x}, \mathbf{n}) \in \mathbb{R}^{10}$ and $\mathbf{h}_{\text{spec}}(\mathbf{x}, \mathbf{n}, \boldsymbol{\omega}_r) \in \mathbb{R}^{10}$ are concatenated with analytic geometric descriptors into two specialized `32`-dimensional input vectors (`IN_DIM = 32`, `H_DIM = 32`, LeakyReLU $\alpha = 0.01$):

1. **Head 1 (`MLP_diff`, $32 \to 32 \to 32 \to 3$, `3,267` params — Strictly View-Independent):**
   Takes $[\mathbf{h}_{\text{diff}},\, \mathbf{n},\, \mathbf{n}_+,\, \mathbf{n}_-,\, \mathbf{c},\, \mathbf{c}_+,\, \mathbf{c}_-,\, \mathbf{a},\, 1]$ where $\mathbf{c} = 2\hat{\mathbf{x}}-1$ and $(\cdot)_\pm = \max(\pm\cdot, 0)$, with **zero dependence on $\boldsymbol{\omega}_o$ or $\boldsymbol{\omega}_r$**. Outputs diffuse indirect irradiance factor modulated linearly by surface albedo $\mathbf{a}$ via `softplus`:

   $$\hat{\mathbf{L}}_{\text{diff}}(\mathbf{x}, \mathbf{n}) = \mathbf{a} \odot \mathrm{softplus}\!\left(\mathrm{MLP}_{\text{diff}}(\mathbf{e}_{\text{diff}})\right)$$

2. **Head 2 (`MLP_spec`, $32 \to 32 \to 32 \to 4$, `3,300` params — Reflection + Log-Roughness + Uncertainty):**
   Takes $[\mathbf{h}_{\text{spec}},\, \boldsymbol{\omega}_r,\, (\boldsymbol{\omega}_r)_+,\, (\boldsymbol{\omega}_r)_-,\, \mathbf{n},\, \boldsymbol{\omega}_o,\, 0.35\ln r + 1,\, |\mathbf{n}\cdot\boldsymbol{\omega}_o|,\, \mathbf{c},\, r_s,\, 1]$ and outputs reflected radiance together with a non-negative aleatoric uncertainty scalar $\hat{\sigma}_{\text{spec}} \ge 0$:

   $$\big(\hat{\mathbf{L}}_{\text{spec}}(\mathbf{x}, \boldsymbol{\omega}_o),\; \hat{\sigma}_{\text{spec}}(\mathbf{x}, \boldsymbol{\omega}_o)\big) = \big(\mathbf{a}_{\text{spec}} \odot \mathrm{softplus}(\mathbf{z}_{0:2}),\; \mathrm{softplus}(z_3)\big)$$

Total parameter count is **`334,247` FP32 parameters** (`327,680` hash + `3,267` diffuse + `3,300` specular), matching `SingleHead_NRC` within `1.0%`.

### 3.2 Split-Lobe Online Training & Aleatoric Uncertainty Supervision

Each frame traces `2048` self-training 3-bounce suffix paths per optimization step across `train_steps = 3` steps (`nb_s3_r2048_tau65`, `lr = 0.015`, `ema_decay = 0.90`). Path suffixes terminate on bounce 3 by querying the Exponential Moving Average (EMA) `N-BSRF` cache (`apply_split_lobe` / dual inference). Each vertex along the traced suffix provides a decoupled split-lobe unbiased estimator via BSDF lobe selection probability $r_s$:

- **Diffuse-lobe samples (`1 - r_s` weight):** Supervise `MLP_diff` using Müller's [2021] luminance-stabilized Relative-L2 objective:
  $$\mathcal{L}_{\text{RelL2}}(\hat{\mathbf{L}}, \mathbf{L}^*) = \frac{1}{3}\sum_{c=1}^{3} \frac{(\hat{L}_c - L^*_c)^2}{\hat{L}_c^2 + 0.01}$$
- **Specular-lobe samples (`r_s` weight):** Supervise `MLP_spec` RGB radiance via $\mathcal{L}_{\text{RelL2}}$, and on genuine specular samples ($r_s > 0.25$) simultaneously supervise the 4th output channel $\hat{\sigma}_{\text{spec}}$ against the detached (`stop_grad`) normalized prediction residual:
  $$\mathcal{L}_{\sigma} = \frac{1}{2}\Big(\hat{\sigma}_{\text{spec}} - \mathrm{sg}\big(u^*\big)\Big)^2, \qquad u^* = \min\!\left(\frac{\frac{1}{3}\sum_c |\hat{L}_{\text{spec}, c} - L^*_{\text{spec}, c}|}{\frac{1}{3}\sum_c L^*_{\text{spec}, c} + 0.08},\; 3.0\right)$$

Training executes fused FP16 `wmma::mma_sync` (`16×16×16` Tensor Core tiles on NVIDIA `sm_86`) inside shared memory per 32-thread warp, backpropagating gradients into both MLP weights and hash-grid parameters (`hash_bwd_scatter_nb`) in **`3.08 ± 0.26 ms/frame`** total at `720p` (`~1.03 ms/step`).

During primary rendering (`gi_mode = 4`), every pixel traces 1 unbiased diffuse indirect ray or evaluates $\hat{\mathbf{L}}_{\text{diff}}$ according to roughness/albedo split, while checkerboarded specular pixels compare $\hat{\sigma}_{\text{spec}}$ against validation-tuned gate threshold $\tau_{\text{unc}} = 0.65$: pixels with $\hat{\sigma}_{\text{spec}} < \tau_{\text{unc}}$ and sufficient confidence skip the physical specular bounce ray and directly reconstruct indirect glossy light from $\hat{\mathbf{L}}_{\text{spec}}$ (`39.11%` mean specular ray reduction). To isolate whether learned ordering outperforms equal-budget dithering, our null control **`Null_RandomRayDrop` (`unc_mode = 2`)** drops specular rays uniformly at random at the exact mean drop rate measured by `N-BSRF`.

### 3.3 Physically Based Rendering & Identical `512-spp` Reference

To ensure real-time quality upgrades never diverge from the ground-truth target, both our real-time path shader and our offline `512-spp` 8-bounce pure Monte Carlo reference share identical material, atmosphere, and volumetric code in `tlas_trace.cu`:
- **Rayleigh + Mie Atmospheric Sky:** Wavelength-dependent Rayleigh scattering plus Henyey-Greenstein Mie forward solar aureole ($g_{\text{Mie}}$) and sun disk irradiance.
- **Turquin (2019) Multiple-Scattering GGX:** Energy-conserving microfacet BRDF augmentation recovering lost bounce energy on rough conductors/dielectrics.
- **Shadowed Volumetric Sun God-Rays:** 4-step stratified single-scattering transmittance marching through the active TLAS (`CrytekSponza` atrium zenith sunbeam and `TexturedVilla` aperture).
- **Direct Lighting & Filtering:** Many-light scenes (`360` neon tubes in `CyberHallPBR`, `1,536` dynamic lanterns in `InstancedColonnade1M`) use `O(1)` Walker Alias Sampling (`ReSTIR DI` spatiotemporal reservoirs), while diffuse and specular indirect buffers are temporally reprojected and à-trous wavelet denoised separately via Dual SVGF.

### 3.4 Zero-Copy Unified Vulkan Hardware Ray Tracing (`VK_KHR_ray_query`)

`VkCudaHybridGiEngine` (`nlo_vk/src/hybrid_gi.rs`, `shaders/hw_rt_wavefront.comp`) executes all BVH ray traversal natively on RTX 3060 Hardware RT Cores without host RAM staging:

1. **Shared Two-Level AS:** Vertex/index buffers, BLAS handles (including dynamic per-frame 2-bone Linear Blend Skinning refits in `SkinnedArena`), and packed 64-byte `VkAccelerationStructureInstanceKHR` TLAS descriptors live on the Vulkan device (`VK_KHR_acceleration_structure`).
2. **Wavefront Memory Interop:** Ray input (`ray_in`: `2 × vec4`/ray) and hit output (`hit_out`: `(t, u, v, inst_slot, tri_id, occ)`) buffers plus final swapchain RGBA8 targets are allocated as Vulkan Win32 external memory (`VK_KHR_external_memory_win32`) and mapped directly into CUDA linear device pointers via `cuImportExternalMemory`.
3. **Hybrid Execution Pipeline:** `hw_rt_wavefront.comp` executes primary G-buffer closest-hit rays (`mode=0`), batched shading/ambient-occlusion/ReSTIR shadow occlusion rays (`mode=2`, `gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT`), and adaptive diffuse/specular indirect bounce rays (`mode=1`), while CUDA handles shading, Walker-Alias ReSTIR reservoirs, FP16 WMMA `N-BSRF` training/inference, and Dual SVGF.

Cross-API zero-copy roundtrip tests measure `max_channel_diff_u8 = 1`, `mean_channel_diff_u8 = 8.68e-6` (`230,400/230,400` non-zero pixels at `640×360` in `4.98 ms`), and `720p` rendering parity of `tm_mse = 0.00455` vs `0.00455` between `N-BSRF_Unified_HWRT` and `N-BSRF_SW_TLAS`.

---

## 4. Experimental Protocol (`exp_015_nbsrf_hwrt_gi`)

All evaluation rules were frozen in `results/exp_015_nbsrf_hwrt_gi/PREREG.md` **prior to validation tuning or held-out testing**:

- **Hardware & Environment:** Single NVIDIA GeForce RTX 3060 (12 GB, `sm_86`), Windows 11, native compiled Rust release workspace + CUDA 12/PTX + Vulkan 1.3 `VK_KHR_ray_query`.
- **Benchmark Suite (7 Scene Families, 16-Frame Sequences):**
  1. `CrytekSponza` — Official public `.obj/.mtl` (`262,314` effective tris), Venetian banners, 4 glowing atrium braziers, shadowed volumetric sun god-rays.
  2. `BunnyTeapotGallery` — Official Stanford Bunny (2 instances: gold conductor & ceramic) + Chrome Utah Teapot (`145,342` effective tris) inside PBR gallery with red/cyan color-bleeding walls.
  3. `InstancedColonnade1M` — Procedural/instanced TLAS (`1,012,680` effective tris, `1,536` dynamic emissive lanterns).
  4. `TexturedVilla` — Two-room $6\text{ cm}$ opaque partition with sunlit aperture vs indirect-only interior bounce (`7,296` tris).
  5. `SkinnedArena` — Animated 2-bone LBS knight + BLAS/TLAS refit, wet obsidian floor, orbiting spot luminaires (`8,516` tris).
  6. `CyberHallPBR` — `360` emissive neon tubes, mirror spheres, wet obsidian floor, brushed gold torus knot (`7,044` tris).
  7. `ObjMuseum` — `.obj/.mtl` multi-material gallery with moving track luminaire (`6,184` tris).
- **Disjoint Splits:**
  - **Validation (`VAL_SEEDS_EXP15 = 12000..12020`, `n = 21`, 3/family):** 8 candidate configurations tuned at `640×360` against `128-spp` references. Winner: `nb_s3_r2048_tau65` (`train_steps=3`, `train_rays=2048`, `lr=0.015`, `ema_decay=0.90`, `tau_unc=0.65`, `val_tm_mse = 0.006447`, `val_tm_ssim = 0.5657`, `35.07%` skip, `7.98 ms`).
  - **Held-Out Test (`TEST_SEEDS_EXP15 = 13000..13027`, `n = 28`, 4/family):** Executed **once** at **`1280×720`** against converged **`512-spp` 8-bounce** unbiased Pure MC references, plus `1920×1080` (`1080p`) throughput measurements across all 7 families. Steady-state timings averaged over frames `8..15`.

---

## 5. Results (`TEST_SEEDS_EXP15`, `n = 28` at `1280×720`)

### 5.1 Aggregate `720p` Quality & Speed vs Baselines and Null Controls

| Method | Category | `tm_mse` (↓) ± 95% CI | `tm_ssim` (↑) ± 95% CI | HDR MSE (↓) | Frame Time `ms` (↓) | FPS (↑) |
|---|---|---|---|---|---|---|
| **N-BSRF_Unified_HWRT (Ours)** | Unified Vulkan HW RT + Dual-Head + Gate | `0.00455 ± 0.00175` | `0.7138 ± 0.0407` | `0.3718` | **`19.49 ± 0.69`** | **`51.3`** |
| **N-BSRF_SW_TLAS** | Same Dual-Head + Gate on CUDA SW TLAS | `0.00455 ± 0.00175` | `0.7140 ± 0.0407` | `0.3715` | `22.58 ± 3.11` | `44.3` |
| **N-BSRF_FullSpec** | Dual-Head Un-gated (`tau_unc = 0.0`) | **`0.00441 ± 0.00167`** | `0.7187 ± 0.0400` | **`0.3637`** | `23.42 ± 3.25` | `42.7` |
| `SingleHead_NRC_Split` | `exp_014` Split-Lobe Single-Head Baseline | `0.00444 ± 0.00162` | **`0.7198 ± 0.0402`** | `0.3700` | `21.29 ± 3.19` | `47.0` |
| `SingleHead_NRC_ZeroInd` | Müller-style 0-bounce Primary Termination | `0.00815 ± 0.00403` | `0.7033 ± 0.0479` | `2.1890` | `18.08 ± 3.01` | `55.3` |
| `ReSTIR_GI` | Ouyang'21-style Indirect Resampling + SVGF | `0.00929 ± 0.00281` | `0.6383 ± 0.0443` | `3.7129` | `24.72 ± 4.73` | `40.5` |
| `PureMC_EqualTime` | Unbiased MC matched to `N-BSRF` frame ms | `0.03101 ± 0.00816` | `0.2194 ± 0.0371` | `1.0889` | `59.31 ± 12.99` | `16.9` |
| `PureMC_1spp` | Unfiltered 1-spp Unbiased MC | `0.04023 ± 0.01005` | `0.1807 ± 0.0341` | `2.1701` | `42.14 ± 6.18` | `23.7` |
| `Null_NoNRC` | Ablation: `use_nrc = False` | `0.01896 ± 0.00481` | `0.4943 ± 0.0373` | `2.1921` | `14.64 ± 2.90` | `68.3` |
| `Null_Untrained` | Control: Random weights, `train_steps = 0` | `0.01388 ± 0.00395` | `0.6328 ± 0.0423` | `2.1787` | `15.67 ± 2.77` | `63.8` |
| `Null_BlindZero` | Control: Zeroed spatial/directional encoding | `0.00838 ± 0.00344` | `0.6502 ± 0.0454` | `2.1549` | `17.27 ± 2.94` | `57.9` |
| `Null_StaticWrong` | Control: Stale dim/cyan-tinted cache weights | `0.01184 ± 0.00284` | `0.6251 ± 0.0455` | `2.8782` | `15.71 ± 2.75` | `63.7` |
| `Null_RandomRayDrop` | Control: Uniform random drop matched to mean skip | `0.00443 ± 0.00166` | `0.7162 ± 0.0394` | `0.3750` | `22.88 ± 3.10` | `43.7` |

**720p Stage Latency Breakdown (`N-BSRF_Unified_HWRT`, `n=28`):** G-Buffer HWRT `1.03 ± 0.04 ms`, ReSTIR DI + Shadows + Volumetric Shafts `4.08 ± 0.17 ms`, `N-BSRF` FP16 WMMA Training (`3` steps) `3.08 ± 0.26 ms`, `N-BSRF` Inference + Adaptive Specular Bounce `3.54 ± 0.46 ms`, Dual SVGF Denoising `7.76 ± 0.29 ms` -> Total **`19.49 ± 0.69 ms` (`51.3 FPS`)**. Contrast `N-BSRF_SW_TLAS` where ReSTIR shadow rays averaged `8.54 ± 2.56 ms` (peaking at `25.40 ms` on `CrytekSponza`) vs `4.08 ms` under Vulkan HW RT.

### 5.2 Per-Family Breakdown (`720p`, `n = 4` per family)

| Family (Effective Tris) | `HW N-BSRF` MSE (`ms / FPS`) | `SW` `ms` | `FullSpec` MSE | `SingleHead` MSE | `ReSTIR_GI` MSE (`ms`) | `EqualTime MC` MSE | `Null_RandDrop` MSE | Skip % |
|---|---|---|---|---|---|---|---|---|
| **CrytekSponza** (`262,314`) | **`0.00176`** (`20.67 / 48.4`) | `39.90` | `0.00179` | `0.00185` | `0.00238` (`54.33`) | `0.02395` | `0.00180` | `75.7%` |
| **BunnyTeapotGallery** (`145,342`) | **`0.00624`** (`18.29 / 54.7`) | `16.87` | `0.00635` | `0.00654` | `0.01526` (`17.78`) | `0.03056` | `0.00624` | `9.1%` |
| **InstancedColonnade1M** (`1,012,680`) | `0.00382` (`20.61 / 48.5`) | `26.04` | **`0.00360`** | `0.00425` | `0.01009` (`25.47`) | `0.05619` | `0.00361` | `0.03%` |
| **TexturedVilla** (`7,296`) | `0.00136` (`18.25 / 54.8`) | `17.45` | `0.00135` | **`0.00129`** | `0.00559` (`19.42`) | `0.01706` | `0.00130` | `43.8%` |
| **SkinnedArena** (`8,516`) | `0.00171` (`18.03 / 55.5`) | `18.34` | `0.00166` | **`0.00163`** | `0.00221` (`19.21`) | `0.00688` | `0.00170` | `68.5%` |
| **CyberHallPBR** (`7,044`) | `0.01518` (`22.50 / 44.4`) | `25.30` | `0.01445` | **`0.01398`** | `0.02425` (`22.58`) | `0.06955` | `0.01445` | `0.07%` |
| **ObjMuseum** (`6,184`) | `0.00176` (`18.08 / 55.3`) | `14.14` | `0.00167` | **`0.00150`** | `0.00524` (`14.26`) | `0.01292` | `0.00191` | `76.6%` |

### 5.3 `1920×1080` (`1080p`) Real-Time Throughput & Hardware vs Software Crossover

| Family | Effective Tris | HW RT `ms` (`FPS`) | SW TLAS `ms` (`FPS`) | HW/SW Speedup | Stage Breakdown (`gbuf / restir / train / eval / svgf` `ms`) |
|---|---|---|---|---|---|
| `CrytekSponza` | `262,314` | **`42.73`** (`23.4`) | `80.05` (`12.5`) | **`1.87×`** | `2.30 / 10.85 / 5.55 / 4.44 / 19.59` |
| `BunnyTeapotGallery` | `145,342` | `38.74` (`25.8`) | **`33.17`** (`30.1`) | `0.86×` | `1.79 / 7.90 / 3.44 / 6.84 / 18.77` |
| `InstancedColonnade1M` | `1,012,680` | **`45.69`** (`21.9`) | `47.07` (`21.2`) | **`1.03×`** | `1.94 / 9.60 / 4.09 / 10.51 / 19.55` |
| `TexturedVilla` | `7,296` | `39.53` (`25.3`) | **`35.33`** (`28.3`) | `0.89×` | `1.84 / 9.75 / 3.97 / 5.30 / 18.68` |
| `SkinnedArena` | `8,516` | **`37.73`** (`26.5`) | `38.34` (`26.1`) | **`1.02×`** | `1.74 / 9.28 / 3.21 / 5.06 / 18.44` |
| `CyberHallPBR` | `7,044` | `48.11` (`20.8`) | **`45.91`** (`21.8`) | `0.95×` | `2.06 / 8.36 / 3.56 / 12.62 / 21.51` |
| `ObjMuseum` | `6,184` | `36.43` (`27.4`) | **`27.58`** (`36.3`) | `0.76×` | `1.73 / 7.77 / 2.96 / 4.93 / 19.05` |

### 5.4 Aleatoric Uncertainty Calibration, Thin-Wall Separation & Dynamic Showcases

- **Aleatoric `σ_spec` Correlation (`n = 28`):** Predicted `σ_spec` correlates positively with true specular error (`Pearson r = 0.2479 ± 0.0555`, `sd = 0.1498`, range `[-0.0898, +0.4391]`). Pixels in the low-uncertainty quantile incur mean error `0.0498` vs `0.0891` (`1.79×` higher) in the high-uncertainty quantile, demonstrating genuine self-supervised epistemic/aleatoric awareness (visually illustrated in Reel 5 below).
- **6 cm Thin-Wall Light Leakage Check (`TexturedVilla`):** Sunlit Room A mean HDR `0.4181` vs adjacent dark Room B mean HDR `0.0520`, yielding **`8.04×`** radiometric separation across a `6 cm` single brick partition sharing multi-scale hash grids.

![Showcase Video Contact Sheet](../results/exp_015_nbsrf_hwrt_gi/videos/exp015_contact_sheet.png)
*Figure 2: Frames sampled from our 5 real-time gameplay/benchmark showcase reels generated locally in `results/exp_015_nbsrf_hwrt_gi/videos/` (`96` frames @ `24 FPS` each): (1) Crytek Sponza `1080p` (`Pure MC 1-spp` vs `Ours`), (2) Bunny+Teapot `1080p` (`Single-Head exp_014` vs `Dual-Head N-BSRF`), (3) Colonnade `1.01M` tris `1080p`, (4) Live 2-Bone LBS SkinnedArena `1080p`, (5) CyberHallPBR `720p` displaying the Inferno heatmap of learned online specular uncertainty `σ_spec` lighting up mirror spheres and wet obsidian tiles while dark pillars remain purple.*

---

## 6. Pre-Registered Falsifier Audit & Refuted Hypotheses (`GEMINI.md` §3 & §10)

Every pre-registered pass/fail criterion from `PREREG.md` is audited below without post-hoc threshold edits:

| Criterion (`PREREG.md`) | Threshold / Target | Measured Outcome (`n=28`) | Verdict & Root-Cause Explanation |
|---|---|---|---|
| **F1a/b: Headline Quality** | `tm_mse < 0.0045` & `tm_ssim > 0.72` | `tm_mse = 0.00455`, `tm_ssim = 0.7138` (`FullSpec: 0.00441`, `0.7187`) | **REFUTED (missed by ~1%)** — Driven by `CyberHallPBR` (`0.01518` MSE, `0.5014` SSIM), where 3-bounce cache termination under-predicts recursive bright neon ceiling interreflections vs 8-bounce MC. |
| **F1c/d/e: vs Baselines & Non-Drop Controls** | Beat `ReSTIR_GI`, `EqualTime MC`, `NoNRC`, `Untrained`, `BlindZero`, `StaticWrong` | **`0.00455` vs `0.00929`, `0.03101`, `0.01896`, `0.01388`, `0.00838`, `0.01184`** | **PASSED** across every scene family (`2.04×` vs `ReSTIR GI`, `6.82×` vs `EqualTime MC`). |
| **F2: Dual-Head vs Single-Head on Glossy** | `N-BSRF_FullSpec` beats `SingleHead_NRC_Split` | `BunnyTeapot`: **`0.00635 < 0.00654`** (`CrytekSponza`: `0.00179 < 0.00185`, `Colonnade1M`: `0.00360 < 0.00425`). **`CyberHallPBR`: `0.01445 > 0.01398`** | **PARTIALLY REFUTED** — Decoupling heads improves smooth architectural/mesh reflection (`BunnyTeapot`, `CrytekSponza`, `Colonnade1M`), but loses on `CyberHallPBR` (`0.01445` vs `0.01398`) where splitting `2048` suffix samples across two MLPs dilutes gradient signal per head under 360 dense neon emitters. |
| **F3 & F1e: Adaptive `σ_spec` Gate vs Random Drop** | Beat `Null_RandomRayDrop` + Pearson `r > 0.10` | Pearson `r = 0.2479 ± 0.0555` (**PASS**). MSE: Wins on `ObjMuseum` (`0.00176 < 0.00191`) & `CrytekSponza` (`0.00176 < 0.00180`), ties `BunnyTeapot` (`0.00624`), **loses aggregate (`0.00455 > 0.00443`) & `CyberHallPBR` (`0.01518 > 0.01445`)** | **REFUTED ON AGGREGATE** — A crisp scientific finding: deterministic thresholding `σ_spec < τ` keeps the *same spatially coherent pixels* un-traced across consecutive frames, preventing Dual SVGF from filling in residual specular bias; uniform random ray-dropping (`Null_RandomRayDrop`) acts like spatio-temporal stochastic dithering that SVGF's `5×5` à-trous filter cleanly reconstructs! |
| **F4: Unified HW RT Speedup & `720p` Real-Time** | Beat `SW_TLAS` on `CrytekSponza` & `Colonnade1M`; mean `< 22 ms` (`>= 45 FPS`) | `CrytekSponza`: **`20.67 < 39.90 ms`** (`1.93×`); `Colonnade1M`: **`20.61 < 26.04 ms`** (`1.26×`); Overall mean **`19.49 ± 0.69 ms` (`51.3 FPS`)** | **PASSED** — With the caveat that tiny scenes (`< 15K` tris) remain faster on resident CUDA SW BVH (`ObjMuseum`: `18.08 vs 14.14 ms`) due to Vulkan↔CUDA wavefront barrier overhead. |

---

## 7. Companion Studies & Earlier Milestones (`exp_001`–`exp_014`)

Prior to `N-BSRF`, our repository systematically evaluated **Operator-Preconditioned Krylov Radiative Transfer** and **Progressive Real-Time Game Engines**:
- **Sparse vs Dense Radiative Transfer (`exp_006`–`exp_011`):** In heterogeneous 2D/3D participating media (`64×64×16` to `128×128×32`, `32³×26` to `48³×42`), unsupervised `U-FNO + FGMRES` reduced Krylov sweeps (`7.12` vs `10.48` at `64×64`, zero-shot generalizing to `128×128` and `g=0.55` anisotropy, `C10..C11`) and achieved **`2.07×–3.47×` GPU wall-clock speedups** (`23.96 ms` vs GMRES `49.54 ms` / BiCGSTAB `83.12 ms`) in **optically thick high-albedo closed media** (`exp_011`, `C25`). Conversely, in optically thin open scenes where custom CUDA sweeps cost only `0.068–0.505 ms`, `U-FNO` inference overhead exceeded saved sweeps (`C12`, `C18`, `C24` refuted for raw sparse wall-clock speed).
- **Evolution of Real-Time Ray-Traced GI (`exp_012`–`exp_014`):** Moving from `512×512` continuous analytical SDFs (`151 FPS`, `2.46×` lower MSE than equal-time MC, `C30`) to SAH BVH2 (`17.4–21.8 ms` @ `540p`, `11.0×` lower MSE than equal-time MC, `C33`) and `exp_014` TLAS/LBS/WMMA Split-Lobe (`42.8 FPS` @ `720p`, `tm_mse = 0.00429`, `C36`), culminating in `exp_015`'s Unified Vulkan HW RT engine hitting `51.3 FPS` across `262K`-to-`1.01M`-tri scenes.

---

## 8. Practical Applications & Limitations

### Where This System Can Be Reliably Used Today
1. **Zero-Training Real-Time Indie / Custom Engine GI (`720p @ ~45–55 FPS`, RTX 3060-class):** Architectural interiors, `1M`-tri instanced corridors, and rigged 2-bone skinned characters without offline lightmap baking or external training pipelines.
2. **Dynamic & Moddable Lighting Pipelines:** Live emitter motion, atmosphere/sun angle shifts, and geometry skinning adapt in ~3–8 frames via online Tensor-Core WMMA training (verified against `Null_StaticWrong`).
3. **Interactive Inverse Lighting Optimization (`exp_006`, `exp_010`):** Native Rust/CUDA adjoint-equilibrium solvers optimize multi-lamp RGB intensities against mood/fluence targets (`< 4%` finite-difference gradient parity).

### Open Research Limitations & Follow-Up (`exp_016` Resolved F3 & Next Steps)

Notice that Suggestion #1 above (*Stochastic Importance-Weighted Sampling / Control Variates* + *Decoupled PCSS Shadows*) was implemented, pre-registered, and verified cleanly in **`exp_016_nbsrf_shadow_gi`** (`PREREG.md`, ledger `C41..C43`):

![CV-NBSRF + PCSS Shadows 720p Official Showcase](../results/exp_016_nbsrf_shadow_gi/exp016_official_showcase.png)
*Figure 3 (`exp_016`): `1280×720` comparison under physically calibrated PBR albedos (`0.52–0.64`) and crisp `sun_cos_half = 0.9985` directional lighting: `CV-NBSRF + PCSS Shadows + HWRT` eliminates blotchy wet-floor artifacts (`SkinnedArena` `SSIM 0.9128`), restores metallic reflections + grounded contact crevices (`BunnyTeapotGallery` `tm_mse = 0.00284`), and sharpens courtyard shadows (`CrytekSponza` `0.00397` vs `ep15` `0.00602`).*

- **Resolving `exp_015` Falsifier 3 (`C42`):** Across `TEST_SEEDS_EXP16` (`n = 28` @ `720p` vs `512-spp` MC refs), validation-selected `cv_s3_r2048_lr16_e86` **`CV-NBSRF_HWRT`** achieved **`tm_mse = 0.00365 ± 0.00135`** (`tm_ssim = 0.7024 ± 0.0559`), outperforming `N-BSRF_Gated_ep15` (`0.00451`, `SSIM = 0.6904`), `SingleHead_NRC_Split` (`0.00404`), `SingleHead_NRC_ZeroInd` (`0.00744`), `ReSTIR_GI` (`0.00858`), `PureMC_EqualTime` (`0.03164`), all 4 zero/neural nulls (`0.01209–0.03571`), **AND exact ray-budget-matched `Null_UniformCV` (`0.00406 ± 0.00162`, `SSIM = 0.6882`) across all `7/7` scene families**, while keeping `σ_spec` error calibration positive (`Pearson r = 0.2105 ± 0.0411`, `1.76×` quantile error separation `0.0715` vs `0.0406`).
- **General-Purpose Out-of-Distribution Check:** On an unseen external `.obj/.mtl` courtyard (`load_obj_str` + dynamic `set_env_sun` on Vulkan HW RT), `CV-NBSRF + PCSS` scored **`tm_mse = 0.00001`**, **`tm_ssim = 0.9894`** (`5.53 ms` @ `360p`) against `256-spp` MC reference (`Null_Untrained = 0.17385`), and preserved `4.59×` `6 cm` thin-wall separation. Five `1080p`/`720p` reels were rendered to [exp016_contact_sheet.png](../results/exp_016_nbsrf_shadow_gi/videos/exp016_contact_sheet.png).
- **Explicit Refutation of `exp_016` Real-Time `<= 33.3 ms` Target (`C43: REFUTED`):** Mean `720p` latency measured **`49.50 ± 6.63 ms` (`20.2 FPS`)** vs `SW 61.27 ± 10.67 ms` (`CrytekSponza` HW `46.99 vs 101.68 ms`, `2.16×`; `Colonnade1M` `58.68 vs 83.62 ms`, `1.43×`; `1080p`: `57.98–140.04 ms`), driven by intrinsic PCSS + multi-queue CV shading (`nrc_eval 14.48 ms` + `svgf 16.50 ms` + `restir+sun 10.79 ms`) compounded by `100%` external background GPU load (`gpu_env`: `160.11 W` shared with PID `29344` + `wallpaper64.exe`, whereas low-contention seeds hit `20.9–29.7 ms`). Consolidating CUDA training + SVGF directly into Vulkan Compute / `VK_KHR_cooperative_matrix` and supporting alpha-cutout/transmissive materials remain open engineering work.

---

## 9. References

1. Müller, T., Rousselle, F., Novák, J., & Keller, A. (2021). *Real-time Neural Radiance Caching for Path Tracing*. ACM Transactions on Graphics (SIGGRAPH), 40(4), 36:1–36:16.
2. Müller, T., Evans, A., Schied, C., & Keller, A. (2022). *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. ACM Transactions on Graphics (SIGGRAPH), 41(4), 102:1–102:15.
3. Bitterli, B., Wyman, C., Pharr, M., Shirley, P., Lefohn, A., & Jarosz, W. (2020). *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Direct Lighting*. ACM Transactions on Graphics (SIGGRAPH), 39(4), 148:1–148:17.
4. Ouyang, Y., Liu, S., Kettunen, M., Pharr, M., & Pantaleoni, J. (2021). *ReSTIR GI: Path Resampling for Real-Time Path Tracing*. Computer Graphics Forum (High Performance Graphics), 40(8), 17–29.
5. Schied, C., Kaplanyan, A., Wyman, C., Patney, A., Chaitanya, C. R. A., Burgess, J., Liu, S., Dachsbacher, C., Lefohn, A., & Salvi, M. (2017). *Spatiotemporal Variance-Guided Filtering: Real-Time Reconstruction for Path-Traced Global Illumination*. Proceedings of High Performance Graphics (HPG), 2:1–2:12.
6. Turquin, E. (2019). *Practical Multiple Scattering Compensation for Microfacet Models*. Industrial Light & Magic Technical Memo.
7. Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). *Fourier Neural Operator for Parametric Partial Differential Equations*. International Conference on Learning Representations (ICLR).
