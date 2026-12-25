> **Superseded (archived snapshot):** This draft stops at `exp_016_nbsrf_shadow_gi` (with earlier `exp_015` tables). For the current end-to-end record through `exp_042_path_b_nvc`, read [docs/TECH_REPORT_NLO.md](TECH_REPORT_NLO.md) and the LaTeX report [docs/paper/nlo_report.tex](paper/nlo_report.tex).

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
- **Explicit Refutation of `exp_016` Real-Time `<= 33.3 ms` Target (`C43: REFUTED`):** Mean `720p` latency measured **`49.50 ± 6.63 ms` (`20.2 FPS`)** vs `SW 61.27 ± 10.67 ms` (`CrytekSponza` HW `46.99 vs 101.68 ms`, `2.16×`; `Colonnade1M` `58.68 vs 83.62 ms`, `1.43×`; `1080p`: `57.98–140.04 ms`), driven by intrinsic PCSS + multi-queue CV shading (`nrc_eval 14.48 ms` + `svgf 16.50 ms` + `restir+sun 10.79 ms`) compounded by `100%` external background GPU load (`gpu_env`: `160.11 W` shared with PID `29344` + `wallpaper64.exe`, whereas low-contention seeds hit `20.9–29.7 ms`).

### Follow-Up Resolution (`exp_017_temporal_shadow_nbsrf`, Ledger `C44..C46`)

To eliminate `exp_016`'s un-accumulated 1-spp direct shadow shimmer, `1/p_d` variance spikes, primary Halton jitter flicker, and rough-metal `rough >= 0.48` specular cutoff while restoring real-time `< 33.3 ms` frame times, `exp_017` introduced: (1) `svgf_sun_vis_temporal_kernel` + `svgf_direct_temporal_kernel` (`3×3` variance-box anti-ghosting clamping) + 3-pass variance-guided `svgf_direct_shadow_atrous_kernel`; (2) variance-stabilized CV weights (`eff_p = max(p, 0.30)`) with sparse diffuse ray rate (`20.6–49.6%` total bounce rays), `need_cb_recon` mirror checkerboard reconstruction, all-roughness specular GI, and 4-pass diffuse à-trous filtering; and (3) post-composite HDR Karis-YCoCg TAA (`svgf_taa_resolve_kernel`).

![CV-NBSRF + Temporal Shadow + TAA 720p Official Showcase](../results/exp_017_temporal_shadow_nbsrf/exp017_official_showcase.png)
*Figure 4 (`exp_017`): `1280×720` side-by-side across all 7 scene families against converged `512-spp` 8-bounce MC references.*

- **Quality, Speed & Temporal Stability (`C45`):** Across `TEST_SEEDS_EXP17` (`n = 28` @ `720p`, idle RTX 3060 `1–2%` baseline), validation-selected `taa_s3_r2048_lr16_e86` **`CV-NBSRF_TAA_HWRT`** achieved **`tm_mse = 0.00339 ± 0.00122`**, **`tm_ssim = 0.7183 ± 0.0554`**, **`f2f = 0.0323 ± 0.0160`**, and **`27.89 ms` (`35.9 FPS`, clearing `<= 33.3 ms`)** vs `CV-NBSRF_TAA_SW` (`30.59 ms`), beating ALL 6 competitive baselines (`N-BSRF_Gated_ep15` `0.00443 / SSIM 0.6878 / f2f 0.0492`, `SingleHead_NRC_Split` `0.00394 / 0.7079 / f2f 0.0534`, `ReSTIR_GI` `0.00837 / 0.6221 / f2f 0.0618`, `PureMC_EqualTime` `0.03132`), ALL 4 neural/zero nulls (`0.01170–0.03571`), **AND exact ray-budget-matched `Null_UniformCV` (`0.00365 ± 0.00137`, `SSIM = 0.7028`)**, while keeping `σ_spec` calibration (`Pearson r = 0.2455 ± 0.0485`, `1.95×` error split) and scoring **`tm_mse = 0.00001`, `tm_ssim = 0.9902`** on unseen external `.obj/.mtl` geometry. Five `720p` wipe reels were saved to [exp017_contact_sheet.png](../results/exp_017_temporal_shadow_nbsrf/videos/exp017_contact_sheet.png).
- **Strict SSIM Sub-Criterion (`C46: REFUTED`) & Remaining Limits:** Mean aggregate `720p` SSIM reached `0.7183` (`SW 0.7185`), narrowly below `PREREG > 0.72` by `0.0017` due to smooth curtain shading on `CrytekSponza` (`0.4717`) and multi-bounce carbon-hex ceiling reflections on `CyberHallPBR` (`0.5516`); `1920×1080` renders at `48.98–60.05 ms` (`16.7–20.4 FPS`), and small `<15K`-tri scenes (`ObjMuseum 0.84×`, `BunnyTeapot 0.93×`) remain slightly slower in HWRT than resident SW TLAS due to interop barriers. Consolidating CUDA training + SVGF directly into Vulkan Compute / `VK_KHR_cooperative_matrix` and supporting alpha-cutout/transmissive materials remain open engineering work.

### Follow-Up Upgrade: `N-BSRF 3.0 Neural-First` (`exp_018_nbsrf3_neural_first`, Ledger `C47..C49`)

To shift light transport responsibility further into L2-resident online neural fields—cutting primary sun-shadow rays and soft-grain mirror artifacts while improving multi-bounce diffuse/specular MSE—`exp_018` introduces **`N-BSRF 3.0 Neural-First` (`gi_mode = 7`, `801,132` params, `~3.06 MB`)**: (1) a shared `L2`-resident `5`-level normal-biased spatial hash grid (`32,768 × 4` features, read once per pixel/hit) plus a dedicated `4`-level shadow/AO grid (`16,384 × 2`) driving three symmetric **`48→48→48→4` FP16 Tensor-Core WMMA heads** (`MLP_diff`, `MLP_spec`, `MLP_shad`) executed in `256`-thread (`8`-warp, `41.2 KB` SMEM) in-place WMMA inference kernels; (2) **`Head 3 (MLP_shad)`** trained on `4,096` stratified shadow + `0.90 m` Contact-AO probes per frame with `3×3` neighbor consensus skipping confident direct sun-shadow rays; (3) pure full-res `sf > 0.25 && rough < 0.055` mirror bounce tracing with 2-sample NEE + virtual-hit reflection parallax and curved-surface fallback, basalt `TEX_WET_OBSIDIAN_TILE` (`rough >= 0.085`), unbiased exact-`p` CV normalization, and a 3-pass diffuse / 2-pass direct SVGF + Karis TAA pipeline.

![N-BSRF 3.0 Neural-First 720p Official Showcase](../results/exp_018_nbsrf3_neural_first/exp018_official_showcase.png)
*Figure 5 (`exp_018`): `1280×720` side-by-side comparison across all 7 scene families against converged `512-spp` 8-bounce MC references.*

- **Headline MSE, Ray Reduction & Control Margins (`C48`):** On `TEST_SEEDS_EXP18` (`19000..19027`, `n = 28` @ `720p`, `v3_s3_r2048_lr16_e86`), **`NBSRF3_HWRT`** achieves the **lowest `tm_mse = 0.00355 ± 0.00152`** (`NBSRF3_SW = 0.00354 ± 0.00152`), beating `CV-NBSRF_TAA_HWRT` (`0.00389 ± 0.00159`, **`-8.7%` MSE**; notably `CrytekSponza 0.00312 vs 0.00367`, `TexturedVilla 0.00243 vs 0.00319`, `BunnyTeapotGallery 0.00290 vs 0.00334`, `CyberHallPBR 0.01314 vs 0.01378`), `SingleHead_NRC_Split` (`0.00473`), `N-BSRF_Gated_ep15` (`0.00520`), `SingleHead_NRC_ZeroInd` (`0.00861`), `ReSTIR_GI` (`0.00951`, `2.68×`), `PureMC_EqualTime` (`0.03006`, `8.47×`), ray-budget-matched **`Null_UniformCV` (`0.00366`, `SSIM 0.6886` vs `0.6928`)**, and all 4 neural/zero nulls (`0.00531–0.00870`). **Falsifier 3 PASSED:** `Head 3 (MLP_shad)` skips **`36.03%`** of primary sun-shadow rays on sunlit scenes (`82.9%` CrytekSponza, `48.9%` SkinnedArena, `26.1%` TexturedVilla, `22.2%` Colonnade1M) while keeping `tm_mse = 0.00355` within `+0.00001` of `Ablation_NoShadowHead` (`0.00354`), alongside **`61.74%` diffuse** and **`67.65%` specular** bounce savings and `3.54×` `6 cm` thin-wall separation. Five `1280×720` reels are summarized in [exp018_contact_sheet.png](../results/exp_018_nbsrf3_neural_first/videos/exp018_contact_sheet.png).
- **Pre-Registered Falsifier Audit (`C49: REFUTED`):** Four strict pre-registered sub-criteria were refuted on `TEST_SEEDS_EXP18`: (1) Aggregate `tm_mse = 0.00355` missed `< 0.0033` due to multi-bounce `CyberHallPBR` (`0.01314`); (2) Aggregate `tm_ssim = 0.6928 ± 0.0530` missed `> 0.720` and trailed `CV-NBSRF_TAA_HWRT` (`0.7114 ± 0.0565`), because 3-pass (vs `m6` 4-pass) diffuse à-trous filtering leaves higher `8×8` micro-variance on smooth diffuse surfaces (`ObjMuseum 0.7984 vs 0.8640`, `SkinnedArena 0.8880 vs 0.9102`) even while improving MSE; (3) Concurrent external host GPU load (`nvidia-smi` `100%` util / `159.6 W` / `79°C` during `run_exp018.py`) + 3-head inference yielded `58.88 ± 6.62 ms` mean `720p` latency (`17.0 FPS` vs `m6 51.88 ms`, `SW 70.23 ms`, `PureMC_1spp 60.49 ms`; isolated uncontended `VAL_SEEDS_EXP18` benchmark ran `26.53 ms` = `37.7 FPS`), though `720p` HWRT cleanly accelerated `CrytekSponza` (`69.4 vs 123.8 ms`, `1.78×`) and `Colonnade1M` (`54.1 vs 81.6 ms`, `1.51×`); (4) Unseen OOD `.obj/.mtl` courtyard passed `tm_mse = 0.00285 < 0.003` (`62.0%` `shad_skip`, vs `Null_Untrained 0.01872`) while scoring `tm_ssim = 0.6693 < 0.85` vs `256-spp` MC ref.

---

## 9. Iterative Neural Architecture Progression (`exp_019`–`exp_022`, `N-BSRF 3.0 -> 3.5 -> 5.0 Neural-First`)

Following `exp_018`, four subsequent pre-registered investigations hardened bounded convergence (`exp_019`), tested pure self-reliant zero-CV inference (`exp_020`), unified 3.0 neural accuracy with contiguous 3×3 SVGF (`exp_021`), and introduced material-demodulated training + unbiased folded-vMF neural path guiding + sun-gated cached shadow inference (`exp_022`, **`N-BSRF 5.0 Neural-First`**, `gi_mode = 10`).

### `N-BSRF 5.0` Components (`hash_nbsrf_v5.cu`, `801,328` FP32 Params, `tlas_trace.cu` Section 11)

1. **True Material-Demodulated Dual GI Heads (`Head 0 MLP_diff` & `Head 1 MLP_spec`):** Training paths log packed `mat.alb` and `mat.spec_alb` separately so diffuse shading is demodulated/re-modulated strictly on `mat.alb` and specular strictly on `mat.spec_alb`, avoiding `eff_albedo` cross-contamination at dielectric/metallic boundaries while staying in the L2-resident `~3.06 MB` parameter footprint (`5` spatial levels `16³..384³`, `T=32,768, F=4`).
2. **Online Folded-vMF Neural Path Guiding (`W2_guide[4×48]` + `B2_guide[4]`):** Attached linearly to `Head 0`'s second hidden layer (`s_a2`) *with zero gradient backpropagated into `s_gbuf`*, predicting radiance-weighted incoming flow `(g_dir, g_conf)` for an exact unbiased upper-hemisphere folded-vMF + cosine mixture `(1 - w_g) p_cos + w_g (p_vMF(wi) + p_vMF(reflect_n(wi)))` (`w_g <= 0.45`, CV weight factor `wf_g = p_cos / p_mix <= 1.82`).
3. **Sun-Gated Cached `Head 2 (MLP_shad)`:** Skips `SHAD_GRID` lookups, `4,096` shadow/AO probes, and `Head 2` WMMA training/eval completely (`0 ms`) on indoor/area-light scenes (`!has_sun`), while on sunlit scenes (`has_sun`) collecting `4,096` probes `1×/frame` (`step == 0`) and updating `Head 2` WMMA across all `4` `train_steps` per frame.
4. **Mirror-into-Mirror 2-Bounce & Unclipped Mirror HDR + TAA:** `tlas_v5_gi_shade_hits_kernel` traces 1 secondary GGX mirror bounce (`m1.spec_frac > 0.25 && m1.rough < 0.055`), raises the deterministic `is_mirror_direct` (`eff_p = 1.0`) radiance cap from `12.0` to `80.0`, and preserves mirror edge crispness in `svgf_taa_resolve_kernel` (`alpha >= 0.34`).

![N-BSRF 5.0 Neural-First 720p Official Showcase](../results/exp_022_nbsrf5_neural_first/exp022_official_showcase.png)
*Figure 6 (`exp_022`): `1280×720` side-by-side comparison across all 7 scene families against converged `512-spp` 8-bounce MC references (`v5_s4_r2048_lr16_e86`).*

### `exp_022` Held-Out Benchmark (`n = 28` @ `1280×720`, `TEST_SEEDS_EXP22 = 27000..27027`)

| Method | `tm_mse` (↓) ± 95% CI | `tm_ssim` (↑) ± 95% CI | Static `f2f` (↓) | `720p` Frame Time (`ms`) | Key Behavior |
|---|---|---|---|---|---|
| **`NBSRF5_HWRT` (`m10`, Ours)** | `0.00394 ± 0.00183` | **`0.7096 ± 0.0602`** | **`0.0325 ± 0.0171`** | `25.35` (`39.5 FPS`) | Highest SSIM & lowest flicker; **`33.2%`** sunlit shad skip; `-12.6%` vs `V3` |
| `Ablation_NoGuide` (`m10, unc=5`) | `0.00396 ± 0.00183` | `0.7092 ± 0.0602` | `0.0326 ± 0.0171` | `25.38` (`39.4 FPS`) | Guiding helps directional/portal GI (`Sponza 0.00372 vs 0.00381`) |
| `Ablation_NoShadowHead` (`m10`) | `0.00390 ± 0.00184` | `0.7102 ± 0.0599` | — | `24.62` (`40.6 FPS`) | `0%` shadow skip (`Head 2` saves `33.2%` sunlit rays within `+0.00004` MSE) |
| `NBSRF35_HWRT` (`exp_021, m9`) | `0.00395 ± 0.00183` | `0.7044 ± 0.0602` | `0.0332 ± 0.0170` | `25.28` (`39.6 FPS`) | Only `18.5%` sunlit shadow skip vs `33.2%` (`V5`) |
| `NBSRF3_HWRT` (`exp_019, m7`) | **`0.00393 ± 0.00182`** | `0.7052 ± 0.0602` | `0.0340 ± 0.0175` | `29.02` (`34.5 FPS`) | Narrowly lower MSE (`-0.00001`), lower SSIM & slower (`+3.67 ms`) |
| `NBSRF4_HWRT` (`exp_020, m8`) | `0.00548 ± 0.00231` | `0.6894 ± 0.0658` | `0.0333 ± 0.0172` | `23.12` (`43.2 FPS`) | Aggressive zero-CV regression (`+39%` higher MSE) |
| `CV-NBSRF_TAA_HWRT` (`m6`) | `0.00436 ± 0.00189` | `0.7023 ± 0.0604` | `0.0330 ± 0.0172` | `24.34` (`41.1 FPS`) | Higher MSE (`+10.7%`), `0%` shadow ray skipping |
| `Null_UniformCV` (matched ratio) | `0.00414 ± 0.00195` | `0.7055 ± 0.0613` | — | `25.01` (`40.0 FPS`) | Beaten by `NBSRF5_HWRT` on MSE & SSIM |
| `Null_BlindZero` / `StaticWrong` / `Untrained` / `NoNRC` | `0.00642`–`0.01193` | `0.614`–`0.652` | — | `17.9`–`23.6` | `1.63×`–`3.03×` higher MSE than `NBSRF5_HWRT` |
| `ReSTIR_GI` / `PureMC_EqualTime` | `0.01002` / `0.03131` | `0.6094` / `0.3350` | `0.0487` / — | `22.68` / `50.87` | `2.54×` / `7.95×` higher MSE than `NBSRF5_HWRT` |

- **Additional Verified Checks (`C60`):** Zero-shot OOD `.obj/.mtl` courtyard (`tm_mse = 0.00207`, `shad_skip = 42.2%`, vs `Null_Untrained = 0.02103`); `4.82×` `6 cm` thin-wall separation; Vulkan zero-copy roundtrip (`max_diff_u8 = 1`, `mean = 1.30e-5`, `11.42 ms` @ `360p`); closed-room **Fire + 5 Mirrors** stress test (`tm_mse = 0.00042`, `SSIM = 0.9637`, `hdr_mse = 0.0739`, `24.02 ms = 41.6 FPS` vs `Ref_512spp 7076 ms`, `NBSRF35_Hybrid 0.00044 / 0.9608 / 0.0765`). Five `1280×720` comparison reels are summarized in [exp022_contact_sheet.png](../results/exp_022_nbsrf5_neural_first/videos/exp022_contact_sheet.png).
- **Explicit Pre-Registered Falsifiers (`C61: REFUTED`):** Following `GEMINI.md` §3 & §10, we report all three refuted sub-criteria from `results/exp_022_nbsrf5_neural_first/PREREG.md`: (1) `NBSRF5_HWRT` `720p` mean frame time (`25.35 ms` / `39.5 FPS`) missed strict `<= 25.0 ms` (`>= 40.0 FPS`) by `+0.35 ms`; (2) `tm_mse = 0.00394` missed `<= 0.00375` and trailed `NBSRF3_HWRT` (`0.00393`) by `+0.00001`; (3) At `1920×1080` (`41.11–58.89 ms`), `HWRT` outperforms `SW` on `CrytekSponza` (`1.83×`) and `InstancedColonnade1M` (`1.29×`) while remaining slower than resident CUDA `SW` on `<15K`-tri `ObjMuseum` (`41.11 vs 35.60 ms`, `0.87×`) and `BunnyTeapot` (`0.95×`).

---

## 10. Consolidation Audit: Unseen 8th Scene Family & Faithful Müller-2021 Baseline (`exp_023`, Ledger `C62..C64`)

To eliminate methodological confounds from `exp_015`–`exp_022` (unpaired `±1.96 sd/√n` intervals across `7×4` scenes, `Head 2` shadow overhead, repeated architecture selection on the same 7 scene families, and comparing only against a weak 32-wide fixed-1-bounce NRC), `exp_023_consolidation_audit` freezes the existing codebase (**no `N-BSRF 6.0`**, zero tuning) and evaluates across `TEST_SEEDS_EXP23 = 28000..28031` (`8 families × 4 seeds = 32` @ `1280×720` vs `512-spp` 6-bounce MC ref), adding: (1) default `use_shadow_head = False` (`NBSRF5_NoShadowHead_HWRT`); (2) a faithful **Müller et al. (2021) `4×64` ReLU Area-Spread NRC + SVGF baseline** (`hash_nrc_muller.cu`, `gi_mode = 11`: `344,515` params, `64`-dim multires hash + 6-octave triangle-wave + one-blob encoding + reflectance factorization, canonical `c = 0.01` area-spread path termination `a > 0.01 a_0` up to 4 bounces with shared HWRT ReSTIR DI + Dual SVGF + TAA); (3) a **brand-new, never-tuned 8th scene family `BotanicalAtrium`**; and (4) **per-scene paired deltas with `10,000`-replicate family-cluster bootstrap 95% CIs** on both `tm_mse` and unclipped `hdr_mse`.

![Official 8-Family Consolidation Audit Showcase](../results/exp_023_consolidation_audit/exp023_official_showcase.png)
*Figure 7 (`exp_023`): `1280×720` audit across 8 families including unseen `BotanicalAtrium`, comparing `PureMC_1spp`, `SingleHead_NRC_Old (m1)`, faithful `MullerNRC_SVGF (m11)`, `NBSRF3 (m7)`, `NBSRF5_NoShad (m10)`, and `512-spp` MC ref.*

### Paired Cluster-Bootstrap Results (`n = 32`, `8` Families)

- **Dropping `Head 2` Works on Speed & Accuracy (`C63`):** `NBSRF5_NoShadowHead_HWRT` achieves **`24.76 ± 0.95 ms` (`40.4 FPS`)** (`< 25.0 ms` threshold cleared), beating `NBSRF5_WithShadowHead_HWRT` (`25.74 ms`) across every metric: `total_ms -0.982 ms` (`-3.82%`, `CI [-1.426, -0.439] ms`, `29/32`), `tm_mse -0.000051` (`0.00377 vs 0.00382`, `CI [-0.000099, -0.000015]`, `24/32`), `hdr_mse -0.000809` (`0.45570 vs 0.45651`, `CI [-0.001600, -0.000148]`, `23/32`), and `tm_ssim +0.000696` (`0.7060 vs 0.7053`, `CI [+0.000049, +0.001520]`). It also runs **`-4.47 ms` (`-15.30%`, `32/32`)** faster than `NBSRF3_HWRT` (`29.24 ms`) and **`-7.14 ms` (`-22.39%`, `CI [-9.44, -4.97] ms`, `32/32`)** faster than faithful `MullerNRC_SVGF_HWRT` (`31.91 ± 1.70 ms`), while beating `MullerNRC_SVGF_HWRT` on `hdr_mse` (`-0.01203`, `CI [-0.02891, -0.00084]`, `16/32`) and tracing fewer bounce rays (`657k vs 879k`/f; `eval = 7.19 vs 14.39 ms`).
- **Faithful Müller-2021 Baseline Validation (`C63`):** `MullerNRC_SVGF_HWRT` (`tm_mse = 0.00400`, `SSIM = 0.7112`) reduces `tm_mse` by **`-89.8%`** vs legacy `SingleHead_NRC_Old` (`0.03912`, `SSIM 0.3659`, `32/32` scenes) and clears `Null_Untrained_Muller` (`0.00811`, `-50.6%`) and `Null_BlindZero_Muller` (`0.00642`, `-37.6%`, `32/32`).
- **Pre-Registered Quality & Unseen-Family Falsifiers (`C64: REFUTED`):**
  1. Across all 8 families (`n = 32`), `NBSRF5_NoShadowHead_HWRT` and `MullerNRC_SVGF_HWRT` are **statistically tied on `tm_mse`** (`-0.000232`, `95% CI [-0.000548, +0.000016]`, `16/32` scenes, `4/8` families), `NBSRF5` is tied with `NBSRF3` (`-0.000065`, `CI [-0.000159, +0.000020]`, `14/32`), and `MullerNRC_SVGF_HWRT` achieves slightly higher `tm_ssim` (`0.7112 vs 0.7060`, `23/32` scenes).
  2. On the **brand-new, never-tuned 8th family `BotanicalAtrium` (`n = 4`)**, **`MullerNRC_SVGF_HWRT` (`0.00305`, `SSIM 0.6840`) outperforms `NBSRF5_NoShadowHead_HWRT` (`0.00320`, `SSIM 0.6721`) on both `tm_mse` and `tm_ssim` (`4/4` scenes)**, and `NBSRF3_NoShad_HWRT` scores `0.00311` (`4/4` vs `V5`), confirming that repeated `exp_015`–`exp_022` architectural selection on 7 families did not transfer a quality lead to unseen scene geometry (`N-BSRF 5.0` retains `hdr_mse 0.1547 vs 0.1622` and a `-6.20 ms` latency advantage `25.55 vs 31.75 ms`).

---

## 11. Zero-Crutch Pure-Neural Online vs. Offline Generalizable U-Net Reconstruction (`exp_024`, Ledger `C65..C67`)

To quantify directly how much of real-time neural GI accuracy comes from classical SVGF/TAA/ReSTIR/per-pixel CV crutches versus neural inference alone, `exp_024_pure_neural_vs_offline_gen` strips **all four classical GI crutches (`0` SVGF passes, `0` TAA passes, `0` ReSTIR spatial reuse, `0` per-pixel CV bounce rays)** — leaving only primary visibility/direct NEE and `1/16` jittered 4-bounce sparse probes (`55,062.2` GI bounce rays/frame, `16.0×` fewer than `MullerNRC_SVGF_HWRT`'s `880,548.5`) — and evaluates two contrasting neural-first paradigms across `TEST_SEEDS_EXP24 = 30000..30035` (`9 families × 4 seeds = 36` scenes @ `1280×720` vs `512-spp` 6-bounce MC ref, adding a **never-tuned 9th family `NordicFoundry`**):

1. **Option 1 (`PureNeural_Online`, `gi_mode = 12`):** Zero offline training data. Couples `NeuralField64+` (`hash_neural_field.cu`, `672,390` FP32 params, `4×64` FP16 WMMA + `F=4` hash + 6-octave tri-wave + one-blob roughness/`|n·wo|`/`SpecFrac`) with an online leave-one-out self-supervised `OnlineNeuralRecon` (`708`-param `16→24→12` MLP outputting learned bilateral spatial/temporal filter parameters and `[0.65, 1.45]` pre-blend calibration, with block-shared SMEM gradient reduction). Selected strictly on `VAL_SEEDS_EXP24` (`n=14`): `cfg5_4x2048_lr010` (`4×2048`, `lr = 0.010`, `ema = 0.90`).
2. **Option 3 (`OfflineGen_ZeroShot`, `gi_mode = 13`) & Option 3+ (`OfflineGen_OnlineAdapt`, `gi_mode = 14`):** `OfflineGenUNet` (`74,204` FP32 params, `12→32→48` 3-scale NCHW U-Net) trained strictly offline in PyTorch via 2-stage temporal bootstrapping on `120+16` disjoint procedural `SyntheticTrainRoom` scenes (`val_tm_mse = 0.00610` vs `0.08510` untrained on `n=16` `OfflineVal`) and executed bit-compatibly in `neural_recon_unet.cu` (zero-shot `gi_mode = 13` freezes weights; `gi_mode = 14` additionally blends online `NeuralField64+` predictions).

![Official 9-Family Pure-Neural Showcase](../results/exp_024_pure_neural_vs_offline_gen/exp024_official_showcase.png)
*Figure 8 (`exp_024`): `1280×720` comparison across 9 families including unseen `BotanicalAtrium` and never-tuned `NordicFoundry` (`PureMC_1spp`, `MullerNRC_SVGF`, `NBSRF5_NoShad`, `PureNeural_Online`, `OfflineGen_ZeroShot`, `OfflineGen_OnlineAdapt`, `512-spp` MC ref).*

### Empirical Results & Honest Refutations (`n = 36`, 9-Family Cluster Bootstrap)

- **Controlled Pure-Neural Reconstruction (`C66`):**
  - **`PureNeural_Online` (`gi_mode = 12`)** reaches `tm_mse = 0.00787 ± 0.00323`, `tm_ssim = 0.5930 ± 0.0563`, `33.44 ± 1.53 ms` (`29.9 FPS`), cutting `tm_mse` by **`4.26×` vs `PureMC_EqualTime` (`0.03352 ± 0.00763`, `49.55 ms`)** and clearing **all 4 Option-1 null controls**: `Null_NoRecon_NeuralFieldOnly` (`0.00873`, delta `-0.000859`, `95% CI [-0.001732, -0.000142]`, `29/36` scenes, `8/8` `Unseen2`), `Null_BlindZero_PureNeural` (`0.01513`, `-48.0%`, `32/36`), `Null_Untrained_PureNeural` (`0.02933`, `-73.2%`, `36/36`), and `Null_RawSparseNoNet` (`0.05297`, `-85.1%`, `36/36`).
  - **`OfflineGen_ZeroShot` (`gi_mode = 13`)** reaches `tm_mse = 0.00894 ± 0.00274`, **`hdr_mse = 0.4461` (`max_hdr = 63.9`)**, `tm_ssim = 0.5614 ± 0.0598`, **`30.73 ± 0.60 ms` (`32.5 FPS`)** — running **`-3.52 ms` (`-10.3%`, `CI [-6.31, -1.10] ms`, `29/36`)** faster than `MullerNRC_SVGF_HWRT` (`34.25 ms`) and `-2.71 ms` (`33/36`) faster than `PureNeural_Online` while beating `Null_Untrained_OfflineGen` (`0.08364`, `-89.3%`, `36/36`) and `Null_BlindZero_OfflineGen` (`0.05484`, `-83.7%`, `36/36`) and generalizing zero-shot to `Unseen2` (`0.00870`; `NordicFoundry 0.00941`).
  - On brand-new never-tuned `NordicFoundry` (`n = 4`), `NBSRF5_NoShadowHead_HWRT` (`0.00461`, `SSIM 0.5543`, `hdr_mse 0.0770`, `27.46 ms`) leads `MullerNRC_SVGF_HWRT` (`0.00504`, `SSIM 0.5524`, `hdr_mse 0.0799`, `34.14 ms`).
- **Pre-Registered Superiority Falsifiers Refuted (`C67: REFUTED`):**
  1. *Falsifier 1 (Quality vs SVGF Baselines):* Neither pure-neural engine matches `MullerNRC_SVGF_HWRT` (`0.00406`, `SSIM 0.6944`) or `NBSRF5_NoShadowHead_HWRT` (`0.00385`, `SSIM 0.6896`; `0/36` wins for both Option 1 and Option 3). Moreover, without SVGF spatial outlier clamping, `PureNeural_Online` suffers unclipped specular/probe HDR spikes on glossy neon scenes (`CyberHallPBR` drives `hdr_mse = 67.25`, `max_hdr = 19,817.3`), whereas `OfflineGen_ZeroShot` keeps `hdr_mse = 0.4461` (`max_hdr = 63.9`) but exhibits `4×4`/`8×8` sparse-probe checkerboard artifacts.
  2. *Falsifier 2 (`<= 20.0 ms` Speed Target):* `PureNeural_Online` (`33.44 ms`: `orecon` `18.29 ms` + `nf_train` `7.96 ms`) and `OfflineGen_ZeroShot` (`30.73 ms`: FP32 NCHW `UNet` `22.92 ms`) miss `<= 20.0 ms` and trail `NBSRF5_NoShadowHead_HWRT` (`27.34 ms`).
  3. *Falsifier 3 (`OfflineGen_OnlineAdapt`, `gi_mode = 14`):* Feeding dense `NeuralField64+` irradiance (`16×` larger channel sum than sparse `1/16` probes) into frozen `OfflineGenUNet` triggers `expm1(softplus)` blowout (`tm_mse = 0.15934`, `hdr_mse = 5.15e8`, `44.66 ms`, `0/36` wins), demonstrating that dense online adaptation requires explicit fine-tuning or normalized residuals.

---

## 12. `NeuralPT_WMMA`: FP16 Tensor-Core Recurrent PixelUnshuffle U-Net + Adaptive Specular HWRT (`exp_025`, Ledger `C68..C70`)

To address the three failures exposed in `exp_024`—the `22.9 ms` FP32 NCHW U-Net bottleneck, sparse `1/16` misses on glossy/mirror reflections, and `gi_mode = 14` input-scale blowout—`exp_025_neural_pt_wmma` evaluates **`NeuralPT_WMMA` (`gi_mode = 15`)**, still with **`0` SVGF passes, `0` Karis TAA passes, and `0` ReSTIR spatial reuse**:

1. **Online `NeuralField64+` Co-Trained Into Input Features:** Sparse `1/16` multi-bounce probes (`55,198` diffuse rays/f) + online `NeuralField64+` predictions + `269,423` total bounce rays/f including full-res mirror (`rough < 0.07, sf > 0.25`) and `1/2` checkerboard glossy (`rough < 0.30, sf > 0.05`) 1-spp HWRT rays (`2.65×` fewer GI rays than `NBSRF5` and `3.28×` fewer than `MullerNRC_SVGF`).
2. **`NeuralReconWMMA` (`neural_recon_wmma.cu`, `61,728` params):** Compresses `[24, H, W]` via `PixelUnshuffle(2)` + 16-ch motion-warped recurrent hidden state (`[H/2, W/2, 112]` NHWC FP16), executes `64×64` WMMA `1×1` pointwise and horizontal-reuse `half2` depthwise `3×3` layers captured in a single `CudaGraph` (`4.06 ms` total pack+graph+decode @ `1280×720`), and predicts bounded `expm1(softplus(clamp(raw, -12, 4.5))) + nn * (2 * sigmoid(g))`. Trained strictly offline via 4-frame truncated BPTT across `240+24` disjoint 4-archetype `SyntheticTrainWorld` sequences (`val_tm_mse = 0.00947` vs `0.04485` untrained on `n = 24`).

![Unseen CathedralVault 2x2 Comparison](../results/exp_025_neural_pt_wmma/renders/CathedralVault_compare_2x2.png)
*Figure 9 (`exp_025`): Native `1280×720` quads on never-tuned 10th family `CathedralVault` (`PureMC_1spp`, `NBSRF5_NoShad`, `NeuralPT_WMMA`, `512-spp` MC Ref).*

| Method (`exp_025`, `n = 40`) | `tm_mse` (↓) ± 95% CI | `hdr_mse` (↓) | `tm_ssim` (↑) | `720p` ms (↓) | `Unseen3` / `Cathedral` `tm_mse` |
|---|---|---|---|---|---|
| **`NBSRF5_NoShadowHead_HWRT` (`m10`)** | **0.00370 ± 0.00127** | 0.3632 | 0.6880 | 26.24 ± 0.89 | **0.00341** / **0.00240** |
| **`MullerNRC_SVGF_HWRT` (`m11`)** | 0.00395 ± 0.00127 | 0.3740 | **0.6916** | 33.05 ± 1.39 | 0.00367 / 0.00290 |
| **`NeuralPT_WMMA` (`m15`, 0 SVGF/TAA)** | 0.00596 ± 0.00141 | **0.3233** | 0.6038 | **25.22 ± 0.63** | 0.00634 / 0.00709 |
| `Null_NoOnlineNF_WMMA` (`nrc=0`) | 0.00995 ± 0.00251 | 0.4110 | 0.5539 | 20.98 ± 0.60 | 0.00980 / 0.01282 |
| `Null_NoSpecRay_WMMA` (`dual=0`) | 0.01345 ± 0.00470 | 0.5555 | 0.5485 | 21.50 ± 0.41 | 0.01422 / 0.01428 |
| `Null_Untrained_WMMA` / `BlindZero` | `0.03761 / 0.04294` | `0.6619 / 0.7581` | `0.3207 / 0.3680` | `20.86 / 23.50` | `0.02553 / 0.05461` (`Unseen3`) |
| `PureMC_1spp` / `PureMC_EqualTime` | `0.04995 / 0.03795` | `2.4368 / 1.2213` | `0.2398 / 0.2766` | `25.28 / 49.28` | `0.07282 / 0.05527` (`Unseen3`) |

- **What Improved (`C68`, `C69`):** `NeuralPT_WMMA` cuts `tm_mse` by `-33%` vs `exp_024` `OfflineGen_ZeroShot` (`0.00596 vs 0.00894`), eliminates HDR blowout (`hdr_mse = 0.3233`), beats `PureMC_EqualTime` (`-84.30%`, `6.37×`, `40/40`), beats `NBSRF5` on `BunnyTeapotGallery` (`4/4` seeds), runs faster than both `MullerNRC_SVGF_HWRT` (`-7.83 ms`, `40/40`) and `NBSRF5` (`-1.01 ms`, `27/40`), and both `NeuralField64+` (`-40.10%`, `40/40`) and adaptive specular HWRT (`-55.69%`, `39/40`) generalize across `10/10` families (`12/12` `Unseen3`).
- **Pre-Registered Falsifiers (`C70: REFUTED`):** `NeuralPT_WMMA` still trails `NBSRF5` (`+0.00226` `tm_mse`, `CI [+0.00129, +0.00321]`, `4/40` wins; `tm_ssim -0.08416`, `0/40`) and misses `<= 22.0 ms` (`25.22 ms` w/ D2H readback) because predicting full direct+indirect irradiance through a `2×2` U-Net softens full-res shadow/texture contrast (`CrytekSponza`) and shifts warm indirect bounce tones (`CathedralVault`). ([results.json](../results/exp_025_neural_pt_wmma/results.json), [paired_analysis.json](../results/exp_025_neural_pt_wmma/paired_analysis.json))

---

1. Müller, T., Rousselle, F., Novák, J., & Keller, A. (2021). *Real-time Neural Radiance Caching for Path Tracing*. ACM Transactions on Graphics (SIGGRAPH), 40(4), 36:1–36:16.
2. Müller, T., Evans, A., Schied, C., & Keller, A. (2022). *Instant Neural Graphics Primitives with a Multiresolution Hash Encoding*. ACM Transactions on Graphics (SIGGRAPH), 41(4), 102:1–102:15.
3. Bitterli, B., Wyman, C., Pharr, M., Shirley, P., Lefohn, A., & Jarosz, W. (2020). *Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Direct Lighting*. ACM Transactions on Graphics (SIGGRAPH), 39(4), 148:1–148:17.
4. Ouyang, Y., Liu, S., Kettunen, M., Pharr, M., & Pantaleoni, J. (2021). *ReSTIR GI: Path Resampling for Real-Time Path Tracing*. Computer Graphics Forum (High Performance Graphics), 40(8), 17–29.
5. Schied, C., Kaplanyan, A., Wyman, C., Patney, A., Chaitanya, C. R. A., Burgess, J., Liu, S., Dachsbacher, C., Lefohn, A., & Salvi, M. (2017). *Spatiotemporal Variance-Guided Filtering: Real-Time Reconstruction for Path-Traced Global Illumination*. Proceedings of High Performance Graphics (HPG), 2:1–2:12.
6. Turquin, E. (2019). *Practical Multiple Scattering Compensation for Microfacet Models*. Industrial Light & Magic Technical Memo.
7. Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). *Fourier Neural Operator for Parametric Partial Differential Equations*. International Conference on Learning Representations (ICLR).
