# Building a Real-Time Neural Global Illumination Engine: What Worked, What Failed, and Why

**Neural Light Optimizer (NLO-GI) Technical Report (`exp_001` through `exp_042`)**
**Author:** Shivam Prajapati (`sprajapati@upei.ca`), Independent Researcher · BSc Computer Science, University of Prince Edward Island (April 2026)
**Hardware:** Single NVIDIA GeForce RTX 3060 (12 GB, `sm_86`) · **Codebase:** Rust, native CUDA PTX/CUBIN, Vulkan 1.3 (`VK_KHR_ray_query`) · **Claims ledger:** [CLAIMS.md](CLAIMS.md) (123 claims: 49 `REFUTED`, 44 `OBSERVED`, 20 `IMPLEMENTED`, 5 `CONTROLLED`, 3 `GENERALIZES`, 2 `REPRODUCED`)

> **About this report.** This document records 53 experiment directories in chronological order, from 2D radiative-transfer grids to a live 720p hardware ray-tracing engine with zero offline training datasets and zero baked lightmaps. Every number comes directly from saved `results/*/results.json` or `SUMMARY.md` artifacts in this repository. Where a hypothesis failed or a bug slipped into a run, we report it right beside the win.

---

## Plain-English Summary

Real-time ray tracing faces an awkward trade-off. Casting one or two light rays per pixel is fast, yet leaves images speckled with noise. Casting 500 or 2,000 rays per pixel looks clean, yet takes seconds per frame. Most game engines bridge that gap with denoising filters, smart ray reuse, or large neural networks trained offline on studio datasets.

We wanted to know how far an engine could go with **zero offline data and zero baked lightmaps**: only physics equations, hardware ray tracing, and small networks trained live on the scene currently on screen.

Across 42 numbered experiments on a single consumer RTX 3060 at 1280×720, three clear findings held up:

1. **An online neural radiance cache earns its keep on multi-bounce lighting.** Our `N-BSRF 5.0` cache (a small normal-biased multiresolution hash grid paired with two 48-wide Tensor-Core MLPs trained live on short bounce paths) cuts `tm_mse` by 36.1% over zeroing the cache (`Null_BlindZero`, 40/40 scenes in `exp_040b`). In `exp_040b`, `W12_s2_Chkr` runs in 23.89 ms internal (22.32 ms on 4 unseen `.obj/.mtl` scenes) and beats our `ReBLUR_Fixed_MIS` baseline (28.42 ms) on both speed (40/40) and all four image metrics on the internal 40-scene suite.
2. **Every attempt to replace the spatial denoiser with a neural network lost to simple math.** U-Nets, `OnlineKPN`, `KPCN-WMMA`, and a `NeDO`-inspired conductance MLP either blurred shadows, cost extra milliseconds for under 0.1% gain, or both. What actually moved image quality forward were bug fixes and physics fixes: ReSTIR MIS balance, fixing missing rough-metal emissive reflections, switching from Karis-space TAA to linear-HDR TAA, raising bounce ray coverage using Vulkan HWRT, lowering eight legacy GGX roughness clamps from 0.012 to 0.001, and discovering (through a 2×2 confound check) that filtering total radiance (`NoSplit`) beat split-residual filtering.
3. **Replacing short binary shadow rays with an online neural visibility cache (`Path B`) works mathematically but loses on RTX 3060 clock time.** In `exp_042`, `PathB_NVC_Both` replaced 37.7% of ReSTIR spatial shadow rays and 22.3% of bounce NEE shadow rays (58.9% in `PathB_NVC_RS`) and beat ray-budget-matched uniform random skipping (`Null_NVC_UniformSkip`) on all four quality metrics. Yet it ran 1.192 ms slower than `PathA_u18_CompactRS` (0/40) and 0.811 ms slower than a plain hash table without an MLP (0/40). On dedicated RT Cores, short shadow rays are already cheap enough that FP32 hash+MLP queries cost more time than they save.

Two selectable paths remain wired into the live swapchain viewer (`nlo_cli --vk-live`): **Path A** (default, faster and higher quality) and **Path B** (online NVC, labeled `C123` for RTX 3060 speed).

![Path A vs Path B real-time architecture](figures/chart_pipeline_arch.png)

### How to Read This Report

Every chapter works on two tracks. The main text sticks to plain language: what we tried, what broke, what the images looked like, and why we changed course. If you want exact equations, pseudocode, or small numerical checks, open the collapsible technical boxes in Section 7.

---

## 1. The Rules & How We Kept Ourselves Honest

Early graphics experiments are easy to fool yourself on. You can tweak a threshold after peeking at a test image, compare your renderer to a sloppy baseline, or celebrate a 0.0001 error drop that sits inside noise. To keep our results honest, we adopted a written rulebook (`GEMINI.md`) and automated checks (`.integrity/run_gates.py`).

- **Pre-registration (`PREREG.md`).** All 53 experiment directories contain a `PREREG.md` written before running the test script, naming the headline metric, the falsifier that would reject the claim, and the disjoint seeds.
- **Null controls on every claim.** Whenever we asked "is this component helping?", we tested the dumbest alternative that could produce the same effect: zeroing the neural cache (`Null_BlindZero`), freezing weights at initialization (`Null_Untrained`), dropping rays uniformly at the same rate (`Null_UniformCV` / `Null_NVC_UniformSkip`), or removing the MLP (`Null_NVC_HashOnly`).
- **Paired family-cluster intervals.** Forty views across 10 scene families are not 40 independent scenes. Starting in `exp_022`/`exp_023`, paired scripts report exact shot wins (`/40`), family wins (`/10`), and 10,000-sample family-cluster bootstrap 95% confidence intervals.
- **In-engine baselines:** `ReBLUR_Fixed_MIS` (`m17`, after Zhdan 2021), `MullerNRC_SVGF_HWRT` (`m11`, after Müller et al. 2021), and `ReSTIR_GI` (after Ouyang et al. 2021) are faithful in-engine CUDA re-implementations, not official NVIDIA NRD SDK or vendor binaries. All arms share the same scene loader, hardware, and reference pipeline.
- **Evidence tags that mean what they say:**
  - `IMPLEMENTED`: code exists and unit/parity tests passed.
  - `OBSERVED`: seen in a run or suite that has fewer than 20 independent families or carries caveats like `git_dirty = True`.
  - `REPRODUCED`: held across at least 20 independent seeds with metadata on a frozen protocol.
  - `CONTROLLED`: `REPRODUCED`, and every applicable null control and baseline failed to match it.
  - `GENERALIZES`: `CONTROLLED`, and held on held-out regimes where trivial heuristics fail.
  - `REFUTED`: a control, replication, or falsifier contradicted the claim.

![Claim ledger breakdown across C01–C123](figures/chart_claims_tally.png)

Out of 123 claims in [CLAIMS.md](CLAIMS.md), **49 are marked `REFUTED` (39.8%)**. That count is a feature, not an embarrassment. Most of those refutations saved weeks of chasing dead ends.

---

## 2. Act I — Grids, PDE Solvers & Neural Preconditioning (`exp_001`–`exp_011`, `C01–C28`)

Before writing a single triangle ray tracer, we started on a clean, controlled testbed: a 2D discrete-ordinates radiative-transfer grid (later extended to 3D voxels). Light bounces between surfaces and participating fog on a lattice, and we have exact analytical answers for Beer-Lambert decay, homogeneous equilibrium ($I = q_v / \sigma_a$), opaque wall zero-leakage, and White Furnace energy conservation (`exp_001`, `C01`).

We trained small neural operators (culminating in `U-FNO`, an 89,982-parameter Fourier Neural Operator used as an unsupervised preconditioner for `FGMRES-5`) and tested them against classical Krylov solvers (`Source Iteration`, `Anderson m=5`, `BiCGSTAB`, and unpreconditioned `GMRES`) on 25 held-out scenes.

What happened was our first big lesson about **sweep count vs. wall-clock time**:

- On `64×64 D=16` thin 2D rooms (`exp_006`, `C10`–`C11`), `U-FNO + FGMRES` cut sweep count from 10.48 (`GMRES`) to 7.12 and generalized zero-shot to `128×128 D=32` (7.72 vs 9.88 sweeps) and anisotropic fog `g = 0.55` (7.48 vs 10.68).
- Yet in wall-clock time (`C12 REFUTED`), our fused CUDA ray-sweep kernel ran so fast (0.667 ms in PyTorch CUDA, later 0.068 ms in native Rust+CUDA in `exp_008`, `C17`) that paying 0.544–1.649 ms per neural preconditioner step made `ufno_fgmres` slower than plain `GMRES` (8.58 vs 6.89 ms at `64×64`; 24.63 vs 16.64 ms at `128×128`, `C18 REFUTED`).
- Shrinking the network to `lite_w8_m4_fgmres` (28,526 params, 0.332 ms) under one-shot `GMRES` (`exp_009`, `C20`) finally beat `GMRES` on both sweeps and wall-clock time at `64×64 g = 0.0` (6.375 vs 7.197 ms to `1e-3`), though it still lost wall-clock time at `g = 0.55` (`C21 REFUTED`).
- Moving to 3D voxels (`exp_010`, `C22`–`C24`) repeated the same story: fewer sweeps (8.20 vs 10.44 at `32³`), slower wall-clock time (25.96 / 37.48 ms vs `BiCGSTAB` 18.97 / 27.89 ms) because one 3D neural pass took 2.1×–4.4× longer than a 3D ray sweep.
- **Where neural preconditioning won in wall-clock time (`exp_011`, `C25`):** in optically thick, high-albedo closed 2D media where classical solvers need 29–37 sweeps to settle, `dense2d_w10_m6` under `ufno_fgmres` dropped `1e-3` solve time from 49.54 ms (`GMRES`) and 83.12 ms (`BiCGSTAB`) down to 23.96 ms (2.07×–3.47× speedup). Zero-shot `128×128` dense media still hit outlier instability (`C26 REFUTED`).

**Takeaway from Act I:** A neural module only speeds up a solver when the exact physics step it avoids is more expensive than running the network. That rule came back twice later: once in spatial denoising and once in `exp_042` shadow skipping.

*(Note: differentiable inverse lighting via truncated Neumann adjoints was also built and finite-difference-verified in `exp_006` and `exp_012`, `C13` and `C31`, alongside the 2D/3D interactive studio.)*

---

## 3. Act II — Moving to Real 3D Scenes, Vulkan HWRT & `N-BSRF 1.0 → 5.0` (`exp_012`–`exp_023`)

Voxel grids cannot represent crisp architecture, curved teapots, or million-triangle scenes. Starting in `exp_012`, we pivoted to continuous 3D Monte Carlo path tracing with an online self-consistent Neural Radiance Cache (inspired by Müller et al., 2021, 2022) and built the Rust/CUDA/Vulkan engine stack step by step:

| Milestone | Major Addition | Key Measured Result (on that run's suite) | Refuted / Honesty Note |
|---|---|---|---|
| `exp_012` (`C29–C30`) | Continuous `McScene3D` + online NRC (`66,851` params) | Streaming `512×512`: 6.61 ms/f, MSE 0.01195 vs equal-time MC 0.02941 (2.46× lower) | Single-frame cold-start `256×256` lost linear MSE to pure MC (0.01764 vs 0.00647) |
| `exp_013` (`C32–C34`) | SAH BVH2, `.obj/.mtl`, ReSTIR DI, Hash-NRC, SVGF (`960×540`) | MSE 0.02867 vs equal-time MC 0.32186 (11.2× lower); 65.4× 6 cm wall separation | `sRGB SSIM` 0.2738 missed 0.72 due to grainy `128-spp` ref; dense `Colonnade` hit 27.13 ms |
| `exp_014` (`C35–C37`) | TLAS/BLAS (1.01M tris), 2-bone LBS skinning, Walker Alias, Vulkan `VK_KHR_ray_query` | 720p `SplitLobe`: `tm_mse` 0.00429, 23.37 ms; HW RT 0.54 ms vs SW 5.59 ms at 1.01M tris | 32-wide WMMA *inference* (2.28 ms) was slower than scalar FP32 (2.05 ms); WMMA *training* sped up 2.7× |
| `exp_015` (`C38–C40`) | Crytek Sponza (262K tris), Bunny+Teapot (145K), Turquin MS-GGX, Dual-Head `N-BSRF`, zero-copy CUDA–Vulkan | 720p `N-BSRF_Unified_HWRT`: 19.49 ms (51.3 FPS), `tm_mse` 0.00455 (2.04× vs `ReSTIR_GI`) | Deterministic `σ_spec` skipping (0.00455) did not beat random skipping `Null_RandomRayDrop` (0.00443) |
| `exp_016` (`C41–C43`) | Unbiased stochastic control variate (`CV-NBSRF`) + decoupled PCSS sun shadows | `tm_mse` 0.00365 vs `Null_UniformCV` 0.00406 (won 7/7 families); `σ_spec` `r = 0.2105` | Mean frame time 49.50 ms missed `≤ 33.3 ms` (shared host GPU hit 100% util / 160W) |
| `exp_017` (`C44–C46`) | Temporal sun/direct shadow accumulation + Karis-YCoCg TAA | `tm_mse` 0.00339, `tm_ssim` 0.7183, 27.89 ms (idle GPU) | `tm_ssim` 0.7183 missed strict `> 0.720` by 0.0017 |
| `exp_018`–`exp_019` (`C47–C52`) | `N-BSRF 3.0`: 48-wide Triple-Head (`801,132` params, ~3.06 MB) | `exp_019`: `tm_mse` 0.00401, `tm_ssim` 0.7048, 29.70 ms, `34.2%` sunlit `shad_skip` | Narrow falsifiers missed (`0.7048 < 0.720`, `Null_UniformCV` 0.00412 inside CI) |
| `exp_020`–`exp_021` (`C53–C58`) | `4.0` zero-CV speed pass (`24.39 ms`) and `3.5` Pareto hybrid | `exp_021`: `tm_mse` 0.00383, `tm_ssim` 0.7065, 26.76 ms (`-12.8%` vs `3.0`) | `4.0` regressed MSE (0.00536 vs 0.00399); `3.5` missed `≤ 25.0 ms` by 1.76 ms |
| `exp_022` (`C59–C61`) | `N-BSRF 5.0`: material-demodulated heads + folded-vMF path guiding | `tm_ssim` 0.7096, `f2f` 0.0325, 25.35 ms (`-3.68 ms` vs `3.0`, 7/7 families) | Missed `≤ 25.0 ms` by 0.35 ms; `Ablation_NoShadowHead` beat `Head 2` on MSE & speed |
| `exp_023` (`C62–C64`) | Dropped `Head 2` by default; added faithful Müller-2021 `4×64` NRC + `BotanicalAtrium` (8 families, `n = 32`) | Default `NBSRF5_NoShadowHead`: 24.76 ms (40.4 FPS), `-7.14 ms` faster than Müller-2021 (31.91 ms) | On never-tuned `BotanicalAtrium`, Müller-2021 beat `N-BSRF 5.0` (0.00305 vs 0.00320, 4/4) |

Two patterns emerged by `exp_023`. First, swapping hard uncertainty thresholds (`exp_015`) for unbiased stochastic control variates (`exp_016`) eliminated the coherent-hole bias that broke ray skipping. Second, adding a dedicated neural shadow-skip head (`Head 2`) kept losing to simply casting hardware `VK_KHR_ray_query` primary shadow rays.

---

## 4. Act III — Reality Check: Why Pure Neural Denoisers Lost (`exp_024`–`exp_033a`)

Between `exp_024` and `exp_031`, we pushed hard on a natural question: *if `N-BSRF` is still only caching multi-bounce light while classical SVGF/TAA filters the image, can a neural network take over reconstruction too?*

We tried five different designs, and every one lost head-to-head against analytical filtering on our `n = 36–40` unseen suites:

| Experiment | Approach | `tm_mse` | `hdr_mse` | `tm_ssim` | Time (ms) | Outcome |
|---|---|---:|---:|---:|---:|---|
| `exp_024` (`n=36`) | `PureNeural_Online` (`m12`, 1/16 probes, 0 SVGF/TAA) | 0.00787 | 67.2536 | 0.5930 | 33.44 | Cleared nulls & equal-time MC (4.26×), trailed `NBSRF5` (0.00385) |
| `exp_024` (`n=36`) | `OfflineGen_ZeroShot` (`m13`, 74.2K U-Net) | 0.00894 | 0.4461 | 0.5614 | 30.73 | Patchy probe-grid blocks; `OfflineGen_OnlineAdapt` blew out (`0.15934`, `C67`) |
| `exp_025` (`n=40`) | `NeuralPT_WMMA` (`m15`, FP16 `CudaGraph` recurrent U-Net) | 0.00596 | 0.3233 | 0.6038 | 25.22 | Cured blowout, `-33%` vs `m13`, beat `Muller` on speed, still 4/40 vs `NBSRF5` (`C70`) |
| `exp_026` (`n=40`) | `NeuralPT_Res` (residual U-Net variant) | 0.00681 | 0.3106 | 0.5589 | 37.59 | Worse `tm_mse`/`tm_ssim` and slower than `NeuralPT_WMMA` (`0.00596`) |
| `exp_027` (`n=40`) | `ZeroData_N2N_KPN` (online Noise2Noise kernel predictor) | 0.00338 | 0.4180 | 0.6979 | 32.99 | Matched `ZeroData_ReBLUR_Fixed` (0.00339) & `Null_Untrained_KPN` (0.00339) while +3.29 ms slower |
| `exp_031` (`n=40`) | `KPCN_WMMA` (`m19`, offline-trained synthetic-world KPCN) | 0.00381 | 0.2125 | 0.6510 | 33.48 | Lost to `Null_UniformKernel_KPCN` (0.00342, 28.12 ms) and `ReBLUR_Fixed_MIS` (0.00338, 29.75 ms) |

At the same time, `exp_028`–`exp_030` ran an important control on our `N-BSRF` variants: fixing six `gi_mode = 17` (`ReBLUR_Fixed_MIS`) bugs gave us a strong, honest classical baseline (`tm_mse = 0.00338`, `hdr_mse = 0.3452`, `tm_ssim = 0.6945`, 30.03 ms in `exp_030`), and `exp_032` replaced `KPCN_WMMA`'s flat normal/depth mask with an unbiased geometry-only filter (`UnbiasedGeo_Fixed`: `tm_mse = 0.00333`, `hdr_mse = 0.2016`, `tm_ssim = 0.6909`, `e_ratio = 0.965`, 29.26 ms).

Then came the most useful experiment of the entire project: **`exp_033a_oracle_decomp_audit`**.

Before investing another week building a visibility cache to fix direct-light shadows (a hypothesis suggested by our external literature review), we wrote a read-only audit that swapped individual ground-truth components into `Pred_All` (`UnbiasedGeo_Fixed`) across all 40 scenes.

![exp_033a Oracle Component Audit](figures/chart_oracle_decomp.png)

The chart settled the question in one run:

- Swapping in **ground-truth direct diffuse and cast shadows** raised `tm_ssim` by only **`+0.0063`** (`+0.0017` on `CrytekSponza`, `+0.0019` on `NordicFoundry`, `+0.0009` on `CyberHallPBR`).
- Swapping in **ground-truth all-specular** added **`+0.1863`** `tm_ssim` (`+0.4597` on `CyberHallPBR`, `+0.3437` on `NordicFoundry`).
- Swapping in **ground-truth indirect diffuse** added **`+0.1324`** `tm_ssim` (`+0.4354` on `CrytekSponza`).
- Together, indirect diffuse + specular accounted for **`+0.2984` `tm_ssim` (`0.6909 → 0.9893`)** — almost 99% of the gap.
- Meanwhile, 59.4% of `hdr_mse` (`0.2016 → 0.0818`) came from unjittered emissive/sky/godray edges (`Oracle_GT_EmitVol`).

**Takeaway from Act III:** We were trying to denoise around missing specular transport and sparse indirect rays. Once `exp_033a` pointed straight at the real errors, Act IV made more progress in six focused experiments than the previous ten.

---

## 5. Act IV — Fixing the Physics, the Ruler, and an Accidental Win (`exp_033b`–`exp_039b`)

Each step in Act IV tackled one specific root cause uncovered by `exp_033a` and the renders:

1. **MIS balance fix (`exp_033b`).** Fixing complementary balance-heuristic diffuse MIS in `tlas_restir_spatial_finish_kernel` and `separate_sun = 1` weights in `tlas_v5_gi_shade_hits_kernel` brought `UnbiasedGeo_Fixed` to `tm_mse = 0.00325`, `hdr_mse = 0.1982`, `tm_ssim = 0.6922`, `27.47 ms`.
2. **Rough-metal emissive reflection bug (`exp_034a`).** Visual inspection showed cyan and magenta neon reflections vanishing from the hex-bumped metallic ceiling in `CyberHallPBR` across all real-time arms. Enabling multi-bounce specular continuation (`b_ext = 2, 3` for `spec_frac > 0.20 && rough < 0.42`) and removing premature `fmaxf(..., 0.0f)` clamps on signed specular CV residuals brought those neon colors back immediately (`e_ratio = 0.954`, `hdr_mse = 0.1990`, `tm_mse = 0.00324`, `32.68 ms`).

![CyberHallPBR neon ceiling recovery in exp_034a](figures/fig_cyberhall_spec_recovery.jpg)

3. **Denoiser fixes and halting a bad cap (`exp_034b`, `exp_034c`, `exp_034c2`).** `exp_034b` refuted 5 of 6 falsifiers (`tm_mse` regressed from `0.00324` to `0.00342`), though it kept the useful roughness-adaptive `3×3` specular filter. In `exp_034c`, our sanity probe caught `cap_d = 16 * mean + 6` crushing `CrytekSponza` energy to `0.658` and halted before launching the full 40-scene run. `exp_034c2` dropped that cap and hit `tm_ssim = 0.6974` (`SplitRes_NoGuide`).
4. **Uncovering the `512-spp` reference ceiling (`2048-spp` diagnostics).** Around `exp_034`, we checked independent-seed `512-spp` references and realized high-frequency grain inside the references themselves caps SSIM around `0.8202` on our 10-scene internal suite (and `0.9108` on `exp_039b`). Every benchmark from `exp_034a` onward kept the frozen `512-spp` suite for comparability while adding clean `2048-spp` diagnostics.
5. **Linear-HDR TAA and the CUDA-to-Vulkan race fix (`exp_035a`–`exp_035c`).** During `exp_036` work we noticed `m17`/`m10`/`m11` all ran TAA while `m19` did not. Adding Karis-space TAA (`exp_035a`, `u4`, after Karis 2014) smoothed edges, yet concave Karis tonemapping before averaging dimmed bright HDR pixels (`hdr_mse = 0.3494`). Switching to linear-HDR YCoCg variance-clipped TAA (`exp_035b`, `u6`) lowered `hdr_mse` to `0.1995` (`-42.6%` vs `ReBLUR`), adding responsive temporal caps (`u8`) reached **`0.1818`** (`-47.7%` vs `ReBLUR` `0.3473`; `-51.7%` vs `Muller-2021` `0.3765`), and fixing the sync race below reached **`0.1796`**. Even better, mid-run GPU stalls in `exp_035b` exposed a real concurrency bug: `hybrid_gi.rs::dispatch_hwrt` lacked `self.cu_eng.stream.synchronize()?` before `queue_submit`, letting Vulkan read half-written ray buffers. Fixing that one line in `exp_035c` eliminated all corruption; `HighCov_LinTAA_Resp` (`u9`) swept every baseline on all four metrics (`tm_mse = 0.00276`, `hdr_mse = 0.1796`, `tm_ssim = 0.7198` on `512-spp`; `0.8052` on `2048-spp`, only 0.0150 below `512-spp` offline MC `0.8202`).
6. **Pure-HWRT bounce-2/3 and shared-memory tiling (`exp_036`).** Moving bounce-2/3 rays off SW-BVH onto compacted Vulkan HWRT queues and packing the spatial filter into `16 B/px` `18×18` shared-memory tiles dropped `Tiled` from 34.34 ms to 26.18 ms (`CyberHallPBR`: 46.47 → 28.13 ms, 40/40 faster than `ReBLUR`), while reinvesting budget into `p_d = p_s = 1.0` (`HighCov`) reached `0.7061` `tm_ssim` pre-TAA.
7. **The `NeDO` flux story, a normal-unpack bug, and an accidental confound (`exp_037`–`exp_039a`).** Inspired by NeDO-style iterative residual solvers, we built an antisymmetric conservative flux solver with a tiny 1,283-param conductance MLP (`exp_037`). It failed Falsifier 1 on diffuse grain, speed, and `e_ratio`, yet slashed `hdr_mse` by 11.73%. Pixel forensics in `exp_038b` found why `exp_037` looked grainy: **`nedo_unpack_oct16` decoded `uint16` SNORM normals as IEEE FP16 `half2`**, corrupting every normal vector (`exp_037`'s synthetic invariant audit missed it because it made the same encoding mistake). Fixing that decode (plus jitter sign and FP16 clamping) in `exp_038b` produced **`tm_mse = 0.00245` (-11.1% vs `H9`), `hdr_mse = 0.1522` (-15.3%), `tm_ssim = 0.8102` on `2048-spp`, and `-17.5%` on dynamic `SkinnedArena 24f`**. Yet our frozen zero-parameter control (`H14`, `dz ≡ 0`) captured **99.4% of `tm_mse`, 99.6% of `hdr_mse`, and 100.6% of `tm_ssim`**; the MLP cost +1.237 ms for under 0.1%.
   Then **`exp_039a` ran a clean 2×2 confound check and overturned `exp_038b`'s own attribution**: `exp_038b` had accidentally run with `split_mode = 0, resp_mode = 0` (`NoSplitFixedEMA`), not `H9`'s `split_mode = 1, resp_mode = 1`. Decomposing the delta proved `NoSplitFixedEMA` (`u18`) drove **110.9% of `tm_mse` (40/40) and 99.8% of `hdr_mse` (37/40)** over `u9`, while running faster (`solver_ms = 0.960` vs 1.118 ms)! At matched `SplitResp`, pure `Fixed8` specular flux (`u16`) failed Falsifier 1 on internal `512-spp` (`grad_l1 0/40`), though `LazySym` (`u17`) showed a tiny real win (-0.25% `tm_mse`, +0.000364 `tm_ssim`).

![SSIM evolution separated by benchmark regime](figures/chart_timeline_evolution.png)

8. **Zero-tuning external check on 4 brand-new `.obj/.mtl` scenes (`exp_039b`).** To stop reusing the same internal scenes, we generated four new Wavefront `.obj/.mtl` families (`FireMirrorsRoom`, `ThinWallLanternLab`, `AtelierStillLife`, `LatticePavilion`, 5 views each = `n = 20`) evaluated against clean `2048-spp` references (`ref512_vs_2k` SSIM = `0.9108`) with zero knob tuning. On these unseen scenes, keeping `Fixed8` specular flux (`u19`) actually *beat* `u18` (`18/20 tm_mse`, `19/20 hdr_mse`, `16/20 tm_ssim`, `+0.093 ms`), hitting **`tm_ssim = 0.9054`** (`u18 = 0.9026`), just 0.0054 behind `512-spp` offline MC (`0.9108`). Both beat `ReBLUR_Fixed_MIS` (`0.8957`) and `Muller-2021` (`0.8838`). Two honest misses stayed on record (`C113 REFUTED`): `hdr_mse` vs `Null_BlindZero` only won `11/20` (`u18`) and `13/20` (`u19`) because bright flame cores (`ke = 55.0`) dominated raw HDR squared error, and `FireMirrorsRoom` views `v1`/`v2` dropped to `e_ratio = 0.625–0.699` across every real-time arm (including `ReBLUR` 0.681 and `Muller` 0.460).

| Unseen `exp_039b` scene | What it tests | `u18` `tm_ssim` | `u19` `tm_ssim` | `ReBLUR` `tm_ssim` | Visually notable result |
|---|---|---:|---:|---:|---|
| `ThinWallLanternLab` | 6 cm limestone divider + dark room | 0.9458 | 0.9461 | 0.9346 | Zero light leak; crisp teal reflections |
| `AtelierStillLife` | Chrome/gold spheres, satin copper torus, brick | 0.9065 | 0.9136 | 0.8962 | `u19` trims subtle plinth/gold speckle |
| `LatticePavilion` | Daylight louvers + obsidian pool | 0.8323 | 0.8360 | 0.8282 | Accurate brass-ring pool reflection |
| `FireMirrorsRoom` | Enclosed room + small flame + tilted mirrors | 0.9258 | 0.9257 | 0.9237 | Right mirror shattered into orange confetti across all real-time arms |

<p align="center">
  <img src="figures/fig_ext_thinwall.jpg" width="49%" alt="ThinWallLanternLab 2x2"/>
  <img src="figures/fig_ext_atelier.jpg" width="49%" alt="AtelierStillLife 2x2"/>
</p>
<p align="center"><em>Unseen external `.obj/.mtl` renders from <code>exp_039b</code> (zero tuning, clean <code>2048-spp</code> reference).</em></p>

![FireMirrorsRoom confetti defect before the GGX fix](figures/fig_firemirrors_confetti.jpg)

---

## 6. Act V — Speed Sprint, True Mirrors, Path B NVC & Live Viewer (`exp_040`–`exp_042`)

With visual quality already close to `512-spp` offline MC, the remaining gaps were frame time, mirror confetti, and deciding whether an online visibility cache (`Path B`) could replace shadow rays on RTX 3060.

### 6.1 `sm_86` Speed Sprint (`exp_040` and `exp_040b`)

First, exact kernel optimizations (`fast_opts = 15`) in `exp_040` kept bitwise parity while cutting `gpu_only_ms` from 28.67 ms to 26.94 ms (`-1.74 ms`, 40/40) internal and 28.80 to 25.97 ms (`-2.83 ms`, 18/20) external. Adding per-stage CUDA events also solved an accounting mystery: true `svgf_ms` was only **2.23 ms**; the old 6.51 ms bucket had swallowed ~4.3 ms of `fin_restir`, `emit_b1`, and host readback. Cold-start training amortization (`s2_r2048`, `te2_s4`) saved 2.5 ms without lagging `SkinnedArena 24f`, yet regressed 16-frame cold starts (+4.76% to +9.88% `tm_mse`) and was refuted (`C115`).

In `exp_040b`, we fixed three bigger pieces:

- Replacing the spilling scalar `eval_tail` kernel (`384 B` register spill) with FP16 WMMA (`OPT-5a`) plus `s_wt[2304]`/`CARVEOUT=50` `eval_primary_fast` (`OPT-5b`) saved another `-1.009 ms` at exact parity (`26.91 ms`, F1 PASS).
- Switching to **warmup-then-amortize** (4 steps for the first 12 frames, then 2 steps steady-state, `W12_s2`) cut `nrc_train` from 4.18 ms to 2.10 ms (`dtm = +0.72%`, `Dyn24f = -0.07%`, F2 PASS; `W12_s1` narrowly missed `< 1.5%` at `+1.51%`, `C117 REFUTED`).
- Adding checkerboard `eval_primary` (`OPT-6a`) saved another `-0.821 ms` (35/40) at essentially identical quality. **`Opt40b_u18_W12_s2_Chkr` hit 23.89 ms internal (22.32 ms external) and swept `ReBLUR_Fixed_MIS` (28.42 ms) on speed (40/40, `-4.527 ms`) and all four quality metrics.** `Opt40b_T9_W12_s1_Chkr_L8` hit **18.66 ms internal (53.6 FPS) / 16.49 ms external (60.6 FPS)**, still missing the strict 20 ms `HighCov` / 16 ms `Tiled` pre-registered gates (`C117 REFUTED`).

![RTX 3060 frame-time breakdown across exp_040 and exp_040b](figures/chart_frame_breakdown.png)

### 6.2 Decoupling `NoSplit`, Refuting `BD-NBSRF`, and Fixing Mirrors (`exp_041` and `exp_041b`)

- **`exp_041a` (`2×2` decoupling, `VAL_SEEDS_EXP25`, `n = 10`, `2048-spp`):** Separated the two flags tangled together in `exp_039a`. Moving `u9 → u20` (`split_mode: 1 → 0`, keeping `resp_mode = 1` fixed) delivered `-10.0%` `tm_mse` (`0.001987 → 0.001788`), `+0.0085` `tm_ssim` (`0.8068 → 0.8153`), and `-1.41 ms` (`24.99 → 23.58 ms`). **`NoSplit`, not `FixedEMA`, drove the `exp_039a` win.**
- **`BD-NBSRF` (`exp_041`, `C119 REFUTED`):** Boosting enclosed-room bounce energy helped dark corners by only `+0.005` `e_ratio` and blew up `BunnyTeapotGallery` (`tm_mse 0.00167 → 0.00530`, `e_ratio = 1.276`). Disabled permanently.
- **Why mirrors looked frosted (and the true GGX fix, `exp_041b`, `C120–C121`):** While debugging Mirror PSR, we found **eight legacy `alpha >= 0.012f` GGX clamps** inside `tlas_trace.cu`. Even our `2048-spp` reference was turning `Pr < 0.11` mirrors into frosted glass. Replacing all eight clamps with runtime `g_ggx_alpha_min = 0.001f` (using cancellation-safe `sin2 + ndoth^2 * alpha2` in `ggx_d_f` and `cos2` sampling) kept `non_finite_count = 0` and improved `Base_TrueGGX_u18` over `Base_OldGGX_u18` on `18/20 tm_mse` (`-0.000103`), `18/20 hdr_mse` (`-0.004063`), `18/20 tm_ssim` (`+0.005218`), and `20/20 grad_l1` at `+0.014 ms`. Visually, mirror confetti disappeared without PSR.
- **Why 2-bounce Mirror PSR stayed off (`C121 REFUTED`):** Against the true-mirror `2048-spp` reference, `PSR_TrueGGX_u18` lost `0/5` on `FireMirrorsRoom` (`tm_mse 0.00070 → 0.00114`), `5/20 tm_mse`, `3/20 tm_ssim`, `2/20 grad_l1`, and ran `+0.564 ms` slower. Root cause: `tlas_psr_shade_kernel` overwrote `g_pos_t` with the reflected room hit while downstream ReSTIR computed `wo = norm3(cam.pos - h.pos)` instead of the true reflected direction `-r_dir`, producing a `349.29` HDR streak along the bottom edge of the left mirror.

![Zoomed FireMirrorsRoom mirror crops comparing confetti, frosted clamp, true GGX, and PSR streak](figures/fig_zoom_firemirrors.jpg)

### 6.3 Path B — Online Neural Visibility Cache (`exp_042`, `C122–C123`)

Adapting the online visibility caching idea of Bokšanský and Meister (2025) to binary shadow control variates, we added `hash_nvc.cu` (656 KB FP32: 4-level spatial + 2-level direction/distance hash tables feeding a `16→16→1` ReLU MLP, trained online via BCE + AdamW on up to 16,384 traced shadow rays/frame, `p_min = 0.30`). Surviving rays are compacted into contiguous Vulkan HWRT buffers and scored with an unbiased control variate (`V̂ + (V - V̂)/p`). During debugging, we caught an occluded-reservoir feedback bug where keeping `res_a_out[pix].w` nonzero after `v_ray == 0` inflated next-frame active rays from 379K to 560K; zeroing it dropped `rs_k` cleanly into `0.411–0.623`.

*Run-to-run timing note:* `exp_042` ran ~1.56 ms faster than `exp_040b` on identical `W12_s2_Chkr` flags (`22.33 / 20.82 ms` vs `23.89 / 22.32 ms`), and `ReBLUR_Fixed_MIS` shifted by the same amount (`28.42 → 26.83 ms` int, `25.77 → 24.28 ms` ext). That shift reflects lower GPU power/VRAM state in `exp_042` (`116.7 W, 6,035 MB, 74 °C` vs `128.1 W, 6,875 MB, 76 °C`), not `alpha_min = 0.001` (which added only `+0.014 ms` in `exp_041b`).

Frozen results (`n = 40` internal `512-spp` / `10×2048-spp` + `Dyn24f` + `n = 20` external `2048-spp`, `p_uni = 0.6581`):

| Arm (`exp_042`) | Int ms | Int `2k` SSIM | Ext ms | Ext SSIM | `rs_k` / `sh_k` (int) | Note |
|---|---:|---:|---:|---:|---|---|
| `PathA_u18_Base` | **22.33** | 0.8073 | **20.82** | **0.8941** | 1.000 / 1.000 | Fastest full-coverage Path A |
| `PathA_u18_CompactRS` | 22.55 | 0.8073 | 20.93 | 0.8941 | 1.000 / 1.000 | Adds `+0.225 ms` count readback |
| `PathB_NVC_RS` | 23.18 | 0.8073 | 21.29 | 0.8941 | **0.411** / 1.000 | Replaced 58.9% of `rs_vk` rays |
| `PathB_NVC_Both` | 23.75 | 0.8069 | 22.02 | 0.8938 | 0.623 / **0.777** | Beat `UniformSkip` 4/4 (`F2 PASS`); `+1.192 ms` vs `CompactRS` |
| `PathB_NVC_T9` | **19.40** | 0.8003 | **17.18** | 0.8910 | 0.573 / 0.790 | `-7.427 ms` vs `ReBLUR` (40/40) |
| `Null_NVC_HashOnly` | 22.93 | 0.8070 | 21.27 | 0.8939 | 0.671 / 0.769 | Tied quality, **`-0.811 ms` faster (40/40)** than `NVC_Both` |
| `Null_NVC_UniformSkip` | 22.44 | 0.8006 | 20.87 | 0.8802 | 0.658 / 0.658 | Free 34.2% drop saved only `-0.110 ms` |
| `Null_NVC_Untrained` | 23.35 | **0.8074** | 21.73 | 0.8942 | 1.000 / 1.000 | Keeps `p ≈ 1.0`, no skipping |
| `ReBLUR_Fixed_MIS` | 26.83 | 0.7881 | 24.28 | 0.8883 | 1.000 / 1.000 | Classical baseline (`hdr = 0.3312` `2k`) |
| `Null_BlindZero_u18` | 16.53 | 0.7527 | 14.06 | 0.8829 | 1.000 / 1.000 | Cache zeroed control |

The takeaway is identical to Act I (`U-FNO`): **even dropping 34.2% of shadow rays for free in `UniformSkip` saved only `-0.110 ms`**, because ~2–3M short binary shadow rays cost under 0.9 ms total on RTX 3060 RT Cores. Spending ~1.2 ms in FP32 CUDA hash+MLP lookups to avoid part of 0.9 ms cannot win in wall-clock time on RT hardware. Both Path A and Path B stay live-selectable via keys `1`–`7` in `nlo_cli --vk-live` so anyone can inspect the trade-off firsthand.

![Path A vs Path B speed–quality Pareto plot](figures/chart_exp042_pareto.png)

![Zoomed exp_042 crops on CyberHallPBR ceiling and CrytekSponza curtain](figures/fig_zoom_cyberhall_sponza.jpg)

---

## 7. Algorithms, Formulations & Worked Calculations

Open any box below for the exact equation, pseudocode, and a small numerical check.

<details>
<summary><strong>7.1 Rendering Equation & Discrete-Ordinates Beer-Lambert Check</strong></summary>

In surface + volumetric transport (`exp_001`–`exp_011`), steady-state radiance along direction $\omega$ satisfies:

$$L_o(x, \omega_o) = L_e(x, \omega_o) + \int_{\Omega^+} f_r(x, \omega_i, \omega_o)\, L_i(x, \omega_i)\, (\mathbf{n}\cdot \omega_i)\, d\omega_i$$

Along a participating medium segment of optical depth $\tau = \sigma_t \Delta s$ with extinction $\sigma_t = \sigma_a + \sigma_s$, transmittance obeys $T = e^{-\tau}$.

**Worked check:** With $\sigma_t = 0.5\text{ m}^{-1}$ and step $\Delta s = 2.0\text{ m}$, $\tau = 1.0$, so $T = e^{-1} \approx 0.3679$. If incoming radiance is $I_0 = 1.0$ and source $S = 0$, the ray leaves with $0.3679$. In homogeneous equilibrium with $q_v = 0.4$ and $\sigma_a = 0.2$ (no scattering), $I = q_v / \sigma_a = 2.0$ everywhere (`exp_001`, `C01`).
</details>

<details>
<summary><strong>7.2 Power-Heuristic MIS & ReSTIR Weighted Reservoir Sampling</strong></summary>

Combining a light-sampling strategy (PDF $p_1$) and a BSDF strategy (PDF $p_2$) with the power heuristic ($\beta = 2$) weights strategy 1 by:

$$w_1 = \frac{p_1^2}{p_1^2 + p_2^2}, \qquad w_2 = 1 - w_1$$

For ReSTIR DI (Bitterli et al., 2020), a reservoir holds one selected sample $y$, its running weight sum $w_{\text{sum}}$, and candidate count $M$:

```text
function update(r, x_i, w_i, u):
    r.w_sum += w_i
    r.M     += 1
    if r.w_sum > 0 and u < (w_i / r.w_sum):
        r.y = x_i
```

Final unbiased contribution weight: $W = \frac{w_{\text{sum}}}{\hat{p}(r.y) \cdot r.M}$ (and if a shadow test finds `r.y` occluded, `exp_042` zeroes `res_a_out.w = 0` so dead reservoirs do not inflate next-frame active counts).

**Worked 3-sample check:** Suppose three candidates arrive with target weights $w = (1, 3, 4)$ and $\hat{p}(x_3) = 2$. Then $w_{\text{sum}} = 8$, $M = 3$, selection probabilities are $(1/8, 3/8, 4/8)$, and if $x_3$ wins, $W = 8 / (2 \times 3) = 1.333$.
</details>

<details>
<summary><strong>7.3 Normal-Biased Multiresolution Hash Encoding & Relative-L2 Loss</strong></summary>

Thin walls (6 cm in `TexturedVilla` and `ThinWallLanternLab`) share hash voxels if queried purely by world position $x$. `N-BSRF` biases lookup position by surface normal before hashing across 5 resolution levels $N_l$:

$$x' = x + \epsilon_n \, \mathbf{n}, \qquad h(k) = \left(\bigoplus_{d=1}^{3} k_d \pi_d\right) \bmod T$$

For online training without letting bright lights drown out dark corners (Müller et al., 2021), we minimize Relative-L2 loss with a stop-gradient denominator:

$$\mathcal{L}_{\text{rel}} = \frac{\|\hat{L} - L_{\text{target}}\|_2^2}{\mathrm{sg}(\mathrm{lum}(\hat{L})^2) + \varepsilon}$$

**Worked check:** A bright neon strip ($\mathrm{lum} = 10$, error $1.0$) gives $1.0^2 / 100 = 0.01$. A dark corner ($\mathrm{lum} = 0.1$, error $0.05$, $\varepsilon = 0.01$) gives $0.0025 / 0.02 = 0.125$, a 12.5× larger relative gradient than plain MSE would give it.
</details>

<details>
<summary><strong>7.4 Turquin Multiple-Scattering GGX & Cancellation-Safe <code>α_min = 0.001</code></strong></summary>

To prevent rough conductors from darkening due to lost microfacet interreflections, Turquin (2019) rescales single-scattering GGX by $1 + F_0 (1 / E(\mu_o) - 1)$ using precomputed directional albedo $E(\mu_o)$.

In `exp_041b`, clamping $\alpha \ge 0.012$ turned mirrors into frosted glass. Dropping to $\alpha_{\min} = 0.001$ ($\alpha^2 = 10^{-6}$) risks catastrophic cancellation in $1 - (\mathbf{n}\cdot\mathbf{h})^2(1 - \alpha^2)$ when $\mathbf{n}\cdot\mathbf{h} \approx 1$. Rewriting with $\sin^2\theta_h = 1 - (\mathbf{n}\cdot\mathbf{h})^2$ keeps every term positive:

$$D(\mathbf{h}) = \frac{\alpha^2}{\pi \left(\max(\sin^2\theta_h + (\mathbf{n}\cdot\mathbf{h})^2 \alpha^2,\; 10^{-18})\right)^2}, \qquad \cos^2\theta_h = \frac{1 - u_1}{(1 - u_1) + \alpha^2 u_1}$$

**Worked check:** At exact reflection ($\mathbf{n}\cdot\mathbf{h} = 1$, $\sin^2\theta_h = 0$) with $\alpha = 0.001$, the denominator becomes $\pi (10^{-6})^2 = \pi \cdot 10^{-12}$, giving $D = 10^6 / \pi \approx 3.18 \times 10^5$ cleanly with zero FP32 cancellation or NaNs.
</details>

<details>
<summary><strong>7.5 Why Karis-Space TAA Darkens Bright Highlights (Jensen Bias)</strong></summary>

Karis weighting averages samples in compressed space $g(x) = x / (1 + x)$, then inverts $g^{-1}(y) = y / (1 - y)$. Because $g$ is strictly concave for $x \ge 0$, Jensen's inequality guarantees $g^{-1}(\mathbb{E}[g(X)]) \le \mathbb{E}[X]$.

**Worked 2-value check:** Suppose a flickering neon pixel alternates between $x_1 = 0$ and $x_2 = 10$ (true mean $= 5.0$).
- Karis compressed values: $g(0) = 0$, $g(10) = 10/11 \approx 0.9091$. Average $= 0.4545$. Inverse: $0.4545 / (1 - 0.4545) = \mathbf{0.8333}$ — **83% energy loss**.
- Linear-HDR TAA averages directly: $(0 + 10)/2 = \mathbf{5.0}$. That is why switching from Karis TAA to linear-HDR YCoCg TAA in `exp_035b` cut `hdr_mse` from `0.3494` to `0.1995`.
</details>

<details>
<summary><strong>7.6 Symmetric Conservative Specular Flux (Zero-Sum Proof)</strong></summary>

In an edge-based update across undirected neighbor pairs $\{p, q\}$ with symmetric conductance $c_{pq} = c_{qp} \ge 0$ and $\sum_{q \in \mathcal{N}(p)} c_{pq} \le 1$:

$$L_p^{(k+1)} = L_p^{(k)} + \sum_{q \in \mathcal{N}(p)} c_{pq}\,(L_q^{(k)} - L_p^{(k)})$$

Because each pair contributes $+c_{pq}(L_q - L_p)$ to pixel $p$ and $+c_{pq}(L_p - L_q)$ to pixel $q$, their sum is identically zero. Global energy cannot drift regardless of iteration count $K$. With `Fixed8` ($c_{pq} \in [0, 1/8]$ over 8 neighbors), $\sum_q c_{pq} \le 1$ guarantees the discrete maximum principle (no overshoot or ringing).

**Worked 2-pixel check:** $L_p = 10$, $L_q = 2$, $c_{pq} = c_{qp} = 0.125$. Sum before $= 12$. After: $L_p' = 10 + 0.125(2-10) = 9$, $L_q' = 2 + 0.125(10-2) = 3$. Sum after $= 12$.
</details>

<details>
<summary><strong>7.7 Unbiased NVC Visibility Control Variate & Online BCE Gradient</strong></summary>

For each shadow ray, `hash_nvc.cu` predicts visibility probability $\hat{V} \in (0, 1)$ and chooses trace probability $p = \max(p_{\min},\; 1 - |2\hat{V} - 1|)$ (so uncertain edges near $\hat{V} = 0.5$ trace at $p = 1.0$, while confident sky or walls trace at $p_{\min} = 0.30$). Drawing $u \sim \mathcal{U}(0, 1)$:

$$V_{\text{est}} = \begin{cases} \hat{V} + \dfrac{V_{\text{ray}} - \hat{V}}{p}, & u < p \\ \hat{V}, & \text{otherwise} \end{cases}$$

**Expectation proof:** $\mathbb{E}[V_{\text{est}}] = \hat{V} + p \cdot \frac{V - \hat{V}}{p} = V$ for any $p > 0$. Traced rays train $\hat{V}$ online via binary cross-entropy $\mathcal{L}_{\text{BCE}}(z, V)$ with logit $z$ and $\hat{V} = \sigma(z)$, whose exact gradient simplifies to $\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z} = \hat{V} - V$.

**Worked check:** True $V = 0$ (occluded), prediction $\hat{V} = 0.2$, $p = 0.5$. With prob 0.5 we trace and return $0.2 + (0 - 0.2)/0.5 = -0.2$; with prob 0.5 we skip and return $+0.2$. Mean: $0.5(-0.2) + 0.5(+0.2) = 0.0 = V$.
</details>

<details>
<summary><strong>7.8 Paired Family-Cluster Bootstrap CI</strong></summary>

To compare arms $A$ and $B$ across $F = 10$ scene families (each with $S = 4$ correlated seeds), compute per-family mean deltas $\bar{\Delta}_f = \frac{1}{S}\sum_{s=1}^S (m_{A,f,s} - m_{B,f,s})$. For $b = 1 \dots 10{,}000$: draw $F$ family indices with replacement and compute the mean $\Delta^{(b)}$. The 2.5th and 97.5th percentiles form the 95% cluster bootstrap interval. Resampling families rather than shots prevents four views of the same room from inflating confidence.
</details>

---

## 8. What Failed, Open Limits & Where Neural Methods Actually Fit Next

Grouping the 49 `REFUTED` claims in [CLAIMS.md](CLAIMS.md) leaves five repeatable lessons:

1. **Overhead beats saved work when the baseline is hardware-fast.** `U-FNO` (`C04`, `C06`, `C12`, `C18`, `C24`), `KPCN_WMMA` (`exp_031`), the `NeDO` conductance MLP (`exp_038b`), and `Path B` NVC on RTX 3060 binary shadow rays (`C123`) all hit the same ceiling: you cannot beat a 0.07 ms sweep or a 0.9 ms RT-Core shadow batch by calling a 1.2 ms network first.
2. **Coherent skipping loses to unbiased control variates.** Hard ray-skip thresholds (`exp_015`, `C40`) hurt SVGF temporal reuse more than random dropping; switching to unbiased CV fixed it (`exp_016`).
3. **Noisy inputs poison bilateral weights symmetrically.** Feeding raw noisy luma (`exp_034b`) kept `e_ratio` identical while crashing `tm_ssim` by `-0.068` (40/40 losses), because bright fireflies rejected their neighbors and pinned themselves in place.
4. **Confound checks catch your own stories.** `exp_039a` overturned `exp_038b`, and `exp_041a` overturned `exp_039a`'s guess about `FixedEMA`. Without 2×2 isolation, we would have credited the wrong module twice.
5. **Reference bugs masquerade as renderer bugs.** Frosted `α ≥ 0.012` clamps (`exp_041b`), grainy `512-spp` references (`exp_034`), and the `exp_037` `half2`-vs-SNORM normal decode each distorted comparisons until we isolated a single pixel or built a cleaner reference.

### Current Bottleneck Breakdown (RTX 3060, `exp_040b` `W12_s2_Chkr` = 23.89 ms)

- `nrc_eval` (cache eval + bounce HWRT): **11.37 ms (47.6%)**
- `restir` (direct lights + shadows): **5.23 ms (21.9%)**
- `svgf` (filter + TAA): **2.29 ms (9.6%)**
- `nrc_train` (online updates): **2.10 ms (8.8%)**
- `gbuf` (primary G-buffer): **1.07 ms (4.5%)**

### Open Limits
- **Not yet locked to 60 FPS at full quality on RTX 3060:** `Path A` `W12_s2_Chkr` runs 23.89 ms internal / 22.32 ms external (42–45 FPS); `T9` runs 18.66 / 16.49 ms (54–61 FPS).
- **Dark enclosed-room corners (`FireMirrorsRoom v1/v2`):** `e_ratio` remains 0.625–0.699 across all real-time arms when a tiny `ke = 55.0` flame illuminates dark corners via multiple bounces.
- **Dirty working trees & small external suite:** Saved JSON metadata across `exp_011`–`exp_042` records `git_dirty = True` (edits in flight during runs), and `exp_039b` has 4 scene families (keeping those claims at `OBSERVED`).
- **Mirror PSR stays off:** fixing PSR requires carrying the true reflected view direction `wo` through downstream ReSTIR and shading instead of rewriting `g_pos_t`.
- **Where neural methods actually have headroom next:** `ev_fin` (the expensive multi-bounce query inside `nrc_eval`, 47.6% of the frame) and non-RT / software-BVH GPUs where shadow rays are expensive, rather than 0.9 ms RT-Core shadow rays or 0.9 ms spatial filters.

---

## Appendix A — Experiment Index (`exp_001`–`exp_042`, 53 Directories)

All 53 directories contain `PREREG.md`. `S` marks a `SUMMARY.md` file; `J` marks `results.json`. Commit prefixes come straight from `_meta.git_commit` (`d=True` means `git_dirty = True`).

| Directory | `S` / `J` | Meta | Focus |
|---|---|---|---|
| `exp_001_baselines` | `-` / `Y` | pre-meta | 2D discrete-ordinates physics & classical solvers (`C01–C02`) |
| `exp_002_neural_solver` | `-` / `Y` | pre-meta | First 2D neural optimizer (`C03–C04`) |
| `exp_003_fast_hybrid` | `-` / `Y` | pre-meta | `FastLightOptimizerV2` (`C05–C06`) |
| `exp_004_source_space` | `-` / `-` | tuning only | Source-space formulation, refuted on validation (`C07`) |
| `exp_005_fast_v3` | `-` / `Y` | pre-meta | `FastLightOptimizerV3` (`C08`) |
| `exp_006_ufno_fgmres` | `-` / `Y` | pre-meta | CUDA sweep + `U-FNO + FGMRES` + inverse lighting (`C09–C14`) |
| `exp_007_ufno_plus` | `-` / `Y` | pre-meta | Mixed-anisotropy `U-FNO+` + `cplx-torch` check (`C15, C19`) |
| `exp_008_rust_cuda` | `-` / `Y` | pre-meta | Rust + native `sm_86` CUBIN port (`C16–C18`) |
| `exp_009_fast_wall` | `-` / `Y` | pre-meta | `lite_w8_m4_fgmres` wall-clock win at `64×64 g=0` (`C20–C21`) |
| `exp_010_3d_gi` | `-` / `Y` | pre-meta | 3D volumetric RT + SH `U-FNO` (`C22–C24`) |
| `exp_011_dense_media` | `-` / `Y` | `98ea498` `d=T` | Optically thick media wall-clock win 2.07–3.47× (`C25–C28`) |
| `exp_012_mc_nrc` | `-` / `Y` | `98ea498` `d=T` | Continuous 3D MC + online NRC (`C29–C31`) |
| `exp_013_game_gi` | `-` / `Y` | `23e942a` `d=T` | SAH BVH2 + `.obj/.mtl` + ReSTIR + SVGF (`C32–C34`) |
| `exp_014_aaa_neural_gi` | `-` / `Y` | `4b07393` `d=T` | TLAS/BLAS 1M tris, LBS, Walker Alias, Vulkan HWRT (`C35–C37`) |
| `exp_015_nbsrf_hwrt_gi` | `-` / `Y` | `a0b6747` `d=T` | Dual-Head `N-BSRF` + Sponza/Bunny + zero-copy interop (`C38–C40`) |
| `exp_016_nbsrf_shadow_gi` | `-` / `Y` | `a0b6747` `d=T` | Unbiased `CV-NBSRF` + PCSS shadows (`C41–C43`) |
| `exp_017_temporal_shadow_nbsrf` | `-` / `Y` | `cefc963` `d=T` | Temporal shadows + Karis TAA (`C44–C46`) |
| `exp_018_nbsrf3_neural_first` | `-` / `Y` | `cefc963` `d=T` | `N-BSRF 3.0` 48-wide Triple-Head (`C47–C49`) |
| `exp_019_nbsrf3_clean_convergence` | `-` / `Y` | `cefc963` `d=T` | Shadow/SVGF convergence fixes (`C50–C52`) |
| `exp_020_nbsrf4_self_reliant` | `-` / `Y` | `cefc963` `d=T` | `N-BSRF 4.0` zero-CV speed variant (`C53–C55`) |
| `exp_021_nbsrf35_hybrid` | `-` / `Y` | `cefc963` `d=T` | `N-BSRF 3.5` Pareto hybrid (`C56–C58`) |
| `exp_022_nbsrf5_neural_first` | `-` / `Y` | `cefc963` `d=T` | `N-BSRF 5.0` demodulated + folded-vMF (`C59–C61`) |
| `exp_023_consolidation_audit` | `-` / `Y` | `fc57016` `d=T` | Drop `Head 2`; faithful Müller-2021 + `BotanicalAtrium` (`C62–C64`) |
| `exp_024_pure_neural_vs_offline_gen` | `-` / `Y` | `1064e7e` `d=T` | Zero-crutch online vs offline U-Net (`C66–C67`) |
| `exp_025_neural_pt_wmma` | `-` / `Y` | `1064e7e` `d=T` | FP16 WMMA recurrent U-Net + `CathedralVault` (`C68–C70`) |
| `exp_026_neural_pt_res` | `-` / `Y` | `1064e7e` `d=T` | Residual U-Net check vs `NeuralPT_WMMA` |
| `exp_027_zerodata_kpn` | `-` / `Y` | `1064e7e` `d=T` | Online Noise2Noise KPN |
| `exp_028_nbsrf6_sh_cv` | `Y` / `-` | no JSON | SH2 control-variate run (stdout saved in `SUMMARY.md`) |
| `exp_029_nbsrf61_sh2_clean` | `Y` / `Y` | `1064e7e` `d=T` | SH2 clean pass (`m18`) |
| `exp_030_clean_baseline_ablation` | `Y` / `Y` | `1064e7e` `d=T` | Fixed `ReBLUR_Fixed_MIS` (`m17`) baseline |
| `exp_031_kpcn_wmma` | `Y` / `Y` | `1064e7e` `d=T` | Offline-trained synthetic `KPCN_WMMA` |
| `exp_032_unbiased_geo_filter` | `Y` / `Y` | `1064e7e` `d=T` | Unbiased geometry-only filter (`m19`) |
| `exp_033a_oracle_decomp_audit` | `Y` / `Y` | `1064e7e` `d=T` | Read-only oracle swap audit (99% = spec + ind_diff) |
| `exp_033b_restir_mis_fix` | `Y` / `Y` | `1064e7e` `d=T` | Balance-heuristic ReSTIR + sun MIS fix |
| `exp_034_glossy_multibounce` | `Y` / `-` | no JSON | Pre-split multi-bounce notes |
| `exp_034a_spec_unbiased_mb` | `Y` / `Y` | `1064e7e` `d=T` | Rough-metal emissive bounce + signed specular CV |
| `exp_034b_split_residual` | `Y` / `Y` | `1064e7e` `d=T` | Split-residual + noisy-luma null control |
| `exp_034c_denoiser_fix` | `Y` / `-` | halted | Halted pre-run after `cap_d` crushed Sponza (`e=0.658`) |
| `exp_034c2_denoiser_clean` | `Y` / `Y` | `1064e7e` `d=T` | Clean split-residual ablation |
| `exp_035a_taa_parity` | `Y` / `Y` | `1064e7e` `d=T` | Karis TAA parity on `m19` |
| `exp_035b_unbiased_taa_envbrdf` | `Y` / `Y` | `1064e7e` `d=T` | Linear-HDR TAA (`-48% hdr_mse`) + race discovery |
| `exp_035c_syncfix_final` | `Y` / `Y` | `1064e7e` `d=T` | `stream.synchronize()` fix (`2k SSIM = 0.8052`) |
| `exp_036_hwrt_mb3_tiled` | `Y` / `Y` | `1064e7e` `d=T` | Pure-HWRT MB3 + `18×18` SMEM tiled filter |
| `exp_037_nedo_flux_solver` | `Y` / `Y` | `fc51c57` `d=T` | NeDO flux MLP (`oct16` bug disclosed later) |
| `exp_038_lobe_split_nedo_spec` | `-` / `-` | tuning only | Superseded by `exp_038b` |
| `exp_038b_oct16fix_nedo_flux` | `Y` / `Y` | `cc64501` `d=T` | Fixed `oct16` decode; `H14` frozen captured 99.4–100.6% |
| `exp_039a_lean_sym_spec` | `Y` / `Y` | `e51276d` `d=T` | 2×2 confound check (`NoSplitFixedEMA` drove `exp_038b`) (`C109–C111`) |
| `exp_039b_external_2k_gen` | `Y` / `Y` | `e51276d` `d=T` | 4 unseen `.obj/.mtl` families @ `2048-spp` (`u19 = 0.9054`) (`C112–C113`) |
| `exp_040_sm86_speed_sprint` | `Y` / `Y` | `ecce2a8` `d=T` | Exact `sm_86` opts (`-1.74 ms`); true `svgf_ms = 2.23 ms` (`C114–C115`) |
| `exp_040b_sm86_deep_opt` | `Y` / `Y` | `017d620` `d=T` | WMMA tail, `W12_s2 + Chkr` (`23.89 ms`, sweeps `m17`) (`C116–C117`) |
| `exp_041_mirror_psr_bdnbsrf` | `Y` / `Y` | `1b3ef1a` `d=T` | `NoSplit` isolated; `BD-NBSRF` & frosted `PSR` refuted (`C118–C119`) |
| `exp_041b_true_mirror_ggx` | `Y` / `Y` | `7569fca` `d=T` | GGX `α_min=0.001` fix (`18–20/20`); `PSR` refuted (`C120–C121`) |
| `exp_042_path_b_nvc` | `Y` / `Y` | `ec46921` `d=T` | Path B online NVC (`F2 PASS`; `F1/F3 REFUTED` RTX 3060) (`C122–C123`) |

---

## Appendix B — Code Map & Reproducibility

- **`rust/crates/nlo_core/`**: `bvh_mesh.rs`, `tlas_bvh.rs`, `benchmarks_obj.rs`, `pbr_tex.rs`, 2D/3D transport & CPU solvers (`transport_cpu.rs`, `transport_3d.rs`, `solvers_cpu.rs`, `mc_3d.rs`, `inverse_cpu.rs`, `inverse_3d.rs`).
- **`rust/crates/nlo_cuda/kernels/`**: `tlas_trace.cu` (GGX `g_ggx_alpha_min`, ReSTIR, MB3), `hash_nbsrf_v5.cu`, `hash_nvc.cu` / `hash_nvc_common.cuh`, `kpcn_wmma.cu`, `nedo_flux.cu`, `svgf_dual.cu`, plus earlier `ufno.cu`, `ufno_3d.cu`, `neural_recon_wmma.cu`.
- **`rust/crates/nlo_vk/`**: `hw_rt.rs`, `hybrid_gi.rs` (`SwapchainPresenter` + CUDA–Vulkan interop + `stream.synchronize()`), `interop_viewer.rs` (presets `1–7`, `P/G/R`).
- **`scripts/build_report_figures.py`**: regenerates all charts and curated JPEGs in `docs/figures/` directly from `results/*/results.json` and `docs/CLAIMS.md` (`figure_data_manifest.json` records every source field).
- **Build & gate commands:** see [README.md](../README.md#build--run).

### References
1. T. Müller, F. Rousselle, J. Novák, and A. Keller. *Real-time neural radiance caching for path tracing.* ACM TOG (SIGGRAPH), 2021.
2. T. Müller, A. Evans, C. Schied, and A. Keller. *Instant neural graphics primitives with a multiresolution hash encoding.* ACM TOG (SIGGRAPH), 2022.
3. B. Bitterli et al. *Spatiotemporal reservoir resampling for real-time ray tracing with direct lighting.* ACM TOG (SIGGRAPH), 2020.
4. Y. Ouyang et al. *ReSTIR GI: Path resampling for real-time path tracing.* Computer Graphics Forum (HPG), 2021.
5. C. Schied et al. *Spatiotemporal variance-guided filtering: Real-time reconstruction for path-traced global illumination.* HPG, 2017.
6. D. Zhdan. *ReBLUR: A hierarchical recurrent denoiser.* Ch. 49 in *Ray Tracing Gems II*, Apress, 2021.
7. S. Bako et al. *Kernel-predicting convolutional networks for denoising Monte Carlo renderings.* ACM TOG (SIGGRAPH), 2017.
8. B. Karis. *High-quality temporal supersampling.* SIGGRAPH Advances in Real-Time Rendering in Games, 2014.
9. A. Panteleev. *Rendering perfect reflections and refractions in path-traced games.* NVIDIA Technical Blog, Aug. 2020.
10. E. Turquin. *Practical multiple scattering compensation for microfacet models.* ILM Technical Memo, 2019.
11. J. Back, B.-S. Hua, T. Hachisuka, and B. Moon. *Input-dependent uncorrelated weighting for Monte Carlo denoising.* SIGGRAPH Asia, 2023.
12. J. Bokšanský and D. Meister. *Neural visibility cache for real-time light sampling.* arXiv:2506.05930, 2025.
13. J. Zhou, C. Zhou, J. Cao, M. Macklin, and A. He Chen. *Neural deformable optimizer.* arXiv preprint, 2026.
14. Z. Li et al. *Fourier neural operator for parametric partial differential equations.* ICLR, 2021.
