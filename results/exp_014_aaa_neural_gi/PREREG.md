# Pre-Registration — `exp_014_aaa_neural_gi`

## 1. Claim & Headline Metrics
- **Claim:** On 5 diverse AAA-style scenes (`TexturedVilla`, `InstancedColonnade1M` with `>1,000,000` effective instanced triangles and `1,536` emissives, `SkinnedArena` with 2-bone LBS vertex skinning and dynamic spotlights, `CyberHallPBR` with normal-mapped metal panels and wet obsidian puddles, and `ObjMuseum` parsed from `.obj`/`.mtl` with `vt` UVs), our native Rust + CUDA `sm_86` FP16 WMMA Tensor-Core Split-Lobe Neural GI engine (`TLAS/BLAS + PBR Texture Atlas + O(1) Walker Alias ReSTIR DI + FP16 WMMA Hash-NRC + Half-Res Checkerboard Glossy Ray + Dual Diffuse/Specular SVGF`) achieves:
  1. **Quality vs Equal-Time Pure MC (`720p`):** Substantially lower tonemapped MSE (`tm_mse`, lower is better) and higher structural similarity (`tm_ssim`, higher is better) against converged **`512-spp` unbiased Pure MC references** than equal-time Pure MC across all `n = 25` held-out test scenes (`TEST_SEEDS_AAA = 11000..11024`), AND beats `ZeroInd` on glossy/mirror scenes (`CyberHallPBR`, `TexturedVilla`).
  2. **Throughput (`720p` & `1080p`):** Real-time interactive frame rates (`>= 45 FPS` mean across all 5 families at `1280x720`, including `>1M` effective instanced triangles, and real-time `1920x1080` rendering), with measurable stage-level acceleration from FP16 WMMA training/inference and `O(1)` Walker Alias Table over `O(log N)` CDF.
  3. **Hardware RT Scaling & Zero-Copy Vulkan Interop:** Native Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` on RTX 3060 achieves sub-millisecond (`< 1.0 ms`) primary + shadow ray tracing at `720p` even on `>1,000,000` effective instanced triangles (`>= 4x` faster than CUDA SW TLAS), and `VK_KHR_external_memory_win32` + `cuImportExternalMemory` achieves bit-accurate (`max_u8_diff <= 2`) zero-copy CUDA->Vulkan VRAM transfer.
  4. **Dynamic Skinning & Thin-Wall Separation:** 2-bone LBS animated hero (`SkinnedArena`) tracks motion vectors without temporal ghosting or divergence, and `TexturedVilla`'s `6 cm` interior wall maintains `> 10x` radiance separation between sunlit Room A and dark Room B.

## 2. Falsifiers
The claim is **FALSIFIED** (must be reported as `REFUTED` or limited honestly) if on the frozen held-out test split (`TEST_SEEDS_AAA = 11000..11024`, `n = 25`):
- `SplitLobe` fails to beat equal-time Pure MC on mean `tm_mse` or `tm_ssim` against `512-spp` references, OR
- Any null control (`NoNRC`, `Untrained`, `BlindZero`, `StaticWrong`) matches or beats `SplitLobe` on `tm_mse`, OR
- `SplitLobe` fails to improve `tm_mse` over `ZeroInd` on `CyberHallPBR` glossy reflections, OR
- CUDA->Vulkan zero-copy external memory fails exact roundtrip (`max_u8_diff > 2`).

## 3. Frozen Protocol
- **Hardware:** Single NVIDIA GeForce RTX 3060 (`12 GB VRAM`, `sm_86`, CUDA 13.5, Vulkan 1.3 with `VK_KHR_ray_query` & `VK_KHR_external_memory_win32`).
- **Resolution & Convergence:**
  - Primary accuracy & latency evaluation at **`1280x720` (`720p`)** across `n = 25` held-out test seeds (`5` per family).
  - Converged unbiased ground-truth reference: **`512 spp` (`max_bounces = 8`)** per scene using `tlas_pure_mc_kernel` (exact same TLAS/BLAS, PBR textures, normal maps, sky/fog, and MIS).
  - Additional throughput & scaling table at **`1920x1080` (`1080p`)** across all 5 families.
  - Per-scene evaluation trajectory: `16`-frame smooth dynamic camera sweep (plus live `animate_scene(t)` on `SkinnedArena`), measuring metrics on the final frame (`frame 15`) and steady-state latency averaged over frames `8..15` (after GPU clock warmup).
- **Disjoint Splits:**
  - **Validation split (`n = 25`):** `VAL_SEEDS_AAA = 10000..10024` (5 seeds x 5 families).
  - **Held-out Test split (`n = 25`):** `TEST_SEEDS_AAA = 11000..11024` (5 seeds x 5 families). Zero overlap.
- **Metrics:**
  - `tm_mse`: Mean squared error on Reinhard-tonemapped HDR `x / (1 + x)` against `512-spp` reference (primary accuracy metric, lower is better).
  - `hdr_mse` & `hdr_rel_l2`: Linear HDR error metrics (reported alongside `tm_mse`).
  - `tm_ssim`: 8x8 block SSIM on tonemapped luminance `[0, 1]` against `512-spp` reference (higher is better).
  - `total_ms` / `FPS` and per-stage breakdown (`gbuf_ms`, `restir_ms`, `nrc_train_ms`, `nrc_eval_ms`, `svgf_ms`).
  - All headline stats reported with mean, SD, 95% CI (`1.96 * SD / sqrt(n)`), min, max, and per-seed values.

## 4. Oracles & Controls
- **Zero Offline Training Data:** Hash-NRC weights are freshly initialized per scene (`reset_cache(seed)`) and trained purely online from self-consistent 3-bounce suffix rays during the 16-frame sequence. No pre-trained weights, no reference peeking, no answer conditioning.
- **Mandatory Null Controls (run in the exact same frozen test script):**
  1. `NoNRC` (`use_nrc = False`, `gi_mode = 0`): ReSTIR DI + SVGF only (direct light, zero indirect bounce).
  2. `Untrained` (`train_steps = 0`, `gi_mode = 0`): Fresh random untrained Hash-NRC weights.
  3. `BlindZero` (`blind_zero = True`, `gi_mode = 0`): Spatial/directional inputs zeroed inside Hash-NRC.
  4. `StaticWrong` (`gi_mode = 0`): Hash-NRC trained on a *different* scene (`ObjMuseum` -> evaluated on target scene without retraining).
- **Baselines & Ablations (run in the exact same script on identical test scenes):**
  1. `PureMC_1spp` and `PureMC_EqualTime` (`spp` matched to `SplitLobe` frame time, rounded up to at least `2 spp` for fair/generous baseline comparison!).
  2. `ZeroInd` (`gi_mode = 0`, 0 indirect rays) vs `SplitLobe` (`gi_mode = 2`, 0 diffuse rays + half-res glossy rays) vs `Hyb1B` (`gi_mode = 1`, full-res 1-bounce).
  3. `FP16_WMMA` vs `FP32_Scalar` inference parity & timing ablation.
  4. `Walker_Alias_O1` vs `BinarySearch_CDF_OlogN` ReSTIR timing ablation on `InstancedColonnade1M` (`1,536` emissives).
  5. `Dual_SVGF` (`dual_lobe = True`) vs `Single_SVGF` (`dual_lobe = False`) ablation on `CyberHallPBR`.
  6. `Vulkan_HW_RT` (`VK_KHR_ray_query`) vs `CUDA_SW_TLAS` across all 5 scene scales (`~5K` -> `1,012,680` effective instanced tris).

## 5. Validation Tuning Budget
- At most `6` candidate configurations tried on `VAL_SEEDS_AAA` (`lr`, `ema_decay`, `train_steps`, `train_rays`), logged with `_meta` in `results/exp_014_aaa_neural_gi/tuning_log.json`. The single winning configuration is frozen and evaluated ONCE on `TEST_SEEDS_AAA`.
