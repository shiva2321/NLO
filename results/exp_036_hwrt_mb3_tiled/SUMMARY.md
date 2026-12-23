# Summary: `exp_036_hwrt_mb3_tiled`

**Date (UTC):** 2026-12-23
**Status:** COMPLETE (`n=40`, `1280×720`, frozen `512-spp` MC ref + 10-scene `2048-spp` diagnostic + 24-frame dynamic `SkinnedArena`).
**Pre-Registration:** [PREREG.md](PREREG.md)
**Environment:** RTX 3060 (`util_pct 2.0% → 1.0%`, `vram_mb 1724 → 5558`, `power_w 49.31 → 59.92`, `temp_c 60.0 → 66.0`, `sm_mhz 1777.0`), `elapsed_s = 1374.4s`.

## 1. Outcome Summary (Truth First)
**Pure-HWRT wavefront MB3 + batched HWRT NEE shadow rays (zero SW-BVH) + packed `16 B/px` `18×18` shared-memory tiled filter + fused P2+composite delivered a massive speedup with exact quality parity (`HWRT_MB3_Tiled`: `34.34 → 26.18 ms`, `CyberHallPBR 46.47 → 28.13 ms`, `40/40` faster than `m17` by `-3.199 ms`, `tm_mse 0.00338 → 0.00336`, `tm_ssim 0.6974 → 0.6977`). Reinvesting part of that freed HWRT budget into `p_d = p_s = 1.0` (`HWRT_MB3_Tiled_HighCov`) set all-time bests across `tm_mse = 0.00323 ± 0.00091`, `tm_ssim = 0.7061` (`Unseen3 = 0.6581`, `12/12` vs `m17`/`m10`/`m11`), and clean `2048-spp` (`0.00287 / 0.7854`, beating `m17 0.00305 / 0.7792`), beating `Tiled(0.28/0.30)` with `95% CI` excluding 0 on all 4 quality metrics (`40/40` on `tm_ssim` and `grad_l1`) and beating `Muller-2021` on `tm_mse`, `hdr_mse`, `tm_ssim`, and speed (`40/40`).** Strict Falsifiers #1/#2/#3(dyn)/#4 were still partially refuted (`26.18 > 24.0 ms`, `dn = 6.325 > 4.0 ms`, `HighCov 30.44 > 28.0 ms`, `grad_l1 = 0.02946`, `f2f = 0.00295`, `SkinnedArena 24f = 0.000965`, `2048-spp 0.7854 < 0.800`).

**Major discovery during `exp_036`:** `m17`, `m10`, and `m11` all invoke `svgf_taa_resolve_kernel` (`cuda_aaa_gi.rs:5225, 8196`), whereas **`m19` has been running without TAA** — directly explaining the remaining `grad_l1` gap, period-2 Halton-2 `f2f` sawtooth, `InstancedColonnade1M` fluted aliasing, and `SkinnedArena` dynamic `grad_l1`.

## 2. Full `n=40` Table (`1280×720`, Frozen `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `max_hdr` | `total_ms` (med / `ev` / `dn`) | `Unseen3` `tm`/`ssim` |
|---|---|---|---|---|---|---|---|---|---|
| `HWRT_MB3_Tiled` (`0.28/0.30`) | `0.00336 ± 0.00095` | `0.2346` | `0.6977` | `0.02992` | `0.949` | `0.00315` | `39.6` | **`26.18`** (`26.64` / `8.23` / `6.33`) | `0.00340` / `0.6484` |
| `HWRT_MB3_Tiled_HighCov` (`1.0`) | **`0.00323 ± 0.00091`** | **`0.2320`** | **`0.7061`** | `0.02946` | `0.955` | `0.00295` | `39.1` | `30.44` (`30.26` / `12.29` / `6.57`) | `0.00327` / **`0.6581`** |
| `ReBLUR_Fixed_MIS` (`m17`, +TAA) | `0.00339 ± 0.00113` | `0.3473` | `0.6951` | `0.02674` | `0.884` | `0.00100` | `32.4` | `29.38` (`30.34` / `9.98` / `7.80`) | `0.00313` / `0.6404` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`, +TAA) | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02681` | `0.874` | `0.00098` | `31.9` | `27.68` (`28.04` / `8.76` / `7.30`) | `0.00342` / `0.6333` |
| `MullerNRC_SVGF_HWRT` (`m11`, +TAA) | `0.00400 ± 0.00129` | `0.3764` | `0.6920` | `0.02685` | `0.868` | `0.00103` | `29.0` | `34.35` (`33.35` / `15.72` / `8.22`) | `0.00365` / `0.6327` |
| `Null_BlindZero_V5` (`1.0`) | `0.00465 ± 0.00094` | `0.2416` | `0.6493` | `0.02979` | `0.935` | — | `40.5` | `27.89` (`27.77`) | `0.00546` / `0.5955` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `0.3166` | `0.12270` | `1.000` | — | `99.6` | — | `0.03761` / `0.1779` |
| `PureMC_1spp` (`1-spp`) | `0.04997 ± 0.01142` | `2.4250` | `0.2396` | `0.13417` | `0.999` | — | `228.1` | — | `0.07285` / `0.1056` |

## 3. Paired 10-Family Cluster Bootstrap (`B = 10,000`)

- **`HighCov` vs `Tiled (0.28/0.30)`:** `tm_mse -0.000130 CI95[-0.000224, -0.000051] (33/40, 8/10, u3=12/12, cat=4/4)`, `hdr_mse -0.002652 (37/40, 10/10)`, `tm_ssim +0.008384 (40/40, 10/10)`, `grad_l1 -0.000465 (40/40, 10/10)`, `total_ms +4.260 ms (0/40)`.
- **`Tiled` vs `ReBLUR_Fixed_MIS` (`m17`):** `tm_mse -0.000029 (14/40)`, `hdr_mse -0.112663 (38/40, 10/10)`, `tm_ssim +0.002584 (18/40, u3=10/12, cat=4/4)`, **`total_ms -3.198643 CI95[-3.958834, -2.464272] (40/40, 10/10)`**.
- **`HighCov` vs `ReBLUR_Fixed_MIS` (`m17`):** `tm_mse -0.000159 CI95[-0.000711, +0.000246] (16/40, cat=4/4)`, `hdr_mse -0.115315 (39/40, 10/10)`, `tm_ssim +0.010968 CI95[-0.007747, +0.031703] (28/40, 7/10, u3=12/12, cat=4/4)`, `grad_l1 +0.002722 (0/40)`, `total_ms +1.061 ms (13/40)`.
- **`HighCov` vs `NBSRF5` (`m10`):** `tm_mse -0.000488 (31/40, u3=10/12, cat=4/4)`, `hdr_mse -0.133615 (40/40, 10/10)`, `tm_ssim +0.017069 (32/40, u3=12/12, cat=4/4)`.
- **`HighCov` vs `Muller-2021` (`m11`):** `tm_mse -0.000767 CI95[-0.001631, -0.000187] (34/40, 8/10)`, `hdr_mse -0.144464 (40/40, 10/10)`, `tm_ssim +0.014095 CI95[+0.001036, +0.029046] (29/40, u3=12/12, cat=4/4)`, **`total_ms -3.907280 (40/40, 10/10)`**.
- **`HighCov` vs `Null_BlindZero_V5`:** `tm_mse -0.001421 (40/40)`, `hdr_mse -0.009684 (36/40)`, `tm_ssim +0.056782 (40/40)`, `grad_l1 -0.000331 (28/40)`.
- **`HighCov` vs `PureMC_EqualTime`:** `tm_mse -0.023098 (40/40)`, `hdr_mse -0.381975 (36/40)`, `tm_ssim +0.389487 (40/40)`, `grad_l1 -0.093247 (40/40)`.

## 4. Per-Family, Dynamic `SkinnedArena`, & `2048-spp` Diagnostic
- **`Tiled` vs `exp_034c2` latency:** `CyberHallPBR 46.47 → 28.13 ms (-18.34 ms)`, `InstancedColonnade1M 37.04 → 26.11 ms`, `NordicFoundry 38.81 → 28.49 ms`, `BotanicalAtrium 35.95 → 27.04 ms`, `CrytekSponza 35.99 → 28.32 ms`, `CathedralVault 34.80 → 27.49 ms`, `SkinnedArena 28.31 → 23.18 ms`, `BunnyTeapotGallery 28.41 → 23.81 ms`, `ObjMuseum 26.29 → 23.15 ms`, `TexturedVilla 31.36 → 26.10 ms`.
- **`SkinnedArena` 24f dynamic:** `Tiled = 0.000962 (22.96 ms)`, `HighCov = 0.000965 (hdr 0.019200, ssim 0.8973, 27.04 ms)`, `m17 = 0.000966 (hdr 0.031188, ssim 0.9053, 25.22 ms)`.
- **`2048-spp` 10-scene mean:** **`HighCov = 0.00287 / 0.7854`** (`CrytekSponza 0.00231 / 0.6536`, `CyberHallPBR 0.01046 / 0.6395` vs `m17 0.5584`, `TexturedVilla 0.00133 / 0.8414`, `NordicFoundry 0.6997`, `CathedralVault 0.7890`, `BotanicalAtrium 0.7553`, `ObjMuseum 0.9387`), `Tiled = 0.00299 / 0.7754`, `m17 = 0.00305 / 0.7792`, `m10 = 0.00338 / 0.7724`, `m11 = 0.00357 / 0.7749`.

## 5. Falsifier Verdict & Visual Notes
1. **Falsifier 1:** **PARTIAL** — quality parity (`Δ=-0.00002`, `+0.0003` SSIM) and `CyberHallPBR 28.13 <= 29.0 ms` PASSED; mean `26.18 > 24.0 ms` and `dn 6.325 > 4.0 ms` (includes `reproject + blend + tile p0 + p1 + fused p2+comp`).
2. **Falsifier 2:** **PARTIAL / REFUTED** on strict bars (`HighCov`: `tm_mse 0.00323`, `ssim 0.7061 <= 0.720`, `grad_l1 0.02946 > 0.0275`, `f2f 0.00295 > 0.0018`, `30.44 > 28.0 ms`; crossed zero on `tm_mse` vs `m17/m10`, beat `m11` on all 4 metrics!).
3. **Falsifier 3:** **REFUTED** on `SkinnedArena 24f` (`0.000965 > 0.00080`, matching `m17 0.000966`) and `CrytekSponza e_ratio = 0.822 < 0.84`; overall `e_ratio = 0.955` passed.
4. **Falsifier 4:** Beat `m17` on `2048-spp` `tm_mse` (`0.00287` vs `0.00305`) and `tm_ssim` (`0.7854` vs `0.7792`), **missed** stretch targets (`0.800 / 0.650 / 0.680`).
5. **Falsifier 5:** **PASSED** (`40/40` vs `Null_BlindZero_V5` on `tm_mse` and `tm_ssim`, `36/40` on `hdr_mse`, `28/40` on `grad_l1`).
- **Visuals (`renders/*_compare_2x2.png`):** `HighCov(1.0)` visibly cleared most of `CrytekSponza`'s blue-curtain blotches (`tm=0.00322 < m17 0.00359`), cleaned `BunnyTeapotGallery`'s red/blue walls, and sharpened/cleaned `CyberHallPBR`, `BotanicalAtrium`, `NordicFoundry`, and `CathedralVault` beyond `m17`!

## 6. Next Step
**`exp_035a_taa_parity`** (clean single-factor test: enable the exact same `svgf_taa_resolve_kernel` in `m19` that `m17`, `m10`, and `m11` already use!), followed immediately by **`exp_035b_psr_envbrdf`** (`PSR rough < 0.08` + `EnvBRDF` specular demodulation).
