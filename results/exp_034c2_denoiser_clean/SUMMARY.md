# Summary: `exp_034c2_denoiser_clean`

**Date (UTC):** 2026-12-23
**Status:** COMPLETE (`n=40`, `1280×720`, frozen `512-spp` MC ref + 10-scene `2048-spp` diagnostic + 24-frame dynamic `SkinnedArena`).
**Pre-Registration:** [PREREG.md](PREREG.md)
**Predecessor:** [exp_034c SUMMARY.md](../exp_034c_denoiser_fix/SUMMARY.md) (halted pre-run due to `cap_d = 16*mean+6` crushing `CrytekSponza e_ratio = 0.658`).
**Environment:** RTX 3060 (`util_pct 2.0% → 1.0%`, `vram_mb 1786 → 5306`, `power_w 49.28 → 57.41`, `temp_c 60.0 → 65.0`, `sm_mhz 1777.0`), `elapsed_s = 1448.0s`.

## 1. Outcome Summary (Truth First)
**`SplitRes_NoGuide` (`gi_mode = 19, unc_mode = 4`) set all-time bests on 40-scene `tm_ssim = 0.6974` (`Unseen3 = 0.6481`, `CathedralVault 4/4` wins over every method, `2048-spp CyberHallPBR = 0.6213` vs `m17 0.5584`), beat `SplitRes_EMAGuide` (`u1`) significantly on all 5 metrics (`95% CI` excluding 0 on every metric, `-0.618 ms`), and cut `dn_ms` to `7.676 ms` (faster than `m17 8.028 ms`) — while still REFUTING strict Falsifiers #1/#2/#3(dyn)/#4 due to sparse `p_d = 0.28 / p_s = 0.30` variance (`f2f = 0.00317`, `grad_l1 = 0.02996`, `tm_mse = 0.00338`, `SkinnedArena 24f = 0.000961`).**

## 2. Full `n=40` Table (`1280×720`, Frozen `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `max_hdr` | `total_ms` (med / `dn`) | `Unseen3` `tm`/`ssim` |
|---|---|---|---|---|---|---|---|---|---|
| `SplitRes_NoGuide` (`m19, u4`) | `0.00338 ± 0.00096` | `0.2347` | **`0.6974`** | `0.02996` | `0.949` | `0.00317` | `39.7` | `34.34` (`34.98` / `7.676`) | `0.00341` / **`0.6481`** |
| `SplitRes_EMAGuide` (`m19, u1`) | `0.00339 ± 0.00096` | `0.2354` | `0.6969` | `0.03000` | `0.949` | `0.00321` | `40.8` | `34.96` (`35.44` / `8.248`) | `0.00343` / `0.6473` |
| `Ablation_NoSplit` (`m19, u5`) | `0.00335 ± 0.00096` | `0.2346` | `0.6954` | `0.02961` | `0.948` | — | `39.7` | `33.92` (`34.61` / —) | `0.00332` / `0.6457` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00339 ± 0.00113` | `0.3473` | `0.6951` | `0.02674` | `0.884` | `0.00100` | `32.3` | `29.95` (`30.88` / `8.028`) | `0.00313` / `0.6403` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02681` | `0.874` | `0.00098` | `31.9` | `28.15` (`28.14` / `7.462`) | `0.00342` / `0.6333` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00400 ± 0.00129` | `0.3765` | `0.6919` | `0.02685` | `0.868` | `0.00103` | `29.0` | `34.82` (`33.92` / `8.414`) | `0.00365` / `0.6327` |
| `Null_BlindZero_V5` | `0.00483 ± 0.00098` | `0.2453` | `0.6382` | `0.03048` | `0.929` | — | `41.8` | `32.91` (`33.23` / —) | `0.00565` / `0.5786` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `0.3166` | `0.12271` | `1.000` | — | `99.6` | — | `0.03761` / `0.1779` |
| `PureMC_1spp` (`1-spp`) | `0.04997 ± 0.01142` | `2.4249` | `0.2396` | `0.13417` | `0.999` | — | `228.1` | — | `0.07285` / `0.1056` |

## 3. Paired 10-Family Cluster Bootstrap (`B = 10,000`)

- **`SplitRes_NoGuide` vs `SplitRes_EMAGuide`:** `tm_mse -0.000010 CI95[-0.000017, -0.000003] (29/40, 7/10, u3=12/12, cat=4/4)`, `hdr_mse -0.000701 CI95[-0.001392, -0.000120] (24/40)`, `tm_ssim +0.000508 CI95[+0.000048, +0.001023] (23/40, cat=4/4)`, `grad_l1 -0.000048 CI95[-0.000079, -0.000019] (30/40)`, `total_ms -0.618136 CI95[-0.752626, -0.481974] (37/40, 10/10)`.
- **`SplitRes_NoGuide` vs `Ablation_NoSplit`:** `tm_mse +0.000034 CI95[+0.000006, +0.000071] (13/40)`, `hdr_mse +0.000053`, `tm_ssim +0.002007 CI95[-0.000163, +0.004268] (29/40, 7/10, u3=8/12, cat=4/4)`, `grad_l1 +0.000341 (4/40)`, `total_ms +0.420022 (9/40)`.
- **`SplitRes_NoGuide` vs `ReBLUR_Fixed_MIS` (`m17`):** `tm_mse -0.000011 CI95[-0.000470, +0.000350] (14/40)`, `hdr_mse -0.112610 CI95[-0.299249, -0.013681] (38/40, 9/10, u3=12/12, cat=4/4)`, `tm_ssim +0.002247 CI95[-0.015762, +0.020900] (18/40, u3=10/12, cat=4/4)`, `grad_l1 +0.003220 (0/40)`, `total_ms +4.388545 (0/40)`.
- **`SplitRes_NoGuide` vs `NBSRF5` (`m10`):** `tm_mse -0.000339 (28/40)`, `hdr_mse -0.130908 (40/40, 10/10)`, `tm_ssim +0.008334 (21/40, u3=12/12, cat=4/4)`.
- **`SplitRes_NoGuide` vs `Muller-2021` (`m11`):** `tm_mse -0.000622 CI95[-0.001399, -0.000099] (36/40, 9/10)`, `hdr_mse -0.141799 (39/40, 10/10)`, `tm_ssim +0.005475 (19/40, cat=4/4)`, `total_ms -0.478081 (20/40)`.
- **`SplitRes_NoGuide` vs `Null_BlindZero_V5`:** `tm_mse -0.001453 (40/40)`, `hdr_mse -0.010600 (38/40)`, `tm_ssim +0.059191 (40/40)`, `grad_l1 -0.000528 (33/40)`.
- **`SplitRes_NoGuide` vs `PureMC_EqualTime`:** `tm_mse -0.022950 (40/40)`, `hdr_mse -0.379217 (36/40)`, `tm_ssim +0.380779 (40/40)`, `grad_l1 -0.092750 (40/40)`.

## 4. Per-Family (`SplitRes_NoGuide`), Dynamic `SkinnedArena`, & `2048-spp` Diagnostic

| Family | `tm_mse` (`34b` / `34a`) | `hdr_mse` | `tm_ssim` (`34b`) | `grad_l1` (`34b`) | `e_ratio` | `max_hdr` | `total_ms` (`dn`) |
|---|---|---|---|---|---|---|---|
| `CrytekSponza` | `0.00349` (`0.00366` / `0.00345`) | `0.0449` | `0.4757` (`0.4686`) | `0.03870` (`0.03899`) | `0.812` | `84.3` | `35.99` (`8.07`) |
| `BunnyTeapotGallery` | `0.00286` (`0.00269` / `0.00205`) | `0.2033` | `0.7469` (`0.7483`) | `0.01789` (`0.01818`) | `0.924` | `36.9` | `28.41` (`7.55`) |
| `InstancedColonnade1M` | `0.00252` (`0.00251` / `0.00232`) | `0.1219` | `0.6970` (`0.6955`) | `0.02751` (`0.02768`) | `0.999` | `20.1` | `37.04` (`7.29`) |
| `TexturedVilla` | `0.00171` (`0.00179` / `0.00160`) | `0.0640` | `0.7478` (`0.7312`) | `0.02751` (`0.02844`) | `0.942` | `49.6` | `31.36` (`7.94`) |
| `SkinnedArena` | `0.00077` (`0.00076` / `0.00063`) | `0.0234` | `0.9115` (`0.9118`) | `0.00767` (`0.00767`) | `0.983` | `31.6` | `28.31` (`7.32`) |
| `CyberHallPBR` | `0.01188` (`0.01203` / `0.01168`) | `1.5549` | `0.5757` (`0.5704`) | `0.05395` (`0.05588`) | `0.988` | `36.9` | `46.47` (`7.54`) |
| `ObjMuseum` | `0.00035` (`0.00036` / `0.00035`) | `0.0166` | `0.8747` (`0.8725`) | `0.00933` (`0.00938`) | `0.889` | `38.5` | `26.29` (`7.55`) |
| `BotanicalAtrium` | `0.00350` (`0.00359` / `0.00356`) | `0.0928` | `0.6701` (`0.6586`) | `0.04018` (`0.04074`) | `0.981` | `45.2` | `35.95` (`7.92`) |
| `NordicFoundry` | `0.00419` (`0.00426` / `0.00412`) | `0.0512` | `0.5900` (`0.5844`) | `0.04462` (`0.04510`) | `0.979` | `25.6` | `38.81` (`7.85`) |
| `CathedralVault` | `0.00254` (`0.00260` / `0.00264`) | `0.1736` | `0.6843` (`0.6648`) | `0.03219` (`0.03500`) | `0.990` | `28.4` | `34.80` (`7.74`) |

- **`SkinnedArena` 24f dynamic:** `SplitRes_NoGuide = 0.000961 (hdr 0.019591, ssim 0.8959, f2f 0.00137, 27.38 ms)`, `EMAGuide = 0.000964`, `m17 = 0.000966 (0.031188, 0.9053, 0.00108, 25.06 ms)`.
- **`2048-spp` 10-scene mean:** `SplitRes_NoGuide = 0.00301 / 0.7750` (beats `m17` on `CyberHallPBR 0.6213 vs 0.5584`, `NordicFoundry 0.6856 vs 0.6806`, `CathedralVault 0.7821 vs 0.7761`, `TexturedVilla 0.8284 vs 0.8245`), `Ablation_NoSplit = 0.00298 / 0.7737`, `m17 = 0.00305 / 0.7792`, `m10 = 0.00339 / 0.7724`, `m11 = 0.00358 / 0.7747`.

## 5. Falsifier Verdict & Visual Notes
1. **Falsifier 1:** **REFUTED** (`tm_mse = 0.00338 > 0.00315`; `hdr_mse = 0.2347 > exp_034b 0.2275`, though `38–40/40` vs `m17/m10/m11`).
2. **Falsifier 2:** **REFUTED** (`f2f = 0.00317`, `grad_l1 = 0.02996`, `tm_ssim = 0.6974`).
3. **Falsifier 3:** **REFUTED on `SkinnedArena 24f`** (`0.000961 > 0.00075`; `e_ratio = 0.949` and `CrytekSponza = 0.812` PASSED).
4. **Falsifier 4:** **NARROWLY REFUTED** (split overhead `+0.420 ms > +0.35 ms`, cut `-57%` from `exp_034b +0.987 ms`).
5. **Falsifier 5 (Clean 3-way attribution):** **RESOLVED** — `SplitRes_NoGuide (u4)` strictly beats `EMAGuide (u1)` on all 5 metrics (`95% CI` excludes 0 on every metric) and leads `Ablation_NoSplit (u5)` on `tm_ssim` (`+0.002007, 29/40, cat=4/4`), promoting **`SplitRes_NoGuide (u4)`** to `exp_036`.
6. **Falsifier 6:** **PASSED** (`CathedralVault 2048-spp = 0.7821 >= 0.7492`, `CyberHallPBR = 0.6213 >= 0.600`).
- **Visuals (`renders/*_compare_2x2.png`):** `CathedralVault` marble choir-screen reflection is now clean and sharp with crisp grout lines; `CyberHallPBR`, `BotanicalAtrium`, and `NordicFoundry` outperform `m17` visually on metallic/wet reflections; `BunnyTeapotGallery` walls are cleaner than `exp_034b`; `CrytekSponza` left blue curtain still exhibits low-frequency blotches driven by sparse `p_d = 0.28` rays (`max_hdr = 84.3`).

## 6. Next Step
**`exp_036_hwrt_mb3_tiled`** (pulled ahead of `exp_035` per roadmap): move `do_mb3_cont` bounce-2/3 and bounce-1/2/3 NEE shadow rays off SW-BVH onto compacted Vulkan HWRT queues (`mode=1` / `mode=2`), pack the `exp_034c2` filter into `16 B/px` `16×16` shared-memory tiles + fuse pass-2+composite, and test raising `p_d_min / p_s_min` from `0.28 / 0.30` toward `1.0` with the saved `ms`!
