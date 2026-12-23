# Summary: `exp_034b_split_residual`

**Date (UTC):** 2026-12-23
**Status:** COMPLETE (`n=40`, `1280×720`, frozen `512-spp` MC ref + 10-scene `2048-spp` diagnostic + 24-frame dynamic `SkinnedArena`).
**Pre-Registration:** [PREREG.md](PREREG.md)
**Artifacts:** [results.json](results.json), [paired_analysis.json](paired_analysis.json), `renders/*_compare_2x2.png`
**Environment:** RTX 3060 (`util_pct 11.0% → 4.0%`, `vram_mb 2369 → 5334`, `power_w 51.73 → 53.17`, `temp_c 62.0 → 65.0`, `sm_mhz 1777.0`), `elapsed_s = 1438.0s`.

## 1. Outcome Summary (Truth First)
**`exp_034b_split_residual` REFUTED 5 of its 6 pre-registered falsifiers on the headline `n=40` suite**, while improving `tm_ssim` and `grad_l1` on all 4 metallic/fluted families (`CyberHallPBR`, `BotanicalAtrium`, `NordicFoundry`, `CathedralVault`) and decisively validating the lagged-EMA neural guide over the noisy-luma-guide null control (`40/40` on `tm_mse`, `tm_ssim`, `grad_l1`).

- **`SplitRes_EMAGuide` (`m19, unc_mode=1`):** `tm_mse = 0.00342 ± 0.00097` (regressed from `exp_034a` `0.00324`), `hdr_mse = 0.2275` (regressed from `0.1990`), `tm_ssim = 0.6906` (`+0.0017` vs `0.6889`), `grad_l1 = 0.03071` (`-0.00103` vs `0.03174`), `e_ratio = 0.956`, `f2f = 0.00360`, `max_hdr = 52.6`, `total_ms = 35.49` (`med 35.71, max 50.24`; `gbuf=1.035, restir=5.783, train=5.136, eval=15.024, dn=8.508`).

## 2. Full `n=40` Table (`1280×720`, Frozen `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `max_hdr` | `total_ms` (med / `dn`) | `Unseen3` `tm`/`ssim` |
|---|---|---|---|---|---|---|---|---|---|
| `SplitRes_EMAGuide` (`m19, u1`) | `0.00342 ± 0.00097` | `0.2275` | `0.6906` | `0.03071` | `0.956` | `0.00360` | `52.6` | `35.49` (`35.71` / `8.508`) | `0.00348` / `0.6359` |
| `Null_NoisyLumaGuide` (`m19, u2`) | `0.00433 ± 0.00111` | `0.2570` | `0.6222` | `0.03835` | `0.956` | — | `55.6` | `35.37` (`35.98` / —) | `0.00454` / `0.5403` |
| `Ablation_NoSplit` (`m19, u3`) | `0.00340 ± 0.00097` | `0.2275` | `0.6887` | `0.03047` | `0.956` | — | `52.6` | `34.50` (`35.07` / —) | `0.00344` / `0.6335` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00339 ± 0.00113` | `0.3473` | `0.6951` | `0.02674` | `0.884` | `0.00100` | `32.3` | `30.21` (`31.21` / `8.078`) | `0.00313` / `0.6404` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00372 ± 0.00129` | `0.3656` | `0.6891` | `0.02680` | `0.874` | `0.00098` | `31.9` | `28.38` (`28.31` / `7.560`) | `0.00342` / `0.6334` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00400 ± 0.00129` | `0.3765` | `0.6919` | `0.02685` | `0.868` | `0.00103` | `29.0` | `35.18` (`34.06` / `8.548`) | `0.00365` / `0.6327` |
| `Null_BlindZero_V5` | `0.00474 ± 0.00100` | `0.2359` | `0.6387` | `0.03101` | `0.930` | — | `52.9` | `33.78` (`34.39` / —) | `0.00541` / `0.5701` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `0.3166` | `0.12271` | `1.000` | — | `99.6` | — | `0.03761` / `0.1779` |
| `PureMC_1spp` (`1-spp`) | `0.04997 ± 0.01142` | `2.4249` | `0.2396` | `0.13417` | `0.999` | — | `228.1` | — | `0.07285` / `0.1056` |

## 3. Paired 10-Family Cluster Bootstrap (`B = 10,000`)

- **`SplitRes_EMAGuide` vs `ReBLUR_Fixed_MIS` (`m17`):** `tm_mse = +0.000032 CI95[-0.000398, +0.000379] (10/40, 2/10)`, `hdr_mse = -0.119794 CI95[-0.311078, -0.017244] (37/40, 10/10)`, `tm_ssim = -0.004520 CI95[-0.021644, +0.014199] (8/40, 2/10)`, `grad_l1 = +0.003970 CI95[+0.002252, +0.005768] (0/40)`, `total_ms = +5.279285 CI95[+3.222366, +8.002182] (0/40)`.
- **`SplitRes_EMAGuide` vs `NBSRF5` (`m10`):** `tm_mse = -0.000295 CI95[-0.001052, +0.000193] (26/40, 6/10)`, `hdr_mse = -0.138076 CI95[-0.353287, -0.022851] (38/40, 10/10)`, `tm_ssim = +0.001546 CI95[-0.017488, +0.024227] (13/40, 3/10)`, `grad_l1 = +0.003901 (0/40)`, `total_ms = +7.101316 (0/40)`.
- **`SplitRes_EMAGuide` vs `Muller-2021` (`m11`):** `tm_mse = -0.000580 CI95[-0.001338, -0.000061] (35/40, 9/10)`, `hdr_mse = -0.149006 CI95[-0.363886, -0.031482] (38/40, 9/10)`, `tm_ssim = -0.001315 (14/40)`, `grad_l1 = +0.003857 (0/40)`, `total_ms = +0.310221 (17/40)`.
- **`SplitRes_EMAGuide` vs `Null_NoisyLumaGuide`:** `tm_mse = -0.000909 CI95[-0.001266, -0.000540] (40/40, 10/10)`, `hdr_mse = -0.029526 CI95[-0.044890, -0.014702] (34/40, 8/10)`, `tm_ssim = +0.068386 CI95[+0.038258, +0.101013] (40/40, 10/10)`, `grad_l1 = -0.007642 CI95[-0.010809, -0.004438] (40/40, 10/10)`, `total_ms = +0.110851 (18/40)`. Energy bias `mean_|e-1|`: `0.04562` vs `0.04562` (`|mean_e-1|`: `0.04400` vs `0.04401`).
- **`SplitRes_EMAGuide` vs `Ablation_NoSplit`:** `tm_mse = +0.000019 CI95[+0.000003, +0.000040] (16/40, 4/10)`, `hdr_mse = -0.000060 CI95[-0.000218, +0.000098] (23/40, 7/10)`, `tm_ssim = +0.001939 CI95[+0.000373, +0.003569] (31/40, 7/10, u3=8/12, cat=4/4)`, `grad_l1 = +0.000239 (3/40)`, `total_ms = +0.987459 (3/40)`.
- **`SplitRes_EMAGuide` vs `Null_BlindZero_V5`:** `tm_mse = -0.001319 (40/40, 10/10)`, `hdr_mse = -0.008458 (38/40, 10/10)`, `tm_ssim = +0.051939 (40/40, 10/10)`, `grad_l1 = -0.000305 (30/40)`.
- **`SplitRes_EMAGuide` vs `PureMC_EqualTime`:** `tm_mse = -0.022906 (40/40)`, `hdr_mse = -0.386395 (36/40)`, `tm_ssim = +0.374006 (40/40)`, `grad_l1 = -0.091999 (40/40)`.

## 4. Per-Family (`exp_034b` vs `exp_034a`), Dynamic `SkinnedArena`, & `2048-spp` Diagnostic

| Family | `tm_mse` (`34a`) | `hdr_mse` (`34a`) | `tm_ssim` (`34a`) | `grad_l1` (`34a`) | `e_ratio` | `total_ms` (`dn`) |
|---|---|---|---|---|---|---|
| `CrytekSponza` | `0.00366` (`0.00345`) | `0.0509` (`0.0450`) | `0.4686` (`0.4827`) | `0.03899` (`0.03907`) | `0.823` | `36.51` (`8.50`) |
| `BunnyTeapotGallery` | `0.00269` (`0.00205`) | `0.1816` (`0.1477`) | `0.7483` (`0.7570`) | `0.01818` (`0.01858`) | `0.930` | `29.57` (`8.41`) |
| `InstancedColonnade1M` | `0.00251` (`0.00232`) | `0.1211` (`0.1147`) | `0.6955` (`0.6951`) | `0.02768` (`0.02858`) | `1.000` | `38.76` (`8.27`) |
| `TexturedVilla` | `0.00179` (`0.00160`) | `0.0534` (`0.0515`) | `0.7312` (`0.7364`) | `0.02844` (`0.02840`) | `0.958` | `32.54` (`8.80`) |
| `SkinnedArena` | `0.00076` (`0.00063`) | `0.0233` (`0.0214`) | `0.9118` (`0.9152`) | `0.00767` (`0.00819`) | `0.983` | `29.45` (`8.08`) |
| `CyberHallPBR` | `0.01203` (`0.01168`) | `1.5289` (`1.2928`) | `0.5704` (`0.5443`) | `0.05588` (`0.06224`) | `0.991` | `47.36` (`8.30`) |
| `ObjMuseum` | `0.00036` (`0.00035`) | `0.0152` (`0.0143`) | `0.8725` (`0.8694`) | `0.00938` (`0.00953`) | `0.889` | `27.41` (`8.60`) |
| `BotanicalAtrium` | `0.00359` (`0.00356`) | `0.0871` (`0.0892`) | `0.6586` (`0.6551`) | `0.04074` (`0.04118`) | `0.991` | `37.23` (`8.81`) |
| `NordicFoundry` | `0.00426` (`0.00412`) | `0.0512` (`0.0495`) | `0.5844` (`0.5817`) | `0.04510` (`0.04564`) | `0.988` | `39.81` (`8.64`) |
| `CathedralVault` | `0.00260` (`0.00264`) | `0.1621` (`0.1635`) | `0.6648` (`0.6523`) | `0.03500` (`0.03596`) | `1.007` | `36.21` (`8.68`) |

- **`SkinnedArena` 24-frame dynamic stress:** `SplitRes_EMAGuide`: `tm_mse = 0.000928, hdr_mse = 0.019272, tm_ssim = 0.8969, grad_l1 = 0.00823, f2f = 0.00138, 28.70 ms` (vs `m17`: `0.000969 / 0.031207 / 0.9053 / 0.00702 / 0.00108 / 25.08 ms`; `m10`: `0.001028 / 0.031786 / 0.9020 / 0.00700 / 0.00106 / 23.47 ms`).
- **Separate 10-scene `2048-spp` clean-ref diagnostic:** `SplitRes_EMAGuide = 0.00305 / 0.7645`, `Null_NoisyLumaGuide = 0.00396 / 0.6787`, `Ablation_NoSplit = 0.00303 / 0.7629`, `ReBLUR_Fixed_MIS = 0.00305 / 0.7792`, `NBSRF5 = 0.00338 / 0.7725`, `Muller = 0.00358 / 0.7748`, `ref512_vs_2k = 0.00070 / 0.8202`.

## 5. Falsifier Verdict
1. **Falsifier 1 (`tm_mse <= 0.00295` & paired `CI95 < 0` on `tm_mse`/`hdr_mse` vs `m17`/`m10`/`m11`):** **REFUTED** (`tm_mse = 0.00342`; crossed zero vs `m17` and `m10`; `hdr_mse` passed all 3; `tm_mse` passed `m11`).
2. **Falsifier 2 (`grad_l1 <= 0.0265`, `f2f <= 0.0014`, `tm_ssim > 0.700`):** **REFUTED** (`0.03071`, `0.00360`, `0.6906`).
3. **Falsifier 3 (beats `Null_NoisyLumaGuide` on `hdr_mse` AND `|e - 1|` bias):** **PARTIAL / NARROWLY REFUTED** on `|e - 1|` (`hdr_mse` passed `-0.029526`, `34/40`, plus `40/40` on `tm_mse`/`tm_ssim`/`grad_l1`; `mean_|e-1|` tied at `0.04562` vs `0.04562`, `|mean_e-1| 0.04400` vs `0.04401`).
4. **Falsifier 4 (beats `Ablation_NoSplit` on paired `tm_mse` or `tm_ssim`):** **PASSED** on `tm_ssim` (`+0.001939 CI95[+0.000373, +0.003569], 31/40, cat=4/4`), **but** lost slightly on `tm_mse` (`+0.000019`), `grad_l1` (`+0.000239`), and `+0.987 ms`.
5. **Falsifier 5 (`SkinnedArena` 24f dynamic `tm_mse <= 0.00075` & `e_ratio` in `[0.93, 1.03]`):** **REFUTED** (`SkinnedArena 24f tm_mse = 0.000928 > 0.00075`; `e_ratio = 0.956` passed).
6. **Falsifier 6 (`CyberHallPBR` `tm_mse <= 0.0095` & `tm_ssim > 0.60`):** **REFUTED** (`tm_mse = 0.01203, tm_ssim = 0.5704`, though `tm_ssim` rose `+0.0261` and `2048-spp` reached `0.6134` vs `m17 0.5584`, `m11 0.5868`).

## 6. Visual Inspection (`renders/*_compare_2x2.png`) & Root-Cause Diagnosis
- **`CrytekSponza (#33000)`:** Mottled blotches on the left blue curtain and left red banner visibly **worsened** relative to `m17`/`m11` (`SSIM 0.4686` vs `exp_034a 0.4827`).
- **`CyberHallPBR (#33005)`:** Strongest visual gain — full cyan → green → gold → magenta hex ceiling and glossy floor reflections cleaner than `exp_034a` (`2048-spp SSIM 0.6134` vs `m17 0.5584`), leaving fine 1-spp speckle on hex walls and wet floor.
- **`BotanicalAtrium (#33007)` / `NordicFoundry (#33008)` / `CathedralVault (#33009)`:** Metallic/blue-cyan ceilings and glossy floor chromaticity match `2048-spp` ref better than `m17`/`m11` (`SSIM` up on all 3 vs `exp_034a`, `grad_l1` down on all 3), with remaining fine speckle on corrugated/wet tiles and marble floor.
- **`BunnyTeapotGallery (#33001)`:** Sparkly grain visible on the red left wall and glossy floor reflection under the gold bunny (`tm_mse 0.00205 → 0.00269`, `hdr_mse 0.1477 → 0.1816`).
- **`SkinnedArena_DynamicFast (#34004)`:** Dark-red speckle on the brick wall and increased sparkle on wet-tile reflections of the cyan visor and golden pillars (`tm_mse 0.000723 → 0.000928`, `SSIM 0.9020 → 0.8969`).
- **Root causes isolated directly by `exp_034a` vs `exp_034b` + `Ablation_NoSplit`:**
  1. **Shrinking à-trous dilation `(1, 3, 7) → (1, 2, 4)`** cut the spatial smoothing footprint from `±11 px` to `±7 px`, driving the diffuse/wall grain regression (`tm_mse 0.00324 → 0.00342`, `hdr_mse 0.1990 → 0.2275`, `BunnyTeapot +31%`, `SkinnedArena_dyn +28%`).
  2. **Lack of `guide_mode = 0` ablation:** While `Null_NoisyLumaGuide` proved EMA neural guide vastly outperforms noisy luma, `exp_034b` did not compare `guide_mode = 1` (`w_gd`/`w_gs`) against `guide_mode = 0` (pure geometry weights), nor isolate `N_max = 20` + `dg_d`/`dg_s` reset thresholds.
  3. **Upstream `p_d_min = 0.28` / `p_s_min = 0.30` sparse emission** multiplies accepted 1-spp hits by `3.3–3.6×`, amplifying both blotches (`CrytekSponza`) and sparkle (`BunnyTeapot`, `CyberHallPBR`, `SkinnedArena`).
  4. **SW-BVH `do_mb3_cont` bounce-2/3** keeps `nrc_eval_ms = 15.024 ms` (`CyberHallPBR = 47.36 ms`), and per-neighbor `kpcn_eval_v5_chat` adds `+0.987 ms` (`dn = 8.508 ms`).

## 7. Next Step
Proceed to **`exp_035`** (separate `PREREG.md`): isolate **`PSR` (`rough < 0.08`) + `EnvBRDF` specular demodulation** and clean up the spatial dilation/guide regression (`(1, 3, 7)` or cached `C_hat` + `guide_mode=0` control), followed by **`exp_036`** (moving glossy bounce-2/3 off SW-BVH onto compacted Vulkan HWRT queues + packed `16 B/px` `16×16` shared-memory filter + raising ray coverage once HWRT frees budget).
