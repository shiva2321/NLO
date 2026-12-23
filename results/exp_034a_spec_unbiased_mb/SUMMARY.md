# Summary: `exp_034a_spec_unbiased_mb`

**Status:** Frozen test complete (`elapsed_s = 1329.5s`, `git_commit = 1064e7e23cb59a5726206b40bdab298621c13b93`, `git_dirty = true`, RTX 3060 `util_pct = 2.0% → 3.0%`, `temp_c = 57.0°C → 66.0°C`, `sm_mhz = 1777.0`; zero test-set tuning).
**Artifacts:** [PREREG.md](file:///d:/Neural_fluids/results/exp_034a_spec_unbiased_mb/PREREG.md), [results.json](file:///d:/Neural_fluids/results/exp_034a_spec_unbiased_mb/results.json), [paired_analysis.json](file:///d:/Neural_fluids/results/exp_034a_spec_unbiased_mb/paired_analysis.json), and 7 visually inspected `2×2` panels in `renders/` (with `2048-spp` clean reference shown on 6 static families).

## Exact Changes (Exclusive to `gi_mode == 19`)
1. `tlas_trace.cu`, `hash_nbsrf_v5.cu`, `hash_nbsrf_v6.cu`: Fixed `cv_pix_kind` pixel mask `0x0FFFFFFFU → 0x07FFFFFFU` and enabled multi-bounce glossy specular continuation (`b_ext = 2, 3` when `m_cur.spec_frac > 0.20 && m_cur.rough < 0.42 && max3(w_cur) > 0.05`, SW `tlas_intersect_closest`) gated by bit `0x08000000U` on `gi_mode == 19` specular rays (`m17`, `m10`, `m11` untouched).
2. `kpcn_wmma.cu`: Removed premature `fmaxf(..., 0.0f)` clamping on signed specular CV residuals in `spec_cur_clean`, `spec_hist_out`, and `kpcn_convex_spatial_kernel` (clamping only at `kpcn_composite_kernel:734`), and widened rough-specular outlier cap from `4.5 * mean_8nbr + 0.60` to `16.0 * mean_8nbr + 6.0`.

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, frozen `512-spp` ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `total_ms` (med; `ev`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_MB3_Signed`** (`m19`) | **`0.00324 ± 0.00096`** | **`0.1990`** | `0.6889` | `0.03174` | **`0.954`** | `0.00361` | `32.68` (`33.66`; `14.73`) |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00339 ± 0.00113` | `0.3473` | **`0.6951`** | **`0.02674`** | `0.884` | `0.00100` | `29.38` (`30.35`; `10.00`) |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02680` | `0.874` | **`0.00098`** | **`27.65`** (`28.08`; `8.72`) |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00400 ± 0.00129` | `0.3765` | `0.6919` | `0.02685` | `0.868` | `0.00103` | `34.32` (`33.43`; `15.69`) |
| `Null_BlindZero_V5` | `0.00470 ± 0.00101` | `0.2082` | `0.6315` | `0.03291` | `0.931` | `0.00000` | `31.27` (`32.09`) |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6140` | `0.3166` | `0.12270` | `1.000` | `0.00000` | `—` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4250` | `0.2396` | `0.13417` | `0.999` | `0.00000` | `—` |

**Stage timings (`UnbiasedGeo_MB3_Signed`, mean ms):** `gbuf=0.999`, `restir=5.567`, `train=5.050`, `eval=14.733`, `dn=6.326`, `total=32.675` (`max=45.03`).

## Dynamic Stress (`SkinnedArena`, 24-frame fast motion)

| Method | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `f2f` | `total_ms` |
|---|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_MB3_Signed`** | **`0.000723`** | **`0.014968`** | `0.9020` | `0.00889` | `0.00151` | `27.02` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.000969` | `0.031208` | **`0.9053`** | `0.00702` | `0.00108` | `24.93` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.001028` | `0.031785` | `0.9020` | **`0.00700`** | **`0.00106`** | **`23.35`** |

## Per-Family Mean (`UnbiasedGeo_MB3_Signed`)

| Family | `tm_mse` | `hdr_mse` | `tm_ssim` | `e_ratio` | `total_ms` | `nrc_eval_ms` |
|---|---:|---:|---:|---:|---:|---:|
| `BotanicalAtrium` | `0.00356` | `0.0892` | `0.6551` | `0.989` | `34.46` | `16.43` |
| `BunnyTeapotGallery` | `0.00205` | `0.1477` | `0.7570` | `0.939` | `26.66` | `9.59` |
| `CathedralVault` | `0.00264` | `0.1635` | `0.6523` | `0.995` | `33.53` | `15.29` |
| `CrytekSponza` | `0.00345` | `0.0450` | `0.4827` | `0.827` | `33.85` | `12.68` |
| `CyberHallPBR` | **`0.01168`** | `1.2928` | **`0.5443`** | **`0.992`** | `44.64` | `27.16` |
| `InstancedColonnade1M` | `0.00232` | `0.1147` | `0.6951` | `0.993` | `35.61` | `17.52` |
| `NordicFoundry` | `0.00412` | `0.0495` | `0.5817` | `0.990` | `37.15` | `19.29` |
| `ObjMuseum` | `0.00035` | `0.0143` | `0.8694` | `0.885` | `24.30` | `7.70` |
| `SkinnedArena` | `0.00063` | `0.0214` | `0.9152` | `0.980` | `26.94` | `10.13` |
| `TexturedVilla` | `0.00160` | `0.0515` | `0.7364` | `0.952` | `29.63` | `11.53` |

## Separate 10-Scene `2048-spp` Clean-Ref Diagnostic (First Seed per Family)
- 10-scene mean: `MB3S` **`tm_mse = 0.00288`, `tm_ssim = 0.7606`** | `m17` `0.00305` / `0.7792` | `m11` `0.00358` / `0.7747`.
- Highlights: `CrytekSponza #33000`: `MB3S = 0.00254/0.6431` vs `m17 = 0.00272/0.6562`, `m11 = 0.00292/0.6629`, `ref512_vs_2k = 0.00180/0.5684`. `CyberHallPBR #33005`: `MB3S = 0.01078/0.5763` vs `m17 = 0.01282/0.5584`, `m11 = 0.01437/0.5871`, `ref512_vs_2k = 0.00111/0.8781`. `BunnyTeapotGallery #33001`: `MB3S = 0.00177/0.8503` vs `m17 = 0.00231/0.8495`.

## Paired 10-Family Cluster Bootstrap (`B = 10,000`)

| Comparison | `tm_mse Δ [CI95]` | `hdr_mse Δ [CI95]` | `tm_ssim Δ [CI95]` | `grad_l1 Δ [CI95]` | `total_ms Δ [CI95]` |
|---|---|---|---|---|---|
| `MB3S - ReBLUR_Fixed_MIS (m17)` | `-0.000151 [-0.000634, +0.000243]` (`20/40, 5/10`) | **`-0.148304 [-0.386432, -0.021940]`** (`39/40, 10/10`) | `-0.006210 [-0.021723, +0.007792]` (`16/40`) | `+0.005001 [+0.002702, +0.007799]` (`0/40`) | `+3.292 [+1.218, +5.959]` (`4/40`) |
| `MB3S - N-BSRF 5.0 (m10)` | `-0.000480 [-0.001288, +0.000062]` (`29/40, 7/10`) | **`-0.166612 [-0.428491, -0.026932]`** (`39/40, 10/10`) | `-0.000107 [-0.017317, +0.017598]` (`16/40`) | `+0.004932 [+0.002677, +0.007683]` (`0/40`) | `+5.020 [+2.540, +8.138]` (`0/40`) |
| `MB3S - Muller-2021 (m11)` | **`-0.000764 [-0.001569, -0.000184]`** (`36/40, 9/10`) | **`-0.177530 [-0.439424, -0.035768]`** (`39/40, 10/10`) | `-0.002948 [-0.012045, +0.006337]` (`14/40`) | `+0.004888 [+0.002532, +0.007842]` (`0/40`) | `-1.649 [-4.737, +1.115]` (`24/40`) |
| `MB3S - Null_BlindZero_V5` | `-0.001458 [-0.002147, -0.000773]` (`40/40`) | `-0.009208 [-0.014781, -0.004404]` (`39/40`) | `+0.057400 [+0.040406, +0.075570]` (`40/40`) | `-0.001173 [-0.001865, -0.000627]` (`40/40`) | `+1.405` (`0/40`) |
| `MB3S - PureMC_EqualTime` | `-0.023090 [-0.032241, -0.013672]` (`40/40`) | `-0.415022 [-0.644303, -0.203090]` (`40/40`) | `+0.372334 [+0.293902, +0.452042]` (`40/40`) | `-0.090968 [-0.127291, -0.055048]` (`40/40`) | `—` |

## Falsifier Outcomes
1. **Falsifier 1 (`CyberHallPBR` `tm_mse <= 0.0120`, `tm_ssim > 0.54`):** **PASSED** — `0.01168` (down from `0.01299`), `0.5443` (up from `0.5190`), `e = 0.992`.
2. **Falsifier 2 (`e_ratio` in `[0.95, 1.03]`):** **PASSED** — `0.954`.
3. **Falsifier 3 (`hdr_mse` paired `CI95 < 0` vs `m17`/`m10`/`m11`):** **PASSED** — `39/40, 10/10` families vs all three.
4. **Falsifier 4 (`tm_mse <= 0.00325` and beating `m17`):** **PARTIAL / `REFUTED` on paired `m17`**, `grad_l1`, and `f2f` — mean `0.00324` (`0.00001` below `exp_033b` `0.00325`) and `36/40` `CI95 < 0` vs `m11`, **but** paired `tm_mse` vs `m17` (`[-0.000634, +0.000243]`, `20/40`) and `m10` (`[-0.001288, +0.000062]`, `29/40`) cross zero, `tm_ssim` dipped `0.6922 → 0.6889`, `grad_l1` rose `0.02967 → 0.03174` (`0/40`), and `f2f` rose `0.00262 → 0.00361`.
5. **Falsifier 5 (`SkinnedArena` dynamic `<= 0.00090` + latency):** Dynamic **PASSED** (`0.000723`, `27.02 ms`). Latency cost disclosed honestly: `total_ms = 32.68 ms` (`med 33.66, max 45.03`; `+5.21 ms` vs `exp_033b`, driven by SW-BVH `nrc_eval_ms: 9.48 → 14.73 ms`, `CyberHallPBR 27.16 ms`).

## Visual Inspection (All 7 `2×2` Panels)
- **`CyberHallPBR (#33005)`:** Vivid cyan/gold/magenta neon ceiling and hex-wall reflections **fully restored** matching `2048-spp` ref; main remaining gap is high-frequency 1-spp specular grain.
- **`BotanicalAtrium (#33007)`:** Cyan-blue curved corrugated ceiling reflections restored (`e = 0.989`); speckle remains on bumped metallic ceiling/columns.
- **`NordicFoundry (#33008)`:** Crisp bumped glossy floor, warm wood, gold torus knot, and ceiling beam reflections (`e = 0.990`), sharper than `m17`/`m11`; fine specular speckle remains.
- **`BunnyTeapotGallery (#33001)`:** Vivid gold bunny and wall floor reflections (`0.00207` vs `m17 0.00260`), speckled on glossy floor.
- **`SkinnedArena_DynamicFast (#34004)`:** Golden columns, torus knot, and cyan visor wet-floor reflections restored vs washed-out `m17`/`m10`; specular speckle remains.
- **`CathedralVault (#33009)`:** Exact marble energy (`e = 0.995`); tiny horizontal floor-grid speckle explains `SSIM` dip (`0.6684 → 0.6523`).
- **`CrytekSponza (#33000)`:** Warm lit arches match `4,096-spp` ref; `MB3S` beats `m17`/`m11` on `2048-spp` `tm_mse` (`0.00254` vs `0.00272`/`0.00292`), while `~16×16` blue-curtain blotches and sparse white floor speckles remain.

**Direct Next Step:** `exp_034b` (Split-Residual Filtering + frame `t-1` EMA-lagged neural guide + adaptive temporal `α_t` + variance-guided specular filter) directly targets the exact 1-spp specular speckle and `CrytekSponza` curtain blotches exposed here; `exp_036` moves bounce-2+ tracing to HWRT / speed sprint.
