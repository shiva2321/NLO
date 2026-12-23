# Summary: `exp_033b_restir_mis_fix`

**Status:** Frozen test complete (`elapsed_s = 804.1s`, `git_commit = 1064e7e`, `dirty = true`, RTX 3060 `util_pct = 2.0% → 1.0%`, `temp_c = 57°C → 67°C`; zero test-set tuning).
**Single-factor code fix in [tlas_trace.cu](file:///d:/Neural_fluids/rust/crates/nlo_cuda/kernels/tlas_trace.cu):**
1. Added exact complementary balance-heuristic diffuse MIS (`w_mis_d = p_mix^2 / (p_mix^2 + pdf_diff^2)`) on `direct_diff` for both area lights and sun in `tlas_restir_spatial_finish_kernel` (SW + HWRT, `gi_mode` `7..11, 17..19`).
2. Matched `separate_sun = 1` (`p_sun = 0.0` for area lights, `1.0` for sun) in `tlas_v5_gi_shade_hits_kernel` bounce-1 emissive/sun MIS weights.
**Unit tests:** `pytest -v tests/test_aaa_gi.py` → `14 passed, 1 warning in 47.71s`.
**Artifacts:** [PREREG.md](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/PREREG.md), [results.json](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/results.json), [paired_analysis.json](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/paired_analysis.json), and 7 visually inspected `2×2` renders in `renders/`.

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, `512-spp` split MC ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio (spz)` | `f2f` | `col_s` | `total_ms` (med; `max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_Fixed`** (`m19, unc=1`) | **`0.00325 ± 0.00108`** | **`0.1982`** | `0.6922` | `0.02967` | **`0.952 (0.843)`** | `0.00262` | `0.7107` | `27.47` (`28.52`; `31.51`) |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00339 ± 0.00113` | `0.3473` | **`0.6952`** | **`0.02674`** | `0.884 (0.720)` | `0.00100` | **`0.7550`** | `29.12` (`30.12`; `33.13`) |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02680` | `0.874 (0.717)` | **`0.00098`** | `0.7508` | **`27.30`** (`27.61`; `32.52`) |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00400 ± 0.00129` | `0.3764` | `0.6920` | `0.02685` | `0.868 (0.714)` | `0.00103` | `0.7225` | `34.39` (`33.22`; `45.52`) |
| `Null_BlindZero_V5` | `0.00559 ± 0.00144` | `0.2160` | `0.6183` | `0.03063` | `0.937 (0.768)` | `0.00000` | `0.6687` | `26.06` (`26.84`) |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6140` | `0.3166` | `0.12270` | `1.000 (0.998)` | `0.00000` | `0.2760` | `—` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4250` | `0.2396` | `0.13417` | `0.999 (0.996)` | `0.00000` | `0.2246` | `—` |

**Stage timings (mean ms):**
- `UnbiasedGeo_Fixed`: `gbuf=1.00`, `restir=5.58`, `train=5.01`, `eval=9.48`, `dn=6.40`, `tot=27.47` (med `28.52`)
- `ReBLUR_Fixed_MIS`: `gbuf=1.00`, `restir=5.61`, `train=5.07`, `eval=9.55`, `dn=7.89`, `tot=29.12` (med `30.12`)
- `NBSRF5_NoShadowHead_HWRT`: `gbuf=1.01`, `restir=5.57`, `train=5.03`, `eval=8.41`, `dn=7.28`, `tot=27.30` (med `27.61`)
- `MullerNRC_SVGF_HWRT`: `gbuf=1.01`, `restir=5.55`, `train=3.89`, `eval=15.65`, `dn=8.29`, `tot=34.39` (med `33.22`)

## Dynamic Stress (`SkinnedArena`, 24-frame fast motion)

| Method | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `f2f` | `total_ms` |
|---|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_Fixed`** | **`0.000734`** | **`0.016021`** | **`0.9085`** | `0.00830` | `0.00133` | `23.46` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.000969` | `0.031208` | `0.9053` | `0.00702` | `0.00108` | `24.63` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.001028` | `0.031790` | `0.9020` | **`0.00700`** | **`0.00106`** | **`23.08`** |

## Per-Family Component Energy Ratios (`UnbiasedGeo_Fixed`, `exp_033a → exp_033b`)

| Family | `tm_mse` | `tm_ssim` | `dd_raw/dd_den` (`mx`) | `id_den` | `sp_den` |
|---|---:|---:|---:|---:|---:|
| `BotanicalAtrium` | `0.00331` | `0.6632` | `1.36 → 1.023/1.023` (`5.8`) | `0.966` | `0.949` |
| `BunnyTeapotGallery` | **`0.00198`** | **`0.7637`** | `1.31 → 0.987/1.002` (`10.4`) | `0.858` | `0.827` |
| `CathedralVault` | **`0.00238`** | `0.6684` | `1.45 → 1.023/1.024` (`34.6`) | `0.952` | `1.022` |
| `CrytekSponza` | **`0.00320`** | `0.4844` | `1.10 → 0.947/0.950` (`2.1`) | **`0.846`** | **`0.706`** |
| `CyberHallPBR` | **`0.01299`** | `0.5190` | `1.41 → 0.845/0.851` (`23.8`) | `1.517` | `0.903` |
| `InstancedColonnade1M` | `0.00205` | `0.7107` | `1.77 → 1.026/1.027` (`11.9`) | `0.980` | `1.032` |
| `NordicFoundry` | `0.00398` | `0.5807` | `1.32 → 1.008/1.011` (`5.2`) | `0.960` | `0.955` |
| `ObjMuseum` | `0.00034` | `0.8754` | `0.98 → 0.983/0.982` (`0.5`) | `0.797` | `0.829` |
| `SkinnedArena` | **`0.00062`** | `0.9190` | `0.98 → 0.971/0.986` (`0.2`) | `0.999` | `0.906` |
| `TexturedVilla` | **`0.00170`** | `0.7375` | `0.99 → 0.988/0.986` (`1.0`) | `0.948` | `0.944` |

## Paired 10-Family Cluster Bootstrap (`B = 10,000`)

| Comparison | `tm_mse Δ [CI95]` | `hdr_mse Δ [CI95]` | `tm_ssim Δ [CI95]` | `grad_l1 Δ [CI95]` | `total_ms Δ [CI95]` |
|---|---|---|---|---|---|
| `UnbiasedGeo_Fixed - ReBLUR_Fixed_MIS (m17)` | `-0.000138 [-0.000355, +0.000085]` (`28/40, 7/10, cat=4/4`) | **`-0.149013 [-0.390636, -0.021622]`** (`40/40, 10/10`) | `-0.002949 [-0.013811, +0.004971]` (`17/40, 4/10`) | `+0.002937 [+0.001837, +0.004052]` (`0/40`) | **`-1.654 [-1.858, -1.417]`** (`40/40, 10/10`) |
| `UnbiasedGeo_Fixed - N-BSRF 5.0 (m10)` | **`-0.000467 [-0.000976, -0.000102]`** (`34/40, 8/10, u3=10/12, cat=4/4`) | **`-0.167329 [-0.432594, -0.026764]`** (`40/40, 10/10`) | `+0.003166 [-0.009131, +0.014195]` (`27/40, 7/10`) | `+0.002868 [+0.001812, +0.003938]` (`0/40`) | `+0.170 [-0.294, +0.616]` (`17/40`) |
| `UnbiasedGeo_Fixed - Muller-2021 (m11)` | **`-0.000750 [-0.001287, -0.000302]`** (`36/40, 9/10, u3=8/12, cat=4/4`) | **`-0.178208 [-0.443953, -0.034147]`** (`39/40, 10/10`) | `+0.000241 [-0.006089, +0.007520]` (`17/40, 4/10`) | `+0.002824 [+0.001699, +0.004026]` (`0/40`) | **`-6.922 [-9.124, -4.965]`** (`40/40, 10/10`) |
| `UnbiasedGeo_Fixed - Null_BlindZero_V5` | `-0.002333 [-0.003275, -0.001368]` (`40/40`) | `-0.017768 [-0.026451, -0.009509]` (`40/40`) | `+0.073908 [+0.056805, +0.092723]` (`40/40`) | `-0.000959 [-0.001657, -0.000402]` (`40/40`) | `+1.409` (`0/40`) |
| `UnbiasedGeo_Fixed - PureMC_EqualTime` | `-0.023077 [-0.032221, -0.013616]` (`40/40`) | `-0.415736 [-0.645712, -0.202909]` (`40/40`) | `+0.375607 [+0.293789, +0.457546]` (`40/40`) | `-0.093032 [-0.129316, -0.056813]` (`40/40`) | `—` |

## Falsifier Outcomes

1. **Falsifier 1 (`dir_diff` in `[0.90, 1.15]` on all 6 inflated families):** **Narrow `REFUTED`** — 5/6 passed cleanly (`BotanicalAtrium = 1.023`, `BunnyTeapotGallery = 1.002`, `CathedralVault = 1.024`, `InstancedColonnade1M = 1.027`, `NordicFoundry = 1.011`; plus `CrytekSponza = 0.950`, `ObjMuseum = 0.982`, `SkinnedArena = 0.986`, `TexturedVilla = 0.986`), while **`CyberHallPBR` (`dd` GT share `0.00`) landed at `0.851 < 0.90`** (down from `1.41`).
2. **Falsifier 2 (`exp_033b` beats `exp_032`):** **PASSED** — `tm_mse = 0.00325 < 0.00333`, `tm_ssim = 0.6922 > 0.6909`, `hdr_mse = 0.1982 < 0.2016`, `total_ms = 27.47 < 29.26 ms`.
3. **Falsifier 3 (paired `hdr_mse` vs `m17` `< 0`):** **PASSED** — **`40/40, 10/10` families** (`-0.149013`, `CI95 [-0.390636, -0.021622]`).
4. **Falsifier 4 (`SkinnedArena` dynamic safety):** **PASSED** — `0.000734` vs `exp_032` `0.000731` (`+0.000003 < 0.0001`), `23.46 ms`.

## Visual Inspection Findings (All 7 `2×2` Panels Inspected!)

1. **`CyberHallPBR (#33005)` & `BotanicalAtrium (#33007)` — HUGE specular gap caught visually:** The `512-spp` MC ref shows vivid **rainbow neon reflections on `CyberHallPBR`'s metallic hex ceiling** and **blue-sky reflections on `BotanicalAtrium`'s curved metal ceiling**, whereas **all three real-time methods (`m17`, `m19`, `m10`) lose those color reflections almost completely** (flattening to monochrome yellow-gold / gray).
2. **`CrytekSponza (#33000)` — `512-spp` MC ref is still heavily noisy + dark-arch mismatch:** The `512-spp` ref shows severe salt-and-pepper noise on the blue curtain and pitch-black shadowed arch ceilings, while `m19`/`m17`/`m10` show warm-brown lit arches and soft cloudy curtain patches (explaining part of `CrytekSponza`'s low `SSIM = 0.484` + `id_den = 0.846` / `sp_den = 0.706`).
3. **`BunnyTeapotGallery (#33001)`, `CathedralVault (#33009)`, `NordicFoundry (#33008)`, `SkinnedArena_DynamicFast (#34004)`:** Cleanest renders yet; zero wall-sconce blowout, sharp fluted columns, and vivid dynamic floor reflections.

## Renders (`2×2` panels)

- [CrytekSponza_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/CrytekSponza_compare_2x2.png)
- [BunnyTeapotGallery_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/BunnyTeapotGallery_compare_2x2.png)
- [CyberHallPBR_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/CyberHallPBR_compare_2x2.png)
- [BotanicalAtrium_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/BotanicalAtrium_compare_2x2.png)
- [NordicFoundry_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/NordicFoundry_compare_2x2.png)
- [CathedralVault_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/CathedralVault_compare_2x2.png)
- [SkinnedArena_dynamic_compare_2x2.png](file:///d:/Neural_fluids/results/exp_033b_restir_mis_fix/renders/SkinnedArena_dynamic_compare_2x2.png)
