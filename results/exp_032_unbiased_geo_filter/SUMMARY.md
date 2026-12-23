# Summary: `exp_032_unbiased_geo_filter`

**Status:** Frozen test complete (`elapsed_s = 854.17s`, `timestamp_utc = 2026-12-21T19:15:22+00:00`, `git_commit = 1064e7e`, `dirty = true`, RTX 3060 `util_pct = 2.0%` start/end; zero test-set tuning).
**Single-factor change from `exp_031`:** Replaced `kpcn_convex_spatial_kernel`'s flat `nd >= 0.40, d_ptol = 0.22 * depth` mask in [kpcn_wmma.cu](file:///d:/Neural_fluids/rust/crates/nlo_cuda/kernels/kpcn_wmma.cu) with strict unbiased geometric edge-stopping (`powf(nd, 64) * exp(-dp / sigma_pd)` for diffuse, `powf(nd, 128) * exp(-dp / sigma_ps - dr / 0.03)` for specular, `powf(nd, 128) * exp(-dp / sigma_pr)` for direct) and **zero noisy-luminance self-rejection**. Reuses `N-BSRF 5.0` online neural radiance cache (`0` offline weights for `UnbiasedGeo_Fixed`; `exp_031`'s `data/kpcn_wmma.bin` reused unchanged for `KPCN_WMMA_StrictGeo`).
**Unit test:** `pytest -v tests/test_aaa_gi.py -k "kpcn_wmma"` → `1 passed in 3.89s`.
**Artifacts:** [PREREG.md](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/PREREG.md), [results.json](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/results.json), [paired_analysis.json](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/paired_analysis.json), and 7 `2×2` comparison renders in `renders/`.

> **Architecture honesty note:** `UnbiasedGeo_Fixed` is **NOT** a "mostly neural" renderer. It pairs `N-BSRF 5.0`'s online neural cache (`gi_mode = 19, unc_mode = 1`) with a **non-neural** unbiased strict-geometry filter. The learned `KPCN_WMMA_StrictGeo` variant (`unc_mode = 0`) **lost** to `UnbiasedGeo_Fixed` on every metric.

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, `512-spp` 6-bounce MC ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `max_hdr` | `tm_ssim` | `grad_l1` | `e_ratio (spz)` | `f2f` | `total_ms` (med; `tr`, `dn`) | `cat_s` / `bot_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_Fixed`** (`m19, unc=1`) | **`0.00333 ± 0.00107`** | **`0.2016`** | `55.5` | `0.6909` | `0.02971` | **`0.965 (0.845)`** | `0.00262` | `29.26` (`29.12`; `5.10, 6.80`) | `0.6629 / 0.6632` |
| `KPCN_WMMA_StrictGeo` (`m19, unc=0`) | `0.00415 ± 0.00122` | `0.2218` | `68.4` | `0.6372` | `0.03461` | `0.998 (0.942)` | `0.00390` | `35.21` (`34.20`; `5.11, 12.69`) | `0.5639 / 0.5720` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00338 ± 0.00112` | `0.3452` | `34.8` | **`0.6944`** | **`0.02674`** | `0.896 (0.721)` | `0.00099` | `29.61` (`30.37`; `5.11, 8.07`) | `0.6733 / 0.6699` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00371 ± 0.00127` | `0.3634` | `34.3` | `0.6884` | `0.02681` | `0.886 (0.718)` | **`0.00098`** | **`28.22`** (`28.46`; `5.15, 7.56`) | `0.6726 / 0.6614` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00394 ± 0.00126` | `0.3739` | `31.3` | `0.6919` | `0.02686` | `0.878 (0.717)` | `0.00102` | `35.01` (`34.02`; `3.95, 8.50`) | `0.6628 / 0.6739` |
| `Null_BlindZero_V5` | `0.00561 ± 0.00141` | `0.2179` | `57.1` | `0.6176` | `0.03066` | `0.949 (0.770)` | `0.00000` | `26.34` | `0.5901 / 0.5874` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `99.6` | `0.3166` | `0.12270` | `1.000 (0.998)` | `0.00000` | `—` | `0.1343 / 0.1988` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4250` | `228.1` | `0.2396` | `0.13417` | `0.999 (0.996)` | `0.00000` | `—` | `0.0796 / 0.1155` |

*Latency spike disclosure:* All 5 real-time methods experienced a transient GPU slowdown on `BotanicalAtrium #33027` (`UnbiasedGeo_Fixed = 80.53 ms`, `KPCN_WMMA_StrictGeo = 107.38 ms`, `ReBLUR_Fixed_MIS = 35.37 ms`, `NBSRF5 = 43.33 ms`, `Muller = 37.08 ms`). Both mean and median `total_ms` are reported above; even on median (`29.12 ms`), `UnbiasedGeo_Fixed` exceeds the frozen `28.0 ms` threshold.

## Dynamic Stress (`SkinnedArena`, 24-frame fast motion)

| Method | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `f2f` | `total_ms` |
|---|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_Fixed`** | **`0.00073`** | `0.0160` | **`0.9085`** | `0.00833` | `0.00133` | `24.08` |
| `KPCN_WMMA_StrictGeo` | `0.00075` | **`0.0156`** | `0.8968` | `0.00926` | `0.00151` | `28.96` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00096` | `0.0312` | `0.9057` | `0.00703` | `0.00108` | `25.61` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00102` | `0.0317` | `0.9023` | **`0.00700`** | **`0.00106`** | **`23.31`** |

## Paired 10-Family Cluster Bootstrap (`B = 10,000`)

| Comparison | `tm_mse Δ [CI95]` | `hdr_mse Δ [CI95]` | `tm_ssim Δ [CI95]` | `grad_l1 Δ [CI95]` | `total_ms Δ [CI95]` |
|---|---|---|---|---|---|
| `UnbiasedGeo_Fixed - ReBLUR_Fixed_MIS (m17)` | `-0.000055 [-0.000288, +0.000198]` (`24/40, 6/10`) | **`-0.143611 [-0.384974, -0.016831]`** (`38/40, 10/10`) | `-0.003532 [-0.014359, +0.004268]` (`17/40, 4/10`) | `+0.002972 [+0.001874, +0.004081]` (`0/40`) | `-0.348 [-1.632, +2.073]` (`39/40, 9/10`) |
| `UnbiasedGeo_Fixed - N-BSRF 5.0 (m10)` | `-0.000380 [-0.000889, +0.000009]` (`29/40, 7/10`) | **`-0.161770 [-0.427165, -0.021872]`** (`39/40, 10/10`) | `+0.002530 [-0.009685, +0.013438]` (`28/40, 7/10`) | `+0.002904 [+0.001854, +0.003971]` (`0/40`) | `+1.040 [-0.237, +3.102]` (`18/40, 4/10`) |
| `UnbiasedGeo_Fixed - Muller-2021 (m11)` | **`-0.000610 [-0.001087, -0.000227]`** (`36/40, 9/10`) | **`-0.172300 [-0.437205, -0.030961]`** (`39/40, 10/10`) | `-0.000966 [-0.007527, +0.006426]` (`13/40, 3/10`) | `+0.002858 [+0.001738, +0.004053]` (`0/40`) | **`-5.753 [-9.033, -2.084]`** (`39/40, 9/10`) |
| `KPCN_WMMA_StrictGeo - UnbiasedGeo_Fixed` | `+0.000820 [+0.000417, +0.001219]` (`4/40, 1/10`) | `+0.020155 [+0.008262, +0.034069]` (`7/40, 2/10`) | `-0.053672 [-0.076195, -0.032250]` (`0/40`) | `+0.004894 [+0.002985, +0.006801]` (`0/40`) | `+5.952 [+5.279, +7.069]` (`0/40`) |
| `UnbiasedGeo_Fixed - Null_BlindZero_V5` | `-0.002277 [-0.003188, -0.001331]` (`40/40`) | `-0.016278 [-0.024306, -0.008786]` (`40/40`) | `+0.073275 [+0.055995, +0.092081]` (`40/40`) | `-0.000945 [-0.001637, -0.000394]` (`39/40`) | `+2.916 [+1.436, +5.665]` (`0/40`) |
| `UnbiasedGeo_Fixed - PureMC_EqualTime` | `-0.023000 [-0.032138, -0.013569]` (`40/40`) | `-0.412326 [-0.641180, -0.200335]` (`40/40`) | `+0.374288 [+0.292733, +0.456207]` (`40/40`) | `-0.092990 [-0.129261, -0.056785]` (`40/40`) | `—` |

## Per-Family Means (`n=4` seeds each)

| Family | `UnbiasedGeo_Fixed` (`tm / hdr / ssim / e / ms`) | `ReBLUR_Fixed_MIS` (`tm / hdr / ssim / e / ms`) | `NBSRF5` (`tm / hdr / ssim / e / ms`) |
|---|---|---|---|
| `BotanicalAtrium` | `0.00349 / 0.1069 / 0.6632 / 1.001 / 41.85*` | `0.00311 / 0.1321 / 0.6699 / 0.928 / 31.49` | `0.00343 / 0.1451 / 0.6614 / 0.920 / 32.31` |
| `BunnyTeapotGallery` | **`0.00223`** `/ 0.1637 / 0.7599 / 0.972 / 24.69` | `0.00279 / 0.2180 / 0.7491 / 0.902 / 26.40` | `0.00302 / 0.2377 / 0.7448 / 0.879 / 24.50` |
| `CathedralVault` | `0.00248 / 0.1757 / 0.6629 / 1.017 / 31.34` | `0.00239 / 0.2014 / 0.6733 / 0.963 / 33.34` | `0.00242 / 0.2048 / 0.6726 / 0.962 / 32.02` |
| `CrytekSponza` | **`0.00320`** `/ 0.0448 / 0.4844 / 0.845 / 31.49` | `0.00361 / 0.0506 / 0.4813 / 0.721 / 32.80` | `0.00363 / 0.0515 / 0.4837 / 0.718 / 32.64` |
| `CyberHallPBR` | **`0.01294`** `/ 1.2743 / 0.5180 / 0.978 / 29.63` | `0.01352 / 2.4905 / 0.5062 / 0.866 / 31.21` | `0.01533 / 2.6137 / 0.4826 / 0.850 / 28.66` |
| `InstancedColonnade1M` | `0.00226 / 0.1118 / 0.7077 / 1.024 / 29.26` | `0.00157 / 0.1151 / 0.7526 / 0.984 / 30.70` | `0.00170 / 0.1211 / 0.7483 / 0.975 / 29.43` |
| `NordicFoundry` | `0.00404 / 0.0467 / 0.5818 / 0.985 / 29.65` | `0.00386 / 0.0660 / 0.5759 / 0.909 / 30.98` | `0.00439 / 0.0741 / 0.5639 / 0.893 / 28.26` |
| `ObjMuseum` | `0.00034 / 0.0150 / 0.8754 / 0.895 / 23.02` | `0.00034 / 0.0663 / 0.8779 / 0.842 / 24.51` | `0.00037 / 0.0670 / 0.8760 / 0.833 / 23.26` |
| `SkinnedArena` | **`0.00062`** `/ 0.0217 / 0.9182 / 0.980 / 23.85` | `0.00074 / 0.0371 / 0.9187 / 0.956 / 25.37` | `0.00080 / 0.0378 / 0.9159 / 0.939 / 23.50` |
| `TexturedVilla` | **`0.00170`** `/ 0.0555 / 0.7375 / 0.953 / 27.82` | `0.00193 / 0.0752 / 0.7393 / 0.890 / 29.27` | `0.00202 / 0.0811 / 0.7344 / 0.892 / 27.62` |

*`*` includes the `#33027` transient GPU spike (`80.53 ms`); the other 3 `BotanicalAtrium` seeds ran `28.68, 29.29, 28.89 ms`.*

## Falsifier Outcomes

1. **Falsifier 1 (Quality vs `m17`):** **Strict `REFUTED`** — `hdr_mse` cleanly passed (`-0.143611`, `CI95 [-0.384974, -0.016831]`, `38/40`, `10/10` fam, `-41.60%`), **but** `tm_mse` (`-0.000055`, `CI95 [-0.000288, +0.000198]`, `24/40`) and `tm_ssim` (`-0.003532`, `CI95 [-0.014359, +0.004268]`, `17/40`) CIs cross zero.
2. **Falsifier 2 (Quality vs `m10` & `m11`):** **Strict `REFUTED`** — beats `m11` on `tm_mse` (`36/40`), `hdr_mse` (`39/40, -46.08%`), and `total_ms` (`39/40, -5.753 ms`), and beats `m10` on `hdr_mse` (`39/40, -44.52%`), **but** `tm_mse` vs `m10` (`-0.000380`, `CI95 [-0.000889, +0.000009]`) and `tm_ssim` vs both `m10`/`m11` cross zero.
3. **Falsifier 3 (Speed `<= 28.0 ms`):** **`REFUTED`** — mean `29.26 ms` (median `29.12 ms`) > `28.0 ms`, although faster than `m17` (`29.61 ms`, med `30.37 ms`) on `39/40` scenes (`dn_ms = 6.80` vs `8.07 ms`).
4. **Falsifier 4 (Fluted Walls `>= 0.64`):** **PASSED** — `CathedralVault` `tm_ssim = 0.6629` (up from `0.5425` in `exp_031`!) and `BotanicalAtrium` `tm_ssim = 0.6632` (up from `0.5329`!).

## What Failed / Remaining Bottlenecks

1. **Fine 1-spp residual noise (`grad_l1 +0.002972`, `0/40`; `f2f = 0.00262` vs `m17 0.00099`):** Removing bilateral luminance stopping leaves high-frequency 1-spp grain, most visibly impacting `InstancedColonnade1M` (`SSIM 0.7077` vs `0.7526`, `tm_mse 0.00226` vs `0.00157`).
2. **`KPCN_WMMA_StrictGeo` (`exp_031` weights) decisively lost** to `UnbiasedGeo_Fixed` (`0/40` `tm_ssim`, `0/40` `grad_l1`, `0/40` `total_ms`, `4/40` `tm_mse`, `7/40` `hdr_mse`) and still suffered `2×2` `PixelShuffle(2)` stipple and `dn_ms = 12.69 ms`.
3. **Mean latency `29.26 ms`** misses `<= 28.0 ms` by `1.26 ms` (`1.12 ms` on median).

## Renders (`2×2` panels)

- [CrytekSponza_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/CrytekSponza_compare_2x2.png)
- [BunnyTeapotGallery_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/BunnyTeapotGallery_compare_2x2.png)
- [CyberHallPBR_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/CyberHallPBR_compare_2x2.png)
- [BotanicalAtrium_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/BotanicalAtrium_compare_2x2.png)
- [NordicFoundry_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/NordicFoundry_compare_2x2.png)
- [CathedralVault_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/CathedralVault_compare_2x2.png)
- [SkinnedArena_dynamic_compare_2x2.png](file:///d:/Neural_fluids/results/exp_032_unbiased_geo_filter/renders/SkinnedArena_dynamic_compare_2x2.png)
