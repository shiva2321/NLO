# Summary: `exp_030_clean_baseline_ablation`

**Status:** Frozen test complete (`exit code 0`, `1054.1s`, zero new tuning). Source artifacts: [PREREG.md](file:///d:/Neural_fluids/results/exp_030_clean_baseline_ablation/PREREG.md), [results.json](file:///d:/Neural_fluids/results/exp_030_clean_baseline_ablation/results.json), [paired_analysis.json](file:///d:/Neural_fluids/results/exp_030_clean_baseline_ablation/paired_analysis.json).
**Code changes since `exp_029`:** (1) Fixed all 6 SW+HWRT `gi_mode == 17` sites (`rad_sp`/`nd_min`/`rz_max`/`sp_iters`/`do_spec_mis`/`do_spec_mis_s`) in `rust/crates/nlo_cuda/kernels/tlas_trace.cu`; (2) Added `exp_label` parameter to `build_2x2_panel` in `scripts/run_exp028.py` so `exp_030` renders show the correct experiment banner.

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, `512-spp` 6-bounce MC ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `max_hdr` | `tm_ssim` | `e_ratio (spz)` | `f2f` | `total_ms (tr, sg)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ReBLUR_Fixed_MIS` (`m17`, fixed)** | **`0.00338 ± 0.00112`** | **`0.3452`** | `34.8` | **`0.6945`** | `0.896 (0.721)` | `0.00099` | `30.03 (5.15, 8.34)` |
| `NBSRF61_SH2_EC` (`m18, ec=1`) | `0.00371 ± 0.00124` | `0.3474` | `34.2` | `0.6783` | `0.915 (0.723)` | **`0.00092`** | `33.36 (4.85, 8.56)` |
| `NBSRF61_SH2_OldReBLUR` (`m18, ec=0`) | `0.00371 ± 0.00123` | `0.3472` | `34.2` | `0.6769` | `0.913 (0.713)` | `0.00093` | `33.00 (4.85, 8.38)` |
| `NBSRF61_SH0_EC` (`m18, ec=1`) | `0.00370 ± 0.00122` | `0.3467` | `34.2` | `0.6765` | `0.916 (0.726)` | `0.00092` | `31.05 (4.35, 8.37)` |
| **`NBSRF61_SH2_RawCV`** (no filter) | **`0.01985 ± 0.00416`** | **`1.2410`** | `177.7` | `0.3288` | `1.057 (1.035)` | `0.00000` | `28.15` |
| `NBSRF61_SH0_RawCV` (no filter) | `0.02275 ± 0.00469` | `1.3588` | `181.3` | `0.3190` | `1.041 (1.024)` | `0.00000` | `25.86` |
| `NBSRF5_RawCV` (`m10`, no filter) | `0.02275 ± 0.00473` | `1.4000` | `172.0` | `0.3339` | `1.040 (1.069)` | `0.00000` | `24.42` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00371 ± 0.00127` | `0.3634` | `34.4` | `0.6884` | `0.886 (0.718)` | `0.00098` | `28.54 (5.10, 7.72)` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00394 ± 0.00126` | `0.3739` | `31.3` | `0.6919` | `0.878 (0.716)` | `0.00102` | `35.40 (3.92, 8.83)` |
| `Null_Untrained_V6` | `0.01062 ± 0.00263` | `0.4135` | `34.2` | `0.6172` | `0.782 (0.522)` | `0.00000` | `27.48` |
| `Null_BlindZero_V6` | `0.00712 ± 0.00157` | `0.3687` | `34.3` | `0.5860` | `1.104 (1.053)` | `0.00000` | `29.38` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `99.6` | `0.3166` | `1.000 (0.998)` | `0.00000` | `—` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4250` | `228.1` | `0.2396` | `0.999 (0.996)` | `0.00000` | `—` |

## Paired 10-Family Cluster Bootstrap (`B = 10,000`)

| Comparison | `tm_mse Δ [CI95]` | `hdr_mse Δ [CI95]` | `tm_ssim Δ [CI95]` | `total_ms Δ [CI95]` |
|---|---|---|---|---|
| `ReBLUR_Fixed_MIS (m17) - N-BSRF 5.0 (m10)` | **`-0.000325 [-0.000683, -0.000089]`** (`40/40, 10/10, u3=12/12, cat=4/4`) | **`-0.018154 [-0.042476, -0.003776]`** (`40/40, 10/10`) | **`+0.006100 [+0.002346, +0.010802]`** (`36/40, 9/10, u3=12/12, cat=4/4`) | `+1.487 [+0.760, +2.191]` (`3/40`) |
| `V6.1 OldReBLUR (ec=0) - V6.1 EC (ec=1)` | `+0.0000004 [-0.000025, +0.000036]` (`19/40, 7/10`) | `-0.000202 [-0.000814, +0.000250]` (`18/40`) | `-0.001416 [-0.003012, -0.000076]` (`19/40`) | `-0.364 [-0.826, +0.097]` (`26/40`) |
| `V6.1 OldReBLUR - ReBLUR_Fixed_MIS (m17)` | `+0.000323 [+0.000123, +0.000594]` (`6/40, 0/10`) | `+0.002016 [+0.000853, +0.003196]` (`7/40`) | `-0.017548 [-0.026147, -0.009941]` (`1/40, 0/10`) | `+2.972 [+2.258, +3.546]` (`1/40`) |
| `V6.1 OldReBLUR - N-BSRF 5.0 (m10)` | `-0.000002 [-0.000159, +0.000162]` (`25/40, 6/10`) | `-0.016138 [-0.041149, -0.001514]` (`33/40, 9/10`) | `-0.011448 [-0.018739, -0.005123]` (`8/40, 1/10`) | `+4.458 [+3.442, +5.398]` (`2/40`) |
| `V6.1 OldReBLUR - Muller-2021 (m11)` | `-0.000233 [-0.000457, -0.000032]` (`30/40, 8/10`) | `-0.026683 [-0.054548, -0.005286]` (`28/40`) | `-0.014952 [-0.030867, -0.001611]` (`7/40`) | `-2.401 [-4.904, -0.289]` (`30/40`) |
| `SH2_RawCV - SH0_RawCV` | **`-0.002904 [-0.004928, -0.001194]`** (`36/40, 9/10, u3=12/12, cat=4/4`) | **`-0.117768 [-0.211469, -0.038982]`** (`34/40, 10/10`) | `+0.009821 [+0.001852, +0.017590]` (`30/40, 9/10`) | — |
| `SH2_RawCV - NBSRF5_RawCV` | `-0.002904 [-0.005196, -0.000875]` (`29/40, 7/10, u3=12/12, cat=4/4`) | `-0.159000 [-0.361651, -0.012561]` (`26/40`) | `-0.005159 [-0.017570, +0.007310]` (`19/40`) | — |
| `SH2_EC - SH0_EC` | `+0.000009 [-0.000029, +0.000050]` (`20/40`) | `+0.000758 [-0.000096, +0.002208]` (`22/40`) | `+0.001786 [+0.000569, +0.003117]` (`24/40`) | `+2.309 [+2.061, +2.634]` (`1/40`) |
| `V6.1 OldReBLUR - Null_Untrained_V6` | `-0.006915 [-0.010513, -0.003475]` (`40/40`) | `-0.066279 [-0.120800, -0.022722]` (`34/40`) | `+0.059683 [+0.031655, +0.089066]` (`35/40`) | — |
| `V6.1 OldReBLUR - Null_BlindZero_V6` | `-0.003409 [-0.005822, -0.001548]` (`40/40`) | `-0.021501 [-0.036371, -0.007990]` (`38/40`) | `+0.090949 [+0.062843, +0.120911]` (`40/40`) | — |
| `V6.1 OldReBLUR - PureMC_EqualTime` | `-0.022623 [-0.031805, -0.013200]` (`40/40`) | `-0.266677 [-0.588272, +0.084853]` (`31/40`) | `+0.360309 [+0.274389, +0.447601]` (`40/40`) | — |

## Dynamic 24-Frame `SkinnedArena` Stress Test

- `ReBLUR_Fixed_MIS` (`m17`): `tm_mse = 0.000960`, `hdr_mse = 0.031153`, `tm_ssim = 0.9057`, `f2f = 0.001078`, `total_ms = 24.62`
- `NBSRF61_SH2_EC` (`m18, ec=1`): `tm_mse = 0.000971`, `hdr_mse = 0.031086`, `tm_ssim = 0.9018`, `f2f = 0.001085`, `total_ms = 27.56`
- `NBSRF61_SH2_OldReBLUR` (`m18, ec=0`): `tm_mse = 0.000984`, `hdr_mse = 0.031261`, `tm_ssim = 0.9007`, `f2f = 0.001079`, `total_ms = 27.41`
- `NBSRF5_NoShadowHead_HWRT` (`m10`): `tm_mse = 0.001020`, `hdr_mse = 0.031743`, `tm_ssim = 0.9023`, `f2f = 0.001062`, `total_ms = 22.91`
- `MullerNRC_SVGF_HWRT` (`m11`): `tm_mse = 0.001009`, `hdr_mse = 0.031186`, `tm_ssim = 0.9055`, `f2f = 0.001090`, `total_ms = 27.94`

## Key Takeaways & Falsifier Outcomes

1. **Bug-fixed `ReBLUR_Fixed_MIS` (`m17`) is now the unambiguous, unconfounded champion of the entire repo:** Fixing `do_spec_mis` eliminated `m17`'s `CyberHallPBR` spike (`max_hdr`: `92.1 → 29.8`, `hdr_mse`: `0.4176 → 0.3452`) **and** `m17` still beat `N-BSRF 5.0` (`m10`) **`40/40` on `tm_mse`, `40/40` on `hdr_mse`, and `36/40` on `tm_ssim`** (including `4/4` on `CathedralVault`, reversing the earlier `0/4` loss!), at `30.03 ms` (`+1.49 ms` vs `m10`).
2. **Falsifier 1 (`ec_mode=0` vs `ec_mode=1`) — `REFUTED`:** Disabling `ec_mode=1` did **not** fix `m18`'s grain or `tm_ssim` drop (`tm_mse` diff `+0.0000004`, `ec=0` actually `-0.0014` worse on `tm_ssim`). Visually, `CrytekSponza`, `NordicFoundry`, and `SkinnedArena_dynamic` show the **same** grain/blocky patches in both `ec=0` and `ec=1`, isolating the regression to the `v6` kernel path (`tlas_v6_gi_emit_rays_kernel` / `tlas_v6_gi_shade_hits_kernel` / `hash_nbsrf_v6.cu`), **not** `ec_mode`.
3. **Falsifier 2 (Unconfounded `m17` superiority) — `REFUTED`:** `V6.1 OldReBLUR` lost to bug-fixed `m17` on `tm_mse` (`+0.000323`, `6/40`), `hdr_mse` (`+0.002016`, `7/40`), `tm_ssim` (`-0.017548`, `1/40`), `grad_l1` (`0/40`), and speed (`+2.97 ms`, `1/40`).
4. **Falsifier 3 (Raw `SH2-CV` reproducibility) — PASSED:** `SH2_RawCV` beat `SH0_RawCV` (`tm_mse -0.002904`, `36/40, 9/10 fam`; `hdr_mse -0.117768`, `34/40, 10/10 fam`) and `NBSRF5_RawCV` (`tm_mse -0.002904`, `29/40, 7/10 fam`).
5. **Falsifier 4 (Speed `<= 28.0 ms`) — `REFUTED`:** `V6.1 OldReBLUR = 33.00 ms`, `ReBLUR_Fixed_MIS = 30.03 ms` (`m10 = 28.54 ms`, `m11 = 35.40 ms`).
6. **Falsifier 5 (Null Controls) — PASSED:** `V6.1 OldReBLUR` beat `Null_Untrained_V6`, `Null_BlindZero_V6`, `PureMC_EqualTime`, and `PureMC_1spp` `40/40` on `tm_mse`.
