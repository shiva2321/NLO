# Summary: `exp_031_kpcn_wmma`

**Status:** Frozen test complete (`exit code 0`, `875.8s`, zero test-set tuning). Offline training (`train_kpcn_wmma.py`, `26m19s`): `240` disjoint `SyntheticTrainWorld` train + `24` val × `4` frames @ `384×224`, `256-spp` 6-bounce MC GT; `val_tm_mse: 0.02395 → 0.01450` (`-39.5%`, best epoch `26`), saved to [kpcn_wmma.bin](file:///d:/Neural_fluids/data/kpcn_wmma.bin).
**Artifacts:** [PREREG.md](file:///d:/Neural_fluids/results/exp_031_kpcn_wmma/PREREG.md), [offline_train_log.json](file:///d:/Neural_fluids/results/exp_031_kpcn_wmma/offline_train_log.json), [results.json](file:///d:/Neural_fluids/results/exp_031_kpcn_wmma/results.json), [paired_analysis.json](file:///d:/Neural_fluids/results/exp_031_kpcn_wmma/paired_analysis.json).

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, `512-spp` 6-bounce MC ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `max_hdr` | `tm_ssim` | `e_ratio (spz)` | `f2f` | `total_ms (tr, dn)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `KPCN_WMMA` (`m19`, trained) | `0.00381 ± 0.00114` | **`0.2125`** | `63.5` | `0.6510` | **`1.007 (0.968)`** | `0.00259` | `33.48 (5.11, 11.92)` |
| `Null_Untrained_KPCN` | `0.00368 ± 0.00115` | `0.2139` | `72.4` | `0.6453` | `0.976 (0.886)` | `0.00000` | `33.42` |
| **`Null_UniformKernel_KPCN`** | `0.00342 ± 0.00104` | **`0.2019`** | `53.6` | `0.6584` | `0.964 (0.845)` | `0.00000` | **`28.12`** |
| `Null_BlindZero_KPCN` | `0.00652 ± 0.00167` | `0.2424` | `66.4` | `0.5542` | `0.951 (0.784)` | `0.00000` | `30.80` |
| **`ReBLUR_Fixed_MIS` (`m17`)** | **`0.00338 ± 0.00112`** | `0.3452` | `34.8` | **`0.6944`** | `0.896 (0.721)` | **`0.00099`** | `29.75 (5.10, 8.18)` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00371 ± 0.00127` | `0.3634` | `34.4` | `0.6883` | `0.886 (0.718)` | `0.00098` | `28.07 (5.11, 7.58)` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00394 ± 0.00126` | `0.3739` | `31.3` | `0.6919` | `0.878 (0.717)` | `0.00102` | `35.04 (3.94, 8.50)` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `99.6` | `0.3166` | `1.000 (0.998)` | `0.00000` | `—` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4249` | `228.1` | `0.2396` | `0.999 (0.996)` | `0.00000` | `—` |

## Paired 10-Family Cluster Bootstrap (`B = 10,000`)

| Comparison | `tm_mse Δ [CI95]` | `hdr_mse Δ [CI95]` | `tm_ssim Δ [CI95]` | `total_ms Δ [CI95]` |
|---|---|---|---|---|
| `KPCN_WMMA - ReBLUR_Fixed_MIS (m17)` | `+0.000427 [+0.000016, +0.000838]` (`12/40, 3/10`) | **`-0.132685 [-0.369550, -0.006388]`** (`30/40, 8/10`) | `-0.043497 [-0.073380, -0.018000]` (`4/40`) | `+3.735 [+3.595, +3.857]` (`0/40`) |
| `KPCN_WMMA - N-BSRF 5.0 (m10)` | `+0.000101 [-0.000405, +0.000604]` (`20/40, 5/10`) | **`-0.150839 [-0.411661, -0.011623]`** (`32/40, 8/10`) | `-0.037394 [-0.068090, -0.011230]` (`8/40`) | `+5.411 [+4.968, +5.859]` (`0/40`) |
| `KPCN_WMMA - Muller-2021 (m11)` | `-0.000130 [-0.000612, +0.000348]` (`26/40, 7/10`) | **`-0.161381 [-0.420467, -0.023953]`** (`38/40, 10/10`) | `-0.040906 [-0.069926, -0.015951]` (`4/40`) | `-1.557 [-3.841, +0.435]` (`25/40`) |
| `KPCN_WMMA - Null_Untrained_KPCN` | `+0.000129 [+0.000021, +0.000252]` (`18/40`) | `-0.001341 [-0.005266, +0.002586]` (`16/40`) | `+0.005650 [-0.000438, +0.014033]` (`23/40`) | `+0.058` (`17/40`) |
| `KPCN_WMMA - Null_UniformKernel_KPCN` | `+0.000388 [+0.000146, +0.000646]` (`4/40, 1/10`) | `+0.010582 [+0.002415, +0.020311]` (`11/40`) | `-0.007456 [-0.013130, -0.002242]` (`8/40`) | `+5.365` (`0/40`) |
| `KPCN_WMMA - Null_BlindZero_KPCN` | `-0.002710 [-0.003944, -0.001545]` (`40/40`) | `-0.029876 [-0.057037, -0.009130]` (`39/40`) | `+0.096753 [+0.073516, +0.119191]` (`40/40`) | `+2.682` (`0/40`) |
| `KPCN_WMMA - PureMC_EqualTime` | `-0.022520 [-0.031456, -0.013360]` (`40/40`) | `-0.401346 [-0.626258, -0.192515]` (`40/40`) | `+0.334358 [+0.265392, +0.403580]` (`40/40`) | — |

## What Genuinely Worked (Major Discoveries!)

1. **Symmetric convex filtering (NO noisy-luma bilateral self-rejection) slashed `hdr_mse` by `-38% to -46%` AND cured darkening!**
   - `KPCN_WMMA`: `hdr_mse = 0.2125` vs `m17 0.3452` (`-38.4%, 30/40`), `m10 0.3634` (`-41.5%, 32/40`), `m11 0.3739` (`-43.2%, 38/40, 10/10 fam`).
   - `Null_UniformKernel_KPCN`: **`hdr_mse = 0.2019`** (`-41.5%` vs `m17`), **`tm_mse = 0.00342`** (nearly tying `m17 0.00338`!), **`total_ms = 28.12 ms`** (faster than `m17 29.75 ms`!).
   - Energy recovery: `KPCN_WMMA e_ratio = 1.007` (**`CrytekSponza = 0.968`** vs `m17 0.721`; `CyberHallPBR = 0.98` vs `0.87`).
2. **Zero color hallucination + strong wins on non-fluted rooms:** `BunnyTeapotGallery #33001` (`tm_mse = 0.00206` vs `m17 0.00278`, `-25.9%`, `SSIM 0.7570`), `SkinnedArena #33004` (`0.00065` vs `0.00073`, `-11.0%`), `CrytekSponza #33000` (`0.00336` vs `0.00359`, `-6.4%`).

## What Failed (`REFUTED` Falsifiers #1, #2, #3, #5) & Root Causes Found Visually

1. **Over-broad geometry mask blurred fluted architectural ridges (`CathedralVault`, `BotanicalAtrium`, `NordicFoundry`, `InstancedColonnade1M`):** `nd >= 0.40` and `d_ptol = 0.22 * depth` (vs ReBLUR's `nd^80`, `sigma_plane = 0.055 * depth`) averaged across vertical marble flutes and shadow troughs, collapsing `SSIM` (`CathedralVault 0.6679 → 0.5425`, `BotanicalAtrium 0.6597 → 0.5329`) and raising `grad_l1` (`+0.00367`, `0/40`).
2. **Coarse `PixelShuffle(2)` `H/2×W/2` logits created subtle `2×2` stipple** on `CrytekSponza` curtains and `BunnyTeapotGallery` red wall.
3. **Null controls `Null_Untrained_KPCN` (`0.00368`) and `Null_UniformKernel_KPCN` (`0.00342`) BOTH beat trained `KPCN_WMMA` (`0.00381`)** on `tm_mse` (and `UniformKernel` beat it on `hdr_mse`, `tm_ssim`, and `total_ms`!).
4. **Speed (`33.48 ms > 27.0 ms`, `dn = 11.92 ms` vs ReBLUR `8.18 ms`):** `kpcn_pack_nhwc`'s `3×3` std loop + 3 uncoalesced reads of `head_nhwc` (`128` halfs/tok) saturated VRAM bandwidth.
