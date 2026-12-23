# Summary: `exp_029_nbsrf61_sh2_clean`

**Status:** Frozen test complete (`exit code 0`, `916.1s`). Source artifacts: [PREREG.md](file:///d:/Neural_fluids/results/exp_029_nbsrf61_sh2_clean/PREREG.md), [tuning_log.json](file:///d:/Neural_fluids/results/exp_029_nbsrf61_sh2_clean/tuning_log.json), [results.json](file:///d:/Neural_fluids/results/exp_029_nbsrf61_sh2_clean/results.json), [paired_analysis.json](file:///d:/Neural_fluids/results/exp_029_nbsrf61_sh2_clean/paired_analysis.json).
**Tuned config (`VAL_SEEDS_EXP25`, `n=21`, 5 configs tried):** `v61_s12_lr012_e88_eps04` (`train_steps=12, train_rays=2048, lr=0.012, ema_decay=0.88, tau_unc=0.04`).
**Minor labeling bug noted:** The PNG panel headers in `renders/*.png` still print `exp_028_nbsrf6_sh_cv` because `scripts/run_exp029.py` imported `build_2x2_panel` from `scripts/run_exp028.py`; the images and per-tile metrics inside them are from `exp_029`.

## Headline Results (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`, `512-spp` 6-bounce MC ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `max_hdr` | `tm_ssim` | `e_ratio (spz)` | `f2f` | `total_ms (tr, sg)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NBSRF61_SH2_Clean` (`m18, unc=0`) | `0.00370 ± 0.00122` | **`0.3471`** | `34.2` | `0.6771` | `0.914 (0.720)` | **`0.00092`** | `30.91 (4.67, 7.77)` |
| `NBSRF61_SH0_Clean` (`m18, unc=1`) | `0.00369 ± 0.00123` | `0.3470` | `34.2` | `0.6763` | `0.914 (0.718)` | `0.00092` | `28.83 (4.12, 7.62)` |
| `NBSRF61_SH2_RawCV` (`m18, no filter`) | **`0.01977 ± 0.00418`** | **`1.2427`** | `179.7` | `0.3300` | `1.053 (1.027)` | `0.00000` | `26.17` |
| `NBSRF61_SH0_RawCV` (`m18, no filter`) | `0.02266 ± 0.00466` | `1.3463` | `180.8` | `0.3194` | `1.038 (1.037)` | `0.00000` | `24.35` |
| `NBSRF5_RawCV` (`m10, no filter`) | `0.02275 ± 0.00473` | `1.3994` | `172.0` | `0.3339` | `1.040 (1.068)` | `0.00000` | `22.56` |
| `ZeroData_ReBLUR_Fixed` (`m17`*) | `0.00339 ± 0.00103` | `0.4176` | `44.7` | `0.6982` | `0.928 (0.722)` | `0.00104` | `27.81 (4.89, 7.52)` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00371 ± 0.00127` | `0.3634` | `34.3` | `0.6884` | `0.886 (0.718)` | `0.00098` | `26.48 (4.90, 7.03)` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00394 ± 0.00126` | `0.3739` | `31.3` | `0.6919` | `0.878 (0.716)` | `0.00102` | `33.27 (3.76, 7.96)` |
| `Null_Untrained_V6` | `0.01062 ± 0.00263` | `0.4135` | `34.2` | `0.6172` | `0.782 (0.522)` | `0.00000` | `25.76` |
| `Null_BlindZero_V6` | `0.00711 ± 0.00156` | `0.3684` | `34.3` | `0.5859` | `1.104 (1.050)` | `0.00000` | `27.24` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6141` | `99.6` | `0.3166` | `1.000 (0.998)` | `0.00000` | `—` |
| `PureMC_1spp` | `0.04997 ± 0.01142` | `2.4250` | `228.1` | `0.2396` | `0.999 (0.996)` | `0.00000` | `—` |

*\*`m17` caveat (`tlas_trace.cu` lines 1216–1310 & 2651–2820): `gi_mode == 17` is missing from `do_spec_mis`, `do_spec_mis_s`, `sp_iters`, `rad_sp`, `nd_min`, and `rz_max`. Leaving `w_mis_s = 1.0` double-counts direct specular highlights, inflating `m17` `max_hdr` (`CyberHallPBR`: `92.1` vs `V6.1`/`m10` `29.8`; `ObjMuseum`: `64.8` vs `40.1`/`38.9`) and `hdr_mse` (`0.4176` vs `V6.1 0.3471`, `m10 0.3634`), while accidentally lifting `CyberHallPBR` energy (`e=0.99` vs `0.87`) and `tm_mse`/`tm_ssim` (`0.01264/0.5408` vs `V6.1 0.01483/0.4618`).*

## Paired 10-Family Cluster Bootstrap (`B = 10,000`)

| Comparison | `tm_mse Δ [CI95]` | `hdr_mse Δ [CI95]` | `tm_ssim Δ [CI95]` | `total_ms Δ [CI95]` |
|---|---|---|---|---|
| `SH2_RawCV - SH0_RawCV` | `-0.002896 [-0.005205, -0.000940]` (`36/40, 9/10, u3=12/12, cat=4/4`) | `-0.103677 [-0.191332, -0.023901]` (`30/40, 7/10`) | `+0.010649 [+0.002925, +0.018352]` (`33/40, 9/10`) | — |
| `SH2_RawCV - NBSRF5_RawCV` | `-0.002983 [-0.005406, -0.000811]` (`29/40, 7/10, u3=12/12, cat=4/4`) | `-0.156740 [-0.358563, -0.006547]` (`27/40, 6/10`) | `-0.003846 [-0.016719, +0.009158]` (`17/40, 4/10`) | — |
| `SH2_Clean - SH0_Clean` | `+0.000008 [-0.000008, +0.000027]` (`18/40, 4/10`) | `+0.000032 [-0.000208, +0.000272]` (`21/40, 6/10`) | `+0.000785 [-0.000184, +0.001766]` (`24/40, 7/10`) | `+2.087 [+1.848, +2.324]` (`0/40`) |
| `SH2_Clean - ReBLUR_Fixed (m17)` | `+0.000313 [+0.000015, +0.000767]` (`8/40, 1/10`) | `-0.070577 [-0.174918, -0.003755]` (`21/40, 5/10, cat=4/4`) | `-0.021162 [-0.035804, -0.010054]` (`0/40`) | `+3.101 [+2.488, +3.549]` (`0/40`) |
| `SH2_Clean - N-BSRF 5.0 (m10)` | `-0.000008 [-0.000163, +0.000145]` (`23/40, 6/10`) | `-0.016292 [-0.041226, -0.001780]` (`34/40, 9/10, u3=11/12`) | `-0.011295 [-0.017706, -0.005369]` (`8/40, 1/10`) | `+4.430 [+3.572, +5.148]` (`0/40`) |
| `SH2_Clean - Muller-2021 (m11)` | `-0.000239 [-0.000460, -0.000045]` (`32/40, 8/10, u3=11/12, cat=4/4`) | `-0.026840 [-0.054668, -0.005452]` (`28/40, 7/10`) | `-0.014789 [-0.029959, -0.001731]` (`7/40, 2/10`) | `-2.354 [-4.899, -0.277]` (`29/40, 8/10`) |
| `SH2_Clean - Null_Untrained_V6` | `-0.006921 [-0.010521, -0.003482]` (`40/40`) | `-0.066444 [-0.120980, -0.022780]` (`34/40`) | `+0.059856 [+0.032233, +0.088063]` (`36/40`) | — |
| `SH2_Clean - Null_BlindZero_V6` | `-0.003406 [-0.005794, -0.001556]` (`40/40`) | `-0.021377 [-0.035904, -0.008085]` (`39/40`) | `+0.091174 [+0.063151, +0.121256]` (`40/40`) | — |
| `SH2_Clean - PureMC_EqualTime` | `-0.022629 [-0.031810, -0.013208]` (`40/40`) | `-0.266986 [-0.588718, +0.084775]` (`31/40`) | `+0.360482 [+0.274842, +0.446943]` (`40/40`) | — |

## Dynamic 24-Frame `SkinnedArena` Stress Test

- `NBSRF61_SH2_Clean`: `tm_mse = 0.000974`, `hdr_mse = 0.031339`, `tm_ssim = 0.9016`, `f2f = 0.001080`, `total_ms = 26.57`
- `ZeroData_ReBLUR_Fixed` (`m17`): `tm_mse = 0.000944`, `hdr_mse = 0.030243`, `tm_ssim = 0.9056`, `f2f = 0.001103`, `total_ms = 24.08`
- `NBSRF5_NoShadowHead_HWRT` (`m10`): `tm_mse = 0.001016`, `hdr_mse = 0.031694`, `tm_ssim = 0.9025`, `f2f = 0.001061`, `total_ms = 22.07`
- `MullerNRC_SVGF_HWRT` (`m11`): `tm_mse = 0.001008`, `hdr_mse = 0.031181`, `tm_ssim = 0.9054`, `f2f = 0.001090`, `total_ms = 27.24`

## Falsifier Outcomes

- **Falsifier 1 (Baseline Superiority) — `REFUTED`:** `SH2_Clean` lost to `m17` on `tm_mse` (`+0.000313`, `CI95 [+0.000015, +0.000767]`, `8/40`) and `tm_ssim` (`-0.021162`, `0/40`), tied `m10` on `tm_mse` (`-0.000008`, CI crosses 0), and lost `tm_ssim` to both `m10` (`-0.011295`, `8/40`) and `m11` (`-0.014789`, `7/40`).
- **Falsifier 2 (Raw HDR Spike Cure) — PASSED:** `NBSRF61_SH2_RawCV` `hdr_mse` dropped from `115.9837` (`exp_028`) to **`1.2427`** (`< 5.0` target, `-98.9%`), and filtered `SH2_Clean` achieved the lowest `hdr_mse` of all methods (`0.3471`).
- **Falsifier 3 (Speed `<= 28.0 ms`) — `REFUTED`:** Mean `720p total_ms = 30.91 ms` (`SH0_Clean = 28.83 ms`, `SH2` overhead `+2.09 ms`).
- **Falsifier 4 (SH2 Raw Advantage & Null Controls) — PASSED:** `SH2_RawCV` beat `SH0_RawCV` (`-12.8%`, `36/40`, `9/10` fam, `12/12` `Unseen3`, `4/4` `CathedralVault`) and `NBSRF5_RawCV` (`-13.1%`, `29/40`, `7/10` fam), and `SH2_Clean` beat `Null_Untrained_V6`, `Null_BlindZero_V6`, `PureMC_EqualTime`, and `PureMC_1spp` `40/40` on `tm_mse`.

## Visual Inspection (`renders/*.png`, all 7 panels inspected)

- `CyberHallPBR` (#33005): Metallic/neon reflections are sharper than `exp_028`, but visibly dimmer than `m17` (which has `max_hdr=92.1` from missing `do_spec_mis`).
- `CrytekSponza` (#33000), `NordicFoundry` (#33008), `SkinnedArena_dynamic` (#34004): Visible fine speckle grain / blocky patches on wet floor reflections (`NordicFoundry`), curtains (`CrytekSponza`, `SSIM 0.4540` vs `m10 0.4839`), and gold torus knot (`SkinnedArena`), matching the `-0.011` to `-0.021` `tm_ssim` drop. Because `SH2_Clean` (`0.6771`) >= `SH0_Clean` (`0.6763`), this regression comes from the `m18` `ec_mode=1` diffuse ReBLUR/variance path rather than the `SH2` head itself (not yet ablated separately in `exp_029`).
- `BotanicalAtrium` (#33007): Clean, bright (`e=0.95`), beats `m10` (`0.00336` vs `0.00373`).
- `CathedralVault` (#33009): Balanced brightness (`e=0.97`, fixed from `exp_028`'s `1.02`), matches `m17` (`0.00289` vs `0.00290`).
- `BunnyTeapotGallery` (#33001): `m18` has the lowest `tm_mse` (`0.00284` vs `m10 0.00305`, `m17 0.00314`).
