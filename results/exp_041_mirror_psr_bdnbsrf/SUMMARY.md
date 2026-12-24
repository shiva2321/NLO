# Experiment Summary: `exp_041_mirror_psr_bdnbsrf`

**Date (UTC):** `2026-12-24`
**Parent Commit:** `1b3ef1a` (`exp_040b`)
**Command:** `python -u scripts/run_exp041.py` (`elapsed = 3331.2s`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_041_mirror_psr_bdnbsrf/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_041_mirror_psr_bdnbsrf/results.json) · [paired_analysis.json](file:///d:/Neural_fluids/results/exp_041_mirror_psr_bdnbsrf/paired_analysis.json) · local-only renders `renders/FireMirrorsRoom_v{0,1,2}_compare.png`
**GPU Environment:** RTX 3060, `1280×720`, start `util=0.0%, vram=2713.0 MB, temp=59.0 °C, sm=1777.0 MHz`, end `util=32.0%, vram=6017.0 MB, temp=72.0 °C, sm=1905.0 MHz`.

---

## 1. Claim & Key Findings

**`exp_041a` decisively isolated the `exp_039a` gain to `NoSplit` (`split_mode = 0`), not `FixedEMA` (`resp_mode = 0`). 2-bounce Mirror PSR (`PSR_u18`, `+0.465 ms`) visually eliminated all orange confetti on `FireMirrorsRoom` mirrors and lifted `v2 e_ratio` (`0.607 → 0.876`), but failed F1 against the existing frosted `alpha >= 0.012` reference (which clamps every `Pr < 0.11` mirror in `render_pure_mc` into frosted glass). `BD-NBSRF` (`BD_u18`) failed F2 decisively (`v12_mean` `e_ratio` only `+0.005`, and blew up `BunnyTeapotGallery` `tm_mse 0.00167 → 0.00530`, `e_ratio 0.947 → 1.276`).**

Claim ledger entries: **`C118` (`OBSERVED`)**, **`C119` (`REFUTED`)**.

---

## 2. `exp_041a` — `2×2` Decoupling Probe (`VAL_SEEDS_EXP25`, `n = 10`, `48f`, `2048-spp` Ref)

| Arm | `split_mode` | `resp_mode` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `gpu_only_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Split_Resp_u9` | `1` | `1` | `0.001987` | `0.1234` | `0.8068` | `0.01848` | `0.9637` | `0.00066` | `24.99` |
| `Split_FixedEMA_u4`* | `1` | `0` | `0.002145` | `0.2588` | `0.7948` | `0.01854` | `0.9353` | `0.00056` | `24.98` |
| **`NoSplit_Resp_u20`** | **`0`** | **`1`** | **`0.001788`** | **`0.1125`** | **`0.8153`** | `0.01864` | `0.9633` | `0.00073` | **`23.58`** |
| **`NoSplit_FixedEMA_u18`** | **`0`** | **`0`** | **`0.001787`** | **`0.1132`** | **`0.8139`** | **`0.01842`** | **`0.9643`** | `0.00069` | **`23.51`** |

*\*`u4` also enables Karis TAA (explaining `hdr_mse = 0.2588`). Comparing unconfounded `u9 → u20` proves `NoSplit` alone drives `-10.0% tm_mse`, `-8.8% hdr_mse`, `+0.0085 tm_ssim`, and `-1.41 ms`.*

---

## 3. Headline Results (`TEST_SEEDS_EXP25`, `n = 40`, `48f`, Existing `alpha >= 0.012` Reference)

| Arm | `gpu_only_ms` (±CI95) | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `2k ssim` | `Dyn24f` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Base_u18`** | `22.62 ± 0.58` | **`0.00225`** | `0.1391` | `0.7208` | **`0.02687`** | `0.9674` | `0.00069` | `0.8094` | `0.000569` |
| **`Base_u19`** | `23.56 ± 0.58` | **`0.00225`** | **`0.1375`** | **`0.7228`** | `0.02703` | `0.9669` | `0.00073` | **`0.8106`** | `0.000570` |
| `PSR_u18` | `23.09 ± 0.60` | `0.00255` | `0.1637` | `0.7148` | `0.02712` | `0.9651` | `0.00077` | `0.8015` | `0.000651` |
| `BD_u18` | `22.45 ± 0.60` | `0.00262` | `0.1401` | `0.7074` | `0.02693` | `1.0023` | `0.00069` | `0.7940` | `0.000571` |
| `PSR_BD_u18` | `22.96 ± 0.59` | `0.00291` | `0.1645` | `0.7020` | `0.02719` | `1.0002` | `0.00077` | `0.7869` | `0.000653` |
| `PSR_BD_u19` | `23.89 ± 0.59` | `0.00291` | `0.1640` | `0.7040` | `0.02735` | `0.9998` | `0.00080` | `0.7883` | `0.000655` |
| `PSR_BD_T9` | `18.84 ± 0.61` | `0.00298` | `0.1652` | `0.6957` | `0.02737` | `0.9942` | `0.00079` | `0.7787` | `0.000663` |
| `ReBLUR_Fixed_MIS` | `27.04 ± 0.87` | `0.00260` | `0.3101` | `0.7032` | `0.02703` | `0.9204` | `0.00061` | `0.7913` | `0.000668` |
| `Null_BlindZero_PSR_u18` | `17.34 ± 0.54` | `0.00350` | `0.1696` | `0.6737` | `0.02734` | `0.9410` | `0.00000` | — | — |

### External `exp_039b` (`n = 20`, `2048-spp`) & `FireMirrorsRoom` `v0/v1/v2` Energy

- External means: `Base_u18` (`21.01 ms`, `tm=0.00114`, `ssim=0.8970`, `e=0.9668`), `Base_u19` (`22.03 ms`, `tm=0.00110`, `ssim=0.8996`), `PSR_u18` (`21.43 ms`, `tm=0.00156`, `ssim=0.8752`, `e=0.9764`), `BD_u18` (`20.83 ms`, `tm=0.00114`, `ssim=0.8958`, `e=0.9691`), `PSR_BD_T9` (`16.42 ms`, `tm=0.00159`, `ssim=0.8716`, `e=0.9749`), `ReBLUR_Fixed_MIS` (`24.59 ms`, `tm=0.00112`, `ssim=0.8922`, `e=0.9245`), `Null_BlindZero_PSR_u18` (`14.84 ms`, `tm=0.00176`, `ssim=0.8656`).
- `FireMirrorsRoom` `e_ratio` (`v0 / v1 / v2 | v12_mean`):
  - `Base_u18`: `1.061 / 0.707 / 0.607 | 0.657`
  - **`PSR_u18`:** `1.063 / 0.727 / 0.876 | 0.801`
  - `BD_u18`: `1.065 / 0.713 / 0.611 | 0.662`
  - `PSR_BD_u18`: `1.067 / 0.724 / 0.883 | 0.803`
  - `ReBLUR_Fixed_MIS`: `0.964 / 0.657 / 0.582 | 0.620`

---

## 4. What Failed & Falsifier Verdicts

| Falsifier | Verdict | Exact Evidence |
|---|---|---|
| **F1 (`PSR_u18` vs `Base_u18`)** | **Visual PASS; Metrics REFUTED** | Visual inspection of `FireMirrorsRoom_v0/v2_compare.png`: confetti **100% eliminated**, crisp mirror-in-mirror reflections, cost `+0.465 ms CI95[+0.334, +0.580]` (`< +1.0 ms`). Metrics vs frosted `alpha >= 0.012` ref **REFUTED**: `tm_mse +0.000303 (+13.3%, 7/40)`, `tm_ssim -0.005929 (1/40)`, `grad_l1 +0.000250 (2/40)` (`BunnyTeapotGallery` won `0.00167 → 0.00161`; frosted-ref families `CyberHallPBR`, `NordicFoundry`, `CathedralVault`, `TexturedVilla` regressed because sharp mirrors differ from `rough >= 0.11` ref!). |
| **F2 (`BD_u18` vs `Base_u18`)** | **REFUTED** | `FireMirrorsRoom v12_mean` `e_ratio` rose only `+0.005` (`0.657 → 0.662`, `< +0.05`). On `n = 40`, `tm_mse` regressed `+0.000373 (+16.6%)` and `tm_ssim` dropped `-0.013388 (11/40)`, driven almost entirely by **`BunnyTeapotGallery` (`tm_mse 0.00167 → 0.00530`, `e_ratio 0.947 → 1.276`)** (`CrytekSponza` improved slightly: `0.00301 → 0.00298`, `e 0.843 → 0.857`). **`BD-NBSRF` remains OFF by default.** |
| **F3 (`PSR_BD_u18` vs `m17` & `Null_BlindZero`)** | **REFUTED (quality vs `m17`)** | `PSR_BD_u18` beat `m17` on speed (`-4.079 ms, 40/40`) and `hdr_mse` (`-0.145654, 36/40`), but lost/crossed `0` on `tm_mse` (`+0.000312`), `tm_ssim` (`-0.001195`), and `grad_l1` (`+0.000160`) due to `BD` blow-up + frosted ref. vs `Null_BlindZero_PSR_u18`: `36/40` `tm_mse`, `36/40` `tm_ssim`, `36/40` `grad_l1`, `33/40` `hdr_mse`. |
| **F4 (`exp_041a` decoupling)** | **PASS** | `NoSplit` (`split_mode = 0`), not `FixedEMA`, isolated as primary driver (`u9 → u20`: `-10.0% tm_mse`, `+0.0085 tm_ssim`, `-1.41 ms`). |

---

## 5. Limitations & Next Step

- **Root cause of `PSR` metric gap:** all 8 GGX sites in [tlas_trace.cu](file:///d:/Neural_fluids/rust/crates/nlo_cuda/kernels/tlas_trace.cu#L643-L755) clamp `alpha = max(rough^2, 0.012f)` (`rough >= 0.11`). Evaluating `PSR_u18` against a **true mirror** (`alpha >= 0.001f`) reference requires a separate new experiment (`exp_041b_true_mirror_ggx`) without altering `exp_041`'s frozen reference.
- `BD-NBSRF` needs either MIS/clamping on bright emissive-originated walks or exclusion from default config (kept off by default, behind `fast_opts & 512`).
- External suite has `4` families (`OBSERVED`).
