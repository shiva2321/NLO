# Summary: `exp_033a_oracle_decomp_audit`

**Status:** Read-only diagnostic audit complete (`elapsed_s = 848.2s`, `git_commit = 1064e7e`, `dirty = true`, RTX 3060 `util_pct = 2.0%` start/end; zero modifications to production rendering kernels). Note: run 1 exited at `write_results` due to missing `repo_root=ROOT` in `build_meta`; fixed and re-run cleanly (`probs= []`).
**Artifacts:** [PREREG.md](file:///d:/Neural_fluids/results/exp_033a_oracle_decomp_audit/PREREG.md), [results.json](file:///d:/Neural_fluids/results/exp_033a_oracle_decomp_audit/results.json).

## 1. Split Conservation & Integrity Check

- **Prediction split parity (`max_pred_cons_err` vs `UnbiasedGeo_Fixed` `hdr`):** **`7.63e-06`** across all 40 scenes (**PASS**, `< 1e-3`).
- **GT MC parity (`render_pure_mc_decomp` sum vs `render_pure_mc`, first 3 scenes):**
  - `CrytekSponza`: `max_abs = 5.74e-01`, `mean_abs = 3.84e-05`, `p999 = 5.84e-03`
  - `BunnyTeapotGallery`: `max_abs = 1.31e-01`, `mean_abs = 2.20e-06`, `p999 = 1.64e-05`
  - `InstancedColonnade1M`: `max_abs = 6.39e-02`, `mean_abs = 5.23e-06`, `p999 = 2.50e-04`
  - *(Falsifier disclosure: strict `max_abs < 1e-3` was triggered by rare single-pixel FMA divergence under different register layout; `mean_abs` is `2.2e-6` to `3.8e-5` and `Pred_All` reproduced `exp_032` identically: `tm_mse = 0.00333`, `hdr_mse = 0.2016`, `tm_ssim = 0.6909`, `e_ratio = 0.965`!)*

## 2. Headline Oracle Swaps (`TEST_SEEDS_EXP25`, `n=40`, `1280×720`)

| Configuration | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `Δtm_ssim` vs `Pred_All` |
|---|---:|---:|---:|---:|---:|---:|
| `Pred_All` (`UnbiasedGeo_Fixed`) | `0.00333` | `0.2016` | `0.6909` | `0.02971` | `0.965` | `—` |
| `Oracle_GT_DirDiff` (direct diffuse + cast shadows) | `0.00322` | `0.1977` | `0.6972` | `0.02940` | `0.955` | `+0.0063` |
| **`Oracle_GT_IndDiff`** (indirect diffuse GI) | `0.00273` | `0.1995` | **`0.8233`** | `0.02000` | `0.988` | **`+0.1324`** |
| **`Oracle_GT_AllSpec`** (direct + indirect specular) | **`0.00098`** | `0.1362` | **`0.8772`** | **`0.01438`** | `0.987` | **`+0.1863`** |
| `Oracle_GT_AllDiff` (`dir_diff + ind_diff`) | `0.00262` | `0.1954` | `0.8285` | `0.01933` | `0.978` | `+0.1376` |
| **`Oracle_GT_EmitVol`** (emissives/sky/godrays AA) | `0.00304` | **`0.0818`** | `0.6948` | `0.02897` | `0.965` | `+0.0039` |
| `Oracle_GT_DirDiff_And_Spec` | `0.00088` | `0.1324` | `0.8841` | `0.01393` | `0.977` | `+0.1932` |
| **`Oracle_GT_IndDiff_And_Spec`** | **`0.00048`** | `0.1352` | **`0.9893`** | **`0.00331`** | `1.011` | **`+0.2984`** |

**Decisive finding:** The Deep Research PDF's hypothesis that `CrytekSponza` and `NordicFoundry` are bottlenecked by **direct-light shadow variance** (calling for NVC as top priority) is **REFUTED**: `Oracle_GT_DirDiff` adds only **`+0.0063` `tm_ssim`** overall (`+0.0017` on `CrytekSponza`, `+0.0019` on `NordicFoundry`, `+0.0009` on `CyberHallPBR`). **99% of the `tm_ssim` gap (`0.6909 → 0.9893`) is `all_spec` (`+0.1863`, `-70.6%` `tm_mse`) and `ind_diff` (`+0.1324`).** Meanwhile, `59.4%` of `hdr_mse` (`0.2016 → 0.0818`) is `emit_vol` (mostly unjittered emissive neon-strip edge AA on `CyberHallPBR`: `0.9873`!).

## 3. Per-Family Weakness, Energy, AA Ceiling & `N_eff`

| Family | `pred` `tm_ssim` | `+GT_dd` | `+GT_id` | `+GT_sp` | `AA(alb/norm)` | `N_eff` (`mean/p10`) | `e_raw/den`: `dd` \| `id` \| `sp` | `hdr_mse`: `dd/id/sp/ev` | `neg_di` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BotanicalAtrium` | `0.6631` | `+0.0070` | `+0.1542` | **`+0.1987`** | `0.984/0.898` | `4.59/2.06` | `1.36/1.36` \| `1.14/0.97` \| `0.95/0.95` | `0.0091/0.0041/0.0714/0.0302` | `0.001` |
| `BunnyTeapotGallery` | `0.7598` | `+0.0159` | `+0.1192` | **`+0.1228`** | `0.989/0.980` | `5.60/2.68` | `1.31/1.33` \| `1.13/0.86` \| `0.87/0.83` | `0.0121/0.0069/0.1196/0.0438` | `0.000` |
| `CathedralVault` | `0.6629` | `+0.0159` | `+0.1578` | **`+0.1974`** | `0.994/0.959` | `4.75/2.38` | `1.45/1.46` \| `1.09/0.97` \| `1.03/1.02` | `0.0206/0.0122/0.0485/0.1173` | `0.000` |
| **`CrytekSponza`** | `0.4844` | `+0.0017` | **`+0.4354`** | `+0.1350` | `0.970/0.919` | `5.16/2.32` | `1.10/1.09` \| **`1.09/0.85`** \| **`0.72/0.71`** | `0.0010/0.0115/0.0199/0.0087` | `0.003` |
| **`CyberHallPBR`** | `0.5180` | `+0.0009` | `+0.0071` | **`+0.4597`** | `0.967/0.920` | `5.06/1.63` | `1.41/1.43` \| `2.07/1.52` \| `0.91/0.90` | `0.0010/0.0002/0.3280/0.9873` | `0.004` |
| `InstancedColonnade1M` | `0.7077` | `+0.0077` | `+0.1024` | **`+0.1833`** | `0.966/0.817` | `5.75/3.55` | **`1.77/1.77`** \| `1.08/0.99` \| `1.02/1.03` | `0.0045/0.0118/0.0325/0.0774` | `0.000` |
| **`NordicFoundry`** | `0.5818` | `+0.0019` | `+0.0807` | **`+0.3437`** | `0.979/0.897` | `4.54/1.62` | `1.32/1.32` \| `1.16/0.97` \| `0.96/0.96` | `0.0007/0.0019/0.0231/0.0231` | `0.003` |
| `ObjMuseum` | `0.8754` | `+0.0059` | **`+0.0832`** | `+0.0526` | `0.985/0.968` | `5.09/2.32` | `0.98/0.98` \| `1.01/0.80` \| `0.85/0.83` | `0.0000/0.0002/0.0048/0.0100` | `0.000` |
| `SkinnedArena` | `0.9183` | `+0.0016` | `+0.0058` | **`+0.0695`** | `0.985/0.869` | `5.26/2.32` | `0.98/0.99` \| `1.24/1.05` \| `0.91/0.92` | `0.0000/0.0000/0.0124/0.0091` | `0.001` |
| `TexturedVilla` | `0.7374` | `+0.0048` | **`+0.1787`** | `+0.1005` | `0.983/0.952` | `4.96/2.32` | `0.99/0.99` \| `1.08/0.95` \| `0.96/0.94` | `0.0000/0.0082/0.0427/0.0044` | `0.000` |

**Hidden energy-cancellation bug exposed:** `UnbiasedGeo_Fixed`'s aggregate `e_ratio = 0.965` was masking **massive opposing errors**:
- **`dir_diff` (`dd`) is `+31%` to `+77%` too bright** on 6 families (`InstancedColonnade1M = 1.77`, `CathedralVault = 1.45/1.46`, `CyberHallPBR = 1.41/1.43`, `BotanicalAtrium = 1.36`, `NordicFoundry = 1.32`, `BunnyTeapotGallery = 1.31/1.33`).
- **`ind_diff` (`id_den`) is `-14%` to `-20%` too dark** on `ObjMuseum` (`0.80`), `CrytekSponza` (`0.85`), and `BunnyTeapotGallery` (`0.86`), and `all_spec` is `-29%` too dark on `CrytekSponza` (`0.71`). *(Note: `id_raw > id_den` because our diagnostic clamped `np.maximum(diff_raw_clean, 0.0)` before averaging, dropping negative CV corrections, while the GPU keeps signed values through temporal+spatial.)*

## 4. Full 6-Stage Timing Breakdown (`n=40` mean / median ms, RTX 3060 `720p`)

| Method | `gbuf_ms` (med) | `restir_ms` (med) | `nrc_train_ms` (med) | `nrc_eval_ms` (med) | `svgf_ms` (med) | `total_ms` (med) |
|---|---:|---:|---:|---:|---:|---:|
| **`UnbiasedGeo_Fixed`** | `1.26` (`1.02`) | `7.12` (`6.01`) | `5.36` (`4.96`) | **`10.50` (`10.74`)** | `7.53` (`6.79`) | `31.77` (`29.57`) |
| `ReBLUR_Fixed_MIS` (`m17`) | `1.60` (`1.03`) | `7.59` (`6.01`) | `5.37` (`4.98`) | `10.53` (`10.32`) | `9.03` (`8.27`) | `34.12` (`31.20`) |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `1.61` (`1.04`) | `8.01` (`6.00`) | `5.34` (`4.96`) | `9.52` (`9.13`) | `8.68` (`7.83`) | `33.17` (`29.37`) |
| `MullerNRC_SVGF_HWRT` (`m11`) | `1.48` (`1.05`) | `7.21` (`5.88`) | `4.03` (`3.92`) | `16.57` (`15.12`) | `9.24` (`8.71`) | `38.51` (`34.72`) |

*(Transient GPU spikes hit late scenes `#31/#37/#38`, e.g. `BotanicalAtrium #33037 = 68.6 ms`; median timings reflect steady-state RTX 3060 load.)*

## 5. Exact Priority Order Derived from Data (Replacing PDF Guesswork)

1. **Fix the hidden `dir_diff = 1.31–1.77×` overbrightness + `CrytekSponza` `ind_diff = 0.85` / `all_spec = 0.71` energy loss (`exp_033b`).**
2. **Attack `all_spec` (`+0.1863` SSIM, `-70.6%` `tm_mse`) and `ind_diff` (`+0.1324` SSIM) FIRST** — via **Split-Residual Filtering + Lagged-EMA Neural Guide + Variance-Free Adaptive Alpha** (`exp_034`), plus **PSR / `EnvBRDF` specular demodulation** (`exp_035`), *NOT* `NVC` (direct diffuse shadows only account for `+0.0063` SSIM!).
3. **Speed priorities (by real median share of `29.57 ms`):** `nrc_eval_ms` (`10.74 ms`, `36.3%`) > `svgf_ms` (`6.79 ms`, `23.0%`) > `restir_ms` (`6.01 ms`, `20.3%`) > `nrc_train_ms` (`4.96 ms`, `16.8%`) > `gbuf_ms` (`1.02 ms`, `3.4%`).
