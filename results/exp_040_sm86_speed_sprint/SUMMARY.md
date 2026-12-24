# Experiment Summary: `exp_040_sm86_speed_sprint`

**Date (UTC):** `2026-12-24T17:08:50+00:00`
**Parent Commit:** `ecce2a80820469a840d02159f3356ac86332891f` (`git_dirty = True`)
**Command:** `python -u scripts/run_exp040.py` (`elapsed = 2602.9s`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_040_sm86_speed_sprint/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_040_sm86_speed_sprint/results.json) · [paired_analysis.json](file:///d:/Neural_fluids/results/exp_040_sm86_speed_sprint/paired_analysis.json)
**GPU Environment:** RTX 3060, `1280×720`, start `util=0.0%, vram=2053.0 MB, temp=55.0 °C, sm=1777.0 MHz`, end `util=92.0%, vram=6281.0 MB, temp=75.0 °C, sm=1905.0 MHz`.

---

## 1. Claim

**Exact `sm_86` kernel optimizations (`fast_opts = 15`: `OPT-1`..`OPT-4d`) preserved output quality identically while cutting mean `gpu_only_ms` by `-1.74 ms` (`40/40, 10/10`) on internal `n = 40` and `-2.83 ms` (`18/20, 4/4`) on external `exp_039b` (`n = 20`), and isolating true CUDA-event `svgf_ms` to `2.23–2.35 ms` — however, strict pre-registered falsifiers on the `-3.0 ms` internal exact-opt target, all three training-amortization arms, and the `20.0 ms` `HighCov` / `16.0 ms` `Tiled` frame-time gates were REFUTED.**

Claim ledger entries: **`C114` (`OBSERVED`)**, **`C115` (`REFUTED`)**.

---

## 2. Headline Results (`TEST_SEEDS_EXP25`, `n = 40`, `1280×720`, `512-spp` MC Ref)

| Arm | `gpu_only_ms` (mean ± CI95, med, [min, max]) | `total_ms` | `gbuf` | `restir` | `train` | `eval` | `svgf`* | `sol` | `taa` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Anchor_u18` (`fo=0`) | `28.67 ± 0.66` (med `28.46`, `[24.79, 32.33]`) | `30.26` | `1.01` | `5.58` | `4.95` | `12.21` | `6.51` | `0.93` | `0.27` | `0.00242` | `0.1523` | `0.7237` | `0.02636` | `0.9480` | `0.00102` |
| `Anchor_u19` (`fo=0`) | `28.69` (med `28.50`) | `30.26` | `1.01` | `5.55` | `4.93` | `12.19` | `6.58` | `1.02` | `0.27` | `0.00245` | `0.1523` | `0.7253` | `0.02655` | `0.9453` | `0.00113` |
| **`Opt_u18_Exact` (`fo=15`)** | **`26.94 ± 0.70`** (med `27.29`, `[23.37, 30.88]`) | `28.48` | `1.01` | `5.10` | `4.98` | `11.86` | `2.23` | `0.94` | `0.27` | `0.00242` | `0.1523` | `0.7238` | `0.02636` | `0.9481` | `0.00105` |
| **`Opt_u19_Exact` (`fo=15`)** | **`26.93 ± 0.66`** (med `27.45`, `[23.36, 30.99]`) | `28.47` | `1.01` | `5.09` | `4.95` | `11.82` | `2.31` | `1.02` | `0.27` | `0.00245` | `0.1523` | `0.7253` | `0.02655` | `0.9453` | `0.00115` |
| `Opt_T9_Exact` (`tau=0`) | `22.84 ± 0.74` (med `23.49`, `[18.33, 26.75]`) | `24.39` | `1.02` | `5.07` | `4.95` | `8.02` | `2.20` | `0.94` | `0.27` | `0.00249` | `0.1532` | `0.7177` | `0.02650` | `0.9425` | `0.00109` |
| `Opt_T19_Exact` (`tau=0`) | `22.93 ± 0.73` (med `23.69`, `[18.47, 26.08]`) | `24.48` | `1.02` | `5.07` | `4.95` | `8.01` | `2.29` | `1.03` | `0.27` | `0.00255` | `0.1537` | `0.7178` | `0.02678` | `0.9399` | `0.00120` |
| `Opt_u18_s4_r1024` | `26.11 ± 0.63` (med `26.40`, `[22.81, 29.85]`) | `27.70` | `1.01` | `5.08` | `4.19` | `11.85` | `2.22` | `0.94` | `0.27` | `0.00244` | `0.1524` | `0.7224` | `0.02637` | `0.9487` | `0.00105` |
| `Opt_u18_te2_s4` | `24.34 ± 0.61` (med `24.53`, `[20.97, 27.14]`) | `25.90` | `1.01` | `5.06` | `2.47` | `11.83` | `2.22` | `0.93` | `0.27` | `0.00254` | `0.1532` | `0.7196` | `0.02639` | `0.9421` | `0.00106` |
| `Opt_u18_s2_r2048` | `24.42 ± 0.61` (med `24.45`, `[20.96, 27.42]`) | `25.99` | `1.01` | `5.08` | `2.50` | `11.85` | `2.22` | `0.93` | `0.27` | `0.00266` | `0.1543` | `0.7171` | `0.02643` | `0.9291` | `0.00109` |
| `Opt_u19_s2_r2048` | `24.49` (med `24.73`) | `26.04` | `1.02` | `5.08` | `2.50` | `11.83` | `2.31` | `1.02` | `0.27` | `0.00272` | `0.1544` | `0.7184` | `0.02663` | `0.9258` | `0.00119` |
| `Opt_u18_tau055_s2` | `21.13` (med `21.32`) | `22.67` | `1.02` | `5.08` | `2.50` | `8.73` | `2.19` | `0.93` | `0.27` | `0.00277` | `0.1555` | `0.7097` | `0.02662` | `0.9242` | `0.00112` |
| `Opt_T9_s2_r2048` | `20.29 ± 0.65` (med `20.96`, `[16.24, 23.59]`) | `21.83` | `1.02` | `5.09` | `2.50` | `7.90` | `2.19` | `0.93` | `0.27` | `0.00278` | `0.1555` | `0.7095` | `0.02660` | `0.9220` | `0.00113` |
| `Opt_T19_s2_r2048` | `20.41` (med `21.02`) | `21.96` | `1.02` | `5.10` | `2.51` | `7.92` | `2.28` | `1.02` | `0.27` | `0.00286` | `0.1563` | `0.7091` | `0.02693` | `0.9187` | `0.00124` |
| `ReBLUR_Fixed_MIS` (`m17`) | `27.81 ± 0.93` (med `28.84`, `[22.72, 32.50]`) | `29.37` | `1.02` | `5.57` | `4.95` | `9.79` | `8.04` | `0.00` | `0.00` | `0.00339` | `0.3473` | `0.6951` | `0.02674` | `0.8844` | `0.00100` |
| `Null_BlindZero_u18` | `18.93 ± 0.57` (med `19.06`, `[15.93, 22.49]`) | `26.45` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00364` | `0.1600` | `0.6788` | `0.02663` | `0.9322` | `0.00000` |

*\*With `fast_opts & 8`, `svgf_ms` measures true CUDA-event reconstruction (`reproj_blend_fused + solver + taa`), excluding `fin_restir`, `emit_b1`, and `readback_hdr` (`~4.3 ms` previously charged to the residual subtraction in `Anchor` / `m17`).*

### Clean `2048-spp` 10-Scene Diagnostic Mean & Dynamic `SkinnedArena 24f`

| Arm | `2k tm_mse` | `2k hdr_mse` | `2k tm_ssim` | `2k grad_l1` | `2k e_ratio` | `Dyn24f gpu_ms` | `Dyn24f tr_ms` | `Dyn24f tm_mse` | `Dyn24f ssim` | `Dyn24f f2f` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Anchor_u18` | `0.00205` | `0.1478` | `0.8095` | `0.01872` | `0.9523` | `24.97` | `4.09` | `0.000570` | `0.9343` | `0.00068` |
| `Opt_u18_Exact` | `0.00205` | `0.1478` | `0.8095` | `0.01872` | `0.9523` | `24.15` | `4.10` | `0.000570` | `0.9343` | `0.00068` |
| `Opt_u19_Exact` | `0.00209` | `0.1475` | `0.8102` | `0.01898` | `0.9497` | `24.63` | `4.13` | `0.000569` | `0.9352` | `0.00069` |
| `Opt_u18_s4_r1024` | `0.00207` | `0.1478` | `0.8081` | `0.01873` | `0.9526` | `23.40` | `3.41` | `0.000569` | `0.9344` | `0.00068` |
| `Opt_u18_te2_s4` | `0.00218` | `0.1492` | `0.8040` | `0.01877` | `0.9459` | `22.64` | `2.07` | `0.000569` | `0.9344` | `0.00068` |
| `Opt_u18_s2_r2048` | `0.00229` | `0.1500` | `0.8011` | `0.01883` | `0.9350` | `22.37` | `2.06` | `0.000572` | `0.9338` | `0.00069` |
| `Opt_T9_s2_r2048` | `0.00241` | `0.1511` | `0.7916` | `0.01904` | `0.9283` | `18.48` | `2.04` | `0.000560` | `0.9327` | `0.00064` |
| `ReBLUR_Fixed_MIS` | `0.00305` | `0.3430` | `0.7792` | `0.01914` | `0.8861` | `24.15` | `4.19` | `0.000668` | `0.9265` | `0.00055` |

### External `exp_039b` Unseen `2048-spp` Suite (`n = 20`: 4 Families × 5 Views)

| Arm | `gpu_only_ms` (med) | `total_ms` | `gb` | `rs` | `tr` | `ev` | `sg` | `sol` | `taa` | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Anchor_u18` | `28.80` (`28.96`) | `30.30` | `1.10` | `5.02` | `4.59` | `13.06` | `6.53` | `0.96` | `0.27` | `0.00111` | `0.0606` | `0.9026` | `0.01151` | `0.9573` | `0.00042` |
| **`Opt_u18_Exact`** | **`25.97`** (`25.99`) | `27.49` | `1.09` | `3.75` | `4.56` | `12.47` | `2.35` | `0.96` | `0.28` | `0.00111` | `0.0606` | `0.9027` | `0.01151` | `0.9573` | `0.00044` |
| **`Opt_u19_Exact`** | **`25.96`** (`26.05`) | `27.50` | `1.08` | `3.75` | `4.56` | `12.39` | `2.46` | `1.04` | `0.28` | **`0.00107`** | **`0.0595`** | **`0.9054`** | `0.01152` | `0.9568` | `0.00048` |
| `Opt_u18_s2_r2048` | `23.78` (`24.07`) | `25.27` | `1.09` | `3.78` | `2.31` | `12.49` | `2.36` | `0.95` | `0.28` | `0.00118` | `0.0603` | `0.9025` | `0.01152` | `0.9586` | `0.00047` |
| `Opt_u19_s2_r2048` | `24.10` (`24.12`) | `25.70` | `1.11` | `3.80` | `2.31` | `12.61` | `2.45` | `1.04` | `0.28` | `0.00114` | `0.0591` | `0.9052` | `0.01153` | `0.9583` | `0.00051` |
| `Opt_u18_tau055_s2` | `20.50` (`20.45`) | `22.02` | `1.09` | `3.79` | `2.34` | `9.31` | `2.33` | `0.95` | `0.28` | `0.00120` | `0.0605` | `0.9000` | `0.01160` | `0.9571` | `0.00048` |
| `Opt_T9_s2_r2048` | `18.76` (`19.02`) | `20.22` | `1.08` | `3.72` | `2.30` | `7.85` | `2.32` | `0.95` | `0.28` | `0.00122` | `0.0606` | `0.8986` | `0.01161` | `0.9549` | `0.00048` |
| `Opt_T19_s2_r2048` | `18.87` (`18.85`) | `20.36` | `1.10` | `3.75` | `2.28` | `7.88` | `2.38` | `1.02` | `0.27` | `0.00120` | `0.0596` | `0.8998` | `0.01170` | `0.9552` | `0.00053` |
| `ReBLUR_Fixed_MIS` | `26.07` (`25.18`) | `27.63` | `1.09` | `5.03` | `4.56` | `8.81` | `8.15` | `0.00` | `0.00` | `0.00124` | `0.0992` | `0.8957` | `0.01165` | `0.9150` | `0.00044` |
| `Null_BlindZero_u18` | `16.72` (`16.61`) | `24.63` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00` | `0.00147` | `0.0619` | `0.8923` | `0.01164` | `0.9567` | `0.00000` |

External per-family `gpu_only_ms` (`Anchor_u18 -> Opt_u18_Exact`): `AtelierStillLife` `29.37 -> 25.53 (-3.84 ms)`, `ThinWallLanternLab` `29.14 -> 25.81 (-3.34 ms)`, `FireMirrorsRoom` `30.70 -> 27.61 (-3.09 ms)`, `LatticePavilion` `26.00 -> 24.94 (-1.05 ms)`. External `Opt_u19_Exact - Opt_u18_Exact` (`4`-family bootstrap): `tm_mse -0.000041 CI95[-0.000067, -0.000015] (18/20, 4/4)`, `hdr_mse -0.001166 CI95[-0.001793, -0.000428] (19/20, 4/4)`, `tm_ssim +0.002758 CI95[+0.000148, +0.005551] (16/20, 3/4)`.

---

## 3. Null Controls & Verification

- **`Null_BlindZero_u18` vs `Opt_u18_Exact` (`n = 40`):** `Opt_u18_Exact` won `40/40 (10/10)` on `tm_mse` (`-0.001220 CI95[-0.001851, -0.000593]`), `35/40 (9/10)` on `hdr_mse` (`-0.007654 CI95[-0.013032, -0.003099]`), `40/40 (10/10)` on `tm_ssim` (`+0.044975 CI95[+0.031520, +0.059334]`), and `40/40 (10/10)` on `grad_l1` (`-0.000266 CI95[-0.000372, -0.000165]`). On `ext n = 20`: `19/20 tm_mse`, `17/20 tm_ssim`.
- **Pre-run `OPT-4d` parity check (`train_steps = 0`, `fo=15` vs `fo=7`):** bitwise `mean_abs = 0.00000000` (`max = 0.00000000–0.00000005`) across `TexturedVilla`, `CyberHallPBR`, `CrytekSponza`, and `FireMirrorsRoom`, cutting `eval_cv` median from `3.835 -> 3.355 ms` (`-12.5%`), `4.793 -> 4.326 ms` (`-9.8%`), `3.561 -> 3.210 ms` (`-9.9%`), and `5.285 -> 4.524 ms` (`-14.4%`).

---

## 4. Baselines (`ReBLUR_Fixed_MIS`, `m17`)

- **`Opt_u18_Exact` vs `m17` (`n = 40`):** swept all 4 quality metrics **and** `gpu_only_ms` with `CI95` excl. `0` — `gpu_only_ms -0.873 ms CI95[-1.752, -0.020] (29/40, 7/10)`, `tm_mse -0.000971 (36/40, 9/10)`, `hdr_mse -0.194976 (40/40, 10/10)`, `tm_ssim +0.028659 (36/40, 9/10)`, `grad_l1 -0.000376 (34/40, 9/10)`.
- **`Opt_u19_Exact` vs `m17` (`n = 40`):** swept all 4 quality metrics (`36/40, 40/40, 36/40, 25/40`); `gpu_only_ms -0.883 ms (26/40, CI95[-1.794, +0.020])` slightly crossed `0`.
- **`Opt_T9_Exact` vs `m17` (`n = 40`):** `gpu_only_ms -4.973 ms CI95[-5.691, -4.248] (40/40, 10/10)` and swept all 4 quality metrics (`36/40, 40/40, 32/40, 28/40`).
- **External `n = 20` vs `m17`:** `Opt_u18_Exact` / `Opt_u19_Exact` beat `m17` on `tm_mse` (`17/20`), `hdr_mse` (`20/20` / `19/20`), `tm_ssim` (`18/20`), with `gpu_only_ms` tied (`-0.10 / -0.11 ms`, `CI95` crossing `0`). `Opt_T9_s2_r2048` won speed `20/20` (`-7.31 ms`) and `hdr_mse` `20/20`, while `tm_mse`/`tm_ssim`/`grad_l1` `CI95` crossed `0`.

---

## 5. What Failed & Falsifier Outcomes

| Falsifier | Outcome | Exact Measured Evidence |
|---|---|---|
| **F1 (Exact opts parity + `<= -3.0 ms`)** | **PARTIAL / REFUTED (speed)** | Parity **passed**: `Opt_u18_Exact` `dtm=+0.01%`, `dssim=+0.00008`, `de=+0.00002`, `Dyn24f=+0.05%`; `Opt_u19_Exact` `+0.02% / +0.00003 / +0.00002 / -0.16%`. Speed **missed `-3.0 ms` on `n = 40`**: `-1.736 ms CI95[-2.316, -1.231]` (`u18`) and `-1.767 ms CI95[-2.307, -1.286]` (`u19`). Only `sun=F` interiors cleared `-3.0 ms` (`ObjMuseum -3.13`, `BunnyTeapotGallery -3.07`, `CyberHallPBR -2.99`; `ext n=20: -2.83 ms`, `3` of `4` families `<= -3.09 ms`). |
| **F2 (Training amortization)** | **REFUTED (all 3)** | `Dyn24f` lag passed for all 3 (`+0.36%, -0.23%, -0.16% < 2.0%`), **but**: `s2_r2048` (`-2.514 ms`) regressed `tm_mse +9.88% (0/40)`, `dssim=-0.00665`, `de=-0.01897` (`TexturedVilla +44.8%`, `CrytekSponza +20.7%`, `CathedralVault +17.7%`, `NordicFoundry +13.8%`); `te2_s4` (`-2.597 ms`) regressed `tm_mse +4.76% (1/40)`, `dssim=-0.00419`, `de=-0.00600`; `s4_r1024` passed quality (`+0.58%, -0.00134, +0.00059`) **but** saved only `-0.827 ms` (`< 1.5 ms`). |
| **F3 (`HighCov <= 20 ms`, `Tiled <= 16 ms`)** | **REFUTED (both)** | `HighCov` exact = `26.93 ms` (`n=40`) / `25.96 ms` (`ext n=20`); fastest `HighCov` = `24.34 ms` (`te2_s4`) / `23.78 ms` (`s2`). `Tiled` fastest (`T9_s2_r2048`) = `20.29 ms` (`n=40`, min `16.24`) / `18.76 ms` (`ext n=20`). |
| **F4 (Beat `m17` quality + speed)** | **PARTIAL** | Passed on `Opt_u18_Exact` (`n=40`: `29/40`, `CI95 < 0`) and `Opt_T9_Exact` (`40/40`, `CI95 < 0`). Missed on `Opt_u19_Exact` (`n=40`: `26/40`, `CI95` hi `+0.020 ms`) and `ext n=20` `HighCov` (`10–11/20`, `CI95` crosses `0`). |

- **Abandoned intermediate kernels (not in benchmark):** `OPT-4b` (`128`-thr, dual `s_wt`, `CARVEOUT=100`, `28 KB` L1) regressed `+1.47 to +3.33 ms` on `eval_cv`; `OPT-4c` (`256`-thr, `34,960 B` SMEM, `CARVEOUT=0`, `1` block/SM) regressed `+0.91 to +1.79 ms` on `eval_cv`. Replacing them with `OPT-4d` (`s_wt[2304]`, `30,352 B` SMEM, `CARVEOUT=50`, `2` blocks/SM + `64 KB` L1) fixed occupancy and yielded `-0.35 to -0.76 ms`.

---

## 6. Limitations

- Cold-start 16-frame sweeps penalize `s2_r2048` / `te2_s4` (`32` vs `64` total updates before evaluation); steady-state multi-second amortization (e.g., `4` warmup steps then `2` steps) was NOT tested in `exp_040`.
- `OPT-1` only triggers on `has_sun == false` interiors (`~1.25–1.34 ms`), explaining why `sun=T` families saved `~0.88–1.36 ms` vs `~3.0–3.8 ms` on `sun=F` families.
- GPU temperature rose from `55 °C` (`1777 MHz` idle) to `75 °C` (`1905 MHz` boost) across the 43-minute run.
- With `svgf_ms` down to `2.23 ms`, remaining frame time in `Opt_u18_Exact` (`26.94 ms`) sits in **`nrc_eval_ms` (`11.86 ms`, `44.0%`)**, **`restir_ms` (`5.10 ms`, `18.9%`)**, and **`nrc_train_ms` (`4.98 ms`, `18.5%`)** — reaching `<= 20 ms` `HighCov` requires cutting `eval` (hash-lookup bandwidth / bounce-2/3 ray budget) and `train` (warmup+amortize or smaller step overhead), not denoiser work.
- External `exp_039b` suite has only `4` families (`n = 20`), so findings remain `OBSERVED`.
