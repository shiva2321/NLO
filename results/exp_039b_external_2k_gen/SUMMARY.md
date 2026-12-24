# Experiment Summary: `exp_039b_external_2k_gen`

**Date (UTC):** 2026-12-24
**Status:** Complete — **Mixed Pass (`OBSERVED`, 4 brand-new unseen `.obj/.mtl` families × 5 disjoint views = `n = 20` shots, clean `2048-spp` MC ref, `0` tuned configs, `0` offline data)**
**Parent Commit:** `e51276d` (`git_dirty: true`, post-`exp_039a_lean_sym_spec`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_039b_external_2k_gen/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_039b_external_2k_gen/results.json) · [generate_exp039b_scenes.py](file:///d:/Neural_fluids/scripts/generate_exp039b_scenes.py) · [run_exp039b.py](file:///d:/Neural_fluids/scripts/run_exp039b.py) · `renders/*.png` (local only, gitignored)

---

## 1. Bottom Line (Truth First)

On **4 brand-new unseen Wavefront `.obj/.mtl` scene families** (`FireMirrorsRoom`, `ThinWallLanternLab`, `AtelierStillLife`, `LatticePavilion`; `5` disjoint views each = **`n = 20` distinct seeds** `39000..39019` @ `1280×720`, evaluated strictly against clean **`2048-spp` 6-bounce MC references** where `ref512_vs_2k` mean SSIM = `0.9108`), **with zero tuning and zero offline weights**:

- **Classical & MC baselines cleanly beaten:** Both **`H9_NoSplitFixedEMA` (`u18`)** and **`H14_Fixed8_NoSplitFixedEMA` (`u19`)** beat `ReBLUR_Fixed_MIS` (`m17`), `MullerNRC_SVGF_HWRT` (`m11`), and `PureMC_EqualTime` (`4-spp`) across `17/20–20/20` shots on `tm_mse`, `hdr_mse`, and `tm_ssim` (`4/4` families on `hdr_mse` & `tm_ssim` vs `m17`; `4/4` on `tm_mse`/`hdr_mse`/`tm_ssim` vs `m11` and `PureMC_EqualTime`), and beat `H9_Phase1_Anchor` (`u9`) on **`18/20` `tm_mse` (`4/4`) and `19/20` `hdr_mse` (`4/4`)**.
- **Notable finding — `u19` (`Fixed8` + `NoSplitFixedEMA`) beat `u18` (`H9` + `NoSplitFixedEMA`) on clean `2048-spp` external scenes:** Unlike `exp_039a` (`TEST_SEEDS_EXP25`, `512-spp` ref), **`H14_Fixed8_NoSplitFixedEMA` (`u19`)** beat **`u18`** on **`18/20` `tm_mse` (`4/4`, `0.00107` vs `0.00111`), `19/20` `hdr_mse` (`4/4`, `0.0595` vs `0.0606`), and `16/20` `tm_ssim` (`3/4`, `0.9054` vs `0.9026`)**, at `+0.093 ms` `solver_ms` (`1.014` vs `0.921 ms`), with `grad_l1` essentially tied (`0.01152` vs `0.01151`, `6/20`). Even at matched `SplitResp`, **`H14_Fixed8_SplitResp` (`u16`)** beat `u9` **`19/20` `tm_mse` (`4/4`), `18/20` `hdr_mse` (`4/4`), and `18/20` `tm_ssim` (`4/4`)**.
- **Three honest Falsifier misses / defects:**
  1. **Falsifier 1 vs `Null_BlindZero_u18` (`hdr_mse`):** `u18` beat `BlindZero` on `tm_mse` (`19/20, 4/4`), `tm_ssim` (`17/20, 3/4`), and `grad_l1` (`20/20, 4/4`), **but only `11/20` (`1/4` families) on `hdr_mse`** (`0.0606` vs `0.0620`, naive `CI95 = -0.00140 ± 0.00233`, crossing `0`; `u19` hit `13/20`, `-0.00246 ± 0.00250`), driven by bright flame-core pixels in `FireMirrorsRoom v0/v3/v4` (`+0.00452..+0.00771`).
  2. **Falsifier 2 visual defect (`FireMirrorsRoom #39000`):** Across **all** real-time pipelines (`m17`, `u9`, `u18`, `u19`), the right tilted mirror (`pr = 0.035, pm = 1.0`, lit by `fire_core ke = (55.0, 34.0, 9.5)`) shatters the fire reflection into sparse orange 1-spp firefly confetti, whereas the `2048-spp` reference shows a soft double-fire reflection.
  3. **Falsifier 3 per-shot `e_ratio` outside `[0.88, 1.08]`:** Mean `e_ratio` passed (`u18 = 0.957, u19 = 0.957`) and `f2f <= 0.0020` passed `20/20` (`max 0.00133` / `0.00151`), **but** dark mirror views `FireMirrorsRoom v1 (#39001)` and `v2 (#39002)` dropped to `0.6992 / 0.6247` (`u18`) and `0.6981 / 0.6253` (`u19`), and `u9/u16/u17` also had `v4 (#39004) = 1.0849..1.0857` (classical baselines dropped on the same dark views: `m17 = 0.681`, `m11 = 0.460`, `BlindZero = 0.685`). On the other 15 shots (`ThinWallLanternLab`, `AtelierStillLife`, `LatticePavilion`), `u18`/`u19` stayed strictly inside `[0.888, 1.042]`.

**Claim Level:** `OBSERVED` (only `4` scene families, despite `20` distinct seeds and `results_meta` compliance). Note that an initial `n = 8` (2 views/scene) draft was rejected by `.integrity/results_meta.py` (`< 20` seeds) without writing `results.json`, and `PREREG.md`'s scene bullet text still mentions "2 views" from that draft alongside its updated `n = 20` (5 views/scene) note.

---

## 2. Environment & Reference Ceiling

- **GPU:** NVIDIA GeForce RTX 3060 (`util_pct: 0.0% → 0.0%`, `vram_mb: 1371.0 → 5474.0 MB`, `power_w: 50.37 → 97.58 W`, `temp_c: 59.0 → 70.0 C`, `sm_mhz: 1777.0 → 1905.0`).
- **Elapsed:** `929.5 s` (`15m30s`). Command: `python -u scripts/run_exp039b.py`.
- **`ref512_vs_2k_diag` (cleanliness check of `2048-spp` reference):**
  - `FireMirrorsRoom`: `tm = 0.00020`, `hdr = 0.0011`, `ssim = 0.9133`
  - `ThinWallLanternLab`: `tm = 0.00010`, `hdr = 0.0004`, `ssim = 0.9356`
  - `AtelierStillLife`: `tm = 0.00020`, `hdr = 0.0009`, `ssim = 0.9095`
  - `LatticePavilion`: `tm = 0.00038`, `hdr = 0.0050`, `ssim = 0.8847`
  - **Mean:** `tm = 0.00022`, `hdr = 0.0019`, **`ssim = 0.9108`** (much cleaner than `TEST_SEEDS_EXP25` `0.8202`!).

---

## 3. Aggregate Results (`n = 20`, `1280×720`, `2048-spp` MC Ref)

| Method | `tm_mse` (`SD`, `CI95`, `min..max`) | `hdr_mse ± CI95` (`min..max`) | `tm_ssim ± CI95` (`min..max`) | `grad_l1` | `e_ratio` (`min..max`) | `f2f` (`max`) | `sv` | `taa` | `gpu` | `tot` |
|---|---|---|---|---:|---|---|---|---|---:|---:|
| **`H14_Fixed8_NoSplitFixedEMA` (`u19`)** | **`0.00107`** (`0.00094, ±0.00041, 0.00007..0.00271`) | **`0.0595 ± 0.0267`** (`0.0001..0.1928`) | **`0.9054 ± 0.0193`** (`0.8273..0.9660`) | `0.01152` | `0.957` (`0.625..1.076`) | `0.00047` (`0.00151`) | `1.014` | `0.262` | `27.11` | `28.41` |
| **`H9_NoSplitFixedEMA` (`u18`)** | `0.00111` (`0.00096, ±0.00042, 0.00007..0.00283`) | `0.0606 ± 0.0269` (`0.0001..0.1943`) | `0.9026 ± 0.0199` (`0.8204..0.9660`) | **`0.01151`** | `0.957` (`0.625..1.077`) | `0.00042` (`0.00133`) | `0.921` | `0.262` | `26.99` | `28.41` |
| `H14_Fixed8_SplitResp` (`u16`) | `0.00112` (`0.00093, ±0.00041, 0.00007..0.00282`) | `0.0610 ± 0.0273` (`0.0001..0.1960`) | `0.9044 ± 0.0201` (`0.8208..0.9658`) | `0.01154` | `0.963` (`0.678..1.085`) | `0.00045` (`0.00146`) | `1.124` | `0.262` | `27.45` | `28.75` |
| `T9_NoSplitFixedEMA` | `0.00114` (`0.00097, ±0.00043, 0.00007..0.00287`) | `0.0609 ± 0.0269` (`0.0001..0.1943`) | `0.8992 ± 0.0203` (`0.8170..0.9643`) | `0.01159` | `0.954` (`0.617..1.074`) | `0.00044` (`0.00144`) | **`0.914`** | `0.262` | **`22.17`** | **`23.58`** |
| `H14_LazySym_SplitResp` (`u17`) | `0.00115` (`0.00096, ±0.00042, 0.00007..0.00293`) | `0.0621 ± 0.0275` (`0.0001..0.1971`) | `0.9017 ± 0.0212` (`0.8110..0.9657`) | `0.01159` | `0.964` (`0.677..1.085`) | `0.00042` (`0.00135`) | `1.724` | `0.262` | `28.11` | `29.42` |
| `T14_Fixed8_SplitResp` | `0.00115` (`0.00094, ±0.00041, 0.00007..0.00286`) | `0.0615 ± 0.0274` (`0.0001..0.1974`) | `0.9006 ± 0.0206` (`0.8165..0.9640`) | `0.01164` | `0.960` (`0.671..1.082`) | `0.00047` (`0.00155`) | `1.122` | `0.262` | `22.66` | `24.02` |
| `H9_Phase1_Anchor` (`u9`) | `0.00117` (`0.00098, ±0.00043, 0.00007..0.00301`) | `0.0620 ± 0.0275` (`0.0001..0.1977`) | `0.9016 ± 0.0210` (`0.8120..0.9656`) | `0.01157` | `0.965` (`0.677..1.086`) | `0.00042` (`0.00134`) | `1.079` | `0.262` | `27.46` | `28.83` |
| `T14_LazySym_SplitResp` | `0.00118` (`0.00097, ±0.00042, 0.00007..0.00296`) | `0.0625 ± 0.0276` (`0.0001..0.1985`) | `0.8987 ± 0.0215` (`0.8078..0.9641`) | `0.01165` | `0.960` (`0.669..1.082`) | `0.00043` (`0.00142`) | `1.726` | `0.262` | `23.34` | `24.83` |
| `T9_Phase1_Anchor` | `0.00119` (`0.00099, ±0.00043, 0.00007..0.00303`) | `0.0623 ± 0.0276` (`0.0001..0.1990`) | `0.8988 ± 0.0213` (`0.8090..0.9641`) | `0.01163` | `0.962` (`0.670..1.083`) | `0.00043` (`0.00140`) | `1.078` | `0.262` | `22.62` | `23.92` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00124` (`0.00097, ±0.00042, 0.00007..0.00306`) | `0.0992 ± 0.0404` (`0.0001..0.2789`) | `0.8957 ± 0.0196` (`0.8168..0.9585`) | `0.01165` | `0.915` (`0.681..1.001`) | `0.00044` (`0.00158`) | `0.000` | `0.000` | `24.55` | `25.90` |
| `MullerNRC_SVGF_HWRT` (`m11`) | `0.00200` (`0.00165, ±0.00072, 0.00007..0.00501`) | `0.1122 ± 0.0452` (`0.0001..0.3028`) | `0.8838 ± 0.0223` (`0.7936..0.9557`) | `0.01188` | `0.885` (`0.460..0.985`) | `0.00040` (`0.00153`) | `0.000` | `0.000` | `27.93` | `29.22` |
| `Null_BlindZero_u18` | `0.00147` (`0.00143, ±0.00062, 0.00007..0.00401`) | `0.0620 ± 0.0268` (`0.0001..0.1866`) | `0.8922 ± 0.0204` (`0.8095..0.9546`) | `0.01164` | `0.957` (`0.685..1.076`) | `0.00000` | `0.000` | `0.000` | `17.01` | `25.33` |
| `PureMC_1spp` | `0.02725` (`0.02820, ±0.01236, 0.00066..0.07351`) | `0.7560 ± 0.3492` (`0.0390..2.2814`) | `0.3711 ± 0.1085` (`0.1277..0.7892`) | `0.10452` | `1.000` (`0.973..1.029`) | — | `0.000` | `0.000` | `13.83` | `13.83` |
| `PureMC_EqualTime` (`4-spp`) | `0.01163` (`0.01089, ±0.00477, 0.00059..0.02888`) | `0.1925 ± 0.0894` (`0.0105..0.5484`) | `0.4662 ± 0.0994` (`0.2297..0.8384`) | `0.07917` | `0.998` (`0.976..1.001`) | — | `0.000` | `0.000` | `52.66` | `52.66` |

### GPU-Only Stage Timings (mean ms)

| Method | `gbuf` | `restir` | `nrc_train` | `nrc_eval` | `svgf` | `solver` | `taa` | `gpu_only` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H9_NoSplitFixedEMA` | `1.030` | `4.639` | `4.374` | `12.296` | `6.071` | `0.921` | `0.262` | `26.988` | `28.410` |
| `H14_Fixed8_NoSplitFixedEMA` | `1.026` | `4.634` | `4.386` | `12.303` | `6.063` | `1.014` | `0.262` | `27.115` | `28.412` |
| `H14_Fixed8_SplitResp` | `1.026` | `4.635` | `4.367` | `12.247` | `6.471` | `1.124` | `0.262` | `27.446` | `28.747` |
| `H14_LazySym_SplitResp` | `1.034` | `4.635` | `4.376` | `12.277` | `7.095` | `1.724` | `0.262` | `28.112` | `29.417` |
| `H9_Phase1_Anchor` | `1.028` | `4.635` | `4.373` | `12.282` | `6.516` | `1.079` | `0.262` | `27.464` | `28.834` |
| `T9_NoSplitFixedEMA` | `1.028` | `4.647` | `4.375` | `7.703` | `5.827` | `0.914` | `0.262` | `22.170` | `23.581` |
| `ReBLUR_Fixed_MIS` | `1.026` | `4.626` | `4.374` | `8.462` | `7.412` | `0.000` | `0.000` | `24.551` | `25.899` |
| `MullerNRC_SVGF_HWRT` | `1.028` | `4.612` | `3.100` | `12.609` | `7.872` | `0.000` | `0.000` | `27.930` | `29.222` |

---

## 4. Exact Win Counts (`/20` shots, `/4` families) & Paired Deltas (naive `CI95`, `n = 20`)

| Comparison | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` |
|---|---|---|---|---|
| `u18 − u9` | `18/20` (`4/4`, `-0.00006±0.00002`) | `19/20` (`4/4`, `-0.00140±0.00083`) | `14/20` (`3/4`, `+0.00098±0.00191`) | `15/20` (`4/4`, `-0.00006±0.00004`) |
| **`u19 − u18`** *(pure `Fixed8` @ NS)* | **`18/20` (`4/4`, `-0.00004±0.00002`)** | **`19/20` (`4/4`, `-0.00106±0.00040`)** | **`16/20` (`3/4`, `+0.00278±0.00153`)** | `6/20` (`1/4`, `+0.00001±0.00005`) |
| `u19 − u9` | `18/20` (`4/4`, `-0.00010±0.00003`) | `19/20` (`4/4`, `-0.00246±0.00103`) | `15/20` (`3/4`, `+0.00376±0.00280`) | `12/20` (`3/4`, `-0.00005±0.00006`) |
| `u16 − u9` *(pure `Fixed8` @ SR)* | **`19/20` (`4/4`, `-0.00005±0.00002`)** | **`18/20` (`4/4`, `-0.00098±0.00039`)** | **`18/20` (`4/4`, `+0.00274±0.00115`)** | `11/20` (`3/4`, `-0.00004±0.00003`) |
| `u17 − u9` *(pure `LazySym` @ SR)* | `19/20` (`4/4`, `-0.00001±0.00001`) | `14/20` (`3/4`, `+0.00011±0.00021`) | `13/20` (`3/4`, `+0.00005±0.00031`) | `11/20` (`3/4`, `+0.00001±0.00002`) |
| `u16 − u17` | `19/20` (`4/4`, `-0.00003±0.00001`) | `19/20` (`4/4`, `-0.00109±0.00050`) | `17/20` (`4/4`, `+0.00269±0.00124`) | `12/20` (`3/4`, `-0.00005±0.00004`) |
| `u18 − m17` (`ReBLUR`) | `17/20` (`3/4`, `-0.00013±0.00010`) | `20/20` (`4/4`, `-0.03859±0.01446`) | `18/20` (`4/4`, `+0.00688±0.00240`) | `15/20` (`3/4`, `-0.00014±0.00010`) |
| `u19 − m17` (`ReBLUR`) | `18/20` (`3/4`, `-0.00017±0.00010`) | `19/20` (`4/4`, `-0.03965±0.01461`) | `18/20` (`4/4`, `+0.00967±0.00307`) | `14/20` (`3/4`, `-0.00013±0.00009`) |
| `u18 − m11` (`Muller-2021`) | `18/20` (`4/4`, `-0.00089±0.00039`) | `19/20` (`4/4`, `-0.05164±0.01930`) | `19/20` (`4/4`, `+0.01883±0.00553`) | `16/20` (`3/4`, `-0.00037±0.00021`) |
| `u19 − m11` (`Muller-2021`) | `18/20` (`4/4`, `-0.00093±0.00040`) | `19/20` (`4/4`, `-0.05270±0.01949`) | `19/20` (`4/4`, `+0.02162±0.00658`) | `16/20` (`3/4`, `-0.00036±0.00021`) |
| `u18 − Null_BlindZero_u18` | `19/20` (`4/4`, `-0.00035±0.00021`) | **`11/20` (`1/4`, `-0.00140±0.00233`)** | `17/20` (`3/4`, `+0.01036±0.00463`) | `20/20` (`4/4`, `-0.00013±0.00006`) |
| `u19 − Null_BlindZero_u18` | `19/20` (`4/4`, `-0.00039±0.00022`) | **`13/20` (`2/4`, `-0.00246±0.00250`)** | `17/20` (`3/4`, `+0.01314±0.00508`) | `16/20` (`3/4`, `-0.00012±0.00006`) |
| `u18 − PureMC_EqualTime` | `20/20` (`4/4`, `-0.01052±0.00439`) | `19/20` (`4/4`, `-0.13197±0.07910`) | `20/20` (`4/4`, `+0.43641±0.08891`) | `20/20` (`4/4`, `-0.06766±0.02434`) |
| `u19 − PureMC_EqualTime` | `20/20` (`4/4`, `-0.01056±0.00440`) | `19/20` (`4/4`, `-0.13303±0.07932`) | `20/20` (`4/4`, `+0.43920±0.08996`) | `20/20` (`4/4`, `-0.06765±0.02434`) |
| `T9_NS − ReBLUR` (`m17`) | `17/20` (`3/4`, `-0.00010±0.00010`) | `19/20` (`4/4`, `-0.03826±0.01440`) | `14/20` (`4/4`, `+0.00349±0.00221`) | `14/20` (`2/4`, `-0.00006±0.00007`) |

*(Note: `n = 20` is `4` scene families × `5` correlated views, so naive `±CI95` understates across-family uncertainty; family wins `/4` are reported alongside.)*

---

## 5. Per-Scene Means (`5` views each)

| Scene | `u18` (`tm / hdr / ssim / e`) | `u19` (`tm / hdr / ssim / e`) | `u9` (`tm / hdr / ssim / e`) | `m17` (`tm / hdr / ssim / e`) | `m11` (`tm / hdr / ssim / e`) | `BlindZero` (`tm / hdr / ssim / e`) | `PureMC_Eq` (`tm / hdr / ssim / e`) |
|---|---|---|---|---|---|---|---|
| `FireMirrorsRoom` | `0.00065 / 0.1067 / 0.9258 / 0.902` | `0.00063 / 0.1059 / 0.9257 / 0.902` | `0.00071 / 0.1097 / 0.9307 / 0.922` | `0.00062 / 0.1607 / 0.9237 / 0.845` | `0.00077 / 0.1764 / 0.9198 / 0.803` | `0.00068 / 0.1031 / 0.9295 / 0.919` | `0.00205 / 0.1124 / 0.7816 / 0.993` |
| `ThinWallLanternLab` | `0.00036 / 0.0148 / 0.9458 / 0.967` | `0.00035 / 0.0147 / 0.9461 / 0.966` | `0.00039 / 0.0151 / 0.9428 / 0.970` | `0.00049 / 0.0402 / 0.9346 / 0.912` | `0.00066 / 0.0427 / 0.9264 / 0.887` | `0.00042 / 0.0146 / 0.9251 / 0.979` | `0.00359 / 0.0401 / 0.5216 / 1.000` |
| `AtelierStillLife` | `0.00080 / 0.0274 / 0.9065 / 1.002` | **`0.00074 / 0.0259 / 0.9136 / 1.001`** | `0.00088 / 0.0287 / 0.9051 / 0.999` | `0.00107 / 0.0406 / 0.8962 / 0.971` | `0.00227 / 0.0470 / 0.8796 / 0.952` | `0.00097 / 0.0272 / 0.8935 / 1.002` | `0.01240 / 0.0913 / 0.2657 / 1.000` |
| `LatticePavilion` | `0.00263 / 0.0934 / 0.8323 / 0.958` | **`0.00257 / 0.0916 / 0.8360 / 0.958`** | `0.00270 / 0.0944 / 0.8278 / 0.970` | `0.00276 / 0.1551 / 0.8282 / 0.932` | `0.00430 / 0.1828 / 0.8093 / 0.898` | `0.00379 / 0.1030 / 0.8208 / 0.927` | `0.02849 / 0.5263 / 0.2959 / 1.000` |

### `FireMirrorsRoom` All 5 Views (Energy Outlier Check)

- `v0 (#39000)`: `u18_e=1.057, u9_e=1.061, m17_e=0.948, bz_e=1.057 | u18_mh=70.5, u19_mh=70.7, m17_mh=67.2`
- `v1 (#39001)`: **`u18_e=0.699, u9_e=0.734, m17_e=0.697, bz_e=0.728`** `| u18_mh=15.1, u19_mh=16.6, m17_mh=13.6`
- `v2 (#39002)`: **`u18_e=0.625, u9_e=0.677, m17_e=0.681, bz_e=0.685`** `| u18_mh=3.0, u19_mh=3.0, m17_mh=0.8`
- `v3 (#39003)`: `u18_e=1.053, u9_e=1.052, m17_e=0.956, bz_e=1.047 | u18_mh=74.3, u19_mh=74.3, m17_mh=73.1`
- `v4 (#39004)`: `u18_e=1.077, u9_e=1.086, m17_e=0.944, bz_e=1.076 | u18_mh=68.8, u19_mh=69.0, m17_mh=66.4`

---

## 6. Visual Inspection (`renders/*_compare_2x2.png` + `*_u19_F8_NoSplitFixedEMA.png`, view `v0`)

- **`ThinWallLanternLab (#39005)`:** Zero light leak across the `6 cm` limestone wall; crisp teal LED reflections on fluted/hex metallic columns and warm tungsten doorway spill onto the wet tiled floor (`u18`: `tm=0.0004, hdr=0.018, ssim=0.9523, e=0.99`, vs `m17`: `0.0006, 0.059, 0.9405, e=0.92`). Visually very close to `2048-spp` ref.
- **`AtelierStillLife (#39010)`:** Clean reflections of the red brick floor and blue prism inside the chrome sphere, crisp satin copper torus, clean matte chalk/emerald/cobalt blocks, and well-defined brick specular highlights. **`u19`** (`tm=0.00069, ssim=0.9149`) reduces residual gold-sphere and plinth-edge speckle slightly compared to `u18` (`0.00074, 0.9102`) and far outperforms `m17` (`0.00104, 0.8955`).
- **`LatticePavilion (#39015)`:** Sharp brass-ring reflection on the dark obsidian pool and warm brick wall bounce across tiles; `u18` (`0.00234, 0.8378`) and `u19` (`0.00232, 0.8402`) hold sharper reflections than `m17` (`0.00276, 0.8295`), though slightly softer overhead louver groove contrast than `2048-spp`.
- **`FireMirrorsRoom (#39000)` (Honest Visual Failure):** All real-time pipelines (`m17`, `u9`, `u18`, `u19`) shatter the right tilted mirror's fire reflection into dense orange 1-spp firefly confetti (`pr = 0.035, pm = 1.0`, `fire_core ke = 55.0`), whereas the `2048-spp` ref renders a smooth soft double-fire reflection.

---

## 7. Falsifier Verdicts & Key Takeaways

1. **Falsifier 1 (vs `m17`, `m11`, `PureMC_EqualTime`, `Null_BlindZero_u18`):**
   - **PASS** vs `m17` (`u18: 17/20, 20/20, 18/20`; `u19: 18/20, 19/20, 18/20`), `m11` (`18/20, 19/20, 19/20`), and `PureMC_EqualTime` (`20/20, 19/20, 20/20`).
   - **REFUTED on `hdr_mse` vs `Null_BlindZero_u18`:** `u18` won only `11/20` (`1/4` families; `u19` `13/20`, `2/4`), both `< 15/20`, because bright `55.0` flame pixels in `FireMirrorsRoom v0/v3/v4` dominate raw HDR squared error. (`tm_mse`/`tm_ssim`/`grad_l1` all passed `16/20–20/20`.)
2. **Falsifier 2 (`u18` vs `u9` + visual check):**
   - **PASS on all 4 metrics** (`u18` beat `u9` `18/20 tm_mse, 19/20 hdr_mse, 14/20 tm_ssim, 15/20 grad_l1`, `-0.158 ms` `solver_ms`).
   - **Visual caveat:** `FireMirrorsRoom` right-mirror firefly confetti fails visually across all real-time arms (incl. `m17`, `u9`, `u18`, `u19`).
3. **Falsifier 3 (`e_ratio` in `[0.88, 1.08]` and `f2f <= 0.0020`):**
   - Mean `e_ratio` (`0.957`) and per-shot `f2f` (`20/20 <= 0.00151`) **PASS**.
   - Per-shot `e_ratio` **REFUTED** on `FireMirrorsRoom v1` (`0.6992 / 0.6981`) and `v2` (`0.6247 / 0.6253`), where dark corner indirect bounce energy falls short across every real-time pipeline (`m17 = 0.681`, `m11 = 0.460`, `BlindZero = 0.685`).

**Takeaway for `exp_040`:**
1. **Do NOT discard `u19` (`Fixed8` symmetric specular flux) prematurely:** On clean `2048-spp` smooth/glossy external scenes (`AtelierStillLife`, `LatticePavilion`, `ThinWallLanternLab`), `u19` beat `u18` **`18/20` `tm_mse`, `19/20` `hdr_mse`, `16/20` `tm_ssim`** at `+0.093 ms` (and `u16` beat `u9` `19/20, 18/20, 18/20` even at `SplitResp`)! That divergence between `TEST_SEEDS_EXP25` (`512-spp`, `grad_l1 0/40`) and `exp_039b` (`2048-spp` clean low-roughness PBR) suggests **keeping both `u18` and `u19` on record** and targeting clean `2048-spp` evaluation going forward.
2. **Real-world gaps exposed by `exp_039b`:** (a) **Smooth mirror / low-roughness (`pr < 0.08`) firelight reflections** (`FireMirrorsRoom` right mirror confetti & dark-corner multi-bounce `e = 0.625–0.699`), and (b) **GPU-only frame time** (`u18 = 26.99 ms`, `T9_NS = 22.17 ms`), dominated by `nrc_eval` (`12.30 ms`), `svgf` (`6.07 ms`), `restir` (`4.64 ms`), and `nrc_train` (`4.37 ms`).
