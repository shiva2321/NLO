# Experiment Summary: `exp_037_nedo_flux_solver`

**Date (UTC):** 2026-12-23
**Status:** Complete — **Mixed / Overall Falsifier 1 REFUTED** (strong specular/HDR and online-learning signal, clear diffuse under-diffusion regression and speed miss)
**Parent Commit:** `fc51c57f3a93fcb29aac17731e4e02261bcad227` (tag `phase1-exp035c-complete`, `git_dirty: true`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_037_nedo_flux_solver/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_037_nedo_flux_solver/results.json) · [paired_analysis.json](file:///d:/Neural_fluids/results/exp_037_nedo_flux_solver/paired_analysis.json) · [tuning_log.json](file:///d:/Neural_fluids/results/exp_037_nedo_flux_solver/tuning_log.json) · `renders/*_compare_2x2.png` (local only, gitignored)

---

## 1. Bottom Line (Truth First)

**`exp_037_nedo_flux_solver` fails its primary pre-registered bar (`Falsifier 1`: REFUTED) on both quality (`tm_ssim`, `grad_l1`, `e_ratio`, `f2f`) and speed (`+4.44 ms` solver / `+4.06 ms` GPU-only vs `<= +0.5 ms`), AND reveals a clean, actionable split between diffuse and specular physics:**

- **Where symmetric online NeDO flux failed:** On `TEST_SEEDS_EXP25` (`n = 40 @ 1280×720`, `512-spp` MC ref), `H10_NeDO_Flux_Online` (`cfg5_f8_sh8_t4_lr3e2_e05`, `1,283` params, `cap_fixed8`, `node_mode=2`, zero offline data) **lost to `H9_Phase1_Anchor`** on `tm_ssim` (`0.6975` vs `0.7198`, `-0.022360`, `12/40`), `grad_l1` (`0.02803` vs `0.02640`, `+0.001638`, `0/40`), `e_ratio` (`0.939` vs `0.947`, `< 0.94` bar), `f2f` (`0.00148` vs `0.00100`, `> 0.0012` bar), and `gpu_only_ms` median (`32.94` vs `29.06 ms`, paired `+4.059 ms`, `0/40`; `solver_ms` median `5.535` vs `1.092 ms`, paired `+4.439 ms`). `T10` similarly lost to `T9` (`tm_ssim -0.036953`, `grad_l1 +0.002274`, `solver_ms +4.454 ms`).
- **Where symmetric online NeDO flux succeeded:**
  1. **Lower HDR error than every method tested (`9/10` families vs `H9`, `10/10` vs `ReBLUR` and `NBSRF5`):** `H10` cut `hdr_mse` by **`-11.73%`** vs `H9` (`0.1585` vs `0.1796`, paired `-0.021072 CI95[-0.054272, -0.001752]`, `32/40, 9/10, u3=11/12, cat=4/4`), **`-11.37%`** on clean `2048-spp` (`0.1536` vs `0.1733`), **`-54.3%`** vs `ReBLUR_Fixed_MIS` (`0.3473`, `40/40`), and **`-56.6%`** vs `NBSRF5_NoShadowHead_HWRT` (`0.3656`, `40/40`).
  2. **Online NeDO optimization genuinely improved over `FrozenInit` (`H11`/`T11`):**
     - `H10` vs `H11`: **`tm_mse -0.000031 CI95[-0.000051, -0.000013] (37/40, 9/10, u3=12/12, cat=4/4)`**, **`grad_l1 -0.000171 CI95[-0.000247, -0.000098] (39/40, 10/10)`**, while `tm_ssim +0.000688` CI95 crossed zero (`[-0.001113, +0.002303]`, `30/40`).
     - `T10` vs `T11`: **All 4 quality metrics excluded zero** (`tm_mse -0.000052 [34/40]`, `hdr_mse -0.000520 [32/40]`, `tm_ssim +0.002279 [31/40]`, `grad_l1 -0.000262 [36/40]`).
  3. **Beat `H9` on all 3 metrics on specular/wet-metal families and on dynamic `SkinnedArena 24f`:** `BunnyTeapotGallery` (`tm_mse -20.3%, hdr_mse -14.4%, tm_ssim +0.0018`), `CyberHallPBR` (`tm_mse -8.4%, hdr_mse -15.3%, tm_ssim +0.0021`), `SkinnedArena` static (`tm_mse -16.1%, hdr_mse -9.1%, tm_ssim +0.0056`), and **`SkinnedArena 24f` dynamic (`tm_mse 0.000826` vs `H9 0.000946`, `-12.6%`; `tm_ssim 0.9067` vs `0.9030`)**.
- **Root cause (consistent across metrics and all 7 renders):** Validation selected `cap_fixed8` (`c_pq <= 1/8 = 0.125`, and `k=2` scaled `0.5x`), leaving high self-weight on diffuse surfaces and **under-diffusing 1-spp diffuse residuals** (severe salt-and-pepper grain on `CrytekSponza`, `BotanicalAtrium`, `CathedralVault`, `TexturedVilla`). On glossy/specular lobes, however, conservative symmetric flux **eliminated `H9`'s asymmetric row-normalized highlight smearing**, producing crisper neon/metal reflections and lower `hdr_mse`.

---

## 2. Environment & Validation Tuning (`VAL_SEEDS_EXP25`, `n = 21`, `256-spp` Ref)

- **GPU Environment (`run_exp037.py`):** NVIDIA GeForce RTX 3060, idle (`util_pct: 0.0% → 1.0%`, `vram_mb: 2081.0 → 5577.0`, `power_w: 51.73 → 52.41 W`, `temp_c: 60.0 → 66.0 C`, `sm_mhz: 1777.0`). Elapsed: `1551.37 s` (`25m51s`).
- **Command:** `python -u scripts/run_exp037.py` (tuning: `python -u scripts/tune_exp037.py`).
- **Tuning summary (`8` configs tried, disjoint seeds `32000..32020`, legacy 7 families only):**
  - `Phase1_Anchor_u9`: `tm_mse=0.003262`, `hdr_mse=0.1970`, `tm_ssim=0.67696`, `grad_l1=0.02858`, `e_ratio=0.936`, `solver_ms_med=1.115`, `gpu_only_ms_med=28.35`.
  - All 8 NeDO configs improved `tm_mse` (`0.003168–0.003200`) and `hdr_mse` (`0.1734–0.1744`), regressed `tm_ssim` (`0.66612–0.66663`), `grad_l1` (`0.02979–0.02997`), `e_ratio` (`0.925–0.927`), and missed `solver_ms <= Phase1 + 0.5 ms` (`5.611–17.214 ms`, `0/8` cleared the speed gate).
  - Selected fastest config per PREREG tie-break: **`cfg5_f8_sh8_t4_lr3e2_e05`** (`node_mode=2 [shared_h8, 1,283 params]`, `cap_mode=0 [cap_fixed8]`, `n_tiles=4`, `lr=0.03`, `eps=0.05`, `tm_mse=0.003182`, `hdr_mse=0.1734`, `tm_ssim=0.66663`, `grad_l1=0.02991`, `e_ratio=0.926`, `solver_ms_med=5.611`, `gpu_only_ms_med=32.67`).

---

## 3. Frozen Test Results (`TEST_SEEDS_EXP25`, `n = 40 @ 1280×720`, `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `max_hdr` | `sv_med` | `gpu_med` | `tot_med` | `u3_tm` | `u3_ssim` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H10_NeDO_Flux_Online` | `0.00276 ± 0.00070` | **`0.1585`** | `0.6975` | `0.02803` | `0.939` | `0.00148` | `34.6` | `5.535` | `32.94` | `34.25` | `0.00272` | `0.6382` |
| `H11_Null_NeDO_FrozenInit` | `0.00279 ± 0.00070` | `0.1587` | `0.6968` | `0.02821` | `0.938` | `0.00162` | `35.3` | `1.946` | `29.95` | `31.27` | `0.00274` | `0.6401` |
| `H12_Ablation_GeoEMA_Only` | `0.00277 ± 0.00070` | `0.1586` | `0.6973` | `0.02804` | `0.939` | `0.00160` | `34.6` | `5.540` | `32.80` | `34.18` | `0.00272` | `0.6378` |
| `H9_Phase1_Anchor` | `0.00276 ± 0.00077` | `0.1796` | **`0.7198`** | **`0.02640`** | **`0.947`** | `0.00100` | `31.3` | **`1.092`** | `29.06` | `30.35` | **`0.00254`** | **`0.6748`** |
| `T10_NeDO_Flux_Online` | `0.00299 ± 0.00073` | `0.1616` | `0.6778` | `0.02878` | `0.933` | `0.00187` | `34.6` | `5.560` | `29.33` | `30.70` | `0.00296` | `0.6154` |
| `T11_Null_NeDO_FrozenInit` | `0.00304 ± 0.00074` | `0.1621` | `0.6756` | `0.02904` | `0.932` | `0.00191` | `35.6` | `1.923` | `25.29` | `26.59` | `0.00303` | `0.6145` |
| `T9_Phase1_Anchor` | `0.00281 ± 0.00078` | `0.1802` | `0.7148` | `0.02651` | `0.941` | `0.00103` | `31.5` | `1.090` | `25.17` | `26.45` | `0.00262` | `0.6683` |
| `ReBLUR_Fixed_MIS` | `0.00339 ± 0.00113` | `0.3473` | `0.6951` | `0.02674` | `0.884` | `0.00100` | `32.3` | `0.000` | `28.05` | `29.33` | `0.00313` | `0.6404` |
| `NBSRF5_NoShadowHead_HWRT` | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02681` | `0.874` | `0.00098` | `31.9` | `0.000` | `25.87` | `27.20` | `0.00342` | `0.6333` |
| `Null_BlindZero_NeDO` | `0.00409 ± 0.00075` | `0.1668` | `0.6491` | `0.02864` | `0.927` | `0.00000` | `34.6` | `0.000` | `19.14` | `30.07` | `0.00478` | `0.5837` |
| `PureMC_1spp` | `0.04998 ± 0.01143` | `2.4875` | `0.2399` | `0.13426` | `1.001` | — | `233.4` | `0.000` | `21.43` | `21.43` | `0.07282` | `0.1060` |
| `PureMC_EqualTime` | `0.02631 ± 0.00524` | `0.6143` | `0.3169` | `0.12266` | `1.000` | — | `103.3` | `0.000` | `82.30` | `82.30` | `0.03757` | `0.1782` |

### Stage Times (Median ms)

| Method | `gbuf` | `restir` | `train` | `eval` | `svgf` | `solver` | `gpu_only` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H10_NeDO_Flux_Online` | `1.02` | `5.56` | `4.64` | `12.07` | `10.71` | `5.535` | `32.94` | `34.25` |
| `H11_Null_NeDO_FrozenInit` | `1.03` | `5.54` | `4.70` | `11.94` | `7.18` | `1.946` | `29.95` | `31.27` |
| `H12_Ablation_GeoEMA_Only` | `1.01` | `5.53` | `4.63` | `12.12` | `10.76` | `5.540` | `32.80` | `34.18` |
| `H9_Phase1_Anchor` | `1.01` | `5.58` | `4.66` | `12.08` | `6.64` | `1.092` | `29.06` | `30.35` |
| `T10_NeDO_Flux_Online` | `1.01` | `5.57` | `4.68` | `8.01` | `10.56` | `5.560` | `29.33` | `30.70` |
| `T11_Null_NeDO_FrozenInit` | `1.00` | `5.52` | `4.62` | `7.86` | `6.94` | `1.923` | `25.29` | `26.59` |
| `T9_Phase1_Anchor` | `1.02` | `5.58` | `4.68` | `7.97` | `6.42` | `1.090` | `25.17` | `26.45` |

---

## 4. Paired 10-Family Cluster Bootstrap (`B = 10,000`)

*(Signs are `A − B`: negative favors `A` on `tm_mse`, `hdr_mse`, `grad_l1`, `*_ms`; positive favors `A` on `tm_ssim`.)*

- **`H10` vs `H9`:**
  - `tm_mse`: `+0.000004 CI95[-0.000261, +0.000246]` (`13/40, fam 3/10, u3 0/12, cat 0/4`)
  - **`hdr_mse`: `-0.021072 CI95[-0.054272, -0.001752]` (`32/40, fam 9/10, u3 11/12, cat 4/4`)**
  - `tm_ssim`: `-0.022360 CI95[-0.037049, -0.008859]` (`12/40, fam 3/10, u3 0/12, cat 0/4`)
  - `grad_l1`: `+0.001638 CI95[+0.001059, +0.002207]` (`0/40, fam 0/10`)
  - `solver_ms`: `+4.439205 CI95[+4.244062, +4.628742]` (`0/40`); `gpu_only_ms`: `+4.059054 CI95[+3.902160, +4.247490]` (`0/40`)
- **`H10` vs `H11` (`FrozenInit`):**
  - **`tm_mse`: `-0.000031 CI95[-0.000051, -0.000013]` (`37/40, fam 9/10, u3 12/12, cat 4/4`)**
  - `hdr_mse`: `-0.000155 CI95[-0.000411, +0.000097]` (`26/40, fam 6/10`)
  - `tm_ssim`: `+0.000688 CI95[-0.001113, +0.002303]` (`30/40, fam 8/10, u3 4/12, cat 0/4`)
  - **`grad_l1`: `-0.000171 CI95[-0.000247, -0.000098]` (`39/40, fam 10/10, u3 12/12, cat 4/4`)**
  - `solver_ms`: `+3.599923 CI95[+3.431675, +3.764800]` (`0/40`); `gpu_only_ms`: `+3.208289` (`1/40`)
- **`H10` vs `H12` (`GeoEMA_Only` — CONFOUNDED, see §7):**
  - `tm_mse`: `-0.000006 CI95[-0.000014, +0.000000]` (`25/40`); `hdr_mse`: `-0.000032 CI95[-0.000108, +0.000040]` (`18/40`); `tm_ssim`: `+0.000201 CI95[-0.000166, +0.000586]` (`20/40`); `grad_l1`: `-0.000010 CI95[-0.000044, +0.000016]` (`17/40`); `solver_ms`: `+0.010992` (`15/40`).
- **`H11` vs `H9`:**
  - `tm_mse`: `+0.000034 CI95[-0.000236, +0.000290]` (`12/40`); **`hdr_mse`: `-0.020918 CI95[-0.054128, -0.001671]` (`31/40, fam 8/10, u3 11/12, cat 4/4`)**; `tm_ssim`: `-0.023048 CI95[-0.038035, -0.009312]` (`12/40`); `grad_l1`: `+0.001809 CI95[+0.001161, +0.002442]` (`0/40`); `solver_ms`: `+0.839282` (`0/40`).
- **`T10` vs `T9`:**
  - `tm_mse`: `+0.000175 CI95[-0.000114, +0.000474]` (`12/40`); `hdr_mse`: `-0.018652 CI95[-0.051463, +0.000514]` (`29/40, fam 8/10, u3 11/12, cat 4/4`); `tm_ssim`: `-0.036953 CI95[-0.055791, -0.019652]` (`4/40`); `grad_l1`: `+0.002274 CI95[+0.001495, +0.003042]` (`0/40`); `solver_ms`: `+4.453717 CI95[+4.246748, +4.666317]` (`0/40`); `gpu_only_ms`: `+4.143307 CI95[+3.897506, +4.411692]` (`0/40`).
- **`T10` vs `T11` (`FrozenInit`):**
  - **`tm_mse`: `-0.000052 CI95[-0.000076, -0.000029]` (`34/40, fam 9/10, u3 12/12, cat 4/4`)**
  - **`hdr_mse`: `-0.000520 CI95[-0.000907, -0.000161]` (`32/40, fam 8/10, u3 12/12, cat 4/4`)**
  - **`tm_ssim`: `+0.002279 CI95[+0.000286, +0.004298]` (`31/40, fam 8/10, u3 8/12, cat 0/4`)**
  - **`grad_l1`: `-0.000262 CI95[-0.000376, -0.000149]` (`36/40, fam 10/10, u3 12/12, cat 4/4`)**
  - `solver_ms`: `+3.629763` (`0/40`); `gpu_only_ms`: `+3.749087` (`0/40`).
- **`H10` vs `ReBLUR_Fixed_MIS` (`m17`):** `tm_mse -0.000631 CI95[-0.001629, -0.000011] (31/40)`, `hdr_mse -0.188725 (40/40, 10/10)`, `tm_ssim +0.002353 CI95[-0.021943, +0.033870] (12/40)`, `grad_l1 +0.001299 (0/40)`, `gpu_only_ms +5.400 ms (0/40)`.
- **`H10` vs `NBSRF5_NoShadowHead_HWRT` (`m10`):** `tm_mse -0.000959 CI95[-0.002311, -0.000112] (34/40)`, `hdr_mse -0.207030 CI95[-0.543588, -0.030618] (40/40, 10/10)`, `tm_ssim +0.008434 CI95[-0.018442, +0.044717] (16/40)`, `grad_l1 +0.001229 (0/40)`, `gpu_only_ms +7.229 ms (0/40)`.
- **`H10` vs `Null_BlindZero_NeDO`:** ALL 4 quality metrics exclude 0 (`tm_mse -0.001332 [40/40]`, `hdr_mse -0.008294 [35/40]`, `tm_ssim +0.048341 [40/40]`, `grad_l1 -0.000609 [40/40]`).

---

## 5. Dynamic `SkinnedArena 24f` (`#34004`, `dt = 0.12`) & Clean `2048-spp` Diagnostics

### `SkinnedArena 24f` (`512-spp` Ref)
| Method | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `f2f` | `e_ratio` | `solver_ms` | `gpu_only_ms` | `total_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H10_NeDO_Flux_Online` | **`0.000826`** | **`0.01878`** | **`0.9067`** | `0.00763` | `0.00125` | `0.942` | `4.849` | `28.91` | `30.21` |
| `H11_Null_NeDO_FrozenInit` | `0.000835` | `0.01877` | `0.9060` | `0.00766` | `0.00126` | `0.941` | `1.715` | `25.26` | `26.57` |
| `H12_Ablation_GeoEMA_Only` | `0.000831` | `0.01884` | `0.9066` | `0.00762` | `0.00125` | `0.942` | `4.836` | `28.93` | `30.34` |
| `H9_Phase1_Anchor` | `0.000946` | `0.02187` | `0.9030` | `0.00716` | `0.00117` | `0.947` | `1.012` | `25.07` | `26.40` |
| `T10_NeDO_Flux_Online` | `0.000842` | `0.02014` | `0.9031` | `0.00773` | `0.00123` | `0.936` | `4.756` | `24.99` | `26.30` |
| `T9_Phase1_Anchor` | `0.000947` | `0.02240` | `0.9019` | `0.00717` | `0.00115` | `0.940` | `1.025` | `21.50` | `22.78` |
| `ReBLUR_Fixed_MIS` | `0.000968` | `0.03122` | `0.9054` | `0.00702` | `0.00108` | `0.917` | `0.000` | `22.96` | `24.25` |

### Clean `2048-spp` 10-Scene Mean (and Notable Per-Scene Splits)
- `H10`: `tm_mse=0.00241`, **`hdr_mse=0.1536`**, `tm_ssim=0.7708`, `grad_l1=0.02107`, `e_ratio=0.9439`
- `H11`: `tm_mse=0.00244`, `hdr_mse=0.1537`, `tm_ssim=0.7692`, `grad_l1=0.02130`, `e_ratio=0.9424`
- `H12`: `tm_mse=0.00242`, `hdr_mse=0.1537`, `tm_ssim=0.7702`, `grad_l1=0.02109`, `e_ratio=0.9432`
- `H9`: `tm_mse=0.00239`, `hdr_mse=0.1733`, **`tm_ssim=0.8052`**, **`grad_l1=0.01874`**, `e_ratio=0.9516`
- `T10`: `tm_mse=0.00265`, `hdr_mse=0.1563`, `tm_ssim=0.7449`, `grad_l1=0.02209`, `e_ratio=0.9378`
- `T9`: `tm_mse=0.00244`, `hdr_mse=0.1737`, `tm_ssim=0.7990`, `grad_l1=0.01888`, `e_ratio=0.9465`
- `ReBLUR_Fixed_MIS`: `tm_mse=0.00305`, `hdr_mse=0.3430`, `tm_ssim=0.7791`, `grad_l1=0.01914`, `e_ratio=0.8861`
- `ref512_vs_2k`: `tm_mse=0.00070`, `hdr_mse=0.0061`, `tm_ssim=0.8202`

Per-family `n = 4` (`512-spp`) `H10 − H9` cleanly splits specular vs diffuse:
- **3 specular/wet-metal families (all win `tm_mse`, `hdr_mse`, AND `tm_ssim`):**
  - `BunnyTeapotGallery`: `d_tm=-0.00058 (-20.3%)`, `d_hdr=-0.0264 (-14.4%)`, `d_ssim=+0.0018` (`2048-spp #33001`: `H10 0.00202/h0.157/s0.8443` vs `H9 0.00260/h0.183/s0.8443`).
  - `CyberHallPBR`: `d_tm=-0.00081 (-8.4%)`, `d_hdr=-0.1650 (-15.3%)`, `d_ssim=+0.0021` (`2048-spp #33005`: `H10 0.00798/h0.820/s0.6793` vs `H9 0.00878/h0.968/s0.6849`).
  - `SkinnedArena`: `d_tm=-0.00013 (-16.1%)`, `d_hdr=-0.0024 (-9.1%)`, `d_ssim=+0.0056` (`2048-spp #33004`: `H10 0.00062/h0.023/s0.9330` vs `H9 0.00075/h0.026/s0.9278`).
- **7 diffuse-dominated families (all lose `tm_ssim` and `tm_mse`, though 6/7 still win `hdr_mse`):**
  - `CrytekSponza`: `d_tm=+0.00066 (+22.9%)`, `d_hdr=+0.0032 (+11.2%)`, `d_ssim=-0.0300` (`2048-spp #33000`: `0.6048` vs `0.6753`).
  - `TexturedVilla`: `d_tm=+0.00031 (+20.8%)`, `d_hdr=-0.0045 (-7.6%)`, `d_ssim=-0.0623` (`2048-spp #33003`: `0.7708` vs `0.8500`).
  - `BotanicalAtrium`: `d_tm=+0.00032 (+13.4%)`, `d_hdr=-0.0037 (-4.6%)`, `d_ssim=-0.0546` (`2048-spp #33007`: `0.7125` vs `0.7842`).
  - `CathedralVault`: `d_tm=+0.00017 (+7.0%)`, `d_hdr=-0.0082 (-4.9%)`, `d_ssim=-0.0394` (`2048-spp #33009`: `0.7336` vs `0.7869`).
  - `NordicFoundry`: `d_tm=+0.00006 (+2.1%)`, `d_hdr=-0.0020 (-3.9%)`, `d_ssim=-0.0157`.
  - `ObjMuseum`: `d_tm=+0.00001 (+1.9%)`, `d_hdr=-0.0015 (-10.7%)`, `d_ssim=-0.0105`.
  - `InstancedColonnade1M`: `d_tm=+0.00002 (+1.2%)`, `d_hdr=-0.0003 (-0.3%)`, `d_ssim=-0.0205`.

### Visual Forensics (all 7 `renders/*_compare_2x2.png`, inspected earlier in this session)
- `CyberHallPBR (#33005)`: `H10` restores tighter hex metallic highlights and richer rainbow neon saturation matching `2048-spp`, less muddy wash than `H9`.
- `BunnyTeapotGallery (#33001)`: `H10` removes `H9`'s dark smudge on the golden bunny's back/belly and keeps crisper teapot/floor reflections, with minor extra grain on red/blue matte walls.
- `SkinnedArena_DynamicFast (#34004)`: `H10` eliminates `H9`'s hazy bloom on the dark wet tiles, restoring crisp golden-pillar contrast (slight fine sparkle near the character reflection).
- `NordicFoundry (#33008)`: Cleaner wet-tile specular contrast, slightly grainier fluted back wall.
- `CrytekSponza (#33000)`, `BotanicalAtrium (#33007)`, `CathedralVault (#33009)`: Severe high-frequency salt-and-pepper grain across matte blue/red/green curtains, planters, beige fluted columns, and stone floors under `H10`/`H11`, while `H9` is smooth.

---

## 6. Pre-Registered Falsifier Verdicts

| Falsifier | Criterion | Measured Result | Verdict |
|---|---|---|---|
| **Falsifier 1** (`H10` vs `H9`, `T10` vs `T9`) | `>= 2/3` primary CI95 excl. `0` favorable + 3rd non-regressing; `gpu_only_ms <= +0.5 ms`; `hdr_mse` non-regressing; `e_ratio >= 0.94`; `f2f <= 0.0012` | `H10`: `tm_mse` crosses 0, `tm_ssim -0.0224 < 0`, `grad_l1 +0.00164 > 0`, `e_ratio = 0.939 < 0.94`, `f2f = 0.00148 > 0.0012`, `gpu_only_ms +4.059 ms`. (`hdr_mse -0.0211` improved.) `T10`: worse on `tm_ssim`/`grad_l1`, `+4.143 ms`. | **REFUTED** |
| **Falsifier 2** (`H10` vs `H11`, `T10` vs `T11`) | Paired CI95 excl. `0` on `tm_mse < 0` AND `tm_ssim > 0` | `H10` vs `H11`: `tm_mse -0.000031 CI95[-0.000051, -0.000013]` (`37/40`), `grad_l1 -0.000171` (`39/40`), **but `tm_ssim +0.000688 CI95[-0.001113, +0.002303]` crosses `0`**. (`T10` vs `T11` passed ALL 4 metrics incl. `tm_ssim +0.002279 CI95[+0.000286, +0.004298]`.) | **PARTIAL / REFUTED on `H10` `tm_ssim`** |
| **Falsifier 3** (`H10` vs `H12` `GeoEMA_Only`) | Paired CI95 excl. `0` on `tm_mse` or `tm_ssim` | `tm_mse -0.000006 CI95[-0.000014, +0.000000]`, `tm_ssim +0.000201 CI95[-0.000166, +0.000586]`. **Confounded:** `cuda_aaa_gi.rs:8176` sets `use_rbar_i = 0` when `node_mode != 0`, and validation chose `node_mode = 2` (`shared_h8`). | **CONFOUNDED / UNTESTED** |
| **Falsifier 4** (Dynamic & `2048-spp`) | `SkinnedArena 24f tm_mse <= 0.00095`; `2048-spp tm_ssim >= 0.8052` | `SkinnedArena 24f = 0.000826` (**PASS**, `-12.6%` vs `H9 0.000946`); `2048-spp = 0.7708` (**FAIL**, `-0.0344` vs `H9 0.8052`). | **PARTIAL / REFUTED on `2048-spp`** |
| **Falsifier 5** (Math invariants, `tests/test_aaa_gi.py`) | `sym_err <= 1e-6`, `max_prin_viol <= 1e-5`, `cons_err <= 1e-5`, `init_parity_err <= 1e-6`, `max_rel_fd <= 1e-2` across 6 modes | First 4 invariants passed **6/6** (`sym_err=0.0`, `max_prin_viol=0.0`, `cons_err=9.52e-10..1.45e-9`, `init_parity_err=0.0`). `max_rel_fd <= 0.01` (`eps_fd=5e-3`, note PREREG specified `1e-3`) **passed 3/6** (`(0,1,False)=0.004657`, `(1,1,False)=0.008652`, `(0,0,True)=0.003692`) and **failed 3/6**: `(1,0,True)=0.019187`, `(0,2,False)=0.021836` *(selected `cfg5` mode)*, `(1,2,False)=0.011101`. | **FAIL (`test_nedo_flux_invariants_and_parity` exits 1)** |

---

## 7. Disclosed Limitations & Next Step (`exp_038` Proposal)

1. **`H10` vs `H12` confound:** Because `cfg5` selected `node_mode = 2` (`shared_h8`, embedding once at `k=0`), `use_rbar_i` in [cuda_aaa_gi.rs](file:///d:/Neural_fluids/rust/crates/nlo_cuda/src/cuda_aaa_gi.rs#L8176) evaluated to `0` for both `H10` and `H12`, so `r_bar` feedback was not exercised.
2. **FP32 FD gradient mismatch (`test_nedo_flux_invariants_and_parity`):** `nedo_audit_invariants` used `eps_fd = 5e-3` (rather than PREREG's `1e-3`), and `3/6` modes — including `(0,2,False)` used in `cfg5` — exceeded `1e-2` (`0.021836`, `0.019187`, `0.011101`); `(1,0,True)` was traced earlier to a `max(1, S_p, S_q)` hinge kink, while `(0,2,False)` and `(1,2,False)` (`shared_h8`) remain un-diagnosed and must be checked before `exp_038` reuses `shared_h8` backprop.
3. **Training cost & `shared` benchmark reuse:** Online NeDO training added `+3.60 ms` (`H10 5.535 ms` vs `H11 1.946 ms`), exceeding `+0.5 ms` by `~7×` (every frame ran full 4-tile backprop instead of amortizing 1 tile or every `N` frames).
4. **Historical family exposure:** `TEST_SEEDS_EXP25` is seed-disjoint from `VAL_SEEDS_EXP25`, but these 10 families have been observed across `exp_025..exp_037`.
5. **Recommended `exp_038` (awaiting user sign-off before PREREG):** **Lobe-split hybrid flux solver** — keep `H9`'s strong diffuse diffusion (or higher-`gamma` symmetric diffuse relaxation that actually clears 1-spp curtain/wall noise), apply **online-learned symmetric NeDO flux specifically to the specular lobe** (capturing the `-11.7%` `hdr_mse`, `-20.3%` `BunnyTeapot`, `-12.6%` `SkinnedArena 24f`, `-8.4%` `CyberHallPBR` wins without diffuse salt-and-pepper), fix/verify `shared_h8` FD gradient parity to `<= 1e-2`, and amortize online training (`1` tile/frame or every `4` frames + half2 dot products) to target `<= +0.5 ms`.
