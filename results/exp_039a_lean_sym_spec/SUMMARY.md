# Experiment Summary: `exp_039a_lean_sym_spec`

**Date (UTC):** 2026-12-24
**Status:** Complete — **Major Confound Discovery & Correction (`exp_038b`'s Gain Was `NoSplitFixedEMA`, NOT Symmetric Specular Flux!)**
**Parent Commit:** `e51276d` (`exp_038b_oct16fix_nedo_flux`, `git_dirty: true`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_039a_lean_sym_spec/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_039a_lean_sym_spec/results.json) · [paired_analysis.json](file:///d:/Neural_fluids/results/exp_039a_lean_sym_spec/paired_analysis.json) · `renders/*_compare_2x2.png` (local only, gitignored)

---

## 1. Bottom Line (Truth First)

**`exp_039a`'s `2×2` factorial audit overturned `exp_038b`'s attribution: nearly ALL of `exp_038b`'s `-11.1% tm_mse / -15.3% hdr_mse / +0.0054 tm_ssim / -17.5% SkinnedArena 24f / 0.8102 2048-spp` improvement came from an accidental confound (`split_mode = 0, resp_mode = 0` → filtering total radiance with fixed EMA `alpha = 0.15/0.25/0.20`), NOT from symmetric conservative specular flux.**

- **Exact `2×2` confound decomposition (`n = 40 @ 1280×720`, `512-spp` MC ref, `0` tuned configs, `0` offline data):**
  - `tm_mse`: `u19 − u9 = -0.000303` = **`u18 − u9` (`NoSplitFixedEMA` confound) `-0.000336` (`110.9%`, `40/40, 10/10`)** + `u19 − u18` (pure `Fixed8` spec) `+0.000033` (`-10.9%`).
  - `hdr_mse`: `u19 − u9 = -0.027350` = **`u18 − u9` `-0.027303` (`99.8%`, `37/40, 9/10`)** + `u19 − u18` `-0.000048` (`0.2%`).
  - `tm_ssim`: `u19 − u9 = +0.005421` = **`u18 − u9` `+0.003848` (`71.0%`, `24/40, 6/10`)** + `u19 − u18` `+0.001573` (`29.0%`).
- **New strongest & fastest config — `H9_NoSplitFixedEMA` (`u18`):** Running Phase 1's untouched `H9` spatial filter with `split_mode = 0, resp_mode = 0` (`alpha_d = 0.15, alpha_s = 0.25, alpha_r = 0.20`) beat `H9_Phase1_Anchor` (`u9`) across **`40/40` scenes** on `tm_mse` (**`-12.2%`**, `0.00242` vs `0.00276`), **`37/40`** on `hdr_mse` (**`-15.2%`**, `0.1523` vs `0.1796`), **`tm_ssim +0.003848`** (`0.7237` vs `0.7198`), **`grad_l1 = 0.02636`**, **`e_ratio = 0.948`**, **`f2f = 0.00102`**, **dynamic `SkinnedArena 24f = 0.000758` (`-20.5%` vs `H9 0.000954`, `ssim = 0.9113`)**, clean **`2048-spp tm_ssim = 0.8095`** (`tm_mse = 0.00205, hdr_mse = 0.1479`), **AND ran faster (`solver_ms = 0.960` vs `1.118 ms`, `-0.157 ms`, `38/40`)!**
- **Unconfounded pure symmetric conservative specular flux (at matched `SplitResp`):**
  - **`H14_Fixed8_SplitResp` (`u16`):** **REFUTED** — `tm_mse +0.000024`, `hdr_mse -0.000142`, `tm_ssim +0.000475` (all cross `0`), `grad_l1 +0.000158 CI95[+0.000067, +0.000297]` (`0/40`), though lean speed passed (`1.179 ms`, `+0.061 ms <= +0.25 ms`).
  - **`H14_LazySym_SplitResp` (`u17`):** **Tiny, real positive quality effect (`-0.25% tm_mse, -0.35% hdr_mse, +0.000364 tm_ssim`, all `CI95` excl. `0`, zero `grad_l1` regression), but fails speed gate (`1.818 ms`, `+0.700 ms > +0.50 ms`).**
- **Lean parity check verified `exp_038b` reproduction:** `H14_Fixed8_NoSplitFixedEMA` (`u19`) matched `exp_038b`'s `H14_Null_NeDO38_FrozenInit` (`u14`) to `mean_abs = 0.000007` on `TexturedVilla #33003` (`1.007 vs 3.692 ms`) and `0.000094` on `CyberHallPBR #33005` (`1.168 vs 2.961 ms`), and matched `exp_038b`'s 40-scene means to 5 decimals (`0.00245 / 0.1523 / 0.7253`) at **`solver_ms = 1.058 ms`** (vs `2.272 ms`, `2.15×` faster).

*(Why did `NoSplitFixedEMA` win so decisively? In `kpcn_update_state_and_blend_kernel`, `resp_mode = 1` capped `n_d = 12, n_s = 8..16`, dropping `alpha_s` to `0.0625–0.125` — lagging `2×–4×` behind moving glossy reflections and online-ramping `N-BSRF 5.0` energy — while `split_mode = 0` filtered total radiance instead of leaving an imperfect `C_hat` base unfiltered.)*

---

## 2. Environment & Invariant Audits (Falsifier 5)

- **GPU Environment:** NVIDIA GeForce RTX 3060, idle (`util_pct: 8.0% → 6.0%`, `vram_mb: 1904.0 → 6402.0 MB`, `power_w: 53.42 → 54.00 W`, `temp_c: 57.0 → 66.0 C`, `sm_mhz: 1777.0`). Elapsed: `1657.38 s` (`27m37s`).
- **Command:** `python -u scripts/run_exp039a.py` (`0` tuned configs, `0` offline data).
- **Fixed legacy `nedo_audit_invariants` (`cuda_aaa_gi.rs:9029`, `uint16` SNORM `pack_oct`):** `6/6` passed `sym_err = 0.0`, `max_prin_viol = 0.0`, `cons_err = 1.01e-9..1.23e-9`, `init_parity_err = 0.0`. `max_rel_fd <= 0.01` passed **`5/6`**: `(1,1,False)=0.00354`, `(0,2,False)=0.00923`, `(0,0,True)=0.00170`, `(1,0,True)=0.00281`, `(0,0,False)=0.00709`; failed `(0,1,False)=0.01731`.
- **New `lean_sym_spec_audit_invariants` (`18/18` across `synthetic`, live `TexturedVilla`, live `CyberHallPBR` × `cap ∈ {0, 2}` × `k ∈ {0, 1, 2}`):**
  - `max_prin_viol = 0.0` (`18/18`)
  - `cons_err = 0.0 .. 2.05e-9` (`18/18`, strictly `< 1e-8`!)
  - `smem_vs_ref_max_abs = 0.0 .. 0.00134` (`18/18`, matches FP16 ping-pong rounding!)
  - `sym_err = 0.0` (`TexturedVilla`, `k=2` `CyberHallPBR`), `7.45e-9 .. 2.94e-7` (`synthetic` & `CyberHallPBR` `k=0,1`, FP32 FMA order on `ptq - ptp` — strictly `< 3e-7`, NOT bitwise `0.0`).
- **Live-scene parity (`u19_F8_NS` vs `u14_Old38`):**
  - `TexturedVilla #33003`: `mean = 0.47623` vs `0.47623`, `mean_abs = 0.000007`, `p99 = 0.000057`, `max_abs = 0.075146`.
  - `CyberHallPBR #33005`: `mean = 1.84044` vs `1.84044`, `mean_abs = 0.000094`, `p99 = 0.002941`, `max_abs = 0.053802`.

---

## 3. Frozen Test Results (`TEST_SEEDS_EXP25`, `n = 40 @ 1280×720`, `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse ± CI95` | `tm_ssim ± CI95` | `grad_l1` | `e_ratio` | `f2f` | `mh` | `sv_mean (med)` | `taa` | `gpu_mean (med)` | `u3_tm / ssim` |
|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| `H14_Fixed8_SplitResp` (`u16`) | `0.00278±0.00078` | `0.1795±0.0975` | `0.7203±0.0367` | `0.02655` | `0.945` | `0.00109` | `33.6` | `1.179 (1.184)` | `0.273` | `30.05 (29.42)` | `0.00254 / 0.6754` |
| `H14_LazySym_SplitResp` (`u17`) | `0.00275±0.00077` | `0.1790±0.0967` | `0.7202±0.0365` | `0.02640` | `0.947` | `0.00101` | `32.0` | `1.818 (1.801)` | `0.274` | `30.64 (30.55)` | `0.00253 / 0.6754` |
| `H9_Phase1_Anchor` (`u9`) | `0.00276±0.00077` | `0.1796±0.0967` | `0.7198±0.0366` | `0.02640` | `0.947` | `0.00100` | `31.3` | `1.118 (1.127)` | `0.274` | `30.01 (29.95)` | `0.00254 / 0.6748` |
| **`H9_NoSplitFixedEMA` (`u18`)** | **`0.00242±0.00064`** | **`0.1523±0.0776`** | `0.7237±0.0362` | **`0.02636`** | **`0.948`** | `0.00102` | `32.1` | **`0.960 (0.953)`** | `0.273` | `29.84 (29.26)` | **`0.00241`** / `0.6735` |
| `H14_Fixed8_NoSplitFixedEMA` (`u19`) | `0.00245±0.00066` | **`0.1523±0.0787`** | **`0.7253±0.0362`** | `0.02655` | `0.945` | `0.00113` | `34.9` | `1.058 (1.050)` | `0.273` | **`29.54 (29.14)`** | `0.00242 / 0.6760` |
| `T14_Fixed8_SplitResp` | `0.00286±0.00080` | `0.1805±0.0979` | `0.7142±0.0375` | `0.02674` | `0.940` | `0.00115` | `33.7` | `1.190 (1.177)` | `0.274` | `25.78 (25.99)` | `0.00264 / 0.6677` |
| `T14_LazySym_SplitResp` | `0.00281±0.00078` | `0.1796±0.0969` | `0.7150±0.0373` | `0.02652` | `0.941` | `0.00104` | `32.1` | `1.814 (1.807)` | `0.273` | `26.16 (26.56)` | `0.00261 / 0.6687` |
| `T9_Phase1_Anchor` | `0.00281±0.00078` | `0.1802±0.0968` | `0.7148±0.0373` | `0.02651` | `0.941` | `0.00103` | `31.5` | `1.123 (1.126)` | `0.274` | `25.76 (26.36)` | `0.00262 / 0.6683` |
| `ReBLUR_Fixed_MIS` (`m17`) | `0.00339±0.00113` | `0.3473±0.2284` | `0.6951±0.0432` | `0.02674` | `0.884` | `0.00100` | `32.3` | `0.000` | `0.000` | `28.37 (29.04)` | `0.00313 / 0.6403` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`) | `0.00372±0.00129` | `0.3656±0.2395` | `0.6890±0.0442` | `0.02681` | `0.874` | `0.00098` | `31.9` | `0.000` | `0.000` | `26.66 (26.74)` | `0.00342 / 0.6333` |
| `Null_BlindZero_H14Lean` | `0.00411±0.00078` | `0.1886±0.0964` | `0.6631±0.0386` | `0.02683` | `0.933` | `0.00000` | `32.0` | `0.000` | `0.000` | `20.00 (19.89)` | `0.00469 / 0.6144` |
| `PureMC_1spp` | `0.04998±0.01143` | `2.4896±0.6119` | `0.2399±0.0585` | `0.13426` | `1.001` | — | `235.4` | `0.000` | `0.000` | `26.45 (22.15)` | `0.07282 / 0.1060` |
| `PureMC_EqualTime` | `0.02631±0.00524` | `0.6143±0.1509` | `0.3169±0.0644` | `0.12266` | `1.000` | — | `103.3` | `0.000` | `0.000` | `102.77 (84.91)` | `0.03757 / 0.1782` |

### Complete GPU-Only Stage Timings (Mean ms, excl. PCIe readback)

| Method | `gbuf` | `restir` | `nrc_tr` | `nrc_ev` | `svgf` | `solver` | `taa` | `gpu_only` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H14_Fixed8_SplitResp` | `1.05` | `5.74` | `5.06` | `12.55` | `7.09` | `1.179` | `0.273` | `30.05` | `31.49` |
| `H14_LazySym_SplitResp` | `1.06` | `5.71` | `5.09` | `12.48` | `7.70` | `1.818` | `0.274` | `30.64` | `32.04` |
| `H9_Phase1_Anchor` | `1.07` | `5.75` | `5.10` | `12.51` | `7.00` | `1.118` | `0.274` | `30.01` | `31.42` |
| **`H9_NoSplitFixedEMA`** | `1.09` | `5.89` | `5.04` | `12.71` | `6.54` | **`0.960`** | `0.273` | `29.84` | `31.28` |
| `H14_Fixed8_NoSplitFixedEMA` | `1.05` | `5.74` | `5.08` | `12.52` | `6.57` | `1.058` | `0.273` | **`29.54`** | **`30.97`** |
| `T14_Fixed8_SplitResp` | `1.04` | `5.77` | `5.06` | `8.46` | `6.88` | `1.190` | `0.274` | `25.78` | `27.22` |
| `T14_LazySym_SplitResp` | `1.05` | `5.70` | `4.99` | `8.37` | `7.47` | `1.814` | `0.273` | `26.16` | `27.57` |
| `T9_Phase1_Anchor` | `1.06` | `5.76` | `5.06` | `8.46` | `6.85` | `1.123` | `0.274` | `25.76` | `27.19` |
| `ReBLUR_Fixed_MIS` | `1.06` | `5.70` | `5.02` | `9.93` | `8.07` | `0.000` | `0.000` | `28.37` | `29.78` |

---

## 4. Paired 10-Family Cluster Bootstrap (`B = 10,000`, `paired_analysis.json`)

| Comparison | `tm_mse` (`CI95`, wins) | `hdr_mse` (`CI95`, wins) | `tm_ssim` (`CI95`, wins) | `grad_l1` (`CI95`, wins) | `solver_ms` (wins) |
|---|---|---|---|---|---|
| **`u16 − u9`** *(pure Fixed8)* | `+0.000024` `[-0.000001, +0.000059]` (`11/40`) | `-0.000142` `[-0.001889, +0.001946]` (`30/40`) | `+0.000475` `[-0.000452, +0.001772]` (`16/40`) | `+0.000158` `[+0.000067, +0.000297]` (`0/40`) | `+0.061395` (`4/40`) |
| **`u17 − u9`** *(pure LazySym)* | **`-0.000007`** `[-0.000011, -0.000003]` (`35/40, 9/10`) | **`-0.000620`** `[-0.001237, -0.000176]` (`36/40, 9/10`) | **`+0.000364`** `[+0.000062, +0.000735]` (`32/40, 9/10`) | `+0.000002` `[-0.000016, +0.000019]` (`14/40`) | `+0.700198` (`0/40`) |
| **`u17 − u16`** | **`-0.000030`** `[-0.000068, -0.000005]` (`34/40, 8/10`) | `-0.000478` `[-0.002331, +0.000842]` (`11/40`) | `-0.000111` `[-0.001223, +0.000672]` (`30/40`) | **`-0.000156`** `[-0.000285, -0.000066]` (`40/40`) | `+0.638803` (`0/40`) |
| **`u18 − u9`** *(confound: H9)* | **`-0.000336`** `[-0.000646, -0.000114]` (`40/40, 10/10`) | **`-0.027303`** `[-0.068749, -0.003201]` (`37/40, 9/10`) | **`+0.003848`** `[+0.000052, +0.007640]` (`24/40, 6/10`) | `-0.000035` `[-0.000077, +0.000004]` (`28/40`) | **`-0.157165`** (`38/40`) |
| **`u19 − u16`** *(confound: F8)* | **`-0.000326`** `[-0.000634, -0.000106]` (`40/40, 10/10`) | **`-0.027208`** `[-0.068086, -0.003505]` (`38/40, 10/10`) | **`+0.004946`** `[+0.001219, +0.008812]` (`28/40, 7/10`) | `-0.000002` `[-0.000039, +0.000037]` (`26/40`) | **`-0.121011`** (`37/40`) |
| **`u19 − u18`** *(pure F8, NS)* | `+0.000033` `[+0.000005, +0.000073]` (`12/40`) | `-0.000048` `[-0.002272, +0.002621]` (`31/40`) | **`+0.001573`** `[+0.000521, +0.002717]` (`31/40, 8/10`) | `+0.000191` `[+0.000071, +0.000364]` (`0/40`) | `+0.097549` (`4/40`) |
| **`u19 − u9`** *(repro `exp_038b`)* | **`-0.000303`** `[-0.000580, -0.000103]` (`40/40, 10/10`) | **`-0.027350`** `[-0.066461, -0.004759]` (`39/40, 10/10`) | **`+0.005421`** `[+0.001699, +0.009130]` (`28/40, 7/10`) | `+0.000155` `[+0.000046, +0.000313]` (`6/40`) | **`-0.059616`** (`33/40`) |
| **`T17 − T9`** | `-0.000004` `[-0.000008, -0.000001]` (`33/40`) | `-0.000592` `[-0.001304, -0.000089]` (`32/40`) | `+0.000213` `[-0.000045, +0.000556]` (`21/40`) | `+0.000009` `[-0.000009, +0.000032]` (`13/40`) | `+0.691174` (`0/40`) |
| **`u17 − m17`** | **`-0.000642`** `[-0.001489, -0.000055]` (`28/40`) | **`-0.168268`** `[-0.448133, -0.022890]` (`40/40`) | **`+0.025102`** `[+0.004653, +0.050869]` (`28/40`) | **`-0.000338`** `[-0.000715, -0.000069]` (`32/40`) | `+1.817815` (`0/40`) |
| **`u17 − m10`** | **`-0.000970`** `[-0.002155, -0.000185]` (`33/40`) | **`-0.186578`** `[-0.490297, -0.028342]` (`40/40`) | **`+0.031167`** `[+0.007544, +0.061677]` (`36/40`) | **`-0.000407`** `[-0.000827, -0.000090]` (`32/40`) | `+1.817815` (`0/40`) |
| **`u17 − BlindZero`** | **`-0.001357`** `[-0.002069, -0.000664]` (`40/40`) | **`-0.009626`** `[-0.016434, -0.003728]` (`36/40`) | **`+0.057091`** `[+0.042580, +0.072593]` (`40/40`) | **`-0.000428`** `[-0.000638, -0.000235]` (`40/40`) | `+1.817815` (`0/40`) |

---

## 5. Dynamic `SkinnedArena 24f` & Clean `2048-spp` 10-Scene Mean

| Method | `Dyn24f tm_mse` | `hdr` | `ssim` | `f2f` | `sv_ms` | `gpu_ms` | `2048-spp tm_mse` | `hdr` | `ssim` | `grad_l1` | `e_ratio` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H14_Fixed8_SplitResp` | `0.000966` | `0.02202` | `0.9026` | `0.00119` | `1.126` | `26.69` | `0.00241` | `0.1728` | `0.8051` | `0.01894` | `0.9500` |
| `H14_LazySym_SplitResp` | `0.000950` | `0.02194` | `0.9029` | `0.00117` | `1.637` | `26.70` | `0.00238` | `0.1725` | `0.8056` | `0.01874` | `0.9512` |
| `H9_Phase1_Anchor` | `0.000954` | `0.02196` | `0.9029` | `0.00117` | `1.068` | `26.15` | `0.00239` | `0.1733` | `0.8052` | `0.01874` | `0.9516` |
| **`H9_NoSplitFixedEMA` (`u18`)** | **`0.000758`** | **`0.01890`** | `0.9113` | `0.00117` | **`0.906`** | `25.90` | **`0.00205`** | `0.1479` | `0.8095` | **`0.01872`** | **`0.9523`** |
| `H14_Fixed8_NoSplitFixedEMA` (`u19`) | `0.000779` | `0.01910` | **`0.9116`** | `0.00119` | `0.939` | **`25.51`** | `0.00209` | **`0.1474`** | **`0.8102`** | `0.01898` | `0.9497` |
| `T9_Phase1_Anchor` | `0.000946` | `0.02246` | `0.9021` | `0.00114` | `1.008` | `22.81` | `0.00244` | `0.1736` | `0.7990` | `0.01887` | `0.9465` |
| `ReBLUR_Fixed_MIS` | `0.000968` | `0.03125` | `0.9051` | `0.00108` | `0.000` | `24.04` | `0.00305` | `0.3430` | `0.7792` | `0.01914` | `0.8861` |
| `ref512_vs_2k` | — | — | — | — | — | — | `0.00070` | `0.0061` | `0.8202` | — | — |

---

## 6. Visual Inspection (All 7 `renders/*_compare_2x2.png`)

Visual inspection directly confirms the `2×2` confound decomposition: at matched `SplitResp`, **`u9`, `u16`, and `u17` look nearly indistinguishable across all 7 scenes** — meaning the striking visual cleanup seen in `exp_038b` (`BunnyTeapotGallery`, `CyberHallPBR`, `SkinnedArena_DynamicFast`) came from `NoSplitFixedEMA` (`u18`/`u19`), NOT from symmetric specular flux:
- **`BunnyTeapotGallery (#33001)`:** `u9`, `u16`, `u17` ALL keep the dark smeared lag patch on the golden bunny's flank and soft cyan bleed (`0.0029–0.0030 / 0.7465–0.7475`); per-family mean drops sharply only with `u18` (`0.00211 / 0.7605`) / `u19` (`0.00217 / 0.7595`).
- **`CyberHallPBR (#33005)`:** `u9`, `u16`, `u17` look virtually identical (`0.0095–0.0096 / 0.6316–0.6333`), whereas `u18`/`u19` jump to `0.00805–0.00824 / 0.6393–0.6417`.
- **`SkinnedArena_DynamicFast (#34004)`:** `u9`, `u16`, `u17` ALL retain the hazy bloom on dark wet tiles (`0.00095–0.00097 / 0.9026–0.9029`); `u18` cuts dynamic MSE **`-20.5%`** (`0.000758 / 0.9113`).
- **`CrytekSponza (#33000)`:** Mild mottling on left blue curtain and `e = 0.80` indirect deficit remain across `u9/u16/u17`; `u18` improves `ssim` (`0.4954 → 0.5052`).
- **`BotanicalAtrium (#33007)`, `NordicFoundry (#33008)`, `CathedralVault (#33009)`:** Clean and unbiased (`e = 0.98–0.99`), with `u9/u16/u17` virtually identical visually (minor horizontal grout reflection seam on `CathedralVault` remains).

---

## 7. Falsifier Verdicts & Key Takeaway

1. **Falsifier 1 (Pure single-factor specular flux vs `H9`):** **`u16` (`Fixed8`): REFUTED** (`tm_mse`/`hdr_mse`/`tm_ssim` cross `0`, `grad_l1` worsens `0/40`). **`u17` (`LazySym`): PASSES quality (`3/3` primary `CI95` excl. `0`, zero `grad_l1` regression, `e=0.947`, `f2f=0.00101`), though tiny magnitude (`-0.25% tm_mse, -0.35% hdr_mse, +0.000364 tm_ssim`).**
2. **Falsifier 2 (Lean speed gate):** **`u16`: PASS** (`+0.061 ms <= +0.25 ms`). **`u17`: REFUTED** (`+0.700 ms > +0.50 ms`).
3. **Falsifier 3 (`2×2` confound decomposition):** **`NoSplitFixedEMA` (`u18`) accounts for `110.9%` (`tm_mse`), `99.8%` (`hdr_mse`), and `71.0%` (`tm_ssim`) of `exp_038b`'s `H14 − H9` gain while running `-0.157 ms` FASTER than `H9` (`0.960 ms`).** `u17` beats `u16` (`tm_mse 34/40`, `grad_l1 40/40`) at `+0.639 ms`.
4. **Falsifier 4 (`SkinnedArena 24f` & `2048-spp`):** **REFUTED for pure `SplitResp` lean arms** (`u16/u17` dynamic `0.000966 / 0.000950 > 0.00090`; `2048-spp` `0.8051 / 0.8056`). *(By contrast, `u18` `H9_NoSplitFixedEMA` hits **`0.000758`** and **`0.8095`**.)*
5. **Falsifier 5 (Invariants & parity):** **PASS** on `lean_sym_spec_audit_invariants` (`18/18` `max_prin_viol=0.0, cons_err <= 2.05e-9, sym_err <= 2.94e-7, smem_vs_ref <= 0.00134`) and `u19` vs `u14` parity; legacy `nedo_audit_invariants` `6/6` structural / `5/6` `max_rel_fd <= 0.01` (`(0,1,False) = 0.01731`).

**Actionable implication for `exp_039b` and Phase 2:** Stop burning time on symmetric spatial specular flux tweaks; adopt **`NoSplitFixedEMA` (`u18`)** as the fast, clean baseline (`0.960 ms` solver, `0.273 ms` TAA, `0.8095` `2048-spp`, `0.000758` dynamic!), test it untouched on the brand-new `exp_039b` external `2048-spp` suite, and then focus Phase 2 squarely on the **two real remaining levers**: (1) cutting `nrc_eval` (`12.7 ms`) + `restir` (`5.9 ms`) + `nrc_train` (`5.0 ms`) down into `16–20 ms`, and (2) neural temporal/responsiveness control (`alpha_d/alpha_s` — proven here to be a **`-12.2% tm_mse / -20.5% dynamic`** lever!) + primary-hit indirect-diffuse (`CrytekSponza e=0.80`) accuracy!
