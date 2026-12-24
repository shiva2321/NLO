# Experiment Summary: `exp_038b_oct16fix_nedo_flux`

**Date (UTC):** 2026-12-24
**Status:** Complete — **Quality Gain Over Phase 1 (`H13`/`H14`/`H15` > `H9`), Strict Falsifier 1 REFUTED (`grad_l1`, `f2f`, `solver_ms`), Online Delta Practically NULL (`H14` `dz ≡ 0` Captures `99.4%–100.6%` of Gain)**
**Parent Commit:** `cc6450104d08ecc70c39bf61dd32d70c2fa31123` (`exp_037_nedo_flux_solver`, `git_dirty: true`)
**Pre-Registration:** [PREREG.md](file:///d:/Neural_fluids/results/exp_038b_oct16fix_nedo_flux/PREREG.md)
**Artifacts:** [results.json](file:///d:/Neural_fluids/results/exp_038b_oct16fix_nedo_flux/results.json) · [paired_analysis.json](file:///d:/Neural_fluids/results/exp_038b_oct16fix_nedo_flux/paired_analysis.json) · [tuning_log.json](file:///d:/Neural_fluids/results/exp_038b_oct16fix_nedo_flux/tuning_log.json) · `renders/*_compare_2x2.png` (local only, gitignored)
**Supersedes:** `exp_038_lobe_split_nedo_spec` (pre-fix validation-only [tuning_log.json](../exp_038_lobe_split_nedo_spec/tuning_log.json), zero test seeds run).

---

## 1. Bottom Line (Truth First)

**Fixing the catastrophic `nedo_unpack_oct16` bug (plus jitter sign and FP16 clamp) produced the strongest image quality in the project so far — beating Phase 1 `H9` across `40/40` scenes on `tm_mse`, `39/40` on `hdr_mse`, `-17.5%` to `-18.8%` on dynamic `SkinnedArena 24f`, and hitting `0.8102` on clean `2048-spp` (only `0.0100` behind `ref512_vs_2k = 0.8202`) — AND also revealed a critical mechanistic truth: the online neural MLP is NOT responsible for that win.**

- **Headline quality win vs. Phase 1 (`H9`):** On `TEST_SEEDS_EXP25` (`n = 40 @ 1280×720`, `512-spp` MC ref, zero offline data), validation-selected **`H13_NeDO38_Online`** (`c6_h9d_f8s0_te4_t4_lr1e2`: `H9` row-normalized diffuse/direct + symmetric `cap_fixed8` specular + online `1,283`-param `shared_h8` MLP) achieved:
  - `tm_mse = 0.00245 ± 0.00065` vs `H9 0.00276 ± 0.00077` (**`-11.1%`**, paired `-0.000305 CI95[-0.000585, -0.000104]`, **`40/40, 10/10, u3=12/12, cat=4/4`**)
  - `hdr_mse = 0.1522 ± 0.0786` vs `H9 0.1796 ± 0.0967` (**`-15.3%`**, paired `-0.027458 CI95[-0.066756, -0.004743]`, **`39/40, 10/10`**; **`-56.2%`** vs `ReBLUR_Fixed_MIS`, **`-58.4%`** vs `NBSRF5`)
  - `tm_ssim = 0.7252 ± 0.0362` vs `H9 0.7198 ± 0.0366` (paired `+0.005405 CI95[+0.001676, +0.009143]`, `28/40, 7/10`)
  - Clean `2048-spp` 10-scene mean: **`tm_ssim = 0.8102`** (`tm_mse = 0.00209`, `hdr_mse = 0.1473`) vs `H9 0.8052` (`ref512_vs_2k = 0.8202`)
  - Dynamic `SkinnedArena 24f`: **`tm_mse = 0.000780`** (**`-17.5%`** vs `H9 0.000946`), `tm_ssim = 0.9116` (`H9 = 0.9030`)
- **Critical honesty finding — frozen symmetric conservation math captures almost 100% of the gain:** **`H14_Null_NeDO38_FrozenInit`** (`dz ≡ 0`, zero neural learning) scored `tm_mse = 0.00245`, `hdr_mse = 0.1523`, `tm_ssim = 0.7253`, and `2048-spp tm_ssim = 0.8102`, capturing **`99.4%` of `H13 - H9` `tm_mse`**, **`99.6%` of `hdr_mse`**, and **`100.6%` of `tm_ssim`**. While `H13 - H14` technically excludes zero on `tm_mse` (`-0.000002 CI95[-0.000005, -0.000000]`, `34/40`) and `grad_l1` (`-0.000010 CI95[-0.000021, -0.000003]`, `36/40`), the delta is `< 0.1%` and costs **`+1.237 ms`**.
- **Opposite ablation (`H15`, `FullLazySym` on both diffuse and specular):** Scored even better on `tm_mse` (`0.00242`, **`-12.3%`** vs `H9`, `40/40`), `hdr_mse` (`0.1516`, **`-15.6%`** vs `H9`, `37/40`), `grad_l1` (`0.02638`, zero regression vs `H9`), `e_ratio` (`0.948`), `f2f` (`0.00103`), and `SkinnedArena 24f` (`0.000767`, **`-18.8%`** vs `H9`), at the cost of `solver_ms = 7.188 ms` (`+6.115 ms` vs `H9`).
- **Strict Falsifier 1 is REFUTED:** `H13` regressed slightly on `grad_l1` (`+0.000145 CI95[+0.000043, +0.000292]`, `8/40`), slightly exceeded `f2f <= 0.0011` (`0.00112`), and missed `solver_ms <= H9 + 0.50 ms` (`3.509 ms` vs `1.074 ms`, `+2.435 ms`, `0/40`).

---

## 2. Critical Post-Mortem Disclosure: `exp_037` `nedo_unpack_oct16` Bug

Pixel-level forensics on `TexturedVilla #32003` uncovered **three helper mismatches** between `rust/crates/nlo_cuda/kernels/nedo_flux.cu` and `kpcn_wmma.cu`:
1. **`nedo_unpack_oct16` (catastrophic bug, `nedo_flux.cu:90`):** `kpcn_pack_oct16` packs `pack_gb.y` as two **`uint16` SNORM integers**, whereas `exp_037` (and pre-fix `exp_038` validation) decoded `pack_gb.y` as **IEEE FP16 `half2`**. Every normal vector in `exp_037` was corrupted, causing `nd = np · nq` to reject almost every neighbor (producing `exp_037`'s diffuse salt-and-pepper grain, `e_ratio` drop, and `f2f` spike). `nedo_audit_invariants` missed it because its synthetic tile (`cuda_aaa_gi.rs:9029`) also encoded normals with `half2`.
2. **`nedo_reconstruct_rel_pos` (`nedo_flux.cu:104`):** Used `- jx, - jy` instead of `+ jx, + jy`.
3. **`nedo_f3_to_h4` (`nedo_flux.cu:1833`):** Lacked `[-60000, 60000]` clamping before FP16 conversion.

All three helpers are fixed in `nedo_flux.cu` and `pack_oct` is fixed in `nedo38_audit_invariants` (`cuda_aaa_gi.rs:9975`). **Still unresolved (disclosed):** legacy `nedo_audit_invariants` (`cuda_aaa_gi.rs:9029`) still encodes `pack_oct` as `half2`. Tracked `results/exp_037_nedo_flux_solver/results.json` is intentionally NOT overwritten; this bug disclosure is recorded alongside `C103`–`C105` in `docs/CLAIMS.md`.

---

## 3. Environment & Validation Tuning (`VAL_SEEDS_EXP25`, `n = 21`, `256-spp` Ref)

- **Test GPU Environment (`run_exp038b.py`):** NVIDIA GeForce RTX 3060, idle (`util_pct: 3.0% → 0.0%`, `vram_mb: 1674.0 → 5788.0`, `power_w: 50.08 → 49.81 W`, `temp_c: 64.0 → 66.0 C`, `sm_mhz: 1777.0`). Elapsed: `1536.01 s` (`25m36s`).
- **Command:** `python -u scripts/run_exp038b.py` (tuning: `python -u scripts/tune_exp038b.py`, `312.21 s`, `n_val = 21`, seeds `32000..32020`).
- **Validation tuning (`8` configs tried, legacy 7 families only):**
  - `Phase1_Anchor_u9`: `tm_mse=0.003262`, `hdr_mse=0.1970`, `tm_ssim=0.67696`, `grad_l1=0.02858`, `e_ratio=0.936`, `solver_ms=1.051` (med `1.059`), `gpu_only_ms=28.01`.
  - **All `8/8` configs** beat `Phase1_Anchor_u9` on `tm_mse` (`0.002836–0.002877`), `hdr_mse` (`0.1653–0.1663`), and `tm_ssim` (`0.68232–0.68387`, `clears_ssim_gate = true` on `8/8`), and **`0/8` cleared `mean_solver_ms <= Anchor + 0.50 ms`** (`3.470–7.111 ms`).
  - Selected per PREREG fallback rule (fastest `mean_solver_ms` among `ssim_ok`): **`c6_h9d_f8s0_te4_t4_lr1e2`** (`lobe_mode=1`, `cap_d=2`, `cap_s=0`, `train_every=4`, `n_tiles=4`, `lr=0.01`, `eps=0.05`; `tm_mse=0.002877`, `hdr_mse=0.1663`, `tm_ssim=0.68387`, `grad_l1=0.02868`, `e_ratio=0.933`, `solver_ms=3.470 [tr=4.48, in=3.13, med=3.521]`, `gpu_only_ms=30.05`).

| Config | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `sv_mean` (`tr` / `in`) | `gpu_mean` | `speed` / `ssim` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `c0_full_lzd2_lzs2_te4_t4_lr3e2` | `0.002841` | `0.1654` | `0.68271` | `0.02856` | `0.935` | `7.111` (`8.79` / `6.55`) | `33.95` | `False` / `True` |
| `c1_full_lzd2_f8s0_te4_t4_lr3e2` | `0.002877` | `0.1661` | `0.68356` | `0.02867` | `0.933` | `6.157` (`7.85` / `5.59`) | `32.96` | `False` / `True` |
| `c2_h9d_f8s0_te4_t4_lr3e2` | `0.002872` | `0.1660` | `0.68377` | `0.02866` | `0.933` | `3.472` (`4.48` / `3.14`) | `30.14` | `False` / `True` |
| `c3_h9d_lzs2_te4_t4_lr3e2` | `0.002836` | `0.1653` | `0.68295` | `0.02855` | `0.935` | `4.979` (`6.02` / `4.63`) | `31.55` | `False` / `True` |
| `c4_h9d_f8s0_te2_t2_lr3e2` | `0.002858` | `0.1658` | `0.68328` | `0.02864` | `0.934` | `3.652` (`4.19` / `3.12`) | `30.29` | `False` / `True` |
| `c5_h9d_f8s0_te4_t8_lr3e2` | `0.002873` | `0.1662` | `0.68376` | `0.02867` | `0.933` | `3.698` (`5.43` / `3.12`) | `30.26` | `False` / `True` |
| **`c6_h9d_f8s0_te4_t4_lr1e2`** *(selected)* | `0.002877` | `0.1663` | `0.68387` | `0.02868` | `0.933` | **`3.470`** (`4.48` / `3.13`) | `30.05` | `False` / `True` |
| `c7_h9d_lzs2_te2_t2_lr3e2` | `0.002838` | `0.1655` | `0.68232` | `0.02855` | `0.935` | `5.195` (`5.76` / `4.63`) | `31.78` | `False` / `True` |

---

## 4. Frozen Test Results (`TEST_SEEDS_EXP25`, `n = 40 @ 1280×720`, `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse ± CI95` | `tm_ssim ± CI95` | `grad_l1` | `e_ratio` | `f2f` | `mh` | `sv_mean (tr, in, med)` | `gpu_mean (med)` | `tot_mean` | `u3_tm / ssim` |
|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| `H13_NeDO38_Online` | `0.00245±0.00065` | `0.1522±0.0786` | `0.7252±0.0362` | `0.02654` | `0.945` | `0.00112` | `34.9` | `3.509 (4.53, 3.17, 3.545)` | `30.82 (30.54)` | `32.34` | `0.00242 / 0.6759` |
| `H14_Null_NeDO38_FrozenInit` | `0.00245±0.00066` | `0.1523±0.0787` | **`0.7253±0.0362`** | `0.02655` | `0.945` | `0.00113` | `34.9` | `2.272 (0.00, 2.27, 2.251)` | `29.51 (29.21)` | `31.07` | `0.00242 / 0.6760` |
| `H15_Ablation_NeDO38_Opp` | **`0.00242±0.00064`** | **`0.1516±0.0777`** | `0.7238±0.0362` | **`0.02638`** | **`0.948`** | `0.00103` | `33.1` | `7.188 (8.93, 6.61, 7.178)` | `34.63 (34.61)` | `36.14` | **`0.00241`** / `0.6731` |
| `H9_Phase1_Anchor` | `0.00276±0.00077` | `0.1796±0.0967` | `0.7198±0.0366` | `0.02640` | `0.947` | `0.00100` | `31.3` | **`1.074 (0.00, 1.07, 1.069)`** | `28.81 (28.44)` | `30.45` | `0.00254 / 0.6748` |
| `T13_NeDO38_Online` | `0.00254±0.00068` | `0.1535±0.0790` | `0.7178±0.0371` | `0.02676` | `0.940` | `0.00118` | `34.9` | `3.498 (4.53, 3.15, 3.502)` | `26.62 (27.01)` | `28.08` | `0.00253 / 0.6668` |
| `T14_Null_NeDO38_FrozenInit` | `0.00255±0.00068` | `0.1537±0.0791` | `0.7177±0.0371` | `0.02678` | `0.940` | `0.00118` | `35.0` | `2.276 (0.00, 2.28, 2.270)` | `25.49 (25.70)` | `26.99` | `0.00253 / 0.6666` |
| `T9_Phase1_Anchor` | `0.00281±0.00078` | `0.1802±0.0968` | `0.7148±0.0373` | `0.02651` | `0.941` | `0.00103` | `31.5` | `1.065 (0.00, 1.07, 1.065)` | `24.48 (24.77)` | `25.96` | `0.00262 / 0.6683` |
| `ReBLUR_Fixed_MIS` | `0.00339±0.00113` | `0.3473±0.2284` | `0.6951±0.0432` | `0.02674` | `0.884` | `0.00100` | `32.3` | `0.000` | `27.25 (28.03)` | `28.77` | `0.00313 / 0.6404` |
| `NBSRF5_NoShadowHead_HWRT` | `0.00372±0.00129` | `0.3656±0.2395` | `0.6890±0.0442` | `0.02681` | `0.874` | `0.00098` | `31.9` | `0.000` | `25.35 (25.48)` | `26.91` | `0.00342 / 0.6333` |
| `Null_BlindZero_NeDO38` | `0.00371±0.00069` | `0.1601±0.0783` | `0.6784±0.0395` | `0.02687` | `0.931` | `0.00000` | `34.3` | `0.000` | `19.04 (18.77)` | `29.42` | `0.00437 / 0.6232` |
| `PureMC_1spp` | `0.04998±0.01143` | `2.4875±0.6114` | `0.2399±0.0585` | `0.13426` | `1.001` | — | `233.4` | `0.000` | `24.94 (20.52)` | `24.94` | `0.07282 / 0.1060` |
| `PureMC_EqualTime` | `0.02631±0.00524` | `0.6143±0.1509` | `0.3169±0.0644` | `0.12266` | `1.000` | — | `103.3` | `0.000` | `95.44 (76.98)` | `95.44` | `0.03757 / 0.1782` |

### Stage Timings (Mean ms, `n = 40`)

| Method | `gbuf` | `restir` | `nrc_tr` | `nrc_ev` | `svgf` | `solver` (`tr`/`in`) | `gpu_only` | `total` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `H13_NeDO38_Online` | `1.00` | `5.55` | `4.82` | `11.99` | `8.97` | `3.509` (`4.53`/`3.17`) | `30.82` | `32.34` |
| `H14_Null_NeDO38_FrozenInit` | `1.01` | `5.54` | `4.81` | `11.94` | `7.76` | `2.272` (`0.00`/`2.27`) | `29.51` | `31.07` |
| `H15_Ablation_NeDO38_Opp` | `1.01` | `5.65` | `4.82` | `11.98` | `12.67` | `7.188` (`8.93`/`6.61`) | `34.63` | `36.14` |
| `H9_Phase1_Anchor` | `1.02` | `5.59` | `4.82` | `12.03` | `6.99` | `1.074` (`0.00`/`1.07`) | `28.81` | `30.45` |
| `T13_NeDO38_Online` | `1.01` | `5.54` | `4.82` | `8.04` | `8.67` | `3.498` (`4.53`/`3.15`) | `26.62` | `28.08` |
| `T14_Null_NeDO38_FrozenInit` | `1.01` | `5.56` | `4.84` | `8.06` | `7.52` | `2.276` (`0.00`/`2.28`) | `25.49` | `26.99` |
| `T9_Phase1_Anchor` | `1.01` | `5.51` | `4.80` | `8.03` | `6.60` | `1.065` (`0.00`/`1.07`) | `24.48` | `25.96` |
| `ReBLUR_Fixed_MIS` | `1.00` | `5.52` | `4.80` | `9.41` | `8.05` | `0.000` | `27.25` | `28.77` |

---

## 5. Paired 10-Family Cluster Bootstrap (`B = 10,000`, `paired_analysis.json`)

| Comparison | `tm_mse` (`CI95`, wins) | `hdr_mse` (`CI95`, wins) | `tm_ssim` (`CI95`, wins) | `grad_l1` (`CI95`, wins) | `solver_ms` (wins) |
|---|---|---|---|---|---|
| **`H13 − H9`** | **`-0.000305`** `[-0.000585, -0.000104]` (`40/40, 10/10, u3=12/12, cat=4/4`) | **`-0.027458`** `[-0.066756, -0.004743]` (`39/40, 10/10`) | **`+0.005405`** `[+0.001676, +0.009143]` (`28/40, 7/10, u3=8/12, cat=3/4`) | `+0.000145` `[+0.000043, +0.000292]` (`8/40, 2/10`) | `+2.435176` (`0/40`) |
| **`H14 − H9`** *(zero learning)* | **`-0.000303`** `[-0.000581, -0.000104]` (`40/40, 10/10`) | **`-0.027346`** `[-0.066450, -0.004759]` (`39/40, 10/10`) | **`+0.005438`** `[+0.001717, +0.009145]` (`28/40, 7/10`) | `+0.000155` `[+0.000046, +0.000313]` (`5/40, 2/10`) | `+1.198564` (`0/40`) |
| **`H13 − H14`** *(online delta)* | `-0.000002` `[-0.000005, -0.000000]` (`34/40, 9/10`) | `-0.000111` `[-0.000296, +0.000015]` (`19/40, 5/10`) | `-0.000034` `[-0.000083, +0.000025]` (`14/40, 3/10`) | `-0.000010` `[-0.000021, -0.000003]` (`36/40, 9/10`) | `+1.236612` (`0/40`) |
| **`H15 − H9`** *(FullLazySym)* | **`-0.000338`** `[-0.000655, -0.000113]` (`40/40, 10/10`) | **`-0.028001`** `[-0.069234, -0.004015]` (`37/40, 9/10`) | `+0.003933` `[-0.000283, +0.008141]` (`24/40, 6/10`) | `-0.000016` `[-0.000062, +0.000031]` (`24/40, 6/10`) | `+6.114620` (`0/40`) |
| **`H13 − H15`** | `+0.000033` `[+0.000004, +0.000075]` (`16/40, 4/10`) | `+0.000543` `[-0.000947, +0.002639]` (`28/40, 7/10`) | **`+0.001471`** `[+0.000438, +0.002586]` (`32/40, 8/10`) | `+0.000161` `[+0.000052, +0.000317]` (`0/40, 0/10`) | **`-3.679443`** (`40/40`) |
| **`T13 − T9`** | `-0.000272` `[-0.000528, -0.000086]` (`40/40, 10/10`) | `-0.026690` `[-0.065509, -0.004360]` (`39/40, 10/10`) | `+0.003029` `[-0.000460, +0.006419]` (`24/40, 6/10`) | `+0.000249` `[+0.000094, +0.000473]` (`0/40, 0/10`) | `+2.433407` (`0/40`) |
| **`T13 − T14`** | `-0.000005` `[-0.000012, -0.000001]` (`34/40, 8/10`) | `-0.000176` `[-0.000513, +0.000012]` (`27/40, 7/10`) | `+0.000114` `[+0.000033, +0.000226]` (`28/40, 8/10`) | `-0.000026` `[-0.000051, -0.000009]` (`35/40, 9/10`) | `+1.222430` (`0/40`) |
| **`H13 − ReBLUR (m17)`** | **`-0.000939`** `[-0.002014, -0.000260]` (`36/40, 9/10`) | **`-0.195100`** `[-0.513663, -0.028832]` (`40/40, 10/10`) | **`+0.030114`** `[+0.009768, +0.057267]` (`36/40, 9/10`) | **`-0.000194`** `[-0.000443, -0.000015]` (`25/40, 6/10`) | `+3.508933` (`0/40`) |
| **`H13 − NBSRF5 (m10)`** | **`-0.001268`** `[-0.002696, -0.000372]` (`40/40, 10/10`) | **`-0.213410`** `[-0.556027, -0.033864]` (`40/40, 10/10`) | **`+0.036202`** `[+0.012571, +0.068028]` (`39/40, 10/10`) | **`-0.000263`** `[-0.000555, -0.000037]` (`28/40, 7/10`) | `+3.508933` (`0/40`) |
| **`H13 − BlindZero`** | **`-0.001257`** `[-0.001897, -0.000631]` (`40/40, 10/10`) | **`-0.007962`** `[-0.013572, -0.003206]` (`34/40, 9/10`) | **`+0.046869`** `[+0.033394, +0.061443]` (`40/40, 10/10`) | **`-0.000332`** `[-0.000457, -0.000213]` (`40/40, 10/10`) | `+3.508933` (`0/40`) |

Also `H13 − H9` `gpu_only_ms`: `+2.006137 CI95[+1.746591, +2.251726]` (`1/40`); `total_ms`: `+1.881795 CI95[+1.579916, +2.218838]` (`2/40`). `H13 − H14` `gpu_only_ms`: `+1.314921` (`1/40`).

---

## 6. Dynamic `SkinnedArena 24f` & Clean `2048-spp` Diagnostics

### Dynamic `SkinnedArena 24f` (`#34004`, `dt = 0.12`, `512-spp` MC Ref)

| Method | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `f2f` | `e_ratio` | `solver_ms` (`tr`/`in`) | `gpu_only_ms` | `total_ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `H13_NeDO38_Online` | `0.000780` | `0.01910` | `0.9116` | `0.00722` | `0.00119` | `0.944` | `3.267` (`4.24`/`2.94`) | `26.67` | `28.07` |
| `H14_Null_NeDO38_FrozenInit` | `0.000784` | `0.01915` | `0.9113` | `0.00722` | `0.00120` | `0.943` | `2.098` (`0.00`/`2.10`) | `25.45` | `26.84` |
| `H15_Ablation_NeDO38_Opp` | **`0.000767`** | **`0.01907`** | **`0.9116`** | `0.00716` | `0.00117` | **`0.947`** | `6.544` (`8.22`/`5.99`) | `29.80` | `31.15` |
| `H9_Phase1_Anchor` | `0.000946` | `0.02187` | `0.9030` | `0.00716` | `0.00117` | `0.947` | `1.004` (`0.00`/`1.00`) | `24.89` | `26.27` |
| `T13_NeDO38_Online` | `0.000791` | `0.02037` | `0.9100` | `0.00723` | `0.00117` | `0.937` | `3.156` (`4.15`/`2.82`) | `22.63` | `24.00` |
| `T9_Phase1_Anchor` | `0.000947` | `0.02240` | `0.9019` | `0.00717` | `0.00115` | `0.940` | `0.996` (`0.00`/`1.00`) | `21.19` | `22.57` |
| `ReBLUR_Fixed_MIS` | `0.000967` | `0.03122` | `0.9053` | `0.00702` | `0.00108` | `0.917` | `0.000` | `22.32` | `23.69` |

`H13` cut dynamic `tm_mse` by **`-17.5%`** vs `H9` (`-38.8%` `hdr_mse` vs `ReBLUR_Fixed_MIS`); `H15` cut `tm_mse` by **`-18.8%`** vs `H9`.

### Clean `2048-spp` 10-Scene Mean

| Method | `tm_mse` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` |
|---|---:|---:|---:|---:|---:|
| `H13_NeDO38_Online` | `0.00209` | `0.1473` | **`0.8102`** | `0.01896` | `0.9498` |
| `H14_Null_NeDO38_FrozenInit` | `0.00209` | `0.1474` | **`0.8102`** | `0.01898` | `0.9498` |
| `H15_Ablation_NeDO38_Opp` | **`0.00205`** | **`0.1470`** | `0.8094` | `0.01875` | **`0.9522`** |
| `H9_Phase1_Anchor` | `0.00239` | `0.1733` | `0.8052` | `0.01874` | `0.9516` |
| `T13_NeDO38_Online` | `0.00217` | `0.1484` | `0.8010` | `0.01924` | `0.9450` |
| `T9_Phase1_Anchor` | `0.00244` | `0.1737` | `0.7990` | `0.01888` | `0.9464` |
| `ReBLUR_Fixed_MIS` | `0.00305` | `0.3430` | `0.7791` | `0.01914` | `0.8861` |
| `ref512_vs_2k` | `0.00070` | `0.0061` | `0.8202` | — | — |

---

## 7. Per-Family Breakdown (`n = 40`) & Visual Inspection (All 7 Renders)

| Family | `H13` (`tm / h / s / g / e`) | `H15` (`tm / h / s / g / e`) | `H9` (`tm / h / s / g / e`) | `m17` (`tm / h / s / g / e`) |
|---|---|---|---|---|
| `BotanicalAtrium` | `0.00225 / 0.073 / 0.7037 / 0.03352 / 0.984` | `0.00226 / 0.074 / 0.6998 / 0.03339 / 0.986` | `0.00236 / 0.081 / 0.7052 / 0.03337 / 0.980` | `0.00298 / 0.132 / 0.6701 / 0.03380 / 0.904` |
| `BunnyTeapotGallery` | `0.00217 / 0.152 / 0.7595 / 0.01744 / 0.927` | `0.00212 / 0.149 / 0.7606 / 0.01734 / 0.933` | `0.00286 / 0.182 / 0.7484 / 0.01745 / 0.926` | `0.00262 / 0.217 / 0.7512 / 0.01747 / 0.869` |
| `CathedralVault` | `0.00230 / 0.153 / 0.6852 / 0.03137 / 0.984` | `0.00229 / 0.153 / 0.6822 / 0.03127 / 0.987` | `0.00242 / 0.166 / 0.6848 / 0.03117 / 0.989` | `0.00255 / 0.207 / 0.6771 / 0.03136 / 0.938` |
| `CrytekSponza` | `0.00283 / 0.028 / 0.5051 / 0.03567 / 0.803` | `0.00278 / 0.029 / 0.5054 / 0.03559 / 0.807` | `0.00290 / 0.029 / 0.4955 / 0.03559 / 0.798` | `0.00361 / 0.051 / 0.4811 / 0.03566 / 0.719` |
| `CyberHallPBR` | `0.00823 / 0.882 / 0.6419 / 0.04615 / 0.986` | `0.00803 / 0.873 / 0.6413 / 0.04537 / 0.988` | `0.00964 / 1.080 / 0.6275 / 0.04541 / 0.989` | `0.01368 / 2.496 / 0.5064 / 0.04731 / 0.864` |
| `InstancedColonnade1M` | `0.00170 / 0.099 / 0.7523 / 0.02342 / 0.988` | `0.00169 / 0.101 / 0.7477 / 0.02338 / 0.990` | `0.00194 / 0.107 / 0.7418 / 0.02342 / 1.000` | `0.00160 / 0.122 / 0.7550 / 0.02348 / 0.965` |
| `NordicFoundry` | `0.00271 / 0.048 / 0.6388 / 0.03659 / 0.978` | `0.00268 / 0.048 / 0.6373 / 0.03626 / 0.980` | `0.00284 / 0.051 / 0.6344 / 0.03641 / 0.973` | `0.00386 / 0.068 / 0.5740 / 0.03687 / 0.902` |
| `ObjMuseum` | `0.00030 / 0.013 / 0.8806 / 0.00909 / 0.890` | `0.00031 / 0.013 / 0.8805 / 0.00908 / 0.891` | `0.00033 / 0.014 / 0.8814 / 0.00909 / 0.897` | `0.00034 / 0.066 / 0.8779 / 0.00908 / 0.842` |
| `SkinnedArena` | `0.00064 / 0.024 / 0.9262 / 0.00668 / 0.983` | `0.00064 / 0.024 / 0.9254 / 0.00664 / 0.984` | `0.00078 / 0.026 / 0.9167 / 0.00667 / 0.988` | `0.00074 / 0.037 / 0.9190 / 0.00651 / 0.952` |
| `TexturedVilla` | `0.00139 / 0.049 / 0.7590 / 0.02550 / 0.932` | `0.00139 / 0.051 / 0.7573 / 0.02549 / 0.933` | `0.00150 / 0.059 / 0.7626 / 0.02539 / 0.930` | `0.00193 / 0.077 / 0.7394 / 0.02583 / 0.890` |

Visual inspection of all 7 local `renders/*_compare_2x2.png` panels confirms the metrics (`exp_037`'s diffuse salt-and-pepper grain is completely eliminated once `nedo_unpack_oct16` is fixed):
- **`CrytekSponza (#33000)`** (`H13 tm=0.00282 ssim=0.5040`, `H15 0.00277 / 0.5046`, `H9 0.00287 / 0.4951`): salt-and-pepper grain gone; hanging golden lamps crisper; mild soft mottling remains on the left blue curtain.
- **`BunnyTeapotGallery (#33001)`** (`H13 0.00220 / h=0.1544 / 0.7585`, `H15 0.00215 / 0.1514 / 0.7596`, `H9 0.00289 / 0.1840 / 0.7474`): removes `H9`'s dark smudge on the golden bunny's back; sharp floor-tile and brick-on-silver-teapot reflections matching `2048-spp` ref.
- **`CyberHallPBR (#33005)`** (`H13 0.00807 / h=0.7976 / 0.6460`, `H15 0.00787 / 0.7895 / 0.6459`, `H9 0.00947 / 0.9762 / 0.6329`): sharper rainbow hex ceiling, stronger hex wall contrast, cleaner wet-floor neon reflections.
- **`SkinnedArena_DynamicFast (#34004)`** (`H13 0.000780 / 0.9116`, `H15 0.000767 / 0.9116`, `H9 0.000946 / 0.9030`): eliminates `H9`'s hazy bloom on dark wet tiles, restoring crisp micro-ripples and golden pillar reflections.
- **`BotanicalAtrium (#33007)`** (`H13 0.00246 / 0.6933`, `H9 0.00257 / 0.6956`): smooth walls/planters, slightly crisper floor/column speculars (`max_hdr = 54.0` vs `H9 44.2`).
- **`NordicFoundry (#33008)`** (`H13 0.00266 / 0.6431`, `H15 0.00263 / 0.6414`, `H9 0.00278 / 0.6387`): cleaner wet-tile specular contrast and golden knot reflection.
- **`CathedralVault (#33009)`** (`H13 0.00243 / 0.6820`, `H15 0.00242 / 0.6787`, `H9 0.00255 / 0.6818`): smooth fluted beige columns, cleaner golden knot reflection under white plinth; faint thin horizontal specular seam remains on foreground floor tiles (similar to `H9`).

---

## 8. Falsifier Verdicts & Limitations

1. **Falsifier 1 (`H13` vs `H9` strict gate): `REFUTED`.** Passed `tm_mse` (`-11.1%, 40/40`), `hdr_mse` (`-15.3%, 39/40`), `tm_ssim` (`+0.0054, 28/40`), and `e_ratio` (`0.945 >= 0.945`), **but failed** `grad_l1` (`+0.000145 CI95[+0.000043, +0.000292]`), `f2f` (`0.00112 > 0.0011`), and `solver_ms` (`+2.435 ms > +0.50 ms`, `0/40`). *(Note: `H15` had no `grad_l1` regression and `f2f = 0.00103`, but `tm_ssim` CI crossed `0` at `-0.000283` and `solver_ms` was `+6.115 ms`.)*
2. **Falsifier 2 (`H13` vs `H14` online learning): Statistical PASS, practical NULL.** `tm_mse` (`-0.000002`, `34/40`) and `grad_l1` (`-0.000010`, `36/40`) exclude `0` narrowly, while `hdr_mse` and `tm_ssim` cross `0`; **`H14` (`dz ≡ 0`) captures `99.4%` (`tm_mse`), `99.6%` (`hdr_mse`), and `100.6%` (`tm_ssim`)** of the improvement over `H9`, and training costs `+1.237 ms`.
3. **Falsifier 3 (`H13` vs `H15` lobe-split vs full lazy-sym): Tradeoff recorded.** `H15` wins `tm_mse` (`-0.000033`), `grad_l1` (`-0.000161`, `40/40`), `e_ratio` (`0.948`), `f2f` (`0.00103`), and `SkinnedArena 24f` (`0.000767`); `H13` wins `tm_ssim` (`+0.001471`, `32/40`) and speed (`-3.679 ms`, `40/40`).
4. **Falsifier 4 (`SkinnedArena 24f` & `2048-spp`): `PASS`.** `H13` `0.000780 <= 0.00090` (`H15` `0.000767`), and `2048-spp` `0.8102 >= 0.8052`.
5. **Falsifier 5 (`nedo38_audit_invariants`, live `seed = 38` on `villa` engine): `PARTIAL / REFUTED` on strict `max_rel_fd <= 0.01`.** `sym_err = 0.0`, `max_prin_viol = 0.0`, `cons_err = 1.05e-9..2.22e-9`, and `init_parity_err = 0.0` passed **`6/6`**, while `max_rel_fd <= 0.01` passed **`1/6`** on live `seed = 38`:
   - `(0, 0, True)`: `0.010211` (`pi=500: ga=1.306845e-5, g_fd=1.408958e-5`) — misses `0.01` by `0.000211`
   - `(2, 2, True)`: **`0.003303`** *(PASS)*
   - `(2, 0, True)`: `0.010211` (`pi=500: ga=1.306845e-5, g_fd=1.408958e-5`) — misses `0.01` by `0.000211`
   - `(0, 0, False)`: `0.062608` (`pi=1050: ga=-1.407957e-4, g_fd=-1.319808e-4`; `pi=500: rel=0.015151`)
   - `(2, 2, False)`: `0.076290` (`pi=200: ga=-5.027245e-5, g_fd=-5.790146e-5`; `pi=500: rel=0.010536`; `pi=1050: rel=0.043370`)
   - `(2, 0, False)`: `0.070264` (`pi=200: ga=-4.331158e-5, g_fd=-5.033798e-5`; `pi=500: rel=0.011856`; `pi=1050: rel=0.052054`)
   *(No threshold was loosened.)*

### Key Limitations & Recommended `exp_039`
- **Historical family exposure:** `TEST_SEEDS_EXP25` is seed-disjoint from `VAL_SEEDS_EXP25`, but all 10 families have been observed across `exp_025..exp_038b`; external `.obj/.mtl` generalization has not been re-run since `exp_016`/`exp_017`.
- **Recommended `exp_039`:**
  1. Ship a lean **pure-SMEM symmetric conservative specular kernel** (`dz ≡ 0`, zero `h8` embedding, zero online training) targeting `<= +0.15–0.30 ms` over `H9` (`~28.5 ms` `HighCov` / `~24.5 ms` `Tiled`), fix legacy `nedo_audit_invariants` `pack_oct` (`cuda_aaa_gi.rs:9029`), and add a live-scene parity test.
  2. Run a **fresh, untouched external-scene suite** (`3–5` brand-new `.obj`/custom scenes, including a fire + mirrors closed room) to test general-purpose rendering without family exposure.
  3. Only deploy online NeDO neural weights where **real unexploited headroom exists** (e.g., adaptive temporal `α_s`/`α_d` or multi-step residual relaxation beyond `H14`), rather than redundant logit deltas over an already strong `H14`.
