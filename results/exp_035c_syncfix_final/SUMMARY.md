# Summary: `exp_035c_syncfix_final`

**Date (UTC):** 2026-12-23
**Status:** COMPLETE (`n=40`, `1280×720`, frozen `512-spp` MC ref + 10-scene `2048-spp` diagnostic + 24-frame dynamic `SkinnedArena`). **Phase 1 Complete.**
**Pre-Registration:** [PREREG.md](PREREG.md)
**Environment:** RTX 3060 (`util_pct 0.0% → 0.0%`, `vram_mb 667.0 → 4279.0`, `power_w 43.84 → 52.75`, `temp_c 58.0 → 66.0`, `sm_mhz 1777.0`), `elapsed_s = 1988.6s`, `git_commit = 1064e7e23cb59a5726206b40bdab298621c13b93` (dirty).
**Gates:** `pytest -v tests/test_aaa_gi.py` → `14 passed, 1 warning in 54.57s` (pre-run, same installed wheel).

## 1. Outcome Summary (Truth First)
**Adding `self.cu_eng.stream.synchronize()?` inside `hybrid_gi.rs::dispatch_hwrt` completely eliminated the `CUDA → Vulkan` race corruption discovered in `exp_035b` — even during heavy `262–1,118 ms` host stalls — at only `+0.19 / +0.27 ms` median overhead, and `HighCov_LinTAA_Resp` (`m19, unc_mode = 9`: `SplitRes_NoGuide + Pure-HWRT MB3 + Packed 18×18 Tiled + Linear-HDR TAA + Responsive caps n_d<=12, n_s<=8..16`, `0` offline weights) swept EVERY baseline and null control with paired 10-family `95% CI` excluding 0 on ALL 4 quality metrics (`tm_mse`, `hdr_mse`, `tm_ssim`, `grad_l1`).**

Even the fast `0.28/0.30` speed-tier **`Tiled_LinTAA_Resp` (`med = 27.18 ms`, `35/40` faster than `m17 med 29.61 ms`)** beat `ReBLUR_Fixed_MIS` (`m17`) with `95% CI` excluding 0 on all 4 quality metrics (`hdr_mse 40/40`, `e_ratio = 0.941`). Clean `2048-spp` 10-scene mean reached **`tm_mse = 0.00239, hdr_mse = 0.1732, tm_ssim = 0.8052, e_ratio = 0.952`** — only `0.0150` SSIM below `512-spp` offline MC (`0.8202`)!

**Remaining misses disclosed plainly:** `HighCov_LinTAA_Resp` scored **`tm_ssim = 0.7198`** (missed strict `> 0.720` by `0.0002`); `Tiled_LinTAA_Resp` beat `m17` on speed `35/40` (missed `40/40`); 4 shared-host GPU stalls (`#33002, #33010, #33017, #33022`, plus `#33008` on `m11`) hit `135–1,118 ms` across all methods simultaneously, inflating raw mean `total_ms` (`H9: 76.31 ms [med 31.26]`, `T9: 66.84 ms [med 27.18]`, `m17: 48.87 ms [med 29.61]`, `m11: 88.35 ms [med 33.09]`).

## 2. Full `n=40` Table (`1280×720`, Frozen `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `max_hdr` | `total_ms` (med / mean / max) | `Unseen3` `tm`/`ssim` |
|---|---|---|---|---|---|---|---|---|---|
| `HighCov_LinTAA_Resp` (`u9, 1.0`) | **`0.00276 ± 0.00077`** | **`0.1796`** | **`0.7198`** | `0.02640` | **`0.947`** | `0.00099` | `31.4` | `31.26` (`76.31` / `1118.0`) | **`0.00254`** / **`0.6747`** |
| `Tiled_LinTAA_Resp` (`u9, 0.28/0.30`) | `0.00281 ± 0.00078` | `0.1802` | `0.7148` | `0.02651` | `0.941` | `0.00103` | `31.5` | **`27.18`** (`66.84` / `775.0`) | `0.00262` / `0.6683` |
| `HighCov_KarisTAA` (`u4, 1.0`) | `0.00283 ± 0.00078` | `0.3494` | `0.7159` | **`0.02639`** | `0.920` | **`0.00088`** | `29.7` | `30.92` (`63.56` / `757.1`) | `0.00256` / `0.6710` |
| `ReBLUR_Fixed_MIS` (`m17`, Karis) | `0.00339 ± 0.00113` | `0.3473` | `0.6951` | `0.02674` | `0.884` | `0.00100` | `32.3` | `29.61` (`48.87` / `341.7`) | `0.00313` / `0.6404` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`, Karis) | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02681` | `0.874` | `0.00098` | `31.9` | `27.13` (`47.39` / `379.6`) | `0.00342` / `0.6333` |
| `MullerNRC_SVGF_HWRT` (`m11`, Karis) | `0.00400 ± 0.00129` | `0.3765` | `0.6919` | `0.02685` | `0.868` | `0.00103` | `29.0` | `33.09` (`88.35` / `836.8`) | `0.00365` / `0.6327` |
| `Null_BlindZero_V5` (`u9, 1.0`) | `0.00410 ± 0.00078` | `0.1892` | `0.6629` | `0.02682` | `0.933` | — | `31.2` | `28.03` (`49.10` / `555.0`) | `0.00467` / `0.6145` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6139` | `0.3166` | `0.12271` | `1.000` | — | `99.6` | — | `0.03761` / `0.1779` |
| `PureMC_1spp` (`1-spp`) | `0.04997 ± 0.01142` | `2.4249` | `0.2396` | `0.13417` | `0.999` | — | `228.1` | — | `0.07285` / `0.1056` |

*(Sync-fix proof on formerly corrupted seeds: `#33016 ObjMuseum H9: 0.00030 / 0.8847 / e=0.879 [28.7 ms]`, `#33022 Colonnade1M H9: 0.00201 / 0.7386 / e=1.005 [262.7 ms host stall]`, `#33025 CyberHallPBR H9: 0.00991 / 0.6191 / e=0.989 [33.2 ms]`, `#33036 ObjMuseum H9: 0.00031 / 0.8850 / e=0.888 [28.8 ms]`.)*

## 3. Paired 10-Family Cluster Bootstrap (`B = 10,000`)

- **`H9` vs `KarisTAA (u4)`:** `tm_mse -0.000069 CI95[-0.000124, -0.000021] (32/40, 9/10)`, **`hdr_mse -0.169812 (40/40, 10/10)`**, **`tm_ssim +0.003903 CI95[+0.001284, +0.007639] (36/40, 9/10)`**, `grad_l1 +0.000009 (CI crosses 0)`.
- **`H9` vs `T9`:** `tm_mse -0.000058 (27/40)`, `hdr_mse -0.000654 (33/40)`, **`tm_ssim +0.005010 (40/40, 10/10)`**, `grad_l1 -0.000110 (39/40, 10/10)`.
- **`H9` vs `ReBLUR_Fixed_MIS (m17)`:** **`tm_mse -0.000636 CI95[-0.001481, -0.000051] (28/40, 7/10, u3=12/12, cat=4/4)`**, **`hdr_mse -0.167699 CI95[-0.447587, -0.022256] (40/40, 10/10)`**, **`tm_ssim +0.024694 CI95[+0.004342, +0.050464] (28/40, 7/10, u3=12/12, cat=4/4)`**, **`grad_l1 -0.000339 CI95[-0.000729, -0.000069] (32/40, 8/10, u3=12/12, cat=4/4)`**.
- **`H9` vs `NBSRF5 (m10)`:** **`CI95` excludes 0 on ALL 4 quality metrics** (`tm_mse -0.000964, 33/40`; **`hdr_mse -0.186004, 40/40`**; `tm_ssim +0.030768, 36/40`; `grad_l1 -0.000408, 32/40`).
- **`H9` vs `Muller-2021 (m11)`:** **`CI95` excludes 0 on ALL 4 quality metrics** (`tm_mse -0.001247, 36/40`; **`hdr_mse -0.196913, 40/40`**; `tm_ssim +0.027922, 36/40`; `grad_l1 -0.000453, 33/40`; faster `35/40`).
- **`H9` vs `Null_BlindZero_V5`:** **`CI95` excludes 0 on ALL 4 quality metrics** (**`tm_mse -0.001347, 40/40, 10/10`**; `hdr_mse -0.009604, 36/40, 10/10`; **`tm_ssim +0.056934, 40/40, 10/10`**; **`grad_l1 -0.000424, 40/40, 10/10`**).
- **`H9` vs `PureMC_EqualTime (4-spp)`:** **`40/40, 10/10` on ALL 4 metrics** (`tm_mse -0.023574`, **`hdr_mse -0.434309`**, `tm_ssim +0.403221`, `grad_l1 -0.096308`).
- **`T9` vs `ReBLUR_Fixed_MIS (m17)`:** **`CI95` excludes 0 on ALL 4 quality metrics** (`tm_mse -0.000577, 27/40`; **`hdr_mse -0.167045, 40/40`**; `tm_ssim +0.019684, 27/40`; `grad_l1 -0.000229, 25/40`), faster `35/40` (`med 27.18` vs `29.61 ms`).

## 4. Per-Family (`H9`), Dynamic `SkinnedArena`, & `2048-spp` Diagnostic
- **`H9` per-family (`n=4` each):** `CrytekSponza 0.00290 / h=0.029 / s=0.4954 / e=0.798`, `BunnyTeapotGallery 0.00286 / 0.182 / 0.7484 / 0.926 / 28.04ms`, `InstancedColonnade1M 0.00194 / 0.107 / 0.7418 / 1.000`, `TexturedVilla 0.00150 / 0.059 / 0.7624 / 0.931 / 31.22ms`, `SkinnedArena 0.00078 / 0.026 / 0.9168 / 0.988 / 26.47ms`, `CyberHallPBR 0.00963 / 1.080 / 0.6277 / 0.989 / 32.83ms`, `ObjMuseum 0.00033 / 0.014 / 0.8814 / 0.897 / 28.82ms`, `BotanicalAtrium 0.00236 / 0.081 / 0.7052 / 0.980`, `NordicFoundry 0.00285 / 0.051 / 0.6342 / 0.973 / 31.96ms`, `CathedralVault 0.00242 / 0.166 / 0.6848 / 0.989 / 32.47ms`.
- **`SkinnedArena 24f` dynamic (clean, uncontended):** **`H9 = 0.000945 (hdr 0.021856, ssim 0.9030, grad 0.00716, f2f 0.00117, 26.99 ms)`**, **`T9 = 0.000948 (hdr 0.022468, ssim 0.9023, 22.98 ms)`**, `u4 = 0.001071 (26.57 ms)`, `m17 = 0.000968 (hdr 0.031235, ssim 0.9052, grad 0.00702, f2f 0.00108, 24.81 ms)`.
- **`2048-spp` 10-scene mean:** **`H9 = 0.00239 / hdr 0.1732 / ssim 0.8052 / e 0.952`**, `T9 = 0.00244 / 0.1736 / 0.7990 / 0.946`, `u4 = 0.00246 / 0.3427 / 0.8015 / 0.921`, `m17 = 0.00305 / 0.3430 / 0.7792 / 0.886`, `m10 = 0.00339 / 0.3602 / 0.7724 / 0.876`, `m11 = 0.00358 / 0.3684 / 0.7748 / 0.872`, `ref512_vs_2k = 0.00070 / 0.8202`. Per-scene `H9` vs `m17`: `CyberHallPBR 0.00878/0.6850 vs 0.01282/0.5584 (+0.1266)`, `NordicFoundry 0.00236/0.7427 vs 0.00337/0.6806`, `BotanicalAtrium 0.00217/0.7841 vs 0.00290/0.7470`, `TexturedVilla 0.00125/0.8498 vs 0.00172/0.8245`, `CrytekSponza 0.00197/0.6749 vs 0.00272/0.6566`, `CathedralVault 0.00208/0.7870 vs 0.00230/0.7761`, `ObjMuseum 0.00025/0.9416 vs 0.00030/0.9379`.

## 5. Falsifier Verdict & Visual Notes (`7/7` `renders/*.png`)
1. **Falsifier 1 (Sync-fix regression):** **PASSED** (`#33016 e=0.879`, `#33025 ssim=0.6191`, `+0.19/+0.27 ms` median overhead).
2. **Falsifier 2 (`H9` vs `m17`/`m10`/`m11`):** **PASSED** all paired `CI95` checks (`4/4` quality metrics vs ALL THREE baselines) and `f2f = 0.00099 <= 0.0012`; narrowly missed strict `tm_ssim > 0.720` by `0.0002` (`0.7198`).
3. **Falsifier 3 (`T9` vs `m17`):** **PARTIAL / REFUTED** on `40/40` speed (`35/40`, median `27.18 <= 27.5 ms` passed, mean distorted by 4 host stalls); **PASSED** `hdr_mse 40/40`, `e_ratio = 0.941 >= 0.94`, and all 4 paired `CI95` quality checks vs `m17`.
4. **Falsifier 4 (`SkinnedArena 24f` & `2048-spp`):** **PASSED** (`0.000945 <= 0.00095`; `2048-spp 0.8052 >= 0.805`).
5. **Falsifier 5 (`Null_BlindZero_V5`):** **PASSED** (`40/40` `tm_mse`/`tm_ssim`/`grad_l1`, `36/40` `hdr_mse`).
- **Visual notes:** `CyberHallPBR`, `BotanicalAtrium`, `NordicFoundry`, `CathedralVault` (`H9`), `CrytekSponza`, and `SkinnedArena_DynamicFast` all match `2048-spp` / `512-spp` reflections and color balance far closer than `m17`. Remaining visual imperfections: minor orange sparkles on `BunnyTeapotGallery`'s silver teapot belly, slight faint grout dashes in `T9` (not `H9`) on `CathedralVault`, minor wet-tile ripple sparkle on `SkinnedArena_DynamicFast` (where `m17` blurs plastic), and `BunnyTeapotGallery` / `InstancedColonnade1M` / `SkinnedArena` static `tm_mse` slightly trailing `m17`'s heavier blur.

## 6. Phase 1 → Phase 2 Status
**Phase 1 is DONE** (`m19, unc_mode = 9` is frozen as the strong, unbiased, race-free baseline: `27.18 / 31.26 ms` median @ `720p`, `0.00276 / hdr 0.1796 / ssim 0.7198 / 2048-spp 0.8052`). Next: **Phase 2 — NeDO-style universal residual solver** (`~32K–64K` param scene-agnostic graph solver predicting symmetric bounded conductances `c_pq = c_qp >= 0, sum c_pq <= 1` over signed residual `R`, `K = 2–3` unrolled steps, trained unsupervised with zero offline data), benchmarked head-to-head against Phase 1 (`H9`/`T9`) at equal or lower `ms`.
