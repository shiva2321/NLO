# Summary: `exp_035b_unbiased_taa_envbrdf`

**Date (UTC):** 2026-12-23
**Status:** COMPLETE (`n=40`, `1280×720`, frozen `512-spp` MC ref + 10-scene `2048-spp` diagnostic + 24-frame dynamic `SkinnedArena`).
**Pre-Registration:** [PREREG.md](PREREG.md)
**Environment:** RTX 3060 (`util_pct 8.0% → 0.0%`, `vram_mb 1711.0 → 3374.0`, `power_w 42.87 → 45.41`, `temp_c 38.0 → 61.0`, `sm_mhz 1777.0`), `elapsed_s = 1737.5s`, `git_commit = 1064e7e23cb59a5726206b40bdab298621c13b93` (dirty).

> **CRITICAL INTEGRITY & BUG FINDING DURING `exp_035b`:** Mid-run background GPU contention hit seeds `[33016, 33021, 33022, 33023, 33024, 33025, 33029]` and `SkinnedArena #34004` (`MullerNRC #33023` spiked to `3885.0 ms`; `SkinnedArena #34004` spiked to `180–927 ms`). More critically, idle re-verification (`task-10661`) proved that **latency spikes correlated with quality/energy drops** (`ObjMuseum #33016 u4`: `e=0.681, 88.4 ms` vs idle `e=0.870, 36.4 ms`; `ObjMuseum #33036 u8`: `e=0.719, 36.4 ms` vs idle `e=0.880, 28.1 ms`; `CyberHallPBR #33025 u8`: `ssim=0.4779, 70.4 ms` vs idle `ssim=0.6166, 32.4 ms`). Inspection of `rust/crates/nlo_vk/src/hybrid_gi.rs:902-955` exposed a **missing `CUDA → Vulkan` `stream.synchronize()` before `queue_submit` inside `dispatch_hwrt`**, allowing Vulkan HWRT to read stale/partially-written `shared_ray_in` buffers from `hwrt_sun_shadow_emit`, `hwrt_restir_init_emit`, `hwrt_restir_spatial_emit`, `hwrt_mb3_copy_b_rays`, and `hwrt_mb3_copy_sh_rays` under contention. All numbers below are preserved verbatim from the run; a clean post-fix re-run (`exp_035c_syncfix_final`) follows immediately.

## 1. Outcome Summary (Truth First)
**Replacing concave Karis-space TAA with unbiased linear-HDR YCoCg variance-clipped TAA (`u6`) and halving temporal caps (`n_d <= 12, n_s <= 8..16` + all-roughness `dg_s` reset, `u8`) slashed `hdr_mse` by `-47.7% to -51.7%` — beating EVERY baseline (`u4`, `m17`, `m10`, `m11`, and unbiased `4-spp PureMC_EqualTime`) `40/40, 10/10` on `hdr_mse` — and set all-time records on `2048-spp` (`tm_mse = 0.00240, hdr_mse = 0.1735, tm_ssim = 0.8038, e_ratio = 0.950`, only `0.0164` below `512-spp` offline MC `0.8202`).** Meanwhile, **`u7_EnvBRDF` alone produced NO meaningful gain over `u6_LinTAA`** (honest negative result: `hdr_mse -0.000283, 10/40`, `tm_mse -0.000024, 11/40`, `tm_ssim -0.000943, 10/40`, `grad_l1 +0.000018 CI95 > 0`).

## 2. Full `n=40` Table (`1280×720`, Frozen `512-spp` MC Ref)

| Method | `tm_mse ± CI95` | `hdr_mse` | `tm_ssim` | `grad_l1` | `e_ratio` | `f2f` | `max_hdr` | `total_ms` (mean / med / max) | `Unseen3` `tm`/`ssim` |
|---|---|---|---|---|---|---|---|---|---|
| `HighCov_KarisTAA` (`u4`) | `0.00297 ± 0.00092` | `0.3526` | `0.7103` | **`0.02644`** | `0.914` | **`0.00088`** | `29.7` | `35.99` (`31.00` / `94.16`) | **`0.00256`** / `0.6709` |
| `HighCov_LinTAA` (`u6`) | `0.00308 ± 0.00099` | `0.1995` | `0.7117` | `0.02647` | **`0.940`** | `0.00099` | `30.7` | `34.64` (`31.21` / `114.44`) | `0.00263` / `0.6717` |
| `HighCov_LinTAA_EnvBRDF` (`u7`) | `0.00305 ± 0.00094` | `0.1992` | `0.7108` | `0.02649` | `0.936` | `0.00099` | `30.6` | `35.52` (`30.80` / `103.49`) | `0.00266` / `0.6704` |
| `HighCov_LinTAA_EnvBRDF_Resp` (`u8`) | **`0.00293 ± 0.00093`** | **`0.1818`** | **`0.7129`** | `0.02646` | `0.935` | `0.00099` | `31.2` | `34.73` (`30.75` / `94.58`) | `0.00257` / **`0.6735`** |
| `Tiled_LinTAA_EnvBRDF_Resp` (`t8`, `0.28/0.30`) | `0.00299 ± 0.00095` | `0.1823` | `0.7089` | `0.02658` | `0.935` | `0.00103` | `31.4` | **`29.83`** (`26.91` / `118.06`) | `0.00265` / `0.6665` |
| `ReBLUR_Fixed_MIS` (`m17`, Karis) | `0.00339 ± 0.00113` | `0.3473` | `0.6951` | `0.02674` | `0.884` | `0.00100` | `32.4` | `31.27` (`30.08` / `77.40`) | `0.00313` / `0.6404` |
| `NBSRF5_NoShadowHead_HWRT` (`m10`, Karis) | `0.00372 ± 0.00129` | `0.3656` | `0.6890` | `0.02681` | `0.874` | `0.00098` | `31.9` | `30.80` (`27.45` / `84.99`) | `0.00342` / `0.6333` |
| `MullerNRC_SVGF_HWRT` (`m11`, Karis) | `0.00400 ± 0.00129` | `0.3765` | `0.6920` | `0.02685` | `0.868` | `0.00103` | `29.0` | `135.51` (`33.28` / `3884.98`) | `0.00365` / `0.6327` |
| `Null_BlindZero_V5` (`u8, 1.0`) | `0.00433 ± 0.00090` | `0.1914` | `0.6596` | `0.02689` | `0.921` | — | `31.1` | `40.73` (`28.45` / `254.21`) | `0.00503` / `0.6110` |
| `PureMC_EqualTime` (`4-spp`) | `0.02633 ± 0.00524` | `0.6141` | `0.3166` | `0.12270` | `1.000` | — | `99.6` | — | `0.03761` / `0.1779` |
| `PureMC_1spp` (`1-spp`) | `0.04997 ± 0.01142` | `2.4258` | `0.2396` | `0.13417` | `0.999` | — | `228.1` | — | `0.07286` / `0.1056` |

*(Clean `n=33` info-only subset excluding the 7 spike seeds `>50 ms`: `u8 = 0.00279 / hdr 0.1655 / ssim 0.7069 / e 0.937 / 31.38 ms [med 30.63]`; `t8 = 0.00285 / hdr 0.1659 / ssim 0.7017 / e 0.932 / 26.97 ms [med 27.02]`; `m17 = 0.00340 / hdr 0.3142 / ssim 0.6841 / e 0.881 / 29.34 ms [med 30.22]`.)*

## 3. Paired 10-Family Cluster Bootstrap (`B = 10,000`)

- **`u6 (LinTAA)` vs `u4 (KarisTAA)`:** **`hdr_mse -0.153057 CI95[-0.418394, -0.015541] (40/40, 10/10)`**, `tm_mse +0.000113 CI95[+0.000016, +0.000272] (8/40)`, `tm_ssim +0.001380 (24/40, u3=11/12)`, `grad_l1 +0.000034 (8/40)`.
- **`u7 (+EnvBRDF)` vs `u6 (LinTAA)`:** `tm_mse -0.000024 CI95[-0.000108, +0.000024] (11/40)`, `hdr_mse -0.000283 CI95[-0.000968, +0.000160] (10/40)`, `tm_ssim -0.000943 (10/40)`, `grad_l1 +0.000018 CI95[+0.000003, +0.000035] (12/40)` (**no benefit — dropped in `exp_035c`**).
- **`u8 (+Resp)` vs `u7`:** **`tm_mse -0.000121 (38/40, 9/10, u3=12/12, cat=4/4)`**, **`hdr_mse -0.017454 (39/40, 10/10)`**, **`tm_ssim +0.002115 (38/40, 9/10)`**, **`grad_l1 -0.000023 (35/40, 10/10)`** — `CI95` excludes 0 on ALL 4!
- **`u8` vs `u4 (KarisTAA)`:** **`hdr_mse -0.170794 (40/40, 10/10)`**, `tm_mse -0.000032 (28/40, CI crosses 0)`, `tm_ssim +0.002551 (32/40, u3=12/12, cat=4/4)`, `grad_l1 +0.000028 (17/40)`.
- **`u8` vs `ReBLUR_Fixed_MIS` (`m17`):** **`tm_mse -0.000459 CI95[-0.001026, -0.000005] (25/40, u3=12/12, cat=4/4)`**, **`hdr_mse -0.165485 CI95[-0.442414, -0.021693] (40/40, 10/10)`**, `tm_ssim +0.017751 CI95[-0.000255, +0.038177] (25/40, u3=12/12, cat=4/4)`, **`grad_l1 -0.000271 CI95[-0.000556, -0.000056] (31/40, u3=12/12, cat=4/4)`**, `total_ms +3.458 ms (9/40)`.
- **`u8` vs `NBSRF5` (`m10`):** **`CI95` excludes 0 on ALL 4 quality metrics** (`tm_mse -0.000787, 31/40`; **`hdr_mse -0.183790, 40/40`**; `tm_ssim +0.023851, 30/40`; `grad_l1 -0.000340, 30/40`).
- **`u8` vs `Muller-2021` (`m11`):** **`CI95` excludes 0 on ALL 4 quality metrics + speed** (`tm_mse -0.001069, 34/40`; **`hdr_mse -0.194700, 40/40`**; `tm_ssim +0.020893, 31/40`; `grad_l1 -0.000384, 31/40`; `total_ms -100.789 ms, 35/40` — mean inflated by `#33023` contention spike).
- **`u8` vs `Null_BlindZero_V5`:** **`CI95` excludes 0 on ALL 4 quality metrics** (`tm_mse -0.001397, 37/40`; `hdr_mse -0.009614, 34/40`; `tm_ssim +0.053321, 38/40`; `grad_l1 -0.000426, 39/40`).
- **`u8` vs `PureMC_EqualTime` (`4-spp`):** **`40/40, 10/10` on ALL 4 metrics** (`tm_mse -0.023397`, **`hdr_mse -0.432288`**, `tm_ssim +0.396287`, `grad_l1 -0.096240`).
- **`t8 (Tiled 0.28/0.30)` vs `m17`:** **`hdr_mse -0.164973 (40/40, 10/10)`**, `total_ms -1.437 ms (36/40, 9/10, CI crosses 0 due to #33022 spike)`.

## 4. Dynamic `SkinnedArena` 24f & `2048-spp` 10-Scene Diagnostic
- **`SkinnedArena 24f` (under heavy contention!):** `u8 = 0.000944 (hdr 0.021936, ssim 0.9027, grad 0.00716, f2f 0.00117, 372.29 ms)`, `t8 = 0.000948 (230.52 ms)`, `u4 = 0.001143 (926.94 ms)`, `m17 = 0.000969 (hdr 0.031189, ssim 0.9050, grad 0.00702, f2f 0.00108, 180.04 ms)`.
- **`2048-spp` 10-scene mean:** **`u8 = 0.00240 / hdr 0.1735 / ssim 0.8038 / e 0.950`**, `t8 = 0.00245 / 0.1738 / 0.7980 / 0.945`, `u6 = 0.00256 / 0.1901 / 0.8015 / 0.950`, `u4 = 0.00248 / 0.3437 / 0.7996 / 0.921`, `m17 = 0.00305 / 0.3430 / 0.7792 / 0.886`, `m10 = 0.00338 / 0.3602 / 0.7725 / 0.876`, `m11 = 0.00357 / 0.3683 / 0.7749 / 0.872`, `ref512_vs_2k = 0.00070 / 0.8202`. Highlight: **`CyberHallPBR #33005` `u8 = 0.00880 / hdr 0.969 / ssim 0.6798 / e 0.988` vs `m17 0.01282 / 2.211 / 0.5584 / 0.864` (`+0.1214` SSIM, `-56.2%` `hdr_mse`!)**.

## 5. Falsifier Verdict & Visual Notes (`7/7` `renders/*.png`)
1. **Falsifier 1 (`LinTAA` vs `KarisTAA`):** **PASSED** `hdr_mse` (`-0.153057, 40/40`, `0.1995 <= 0.250`), `e_ratio` (`0.940` in `[0.94, 1.02]`), and `CrytekSponza e_ratio = 0.80` (`u8 = 0.796`, `#33000 = 0.80`).
2. **Falsifier 2 (`EnvBRDF`):** **REFUTED** (`u7` vs `u6` CI crossed 0 on `hdr_mse`/`tm_mse`/`tm_ssim`, slightly worse `grad_l1`).
3. **Falsifier 3 (`u8` vs `m17/m10/m11`):** **PARTIAL / REFUTED** — passed `f2f = 0.00099 <= 0.0012`, beat `m10`/`m11` on all 4 metrics, beat `m17` on `tm_mse`/`hdr_mse`/`grad_l1`, **missed** `tm_ssim` CI vs `m17` by `0.000255` (`[-0.000255, +0.038177]`) and `tm_ssim = 0.7129 <= 0.720`.
4. **Falsifier 4 (`t8` vs `m17`):** **PARTIAL / REFUTED** — passed `hdr_mse` `40/40` and median `26.91 ms <= 27.5 ms`; missed `40/40` speed (`36/40` due to contention) and `e_ratio = 0.935 < 0.94`.
5. **Falsifier 5 (`SkinnedArena 24f` & `2048-spp`):** **PARTIAL / REFUTED** — `SkinnedArena 24f = 0.000944 > 0.00085` (beat `m17 0.000969`!), `2048-spp tm_ssim = 0.8038` (missed `0.805` by `0.0012`).
6. **Falsifier 6 (`Null_BlindZero_V5`):** **PASSED** (`CI95` excludes 0 on all 4 quality metrics!).
- **Visual inspection:** `CyberHallPBR` (`e=0.99, h=0.977, SSIM=0.6282`), `CathedralVault` (`e=0.99, h=0.177`, horizontal grout dashes & plinth cool tint gone!), `BotanicalAtrium` (`e=0.98`), `NordicFoundry` (`e=0.98`), and `CrytekSponza` (`e=0.80`, smooth curtain) all visibly approach `2048-spp` far closer than `m17`/`u4`; `BunnyTeapotGallery` still shows minor orange sparkle dots on the teapot belly; `SkinnedArena_DynamicFast` shows stronger golden pillar reflections than `m17` with slight ripple sparkle.

## 6. Next Step
Fix the missing `self.cu_eng.stream.synchronize()` in `rust/crates/nlo_vk/src/hybrid_gi.rs` (`dispatch_hwrt`) and run one clean, uncorrupted **`exp_035c_syncfix_final`** (`u4, u6, u8_no_envbrdf, t8_no_envbrdf, m17, m10, m11, Null_BlindZero_V5, PureMC`) to lock in race-free Phase 1 headline numbers before presenting Phase 1 completion & launching Phase 2 (NeDO bounded-conductance flux solver).
