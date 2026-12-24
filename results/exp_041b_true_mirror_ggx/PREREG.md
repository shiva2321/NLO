# Pre-Registration: `exp_041b_true_mirror_ggx`

**Date (UTC):** `2026-12-25`
**Parent Commit:** `7569fca` (`exp_041`)
**Status:** FROZEN before code edits and benchmark execution.

## 1. Claim (one sentence)
Replacing the legacy `alpha >= 0.012f` (`rough >= 0.1095`) GGX floor across all 8 sites in `tlas_trace.cu` with `alpha >= 0.001f` (`rough >= 0.0316`) — plus cancellation-safe `ggx_d_f` (`1e-18f` floor) and `cos2` sampling, behind runtime toggle `fast_opts & 1024` — allows 2-bounce Mirror PSR (`fast_opts & 256`) to beat non-PSR `Base_TrueGGX_u18` on `tm_mse` and `tm_ssim` against an unbiased true-mirror `2048-spp` reference (without altering `exp_041`'s frozen frosted-ref record).

## 2. Headline Task Metrics & Direction
- Primary quality: `tm_mse` (lower is better), `tm_ssim` (higher is better), `hdr_mse` (lower is better), `grad_l1` (lower is better) against **true-mirror (`alpha_min = 0.001f`) `2048-spp`, 6-bounce pure MC reference**.
- Energy conservation: `e_ratio = mean(pred) / mean(ref)` (closer to `1.0` is better).
- Speed: `gpu_only_ms` (lower is better, steady-state frames `32..47`).

## 3. Falsifiers (frozen in advance)
- **F1 (PSR vs Base under true mirror GGX):** REFUTED if `PSR_TrueGGX_u18` does NOT achieve lower mean `tm_mse` and higher mean `tm_ssim` than `Base_TrueGGX_u18` on mirror-bearing shots (`FireMirrorsRoom v0/v1/v2`) and on the full suite, OR if `mean(gpu_only_ms(PSR) - gpu_only_ms(Base)) > +1.0 ms`.
- **F2 (GGX numerical safety):** REFUTED if any rendered or reference image contains `NaN`/`Inf`, OR if `mean(TrueRef) / mean(OldRef)` falls outside `[0.85, 1.15]` on any diagnostic shot (`FireMirrorsRoom v0/v1/v2`, `CyberHallPBR`).
- **F3 (vs Equal-GGX Classical & BlindZero):** REFUTED if `PSR_TrueGGX_u18` fails to beat `ReBLUR_TrueGGX_m17` on `gpu_only_ms` and `hdr_mse`, OR fails to beat `Null_BlindZero_PSR_TrueGGX` on `tm_mse` and `tm_ssim`.

## 4. Frozen Protocol
- **Resolution & sweep:** `1280x720`, `48` frames (`avg_from = 32`), `warmup_frames = 12`, `steady_steps = 2`, `train_steps = 4`, `train_rays = 2048`, `lr = 0.016`, `ema_decay = 0.86`, `use_hwrt = True`, `dual_lobe = True`, `use_shadow_head = False`.
- **Shots (`n = 20`, matching `GEMINI.md §6` / `results_meta.py` `min_seeds = 20`):**
  - External `2048-spp`: `FireMirrorsRoom` views `v0..v4 (39000..39004)`, `ThinWallLanternLab v0 (39005)`, `AtelierStillLife v0..v2 (39010..39012)`, `LatticePavilion v0 (39015)`.
  - Internal `EXP25_FAMILIES` (`TEST_SEEDS_EXP25[:10]`): all `10` internal scene families at `2048-spp`, 6 bounces (`ref_seed = 960000 + seed`).
  - Old-vs-true reference comparison (`alpha_min = 0.012f` vs `0.001f`) recorded on `FireMirrorsRoom v0/v1/v2` and `CyberHallPBR (33005)`.
- **Pre-run note:** The initial `n=14` draft script threw `TypeError` in `write_results` before writing `results.json` (while smoke PNGs also caught textured `brass` triggering PSR, tightened from `0.08/0.25` to `0.05/0.75` prior to that run). Expanded external shots to `10` (`n = 20` total distinct seeds) and fixed `write_results(path, payload, meta)` before the recorded run.
- **Arms:**
  1. `Base_OldGGX_u18`: `gi_mode=19, unc_mode=18, tau_unc=1.0, fast_opts=127` (`alpha_min=0.012`).
  2. `Base_TrueGGX_u18`: `gi_mode=19, unc_mode=18, tau_unc=1.0, fast_opts=127|1024` (`alpha_min=0.001`).
  3. `PSR_TrueGGX_u18`: `gi_mode=19, unc_mode=18, tau_unc=1.0, fast_opts=127|256|1024`.
  4. `PSR_TrueGGX_u19`: `gi_mode=19, unc_mode=19, tau_unc=1.0, fast_opts=63|256|1024`.
  5. `ReBLUR_TrueGGX_m17`: `gi_mode=17, unc_mode=1, tau_unc=0.0, fast_opts=1024`.
  6. `Null_BlindZero_PSR_TrueGGX`: `gi_mode=19, unc_mode=18, tau_unc=1.0, blind_zero=True, fast_opts=127|256|1024`.
- **Implementation toggle:** `__device__ float g_ggx_alpha_min = 0.012f;` in `tlas_trace.cu`, updated via 1-thread `tlas_set_ggx_alpha_min_kernel(float)` only when `fast_opts & 1024` changes (or explicitly via `set_ggx_alpha_min(val)` for `render_pure_mc`). Legacy `exp_041` defaults stay bitwise preserved.
- **Note on sample count:** `n = 14` (`10` internal families + `4` external shots, `1` seed each) is below `20` seeds, so claims from `exp_041b` will be labeled `OBSERVED` (not `REPRODUCED`/`CONTROLLED`).
- **Tuning budget:** `0` parameter sweeps. One frozen run after smoke verification and visual inspection of `FireMirrorsRoom v0/v2` and `CyberHallPBR` PNGs.

## 5. Oracles & Controls
- No oracle inputs. Both real-time arms and `ReBLUR_TrueGGX_m17` receive the exact same `alpha_min = 0.001f` GGX math and are scored against the same `2048-spp` true-mirror reference.
- `Null_BlindZero_PSR_TrueGGX` zeroes neural cache output under identical ray/PSR configuration.
- `Base_OldGGX_u18` preserves direct comparability with `exp_041`.
