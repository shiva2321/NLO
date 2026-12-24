# Pre-Registration: `exp_042_path_b_nvc`

**Date (UTC):** `2026-12-25`
**Parent Commit:** pending `exp_041b` commit
**Status:** FROZEN before implementing `hash_nvc.cu` and running any experiment.

## 1. Claim (one sentence)
Path B — an online, zero-offline-data Neural Visibility Cache (`NVC`: `640 KB` L2-resident multi-res spatial+directional+distance hash grid + `16 -> 16 -> 1` ReLU MLP trained online via AdamW with BCE loss on traced HWRT shadow rays) used as an unbiased control variate (`V_est = V_hat + (V_ray - V_hat) / p`, `p = p_min + (1 - p_min) * 4 * V_hat * (1 - V_hat)`) on compacted ReSTIR spatial shadow rays (`rs_vk`) and multi-bounce NEE shadow rays (`mb_sh`) — reduces real HWRT shadow ray count and GPU frame time versus `PathA_u18_CompactRS` while strictly outperforming a ray-budget-matched `Null_NVC_UniformSkip` control and `Null_NVC_Untrained` control on quality.

## 2. Headline Task Metrics & Direction
- Speed: `gpu_only_ms` (lower is better, steady-state frames `32..47`), plus logged `rs_keep_frac` and `mb_sh_keep_frac` (real ray replacement fraction).
- Quality: `tm_mse` (lower), `hdr_mse` (lower), `tm_ssim` (higher), `grad_l1` (lower), `e_ratio` (closer to `1.0`), `f2f` (lower), `Dyn24f` `tm_mse` (lower).
- Primary reference: frozen `512-spp` 6-bounce suite (`n = 40`, `TEST_SEEDS_EXP25`), `2048-spp` 10-family internal diagnostic, `SkinnedArena 24f`, and `exp_039b` external `2048-spp` suite (`n = 20`), all using true-mirror GGX (`fast_opts & 1024`, `alpha_min = 0.001f`).

## 3. Falsifiers (frozen in advance)
- **F1 (Real Speedup over Compacted Path A):** REFUTED if `PathB_NVC_Both` does NOT achieve strictly faster `gpu_only_ms` (paired 10-family bootstrap `95% CI` upper bound `< 0.0 ms`) than `PathA_u18_CompactRS` while keeping `|Δtm_mse| <= 3%` and `|Δe_ratio| <= 0.02`.
- **F2 (Beats Ray-Budget-Matched `Null_NVC_UniformSkip`):** REFUTED if `PathB_NVC_Both` fails to beat `Null_NVC_UniformSkip` (same average shadow ray keep rate) on `tm_mse` and `tm_ssim` (paired 10-family bootstrap `95% CI` excluding `0`).
- **F3 (Online Learning Beats Untrained Init & Hash-Only Check):** REFUTED if `PathB_NVC_Both` does NOT beat `Null_NVC_Untrained` (frozen random init, fixed `p_min` test mode or logged keep-rate) on `tm_mse` / `hdr_mse`, OR report honestly if `Null_NVC_HashOnly` (plain hash mean without MLP) matches or beats the MLP.
- **F4 (Dynamic Stability):** REFUTED if `PathB_NVC_Both` degrades `SkinnedArena 24f` `tm_mse` by `> +10%` vs `PathA_u18_CompactRS`.
- **F5 (vs Classical `ReBLUR_Fixed_MIS` & `Null_BlindZero`):** Report paired deltas vs `m17` (`fast_opts = 1024`) and `Null_BlindZero_u18` (`fast_opts = 127 | 1024`).

## 4. Frozen Protocol
- **Resolution & schedule:** `1280x720`, `48` frames (`avg_from = 32`), `warmup_frames = 12`, `steady_steps = 2`, `train_steps = 4`, `train_rays = 2048`, `lr = 0.016`, `ema_decay = 0.86`, `use_hwrt = True`, `dual_lobe = True`, `use_shadow_head = False`, `fast_opts & 1024` (`alpha_min = 0.001f`).
- **NVC architecture (`hash_nvc.cu`, `nvc_mode` in `AaaGiConfig`):**
  - `NVC_POS_LVLS = 4` (`res = {8, 16, 32, 64}`, `T = 16384`, `F = 2` → `8` dims, `512 KB`).
  - `NVC_DIR_LVLS = 2` (`(pos_cell, oct_dir, log_dist)`, `T = 8192`, `F = 2` → `4` dims, `128 KB`).
  - Analytic features: `(wi.x, wi.y, wi.z, log1p(min(dist, 50.0)) * 0.25)` (`4` dims).
  - MLP: `16 -> 16 (ReLU) -> 1 (logit -> sigmoid)` (`289` params, final bias `0.0` so cold-start `V_hat ≈ 0.50` → `p ≈ 1.0`).
  - Online training: `16,384` reservoir-sampled traced shadow rays/frame (`rs_vk` + `mb_sh`), `1` AdamW step/frame (`lr = 0.015`, unweighted BCE gradient `V_hat - V_ray`).
  - Minimum ray trace probability: `p_min = 0.30` (control variate variance floor, `V_est = V_hat + (V_ray - V_hat) / p`).
  - Note: negative `V_est` clamping policy is frozen at smoke time (`V_est = clamp(V_est, 0.0, 4.0)` only if smoke shows ringing? No — freeze **before** test: test raw unbiased `V_est` in `mb_sh` atomicAdd and `max(V_est, 0.0)`? Better: in `PREREG`, freeze **signed unbiased `V_est`** through `ReSTIR` and `mb_sh` directly into `kpcn_wmma`, which preserves signed residuals; if `smoke` reveals negative ringing, document any change in a revised `PREREG` addendum before running test!).
- **Arms:**
  1. `PathA_u18_Base`: `fo = 127 | 1024`, `nvc_mode = 0` (exact `exp_041b` anchor).
  2. `PathA_u18_CompactRS`: `fo = 127 | 1024`, `nvc_mode = 1` (compacted `rs_vk`, `100%` active rays traced).
  3. `PathB_NVC_RS`: `fo = 127 | 1024`, `nvc_mode = 2` (NVC CV on `rs_vk` only).
  4. `PathB_NVC_Both`: `fo = 127 | 1024`, `nvc_mode = 3` (NVC CV on `rs_vk` + `mb_sh`).
  5. `PathB_NVC_T9`: `fo = 127 | 1024`, `tau_unc = 0.0`, `nvc_mode = 3` (max-FPS tiled Path B).
  6. `Null_NVC_UniformSkip`: `fo = 127 | 1024`, `nvc_mode = 4` (uniform skip matching `PathB`'s measured `VAL` keep-rate, `V_hat = 0`, `V_est = V_ray / p_uni`).
  7. `Null_NVC_Untrained`: `fo = 127 | 1024`, `nvc_mode = 5` (frozen init weights, zero AdamW updates).
  8. `Null_NVC_HashOnly`: `fo = 127 | 1024`, `nvc_mode = 6` (plain multi-res EMA hash visibility table without MLP, same `p_min`).
  9. `ReBLUR_Fixed_MIS`: `gi_mode = 17, unc_mode = 1, tau_unc = 0.0, fo = 1024, nvc_mode = 0`.
  10. `Null_BlindZero_u18`: `blind_zero = True, fo = 127 | 1024, nvc_mode = 0`.
- **Tuning budget:** `1` quick `VAL_SEEDS_EXP25[:4]` check to freeze `p_uni` (for `Null_NVC_UniformSkip`) and verify smoke PNGs + zero NaNs + keep-rate before the single frozen test run.

## 5. Oracles & Controls
- No oracle inputs. `NVC` learns exclusively from real HWRT shadow ray outcomes already traced on the current/previous frames.
- `Null_NVC_UniformSkip`, `Null_NVC_Untrained`, `Null_NVC_HashOnly`, and `Null_BlindZero_u18` run in the same script on identical seeds and references.
