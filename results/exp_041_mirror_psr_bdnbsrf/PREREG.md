# Pre-Registration: `exp_041_mirror_psr_bdnbsrf`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_041_mirror_psr_bdnbsrf`
**Status:** FROZEN **before** editing any `exp_041` kernel or running any `exp_041` benchmark.
**Parent Commit:** `1b3ef1a` (`exp_040b`)

---

## 1. Root-Cause Diagnostics & Claim

Two verified root causes explain `exp_039b`'s remaining defects on `FireMirrorsRoom`:
1. **Right tilted mirror (`pr = 0.035, pm = 1.0`) confetti:** `sample_ggx_spec_only` (`tlas_trace.cu:755`) clamps `alpha = max(rough^2, 0.012)` (effective `rough >= 0.11`), while `kpcn_wmma.cu` skips spatial filtering on mirrors (`rough < 0.055/0.12`). Single-sample mirror rays shatter small bright emitters (`fire_core`) into sparse orange fireflies across every real-time arm (`m17`, `u9`, `u18`, `u19`).
2. **Dark corners `v1 (#39001)` & `v2 (#39002)` (`e_ratio = 0.609 / 0.723`):** Our bounce audit (`task-11857`) proved `1b = 0.454/0.508`, `2b = 0.719/0.677`, `3b = 0.893/0.862`, `6b = 1.000`, and `u18(48f)` matched `1b–2b` (`0.723/0.609`, worse than `BlindZero 0.685` on `v2`!) because `tlas_collect_v5_train_kernel` shoots 100% of training paths from the **camera**, so when the camera faces a dark corner away from the fireplace, `N-BSRF` rarely sees the hidden emitter.

- **Claim (one sentence):** Adding **general-purpose 2-bounce Mirror Primary Surface Replacement (PSR, `rough < 0.08 && spec_frac > 0.25`, `fast_opts & 256`)** eliminates sharp-mirror emitter confetti on `FireMirrorsRoom v0` (and stays quality-neutral or better on `TEST_SEEDS_EXP25`), and adding **general-purpose Bidirectional Emissive-Seeded Online Training (`BD-NBSRF`, `25%` of `collect_v5_train` paths seeded from the scene's emissive alias table, `fast_opts & 512`)** raises dark-corner enclosed-room `e_ratio` (`FireMirrorsRoom v1/v2`) and improves multi-bounce interior quality (`CrytekSponza`) with zero offline data and zero per-scene tuning.

---

## 2. Sub-Experiments & Frozen Arms

### Part A — `exp_041a` (`2×2` `NoSplit` vs `FixedEMA` Decoupling Probe on `VAL_SEEDS_EXP25`, `n = 10`, `48f`, `2048-spp` ref)
- `Split_Resp (u9)`, `Split_FixedEMA (u4)`, `NoSplit_Resp (u20)`, `NoSplit_FixedEMA (u18)` (`fo = 63`, `W12_s2`).

### Part B — `exp_041` Frozen Benchmark (`TEST_SEEDS_EXP25` `n = 40 × 48f` + `10×2048-spp` + `SkinnedArena 24f` + `exp_039b` ext `n = 20 × 48f @ 2048-spp`)
1. `Base_u18` (`Opt40b_u18_W12_s2_Chkr`, `fo = 127`)
2. `Base_u19` (`Opt40b_u19_W12_s2`, `fo = 63`)
3. `PSR_u18` (`fo = 127 | 256 = 383`)
4. `BD_u18` (`fo = 127 | 512 = 639`)
5. `PSR_BD_u18` (`fo = 127 | 256 | 512 = 895`)
6. `PSR_BD_u19` (`fo = 63 | 256 | 512 = 831`)
7. `PSR_BD_T9` (`tau = 0, fo = 127 | 256 | 512 = 895`)
8. `ReBLUR_Fixed_MIS` (`m17, fo = 0`)
9. `Null_BlindZero_PSR_u18` (`fo = 383, blind_zero = True`)

- **Tuning budget:** `0`. **Oracles / Offline data:** `0`.
- **Visual outputs (local only, never committed):** `results/exp_041_mirror_psr_bdnbsrf/renders/FireMirrorsRoom_v{0,1,2}_compare.png` (`2048-spp` vs `Base_u18` vs `PSR_u18` vs `PSR_BD_u18`).

---

## 3. Falsifiers (Frozen)

1. **F1 (Mirror PSR `PSR_u18` vs `Base_u18`):** **REFUTED** if on `FireMirrorsRoom v0 (#39000)` visual inspection still shows orange confetti across the right tilted mirror, OR if `n = 40` `tm_mse` regresses `>= 2.0%`, OR `tm_ssim` drops `>= 0.004`, OR `gpu_only_ms` overhead exceeds `+1.0 ms`.
2. **F2 (`BD-NBSRF` `BD_u18` vs `Base_u18`):** **REFUTED** if `FireMirrorsRoom v1/v2` mean `e_ratio` fails to improve by `>= +0.05` (target moving `0.609/0.723` toward `>= 0.72+`), OR if `n = 40` `tm_mse` regresses `>= 2.0%` or `tm_ssim` drops `>= 0.004`.
3. **F3 (`PSR_BD_u18` / `PSR_BD_u19` combined & baselines):** Report honestly whether `PSR_BD_u18` beats `ReBLUR_Fixed_MIS (m17)` on all 4 quality metrics + speed (`n = 40`, `CI95` excl. `0`) and beats `Null_BlindZero_PSR_u18` on `tm_mse`/`tm_ssim`/`grad_l1` (`n = 40`, `>= 36/40`).
4. **F4 (`exp_041a` decoupling):** Report exact `2×2` main effects & interaction without altering `exp_041` arms.
