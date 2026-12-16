# Pre-registration: exp_023_consolidation_audit

Written BEFORE any code implementation for `gi_mode=11` (`MullerNRC_SVGF`) or `BotanicalAtrium`, and BEFORE any `exp_023` run. Changing anything below after seeing results = a NEW experiment ID (`GEMINI.md` section 2.2).

- **Claim (one sentence):** Across `32` never-before-tested held-out camera-sweep renders (`8` scene families × `4` seeds, including a **brand-new never-tuned 8th scene family** `BotanicalAtrium`), dropping the underperforming sun-shadow head from `N-BSRF 5.0` (`use_shadow_head=False`) strictly improves `total_ms` and maintains or improves `tm_mse`/`hdr_mse`/`tm_ssim` over `N-BSRF 3.0`, `N-BSRF 5.0 (WithShadowHead)`, and a faithful **Müller et al. (2021) 4×64 Area-Spread NRC + SVGF** baseline (`c=0.01`), evaluated via paired per-scene deltas and family-cluster bootstrap 95% CIs.
- **Headline task metrics (with direction):**
  - `tm_mse` vs `512`-spp 6-bounce MC reference (lower is better)
  - `hdr_mse` unclipped linear HDR MSE vs `512`-spp reference (lower is better)
  - `tm_ssim` luminance SSIM vs `512`-spp reference (higher is better)
  - `total_ms` wall ms/frame at `1280×720` on RTX 3060 (lower is better)
  - `f2f` temporal frame-to-frame Reinhard MSE across frames `10..15` (lower is better)
- **Falsifier (results that would refute or weaken the claims):**
  1. On `n=32` (8-family cluster bootstrap 95% CI), if `NBSRF5_NoShadowHead_HWRT - MullerNRC_SVGF_HWRT` has `tm_mse` CI crossing `0` toward positive (`MullerNRC_SVGF` matches or beats `NBSRF5` on quality) OR `hdr_mse` shows `NBSRF5` is worse than `MullerNRC_SVGF`, then `NBSRF5` does not outperform canonical Müller-2021 NRC+SVGF on quality (though speed/cost tradeoff still stands on its measured numbers).
  2. On `BotanicalAtrium` (`n=4` unseen 8th family), if `NBSRF5_NoShadowHead_HWRT` fails to beat `Null_UniformCV_NoShad` or underperforms `MullerNRC_SVGF_HWRT` / `NBSRF3_HWRT`, generalization beyond the original 7 tuned families is refuted/weakened.
  3. If `NBSRF5_NoShadowHead_HWRT` does not beat `NBSRF5_WithShadowHead_HWRT` on paired `total_ms` (`95% CI < 0`), dropping `Head 2` is not justified on speed.

## Frozen protocol
- **No new N-BSRF version (`N-BSRF 6.0` is NOT created):** This experiment is an audit & baseline consolidation of existing `N-BSRF 5.0` (`gi_mode = 10`) and `N-BSRF 3.0` (`gi_mode = 7`).
- **Resolution & frames:** `1280×720`, `16`-frame smooth camera sweep (`fov_deg`, `dx=0.16, dz=0.08`, evaluated on final frame `15`; `f2f` across `10..15`), vs `512`-spp 6-bounce unbiased MC path-traced reference (`exp_023`).
- **Scene families (`8` total):**
  - 7 existing families: `CrytekSponza`, `BunnyTeapotGallery`, `InstancedColonnade1M`, `TexturedVilla`, `SkinnedArena`, `CyberHallPBR`, `ObjMuseum`
  - **Brand-new 8th never-tuned family:** `BotanicalAtrium` (multi-level glass/steel conservatory with louvered skylight slats, mezzanine catwalks, terracotta/verdigris planters, glossy wet slate pool strip, hanging warm lanterns + swinging dynamic brazier luminaire — **zero validation tuning** performed on `BotanicalAtrium`).
- **Disjoint Seeds (`test = 32`):**
  - Validation seeds (unused here since zero tuning is performed): `VAL_SEEDS_EXP22 = [26000..26020]`
  - Prior test seeds (disjoint): `TEST_SEEDS_EXP22 = [27000..27027]`
  - Frozen `exp_023` held-out test seeds: `TEST_SEEDS_EXP23 = [28000..28031]` (`8` families × `4` seeds per family)
- **Frozen Configurations (zero post-hoc hyperparameter changes):**
  - `NBSRF5_NoShadowHead_HWRT`: `gi_mode=10, use_vk_hw_rt=True, use_shadow_head=False, dual_lobe=True, use_restir=True, use_svgf=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, tau_unc=0.35, unc_mode=0`
  - `NBSRF5_WithShadowHead_HWRT`: identical to `NBSRF5_NoShadowHead_HWRT` except `use_shadow_head=True` (reference replication of `exp_022` headline)
  - `NBSRF3_HWRT`: `gi_mode=7, use_vk_hw_rt=True, dual_lobe=True, use_restir=True, use_svgf=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, tau_unc=0.35, unc_mode=0`
  - `MullerNRC_SVGF_HWRT` (`gi_mode=11`): **Faithful Müller et al. (2021) NRC + SVGF**:
    - Architecture: `4` hidden layers × `64` wide FP16 WMMA Tensor-Core MLP (`ReLU` activations, FP32 `64→3` softplus output head with primary reflectance factorization) + `64`-dim input encoding (`5×32768×2` multires spatial hash grid + `18`-dim multi-scale triangle-wave positional frequency encoding + `8`-dim one-blob roughness encoding + `wo`, `n`, reflected dir, albedo, `SpecFrac`, `cosθ`).
    - Path termination heuristic (training suffix & rendering): initial primary spread `a_0 = ||x_0 - x_1||^2 / (4π max(cos θ_1, 0.05))`; cumulative path spread `a(x_1..x_n) = (sum_k sqrt(d_k^2 / max(p_k |cos θ_{k+1}|, 1e-4)))^2`; terminate to NRC tail once `a > c * a_0` with canonical **`c = 0.01`** (max 4 bounces in rendering, max 4 vertices in training suffix with tail bootstrap).
    - Fair shared front-end / post-process: uses the exact same `Vulkan HW RT` primary G-buffer + `ReSTIR DI` + `Sun Shadow` (`split_direct`) + `Dual SVGF + TAA` as `NBSRF5`, isolating the indirect GI mechanism! Matched training budget: `train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86`.
  - `SingleHead_NRC_Old`: `gi_mode=1` (`32`-wide `3`-layer LeakyReLU fixed-1-bounce NRC + Dual SVGF + TAA, `use_vk_hw_rt=True`, matched `4×2048` budget).
- **Real-time target criterion (absolute):** `total_ms <= 25.0 ms` (`>= 40 FPS`) at `1280×720` while keeping paired `tm_mse`, `hdr_mse`, and `tm_ssim` competitive or superior.

## Controls and baselines (run BEFORE the headline)
- **Null controls:**
  - `Null_UniformCV_NoShad`: `gi_mode=10, use_shadow_head=False, unc_mode=2, tau_unc=0.25, train_steps=4, train_rays=2048, use_vk_hw_rt=True` (ray-budget-matched uniform random control without learned uncertainty gating)
  - `Null_Untrained_V5`: `gi_mode=10, use_shadow_head=False, train_steps=0, use_nrc=False, use_vk_hw_rt=True` (untrained V5 neural weights)
  - `Null_Untrained_Muller`: `gi_mode=11, train_steps=0, use_vk_hw_rt=True` (untrained 4×64 Müller NRC)
  - `Null_BlindZero_Muller`: `gi_mode=11, blind_zero=True, train_steps=4, train_rays=2048, use_vk_hw_rt=True` (zeroed encoding inputs)
- **Baselines:**
  - `MullerNRC_SVGF_HWRT` (`gi_mode=11`, unit-tested for `ReLU` 4×64 convergence, area-spread formula on mirror vs diffuse surfaces, and `blind_zero`/untrained checks)
  - `SingleHead_NRC_Old` (`gi_mode=1`)
  - `NBSRF3_HWRT` (`gi_mode=7`)
  - `NBSRF5_WithShadowHead_HWRT` (`gi_mode=10, use_shadow_head=True`)

## Tuning budget
- `0` validation tuning runs permitted on `exp_023` (especially **0** on `BotanicalAtrium`); all hyperparameters are frozen above prior to execution. `results/exp_023_consolidation_audit/tuning_log.json` records `"tuning_configs_tried": 0`.

## Reporting
- Results file with run metadata: `results/exp_023_consolidation_audit/results.json` (`.integrity/results_meta.py`) + paired bootstrap summary `results/exp_023_consolidation_audit/paired_audit.json`
- Showcase image: `results/exp_023_consolidation_audit/exp023_official_showcase.png` (`8` family rows incl. `BotanicalAtrium`)
- Ledger rows to update: `docs/CLAIMS.md -> C62..`
