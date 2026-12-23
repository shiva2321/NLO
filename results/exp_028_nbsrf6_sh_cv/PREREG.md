# Pre-Registration: `exp_028_nbsrf6_sh_cv`

**Date (UTC):** 2026-12-20
**Experiment ID:** `exp_028_nbsrf6_sh_cv`
**Status:** FROZEN before implementation tuning and held-out test runs.
**Integrity rule:** Zero offline trained weights, zero synthetic training datasets, zero RGB hallucination, zero tuning on `TEST_SEEDS_EXP25` or unseen families (`BotanicalAtrium`, `NordicFoundry`, `CathedralVault`). All numbers reported from script outputs only.

## 1. Motivation (Measured Diagnostics Prior to Pre-Registration)

Diagnostic runs on `CrytekSponza #33000` (vs `1024-spp` MC ref: `all=0.1689, curt=0.1476, vault=0.2935, floor=0.3096`), `CyberHallPBR #33005`, `BotanicalAtrium #33007`, and `CathedralVault #33009` identified four concrete bottlenecks in `N-BSRF 5.0` (`gi_mode = 10`) and `ZeroData_ReBLUR_Fixed` (`gi_mode = 17, unc_mode = 1`):

1. **Severe under-training from slow SW BVH path collection:** Increasing `train_steps` from `4` to `12` (`lr=0.016, ema=0.86`) improved **all 4/4 scenes** (`m10`: Sponza `0.00303 -> 0.00264`, `-12.9%`, SSIM `0.5792 -> 0.6107`; CyberHall `0.01499 -> 0.01277`, `-14.8%`; Botanical `0.00374 -> 0.00305`, `-18.4%`; Cathedral `0.00264 -> 0.00225`, `-14.8%`; `m17`: `-10.5%` to `-15.5%`), but cost `13.7–21.9 ms` solely because `tlas_collect_v5_train_kernel` re-traces software BVH rays 12× per frame while discarding ~400k+ live Vulkan HWRT bounce rays/frame.
2. **Isotropic control-variate directional variance floor:** `Head 0` predicts hemispherical irradiance `E_diff(x)` independent of ray direction `wi_d`, so `(l_known(wi_d) - E_diff(x)) / p_d` retains full directional sky-vs-wall variance even for an exact cache.
3. **Bilateral luma-stopping darkening & asymmetric clamping:** On `CrytekSponza`, `m10_s4_nosvgf` (`0.1736`, floor `0.3384`, `p99=2.61`) drops to `0.1217` (`-29.9%`, floor `0.1815`) after `SVGF` and `0.1222` after `ReBLUR`. Synthetic heavy-tailed 1-spp test (`80%` at `0.10`, `20%` at `1.10`, true mean `0.3000`) reproduced `-14.2%` energy destruction (`0.2575`, `p99=0.304`) solely from `exp(-|l_p - l_q| / sigma_l)` à-trous weighting.
4. **Dead high-resolution hash levels & noisy relative-L2 denominator:** `max_hash_levels=5` matched `max_hash_levels=3` to 4 decimals (`0.00304` vs `0.00304`) under the simple XOR hash into `T=32768`, and `1 / (pred^2 + 0.01f)` amplifies gradients `~96×` in dark regions.

## 2. One-Sentence Claim

`NBSRF6_SH2_EC` (`gi_mode = 18`: online `N-BSRF 6.0` combining Vulkan HWRT live diffuse sample harvesting + persistent GPU ring replay for fast multi-step WMMA optimization, a zero-extra-ray 2nd-order linear Spherical Harmonics directional control variate `SH2-CV`, prime spatial hashing, stabilized relative-L2 loss, and an energy-conserving ReBLUR filter) reduces **both** raw pre-filter diffuse variance/MSE (via `SH2-CV` + replay) **and** full-pipeline `tm_mse` / `hdr_mse` / `tm_ssim` against `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), and `ZeroData_ReBLUR_Fixed` (`m17`) at `<= 28.0 ms` (`1280×720`) with zero offline training data.

## 3. Headline Metrics & Direction

- **Primary task metric (full pipeline):** `tm_mse` vs `512-spp` 6-bounce MC reference on `TEST_SEEDS_EXP25` (`n = 40`, `10` families × `4` seeds @ `1280×720`, 16-frame sweep) — **lower is better**.
- **Co-primary neural-engine metric (Path B core test):** Raw pre-denoiser (`use_svgf=False`) `tm_mse`, `hdr_mse`, and `tm_ssim` comparing `SH2-CV + Replay` (`m18, unc=5`) vs `SH0 + Replay` (`m18, unc=7`) and `N-BSRF 5.0` (`m10, use_svgf=False`) — **lower MSE / higher SSIM is better**.
- **Secondary metrics:** `tm_ssim` (higher), `hdr_mse` (lower), `grad_l1` (lower), `total_ms` (lower, incl. D2H readback), `f2f` (lower), `Unseen3` (`BotanicalAtrium`, `NordicFoundry`, `CathedralVault`, `n = 12`), mean-luminance energy ratio (`mean / ref_mean`, closer to `1.00`), and 24-frame dynamic `SkinnedArena` stress test.

## 4. Falsifiers (Any Fail => Report `REFUTED` in `docs/CLAIMS.md`)

1. **Falsifier 1 (SH-CV Raw Neural Variance Reduction):** Claim that `SH2-CV` improves the online neural engine is **REFUTED** if paired 10-family bootstrap `NBSRF6_SH2_RawCV - NBSRF6_SH0_RawCV` has `95% CI` covering `>= 0` on **both** `raw tm_mse` and `raw hdr_mse`.
2. **Falsifier 2 (HWRT Harvest + Replay Efficiency):** Claim that HWRT harvesting + replay beats `4×2048` SW training is **REFUTED** if `NBSRF6_SH2_EC` fails to beat `NBSRF6_SH2_NoReplay` on `tm_mse` (or fails to run faster at equal/better `tm_mse`).
3. **Falsifier 3 (Full-Pipeline Superiority vs Baselines):** Claim that `NBSRF6_SH2_EC` supersedes prior real-time zero-data systems is **REFUTED** if paired 10-family bootstrap `95% CI` fails to stay strictly `< 0` on `tm_mse` vs `MullerNRC_SVGF_HWRT` (`m11`), `NBSRF5_NoShadowHead_HWRT` (`m10`), **and** `ZeroData_ReBLUR_Fixed` (`m17, unc=1`).
4. **Falsifier 4 (Speed & Energy Conservation):** Speed target is **REFUTED** if mean `720p total_ms > 28.0 ms`. Energy-conservation fix is **REFUTED** if `CrytekSponza` mean ratio (`mean / ref_mean`) fails to improve substantially over `0.72` (`m10`/`m17`).
5. **Falsifier 5 (Null Controls):** Any claim fails if `NBSRF6_SH2_EC` fails to strictly beat `Null_Untrained_V6`, `Null_BlindZero_V6`, `PureMC_EqualTime`, and `PureMC_1spp`.

## 5. Frozen Protocol

- **Engine / Resolution:** `RustAaaGiEngine` with Vulkan HWRT (`use_vk_hw_rt=True`), `1280×720`, 16-frame Halton camera sweep (`dx=0.14, dz=0.06`), `dual_lobe=True`, `use_shadow_head=False`, zero offline `.bin` weights.
- **Disjoint Splits:**
  - **Validation (tuning ONLY):** `VAL_SEEDS_EXP25` (`n = 21`, `7` legacy families × `3` seeds: `29000–29020` disjoint from test; never includes `BotanicalAtrium`, `NordicFoundry`, or `CathedralVault`).
  - **Held-out Test (frozen, 1 run):** `TEST_SEEDS_EXP25` (`n = 40`, `10` families × `4` seeds, identical seed list to `exp_025`/`exp_026`/`exp_027`).
  - **Reference:** `512-spp`, 6-bounce MC (`render_pure_mc`, `use_alias_table=True`, disjoint seed `330000 + seed`) for apples-to-apples comparison across `exp_025–028`; plus a supplemental `1024-spp` `CrytekSponza` check (`#33000–#33003`) to verify noise-floor sensitivity.
- **Dynamic Stress Test:** 24-frame fast-motion `SkinnedArena` (`dt=0.12`, seed `#34004`, `1280×720`).
- **Statistics:** Paired per-scene deltas with 10-family cluster bootstrap (`B = 10,000`, seed `20261220`) reporting mean, SD, 95% CI, min, max, win counts (`x/40`, `x/10` families, `x/12` `Unseen3`, `x/4` `CathedralVault`).

## 6. Oracles & Controls

- **Oracles:** None (zero ground-truth labels, zero offline scene data, zero pre-trained weights).
- **Baselines (re-run in the same script on identical seeds):** `NBSRF5_NoShadowHead_HWRT` (`m10`), `MullerNRC_SVGF_HWRT` (`m11`), `ZeroData_ReBLUR_Fixed` (`m17, unc=1`), `PureMC_1spp`, `PureMC_EqualTime`.
- **Ablations (isolating each component):** `NBSRF6_SH0_EC` (no SH), `NBSRF6_SH1_EC` (linear SH1), `NBSRF6_SH2_NoReplay` (4×2048 SW training), `NBSRF6_SH2_OldReBLUR` (exp_027 ReBLUR filter), `NBSRF6_SH2_RawCV` (no spatial/temporal denoiser), `NBSRF6_SH0_RawCV` (no SH, no denoiser).
- **Null Controls:** `Null_Untrained_V6`, `Null_BlindZero_V6`.

## 7. Tuning Budget (Validation Only)

Maximum **12 configurations** evaluated strictly on `VAL_SEEDS_EXP25` (`n = 21` or representative subset logged to `tuning_log.json`, plus final selected config verified on full `n = 21` validation set) covering:
- `train_steps` (e.g. `8, 12, 16`), `lr` (`0.012, 0.016, 0.024`), `ema_decay` (`0.82, 0.86, 0.90`)
- `eps_rel_l2` (`0.01, 0.04`) / `replay_cap` (`16384, 32768`) / `ec_luma_k` (`filter` energy conservation strength)
- **Zero** architecture or hyperparameter changes after seeing `TEST_SEEDS_EXP25` results.
