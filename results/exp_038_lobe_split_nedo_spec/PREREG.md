# Pre-Registration: `exp_038_lobe_split_nedo_spec`

**Date (UTC):** 2026-12-24
**Experiment ID:** `exp_038_lobe_split_nedo_spec`
**Status:** FROZEN **before** modifying CUDA kernels, tuning, or running `exp_038`. Changing any constant, loss, metric, split, architecture, or falsifier below after seeing results requires a new experiment ID (`GEMINI.md` §2.2).
**Parent Checkpoint:** `cc64501` (`exp_037_nedo_flux_solver`, [SUMMARY.md](../exp_037_nedo_flux_solver/SUMMARY.md))

---

## 1. Motivation from `exp_037` (Exact Measured Diagnosis)

`exp_037_nedo_flux_solver` revealed three concrete mechanisms:
1. **Diffuse under-diffusion & zero-self oscillation:** `cap_fixed8` (`gamma = 0.125`) left `self = 0.628` on `k = 2` (vs `H9` `0.251`) and `self = 0.85` on curved/bumped normals (`nd^64 = 0.3`, vs `H9` `0.45`), causing salt-and-pepper grain across all 7 diffuse-dominated families (`tm_ssim 0.6975 vs 0.7198`, `grad_l1 0.02803 vs 0.02640`). Meanwhile `cap_symnorm` (`c_raw / max(1, S_p, S_q)` with `gamma = 0.5`) gave **`self = 0.0`** on flat walls and `~0.04` on 1D flutes — producing high-frequency checkerboard/alternation oscillation (eigenvalue `-0.92` on 1D flutes!).
2. **Specular symmetric-flux win:** Across all 3 specular/wet-metal families, `H10` beat `H9` on **all 3 metrics** (`BunnyTeapotGallery`: `tm -20.3%, hdr -14.4%, ssim +0.0018`; `CyberHallPBR`: `-8.4%, -15.3%, +0.0021`; `SkinnedArena`: `-16.1%, -9.1%, +0.0056`), beat `H9` on `SkinnedArena 24f` (`0.000826` vs `0.000946`, `-12.6%`), and cut 40-scene `hdr_mse` by **`-11.73%`** (`9/10` families; `2048-spp` `-11.37%`). Note honestly that `H11_Null_NeDO_FrozenInit` captured most of the HDR delta (`0.1587` vs `0.1585`), while online learning (`H10 - H11`, `T10 - T11`) improved `tm_mse`, `grad_l1`, and (on `T10`) `hdr_mse` and `tm_ssim`.
3. **Training-launch overhead (`+3.52 ms` even at `n_tiles = 1`):** `u10_h8_f8_t4 = 4.490 ms` vs `u10_h8_f8_t1 = 4.094 ms` vs `u9 = 0.966 ms` on `CyberHallPBR`, proving per-frame `921,600`-pixel target scatter + `~20` `memset_zeros` + `~30` sequential launches dominated over tile compute.

---

## 2. Claim, Headline Metrics, and Falsifiers

- **Claim (one sentence):** Inside the frozen Phase 1 `unc_mode = 9` pipeline (unchanged HWRT `MB3` tracing, `N-BSRF 5.0` primary-hit $\hat{C}$, responsive temporal reprojection, Split-Residual recomposition, and linear-HDR TAA), replacing the spatial residual filter with a zero-offline-data **lazy-symmetric / lobe-split NeDO flux solver** (`cap_lazy_sym` `c_pq = w_pq / (1 + max(S_p, S_q))` and/or `H9` diffuse + online-learned symmetric NeDO specular, amortized `train_every ∈ {2, 4}`) eliminates `exp_037`'s diffuse grain while preserving its specular/HDR gains, beats `H9_Phase1_Anchor` on paired `tm_mse`, `hdr_mse`, and `tm_ssim` (or `>= 2/3` primary metrics + `hdr_mse`, third non-regressing), beats `FrozenInit` online (`tm_mse`, `grad_l1`), holds `e_ratio >= 0.945`, `f2f <= 0.0011`, `SkinnedArena 24f <= 0.00090`, `2048-spp tm_ssim >= 0.8052`, and adds **`<= +0.50 ms` mean `solver_ms`** over `H9` (charging every amortized training frame linearly — NOT hiding spikes in median!).
- **Headline task metrics (direction):** `tm_mse` (↓), `hdr_mse` (↓), `tm_ssim` (↑), `grad_l1` (↓), `e_ratio` (→ `1.0`), `f2f` (↓).
- **Timers (all mandatory, charged honestly):**
  1. `solver_ms` (**mean** across measured frames `fi >= 4`, includes all training spikes!) + `solver_ms_med` + separate `train_frame_solver_ms` and `infer_frame_solver_ms`.
  2. `gpu_only_ms` (CUDA event excluding `readback_hdr` D2H).
  3. `total_ms` (wall-clock continuity).
- **Falsifiers:**
  1. **Falsifier 1 (Beats `Phase1_Anchor` at `H` / `T` budget):** **REFUTED** if `H13_NeDO38_Online` fails paired 10-family cluster-bootstrap `95% CI` excl. `0` favorable on **`>= 2` of `{tm_mse, hdr_mse, tm_ssim}`** with none of `{tm_mse, hdr_mse, tm_ssim, grad_l1}` strictly worse (`CI95` excl. `0` unfavorable), **OR** `mean solver_ms` exceeds `H9_mean_solver_ms + 0.50 ms`, **OR** `e_ratio < 0.945`, **OR** `f2f > 0.0011`.
  2. **Falsifier 2 (Online NeDO learning vs. `FrozenInit`):** **REFUTED** if `H13` fails paired `95% CI` excl. `0` favorable vs `H14_Null_NeDO38_FrozenInit` on **both** `tm_mse` (`< 0`) and `grad_l1` (`< 0`) — and explicitly disclose if `H14` captures the majority of any `hdr_mse` gain!
  3. **Falsifier 3 (Lobe-split vs. Full Lazy-Sym ablation):** Measured head-to-head (`H13` vs `H15_OppositeMode`, same training budget) — report exact winner without cherry-picking.
  4. **Falsifier 4 (Dynamic `SkinnedArena 24f` & Clean `2048-spp`):** **REFUTED** if `H13` gives `SkinnedArena 24f tm_mse > 0.00090` (Phase 1 `H9 = 0.000946`) OR `2048-spp` 10-scene `tm_ssim < 0.8052` (Phase 1 `H9 = 0.8052`).
  5. **Falsifier 5 (Strict math invariants — HARD STOP before tuning/test):** ALL tested `(lobe_mode, cap_mode, node_mode)` configs in `tests/test_aaa_gi.py::test_nedo_flux_invariants_and_parity` MUST pass:
     - `sym_err <= 1e-6`
     - `max_prin_viol <= 1e-5`
     - `cons_err <= 1e-5`
     - `init_parity_err <= 1e-6`
     - **`max_rel_fd <= 1e-2`** (fix the root cause of `exp_037`'s `3/6` failures — NO loosening of `<= 1e-2`!). Also record exact `eps_fd = 1e-3` AND `5e-3` behavior in test/report if curvature-limited.

---

## 3. Frozen Mathematical & Hardware Architecture

1. **New `cap_mode = 2` (`cap_lazy_sym`, strictly lazy symmetric Sinkhorn-1-step):**
   $$w_{\text{raw},pq}^{(k)} = \sigma\!\big(z_{\text{ana}}^{(k)}(e_{pq}) + \Delta z_\psi^{(k)}(p, q)\big) \in (0, 1), \quad S_p^{(k)} = \sum_{q \in \mathcal{N}_8(p)} w_{\text{raw},pq}^{(k)}, \quad c_{pq}^{(k)} = \frac{w_{\text{raw},pq}^{(k)}}{1 + \max(S_p^{(k)}, S_q^{(k)})}$$
   - Strictly symmetric (`c_pq == c_qp`), zero-sum conservative (`sum_p R_p^(k+1) == sum_p R_p^(k)`), strictly lazy (`self_p >= 1 / (1 + max_q S_q) > 0`, eliminating `cap_symnorm`'s checkerboard oscillation!), and **exact `H9` match** at `dz = 0` wherever `S_p == S_q` (flat walls, 1D flutes, curved normals, all passes `k = 0, 1, 2`).
   - Exact adjoint for `cap_mode = 2`: `mpq = 1.0f + fmaxf(sp, sq)`; `d(c_pq)/d(S_max) = -w_raw / mpq^2` (always active, no `mpq <= 1.0` gate!).
2. **New `lobe_mode ∈ {0, 1}`:**
   - `lobe_mode = 0` (**`FullLazySym`**): Symmetric NeDO flux (`cap_d = cap_lazy_sym`, `cap_s ∈ {cap_lazy_sym, cap_fixed8}`) on diffuse + specular + direct (`direct` uses `cap_lazy_sym`).
   - `lobe_mode = 1` (**`LobeSplit_H9D_NeDOS`**): Diffuse + direct execute **`H9`'s exact row-normalized weights** (`w_pq / (1 + S_p)`) inline inside the SAME fused `k=0/1/2` kernels (zero diffuse regression, zero diffuse neural overhead!), while **specular** executes **online-learned symmetric NeDO flux** (`cap_s ∈ {cap_lazy_sym, cap_fixed8}`).
   - **Specular-only online training (`lobe_mode = 1`):** When `lobe_mode = 1`, `nedo_train_scatter_targets_kernel` skips diffuse/direct scatter, `fwd/bwd` skip diffuse/direct lobes completely (`~3×` smaller training cost!), optimizing only specular unbiased cross-frame linear-`L2` risk!
   - **Amortized training schedule (`train_every ∈ {2, 4}`):** Run `run_nedo_online_train` when `(frame_idx >= 1) && ((frame_idx - 1) % train_every == 0)` (on a 16-frame sweep, `train_every = 4` trains on frames `1, 5, 9, 13` — **3 of 4 training updates fall inside the measured window `fi = 4..15`**, and `train_every = 2` hits 6 of 8!).
   - **Zero-copy `std::mem::swap`**, `node_mode = 2` (`shared_h8`, `1,283` params, `16 -> 24 -> 24 -> 8` + `24 -> 3`), `r_bar` OFF (cleanly scoped — no confounded `H12` claim; `unc_mode = 15` is the opposite `lobe_mode` ablation!).
   - **Edge optimization for `lobe_mode = 1`:** When `lobe_mode = 1`, `nedo_fast_h8_embed_kernel` skips pixels with `rough < 0.055`? No — `k=0` still runs specular for `rough < 0.055`, so embed runs for all valid non-sky pixels (`h8` costs `~0.15 ms`), and `k=1`/`k=2` skip `rough < 0.12` / `0.22` matching `H9`.
3. **New `unc_mode` slots (`0..12` untouched!):**
   - `unc_mode = 13`: `NeDO38_Online` (validation-selected config).
   - `unc_mode = 14`: `Null_NeDO38_FrozenInit` (exact same `(lobe_mode, cap_d, cap_s)`, zero learning `dz ≡ 0`).
   - `unc_mode = 15`: `Ablation_NeDO38_Opposite` (fixed opposite mode: if val selects `lobe_mode = 1`, `u15` runs `lobe_mode = 0` `cap_lazy_sym` both lobes with same `train_every/n_tiles/lr/eps`; if val selects `lobe_mode = 0`, `u15` runs `lobe_mode = 1` `cap_fixed8` specular with same `train_every/n_tiles/lr/eps`).

---

## 4. Frozen Protocol & Validation Budget

- **Validation (`VAL_SEEDS_EXP25`, `n = 21`, `32000..32020`, legacy 7 families only, `256-spp` ref @ `1280×720`):**
  - **Max `8` configs** covering:
    1. `lobe_mode=0, cap_d=2(lazy), cap_s=2(lazy), train_every=4, n_tiles=4, lr=0.03`
    2. `lobe_mode=0, cap_d=2(lazy), cap_s=0(fixed8), train_every=4, n_tiles=4, lr=0.03`
    3. `lobe_mode=1(H9D), cap_s=0(fixed8), train_every=4, n_tiles=4, lr=0.03`
    4. `lobe_mode=1(H9D), cap_s=2(lazy), train_every=4, n_tiles=4, lr=0.03`
    5. `lobe_mode=1(H9D), cap_s=0(fixed8), train_every=2, n_tiles=2, lr=0.03`
    6. `lobe_mode=1(H9D), cap_s=0(fixed8), train_every=4, n_tiles=8, lr=0.03`
    7. `lobe_mode=1(H9D), cap_s=0(fixed8), train_every=4, n_tiles=4, lr=0.01`
    8. `lobe_mode=1(H9D), cap_s=2(lazy), train_every=2, n_tiles=2, lr=0.03`
  - **Selection rule:** Among configs clearing `mean_solver_ms <= Anchor_mean_solver_ms + 0.50 ms` (or fastest if none clear) AND `tm_ssim >= Anchor_tm_ssim - 0.002`, pick lowest validation `tm_mse` (breaking ties by `hdr_mse`). Log all 8 in `results/exp_038_lobe_split_nedo_spec/tuning_log.json`.
- **Frozen test (`TEST_SEEDS_EXP25`, `n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, `512-spp` MC ref) + `SkinnedArena 24f` (`dt=0.12`) + `2048-spp` 10-scene diagnostic + `10`-family cluster bootstrap (`B = 10,000`):**
  - High-cov (`tau_unc = 1.0`): `H13` (`u13`), `H14` (`u14`), `H15` (`u15`), `H9` (`u9` anchor).
  - Tiled (`tau_unc = 0.0`): `T13` (`u13`), `T14` (`u14`), `T9` (`u9` anchor).
  - External & Null controls (re-run same script): `ReBLUR_Fixed_MIS` (`m17, u1`), `NBSRF5_NoShadowHead_HWRT` (`m10, u0`), `Null_BlindZero_NeDO38` (`u13, 1.0, blind_zero=True`), `PureMC_1spp`, `PureMC_EqualTime`.
- **Disclosed limitation:** `TEST_SEEDS_EXP25` is seed-disjoint from `VAL_SEEDS_EXP25` (`32000..32020`), but these 10 families have been observed across `exp_025..exp_037`.
- **Oracles:** None. Zero offline data / zero pre-baked weights.
