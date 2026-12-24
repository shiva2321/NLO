# Pre-Registration: `exp_037_nedo_flux_solver`

**Date (UTC):** 2026-12-23
**Experiment ID:** `exp_037_nedo_flux_solver`
**Status:** FROZEN **before** writing the CUDA kernel, tuning, or running `exp_037`. Changing any constant, loss, metric, split, architecture, or falsifier below after seeing results requires a new experiment ID (`GEMINI.md` §2.2).
**Parent Checkpoint:** `phase1-exp035c-complete` (`fc51c57`, [exp_035c SUMMARY.md](../exp_035c_syncfix_final/SUMMARY.md))

---

## 1. Claim, Headline Metric, and Falsifiers

- **Claim (one sentence):** Inside the frozen Phase 1 `unc_mode = 9` pipeline (unchanged HWRT `MB3` ray tracing, `N-BSRF 5.0` primary-hit $\hat{C}$, temporal reprojection with responsive caps, Split-Residual recomposition, and unbiased linear-HDR TAA), replacing the 3-pass row-normalized analytical spatial filter (`kpcn_spatial_p0_tiled_kernel` / `p1_packed` / `p2_composite`) with a zero-offline-data, online-trained, strictly symmetric bounded-conductance **NeDO-style iterative residual flux solver** (`~2.2K` params, `K = 3` unrolled steps, strides `d={1,3,7}`, `s={1,2,3}`, `r={1}`) improves paired `tm_mse`, `tm_ssim`, and `grad_l1` over **both** `Null_NeDO_FrozenInit` (proving online optimization helps) and `Phase1_Anchor` (`H9` / `T9`) on `TEST_SEEDS_EXP25` (`n = 40 @ 1280×720`) while adding `<= +0.5 ms` GPU-only frame time, preserving energy (`e_ratio >= 0.94`), and not regressing dynamic `SkinnedArena`.
- **Headline task metrics (and direction):**
  - `tm_mse` (↓, primary), `tm_ssim` (↑, primary), `grad_l1` (↓, primary), `hdr_mse` (↓, co-primary energy/HDR check), `e_ratio` (→ `1.0`, conservation check), `f2f` (↓, temporal stability).
  - **Timers (separate, both mandatory):**
    1. `gpu_only_ms` (↓): CUDA event elapsed time wrapping GPU frame dispatch strictly **excluding** host-side `readback_hdr` (`1280×720×3×4 B ≈ 11.1 MB` PCIe D2H copy).
    2. `solver_ms` (↓): CUDA event elapsed time wrapping **only** the spatial residual solver pass(es) + online training update (compared head-to-head against Phase 1's `p0_tiled + p1_packed + p2_composite`).
    3. `total_ms` (↓): Legacy wall-clock frame timer retained solely for continuity with `exp_035c`.
- **Falsifiers (any failure refutes that sub-claim plainly):**
  1. **Falsifier 1 (Beats `Phase1_Anchor` on quality & speed):** **REFUTED** at `H9` or `T9` ray budget if `NeDO_Flux_Online` fails paired 10-family cluster-bootstrap `95% CI` excluding `0` in the favorable direction on **at least 2 of 3** primary metrics (`tm_mse < 0`, `tm_ssim > 0`, `grad_l1 < 0`) with the third non-regressing (`CI95` not strictly worse), **OR** adds `> +0.5 ms` median `gpu_only_ms` vs `Phase1_Anchor`, **OR** `hdr_mse` regresses significantly (`CI95 > 0`), **OR** `e_ratio < 0.94`, **OR** `f2f > 0.0012`.
  2. **Falsifier 2 (Online NeDO learning vs. Frozen Init):** **REFUTED** if `NeDO_Flux_Online` fails to beat `Null_NeDO_FrozenInit` (`f_ψ ≡ 0` symmetric analytical init) with paired `95% CI` excluding `0` on `tm_mse` (`< 0`) and `tm_ssim` (`> 0`) — proving the gain came from symmetric conductance initialization rather than online NeDO optimization.
  3. **Falsifier 3 (Iterative residual state feedback):** **REFUTED** (as an architectural claim, recorded plainly) if `NeDO_Flux_Online` fails to beat `Ablation_GeoEMA_Only` (same solver with iterative `(R^(k), R^(k-1))` feedback features zeroed) with paired `95% CI` excluding `0` on `tm_mse` or `tm_ssim`.
  4. **Falsifier 4 (Dynamic `SkinnedArena` & Clean `2048-spp`):** **REFUTED** if `NeDO_Flux_Online` (`H10`) regresses `SkinnedArena 24f` `tm_mse > 0.00095` (Phase 1 `H9 = 0.000945`), or `2048-spp` 10-scene `tm_ssim < 0.8052` (Phase 1 `H9`), or introduces hot-pixel pinning / ghosting on `BunnyTeapotGallery`'s silver teapot belly or `SkinnedArena`'s wet tiles.
  5. **Falsifier 5 (Hard mathematical invariants — unit-test gate before benchmark):** **HARD STOP** if CUDA unit tests fail any of:
     - Exact symmetry: `|c_pq - c_qp| <= 1e-6` for all undirected edge pairs across strides `{1, 2, 3, 7}`.
     - Discrete maximum principle: `min(R_N(p)) - 1e-5 <= R^(k+1)(p) <= max(R_N(p)) + 1e-5` (zero overshoot/ringing).
     - Exact zero-sum conservation (zero-flux Neumann boundary, FP32 accumulation check): `|sum_p R^(K)_p - sum_p R^(0)_p| / max(sum_p |R^(0)_p|, 1e-6) <= 1e-5`.
     - Analytical backprop gradient parity vs central finite differences (`eps = 1e-3`): relative error `<= 1e-2` across randomly sampled nonzero weights.
     - Frame-0 clean init parity: with `W_last = 0, b_last = 0`, `NeDO_Flux_Online` matches `Null_NeDO_FrozenInit` exactly (`max_abs <= 1e-6`).

---

## 2. Frozen Mathematical & `sm_86` Hardware Specification (4 Guardrails)

### Guardrail 1: Factorized Symmetric Node+Edge Network (`2,251` Params — Sized for `921,600` Pixels)
Computing a naive `16 → 32 → 32 → 3` MLP (`1,699` params, `3,264` FLOPs/edge) independently on all `4` undirected edges × `3` iterations × `921,600` pixels = `11.06M` edge evals = **`36.1 GFLOPs/frame`** (exceeds `< 0.5 ms` floor on RTX 3060 `12.7 TFLOPs` FP32).

To hit both **`~2K–6K` param capacity** AND **`sm_86` speed (`<= +0.5 ms`)**, we factorize $f_\psi$ into a **per-pixel node encoder** (evaluated **1×/pixel**, NOT 4×!) plus a **strictly permutation-invariant edge head** (evaluated on the 4 undirected edges):

- **Node MLP (shared weights across iterations `k = 0..K-1`, `16 → 32 → 32 → 16`, `SiLU` hidden activations):**
  - Per-pixel input $x_p \in \mathbb{R}^{16}$ (all noise-uncorrelated at `k = 0`; see Guardrail 2):
    `[n_p.xyz (3), log1p(t_p) (1), rough_p (1), log1p(spec_hit_t_p) (1), log1p(g_ema_d_p) (1), log1p(g_ema_s_p) (1), log1p(var_ema_d_p) (1), log1p(var_ema_s_p) (1), h_len_d_p/12 (1), h_len_s_p/16 (1), stride_k/7 (1), iter_k/2 (1), r_bar_d_p (1), r_bar_s_p (1)]`
    *(where `r_bar_d_p, r_bar_s_p` are `3×3`-smoothed signed residual **luma** summaries from `k >= 1` / lagged prev-frame difference; strictly zeroed in `Ablation_GeoEMA_Only` and at `k = 0`.)*
  - Params: `(16×32 + 32) + (32×32 + 32) + (32×16 + 16) = 544 + 1,056 + 528 = 2,128` params (`2,048` MACs / `4,096` FLOPs per pixel).
- **Symmetric Edge Head (linear, `40 → 3` outputs for `[Δz_d, Δz_s, Δz_r]`):**
  - Input on undirected edge $(p, q)$:
    `[|h_p - h_q| (16), 0.5*(h_p + h_q) (16), e_pq (8)]`
  - Every component is identically invariant under swapping $p \leftrightarrow q$.
  - Params: `40×3 + 3 = 123` params (`120` MACs / edge).
- **Total parameters:** **`2,251` FP32/FP16 params** (fits inside `9 KB` constant/L1 cache!).
- **Compute budget estimate (theoretical):**
  - `h_p` node MLP: `921.6K × 1` (if geo-only shared across `k`, or `3×` if iter-dependent) → `3.8–11.3 GFLOPs`.
  - Edge head: `11.06M × 240 FLOPs ≈ 2.65 GFLOPs`.
  - Total: **`6.4–14.0 GFLOPs/frame`** (compared to `36.1 GFLOPs` for a non-factorized edge MLP), executed inside FP16/half2 registers with `18×18` shared memory (`25.9 KB`, well under `48 KB` default `sm_86` SMEM) on pass `k = 0` (`stride = 1`: `uint4` `s_gb` `5.2 KB`, `half4` `s_d/s_s/s_r` `7.8 KB`, `half` `s_h` `10.4 KB`, `half4` `s_meta` `2.6 KB` = **`25.9 KB`**) and `__ldg`/L2-cached coalesced reads on passes `k = 1, 2` (`stride = 3/2` and `7/3`, matching `p1_packed`/`p2_composite`).
- **Pre-registered speed fallback (decided on `VAL_SEEDS_EXP25` only):** If `h_dim = 16` (`2,251` params) exceeds `+0.5 ms` over Phase 1 `solver_ms`, validation tuning may test `h_dim = 8` (`16 → 24 → 24 → 8` + `24 → 3` = **`1,283` params**) or evaluating the node MLP once per frame (sharing `h_p` across `k = 0,1,2` with only `stride_k` passed in `e_pq`).

### Guardrail 2: Noise-Uncorrelated Permutation-Invariant Edge Features (Anti-Firefly-Trapping)
Raw `|R^(0)_p - R^(0)_q|` is **strictly forbidden** in $c_{pq}$ (prevents the `exp_034b` `Null_NoisyLumaGuide` symmetric self-rejection trap that crashed `tm_ssim` by `-0.068` while preserving `e_ratio`).

The `8` symmetric pairwise features $e_{pq}$ are:
$$e_{pq} = \Big[\mathbf{n}_p \cdot \mathbf{n}_q,\; \max(|d_{p \to q}|, |d_{q \to p}|),\; \mathbb{I}[\text{mat}_p = \text{mat}_q],\; \bar{r}_{pq},\; |r_p - r_q|,\; \log(1+|G_{t-1,p} - G_{t-1,q}|),\; \log(1 + \bar{\sigma}^2_{t-1,pq}),\; \text{stride}_k/7\Big]$$
where:
- $d_{p \to q} = (\mathbf{x}_q - \mathbf{x}_p) \cdot \mathbf{n}_p / \sigma_{p,k}$ (normalized symmetric plane distance).
- $G_{t-1}$ is the lagged EMA neural guide luma from `d_kpcn_meta_prev_w` (`.z` = diffuse, `.w` = specular — updated **strictly before** frame `t`'s ray RNG).
- $\bar{\sigma}^2_{t-1,pq} = \tfrac{1}{2}(\sigma^2_{t-1,p} + \sigma^2_{t-1,q})$ comes from a new dedicated ping-pong lagged temporal residual-variance buffer (`half2` / `float2`, `d_nedo_var_hist[2]`, updated strictly from frame `t-1` EMA squared residual differences — **zero frame-`t` noise leakage**!).
- Iterative residual state (`r_bar_d, r_bar_s`, plus `|r_bar_p - r_bar_q|` at `k >= 1`): **only** `3×3` pre-smoothed signed residual luma differences (never raw 1-spp `R^(0)`) — explicitly ablated OFF in `Ablation_GeoEMA_Only`.

### Guardrail 3: Exact Symmetry, Discrete Maximum Principle, and Symmetric-Init Analytical Skip
On each pass $k \in \{0, 1, 2\}$ (matching Phase 1 strides: diffuse `s_d = {1, 3, 7}`, specular `s_s = {1, 2, 3}` with existing `rough < 0.12` skip on `k=1` and `rough < 0.22` skip on `k=2`, direct `s_r = {1}` on `k=0` only), compute undirected edge conductances for the 4 forward offsets `{(+s,0), (0,+s), (+s,+s), (+s,-s)}`:

$$c_{\text{raw},pq}^{(k)} = \gamma_{\text{mode}}\,\sigma\!\big(z_{\text{ana}}^{(k)}(e_{pq}) + \Delta z_\psi^{(k)}(p, q)\big)$$

with **symmetric analytical anchor logit** $z_{\text{ana}}^{(k)}(e_{pq})$ mirroring Phase 1's geometric falloffs (`kd`, `nd^64` diff / `nd^{128/16}` spec, `exp(-max(|d_{p->q}|,|d_{q->p}|)/sigma_p)`, `exp(-|r_p-r_q|/dr_sig)`, `same_m` weight, specular `ht` check for `rough < 0.055`, hard-zeroing invalid sky / plane-violation edges beyond tolerance so `Δz_ψ` cannot leak across depth silhouettes!), and **zero-initialized final layer** (`W_edge = 0, b_edge = 0`) so frame 0 starts cleanly at $\Delta z_\psi \equiv 0$.

Two boundedness modes (at most 2 tested in validation tuning):
- **`cap_fixed8` (`γ = 1/8`):** $c_{pq} = c_{\text{raw},pq} \in [0, 1/8]$. Guarantees $\sum_{q \in \mathcal{N}_8(p)} c_{pq} \le 1$ in **one lock-free pass** with zero extra buffer.
- **`cap_symnorm` (`γ = 1/2`):** Two-step lock-free symmetric normalization writing `half4` raw conductances and computing $S_p = \sum_{q \in \mathcal{N}_8(p)} c_{\text{raw},pq}$:
  $$c_{pq} = \frac{c_{\text{raw},pq}}{\max(1,\; S_p,\; S_q)}$$
  Still strictly symmetric ($c_{pq} = c_{qp}$), strictly satisfies $\sum_q c_{pq} \le 1$, and permits up to `0.5` conductance along 1D thin features (e.g., fluted columns in `CathedralVault` / `CrytekSponza`).

Flux update (zero-flux Neumann boundary outside image or across sky):
$$R_p^{(k+1)} = R_p^{(k)} + \sum_{q \in \mathcal{N}_8(p)} c_{pq}^{(k)}\,\big(R_q^{(k)} - R_p^{(k)}\big)$$

### Guardrail 4: Zero-Offline-Data Online Training via Unbiased Cross-Frame Linear-$L_2$ Risk
- **Zero offline data, zero pre-baked weights:** $\psi$ resets deterministically (`W_edge = 0, b_edge = 0`, Xavier-seeded hidden layers from frame seed) on every `reset_cache()` / new scene — identical to online `N-BSRF 5.0`.
- **Dense tile sampling (fixes `exp_027` supervision starvation):** Each frame samples **`N_tiles` (`4` or `8`) jittered `32×32` (or `64×64`) pixel tiles = `4,096–16,384` training pixels/frame** from the **frame `t-1`** cached state (`d_kpcn_diff_hist[prv]`, `d_kpcn_spec_hist[prv]`, `d_kpcn_dir_hist[prv]`, `d_kpcn_pack_gb_prev`, `d_kpcn_meta_hist[prv]`, `d_nedo_var_hist[prv]`), reprojected to frame `t` via valid motion vectors (`validity >= 0.90`, `n_t · n_{t-1} >= 0.95`, `same_mat`, `|log1p(G_t) - log1p(G_{t-1})| <= 0.35`, not sky). Invalid / disoccluded / moving-object pixels are masked out.
- **Unbiased cross-frame linear-$L_2$ risk** against frame `t`'s statistically independent raw unbiased residual $R_t^{\text{raw}} = L_{\text{raw},t} - \hat{C}_t$ (and `direct_raw_t` for the direct lobe):
  $$\mathcal{L}_{\text{NeDO}}(\psi) = \frac{1}{|\mathcal{T}|}\sum_{p \in \mathcal{T}} \frac{\big\|\hat{R}_{\psi,\text{warp}(t-1)}^{(K)}(p) - R_{t,p}^{\text{raw}}\big\|_2^2}{\mathrm{sg}\big(|\hat{C}_{t,p}| + |\bar{R}_{t-1,p}| + \varepsilon\big)^2} + \lambda_{\text{reg}}\|\psi_{\text{edge}}\|_2^2$$
  *(Because $R_{t,p}^{\text{raw}}$ enters linearly inside the squared error and is independent of frame `t-1`'s ray RNG given $\mathcal{F}_{t-1}$, and the denominator is stop-gradiented, $\mathbb{E}[\nabla_\psi \mathcal{L}_{\text{NeDO}}]$ has **zero Jensen bias**. Huber/firefly clipping is NOT applied to $R_t^{\text{raw}}$; optional gradient-norm clipping on $\nabla_\psi$ stabilizes Adam.)*
- **Optimizer:** Adam (`β1 = 0.9, β2 = 0.999`, `eps = 1e-6`, `1` step/frame on the `2,251` params — `< 0.5 ms` fused CUDA reverse-mode kernel through the `K=3` linear flux step + edge head + node MLP, with **FP32 master weights** and gradient clipping).

---

## 3. Frozen Experimental Protocol

- **Single-factor isolation:** Only `run_kpcn_wmma_and_composite` stage 5 swaps to the NeDO solver via new `unc_mode` slots (`unc_mode = 0..9` untouched):
  - `unc_mode = 10`: `NeDO_Flux_Online` (`K=3`, online Adam, iterative residual feedback ON)
  - `unc_mode = 11`: `Null_NeDO_FrozenInit` (`K=3`, frozen at init `W_edge = 0, b_edge = 0`, zero updates)
  - `unc_mode = 12`: `Ablation_GeoEMA_Only` (`K=3`, online Adam, iterative `r_bar` feedback zeroed)
- **Evaluated ray budgets (same script, same seeds):**
  - High-coverage tier (`tau_unc = 1.0`, `p_d = p_s = 1.0`): `H10` (`u10`), `H11` (`u11`), `H12` (`u12`), `H9` (`Phase1_Anchor`, `u9`).
  - Fast tiled tier (`tau_unc = 0.0`, `p_d = 0.28, p_s = 0.30`): `T10` (`u10`), `T11` (`u11`), `T9` (`Phase1_Anchor`, `u9`).
  - External & null controls (re-run in the same script): `ReBLUR_Fixed_MIS` (`m17, u1`), `NBSRF5_NoShadowHead_HWRT` (`m10, u0`), `Null_BlindZero_NeDO` (`u10, 1.0, blind_zero=True`).
- **Evaluation splits (disjoint):**
  - **Validation (tuning ONLY):** `VAL_SEEDS_EXP25` (`32000..32020`, `n = 21`, legacy 7 families only; zero unseen families, zero test seeds).
  - **Test (frozen once):** `TEST_SEEDS_EXP25` (`n = 40 = 10 families × 4 seeds @ 1280×720`, `16`-frame sweep, frozen `512-spp` MC ref) + `SkinnedArena` 24-frame dynamic stress + 10-family cluster bootstrap (`B = 10,000`) + 10-scene `2048-spp` clean-ref diagnostic table.
  - **Disclosed limitation:** `TEST_SEEDS_EXP25` has been evaluated across `exp_025..exp_035c` (seed-disjoint from tuning, but historical architecture iterations have observed these 10 families).
- **Oracles:** None in `NeDO_Flux_Online`, `Null_NeDO_FrozenInit`, `Ablation_GeoEMA_Only`, or `Phase1_Anchor`.
- **Pre-build invariant tests (run before tuning/test):** Unit tests in `tests/test_aaa_gi.py` covering Falsifier 5 (symmetry, max principle, zero-sum conservation, finite-diff gradient parity, frame-0 init parity, and `unc_mode = 9` exact regression parity).

## 4. Validation Tuning Budget
- **Max configurations on `VAL_SEEDS_EXP25` (`n = 21`):** `<= 8` configs (varying only `cap_mode ∈ {fixed8, symnorm}`, `lr ∈ {3e-3, 1e-2, 3e-2}`, `node_mode ∈ {per_iter_h16, shared_h16, shared_h8}`, `n_tiles ∈ {4, 8}`, `eps ∈ {0.05, 0.10}`).
- **Selection rule:** Pick the fastest config clearing `solver_ms <= Phase1_solver_ms + 0.5 ms` with lowest validation `tm_mse` (and check `tm_ssim` non-regression). Log every tried config in `results/exp_037_nedo_flux_solver/tuning_log.json` (with compliant `_meta` and `21` seeds).

## 5. Reporting & Integrity
- Results file: `results/exp_037_nedo_flux_solver/results.json` (via `.integrity/results_meta.py`, `40` distinct seeds, `tuning_seeds` disjoint).
- Paired analysis: `results/exp_037_nedo_flux_solver/paired_analysis.json` (with parent `_meta` attached from creation).
- Summary & renders: `results/exp_037_nedo_flux_solver/SUMMARY.md` + `renders/*_compare_2x2.png` (kept local via `.gitignore` unless explicitly committed).
- Ledger update: `docs/CLAIMS.md` (new `C103+` rows strictly at `OBSERVED` / `REFUTED` / `IMPLEMENTED` as earned).
