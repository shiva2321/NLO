# Pre-Registration: exp_006_ufno_fgmres

## 1. Claim & Headline Metrics
- **Claim:** A strictly unsupervised, resolution- and direction-invariant `SpectralLightPreconditioner` (`U-FNO`, `< 100,000` parameters) trained only at `64x64 (D=16)` on `TRAIN_SEEDS` (`0..999`) via operator residual minimization (`||A(v + M(v)) - v|| / ||v||`) without any ground-truth renders, paired with `Flexible GMRES (solve_fgmres)`:
  1. Eliminates the nonlinear Krylov/Anderson divergence observed in `exp_005` (`history_rel_res` strictly non-increasing across all sweeps).
  2. Strictly beats all classical baselines (`base_source_iter`, `base_overrelaxed_1.2`, `base_anderson_m5`, `base_bicgstab`, `base_gmres`) in mean sweeps to `rel_res <= 1e-2` and `1e-3` AND mean wall-clock time (ms on RTX 3060 with `CudaRadiativeTransport2D`) to `1e-3` on `64x64 (D=16)`.
  3. Zero-shot generalizes to `128x128 (D=32)` with the exact same weights, beating all classical baselines in mean sweeps and mean wall-clock ms to `1e-3` while reducing $S_{16}$ angular ray-spoke artifacts.
- **Headline task metrics (on `TEST_SEEDS = 2000..2024`, `n = 25`):**
  1. Fixed-budget `K in {2, 4, 8, 16}` relative physics residual `||r(I)||_2 / ||T(Q)||_2` and image fluence L2 error `||Phi - Phi_ref||_2 / ||Phi_ref||_2` (mean ± 95% CI).
  2. Converged count (`out of 25`), mean sweeps ± 95% CI, and mean wall-clock time (ms ± 95% CI) to `rel_res <= 1e-2` and `<= 1e-3`.

## 2. Falsifiers
- The claim of eliminating Krylov divergence is **REFUTED** if `ufno_fgmres` diverges on `Budget=8` or `Budget=16` relative to `Budget=4` on any test scene.
- The sweep speedup claim is **REFUTED** if `ufno_fgmres` does not strictly beat `base_gmres`, `base_bicgstab`, `base_anderson_m5`, and `base_source_iter` in mean sweeps to `1e-3`.
- The wall-clock speedup claim is **REFUTED** if `ufno_fgmres` does not strictly beat `base_gmres`, `base_bicgstab`, `base_anderson_m5`, and `base_source_iter` in mean wall-clock ms to `1e-3` (reported separately for `64x64 D=16` and `128x128 D=32`).
- Any sub-claim matched or beaten by `ctrl_untrained_fgmres` or `ctrl_blind_zero_fgmres` is **REFUTED**.

## 3. Frozen Protocol & Controls
- **Engines (`CudaRadiativeTransport2D`, RTX 3060):**
  - Primary test: `height=64, width=64, num_dirs=16, channels=3, step_size=1.0`.
  - Zero-shot generalization test: `height=128, width=128, num_dirs=32, channels=3, step_size=1.0`.
  - Reference image: 120-sweep `CudaRadiativeTransport2D` `solve_gmres` (`tol=1e-7`) for accurate $\Phi_{\text{ref}}$ on both resolutions.
- **Disjoint splits (`high_albedo=True`, randomized anisotropic/isotropic? Default `phase_g=0.0` matching `exp_001`–`exp_005`, plus separate diagnostic check on `phase_g=0.55`):**
  - `TRAIN_SEEDS`: `0..999`
  - `VAL_SEEDS`: `1000..1024` (`25` validation scenes)
  - `TEST_SEEDS`: `2000..2024` (`25` held-out test scenes — never touched during tuning)
- **Oracles:** None (strictly zero ground-truth equilibrium renders in training or validation loss; validation selection uses physics convergence / val sweeps on `1000..1024`).
- **Baselines (`exp_006` same script & CUDA engine):**
  - `base_source_iter`
  - `base_overrelaxed_1.2`
  - `base_anderson_m5`
  - `base_bicgstab`
  - `base_gmres` (`preconditioner=None`, `restart=30`)
- **Null controls:**
  - `ctrl_untrained_fgmres` (random init `SpectralLightPreconditioner` inside `solve_fgmres`)
  - `ctrl_blind_zero_fgmres` (trained `SpectralLightPreconditioner` fed zeros `v=0`, verifying input dependence)
- **Tuning budget:** Up to `3` training configurations (`tuning_log.json`), evaluated strictly on `VAL_SEEDS` (`1000..1024`). Then ONE frozen evaluation on `TEST_SEEDS` (`2000..2024`).
