# Pre-Registration: exp_007_ufno_plus

## 1. Claim & Headline Metrics
- **Hypothesis:** Training `SpectralLightPreconditioner` with mixed isotropic/anisotropic `phase_g` curriculum (`60% g=0.0`, `40% g ~ Uniform(0.15, 0.70)`) and multi-configuration capacity/horizon tuning strictly on `TRAIN_SEEDS` (`0..999`) at `64x64 D=16`:
  1. Improves or matches `exp_006` (`ufno_w16_m5_k5`) across isotropic `64x64 D=16`, zero-shot `128x128 D=32`, and zero-shot `64x64 D=16 phase_g=0.55` on `TEST_SEEDS` (`2000..2024`), specifically reducing anisotropic sweeps and residual error while checking whether lean `w12_m4` (`~49K` params) preserves accuracy for faster kernel execution.
  2. Exports losslessly to binary `.nlom` weights (`< 360 KB`) for pure-Rust CPU and Rust+CUDA execution (`exp_008`).
- **Headline metrics (`TEST_SEEDS = 2000..2024`, `n = 25`):**
  1. `Budget = {2, 4, 8, 16}` `rel_res` and `img_rel_l2` (mean ± 95% CI).
  2. Mean sweeps ± 95% CI and wall-clock time to `rel_res <= 1e-2` and `<= 1e-3`.

## 2. Falsifiers
- Claim of anisotropic + lean refinement is **REFUTED** if the best tuned model fails to beat `base_gmres` and `base_bicgstab` in mean sweeps to `1e-3` across all 3 test settings (`64x64 g=0`, `128x128 g=0`, `64x64 g=0.55`), or fails to improve over `exp_006` on `phase_g=0.55` without regressing `64x64 g=0` / `128x128 g=0` by > 0.3 sweeps.

## 3. Frozen Protocol
- Disjoint splits: `TRAIN_SEEDS=0..999`, `VAL_SEEDS=1000..1024`, `TEST_SEEDS=2000..2024`.
- Tuning budget: 3 configs (`ufno_plus_w12_m4`, `ufno_plus_w14_m5`, `ufno_plus_w16_m5_aniso`) logged in `tuning_log.json` strictly on `VAL_SEEDS`, then ONE frozen evaluation on `TEST_SEEDS`.
