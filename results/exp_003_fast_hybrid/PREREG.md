# Pre-Registration: exp_003_fast_hybrid

## 1. Claims & Headline Metrics
- **Claim A (`fast_nlo_v2`):** `FastLightOptimizerV2` (64,081 params, ~1.1 ms/call, taking local 1-bounce source features $K(r_k)$ + multi-scale V-cycle + replay-buffer unsupervised training over `k=0..15` on `TRAIN_SEEDS`) improves convergence over `exp_002` (`NeuralLightOptimizer`) and beats all classical baselines (`source_iter`, `anderson_m5`, `bicgstab`) in sweeps, wall-clock ms to `rel_res <= 1e-2` and `<= 1e-3`, and fixed-budget residuals `K in {2, 4, 8, 16}`.
- **Claim B (`fast_nlo_v2_anderson`):** Combining `FastLightOptimizerV2` as a learned preconditioner inside Anderson Acceleration (`m=4`) eliminates tail outliers (`seed 2014`) and beats `base_anderson_m5`, `base_bicgstab`, and `ctrl_untrained_anderson` in wall-clock ms and sweeps to `rel_res <= 1e-3` across all 25 held-out scenes.
- **Headline metrics (lower is better):**
  1. Relative physics residual $\|r(I)\|_2 / \|T(Q)\|_2$ and image relative L2 error $\| \Phi - \Phi_{\text{ref}} \|_2 / \|\Phi_{\text{ref}}\|_2$ at fixed budgets $K \in \{2, 4, 8, 16\}$ sweeps.
  2. Converged count, sweeps, and wall-clock time (ms on RTX 3060) to reach `rel_res <= 1e-2` and `<= 1e-3` (max 64 sweeps).

## 2. Falsifiers
- Claim A is **REFUTED** if `fast_nlo_v2` fails to beat `base_anderson_m5` and `base_bicgstab` in mean wall-clock ms to `1e-3` or fails to beat all null controls (`ctrl_untrained`, `ctrl_blind_zero`, `ctrl_scalar_heur`).
- Claim B is **REFUTED** if `fast_nlo_v2_anderson` fails to beat `base_anderson_m5`, `base_bicgstab`, and `ctrl_untrained_anderson` in mean wall-clock ms and sweeps to `1e-3`.

## 3. Frozen Protocol
- Identical engine (`64x64`, `D=16`, `C=3`, `step_size=1.0`, `dir_chunk=16`) and disjoint splits (`train_seeds=0..999`, `val_seeds=1000..1024`, `test_seeds=2000..2024`).
- Tuning budget: up to 3 training configs evaluated strictly on `val_seeds` (`tuning_log.json`), followed by ONE frozen evaluation run on `test_seeds`.

## 4. Mandatory Null Controls
1. `ctrl_untrained`: randomly initialized `FastLightOptimizerV2`
2. `ctrl_untrained_anderson`: randomly initialized `FastLightOptimizerV2` + Anderson (`m=4`)
3. `ctrl_blind_zero`: trained `FastLightOptimizerV2` with zeroed residual inputs
4. `ctrl_scalar_heur`: tuned scalar over-relaxation (`omega = 1.1` from `val_seeds`)
