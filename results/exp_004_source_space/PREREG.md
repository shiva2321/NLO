# Pre-Registration: exp_004_source_space

## 1. Claim & Headline Metrics
- **Hypothesis:** Reformulating our NeDO-inspired iterative solver from 5D Radiance Space $I(x, d)$ into **Source Space** $S = Q + \mathcal{K}(I)$ (which is non-zero only on reflecting walls and scattering media, while exact ray sweeping $\mathcal{T}(S)$ resolves all 16 directions and hard shadows) reduces network size to `< 50K` parameters (`~0.7 ms/call`), eliminates the angular anisotropy bottleneck observed in `exp_003`, and achieves strictly **faster wall-clock time** and **fewer sweeps** to `rel_res <= 1e-2` and `<= 1e-3` than both `base_anderson_m5` and `base_bicgstab` across all 25 held-out test scenes (`2000..2024`).
- **Headline metrics (identical to `exp_001`–`exp_003` — no metric swap):**
  1. Radiance-space relative residual $\| \mathcal{T}(Q + \mathcal{K}(I)) - I \|_2 / \|T(Q)\|_2$ and image relative L2 error $\|\Phi - \Phi_{\text{ref}}\|_2 / \|\Phi_{\text{ref}}\|_2$ at fixed budgets $K \in \{2, 4, 8, 16\}$.
  2. Converged count, sweeps, and wall-clock time (ms on RTX 3060) to reach `rel_res <= 1e-2` and `<= 1e-3` (max 64 sweeps).

## 2. Falsifier
- Claim is **REFUTED** if neither `source_nlo` nor `source_nlo_aa` strictly beats both `base_anderson_m5` and `base_bicgstab` in mean wall-clock ms to `rel_res <= 1e-3` (and `1e-2`), OR if any mandatory null control matches or beats it.

## 3. Frozen Protocol & Controls
- Identical engine (`64x64`, `D=16`, `C=3`, `step_size=1.0`, `dir_chunk=16`) and disjoint splits (`train_seeds=0..999`, `val_seeds=1000..1024`, `test_seeds=2000..2024`).
- Tuning budget: up to 2 training configs on `val_seeds` (`tuning_log.json`), then ONE frozen evaluation run on `test_seeds`.
- Null controls: `ctrl_untrained`, `ctrl_untrained_aa`, `ctrl_blind_zero`, `ctrl_scalar_heur` (`omega=1.1`).
