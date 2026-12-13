# Pre-Registration: exp_005_fast_v3

## 1. Claim & Headline Metrics
- **Hypothesis:** `FastLightOptimizerV3` (`65,089` params, `~1.5 ms/call`, feeding all 16 directional residual channels directly into the encoder `e0` + pre-cached inline 1-bounce local source context + `F.conv2d` basis projections + replay-buffer unsupervised training with best-val checkpoint selection) strictly beats BOTH `base_anderson_m5` and `base_bicgstab` in **mean sweeps AND mean wall-clock ms** to `rel_res <= 1e-2` and `<= 1e-3`, while outperforming all baselines & null controls across fixed sweep budgets `K in {2, 4, 8, 16}` on 25 held-out test scenes (`2000..2024`).
- **Headline metrics (identical to `exp_001`–`exp_004`):**
  1. Relative physics residual $\|r(I)\|_2 / \|T(Q)\|_2$ and image relative L2 error $\|\Phi - \Phi_{\text{ref}}\|_2 / \|\Phi_{\text{ref}}\|_2$ at `K in {2, 4, 8, 16}`.
  2. Converged count, sweeps, and wall-clock time (ms on RTX 3060) to `rel_res <= 1e-2` and `<= 1e-3`.

## 2. Falsifier
- Claim is **REFUTED** if neither `nlo_v3` nor `nlo_v3_aa` strictly beats `base_anderson_m5` and `base_bicgstab` in BOTH mean sweeps and mean wall-clock ms to `rel_res <= 1e-3` (and `<= 1e-2`), OR if any null control matches or beats it.

## 3. Frozen Protocol & Controls
- Engine: `64x64`, `D=16`, `C=3`, `step_size=1.0`, `dir_chunk=16`.
- Disjoint splits: `train_seeds=0..999`, `val_seeds=1000..1024`, `test_seeds=2000..2024`.
- Tuning budget: up to 2 configs on `val_seeds` (`tuning_log.json`), then ONE frozen run on `test_seeds`.
- Null controls: `ctrl_untrained`, `ctrl_untrained_aa`, `ctrl_blind_zero`, `ctrl_scalar_heur` (`omega=1.1`).
