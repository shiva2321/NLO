# Pre-Registration: exp_001_baselines

## 1. Claim & Headline Metric
- **Purpose:** Validate the 2D coupled Radiative Transfer + Surface Global Illumination physics engine and establish honest classical baseline convergence speed (wall-clock time in ms and sweep count to reach relative residual $\le 10^{-3}$) across heterogeneous rooms with high-albedo walls and participating media.
- **Headline metrics (lower is better):**
  1. Final relative residual $\|r(I^{(k)})\|_2 / \|Q_{\text{ref}}\|_2$ after $k \in \{1, 2, 4, 8, 16, 32\}$ transport sweeps.
  2. Wall-clock time (ms on NVIDIA RTX 3060) to reach relative residual $\le 10^{-3}$ and $\le 10^{-4}$.

## 2. Falsifier
- Any analytical physics unit test failing (Beer-Lambert law, homogeneous equilibrium $I = Q/\sigma_a$, opaque occlusion zero-leakage, or energy bounds), or classical Anderson Acceleration / BiCGSTAB failing to match tight reference solutions on known-answer systems.

## 3. Frozen Protocol
- **Grid resolution:** $64 \times 64$, discrete ordinates $D = 16$ directions, step size $\Delta s = 1.0$ cell, max ray distance $S_{\max} = 92$ steps ($\lceil \sqrt{64^2 + 64^2} \rceil$).
- **Disjoint Seeds:**
  - `train_seeds`: `0..999` (unused in `exp_001`)
  - `val_seeds`: `1000..1099` (unused in `exp_001`)
  - `test_seeds`: `2000..2024` (25 held-out procedural test scenes with mixed walls, area lights, and dense high-albedo fog/smoke)
- **Reference Oracle:** Source Iteration / BiCGSTAB run to relative residual $< 10^{-7}$ (max 500 sweeps).
- **Baselines Tested:**
  1. Source Iteration (standard 1-bounce Jacobi iteration)
  2. Over-Relaxed Source Iteration ($\omega$-SI, $\omega = 1.3$ tuned on known-answer / `val_seeds`, never `test_seeds`)
  3. Anderson Acceleration (AA, history $m = 5$)
  4. Matrix-free BiCGSTAB

## 4. Oracles & Controls
- No learned model in `exp_001`. Every baseline is unit-tested against a closed-form analytical 2D test before benchmarking.
