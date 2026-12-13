# Pre-Registration: exp_002_neural_solver

## 1. Claim & Headline Metric
- **One-sentence claim:** An ultra-tiny (<100K parameters) scale-equivariant, multi-scale residual optimizer trained completely unsupervised from the 2D Radiative Transfer physics residual converges to target relative residual (`<= 1e-3` and `<= 1e-2`) in fewer sweeps and lower wall-clock time on an RTX 3060 than Source Iteration, Over-Relaxed SI, Anderson Acceleration (`m=5`), and BiCGSTAB.
- **Headline metrics (lower is better):**
  1. Relative physics residual $\|r(I)\|_2 / \|T(Q)\|_2$ at fixed budgets $K \in \{2, 4, 8, 16\}$ sweeps.
  2. Wall-clock time (ms on RTX 3060) and sweeps to reach `rel_res <= 1e-2` and `rel_res <= 1e-3` (with fallback convergence up to max 64 sweeps).

## 2. Falsifier
The claim is **REFUTED** if on held-out `test_seeds` (`2000..2024`):
1. The trained solver fails to beat both Anderson Acceleration (`m=5`) and BiCGSTAB in mean wall-clock time to `rel_res <= 1e-3` or in mean relative residual at `K=2, 4` sweeps; OR
2. Any mandatory null control (untrained network, blind zero-residual input, or tuned scalar relaxation heuristic) matches or beats the trained solver.

## 3. Frozen Protocol
- **Physics Engine:** Identical to `exp_001_baselines` (`64x64`, `D=16`, `C=3`, `step_size=1.0`, `dir_chunk=16`).
- **Disjoint Splits:**
  - `train_seeds`: `0..999` (procedural 2D scenes, zero ground-truth precomputed renders)
  - `val_seeds`: `1000..1024` (25 validation scenes for tuning configs & scalar heuristic)
  - `test_seeds`: `2000..2024` (25 held-out test scenes, untouched during training & tuning)
- **Model Constraints:** Total trainable parameters `< 100,000`, linear scale equivariant, RGB channel equivariant, exact fixed point preservation ($r=0 \implies \Delta I=0$), and final sweep projection $G^{(K-1)} = \mathcal{T}(Q + \mathcal{K}(I^{(K-1)}))$.
- **Training Loss:** Unsupervised unrolled residual minimization over $K_{\text{train}}$ steps using only physics equation residuals $\|r(I^{(k)})\|_2 / \|T(Q)\|_2$ (zero reference target images).

## 4. Baselines & Null Controls
- **Classical Baselines (re-run in same script on identical test scenes):** Source Iteration, Anderson Acceleration (`m=5`), BiCGSTAB.
- **Null Controls:**
  1. `untrained_init`: Randomly initialized `NeuralLightOptimizer` with identical loop.
  2. `blind_zero_residual`: Trained `NeuralLightOptimizer` with $(r^{(k)}, r^{(k-1)}, \Delta I^{(k-1)})$ replaced by zeros at inference.
  3. `scalar_heuristic`: $I^{(k+1)} = \max(0, G^{(k)} + \alpha r^{(k)})$ with $\alpha$ tuned on `val_seeds`.

## 5. Tuning Budget
- At most 4 configurations evaluated on `val_seeds` (`1000..1024`), every trial recorded in `results/exp_002_neural_solver/tuning_log.json`, followed by ONE frozen evaluation run on `test_seeds` (`2000..2024`).
