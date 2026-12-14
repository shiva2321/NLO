# Pre-Registration: exp_011_dense_media

## 1. Claim & Headline Metrics
- **Claim:** In **optically thick, high-albedo closed environments** ($\omega_0 \approx 0.96\text{--}0.995$, wall albedo $\approx 0.88\text{--}0.98$, background + dense clouds where classical `source_iter` needs $> 120\text{--}200$ sweeps and Krylov needs $\approx 24\text{--}35$ sweeps), unsupervised U-FNO preconditioners trained purely from physics residuals on `TRAIN_SEEDS_DENSE = 5000..5499` (zero precomputed ground truth):
  1. Clear all null controls (`ctrl_untrained`, `ctrl_blind_zero`, and open-room transfer control `ctrl_open_transfer`) across sweeps and low-budget radiance L2 (`K = 4, 8, 16`).
  2. Strictly beat native Rust+CUDA `gmres`, `bicgstab`, and `source_iter` in **BOTH mean sweeps AND mean GPU wall-clock time (`wall_ms` / `kern_ms`)** to `rel_res <= 1e-2` and `<= 1e-3` on `n = 25` held-out `TEST_SEEDS_DENSE = 6000..6024` across 2D (`64x64 D=16`, zero-shot `128x128 D=32`) and 3D (`32x32x32 D=26`, zero-shot `48x48x48 D=42`).
- **Headline metrics (`TEST_SEEDS_DENSE = 6000..6024`, `n = 25`):**
  1. Mean sweeps $\pm$ 95% CI, pure kernel time `kern_ms` $\pm$ 95% CI, and full host-side `wall_ms` $\pm$ 95% CI to `rel_res <= 1e-2` and `<= 1e-3`.
  2. Fixed-budget relative fluence L2 error at `K = 4, 8, 16` against `tol=1e-6` GMRES reference.

## 2. Falsifiers
- Per dimension (2D/3D), resolution, and tolerance (`1e-2`, `1e-3`), the wall-clock superiority claim is **REFUTED** if the selected validation-winner neural-Krylov method fails to achieve strictly lower mean `sweeps` AND strictly lower mean `wall_ms` than both `gmres` and `bicgstab`, or fails to beat `ctrl_untrained` and `ctrl_blind_zero`.

## 3. Frozen Protocol
- Disjoint seed splits: `TRAIN_SEEDS_DENSE = 5000..5499`, `VAL_SEEDS_DENSE = 5500..5524` (`n=25`), `TEST_SEEDS_DENSE = 6000..6024` (`n=25`). Zero overlap with prior open-room splits (`0..4024`). Hardware: RTX 3060 `sm_86`.
- Tuning budget on `VAL_SEEDS_DENSE`:
  - 2D: 2 U-FNO architectures (`dense2d_w10_m6`, `dense2d_w16_m6`) $\times$ 5 Krylov dispatch strategies (`ufno_fgmres`, `fgmres_k4`, `fgmres_k2`, `oneshot_gmres`, `oneshot_bicgstab`).
  - 3D: 2 U-FNO architectures (`dense3d_w8_m4`, `dense3d_w10_m4`) $\times$ 5 Krylov dispatch strategies (`ufno_fgmres`, `fgmres_k4`, `fgmres_k2`, `oneshot_gmres`, `oneshot_bicgstab`).
- Frozen test run: once on `TEST_SEEDS_DENSE = 6000..6024` (`scripts/run_exp011_dense.py`), recording `_meta` via `.integrity/results_meta.py`.
