# Pre-Registration: exp_009_fast_wall

## 1. Claim & Headline Metrics
- **Claim:** Decoupling the neural multi-bounce estimator from every Krylov iteration—via either **One-Shot U-FNO Jump-Start (`oneshot_bicgstab` / `oneshot_gmres`)** or a **lightweight `ufno_lite` (`base_width=8, modes=4`)** trained strictly on `TRAIN_SEEDS = 0..999` and selected on `VAL_SEEDS = 1000..1024`—strictly beats native Rust+CUDA `gmres` and `bicgstab` in **both sweep count AND mean GPU wall-clock time (`wall_ms` / `kern_ms`)** to `rel_res <= 1e-2` and `<= 1e-3` across `64x64 D=16`, zero-shot `128x128 D=32`, and `64x64 D=16 g=0.55`. Additionally, **temporal warm-start (`init_rad`)** on dynamic scene perturbations achieves `rel_res <= 1e-3` faster than cold-start Krylov.
- **Headline metrics (`TEST_SEEDS = 2000..2024`, `n = 25`):**
  1. Mean sweeps ± 95% CI, pure kernel solve time (`kern_ms` ± 95% CI), and full Rust+CUDA wall time (`wall_ms` ± 95% CI) to `rel_res <= 1e-2` and `<= 1e-3`.
  2. Dynamic temporal warm-start speedup (cold vs warm `BiCGSTAB` / `GMRES` on perturbed emitter scenes).
- **Baselines & Null Controls:**
  - Native Rust+CUDA `gmres`, `bicgstab`, `ufno_fgmres`, `source_iter`, `ctrl_blind_zero`, `ctrl_untrained_oneshot`.
- **Tuning budget:** Up to 4 architecture/strategy candidates on `VAL_SEEDS = 1000..1024`, logged in `results/exp_009_fast_wall/tuning_log.json`.

## 2. Falsifiers
- At any resolution (`64x64`, `128x128`, `g=0.55`) and tolerance (`1e-2`, `1e-3`), the wall-clock speedup claim is **REFUTED** if the selected neural-Krylov method fails to achieve both strictly lower mean `sweeps` AND strictly lower mean `wall_ms` than both `rust_cu_gmres` and `rust_cu_bicgstab` on `TEST_SEEDS = 2000..2024`.
- Notice that `oneshot` or `ufno_lite` must also strictly beat `ctrl_untrained_oneshot` and `ctrl_blind_zero` in sweeps/time, proving learned optical multi-bounce transport rather than arbitrary initialization.

## 3. Frozen Protocol
- `TRAIN_SEEDS = 0..999` only, `VAL_SEEDS = 1000..1024` (`n=25`) for tuning, frozen evaluation once on `TEST_SEEDS = 2000..2024` (`n=25`), RTX 3060 `sm_86`.
