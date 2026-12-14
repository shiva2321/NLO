# Pre-Registration: exp_010_3d_gi

## 1. Claim & Headline Metrics
- **Claim:** Extending our coupled discrete-ordinates solver + unsupervised Spherical-Harmonic 3D U-FNO (`Neural3DPreconditioner`) natively to **3D volumetric + surface radiative transfer** (`32x32x32 D=26` Fibonacci sphere quadrature, zero-shot generalization to `48x48x48 D=42` and anisotropic fog `g=0.55`) trained strictly on `TRAIN_SEEDS = 3000..3499` with zero precomputed data:
  1. Matches exact analytical 3D Beer-Lambert decay, homogeneous equilibrium ($I = q_v/\sigma_a$), and 3D White Furnace conservation ($I = 2.0$) to `< 1e-4` on both Rust CPU and native `sm_86` CUDA CUBIN kernels.
  2. Clears null controls (`ctrl_blind_zero`, `ctrl_untrained_fgmres`) and beats classical 3D CUDA baselines (`gmres`, `bicgstab`, `source_iter`) in **sweeps**, fixed-budget 3D radiance/fluence `L2` accuracy (`K=2, 4, 8`), AND **mean wall-clock solve time (`wall_ms` / `kern_ms`)** to `rel_res <= 1e-2` and `<= 1e-3` on `n = 25` held-out 3D `TEST_SEEDS = 4000..4024`.
- **Headline metrics (`TEST_SEEDS = 4000..4024`, `n = 25`):**
  1. Single 3D sweep ms vs single 3D U-FNO ms (`32³ D=26` & `48³ D=42`).
  2. Sweeps ± 95% CI, `kern_ms` ± 95% CI, `wall_ms` ± 95% CI to `rel_res <= 1e-2` and `<= 1e-3`, plus fixed `K=4, 8` image/volume `L2` error.

## 2. Falsifiers
- Physics correctness is **REFUTED** if 3D CUDA/CPU deviates from analytical Beer-Lambert / 3D White Furnace solutions by `> 5e-4`.
- Wall-clock claim is **REFUTED** per 3D resolution/threshold if Rust+CUDA 3D neural-Krylov fails to strictly beat both Rust+CUDA 3D `gmres` and `bicgstab` in mean `sweeps` and `wall_ms`.

## 3. Frozen Protocol
- Disjoint 3D seed splits: `TRAIN_SEEDS = 3000..3499`, `VAL_SEEDS = 3500..3524`, `TEST_SEEDS = 4000..4024`, RTX 3060 `sm_86`.
- Validation tuning budget: 3 candidate 3D U-FNO configurations (`lite3d_w6_m2`, `std3d_w8_m3`, `wide3d_w12_m3`), each evaluated on `VAL_SEEDS` (`n=25`) under both full `ufno_fgmres` and `oneshot_gmres` (`precond_steps=1`) to select the winner strictly before running `TEST_SEEDS` once.
- Frozen test regimes (`TEST_SEEDS = 4000..4024`, `n=25` each):
  1. In-distribution `32x32x32`, `D=26`, `phase_g=0.0` (`tol = 1e-2` and `1e-3`, plus fixed `K=4, 8` fluence `L2` error vs reference `tol=1e-6`).
  2. Zero-shot resolution & angular generalization `48x48x48`, `D=42`, `phase_g=0.0` (`tol = 1e-2` and `1e-3`, plus fixed `K=4, 8`).
  3. Anisotropic 3D scattering `32x32x32`, `D=26`, `phase_g=0.55` (`tol = 1e-2` and `1e-3`).
- Baselines: Rust+CUDA `source_iter`, `bicgstab`, `gmres` (plus Rust CPU `gmres` / `bicgstab` timing comparison).
- Null controls: `ctrl_untrained_fgmres` (fresh un-trained weights of winning config) and `ctrl_blind_zero` (`M(0) = 0`, equivalent to passing zeroed preconditioner output).
