# Pre-Registration: exp_008_rust_cuda

## 1. Claim & Headline Metrics
- **Hypothesis:** Replacing Python/PyTorch runtime & dispatch with our from-scratch Rust + custom CUDA PTX system (`nlo_cuda` + `nlo_core` + `nlo_rs`):
  1. Preserves exact physics & neural numerical parity (`< 2e-4` relative diff vs PyTorch) on both CPU (`nlo_core`) and CUDA (`nlo_cuda`).
  2. Dramatically speeds up EVERY solver (`SourceIter`, `Anderson m=5`, `BiCGSTAB`, `GMRES`, `U-FNO+FGMRES`) vs PyTorch CUDA (`exp_006`/`exp_007`), and shrinks U-FNO preconditioner latency from `~1.5 ms` down to `< 0.5 ms` via fused tiled conv + shared-memory FFT + zero-alloc MGS/Givens kernels.
  3. Tests on held-out `TEST_SEEDS = 2000..2024` (`n = 25`) across `64x64 D=16`, zero-shot `128x128 D=32`, and `64x64 D=16 g=0.55` whether native **Rust+CUDA `ufno_fgmres`** beats native **Rust+CUDA `gmres` and `bicgstab`** in BOTH sweeps AND mean wall-clock ms to `rel_res <= 1e-2` and `<= 1e-3`.
- **Headline metrics (`TEST_SEEDS = 2000..2024`, `n = 25`):**
  1. Single-call neural preconditioner latency (`ms/call` at `64x64` & `128x128`) and single-sweep transport latency (`ms/sweep`).
  2. Mean sweeps ± 95% CI and pure GPU solve wall-clock time (`ms` ± 95% CI, excluding one-time weights upload, including per-scene optical prep) to `rel_res <= 1e-2` and `<= 1e-3` across Rust+CUDA `ufno_fgmres`, `ctrl_blind_zero`, `gmres`, `bicgstab`, `anderson_m5`, `source_iter`, plus Rust+CPU timings and PyTorch reference timings.

## 2. Falsifiers
- Parity claim is **REFUTED** if Rust+CPU or Rust+CUDA solutions deviate by `> 5e-4` relative error from PyTorch.
- Rust wall-clock speedup claim over Rust classical solvers is **REFUTED** per resolution/threshold if Rust+CUDA `ufno_fgmres` mean solve `ms` fails to strictly beat Rust+CUDA `gmres` and `bicgstab` (reported honestly for each resolution!).

## 3. Frozen Protocol
- `TEST_SEEDS = 2000..2024`, weights from `results/exp_007_ufno_plus/ufno_plus.nlom` (trained strictly on `TRAIN_SEEDS 0..999`), RTX 3060.
