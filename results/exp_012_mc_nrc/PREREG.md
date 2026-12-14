# Pre-Registration: exp_012_mc_nrc

## 1. Claim & Headline Metrics
- **Claim:** In continuous analytical 3D environments with multi-bounce walls, oriented glossy/diffuse boxes, glossy spheres, area lights, and optional Henyey-Greenstein participating fog (`McScene3D`), an online self-consistent Neural Radiance Cache (`CudaNrcWorkspace`, `66,851` params) trained purely live from scene paths (**zero precomputed training data**) achieves lower full-image MSE / RMSE and higher PSNR & SSIM than:
  1. All null controls (`ctrl_untrained`, `ctrl_blind_zero`, `ctrl_static_wrong_scene`, and `ablation_no_bootstrap`);
  2. Equal-wall-clock **Pure Unbiased 12-bounce Monte Carlo (`mc_equal_time`)** at both interactive real-time streaming budgets (`~8-10 ms/frame` over a 12-frame sequence) and single-frame cold-start equal-time budgets (`~15 ms`, `~28 ms`) at `256x256` and `512x512`.
- **Headline metrics (`TEST_SEEDS_MC = 8000..8024`, `n = 25`, RTX 3060 `sm_86`, vs `1024 spp` MC reference):**
  - Full-image linear MSE, RMSE, tonemapped sRGB PSNR (dB) and SSIM (mean $\pm$ 95% CI, plus min/max/per-seed values), actual measured GPU wall-clock `ms`, and diffuse/indirect component MSE vs `mc_equal_time` and controls.

## 2. Falsifiers
- Per regime (`cold_256`, `cold_512`, `stream_256`, `stream_512`), the equal-time superiority claim is **REFUTED** if the validation-selected `online_nrc` configuration fails to achieve strictly lower mean full-image **MSE** (and higher **PSNR**) than equal-wall-clock `mc_equal_time`, or fails to clear `ctrl_untrained`, `ctrl_blind_zero`, and `ctrl_static_wrong_scene`.

## 3. Frozen Protocol
- **Disjoint splits:** `TRAIN_SEEDS_MC = 7000..7199`, `VAL_SEEDS_MC = 7500..7524` (`n=25`), `TEST_SEEDS_MC = 8000..8024` (`n=25`). Zero overlap with any `open` or `dense` PDE splits (`0..6024`).
- **Tuning budget on `VAL_SEEDS_MC`:** Evaluate `cache_mode in {ind_b0, scat_b1}` $\times$ `lr_start in {0.008, 0.015, 0.022}` $\times$ `step/spp` allocations (`<= 12` configurations total), strictly logging every config in `results/exp_012_mc_nrc/tuning_log.json` with `_meta`.
- **Equal-time calibration:** `mc_equal_time` measures exact per-spp MC timing on each test seed / warmup and runs the maximum integer `spp >= 1` whose measured wall-clock ms does not exceed (or matches within `<= 0.5 ms`) the `online_nrc` wall-clock time on the same GPU.
- **Frozen test run:** Once on `TEST_SEEDS_MC` (`scripts/run_exp012_mc.py`), recording `_meta` via `.integrity/results_meta.py`.
