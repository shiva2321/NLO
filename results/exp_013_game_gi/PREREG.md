# Pre-registration: exp_013_game_gi

Written BEFORE any run. Changing anything below after seeing results = a NEW experiment ID (GEMINI.md section 2.2).

- **Claim (one sentence):** Across diverse multi-thousand-triangle game scenes (`ArchVilla` thin-wall interior, `Colonnade` sunlit outdoor courtyard, `NeonCorridor` 24-emitter corridor) and `.obj` meshes, our pure-CUDA BVH2 + Spatiotemporal ReSTIR DI + 5-level normal-biased Hash-NRC + Albedo-Demodulated SVGF engine achieves lower HDR MSE and higher SSIM than equal-wall-clock pure Monte Carlo, direct-only rendering (`NoNRC`), and all structural/input null controls at interactive HD (`960x540` / `1280x720`) frame rates without offline training data.
- **Headline task metric (and direction):** Held-out Linear HDR Mean Squared Error (`MSE ↓`) vs 128-spp 10-bounce unbiased BVH path-traced reference across `n = 24` disjoint test scenes (`960x540`, frame 15 of dynamic camera motion), alongside sRGB SSIM (`↑`), PSNR (`↑`), frame latency (`ms/f ↓`), `720p` async throughput, dynamic-lighting recovery MSE, and 6cm thin-wall dark/bright contrast.
- **Falsifier (result that would refute the claim):** Either `ZeroInd (gi_mode=0)` or `Hyb1B (gi_mode=1)` fails to beat mean `EqualTime_PureMC`, `NoNRC`, or `Ctrl_BlindZero` on `TEST_SEEDS_GAME`, fails to beat `Ctrl_StaticWrong` after dynamic emitter shifts/scaling, or runs slower than `50 ms/frame` at `720p`.

## Frozen protocol
- Data / environment / constants: Procedural BVH2 game-scene suite (`ArchVilla`, `Colonnade`, `NeonCorridor`, ~1,200–3,200+ tris each) + subdivided Wavefront `.obj/.mtl` room (`>2,000` tris); 12-bin SAH BVH2 (`bvh_mesh.rs`); `HASH_LEVELS = 5` (`16^3..256^3`), `HASH_SIZE = 32768`, `F_DIM = 2`, `IN_DIM = 32` (`H_DIM = 32`), total params `330,947`; `16`-frame camera sweep (`960x540`) for static scene test; `12+12`-frame dynamic emitter shift+scale sequence.
- Inputs / sensors / features (and which are oracles): Primary G-buffer hits `(pos, wo, normal, rough, eff_albedo)` and analytic camera motion vectors (no ground-truth radiance or oracle test targets given to predictor; online training queries self-consistent 3-bounce suffix + BSDF/CDF NEE from BVH geometry).
- Reward / loss / objective: Relative-L2 HDR indirect radiance loss `(pred - target)^2 / (sg(pred)^2 + 0.01)` with grid L2 decay `2e-4` and EMA smoothing.
- Training budget: Frozen validation-selected `(train_steps, train_rays, lr, ema_decay)` per frame from `out_bias = -4.0` cold initialization over the 16-frame trajectory (logged in `results/exp_013_game_gi/tuning_log.json`).
- Evaluation size and success criterion (absolute, not relative to a baseline failing): `n = 24` disjoint held-out test seeds (`8` per family), mean HDR `MSE < 0.08`, mean sRGB `SSIM > 0.72`, `720p` frame time `< 25 ms/frame` (`>= 40 FPS`), and strict dominance over `EqualTime_PureMC`, `NoNRC`, `Ctrl_BlindZero`, `Ctrl_Untrained`, and ablations (`Abl_NoSVGF`, `Abl_NoReSTIR`, `Abl_CoarseGrid_L2`).
- Seeds: validation=`[9000..9020]` (`n=21`, 7 per family)  test=`[9500..9523]` (`n=24`, 8 per family, strictly disjoint).

## Controls and baselines (run BEFORE the headline)
- Null controls:
  - `Ctrl_Untrained`: cold `step = 0` weights (`train_steps = 0`, `out_bias = -4.0`)
  - `Ctrl_BlindZero`: all spatial/angular Hash-NRC features zeroed (`blind_zero = True`)
  - `Ctrl_NoNRC`: direct ReSTIR DI + SVGF only (`use_nrc = False`)
  - `Ctrl_StaticWrong`: frozen stale Hash-NRC weights from prior lighting when emitters shift+scale (`train_steps = 0` after shift)
- Structural ablations:
  - `Abl_NoSVGF`: `use_svgf = False`
  - `Abl_NoReSTIR`: `use_restir = False` (uniform 1-sample NEE)
  - `Abl_CoarseGrid_L2`: `max_hash_levels = 2` (coarse grids `16^3, 32^3` only)
- Baselines:
  - `PureMC_1spp`: 1-spp unbiased 10-bounce BVH path tracer
  - `EqualTime_PureMC`: per-scene calibrated `spp` achieving `ms >= ZeroInd ms`

## Tuning budget
- Configurations allowed on validation data: Up to 6 validation configurations on `VAL_SEEDS_GAME = 9000..9020` (`640x360` quick sweep + `960x540` finalist check).
- Log file: `results/exp_013_game_gi/tuning_log.json`

## Reporting
- Results file with run metadata: `results/exp_013_game_gi/results.json` (using `.integrity/results_meta.py`)
- Visual artifact: `results/exp_013_game_gi/game_gi_showcase.png` (inspected via `read_file`)
- Ledger row to update: `docs/CLAIMS.md` -> `C32..C36`
