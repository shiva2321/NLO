# Neural Light Optimizer (NLO-GI)

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Real-time global illumination and radiative transfer in Rust, CUDA (`sm_86`), and Vulkan hardware ray tracing (`VK_KHR_ray_query`). The engine runs with zero offline training datasets and zero baked lightmaps, and every experiment is logged alongside a claim ledger ([docs/CLAIMS.md](docs/CLAIMS.md)) that records failures and refuted ideas right next to the wins.

- **Full technical report (Markdown):** [docs/TECH_REPORT_NLO.md](docs/TECH_REPORT_NLO.md)
- **arXiv-style LaTeX report & PDF:** [docs/paper/nlo_report.tex](docs/paper/nlo_report.tex) · [docs/paper/nlo_report.pdf](docs/paper/nlo_report.pdf)
- **Claim ledger (123 claims, 49 refuted):** [docs/CLAIMS.md](docs/CLAIMS.md)
- **Archived earlier drafts:** [docs/PAPER_NBSRF.md](docs/PAPER_NBSRF.md) (through `exp_016`) and [docs/paper/nbsrf_gi.tex](docs/paper/nbsrf_gi.tex) (through `exp_025`)

![Path A vs Path B real-time architecture](docs/figures/chart_pipeline_arch.png)

## Where Things Stand (after `exp_042`)

On a single RTX 3060 at 1280×720 with no offline weights, the engine exposes two selectable paths through the same live swapchain viewer:

| Path / Arm | Role | `gpu_only_ms` (int / ext) | `2048-spp` `tm_ssim` (int / ext) | `hdr_mse` (int / ext) | Status (`docs/CLAIMS.md`) |
|---|---|---:|---:|---:|---|
| **Path A `u18` (`exp_040b` `W12_s2_Chkr`)** | Default recommended | 23.89 / 22.32 ms | 0.8092 / 0.8970 | 0.1345 / 0.0602 | `C116 OBSERVED` (beats `ReBLUR` 40/40 speed & 4/4 metrics int) |
| **Path A `u18` (`exp_042` `PathA_u18_Base`)** | True-mirror GGX (`α ≥ 0.001`) | 22.33 / 20.82 ms | 0.8073 / 0.8941 | 0.1689 / 0.0632 | `C120`/`C122 OBSERVED` |
| **Path A `T9` (`exp_040b` `W12_s1_Chkr_L8`)** | High-FPS tiled mode | 18.66 / 16.49 ms | 0.8016 / 0.8926 | 0.1351 / 0.0601 | `C116 OBSERVED` (`C117 REFUTED`: missed 16 ms gate) |
| **Path B `NVC_Both` (`exp_042`)** | Selectable online shadow CV | 23.75 / 22.02 ms | 0.8069 / 0.8938 | 0.1689 / 0.0632 | `C122 OBSERVED` vs `UniformSkip`; `C123 REFUTED` speed & `HashOnly` |
| **Classical `ReBLUR_Fixed_MIS` (`m17`)** | Baseline (`exp_042`) | 26.83 / 24.28 ms | 0.7881 / 0.8883 | 0.3312 / 0.0937 | Reference classical baseline |
| **Null `BlindZero_u18` (`exp_042`)** | Zeroed neural cache control | 16.53 / 14.06 ms | 0.7527 / 0.8829 | 0.1765 / 0.0641 | Confirms N-BSRF cache contributes load-bearing transport |

*Internal `int` = `TEST_SEEDS_EXP25` (n = 40 at `512-spp`, 10-scene diagnostic at `2048-spp`). External `ext` = `exp_039b` (4 unseen `.obj/.mtl` families × 5 views = n = 20 at `2048-spp`). `ReBLUR_Fixed_MIS` (`m17`) and `Muller-2021` (`m11`) are faithful in-engine CUDA re-implementations, not official vendor SDK binaries. The ~1.56 ms difference between `exp_040b` (`23.89 ms`) and `exp_042` (`22.33 ms`) reflects run-to-run GPU power/VRAM state (`ReBLUR` shifted identically, `28.42 → 26.83 ms` int), not `α_min = 0.001` (`+0.014 ms` in `exp_041b`). Because `exp_039b`–`exp_042` use mixed or 4-family suites (and dirty working trees during runs), those claims sit at `OBSERVED` rather than `REPRODUCED` or `CONTROLLED`.*

The honest summary across all 53 experiment directories is straightforward:

- The online neural radiance cache (`N-BSRF 5.0`) helps on multi-bounce lighting, beating `Null_BlindZero` by 36.1% on `tm_mse` (40/40 in `exp_040b`) and beating `ReBLUR_Fixed_MIS` on speed and HDR error.
- Attempts to make the spatial denoiser neural (U-Nets, `OnlineKPN`, `KPCN-WMMA`, and the `NeDO` conductance MLP) all lost to simple analytical filters on equal time or quality.
- Path B's online Neural Visibility Cache (`exp_042`) replaced 37.7% of ReSTIR shadow rays and 22.3% of bounce NEE shadow rays (58.9% in `NVC_RS` mode) and beat uniform random skipping on all four quality metrics, yet ran 1.19 ms slower than `CompactRS` and 0.81 ms slower than `HashOnly`. On RTX 3060 RT Cores, short binary shadow rays are simply cheaper than FP32 hash+MLP lookups.
- We also kept 49 `REFUTED` rows in [docs/CLAIMS.md](docs/CLAIMS.md), covering missed frame-time gates (20 ms `HighCov`, 16 ms `Tiled`), `BD-NBSRF`, 2-bounce mirror PSR, and our earlier `exp_037` normal-unpack bug.

## Selected Visual Comparisons

We replaced the old cramped 9-scene contact sheets in the README with single-scene 2×2 panels where individual reflections, shadows, and bugs are easy to check.

### Unseen thin-wall lighting (`ThinWallLanternLab`, `exp_039b`)
Four new `.obj/.mtl` scenes were tested in `exp_039b` with zero tuning and clean `2048-spp` references. Across the 6 cm limestone partition below, `u18` keeps the dark room dark (`0.9523` SSIM, `hdr_mse = 0.018` vs `ReBLUR` `0.059`, zero light leak).

![ThinWallLanternLab 2x2 comparison](docs/figures/fig_ext_thinwall.jpg)

### Fixing mirror frosting vs the PSR bug (`FireMirrorsRoom`, `exp_041b`)
Lowering eight legacy GGX roughness clamps from `α ≥ 0.012` to `α ≥ 0.001` cleared the frosted mirror mismatch without PSR (`18/20` wins on `tm_mse`, `hdr_mse`, `tm_ssim`, `20/20` on `grad_l1`, `+0.014 ms`). The bottom-right panel shows why 2-bounce Mirror PSR stayed off by default: rewriting `g_pos_t` made downstream ReSTIR use the wrong view vector, creating a bright streak on the left mirror edge (`C121 REFUTED`).

![Zoomed FireMirrorsRoom crops: confetti vs frosted clamp vs true GGX vs PSR edge streak](docs/figures/fig_zoom_firemirrors.jpg)

### Path A vs Path B speed–quality trade-off (`exp_042`)

![Path A vs Path B Pareto plot](docs/figures/chart_exp042_pareto.png)

More comparisons (`CyberHallPBR` neon-ceiling recovery, `AtelierStillLife`, `FireMirrorsRoom` confetti before the GGX fix, `CrytekSponza` Path A vs Path B, stage timings, oracle audit, and the claim tally) are in [docs/TECH_REPORT_NLO.md](docs/TECH_REPORT_NLO.md) and [docs/paper/nlo_report.pdf](docs/paper/nlo_report.pdf).

## Repository Layout

```text
rust/crates/
  nlo_core/   SAH BVH/TLAS, .obj/.mtl loader, 2-bone LBS skinning, PBR atlas, 2D/3D CPU solvers
  nlo_cuda/   sm_86 CUDA kernels (N-BSRF, NVC, ReSTIR/TLAS trace, SVGF/TAA, FNO, 2D/3D RT)
  nlo_vk/     Vulkan 1.3 VK_KHR_ray_query wavefront tracer + Win32 CUDA-Vulkan swapchain viewer
  nlo_py/     PyO3 Python bindings (nlo_rs)
  nlo_cli/    Standalone renderer and live interactive viewer binary
src/nlo/      Python physics, inverse lighting, training scripts, and interactive studio
scripts/      Pre-registered benchmark runners, tuners, analysis, and figure generator
tests/        Physics, parity, solver, and GI tests
results/      exp_001..exp_042 PREREG.md, SUMMARY.md, and results.json artifacts
docs/         TECH_REPORT_NLO.md, paper/nlo_report.{tex,pdf}, CLAIMS.md, figures/
.integrity/   Automated integrity gates (lint, results metadata, claim ledger, file locks)
```

Third-party `.obj`/`.mtl` meshes (`assets/`) and local render dumps (`results/*/renders/`) are excluded via `.gitignore` so the repository stays lean.

## Build & Run

### Prerequisites
- Windows 11 with an NVIDIA RTX GPU (`sm_86` or compatible) and CUDA Toolkit (`nvcc`)
- Vulkan SDK (`VK_KHR_ray_query` driver)
- Rust toolchain (`cargo`), Python 3.12+ (`numpy`, `matplotlib`, `pillow`, `pytest`, `maturin`)
- Optional: MiKTeX (`pdflatex`) to rebuild `docs/paper/nlo_report.pdf`

### 1. Build the CLI and live viewer
```powershell
$env:CARGO_PROFILE_RELEASE_LTO = "false"
cargo build --manifest-path rust/Cargo.toml --release -p nlo_cli
```

*(Setting `CARGO_PROFILE_RELEASE_LTO="false"` avoids LLVM link-time OOM on Windows; `rust/Cargo.toml` also sets `opt-level = 0` for `nlo_cuda` to match `nlo_py`.)*

### 2. Run the live interactive viewer
Pass any built-in scene name (`SkinnedArena`, `CyberHallPBR`, `CrytekSponza`, `TexturedVilla`, etc.) or a direct path to an `.obj` file:

```powershell
.\rust\target\release\nlo_cli.exe --vk-live SkinnedArena 1280 720 1
.\rust\target\release\nlo_cli.exe --vk-live path\to\scene.obj 1280 720 1
```

Viewer controls (verified in [interop_viewer.rs](rust/crates/nlo_vk/src/interop_viewer.rs)):
- `1` `PathA_Fast_u18` (default) · `2` `PathA_Sharp_u19` · `3` `PathA_MaxFPS_T9`
- `4` `PathB_NVC_Both` (`C123`: slower on RTX 3060) · `5` `Classical_ReBLUR_m17`
- `6` `Null_BlindZero` · `7` `PathB_NVC_HashOnly` (`C123`)
- `P` toggle Mirror PSR · `G` toggle GGX `α_min` (`0.001` / `0.012`) · `R` reset temporal/cache state
- `WASD` / `Q` / `E` move · Arrow keys look · `Space` pause · `Esc` quit

Headless render example:
```powershell
.\rust\target\release\nlo_cli.exe --aaa SkinnedArena 640 360 19
```

### 3. Optional: Python bindings, tests, gates, and benchmark assets
```powershell
python scripts/download_benchmarks.py
python scripts/generate_exp039b_scenes.py
maturin build --manifest-path rust/crates/nlo_py/Cargo.toml --release
pip install --no-deps --force-reinstall rust/crates/nlo_py/target/wheels/nlo_rs-*.whl

cargo test --release -p nlo_vk --lib test_viewer_presets_match_paths
pytest -v tests
python .integrity/run_gates.py --fast
```

### 4. Regenerate report charts & PDF
```powershell
python scripts/build_report_figures.py
cd docs/paper; pdflatex -interaction=nonstopmode nlo_report.tex; pdflatex -interaction=nonstopmode nlo_report.tex
```

## License

Licensed under [Apache-2.0](LICENSE). Downloaded third-party meshes remain under their original repository licenses and are ignored by git.
