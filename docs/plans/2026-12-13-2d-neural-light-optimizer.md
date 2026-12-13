# 2D Neural Light Optimizer (NLO) — Implementation Plan

**Goal:** Build from scratch an unsupervised, NeDO-inspired ultra-tiny (<100K parameters) learned iterative solver for coupled 2D surface global illumination + volumetric participating media (smoke/fog), trained purely from physics equation residuals with zero precomputed ground-truth renders, and demonstrate faster wall-clock convergence than strong classical iterative solvers on an RTX 3060 while running interactively in real time.

**Architecture:**
1. **Exact 2D Radiative Transfer + Surface Reflection Physics Engine (`src/nlo/physics/`)**:
   - Discrete-ordinates ($S_N$) grid formulation over $D$ directions on an $H \times W$ domain supporting vacuum/air, opaque reflecting/emitting walls (exact hard occlusion), and heterogeneous participating media ($\sigma_a, \sigma_s$, isotropic/Henyey-Greenstein phase $g$).
   - Exact single-bounce transport operator $\mathcal{T}$ (ray marching / DDA along all $D$ angles on GPU) + local scattering/reflection source operator $\mathcal{K}$, yielding exact fixed-point equation $I = \mathcal{T}(Q + \mathcal{K} I)$ and exact residual $r(I) = \mathcal{T}(Q + \mathcal{K} I) - I$.
2. **Classical Reference & Baselines (`src/nlo/physics/solvers.py`)**:
   - Tight-tolerance reference oracle, Classical Source Iteration, Over-Relaxed Jacobi ($\omega$-SI), Anderson Acceleration (AA), and BiCGSTAB.
3. **Tiny Multi-Scale Residual Optimizer (`src/nlo/model/`)**:
   - NeDO-inspired iterative solver (<100K params): takes current physics residual $r^{(k)}$, previous residual $r^{(k-1)}$, previous update $\Delta I^{(k-1)}$, and optical medium context; applies multi-scale spatial+angular residual correction + physical bounds ($I \ge 0$, zero inside solids) + final exact 1-bounce transport projection for razor-sharp shadows.
4. **Unsupervised Training & Rigorous Evaluation (`src/nlo/train/`, `src/nlo/eval/`)**:
   - Train purely on physics residual $\|r(I^{(k)})\|_2^2$ on procedural 2D scenes (`train_seeds` disjoint from `val_seeds` and `test_seeds`).
   - Compare on 20+ held-out test scenes against all classical baselines and mandatory null controls (untrained init, blind test, constant/heuristic step).
5. **Interactive Real-Time Viewer (`src/nlo/viz/`)**:
   - Live RTX 3060 interactive 2D room/fog editor comparing classical vs. learned solver FPS and accuracy.

**Tech Stack:** Python 3.12, PyTorch 2.6 (`cuda`), NumPy, SciPy, Matplotlib, Pytest.

---

## Milestones
- [ ] **M1:** Project setup, Git repo, `CLAIMS.md`, `PREREG.md`.
- [ ] **M2:** Exact 2D physics engine (`scene.py`, `transport.py`) + analytical & invariant unit tests.
- [ ] **M3:** Classical baselines (`solvers.py`) + unit tests + `exp_001` baseline benchmark on RTX 3060.
- [ ] **M4:** Tiny learned iterative optimizer (<100K params) + unit tests + null controls + `exp_002` pre-registered training & evaluation.
- [ ] **M5:** Iterative improvement loop (architecture/loss refinements based on measured bottlenecks) toward faster wall-clock convergence than strong classical baselines.
- [ ] **M6:** Real-time interactive visualizer on RTX 3060, then scale learnings toward 3D.
