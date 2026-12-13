# Claims Ledger

All project claims are tracked here with their verified evidence level per `GEMINI.md` §9 (`IMPLEMENTED`, `OBSERVED`, `REPRODUCED`, `CONTROLLED`, `GENERALIZES`, `REFUTED`, `UNAUDITED`).

| ID | Claim | Level | Exp ID | Results Path | Controls | Gate Tests | Date |
|---|---|---|---|---|---|---|---|
| C01 | 2D Discrete-Ordinates Radiative Transfer + Surface Reflection engine satisfies Beer-Lambert decay, homogeneous equilibrium ($I=q_v/\sigma_a$), coupled surface+media White Furnace conservation, opaque zero-leakage, and RGB color bleeding. | `IMPLEMENTED` | `exp_001_baselines` | [results.json](file:///d:/Neural_fluids/results/exp_001_baselines/results.json) | Analytical solutions | `tests/test_physics.py` (6/6 pass) | 2026-12-13 |
| C02 | Classical baselines established on 25 held-out scenes (`2000..2024`, RTX 3060): Source Iteration takes 22.8 sweeps (302.7 ms) to reach `rel_res <= 1e-3`; Anderson ($m=5$) takes 11.4 sweeps (186.6 ms); BiCGSTAB takes 12.2 sweeps (192.2 ms); Over-Relaxed SI ($\omega=1.3$) diverges on 18/25 scenes. | `REPRODUCED` | `exp_001_baselines` | [results.json](file:///d:/Neural_fluids/results/exp_001_baselines/results.json) | Analytical known-answer tests | `tests/test_solvers.py` (2/2 pass) | 2026-12-13 |
