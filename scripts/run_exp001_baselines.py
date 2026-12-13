"""Run exp_001_baselines per results/exp_001_baselines/PREREG.md."""

from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path
from typing import Any
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.physics.scene import generate_scene, TEST_SEEDS
from nlo.physics.solvers import (
    solve_anderson,
    solve_bicgstab,
    solve_overrelaxed,
    solve_source_iteration,
)
from nlo.physics.transport import RadiativeTransport2D


def summary_stats(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": min(vals),
        "max": max(vals),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W, D, C = 64, 64, 16, 3
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0, dir_chunk=16).to(device)
    seeds = list(TEST_SEEDS[:25])  # 2000..2024
    budgets = [1, 2, 4, 8, 16, 32]

    # Warm up CUDA kernels on a dummy validation scene (never test set)
    warm = generate_scene(seed=1000, height=H, width=W, channels=C, device=device)
    _ = solve_source_iteration(engine, warm, max_sweeps=4, tol=None)
    if device.type == "cuda":
        torch.cuda.synchronize()

    solvers = {
        "source_iter": lambda eng, sc, b, qn: solve_source_iteration(eng, sc, max_sweeps=b, tol=None, q_norm=qn),
        "overrelaxed_1.3": lambda eng, sc, b, qn: solve_overrelaxed(eng, sc, omega=1.3, max_sweeps=b, tol=None, q_norm=qn),
        "anderson_m5": lambda eng, sc, b, qn: solve_anderson(eng, sc, history=5, max_sweeps=b, tol=None, q_norm=qn),
        "bicgstab": lambda eng, sc, b, qn: solve_bicgstab(eng, sc, max_sweeps=b, tol=None, q_norm=qn),
    }

    per_budget: dict[str, dict[str, dict[str, Any]]] = {str(b): {} for b in budgets}
    for b in budgets:
        for name, fn in solvers.items():
            rels: list[float] = []
            times: list[float] = []
            for s in seeds:
                scene = generate_scene(seed=s, height=H, width=W, channels=C, device=device)
                qn = float(engine.primary_emission(scene).norm().item()) + 1e-8
                res = fn(engine, scene, b, qn)
                rels.append(res.rel_residual)
                times.append(res.elapsed_ms)
            per_budget[str(b)][name] = {
                "rel_residual": summary_stats(rels),
                "elapsed_ms": summary_stats(times),
                "per_seed_rel_residual": rels,
                "per_seed_elapsed_ms": times,
            }
        print(f"Completed budget={b}", flush=True)

    # Time-to-threshold (rel_residual <= 1e-3 and <= 1e-4, max 128 sweeps)
    thresholds = [1e-3, 1e-4]
    ttt: dict[str, dict[str, Any]] = {}
    for thr in thresholds:
        ttt[str(thr)] = {}
        for name, fn_name in [
            ("source_iter", lambda eng, sc, qn, t: solve_source_iteration(eng, sc, max_sweeps=128, tol=t, q_norm=qn)),
            ("overrelaxed_1.3", lambda eng, sc, qn, t: solve_overrelaxed(eng, sc, omega=1.3, max_sweeps=128, tol=t, q_norm=qn)),
            ("anderson_m5", lambda eng, sc, qn, t: solve_anderson(eng, sc, history=5, max_sweeps=128, tol=t, q_norm=qn)),
            ("bicgstab", lambda eng, sc, qn, t: solve_bicgstab(eng, sc, max_sweeps=128, tol=t, q_norm=qn)),
        ]:
            sweeps_list, ms_list, reached = [], [], 0
            for s in seeds:
                scene = generate_scene(seed=s, height=H, width=W, channels=C, device=device)
                qn = float(engine.primary_emission(scene).norm().item()) + 1e-8
                res = fn_name(engine, scene, qn, thr)
                sweeps_list.append(float(res.sweeps))
                ms_list.append(res.elapsed_ms)
                if res.rel_residual <= thr:
                    reached += 1
            ttt[str(thr)][name] = {
                "converged_count": reached,
                "total_seeds": len(seeds),
                "sweeps": summary_stats(sweeps_list),
                "elapsed_ms": summary_stats(ms_list),
            }

    out = {
        "metadata": build_metadata(
            exp_id="exp_001_baselines",
            seeds=seeds,
            config={"height": H, "width": W, "num_dirs": D, "channels": C, "step_size": 1.0, "dir_chunk": 16},
            command=" ".join(sys.argv),
        ),
        "per_budget": per_budget,
        "time_to_threshold": ttt,
    }
    out_path = Path("results/exp_001_baselines/results.json")
    save_json(out_path, out)

    print("=== exp_001_baselines (25 held-out test scenes, RTX 3060) ===")
    for b in budgets:
        print(f"\n-- Budget = {b} sweeps --")
        for name in solvers:
            r = per_budget[str(b)][name]["rel_residual"]
            t = per_budget[str(b)][name]["elapsed_ms"]
            print(f"  {name:16s} | rel_res = {r['mean']:.4e} +/- {r['ci95']:.2e} | time = {t['mean']:.2f} ms")

    for thr in thresholds:
        print(f"\n-- Time to rel_res <= {thr:.0e} --")
        for name in solvers:
            row = ttt[str(thr)][name]
            print(
                f"  {name:16s} | conv={row['converged_count']}/{row['total_seeds']} "
                f"| sweeps={row['sweeps']['mean']:.1f} +/- {row['sweeps']['ci95']:.1f} "
                f"| time={row['elapsed_ms']['mean']:.2f} ms"
            )


if __name__ == "__main__":
    main()
