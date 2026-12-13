"""Frozen test evaluation for exp_003_fast_hybrid across 25 held-out TEST_SEEDS (2000..2024)."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.model.fast_optimizer_net import (
    FastLightOptimizerV2,
    solve_fast_neural_iterative,
    solve_neural_precond_anderson,
)
from nlo.physics.scene import TEST_SEEDS, generate_scene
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
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci95, "min": min(vals), "max": max(vals)}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W, D, C = 64, 64, 16, 3
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0, dir_chunk=16).to(device)
    seeds = list(TEST_SEEDS[:25])  # 2000..2024

    tlog = json.loads(Path("results/exp_003_fast_hybrid/tuning_log.json").read_text(encoding="utf-8"))
    best_name = tlog["best_config"]
    ckpt = torch.load(f"results/exp_003_fast_hybrid/checkpoints/{best_name}.pt", map_location=device, weights_only=True)
    bw = int(ckpt["config"]["base_width"])

    # Use scalar heuristic omega=1.1 tuned on val_seeds in exp_002
    exp002_tlog = json.loads(Path("results/exp_002_neural_solver/tuning_log.json").read_text(encoding="utf-8"))
    best_omega = float(exp002_tlog["scalar_heuristic"]["best_omega"])

    trained_model = FastLightOptimizerV2(num_dirs=D, base_width=bw).to(device)
    trained_model.load_state_dict(ckpt["state_dict"])
    trained_model.eval()
    n_params = sum(p.numel() for p in trained_model.parameters() if p.requires_grad)

    torch.manual_seed(999)
    untrained_model = FastLightOptimizerV2(num_dirs=D, base_width=bw).to(device).eval()

    # Warm up CUDA
    warm = generate_scene(seed=1000, height=H, width=W, channels=C, device=device)
    _ = solve_fast_neural_iterative(engine, trained_model, warm, max_sweeps=4, tol=None)
    _ = solve_neural_precond_anderson(engine, trained_model, warm, history=4, max_sweeps=4, tol=None)
    _ = solve_anderson(engine, warm, history=5, max_sweeps=4, tol=None)
    if device.type == "cuda":
        torch.cuda.synchronize()

    refs: dict[int, tuple[torch.Tensor, float]] = {}
    for s in seeds:
        sc = generate_scene(seed=s, height=H, width=W, channels=C, device=device)
        qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
        ref_res = solve_anderson(engine, sc, history=5, max_sweeps=200, tol=1e-7, q_norm=qn)
        refs[s] = (engine.fluence(ref_res.radiance).detach(), qn)

    methods = {
        "fast_nlo_v2": lambda eng, sc, b, qn: solve_fast_neural_iterative(eng, trained_model, sc, max_sweeps=b, tol=None, q_norm=qn),
        "fast_nlo_v2_aa": lambda eng, sc, b, qn: solve_neural_precond_anderson(eng, trained_model, sc, history=4, max_sweeps=b, tol=None, q_norm=qn),
        "ctrl_untrained": lambda eng, sc, b, qn: solve_fast_neural_iterative(eng, untrained_model, sc, max_sweeps=b, tol=None, q_norm=qn),
        "ctrl_untrained_aa": lambda eng, sc, b, qn: solve_neural_precond_anderson(eng, untrained_model, sc, history=4, max_sweeps=b, tol=None, q_norm=qn),
        "ctrl_blind_zero": lambda eng, sc, b, qn: solve_fast_neural_iterative(eng, trained_model, sc, max_sweeps=b, tol=None, q_norm=qn, blind=True),
        "ctrl_scalar_heur": lambda eng, sc, b, qn: solve_overrelaxed(eng, sc, omega=best_omega, max_sweeps=b, tol=None, q_norm=qn),
        "base_source_iter": lambda eng, sc, b, qn: solve_source_iteration(eng, sc, max_sweeps=b, tol=None, q_norm=qn),
        "base_anderson_m5": lambda eng, sc, b, qn: solve_anderson(eng, sc, history=5, max_sweeps=b, tol=None, q_norm=qn),
        "base_bicgstab": lambda eng, sc, b, qn: solve_bicgstab(eng, sc, max_sweeps=b, tol=None, q_norm=qn),
    }

    budgets = [2, 4, 8, 16]
    per_budget: dict[str, dict[str, Any]] = {str(b): {} for b in budgets}
    for b in budgets:
        for name, fn in methods.items():
            rels, times, img_errs = [], [], []
            for s in seeds:
                sc = generate_scene(seed=s, height=H, width=W, channels=C, device=device)
                ref_phi, qn = refs[s]
                res = fn(engine, sc, b, qn)
                phi = engine.fluence(res.radiance)
                img_err = float(((phi - ref_phi).norm() / (ref_phi.norm() + 1e-8)).item())
                rels.append(res.rel_residual)
                times.append(res.elapsed_ms)
                img_errs.append(img_err)
            per_budget[str(b)][name] = {
                "rel_residual": summary_stats(rels),
                "img_rel_l2": summary_stats(img_errs),
                "elapsed_ms": summary_stats(times),
                "per_seed_rel_residual": rels,
                "per_seed_img_rel_l2": img_errs,
                "per_seed_elapsed_ms": times,
            }
        print(f"Completed budget={b}", flush=True)

    ttt: dict[str, dict[str, Any]] = {}
    for thr in [1e-2, 1e-3]:
        ttt[str(thr)] = {}
        ttt_methods = {
            "fast_nlo_v2": lambda eng, sc, qn, t: solve_fast_neural_iterative(eng, trained_model, sc, max_sweeps=64, tol=t, q_norm=qn),
            "fast_nlo_v2_aa": lambda eng, sc, qn, t: solve_neural_precond_anderson(eng, trained_model, sc, history=4, max_sweeps=64, tol=t, q_norm=qn),
            "ctrl_untrained": lambda eng, sc, qn, t: solve_fast_neural_iterative(eng, untrained_model, sc, max_sweeps=64, tol=t, q_norm=qn),
            "ctrl_untrained_aa": lambda eng, sc, qn, t: solve_neural_precond_anderson(eng, untrained_model, sc, history=4, max_sweeps=64, tol=t, q_norm=qn),
            "ctrl_blind_zero": lambda eng, sc, qn, t: solve_fast_neural_iterative(eng, trained_model, sc, max_sweeps=64, tol=t, q_norm=qn, blind=True),
            "ctrl_scalar_heur": lambda eng, sc, qn, t: solve_overrelaxed(eng, sc, omega=best_omega, max_sweeps=64, tol=t, q_norm=qn),
            "base_source_iter": lambda eng, sc, qn, t: solve_source_iteration(eng, sc, max_sweeps=64, tol=t, q_norm=qn),
            "base_anderson_m5": lambda eng, sc, qn, t: solve_anderson(eng, sc, history=5, max_sweeps=64, tol=t, q_norm=qn),
            "base_bicgstab": lambda eng, sc, qn, t: solve_bicgstab(eng, sc, max_sweeps=64, tol=t, q_norm=qn),
        }
        for name, fn in ttt_methods.items():
            sws, ms_l, conv = [], [], 0
            for s in seeds:
                sc = generate_scene(seed=s, height=H, width=W, channels=C, device=device)
                _, qn = refs[s]
                res = fn(engine, sc, qn, thr)
                sws.append(float(res.sweeps))
                ms_l.append(res.elapsed_ms)
                if res.rel_residual <= thr:
                    conv += 1
            ttt[str(thr)][name] = {
                "converged_count": conv,
                "total_seeds": len(seeds),
                "sweeps": summary_stats(sws),
                "elapsed_ms": summary_stats(ms_l),
            }
        print(f"Completed threshold={thr:.0e}", flush=True)

    payload = {
        "metadata": build_metadata(
            exp_id="exp_003_fast_hybrid",
            seeds=seeds,
            config={"best_config": best_name, "n_params": n_params, "scalar_omega": best_omega, "height": H, "width": W, "num_dirs": D, "channels": C},
            command=" ".join(sys.argv),
        ),
        "per_budget": per_budget,
        "time_to_threshold": ttt,
    }
    save_json("results/exp_003_fast_hybrid/results.json", payload)

    print(f"\n=== exp_003_fast_hybrid ({best_name}, {n_params} params, 25 held-out test scenes) ===")
    for b in budgets:
        print(f"\n-- Budget = {b} sweeps --")
        for name in methods:
            r = per_budget[str(b)][name]["rel_residual"]
            im = per_budget[str(b)][name]["img_rel_l2"]
            t = per_budget[str(b)][name]["elapsed_ms"]
            print(f"  {name:18s} | rel_res={r['mean']:.4e} +/- {r['ci95']:.2e} | img_L2={im['mean']:.4e} | time={t['mean']:.2f} ms")

    for thr in [1e-2, 1e-3]:
        print(f"\n-- Time to rel_res <= {thr:.0e} --")
        for name in methods:
            row = ttt[str(thr)][name]
            print(
                f"  {name:18s} | conv={row['converged_count']}/{row['total_seeds']} "
                f"| sweeps={row['sweeps']['mean']:.1f} +/- {row['sweeps']['ci95']:.1f} "
                f"| time={row['elapsed_ms']['mean']:.2f} ms"
            )


if __name__ == "__main__":
    main()
