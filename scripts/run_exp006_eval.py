"""Frozen held-out test evaluation for exp_006_ufno_fgmres on TEST_SEEDS (2000..2024)."""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.model.ufno_fgmres import (
    SpectralLightPreconditioner,
    solve_fgmres,
    solve_gmres,
)
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import TEST_SEEDS, generate_scene
from nlo.physics.solvers import (
    solve_anderson,
    solve_bicgstab,
    solve_overrelaxed,
    solve_source_iteration,
)
from nlo.viz.renderer import render_scene_rgb_uint8


def summary_stats(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci95, "min": min(vals), "max": max(vals)}


def _eval_resolution(
    label: str,
    engine: CudaRadiativeTransport2D,
    trained_model: SpectralLightPreconditioner,
    untrained_model: SpectralLightPreconditioner,
    seeds: list[int],
    device: torch.device,
    phase_g: float = 0.0,
) -> dict[str, Any]:
    H, W, D, C = engine.height, engine.width, engine.num_dirs, 3

    # Warmup CUDA kernels and Krylov buffers once
    warm = generate_scene(seed=1000, height=H, width=W, channels=C, device=device)
    warm.phase_g = phase_g
    _ = solve_fgmres(engine, trained_model, warm, max_sweeps=4, tol=None)
    _ = solve_gmres(engine, warm, max_sweeps=4, tol=None)
    _ = solve_anderson(engine, warm, history=5, max_sweeps=4, tol=None)
    _ = solve_bicgstab(engine, warm, max_sweeps=4, tol=None)
    _ = solve_source_iteration(engine, warm, max_sweeps=4, tol=None)
    torch.cuda.synchronize(device)

    refs: dict[int, tuple[torch.Tensor, float]] = {}
    scenes_cache: dict[int, Any] = {}
    for s in seeds:
        sc = generate_scene(seed=s, height=H, width=W, channels=C, device=device)
        sc.phase_g = phase_g
        scenes_cache[s] = sc
        qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
        ref_res = solve_gmres(engine, sc, max_sweeps=120, tol=1e-7, q_norm=qn)
        refs[s] = (engine.fluence(ref_res.radiance).detach(), qn)

    methods = {
        "ufno_fgmres": lambda eng, sc, b, qn, t: solve_fgmres(eng, trained_model, sc, max_sweeps=b, tol=t, q_norm=qn),
        "ctrl_untrained_fgmres": lambda eng, sc, b, qn, t: solve_fgmres(eng, untrained_model, sc, max_sweeps=b, tol=t, q_norm=qn),
        "ctrl_blind_zero_fgmres": lambda eng, sc, b, qn, t: solve_fgmres(eng, trained_model, sc, max_sweeps=b, tol=t, q_norm=qn, blind=True),
        "base_gmres": lambda eng, sc, b, qn, t: solve_gmres(eng, sc, max_sweeps=b, tol=t, q_norm=qn),
        "base_bicgstab": lambda eng, sc, b, qn, t: solve_bicgstab(eng, sc, max_sweeps=b, tol=t, q_norm=qn),
        "base_anderson_m5": lambda eng, sc, b, qn, t: solve_anderson(eng, sc, history=5, max_sweeps=b, tol=t, q_norm=qn),
        "base_overrelaxed_1.2": lambda eng, sc, b, qn, t: solve_overrelaxed(eng, sc, omega=1.2, max_sweeps=b, tol=t, q_norm=qn),
        "base_source_iter": lambda eng, sc, b, qn, t: solve_source_iteration(eng, sc, max_sweeps=b, tol=t, q_norm=qn),
    }

    budgets = [2, 4, 8, 16]
    per_budget: dict[str, dict[str, Any]] = {str(b): {} for b in budgets}
    for b in budgets:
        for name, fn in methods.items():
            rels, times, img_errs = [], [], []
            for s in seeds:
                sc = scenes_cache[s]
                ref_phi, qn = refs[s]
                res = fn(engine, sc, b, qn, None)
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

    ttt: dict[str, dict[str, Any]] = {}
    for thr in [1e-2, 1e-3]:
        ttt[str(thr)] = {}
        for name, fn in methods.items():
            sws, ms_l, conv = [], [], 0
            for s in seeds:
                sc = scenes_cache[s]
                _, qn = refs[s]
                res = fn(engine, sc, 80, qn, thr)
                sws.append(float(res.sweeps))
                ms_l.append(res.elapsed_ms)
                if res.rel_residual <= thr:
                    conv += 1
            ttt[str(thr)][name] = {
                "converged_count": conv,
                "total_seeds": len(seeds),
                "sweeps": summary_stats(sws),
                "elapsed_ms": summary_stats(ms_l),
                "per_seed_sweeps": sws,
                "per_seed_elapsed_ms": ms_l,
            }

    print(f"\n=== [{label}] (phase_g={phase_g}, {len(seeds)} held-out TEST_SEEDS) ===")
    for b in budgets:
        print(f"\n-- Budget = {b} sweeps --")
        for name in methods:
            r = per_budget[str(b)][name]["rel_residual"]
            im = per_budget[str(b)][name]["img_rel_l2"]
            t = per_budget[str(b)][name]["elapsed_ms"]
            print(f"  {name:24s} | rel_res={r['mean']:.4e} +/- {r['ci95']:.2e} | img_L2={im['mean']:.4e} | time={t['mean']:.2f} ms")
    for thr in [1e-2, 1e-3]:
        print(f"\n-- Time to rel_res <= {thr:.0e} --")
        for name in methods:
            row = ttt[str(thr)][name]
            print(
                f"  {name:24s} | conv={row['converged_count']}/{row['total_seeds']} "
                f"| sweeps={row['sweeps']['mean']:.2f} +/- {row['sweeps']['ci95']:.2f} "
                f"| time={row['elapsed_ms']['mean']:.2f} +/- {row['elapsed_ms']['ci95']:.2f} ms"
            )
    return {"per_budget": per_budget, "time_to_threshold": ttt}


def _save_visual_comparison(
    eng64: CudaRadiativeTransport2D,
    eng128: CudaRadiativeTransport2D,
    model: SpectralLightPreconditioner,
    device: torch.device,
) -> None:
    sc64 = generate_scene(seed=2000, height=64, width=64, device=device)
    sc128 = generate_scene(seed=2000, height=128, width=128, device=device)

    ref_128 = solve_gmres(eng128, sc128, max_sweeps=120, tol=1e-7)
    si_128 = solve_source_iteration(eng128, sc128, max_sweeps=4, tol=None)
    gm_128 = solve_gmres(eng128, sc128, max_sweeps=4, tol=None)
    uf_128 = solve_fgmres(eng128, model, sc128, max_sweeps=4, tol=None)
    uf_64 = solve_fgmres(eng64, model, sc64, max_sweeps=4, tol=None)

    ref_phi = eng128.fluence(ref_128.radiance)
    err = lambda r: float(((eng128.fluence(r.radiance) - ref_phi).norm() / (ref_phi.norm() + 1e-8)).item())

    panels = [
        (render_scene_rgb_uint8(eng64, uf_64.radiance, sc64), f"64x64 D=16 U-FNO+FGMRES (4 sw)\nres={uf_64.rel_residual:.3f}"),
        (render_scene_rgb_uint8(eng128, si_128.radiance, sc128), f"128x128 D=32 Source Iter (4 sw)\nres={si_128.rel_residual:.3f} | L2={err(si_128):.3f}"),
        (render_scene_rgb_uint8(eng128, gm_128.radiance, sc128), f"128x128 D=32 GMRES (4 sw)\nres={gm_128.rel_residual:.3f} | L2={err(gm_128):.3f}"),
        (render_scene_rgb_uint8(eng128, uf_128.radiance, sc128), f"128x128 D=32 Zero-Shot U-FNO+FGMRES (4 sw)\nres={uf_128.rel_residual:.3f} | L2={err(uf_128):.3f}"),
        (render_scene_rgb_uint8(eng128, ref_128.radiance, sc128), f"128x128 D=32 Reference ({ref_128.sweeps} sw)\nres={ref_128.rel_residual:.1e}"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.4), dpi=150)
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.suptitle("Scene 2000 (Held-Out): Zero-Shot 128x128 D=32 vs 64x64 D=16 at 4 Sweeps", fontsize=12, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    out_png = Path("results/exp_006_ufno_fgmres/visual_comparison_128.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved visual figure to {out_png}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("run_exp006_eval requires CUDA")

    tlog = json.loads(Path("results/exp_006_ufno_fgmres/tuning_log.json").read_text(encoding="utf-8"))
    best_name = tlog["best_config"]
    ckpt = torch.load(f"results/exp_006_ufno_fgmres/checkpoints/{best_name}.pt", map_location=device, weights_only=True)
    bw = int(ckpt["config"]["base_width"])
    modes = int(ckpt["config"]["modes"])

    trained_model = SpectralLightPreconditioner(base_width=bw, modes=modes).to(device)
    trained_model.load_state_dict(ckpt["state_dict"])
    trained_model.eval()
    n_params = sum(p.numel() for p in trained_model.parameters())

    torch.manual_seed(999)
    untrained_model = SpectralLightPreconditioner(base_width=bw, modes=modes).to(device).eval()

    eng64 = CudaRadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(device)
    eng128 = CudaRadiativeTransport2D(height=128, width=128, num_dirs=32, step_size=1.0).to(device)

    seeds = list(TEST_SEEDS[:25])  # 2000..2024
    res_64 = _eval_resolution("64x64 D=16 (In-Dist Res)", eng64, trained_model, untrained_model, seeds, device, phase_g=0.0)
    res_128 = _eval_resolution("128x128 D=32 (Zero-Shot Gen)", eng128, trained_model, untrained_model, seeds, device, phase_g=0.0)
    res_64_aniso = _eval_resolution("64x64 D=16 Anisotropic g=0.55 (Zero-Shot)", eng64, trained_model, untrained_model, seeds, device, phase_g=0.55)

    _save_visual_comparison(eng64, eng128, trained_model, device)

    payload = {
        "metadata": build_metadata(
            exp_id="exp_006_ufno_fgmres",
            seeds=seeds,
            config={"best_config": best_name, "n_params": n_params, "base_width": bw, "modes": modes},
            command=" ".join(sys.argv),
        ),
        "res_64x64_d16": res_64,
        "res_128x128_d32_zeroshot": res_128,
        "res_64x64_d16_aniso_g055_zeroshot": res_64_aniso,
    }
    save_json("results/exp_006_ufno_fgmres/results.json", payload)
    print(f"Saved results/exp_006_ufno_fgmres/results.json ({n_params} params)", flush=True)


if __name__ == "__main__":
    main()
