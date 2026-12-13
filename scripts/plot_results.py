"""Generate visual comparison figure + convergence curves from exp_005 & exp_003 results."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

from nlo.model.fast_v3 import FastLightOptimizerV3, solve_v3_iterative
from nlo.physics.scene import TEST_SEEDS, generate_scene
from nlo.physics.solvers import solve_anderson, solve_source_iteration
from nlo.physics.transport import RadiativeTransport2D
from nlo.viz.renderer import render_scene_rgb_uint8


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eng = RadiativeTransport2D(64, 64, 16, 1.0, dir_chunk=16).to(device)
    ckpt = torch.load("results/exp_005_fast_v3/checkpoints/v3_w16_k5_ema.pt", map_location=device, weights_only=True)
    model = FastLightOptimizerV3(16, ckpt["config"]["base_width"]).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    # Held-out scene seed 2005 (not cherry-picked)
    sc = generate_scene(TEST_SEEDS[5], 64, 64, 3, device)
    qn = float(eng.primary_emission(sc).norm().item()) + 1e-8

    ref = solve_anderson(eng, sc, history=5, max_sweeps=150, tol=1e-7, q_norm=qn)
    si4 = solve_source_iteration(eng, sc, max_sweeps=4, tol=None, q_norm=qn)
    aa4 = solve_anderson(eng, sc, history=5, max_sweeps=4, tol=None, q_norm=qn)
    v3_4 = solve_v3_iterative(eng, model, sc, max_sweeps=4, tol=None, q_norm=qn)

    img_ref = render_scene_rgb_uint8(eng, ref.radiance, sc, exposure=1.3)
    img_si4 = render_scene_rgb_uint8(eng, si4.radiance, sc, exposure=1.3)
    img_aa4 = render_scene_rgb_uint8(eng, aa4.radiance, sc, exposure=1.3)
    img_v3 = render_scene_rgb_uint8(eng, v3_4.radiance, sc, exposure=1.3)

    phi_ref = eng.fluence(ref.radiance)[0].mean(0).cpu().numpy()
    err_si = np.abs(eng.fluence(si4.radiance)[0].mean(0).cpu().numpy() - phi_ref)
    err_aa = np.abs(eng.fluence(aa4.radiance)[0].mean(0).cpu().numpy() - phi_ref)
    err_v3 = np.abs(eng.fluence(v3_4.radiance)[0].mean(0).cpu().numpy() - phi_ref)
    vmax = max(float(err_si.max()), float(err_aa.max()), 1e-4)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    titles_top = [
        f"Source Iter (4 sw)\nrel_res={si4.rel_residual:.2e}",
        f"Anderson m=5 (4 sw)\nrel_res={aa4.rel_residual:.2e}",
        f"NLO V3 65K (4 sw)\nrel_res={v3_4.rel_residual:.2e}",
        f"Converged Ref ({ref.sweeps} sw)\nrel_res={ref.rel_residual:.1e}",
    ]
    for ax, img, t in zip(axes[0], [img_si4, img_aa4, img_v3, img_ref], titles_top):
        ax.imshow(img)
        ax.set_title(t, fontsize=10)
        ax.axis("off")

    for ax, err, label in zip(axes[1][:3], [err_si, err_aa, err_v3], ["SI Abs Error", "Anderson Abs Error", "NLO V3 Abs Error"]):
        ax.imshow(err, cmap="inferno", vmin=0.0, vmax=vmax)
        ax.set_title(f"{label}\nmean={err.mean():.3f}", fontsize=10)
        ax.axis("off")

    # Convergence curves from exp_005 JSON (25 held-out scenes)
    res_json = json.loads(Path("results/exp_005_fast_v3/results.json").read_text(encoding="utf-8"))
    budgets = [2, 4, 8, 16]
    ax_c = axes[1][3]
    for key, label, style in [
        ("base_source_iter", "Source Iter", "--o"),
        ("base_anderson_m5", "Anderson (m=5)", "-s"),
        ("base_bicgstab", "BiCGSTAB", "-.^"),
        ("ctrl_untrained", "Null: Untrained", ":x"),
        ("nlo_v3", "NLO V3 (65K)", "-D"),
    ]:
        ys = [res_json["per_budget"][str(b)][key]["rel_residual"]["mean"] for b in budgets]
        ax_c.semilogy(budgets, ys, style, label=label)
    ax_c.set_title("25 Test Scenes Mean Residual", fontsize=10)
    ax_c.set_xlabel("Transport Sweeps")
    ax_c.set_ylabel("Relative Physics Residual")
    ax_c.grid(True, alpha=0.3)
    ax_c.legend(fontsize=7.5)

    plt.tight_layout()
    out_path = Path("results/exp_005_fast_v3/visual_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
