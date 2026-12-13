"""Render clean visual comparisons and 128x128 spoke-free studio showcase images."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from nlo.inverse.lighting_opt import optimize_lamp_powers
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import generate_scene
from nlo.physics.solvers import solve_source_iteration
from nlo.physics.transport import SceneFields
from nlo.viz.presets import build_preset_scene
from nlo.viz.renderer import render_scene_rgb_uint8


def _render_temporal_aa(
    eng: CudaRadiativeTransport2D,
    model: SpectralLightPreconditioner,
    sc: SceneFields,
    sweeps: int = 4,
    frames: int = 6,
) -> np.ndarray:
    acc = np.zeros((eng.height, eng.width, 3), dtype=np.float32)
    for k in range(frames):
        phase = ((k * 0.6180339887) % 1.0) * (2.0 * math.pi / eng.num_dirs)
        eng.set_angle_offset(phase)
        rad = solve_fgmres(eng, model, sc, max_sweeps=sweeps, tol=None).radiance
        acc += render_scene_rgb_uint8(eng, rad, sc).astype(np.float32)
    eng.set_angle_offset(0.0)
    return np.clip(acc / frames, 0, 255).round().astype(np.uint8)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tlog = json.loads(Path("results/exp_006_ufno_fgmres/tuning_log.json").read_text(encoding="utf-8"))
    best_name = tlog["best_config"]
    ckpt = torch.load(f"results/exp_006_ufno_fgmres/checkpoints/{best_name}.pt", map_location=device, weights_only=True)
    model = SpectralLightPreconditioner(
        base_width=int(ckpt["config"]["base_width"]),
        modes=int(ckpt["config"]["modes"]),
    ).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])

    eng64 = CudaRadiativeTransport2D(64, 64, 16).to(device)
    eng128 = CudaRadiativeTransport2D(128, 128, 32).to(device)

    # 1. Clean 128x128 vs 64x64 test scene 2000 comparison (non-overlapping layout)
    sc64 = generate_scene(2000, height=64, width=64, device=device)
    sc128 = generate_scene(2000, height=128, width=128, device=device)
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
        (render_scene_rgb_uint8(eng128, uf_128.radiance, sc128), f"128x128 D=32 U-FNO+FGMRES (4 sw)\nres={uf_128.rel_residual:.3f} | L2={err(uf_128):.3f}"),
        (render_scene_rgb_uint8(eng128, ref_128.radiance, sc128), f"128x128 D=32 Reference ({ref_128.sweeps} sw)\nres={ref_128.rel_residual:.1e}"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.7), dpi=150)
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.suptitle("Scene 2000 (Held-Out): Zero-Shot 128x128 D=32 vs 64x64 D=16 at 4 Sweeps", fontsize=12, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    fig.savefig("results/exp_006_ufno_fgmres/visual_comparison_128.png")
    plt.close(fig)

    # 2. Studio showcase: 128x128 D=32 Spoke-Free Temporal AA + Presets + Differentiable Inverse GI
    cornell = build_preset_scene("Cornell Box + Fog", 128, 128, device)
    godrays = build_preset_scene("God-Rays Slit Chamber (g=0.65)", 128, 128, device)
    labyrinth = build_preset_scene("High-Albedo Labyrinth", 128, 128, device)

    # Inverse optimization on Dual-Lamp Inverse Arena (Warm Gold TL -> Cool Cyan BR)
    inv_base = build_preset_scene("Dual-Lamp Inverse Arena", 128, 128, device)
    inv_base.vol_emission.zero_()
    lm = torch.zeros((2, 1, 128, 128), device=device)
    lm[0, 0, 16:28, 16:28] = 1.0
    lm[1, 0, 100:112, 100:112] = 1.0
    t_phi = torch.zeros((1, 3, 128, 128), device=device)
    t_mask = torch.zeros((1, 1, 128, 128), device=device)
    t_phi[:, :, :64, :64] = torch.tensor([1.3, 0.55, 0.12], device=device).view(1, 3, 1, 1)
    t_phi[:, :, 64:, 64:] = torch.tensor([0.12, 0.65, 1.3], device=device).view(1, 3, 1, 1)
    t_mask[:, :, 4:-4, 4:-4] = 1.0 - inv_base.solid[:, :, 4:-4, 4:-4]
    inv_res = optimize_lamp_powers(
        eng128, inv_base, lm, torch.full((2, 3), 2.0, device=device), t_phi, t_mask, steps=28, lr=0.30, neumann_steps=14, preconditioner=model
    )

    showcase = [
        (_render_temporal_aa(eng128, model, cornell, sweeps=4, frames=6), "Cornell Box + Fog\n128x128 D=32 Spoke-Free AA (4 sw)"),
        (_render_temporal_aa(eng128, model, godrays, sweeps=4, frames=6), "God-Rays Slit Chamber (g=0.65)\nForward-Scattering Beams (4 sw)"),
        (_render_temporal_aa(eng128, model, labyrinth, sweeps=4, frames=6), "High-Albedo Labyrinth (rho=0.90)\nMulti-Bounce Around Baffles (4 sw)"),
        (_render_temporal_aa(eng128, model, inv_res.scene, sweeps=4, frames=6), f"Inverse Lighting (Warm/Cool Target)\nLoss {inv_res.loss_history[0]:.1f}->{inv_res.loss_history[-1]:.2f} in {inv_res.elapsed_ms:.0f} ms"),
    ]
    fig2, axes2 = plt.subplots(1, 4, figsize=(18, 4.7), dpi=150)
    for ax, (img, title) in zip(axes2, showcase):
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    plt.suptitle("RTX 3060 Studio Capabilities: Spoke-Free 128x128 D=32 + Anisotropic Fog + Differentiable Inverse GI", fontsize=12, y=0.98)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    fig2.savefig("results/exp_006_ufno_fgmres/studio_showcase.png")
    plt.close(fig2)
    print("Saved visual_comparison_128.png and studio_showcase.png")


if __name__ == "__main__":
    main()
