"""Differentiable inverse lighting optimization through coupled radiative transport."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class InverseResult:
    powers: torch.Tensor
    scene: SceneFields
    radiance: torch.Tensor
    loss_history: list[float]
    elapsed_ms: float


def _compose_scene_with_lamps(
    base_scene: SceneFields,
    lamp_masks: torch.Tensor,
    powers: torch.Tensor,
) -> SceneFields:
    """Add non-negative lamp RGB emissions (air -> vol_emission, solid -> wall_emission)."""
    M, _, H, W = lamp_masks.shape
    C = powers.shape[1]
    emit = (lamp_masks.view(M, 1, H, W) * powers.view(M, C, 1, 1)).sum(dim=0, keepdim=True)
    solid = base_scene.solid
    return SceneFields(
        solid=solid,
        albedo=base_scene.albedo,
        wall_emission=base_scene.wall_emission + emit * solid,
        sigma_a=base_scene.sigma_a,
        sigma_s=base_scene.sigma_s,
        vol_emission=base_scene.vol_emission + emit * (1.0 - solid),
        phase_g=base_scene.phase_g,
    )


def compute_implicit_fluence_loss(
    engine: RadiativeTransport2D,
    base_scene: SceneFields,
    lamp_masks: torch.Tensor,
    powers: torch.Tensor,
    target_fluence: torch.Tensor,
    target_mask: torch.Tensor,
    neumann_steps: int = 16,
    solve_tol: float = 1e-5,
    preconditioner: SpectralLightPreconditioner | None = None,
) -> torch.Tensor:
    """Solve equilibrium under no_grad, then attach truncated Neumann fixed-point gradients."""
    scene_p = _compose_scene_with_lamps(base_scene, lamp_masks, powers)
    scene_det = SceneFields(
        solid=scene_p.solid.detach(),
        albedo=scene_p.albedo.detach(),
        wall_emission=scene_p.wall_emission.detach(),
        sigma_a=scene_p.sigma_a.detach(),
        sigma_s=scene_p.sigma_s.detach(),
        vol_emission=scene_p.vol_emission.detach(),
        phase_g=scene_p.phase_g,
    )
    with torch.no_grad():
        if preconditioner is not None:
            rad_eq = solve_fgmres(engine, preconditioner, scene_det, max_sweeps=60, tol=solve_tol).radiance
        else:
            rad_eq = solve_gmres(engine, scene_det, max_sweeps=60, tol=solve_tol).radiance

    rad = rad_eq.detach()
    for _ in range(neumann_steps):
        rad = engine.step_source_iteration(rad, scene_p)

    phi = engine.fluence(rad)
    diff = (phi - target_fluence) * target_mask
    denom = target_mask.sum().clamp(min=1.0) * phi.shape[1]
    return (diff * diff).sum() / denom


def optimize_lamp_powers(
    engine: RadiativeTransport2D,
    base_scene: SceneFields,
    lamp_masks: torch.Tensor,
    init_powers: torch.Tensor,
    target_fluence: torch.Tensor,
    target_mask: torch.Tensor,
    steps: int = 45,
    lr: float = 0.25,
    neumann_steps: int = 16,
    preconditioner: SpectralLightPreconditioner | None = None,
) -> InverseResult:
    """Optimize non-negative RGB lamp intensities to match target illumination zones."""
    dev = base_scene.solid.device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    powers = init_powers.detach().clone().clamp(min=0.0).requires_grad_(True)
    opt = torch.optim.Adam([powers], lr=lr, betas=(0.7, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.005)

    loss_hist: list[float] = []
    for _ in range(steps):
        opt.zero_grad()
        loss = compute_implicit_fluence_loss(
            engine=engine,
            base_scene=base_scene,
            lamp_masks=lamp_masks,
            powers=powers,
            target_fluence=target_fluence,
            target_mask=target_mask,
            neumann_steps=neumann_steps,
            solve_tol=1e-4,
            preconditioner=preconditioner,
        )
        loss_hist.append(float(loss.item()))
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            powers.clamp_(min=0.0)

    final_powers = powers.detach().clamp(min=0.0)
    final_scene = _compose_scene_with_lamps(base_scene, lamp_masks, final_powers)
    with torch.no_grad():
        if preconditioner is not None:
            final_rad = solve_fgmres(engine, preconditioner, final_scene, max_sweeps=60, tol=1e-5).radiance
        else:
            final_rad = solve_gmres(engine, final_scene, max_sweeps=60, tol=1e-5).radiance

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return InverseResult(
        powers=final_powers,
        scene=final_scene,
        radiance=final_rad,
        loss_history=loss_hist,
        elapsed_ms=elapsed_ms,
    )
