"""Classical iterative and Krylov solvers for 2D Radiative Transfer + Surface GI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
import torch

from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class SolveResult:
    radiance: torch.Tensor
    sweeps: int
    rel_residual: float
    elapsed_ms: float
    history_rel_res: list[float] = field(default_factory=list)


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _zero_emission_scene(scene: SceneFields) -> SceneFields:
    return SceneFields(
        solid=scene.solid,
        albedo=scene.albedo,
        wall_emission=torch.zeros_like(scene.wall_emission),
        sigma_a=scene.sigma_a,
        sigma_s=scene.sigma_s,
        vol_emission=torch.zeros_like(scene.vol_emission),
        phase_g=scene.phase_g,
    )


def _init_rad(engine: RadiativeTransport2D, scene: SceneFields) -> torch.Tensor:
    return torch.zeros(
        (scene.solid.shape[0], engine.num_dirs, scene.channels, engine.height, engine.width),
        device=scene.solid.device,
        dtype=scene.solid.dtype,
    )


def compute_rel_residual(
    engine: RadiativeTransport2D,
    rad: torch.Tensor,
    scene: SceneFields,
    q_norm: float | None = None,
) -> tuple[float, torch.Tensor]:
    """Compute true relative physics residual ||T(Q+K(I)) - I|| / ||T(Q)||."""
    if q_norm is None:
        q_norm = float(engine.primary_emission(scene).norm().item()) + 1e-8
    g = engine.step_source_iteration(rad, scene)
    res = g - rad
    rel = float(res.norm().item() / q_norm)
    return rel, res


def solve_source_iteration(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
) -> SolveResult:
    """Classical Source Iteration: I_{k+1} = T(Q + K(I_k))."""
    dev = scene.solid.device
    rad = _init_rad(engine, scene)
    history: list[float] = []

    _sync_if_cuda(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    for _ in range(max_sweeps):
        nxt = engine.step_source_iteration(rad, scene)
        sweeps += 1
        if norm_ref is None:
            norm_ref = float(nxt.norm().item()) + 1e-8
        rel = float((nxt - rad).norm().item() / norm_ref)
        history.append(rel)
        rad = nxt
        if tol is not None and rel < tol:
            break

    _sync_if_cuda(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, rad, scene, q_norm=norm_ref)
    return SolveResult(rad, sweeps, final_rel, elapsed_ms, history)


def solve_overrelaxed(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    omega: float = 1.2,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
) -> SolveResult:
    """Over-relaxed Source Iteration: I_{k+1} = (1 - omega) I_k + omega T(Q + K(I_k))."""
    dev = scene.solid.device
    rad = _init_rad(engine, scene)
    history: list[float] = []

    _sync_if_cuda(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    for k in range(max_sweeps):
        g = engine.step_source_iteration(rad, scene)
        sweeps += 1
        if norm_ref is None:
            norm_ref = float(g.norm().item()) + 1e-8
        res = g - rad
        rel = float(res.norm().item() / norm_ref)
        history.append(rel)
        # First step (from 0) uses exact omega=1.0 to land on direct lighting T(Q)
        w = 1.0 if k == 0 else omega
        rad = ((1.0 - w) * rad + w * g).clamp(min=0.0)
        if tol is not None and k > 0 and rel < tol:
            break

    _sync_if_cuda(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, rad, scene, q_norm=norm_ref)
    return SolveResult(rad, sweeps, final_rel, elapsed_ms, history)


def solve_anderson(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    history: int = 5,
    reg: float = 1e-6,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
) -> SolveResult:
    """Anderson Acceleration (Type-II AA) for fixed-point I = T(Q + K(I)), single-scene (B=1)."""
    if scene.solid.shape[0] != 1:
        raise ValueError("solve_anderson operates on batch size B=1 for exact per-scene mixing")
    dev = scene.solid.device
    rad = _init_rad(engine, scene)

    xs: list[torch.Tensor] = []
    gs: list[torch.Tensor] = []
    fs: list[torch.Tensor] = []
    rel_hist: list[float] = []

    _sync_if_cuda(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    for k in range(max_sweeps):
        g = engine.step_source_iteration(rad, scene)
        sweeps += 1
        if norm_ref is None:
            norm_ref = float(g.norm().item()) + 1e-8
        f = g - rad
        rel = float(f.norm().item() / norm_ref)
        rel_hist.append(rel)
        if tol is not None and rel < tol:
            rad = g
            break

        xs.append(rad.reshape(-1))
        gs.append(g.reshape(-1))
        fs.append(f.reshape(-1))
        if len(fs) > history:
            xs.pop(0)
            gs.pop(0)
            fs.pop(0)

        m = len(fs)
        if m == 1:
            rad = g
        else:
            # Solve constrained least squares min ||F alpha||^2 s.t. sum(alpha) = 1
            # Equivalent unconstrained delta formulation over m-1 differences
            F = torch.stack(fs, dim=1)  # (N, m)
            dF = F[:, 1:] - F[:, :-1]   # (N, m-1)
            f_last = F[:, -1:]          # (N, 1)
            gram = dF.T @ dF
            diag_reg = reg * (gram.diag().mean().clamp(min=1e-12))
            gram = gram + diag_reg * torch.eye(m - 1, device=dev, dtype=gram.dtype)
            rhs = dF.T @ f_last
            gamma = torch.linalg.solve(gram, rhs).squeeze(-1)  # (m-1,)

            G = torch.stack(gs, dim=1)
            dG = G[:, 1:] - G[:, :-1]
            x_next = G[:, -1] - dG @ gamma
            rad = x_next.view_as(rad).clamp(min=0.0)

    _sync_if_cuda(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, rad, scene, q_norm=norm_ref)
    return SolveResult(rad, sweeps, final_rel, elapsed_ms, rel_hist)


def solve_bicgstab(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
) -> SolveResult:
    """Matrix-free BiCGSTAB on linear system (I - T K) x = T(Q), accounting every transport sweep."""
    if scene.solid.shape[0] != 1:
        raise ValueError("solve_bicgstab operates on batch size B=1")
    dev = scene.solid.device
    zero_scene = _zero_emission_scene(scene)

    def matvec_A(v: torch.Tensor) -> torch.Tensor:
        return v - engine.step_source_iteration(v, zero_scene)

    _sync_if_cuda(dev)
    t0 = time.perf_counter()

    # Sweep 1: compute right-hand side b = T(Q)
    b = engine.primary_emission(scene)
    sweeps = 1
    norm_ref = q_norm or (float(b.norm().item()) + 1e-8)

    # Start from x = b (1st bounce) instead of 0 to save a matvec on initial guess
    x = b.clone()
    if sweeps >= max_sweeps:
        _sync_if_cuda(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        final_rel, _ = compute_rel_residual(engine, x, scene, q_norm=norm_ref)
        return SolveResult(x, sweeps, final_rel, elapsed_ms, [1.0])

    Ax = matvec_A(x)
    sweeps += 1
    r = b - Ax
    r_hat = r.clone()

    rel = float(r.norm().item() / norm_ref)
    rel_hist: list[float] = [rel]
    if tol is not None and rel < tol:
        _sync_if_cuda(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SolveResult(x.clamp(min=0.0), sweeps, rel, elapsed_ms, rel_hist)

    rho_prev = 1.0
    alpha = 1.0
    omega = 1.0
    v = torch.zeros_like(x)
    p = torch.zeros_like(x)

    while sweeps + 1 <= max_sweeps:
        rho = float((r_hat * r).sum().item())
        if abs(rho) < 1e-30:
            break
        if rho_prev == 1.0 and p.abs().max().item() == 0.0:
            p = r.clone()
        else:
            beta = (rho / rho_prev) * (alpha / omega)
            p = r + beta * (p - omega * v)

        v = matvec_A(p)
        sweeps += 1
        denom = float((r_hat * v).sum().item())
        if abs(denom) < 1e-30:
            break
        alpha = rho / denom
        s = r - alpha * v
        rel_s = float(s.norm().item() / norm_ref)
        if tol is not None and rel_s < tol:
            x = x + alpha * p
            rel_hist.append(rel_s)
            break
        if sweeps + 1 > max_sweeps:
            x = x + alpha * p
            rel_hist.append(rel_s)
            break

        t = matvec_A(s)
        sweeps += 1
        tt = float((t * t).sum().item())
        if tt < 1e-30:
            x = x + alpha * p
            break
        omega = float((t * s).sum().item()) / tt
        x = x + alpha * p + omega * s
        r = s - omega * t
        rel = float(r.norm().item() / norm_ref)
        rel_hist.append(rel)
        if tol is not None and rel < tol:
            break
        if abs(omega) < 1e-30:
            break
        rho_prev = rho

    x = x.clamp(min=0.0)
    _sync_if_cuda(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, x, scene, q_norm=norm_ref)
    return SolveResult(x, sweeps, final_rel, elapsed_ms, rel_hist)
