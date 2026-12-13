"""Fast (<1.2 ms, 64K params) scale- & channel-equivariant multi-scale light optimizer."""

from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlo.physics.solvers import SolveResult, compute_rel_residual
from nlo.physics.transport import RadiativeTransport2D, SceneFields


def _fast_conv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
        nn.SiLU(),
    )


class FastLightOptimizerV2(nn.Module):
    """64K-param multi-scale V-cycle optimizer with local 1-bounce source context (~1.1 ms/call)."""

    def __init__(self, num_dirs: int = 16, base_width: int = 16) -> None:
        super().__init__()
        self.num_dirs = num_dirs
        angles = torch.arange(num_dirs, dtype=torch.float32) * (2.0 * math.pi / num_dirs)
        self.register_buffer("cos_a", torch.cos(angles))
        self.register_buffer("sin_a", torch.sin(angles))
        self.register_buffer("cos2_a", torch.cos(2.0 * angles))
        self.register_buffer("sin2_a", torch.sin(2.0 * angles))

        # 15 angular moments + 2 local 1-bounce sources (wall_bounce, vol_bounce) + 4 optical = 21
        w0 = base_width                # 16
        w1 = (base_width * 3) // 2     # 24
        w2 = base_width * 2            # 32
        w3 = base_width * 2            # 32

        self.e0 = _fast_conv(21, w0)
        self.e1 = _fast_conv(w0, w1)
        self.e2 = _fast_conv(w1, w2)
        self.e3 = _fast_conv(w2, w3)
        self.gfc = nn.Sequential(nn.Linear(w3, w3), nn.SiLU(), nn.Linear(w3, w3))

        self.d2 = _fast_conv(w3 + w2, w2)
        self.d1 = _fast_conv(w2 + w1, w1)
        self.d0 = _fast_conv(w1 + w0, w0)

        # Pure (BC, w0 + 3*D, H, W) 1x1 directional mixer -> zero BC*D reshape overhead
        self.dir_out = nn.Sequential(
            nn.Conv2d(w0 + 3 * num_dirs, w0 + num_dirs, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(w0 + num_dirs, num_dirs, kernel_size=1),
        )
        self.sc = nn.Sequential(nn.Linear(w0, 16), nn.SiLU(), nn.Linear(16, 1))

    def _angular_moments(self, x: torch.Tensor) -> torch.Tensor:
        m0 = x.mean(dim=1, keepdim=True)
        c1 = self.cos_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        s1 = self.sin_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        c2 = self.cos2_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        s2 = self.sin2_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        return torch.cat(
            [
                m0,
                (x * c1).mean(dim=1, keepdim=True),
                (x * s1).mean(dim=1, keepdim=True),
                (x * c2).mean(dim=1, keepdim=True),
                (x * s2).mean(dim=1, keepdim=True),
            ],
            dim=1,
        )

    def forward(
        self,
        r_curr: torch.Tensor,
        r_prev: torch.Tensor,
        d_prev: torch.Tensor,
        scene: SceneFields,
        engine: RadiativeTransport2D | None = None,
    ) -> torch.Tensor:
        B, D, C, H, W = r_curr.shape
        BC = B * C

        # Scale per (B, C) so exact scale equivariance & channel equivariance both hold
        rms_b1c = torch.sqrt((r_curr * r_curr).mean(dim=(1, 3, 4), keepdim=True))  # (B, 1, C, 1, 1)
        nonzero_b1c = (rms_b1c > 1e-12).to(dtype=r_curr.dtype)
        safe_rms_b1c = rms_b1c.clamp(min=1e-12)

        rc_norm_bdc = (r_curr / safe_rms_b1c) * nonzero_b1c
        rp_norm_bdc = (r_prev / safe_rms_b1c) * nonzero_b1c
        dp_norm_bdc = (d_prev / safe_rms_b1c) * nonzero_b1c

        # Exact 1-bounce local source context (0 ray sweeps, <0.15ms)
        if engine is not None:
            zero_emit_sc = SceneFields(
                solid=scene.solid,
                albedo=scene.albedo,
                wall_emission=torch.zeros_like(scene.wall_emission),
                sigma_a=scene.sigma_a,
                sigma_s=scene.sigma_s,
                vol_emission=torch.zeros_like(scene.vol_emission),
                phase_g=scene.phase_g,
            )
            wb, vb = engine.compute_sources(rc_norm_bdc, zero_emit_sc)
            wb_bc = wb.reshape(BC, 1, H, W)
            vb_bc = vb.mean(dim=1).reshape(BC, 1, H, W)
        else:
            wb_bc = torch.zeros((BC, 1, H, W), device=r_curr.device, dtype=r_curr.dtype)
            vb_bc = torch.zeros((BC, 1, H, W), device=r_curr.device, dtype=r_curr.dtype)

        rc = rc_norm_bdc.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        rp = rp_norm_bdc.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        dp = dp_norm_bdc.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)

        solid_bc = scene.solid.expand(B, C, H, W).reshape(BC, 1, H, W)
        alb_bc = (scene.albedo * scene.solid).reshape(BC, 1, H, W)
        sig_s = (scene.sigma_s * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_a = (scene.sigma_a * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_t = sig_s + sig_a
        opt_dens = 1.0 - torch.exp(-sig_t)
        scat_alb = (sig_s / (sig_t + 1e-4)) * (1.0 - solid_bc)

        x_sp = torch.cat(
            [
                self._angular_moments(rc),
                self._angular_moments(rp),
                self._angular_moments(dp),
                wb_bc,
                vb_bc,
                solid_bc,
                alb_bc,
                opt_dens,
                scat_alb,
            ],
            dim=1,
        )

        e0 = self.e0(x_sp)
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e3 = e3 + self.gfc(e3.mean(dim=(2, 3))).view(BC, -1, 1, 1)

        d2 = self.d2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        u = self.d0(torch.cat([F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))

        out = self.dir_out(torch.cat([u, rc, rp, dp], dim=1))
        scale_mult = torch.exp(2.0 * torch.tanh(0.5 * self.sc(u.mean(dim=(2, 3))))).view(BC, 1, 1, 1)

        rms_bc = rms_b1c.permute(0, 2, 1, 3, 4).reshape(BC, 1, 1, 1)
        nonzero_bc = nonzero_b1c.permute(0, 2, 1, 3, 4).reshape(BC, 1, 1, 1)
        delta_bc = out * scale_mult * rms_bc * nonzero_bc
        return delta_bc.view(B, C, D, H, W).permute(0, 2, 1, 3, 4).contiguous()


def solve_fast_neural_iterative(
    engine: RadiativeTransport2D,
    model: FastLightOptimizerV2,
    scene: SceneFields,
    max_sweeps: int = 8,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
    """Pure learned iterative solver with FastLightOptimizerV2."""
    dev = scene.solid.device
    B, C, H, W = scene.vol_emission.shape
    D = engine.num_dirs

    rad = torch.zeros((B, D, C, H, W), device=dev, dtype=scene.vol_emission.dtype)
    r_prev = torch.zeros_like(rad)
    d_prev = torch.zeros_like(rad)
    history: list[float] = []

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    out = rad
    with torch.no_grad():
        for k in range(max_sweeps):
            g = engine.step_source_iteration(rad, scene)
            sweeps += 1
            if norm_ref is None:
                norm_ref = float(g.norm().item()) + 1e-8
            r_curr = g - rad
            rel = float(r_curr.norm().item() / norm_ref)
            history.append(rel)

            if k == max_sweeps - 1 or (tol is not None and rel < tol):
                out = g
                break

            if blind:
                zeros = torch.zeros_like(r_curr)
                delta = model(zeros, zeros, zeros, scene, engine=engine)
            else:
                delta = model(r_curr, r_prev, d_prev, scene, engine=engine)

            nxt = (g + delta).clamp(min=0.0)
            d_prev = nxt - rad
            r_prev = r_curr
            rad = nxt
            out = g

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, out, scene, q_norm=norm_ref)
    return SolveResult(out, sweeps, final_rel, elapsed_ms, history)


def solve_neural_precond_anderson(
    engine: RadiativeTransport2D,
    model: FastLightOptimizerV2,
    scene: SceneFields,
    history: int = 4,
    reg: float = 1e-6,
    max_sweeps: int = 16,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
    """Anderson Acceleration (Type-II) on the neural-preconditioned fixed-point map (B=1)."""
    if scene.solid.shape[0] != 1:
        raise ValueError("solve_neural_precond_anderson requires B=1")
    dev = scene.solid.device
    B, C, H, W = scene.vol_emission.shape
    D = engine.num_dirs

    rad = torch.zeros((B, D, C, H, W), device=dev, dtype=scene.vol_emission.dtype)
    r_prev = torch.zeros_like(rad)
    d_prev = torch.zeros_like(rad)

    ps: list[torch.Tensor] = []
    fs: list[torch.Tensor] = []
    rel_hist: list[float] = []

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    out = rad
    with torch.no_grad():
        for k in range(max_sweeps):
            g = engine.step_source_iteration(rad, scene)
            sweeps += 1
            if norm_ref is None:
                norm_ref = float(g.norm().item()) + 1e-8
            r_curr = g - rad
            rel = float(r_curr.norm().item() / norm_ref)
            rel_hist.append(rel)

            if k == max_sweeps - 1 or (tol is not None and rel < tol):
                out = g
                break

            if blind:
                zeros = torch.zeros_like(r_curr)
                delta = model(zeros, zeros, zeros, scene, engine=engine)
            else:
                delta = model(r_curr, r_prev, d_prev, scene, engine=engine)

            p_cand = (g + delta).clamp(min=0.0)
            f_pre = p_cand - rad

            ps.append(p_cand.reshape(-1))
            fs.append(f_pre.reshape(-1))
            if len(fs) > history:
                ps.pop(0)
                fs.pop(0)

            m = len(fs)
            if m == 1:
                nxt = p_cand
            else:
                F_mat = torch.stack(fs, dim=1)
                dF = F_mat[:, 1:] - F_mat[:, :-1]
                gram = dF.T @ dF
                diag_reg = reg * gram.diag().mean().clamp(min=1e-12)
                gram = gram + diag_reg * torch.eye(m - 1, device=dev, dtype=gram.dtype)
                gamma = torch.linalg.solve(gram, dF.T @ F_mat[:, -1:]).squeeze(-1)

                P_mat = torch.stack(ps, dim=1)
                dP = P_mat[:, 1:] - P_mat[:, :-1]
                nxt = (P_mat[:, -1] - dP @ gamma).view_as(rad).clamp(min=0.0)

            d_prev = nxt - rad
            r_prev = r_curr
            rad = nxt
            out = g

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, out, scene, q_norm=norm_ref)
    return SolveResult(out, sweeps, final_rel, elapsed_ms, rel_hist)
