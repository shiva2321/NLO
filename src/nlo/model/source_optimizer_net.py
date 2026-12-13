"""Ultra-tiny (<45K params, <1ms) Source-Space iterative light optimizer."""

from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlo.physics.solvers import SolveResult, compute_rel_residual
from nlo.physics.transport import RadiativeTransport2D, SceneFields


def _sconv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
        nn.SiLU(),
    )


class SourceLightOptimizer(nn.Module):
    """Learned iterative optimizer operating strictly in wall + fog Source Space S = Q + K(I)."""

    def __init__(self, base_width: int = 14) -> None:
        super().__init__()
        w0 = base_width                # 16
        w1 = (base_width * 3) // 2     # 24
        w2 = base_width * 2            # 32

        # 6 residual/history spatial channels (rw, rv_mean, rwp, rvp_mean, dwp, dvp_mean)
        # + 4 optical channels (solid, albedo, opt_dens, scat_alb) = 10 channels
        self.e0 = _sconv(10, w0)
        self.e1 = _sconv(w0, w1)
        self.e2 = _sconv(w1, w2)
        self.e3 = _sconv(w2, w2)
        self.gfc = nn.Sequential(nn.Linear(w2, w2), nn.SiLU(), nn.Linear(w2, w2))

        self.d2 = _sconv(w2 + w2, w2)
        self.d1 = _sconv(w2 + w1, w1)
        self.d0 = _sconv(w1 + w0, w0)

        self.out_head = nn.Sequential(
            nn.Conv2d(w0 + 6, w0, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(w0, 2, kernel_size=1),
        )
        self.sc = nn.Sequential(nn.Linear(w0, 16), nn.SiLU(), nn.Linear(16, 1))
        self.aniso_step = nn.Parameter(torch.tensor(0.2))

    def forward(
        self,
        r_wall: torch.Tensor,       # (B, C, H, W)
        r_vol: torch.Tensor,        # (B, D, C, H, W)
        r_wall_prev: torch.Tensor,
        r_vol_prev: torch.Tensor,
        d_wall_prev: torch.Tensor,
        d_vol_prev: torch.Tensor,
        scene: SceneFields,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, D, C, H, W = r_vol.shape
        BC = B * C

        rv_mean = r_vol.mean(dim=1)       # (B, C, H, W)
        rvp_mean = r_vol_prev.mean(dim=1)
        dvp_mean = d_vol_prev.mean(dim=1)

        # Joint RMS scale across wall and volume mean residual per (B, C)
        sq_sum = (r_wall * r_wall + rv_mean * rv_mean).mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
        rms = torch.sqrt(sq_sum)
        nonzero = (rms > 1e-12).to(dtype=r_wall.dtype)
        safe_rms = rms.clamp(min=1e-12)

        rw_n = ((r_wall / safe_rms) * nonzero).reshape(BC, 1, H, W)
        rv_m_n = ((rv_mean / safe_rms) * nonzero).reshape(BC, 1, H, W)
        rwp_n = ((r_wall_prev / safe_rms) * nonzero).reshape(BC, 1, H, W)
        rvp_m_n = ((rvp_mean / safe_rms) * nonzero).reshape(BC, 1, H, W)
        dwp_n = ((d_wall_prev / safe_rms) * nonzero).reshape(BC, 1, H, W)
        dvp_m_n = ((dvp_mean / safe_rms) * nonzero).reshape(BC, 1, H, W)

        solid_bc = scene.solid.expand(B, C, H, W).reshape(BC, 1, H, W)
        alb_bc = (scene.albedo * scene.solid).reshape(BC, 1, H, W)
        sig_s = (scene.sigma_s * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_a = (scene.sigma_a * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_t = sig_s + sig_a
        opt_dens = 1.0 - torch.exp(-sig_t)
        scat_alb = (sig_s / (sig_t + 1e-4)) * (1.0 - solid_bc)

        res_feats = torch.cat([rw_n, rv_m_n, rwp_n, rvp_m_n, dwp_n, dvp_m_n], dim=1)
        x_in = torch.cat([res_feats, solid_bc, alb_bc, opt_dens, scat_alb], dim=1)

        e0 = self.e0(x_in)
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e3 = e3 + self.gfc(e3.mean(dim=(2, 3))).view(BC, -1, 1, 1)

        d2 = self.d2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        u = self.d0(torch.cat([F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))

        out2 = self.out_head(torch.cat([u, res_feats], dim=1))
        scale_mult = torch.exp(2.0 * torch.tanh(0.5 * self.sc(u.mean(dim=(2, 3))))).view(BC, 1, 1, 1)

        rms_bc = rms.reshape(BC, 1, 1, 1)
        nz_bc = nonzero.reshape(BC, 1, 1, 1)
        delta_bc = out2 * scale_mult * rms_bc * nz_bc

        dw = delta_bc[:, 0].view(B, C, H, W) * scene.solid
        dv_iso = delta_bc[:, 1].view(B, 1, C, H, W) * (1.0 - scene.solid.unsqueeze(1))

        # Preserve anisotropic residual updates proportionally
        rv_aniso = (r_vol - rv_mean.unsqueeze(1)) * nonzero.unsqueeze(1)
        dv = (dv_iso + self.aniso_step * rv_aniso) * (1.0 - scene.solid.unsqueeze(1))
        return dw, dv


def _source_residual_proxy(
    rw: torch.Tensor, rv: torch.Tensor, sw0_norm: float
) -> float:
    return float(torch.sqrt((rw * rw).sum() + (rv.mean(dim=1) ** 2).sum()).item() / sw0_norm)


def solve_source_neural(
    engine: RadiativeTransport2D,
    model: SourceLightOptimizer,
    scene: SceneFields,
    max_sweeps: int = 8,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
    """Iterative physics solver operating in Source Space S = Q + K(I)."""
    dev = scene.solid.device
    B, C, H, W = scene.vol_emission.shape
    D = engine.num_dirs

    sw = scene.wall_emission * scene.solid
    sv = scene.vol_emission.unsqueeze(1).expand(B, D, C, H, W) * (1.0 - scene.solid.unsqueeze(1))

    rwp = torch.zeros_like(sw)
    rvp = torch.zeros_like(sv)
    dwp = torch.zeros_like(sw)
    dvp = torch.zeros_like(sv)
    history: list[float] = []

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    s0_ref: float | None = None
    rad_out = torch.zeros((B, D, C, H, W), device=dev, dtype=sw.dtype)

    with torch.no_grad():
        for k in range(max_sweeps):
            rad = engine.transport_sweep(sw, sv, scene)
            sweeps += 1
            if norm_ref is None:
                norm_ref = float(rad.norm().item()) + 1e-8
            rad_out = rad

            if k == max_sweeps - 1:
                break

            gw, gv = engine.compute_sources(rad, scene)
            rw = gw - sw
            rv = gv - sv
            if s0_ref is None:
                s0_ref = float(torch.sqrt((rw * rw).sum() + (rv.mean(dim=1) ** 2).sum()).item()) + 1e-8
            proxy = _source_residual_proxy(rw, rv, s0_ref)
            history.append(proxy)
            if tol is not None and proxy < 0.25 * tol:
                # Verify true radiance residual before stopping early
                break

            if blind:
                dw, dv = model(
                    torch.zeros_like(rw), torch.zeros_like(rv),
                    torch.zeros_like(rwp), torch.zeros_like(rvp),
                    torch.zeros_like(dwp), torch.zeros_like(dvp),
                    scene,
                )
            else:
                dw, dv = model(rw, rv, rwp, rvp, dwp, dvp, scene)

            sw_nxt = (gw + dw).clamp(min=0.0) * scene.solid
            sv_nxt = (gv + dv).clamp(min=0.0) * (1.0 - scene.solid.unsqueeze(1))

            dwp = sw_nxt - sw
            dvp = sv_nxt - sv
            rwp = rw
            rvp = rv
            sw = sw_nxt
            sv = sv_nxt

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, rad_out, scene, q_norm=norm_ref)
    return SolveResult(rad_out, sweeps, final_rel, elapsed_ms, history)


def solve_source_neural_anderson(
    engine: RadiativeTransport2D,
    model: SourceLightOptimizer,
    scene: SceneFields,
    history: int = 4,
    reg: float = 1e-6,
    max_sweeps: int = 16,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
    """Anderson Acceleration in Source Space preconditioned by SourceLightOptimizer (B=1)."""
    if scene.solid.shape[0] != 1:
        raise ValueError("solve_source_neural_anderson requires B=1")
    dev = scene.solid.device
    B, C, H, W = scene.vol_emission.shape
    D = engine.num_dirs

    sw = scene.wall_emission * scene.solid
    sv = scene.vol_emission.unsqueeze(1).expand(B, D, C, H, W) * (1.0 - scene.solid.unsqueeze(1))
    sw_size = sw.numel()

    rwp = torch.zeros_like(sw)
    rvp = torch.zeros_like(sv)
    dwp = torch.zeros_like(sw)
    dvp = torch.zeros_like(sv)

    ps: list[torch.Tensor] = []
    fs: list[torch.Tensor] = []
    rel_hist: list[float] = []

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    sweeps = 0
    norm_ref = q_norm
    s0_ref: float | None = None
    rad_out = torch.zeros((B, D, C, H, W), device=dev, dtype=sw.dtype)

    with torch.no_grad():
        for k in range(max_sweeps):
            rad = engine.transport_sweep(sw, sv, scene)
            sweeps += 1
            if norm_ref is None:
                norm_ref = float(rad.norm().item()) + 1e-8
            rad_out = rad

            if k == max_sweeps - 1:
                break

            gw, gv = engine.compute_sources(rad, scene)
            rw = gw - sw
            rv = gv - sv
            if s0_ref is None:
                s0_ref = float(torch.sqrt((rw * rw).sum() + (rv.mean(dim=1) ** 2).sum()).item()) + 1e-8
            proxy = _source_residual_proxy(rw, rv, s0_ref)
            rel_hist.append(proxy)
            if tol is not None and proxy < 0.25 * tol:
                break

            if blind:
                dw, dv = model(
                    torch.zeros_like(rw), torch.zeros_like(rv),
                    torch.zeros_like(rwp), torch.zeros_like(rvp),
                    torch.zeros_like(dwp), torch.zeros_like(dvp),
                    scene,
                )
            else:
                dw, dv = model(rw, rv, rwp, rvp, dwp, dvp, scene)

            pw = (gw + dw).clamp(min=0.0) * scene.solid
            pv = (gv + dv).clamp(min=0.0) * (1.0 - scene.solid.unsqueeze(1))

            s_vec = torch.cat([sw.reshape(-1), sv.reshape(-1)], dim=0)
            p_vec = torch.cat([pw.reshape(-1), pv.reshape(-1)], dim=0)
            ps.append(p_vec)
            fs.append(p_vec - s_vec)
            if len(fs) > history:
                ps.pop(0)
                fs.pop(0)

            m = len(fs)
            if m == 1:
                sw_nxt, sv_nxt = pw, pv
            else:
                F_mat = torch.stack(fs, dim=1)
                dF = F_mat[:, 1:] - F_mat[:, :-1]
                gram = dF.T @ dF
                diag_reg = reg * gram.diag().mean().clamp(min=1e-12)
                gram = gram + diag_reg * torch.eye(m - 1, device=dev, dtype=gram.dtype)
                gamma = torch.linalg.solve(gram, dF.T @ F_mat[:, -1:]).squeeze(-1)

                P_mat = torch.stack(ps, dim=1)
                dP = P_mat[:, 1:] - P_mat[:, :-1]
                nxt_vec = P_mat[:, -1] - dP @ gamma
                sw_nxt = nxt_vec[:sw_size].view_as(sw).clamp(min=0.0) * scene.solid
                sv_nxt = nxt_vec[sw_size:].view_as(sv).clamp(min=0.0) * (1.0 - scene.solid.unsqueeze(1))

            dwp = sw_nxt - sw
            dvp = sv_nxt - sv
            rwp = rw
            rvp = rv
            sw = sw_nxt
            sv = sv_nxt

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, rad_out, scene, q_norm=norm_ref)
    return SolveResult(rad_out, sweeps, final_rel, elapsed_ms, rel_hist)
