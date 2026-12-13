"""Ultra-fast (~1.5 ms/call, 65K params) directional+spatial V3 residual light optimizer."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlo.physics.solvers import SolveResult, compute_rel_residual
from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class SceneOpticalCache:
    """Precomputed optical tensors and wall-hemisphere weights for zero-overhead inference."""

    opt4_bc: torch.Tensor       # (B*C, 4, H, W)
    hemi_norm_w: torch.Tensor   # (B*C, D, H, W) = (albedo * solid * w * exposed) / hemi_norm
    sig_s_open: torch.Tensor    # (B*C, 1, H, W) = sigma_s * (1 - solid)


def prepare_scene_cache(engine: RadiativeTransport2D, scene: SceneFields) -> SceneOpticalCache:
    B, C, H, W = scene.albedo.shape
    D = engine.num_dirs
    BC = B * C
    with torch.no_grad():
        solid_bc = scene.solid.expand(B, C, H, W).reshape(BC, 1, H, W)
        alb_bc = (scene.albedo * scene.solid).reshape(BC, 1, H, W)
        sig_s = (scene.sigma_s * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_a = (scene.sigma_a * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_t = sig_s + sig_a
        opt_dens = 1.0 - torch.exp(-sig_t)
        scat_alb = (sig_s / (sig_t + 1e-4)) * (1.0 - solid_bc)
        opt4_bc = torch.cat([solid_bc, alb_bc, opt_dens, scat_alb], dim=1)

        exposed = engine._exposed_mask(scene.solid)  # (B, D, 1, H, W)
        w = engine.weights.view(1, D, 1, 1, 1).to(dtype=scene.solid.dtype)
        we = w * exposed
        hn = we.sum(dim=1).clamp(min=1e-6)  # (B, 1, 1, H, W)
        we_norm = (we / hn.unsqueeze(1)).expand(B, D, C, H, W).permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        hemi_norm_w = we_norm * alb_bc

    return SceneOpticalCache(opt4_bc=opt4_bc, hemi_norm_w=hemi_norm_w, sig_s_open=sig_s)


def _c3(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1), nn.SiLU())


class FastLightOptimizerV3(nn.Module):
    """65K-param directional-encoder + multi-scale V-cycle optimizer."""

    def __init__(self, num_dirs: int = 16, base_width: int = 16) -> None:
        super().__init__()
        self.num_dirs = num_dirs
        angles = torch.arange(num_dirs, dtype=torch.float32) * (2.0 * math.pi / num_dirs)
        basis = torch.stack(
            [
                torch.full((num_dirs,), 1.0 / num_dirs),
                torch.cos(angles) / num_dirs,
                torch.sin(angles) / num_dirs,
            ],
            dim=0,
        ).view(3, num_dirs, 1, 1)
        self.register_buffer("basis", basis)

        w0 = base_width                # 16
        w1 = (base_width * 3) // 2     # 24
        w2 = base_width * 2            # 32

        # e0 inputs: rc_n (D) + basis(rp_n) (3) + basis(dp_n) (3) + wb(1) + vb(1) + opt4(4) = D + 12
        self.e0 = _c3(num_dirs + 12, w0)
        self.e1 = _c3(w0, w1)
        self.e2 = _c3(w1, w2)
        self.e3 = _c3(w2, w2)
        self.gfc = nn.Sequential(nn.Linear(w2, w2), nn.SiLU(), nn.Linear(w2, w2))

        self.d2 = _c3(w2 + w2, w2)
        self.d1 = _c3(w2 + w1, w1)
        self.d0 = _c3(w1 + w0, w0)

        self.dir_out = nn.Sequential(
            nn.Conv2d(w0 + 3 * num_dirs, w0 + num_dirs, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(w0 + num_dirs, num_dirs, kernel_size=1),
        )
        self.sc = nn.Sequential(nn.Linear(w0, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(
        self,
        r_curr: torch.Tensor,
        r_prev: torch.Tensor,
        d_prev: torch.Tensor,
        cache: SceneOpticalCache,
    ) -> torch.Tensor:
        B, D, C, H, W = r_curr.shape
        BC = B * C

        rc = r_curr.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        rp = r_prev.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        dp = d_prev.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)

        rms = torch.sqrt((rc * rc).mean(dim=(1, 2, 3), keepdim=True))
        nonzero = (rms > 1e-12).to(dtype=rc.dtype)
        safe_rms = rms.clamp(min=1e-12)

        rc_n = (rc / safe_rms) * nonzero
        rp_n = (rp / safe_rms) * nonzero
        dp_n = (dp / safe_rms) * nonzero

        # Single F.conv2d basis projection + inline bounce sources (<0.3ms total)
        basis = self.basis.to(dtype=rc.dtype)
        mrp = F.conv2d(rp_n, basis)
        mdp = F.conv2d(dp_n, basis)
        wb = (rc_n * cache.hemi_norm_w).sum(dim=1, keepdim=True)
        vb = rc_n.mean(dim=1, keepdim=True) * cache.sig_s_open

        e0 = self.e0(torch.cat([rc_n, mrp, mdp, wb, vb, cache.opt4_bc], dim=1))
        e1 = self.e1(F.avg_pool2d(e0, 2))
        e2 = self.e2(F.avg_pool2d(e1, 2))
        e3 = self.e3(F.avg_pool2d(e2, 2))
        e3 = e3 + self.gfc(e3.mean(dim=(2, 3))).view(BC, -1, 1, 1)

        d2 = self.d2(torch.cat([F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        u = self.d0(torch.cat([F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False), e0], dim=1))

        out = self.dir_out(torch.cat([u, rc_n, rp_n, dp_n], dim=1))
        scale_mult = torch.exp(2.0 * torch.tanh(0.5 * self.sc(u.mean(dim=(2, 3))))).view(BC, 1, 1, 1)
        delta_bc = out * scale_mult * rms * nonzero
        return delta_bc.view(B, C, D, H, W).permute(0, 2, 1, 3, 4).contiguous()


def solve_v3_iterative(
    engine: RadiativeTransport2D,
    model: FastLightOptimizerV3,
    scene: SceneFields,
    max_sweeps: int = 8,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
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

    cache = prepare_scene_cache(engine, scene)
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
                delta = model(zeros, zeros, zeros, cache)
            else:
                delta = model(r_curr, r_prev, d_prev, cache)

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


def solve_v3_precond_anderson(
    engine: RadiativeTransport2D,
    model: FastLightOptimizerV3,
    scene: SceneFields,
    history: int = 4,
    reg: float = 1e-6,
    max_sweeps: int = 16,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
    if scene.solid.shape[0] != 1:
        raise ValueError("solve_v3_precond_anderson requires B=1")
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

    cache = prepare_scene_cache(engine, scene)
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
                delta = model(zeros, zeros, zeros, cache)
            else:
                delta = model(r_curr, r_prev, d_prev, cache)

            p_cand = (g + delta).clamp(min=0.0)
            ps.append(p_cand.reshape(-1))
            fs.append((p_cand - rad).reshape(-1))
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
