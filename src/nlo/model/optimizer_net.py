"""Ultra-tiny (<100K params) scale- & channel-equivariant multi-scale residual optimizer."""

from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlo.physics.solvers import SolveResult, compute_rel_residual
from nlo.physics.transport import RadiativeTransport2D, SceneFields


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    groups = 4 if out_ch % 4 == 0 else 1
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
        nn.GroupNorm(groups, out_ch),
        nn.SiLU(),
    )


class NeuralLightOptimizer(nn.Module):
    """Learned iterative preconditioner for 2D Radiative Transfer + Surface GI.

    Channel-equivariant across RGB/spectral channels, strictly linear-scale equivariant
    w.r.t. radiation magnitude, and guaranteed to output zero at exact equilibrium (r=0).
    """

    def __init__(self, num_dirs: int = 16, base_width: int = 16) -> None:
        super().__init__()
        self.num_dirs = num_dirs
        angles = torch.arange(num_dirs, dtype=torch.float32) * (2.0 * math.pi / num_dirs)
        self.register_buffer("cos_a", torch.cos(angles))
        self.register_buffer("sin_a", torch.sin(angles))
        self.register_buffer("cos2_a", torch.cos(2.0 * angles))
        self.register_buffer("sin2_a", torch.sin(2.0 * angles))

        # 15 angular moment features (5 moments x 3 fields: r_curr, r_prev, d_prev)
        # + 4 optical scene features (solid, albedo, optical_density, scat_albedo)
        in_ch = 19
        w0 = base_width         # 16
        w1 = (base_width * 3) // 2  # 24
        w2 = base_width * 2     # 32

        self.enc0 = _conv_block(in_ch, w0)
        self.enc1 = _conv_block(w0, w1)
        self.enc2 = _conv_block(w1, w2)
        self.bottleneck = _conv_block(w2, w2)

        # Global scene context injection at 4x4/1x1 bottleneck
        self.global_fc = nn.Sequential(
            nn.Linear(w2, w2),
            nn.SiLU(),
            nn.Linear(w2, w2),
        )

        self.dec2_proj = nn.Conv2d(w2 + w2, w1, kernel_size=1)
        self.dec2 = _conv_block(w1, w1)
        self.dec1_proj = nn.Conv2d(w1 + w1, w0, kernel_size=1)
        self.dec1 = _conv_block(w0, w0)
        self.dec0_proj = nn.Conv2d(w0 + w0, w0, kernel_size=1)
        self.dec0 = _conv_block(w0, w0)

        # Directional lifting + per-direction residual refinement (shared across all D angles)
        # Takes: spatial feature u (w0) + directional residuals (3) + cos/sin (2)
        self.dir_head = nn.Sequential(
            nn.Conv2d(w0 + 5, 16, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        # Harmonic spatial shortcut (0th + 1st moments) added directly for fast global bounce
        self.harmonic_head = nn.Conv2d(w0, 3, kernel_size=1)

        # Global step-scale head inspired by NeDO's scale_head (bounded log-scale multiplier)
        self.scale_head = nn.Sequential(
            nn.Linear(w0, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def _angular_moments(self, x: torch.Tensor) -> torch.Tensor:
        """Compute 5 angular moments (m0, m1x, m1y, m2x, m2y) for tensor (BC, D, H, W)."""
        m0 = x.mean(dim=1, keepdim=True)
        c1 = self.cos_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        s1 = self.sin_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        c2 = self.cos2_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        s2 = self.sin2_a.view(1, -1, 1, 1).to(dtype=x.dtype)
        m1x = (x * c1).mean(dim=1, keepdim=True)
        m1y = (x * s1).mean(dim=1, keepdim=True)
        m2x = (x * c2).mean(dim=1, keepdim=True)
        m2y = (x * s2).mean(dim=1, keepdim=True)
        return torch.cat([m0, m1x, m1y, m2x, m2y], dim=1)

    def forward(
        self,
        r_curr: torch.Tensor,
        r_prev: torch.Tensor,
        d_prev: torch.Tensor,
        scene: SceneFields,
    ) -> torch.Tensor:
        """Predict multi-bounce correction Delta I of shape (B, D, C, H, W)."""
        B, D, C, H, W = r_curr.shape
        BC = B * C

        # Fold color channels into batch for exact RGB/spectral equivariance
        rc = r_curr.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        rp = r_prev.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        dp = d_prev.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)

        # RMS scale per (batch, channel) for exact linear scale equivariance & zero fixed-point
        rms = torch.sqrt((rc * rc).mean(dim=(1, 2, 3), keepdim=True) + 0.0)
        nonzero = (rms > 1e-12).to(dtype=rc.dtype)
        safe_rms = rms.clamp(min=1e-12)

        rc_n = (rc / safe_rms) * nonzero
        rp_n = (rp / safe_rms) * nonzero
        dp_n = (dp / safe_rms) * nonzero

        # Optical features per (B*C, 1, H, W)
        solid_bc = scene.solid.expand(B, C, H, W).reshape(BC, 1, H, W)
        alb_bc = (scene.albedo * scene.solid).reshape(BC, 1, H, W)
        sig_s = (scene.sigma_s * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_a = (scene.sigma_a * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_t = sig_s + sig_a
        opt_dens = 1.0 - torch.exp(-sig_t)
        scat_alb = (sig_s / (sig_t + 1e-4)) * (1.0 - solid_bc)

        spatial_in = torch.cat(
            [
                self._angular_moments(rc_n),
                self._angular_moments(rp_n),
                self._angular_moments(dp_n),
                solid_bc,
                alb_bc,
                opt_dens,
                scat_alb,
            ],
            dim=1,
        )

        # Multi-scale spatial V-cycle
        e0 = self.enc0(spatial_in)                       # (BC, w0, H, W)
        e1 = self.enc1(F.avg_pool2d(e0, 2))              # (BC, w1, H/2, W/2)
        e2 = self.enc2(F.avg_pool2d(e1, 2))              # (BC, w2, H/4, W/4)
        bn = self.bottleneck(F.avg_pool2d(e2, 2))        # (BC, w2, H/8, W/8)

        g_ctx = self.global_fc(bn.mean(dim=(2, 3))).view(BC, -1, 1, 1)
        bn = bn + g_ctx

        d2 = F.interpolate(bn, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.dec2_proj(torch.cat([d2, e2], dim=1)))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.dec1_proj(torch.cat([d1, e1], dim=1)))

        d0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        u = self.dec0(self.dec0_proj(torch.cat([d0, e0], dim=1)))  # (BC, w0, H, W)

        # Harmonic projection (c0, cx, cy)
        harm = self.harmonic_head(u)  # (BC, 3, H, W)
        c0 = harm[:, 0:1]
        cx = harm[:, 1:2]
        cy = harm[:, 2:3]
        cos_d = self.cos_a.view(1, D, 1, 1).to(dtype=u.dtype)
        sin_d = self.sin_a.view(1, D, 1, 1).to(dtype=u.dtype)
        harm_dir = c0 + cx * cos_d + cy * sin_d  # (BC, D, H, W)

        # Per-direction refinement fused efficiently across (BC*D, ...)
        u_rep = u.unsqueeze(1).expand(B * C, D, -1, H, W).reshape(BC * D, -1, H, W)
        r_feats = torch.stack(
            [
                rc_n,
                rp_n,
                dp_n,
                cos_d.expand(BC, D, H, W),
                sin_d.expand(BC, D, H, W),
            ],
            dim=2,
        ).reshape(BC * D, 5, H, W)
        dir_ref = self.dir_head(torch.cat([u_rep, r_feats], dim=1)).view(BC, D, H, W)

        # Global step-scale modulation (exp(2 * tanh(q / 2)) in [e^-2, e^2])
        q = self.scale_head(u.mean(dim=(2, 3)))  # (BC, 1)
        scale_mult = torch.exp(2.0 * torch.tanh(0.5 * q)).view(BC, 1, 1, 1)

        delta_bc = (harm_dir + dir_ref) * scale_mult * rms * nonzero
        return delta_bc.view(B, C, D, H, W).permute(0, 2, 1, 3, 4).contiguous()


def solve_neural_iterative(
    engine: RadiativeTransport2D,
    model: NeuralLightOptimizer,
    scene: SceneFields,
    max_sweeps: int = 8,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    blind: bool = False,
) -> SolveResult:
    """Iterative physics-residual solver using `model` as a learned preconditioner.

    Every sweep computes exact G^{(k)} = T(Q + K(I^{(k)})), so the final output
    always ends with an exact transport sweep projection for razor-sharp shadows.
    """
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
                delta = model(zeros, zeros, zeros, scene)
            else:
                delta = model(r_curr, r_prev, d_prev, scene)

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
