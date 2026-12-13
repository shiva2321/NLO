"""Exact 2D Discrete-Ordinates Radiative Transfer + Surface Reflection engine."""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch
import torch.nn as nn


@dataclass
class SceneFields:
    """Physical field tensors defining a 2D light-transport + participating-media scene.

    All spatial tensors use shape (B, C, H, W) except `solid` which is (B, 1, H, W)
    and optional `phase_g` which is scalar float.
    """

    solid: torch.Tensor          # (B, 1, H, W) binary 0.0 (air/media) or 1.0 (opaque solid)
    albedo: torch.Tensor         # (B, C, H, W) surface diffuse reflectance in [0, 1)
    wall_emission: torch.Tensor  # (B, C, H, W) surface emission >= 0
    sigma_a: torch.Tensor        # (B, C, H, W) volumetric absorption >= 0
    sigma_s: torch.Tensor        # (B, C, H, W) volumetric scattering >= 0
    vol_emission: torch.Tensor   # (B, C, H, W) volumetric emission >= 0
    phase_g: float = 0.0         # 2D Henyey-Greenstein asymmetry factor in (-0.95, 0.95)

    @property
    def channels(self) -> int:
        return int(self.albedo.shape[1])


class _FastIsotropicSweep(torch.autograd.Function):
    """Exact ray sweep forward + contention-free pre-indexed adjoint backward."""

    @staticmethod
    def forward(
        ctx,
        emit_hw: torch.Tensor,
        T_before: torch.Tensor,
        idx_flat: torch.Tensor,
        rev_idx_flat: torch.Tensor,
        dims: tuple[int, int, int, int, int, int, int],
    ) -> torch.Tensor:
        B, D, C, H, W, S, max_deg = dims
        HW = H * W
        pad_zero = torch.zeros((1, B, C), device=emit_hw.device, dtype=emit_hw.dtype)
        emit_pad = torch.cat([emit_hw, pad_zero], dim=0)  # (HW+1, B, C)
        e = emit_pad[idx_flat].view(D, H, W, S, B, C)
        ctx.save_for_backward(T_before, rev_idx_flat)
        ctx.dims = dims
        return (T_before * e).sum(dim=3).permute(3, 0, 4, 1, 2).contiguous()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        T_before, rev_idx_flat = ctx.saved_tensors
        B, D, C, H, W, S, max_deg = ctx.dims
        HW = H * W
        go = grad_out.permute(1, 3, 4, 0, 2).unsqueeze(3)  # (D, H, W, 1, B, C)
        contrib_grad = (T_before * go).reshape(D * H * W * S, B * C)
        zero_pad = torch.zeros((1, B * C), device=contrib_grad.device, dtype=contrib_grad.dtype)
        cg_pad = torch.cat([contrib_grad, zero_pad], dim=0)
        g_emit_hw = cg_pad[rev_idx_flat].view(HW, max_deg, B, C).sum(dim=1)
        return g_emit_hw, None, None, None, None


class RadiativeTransport2D(nn.Module):
    """Exact 1-bounce 2D discrete-ordinates ray sweep and local bounce operator.

    Solves the fixed-point equation:
        I = T(Q + K(I))
    where T is exact Beer-Lambert + opaque-wall ray marching along D directions,
    Q is primary volume/wall emission, and K is local scattering + wall reflection.
    """

    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        num_dirs: int = 16,
        step_size: float = 1.0,
        max_steps: int | None = None,
        dir_chunk: int = 16,
    ) -> None:
        super().__init__()
        if step_size < 0.75:
            raise ValueError("step_size must be >= 0.75 so m=1 exits the starting cell across all angles")
        self.height = height
        self.width = width
        self.num_dirs = num_dirs
        self.step_size = float(step_size)
        self.max_steps = max_steps or int(math.ceil(math.hypot(height, width) / self.step_size)) + 1
        self.dir_chunk = min(dir_chunk, num_dirs)

        angles = torch.arange(num_dirs, dtype=torch.float32) * (2.0 * math.pi / num_dirs)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        self.register_buffer("angles", angles)
        self.register_buffer("dirs", torch.stack([cos_a, sin_a], dim=-1))
        self.register_buffer("weights", torch.full((num_dirs,), 1.0 / num_dirs))

        ys = torch.arange(height, dtype=torch.float32).view(1, 1, height, 1) + 0.5
        xs = torch.arange(width, dtype=torch.float32).view(1, 1, 1, width) + 0.5
        steps = (torch.arange(1, self.max_steps + 1, dtype=torch.float32) * self.step_size).view(
            1, self.max_steps, 1, 1
        )

        dx = cos_a.view(num_dirs, 1, 1, 1)
        dy = sin_a.view(num_dirs, 1, 1, 1)

        sample_x = torch.floor(xs - steps * dx).to(torch.long)
        sample_y = torch.floor(ys - steps * dy).to(torch.long)

        in_bounds = (sample_x >= 0) & (sample_x < width) & (sample_y >= 0) & (sample_y < height)
        flat_idx = torch.where(
            in_bounds,
            sample_y.clamp(0, height - 1) * width + sample_x.clamp(0, width - 1),
            torch.full_like(sample_x, height * width),
        ).permute(0, 2, 3, 1).contiguous()
        self.register_buffer("flat_idx_dhws", flat_idx)          # (D, H, W, S)
        self.register_buffer("flat_idx_1d", flat_idx.reshape(-1))
        self.register_buffer("step1_idx", flat_idx[:, :, :, 0])  # (D, H, W)

        # Build reverse gather index table for contention-free exact adjoint backward
        HW = height * width
        total_rays = num_dirs * HW * self.max_steps
        valid_src = torch.nonzero(self.flat_idx_1d < HW, as_tuple=False).squeeze(-1)
        valid_q = self.flat_idx_1d[valid_src]
        order = torch.argsort(valid_q)
        sorted_q = valid_q[order]
        sorted_src = valid_src[order]
        counts = torch.bincount(sorted_q, minlength=HW)
        self.rev_max_deg = int(counts.max().item()) if counts.numel() > 0 else 1
        offsets = torch.zeros(HW + 1, dtype=torch.long)
        offsets[1:] = torch.cumsum(counts, dim=0)
        q_ids = torch.repeat_interleave(torch.arange(HW, dtype=torch.long), counts)
        pos_in_row = torch.arange(sorted_src.numel(), dtype=torch.long) - offsets[q_ids]
        rev_idx = torch.full((HW, self.rev_max_deg), total_rays, dtype=torch.long)
        rev_idx[q_ids, pos_in_row] = sorted_src
        self.register_buffer("rev_idx_flat", rev_idx.reshape(-1))

    def phase_matrix(self, g: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Compute normalized 2D Henyey-Greenstein / Poisson phase matrix P[d_out, d_in]."""
        if abs(g) < 1e-6:
            return torch.ones((self.num_dirs, self.num_dirs), device=device, dtype=dtype)
        diff = self.angles.view(-1, 1) - self.angles.view(1, -1)
        g2 = g * g
        p = (1.0 - g2) / (1.0 + g2 - 2.0 * g * torch.cos(diff)).clamp(min=1e-6)
        p = p / (p.mean(dim=-1, keepdim=True) + 1e-12)
        return p.to(device=device, dtype=dtype)

    def _exposed_mask(self, solid: torch.Tensor) -> torch.Tensor:
        """Return binary (B, D, 1, H, W) mask where step m=1 from pixel is non-solid."""
        B, _, H, W = solid.shape
        pad_solid = torch.cat(
            [solid.view(B, 1, H * W), torch.zeros((B, 1, 1), device=solid.device, dtype=solid.dtype)],
            dim=-1,
        )
        step1_solid = pad_solid[:, 0, self.step1_idx]  # (B, D, H, W)
        return (1.0 - step1_solid).unsqueeze(2)

    def compute_sources(
        self, rad: torch.Tensor, scene: SceneFields
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute outgoing wall radiosity (B, C, H, W) and directional volume source (B, D, C, H, W)."""
        B, D, C, H, W = rad.shape
        exposed = self._exposed_mask(scene.solid)
        w = self.weights.view(1, D, 1, 1, 1).to(dtype=rad.dtype)

        weighted_exp = w * exposed
        hemi_norm = weighted_exp.sum(dim=1).clamp(min=1e-6)
        in_hemi = (weighted_exp * rad).sum(dim=1) / hemi_norm
        wall_radiosity = (scene.wall_emission + scene.albedo * in_hemi) * scene.solid

        if abs(scene.phase_g) < 1e-6:
            in_scatter = (w * rad).sum(dim=1, keepdim=True).expand(B, D, C, H, W)
        else:
            P = self.phase_matrix(scene.phase_g, rad.device, rad.dtype)
            in_scatter = torch.einsum("ij,bjchw->bichw", P / D, rad)

        vol_source = (scene.vol_emission.unsqueeze(1) + scene.sigma_s.unsqueeze(1) * in_scatter) * (
            1.0 - scene.solid.unsqueeze(1)
        )
        return wall_radiosity, vol_source

    @staticmethod
    def _exp_integrator(sigma_t: torch.Tensor, ds: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact segment transmittance exp(-sigma_t * ds) and emission factor (1 - exp(-sigma_t * ds)) / sigma_t."""
        tau = sigma_t * ds
        trans = torch.exp(-tau)
        small = tau < 1e-4
        safe_sigma = torch.where(small, torch.ones_like(sigma_t), sigma_t)
        analytic = (1.0 - trans) / safe_sigma
        taylor = ds * (1.0 - 0.5 * tau + (tau * tau) / 6.0)
        beta = torch.where(small, taylor, analytic)
        return trans, beta

    def transport_sweep(
        self, wall_radiosity: torch.Tensor, vol_source: torch.Tensor, scene: SceneFields
    ) -> torch.Tensor:
        """Execute exact 1-bounce Beer-Lambert + opaque-wall ray sweep along all D directions."""
        B, D, C, H, W = vol_source.shape
        HW = H * W

        with torch.no_grad():
            sigma_t = (scene.sigma_a + scene.sigma_s) * (1.0 - scene.solid)
            trans_cell, beta_cell = self._exp_integrator(sigma_t, self.step_size)
            trans_cell = trans_cell * (1.0 - scene.solid)

        # Fast isotropic path: single packed gather + contention-free custom adjoint
        if abs(scene.phase_g) < 1e-6:
            local_emit = scene.solid * wall_radiosity + (1.0 - scene.solid) * (vol_source[:, 0] * beta_cell)
            emit_hw = local_emit.view(B, C, HW).permute(2, 0, 1).contiguous()  # (HW, B, C)

            if self.dir_chunk == D:
                with torch.no_grad():
                    pad_t = torch.cat(
                        [
                            trans_cell.view(B, C, HW).permute(2, 0, 1),
                            torch.ones((1, B, C), device=trans_cell.device, dtype=trans_cell.dtype),
                        ],
                        dim=0,
                    )
                    t_m = pad_t[self.flat_idx_1d].view(D, H, W, self.max_steps, B, C)
                    ones_head = torch.ones((D, H, W, 1, B, C), device=t_m.device, dtype=t_m.dtype)
                    T_before = torch.cumprod(torch.cat([ones_head, t_m[..., :-1, :, :]], dim=3), dim=3)
                return _FastIsotropicSweep.apply(
                    emit_hw,
                    T_before,
                    self.flat_idx_1d,
                    self.rev_idx_flat,
                    (B, D, C, H, W, self.max_steps, self.rev_max_deg),
                )

            pad_t = torch.cat(
                [trans_cell.view(B, C, HW).permute(2, 0, 1), torch.ones((1, B, C), device=trans_cell.device, dtype=trans_cell.dtype)],
                dim=0,
            )
            pad_e = torch.cat([emit_hw, torch.zeros((1, B, C), device=emit_hw.device, dtype=emit_hw.dtype)], dim=0)
            out_rad = torch.empty((B, D, C, H, W), device=vol_source.device, dtype=vol_source.dtype)
            for d0 in range(0, D, self.dir_chunk):
                d1 = min(d0 + self.dir_chunk, D)
                dc = d1 - d0
                idx_flat = self.flat_idx_dhws[d0:d1].reshape(-1)
                with torch.no_grad():
                    t_m = pad_t[idx_flat].view(dc, H, W, self.max_steps, B, C)
                    ones_head = torch.ones((dc, H, W, 1, B, C), device=t_m.device, dtype=t_m.dtype)
                    T_before = torch.cumprod(torch.cat([ones_head, t_m[..., :-1, :, :]], dim=3), dim=3)
                e_m = pad_e[idx_flat].view(dc, H, W, self.max_steps, B, C)
                out_rad[:, d0:d1] = (T_before * e_m).sum(dim=3).permute(3, 0, 4, 1, 2)
            return out_rad

        # Anisotropic phase function path: directional vol_source gathered separately
        wall_emit_cell = scene.solid * wall_radiosity
        vol_scale = (1.0 - scene.solid) * beta_cell
        pad_t = torch.cat(
            [trans_cell.view(B, C, HW).permute(2, 0, 1), torch.ones((1, B, C), device=trans_cell.device, dtype=trans_cell.dtype)],
            dim=0,
        )
        pad_w = torch.cat(
            [wall_emit_cell.view(B, C, HW).permute(2, 0, 1), torch.zeros((1, B, C), device=wall_emit_cell.device, dtype=wall_emit_cell.dtype)],
            dim=0,
        )
        pad_vs = torch.cat(
            [vol_scale.view(B, C, HW).permute(2, 0, 1), torch.zeros((1, B, C), device=vol_scale.device, dtype=vol_scale.dtype)],
            dim=0,
        )
        vol_flat = torch.cat(
            [vol_source.view(B, D, C, HW), torch.zeros((B, D, C, 1), device=vol_source.device, dtype=vol_source.dtype)],
            dim=-1,
        )

        out_rad = torch.empty((B, D, C, H, W), device=vol_source.device, dtype=vol_source.dtype)
        for d0 in range(0, D, self.dir_chunk):
            d1 = min(d0 + self.dir_chunk, D)
            dc = d1 - d0
            idx = self.flat_idx_dhws[d0:d1]
            idx_flat = idx.reshape(-1)
            with torch.no_grad():
                t_m = pad_t[idx_flat].view(dc, H, W, self.max_steps, B, C)
                ones_head = torch.ones((dc, H, W, 1, B, C), device=t_m.device, dtype=t_m.dtype)
                T_before = torch.cumprod(torch.cat([ones_head, t_m[..., :-1, :, :]], dim=3), dim=3)
            w_m = pad_w[idx_flat].view(dc, H, W, self.max_steps, B, C)
            vs_m = pad_vs[idx_flat].view(dc, H, W, self.max_steps, B, C)

            idx_v = idx.view(1, dc, 1, H * W * self.max_steps).expand(B, dc, C, -1)
            v_m = torch.gather(vol_flat[:, d0:d1], dim=-1, index=idx_v).view(B, dc, C, H, W, self.max_steps)
            v_m = v_m.permute(1, 3, 4, 5, 0, 2)

            e_m = w_m + vs_m * v_m
            out_rad[:, d0:d1] = (T_before * e_m).sum(dim=3).permute(3, 0, 4, 1, 2)
        return out_rad

    def step_source_iteration(self, rad: torch.Tensor, scene: SceneFields) -> torch.Tensor:
        """Perform one exact bounce: I_{k+1} = T(Q + K(I_k))."""
        wall_rad, vol_src = self.compute_sources(rad, scene)
        return self.transport_sweep(wall_rad, vol_src, scene)

    def residual(self, rad: torch.Tensor, scene: SceneFields) -> torch.Tensor:
        """Exact physics residual r(I) = T(Q + K(I)) - I."""
        return self.step_source_iteration(rad, scene) - rad

    def primary_emission(self, scene: SceneFields) -> torch.Tensor:
        """Compute direct 1-bounce emission field T(Q) with zero bounce input."""
        zeros = torch.zeros(
            (scene.solid.shape[0], self.num_dirs, scene.vol_emission.shape[1], self.height, self.width),
            device=scene.solid.device,
            dtype=scene.vol_emission.dtype,
        )
        return self.step_source_iteration(zeros, scene)

    @staticmethod
    def fluence(rad: torch.Tensor) -> torch.Tensor:
        """Scalar irradiance / fluence Phi(x) = mean_d I_d(x), shape (B, C, H, W)."""
        return rad.mean(dim=1)
