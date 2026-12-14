"""From-scratch PyTorch 3D Discrete-Ordinates Radiative Transfer engine + Procedural 3D Scene Suite."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
import torch
import torch.nn as nn

from nlo.physics.solvers import SolveResult


TRAIN_SEEDS_3D = range(3000, 3500)
VAL_SEEDS_3D = range(3500, 3525)
TEST_SEEDS_3D = range(4000, 4025)

TRAIN_SEEDS_DENSE_3D = range(5000, 5500)
VAL_SEEDS_DENSE_3D = range(5500, 5525)
TEST_SEEDS_DENSE_3D = range(6000, 6025)


@dataclass
class SceneFields3D:
    """Physical 3D field tensors defining volumetric + surface light transport.

    Spatial tensors use shape (B, C, Z, Y, X) except `solid` which is (B, 1, Z, Y, X).
    """

    solid: torch.Tensor
    albedo: torch.Tensor
    wall_emission: torch.Tensor
    sigma_a: torch.Tensor
    sigma_s: torch.Tensor
    vol_emission: torch.Tensor
    phase_g: float = 0.0

    @property
    def channels(self) -> int:
        return int(self.albedo.shape[1])

    @property
    def depth(self) -> int:
        return int(self.albedo.shape[2])

    @property
    def height(self) -> int:
        return int(self.albedo.shape[3])

    @property
    def width(self) -> int:
        return int(self.albedo.shape[4])


def fibonacci_sphere_dirs(
    num_dirs: int,
    theta_offset: float = 0.0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return (D, 3) unit sphere directions matching Rust `f32` arithmetic (antipodal when D even)."""
    ga = torch.tensor(math.pi * (3.0 - math.sqrt(5.0)), device=device, dtype=torch.float32)
    off = torch.tensor(float(theta_offset), device=device, dtype=torch.float32)
    if num_dirs % 2 == 0 and num_dirs >= 2:
        half = num_dirs // 2
        idx = torch.arange(half, device=device, dtype=torch.float32)
        half_t = torch.tensor(float(half), device=device, dtype=torch.float32)
        z = 1.0 - (idx + 0.5) / half_t
        r = torch.sqrt((1.0 - z * z).clamp(min=0.0))
        phi = idx * ga + off
        pos = torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1)
        return torch.cat([pos, -pos], dim=0).to(dtype=dtype)
    idx = torch.arange(num_dirs, device=device, dtype=torch.float32)
    d_t = torch.tensor(float(num_dirs), device=device, dtype=torch.float32)
    z = 1.0 - 2.0 * (idx + 0.5) / d_t
    r = torch.sqrt((1.0 - z * z).clamp(min=0.0))
    phi = idx * ga + off
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1).to(dtype=dtype)


class _FastIsotropic3dSweep(torch.autograd.Function):
    """Memory-lean chunked 3D isotropic ray sweep forward + spread adjoint backward."""

    @staticmethod
    def forward(ctx, emit_vox: torch.Tensor, t_pad_in: torch.Tensor, cached_chunks: list, dims: tuple):
        B, D, C, Z, H, W, S_d, dc = dims
        vox = Z * H * W
        pad_z = torch.zeros((4096, B, C), device=emit_vox.device, dtype=emit_vox.dtype)
        e_pad = torch.cat([emit_vox, pad_z], dim=0)
        ones_p = torch.ones((1, vox, 1, B, C), device=emit_vox.device, dtype=emit_vox.dtype)
        chunks_out = []
        for ci, d0 in enumerate(range(0, D, dc)):
            d1 = min(D, d0 + dc)
            cdc = d1 - d0
            idx_c, idx_pad, _ = cached_chunks[ci]
            tg = t_pad_in[idx_pad].view(cdc, vox, S_d, B, C)
            tb_c = torch.cat([ones_p.expand(cdc, vox, 1, B, C), torch.cumprod(tg[:, :, :-1], dim=2)], dim=2)
            eg = e_pad[idx_c].view(cdc, vox, S_d, B, C)
            chunks_out.append((tb_c * eg).sum(dim=2).permute(2, 0, 3, 1))
        ctx.save_for_backward(t_pad_in)
        ctx.cached_chunks = cached_chunks
        ctx.dims = dims
        return torch.cat(chunks_out, dim=1).contiguous().view(B, D, C, Z, H, W)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (t_pad_in,) = ctx.saved_tensors
        B, D, C, Z, H, W, S_d, dc = ctx.dims
        vox = Z * H * W
        go = grad_out.view(B, D, C, vox).permute(1, 3, 0, 2)
        g_pad = torch.zeros((vox + 4096, B, C), device=grad_out.device, dtype=grad_out.dtype)
        ones_p = torch.ones((1, vox, 1, B, C), device=grad_out.device, dtype=grad_out.dtype)
        for ci, d0 in enumerate(range(0, D, dc)):
            d1 = min(D, d0 + dc)
            cdc = d1 - d0
            idx_c, idx_pad, _ = ctx.cached_chunks[ci]
            tg = t_pad_in[idx_pad].view(cdc, vox, S_d, B, C)
            tb_c = torch.cat([ones_p.expand(cdc, vox, 1, B, C), torch.cumprod(tg[:, :, :-1], dim=2)], dim=2)
            cg = (tb_c * go[d0:d1].unsqueeze(2)).reshape(-1, B, C)
            g_pad.index_add_(0, idx_c, cg)
        return g_pad[:vox], None, None, None


class _FastAnisotropic3dSweep(torch.autograd.Function):
    """Memory-lean chunked 3D anisotropic ray sweep forward + exact adjoint backward."""

    @staticmethod
    def forward(ctx, wall_hw: torch.Tensor, vol_dvox: torch.Tensor, t_pad_in: torch.Tensor, cached_chunks: list, dims: tuple):
        B, D, C, Z, H, W, S_d, dc = dims
        vox = Z * H * W
        pad_z = torch.zeros((4096, B, C), device=wall_hw.device, dtype=wall_hw.dtype)
        ones_p = torch.ones((1, vox, 1, B, C), device=wall_hw.device, dtype=wall_hw.dtype)
        chunks_out = []
        for ci, d0 in enumerate(range(0, D, dc)):
            d1 = min(D, d0 + dc)
            cdc = d1 - d0
            _, idx_pad, idx_aniso = cached_chunks[ci]
            tg = t_pad_in[idx_pad].view(cdc, vox, S_d, B, C)
            tb_c = torch.cat([ones_p.expand(cdc, vox, 1, B, C), torch.cumprod(tg[:, :, :-1], dim=2)], dim=2)
            e_dc = (wall_hw.unsqueeze(0) + vol_dvox[d0:d1]).reshape(cdc * vox, B, C)
            eg = torch.cat([e_dc, pad_z], dim=0)[idx_aniso].view(cdc, vox, S_d, B, C)
            chunks_out.append((tb_c * eg).sum(dim=2).permute(2, 0, 3, 1))
        ctx.save_for_backward(t_pad_in)
        ctx.cached_chunks = cached_chunks
        ctx.dims = dims
        return torch.cat(chunks_out, dim=1).contiguous().view(B, D, C, Z, H, W)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (t_pad_in,) = ctx.saved_tensors
        B, D, C, Z, H, W, S_d, dc = ctx.dims
        vox = Z * H * W
        go = grad_out.view(B, D, C, vox).permute(1, 3, 0, 2)
        g_wall = torch.zeros((vox, B, C), device=grad_out.device, dtype=grad_out.dtype)
        g_vol = torch.zeros((D, vox, B, C), device=grad_out.device, dtype=grad_out.dtype)
        ones_p = torch.ones((1, vox, 1, B, C), device=grad_out.device, dtype=grad_out.dtype)
        for ci, d0 in enumerate(range(0, D, dc)):
            d1 = min(D, d0 + dc)
            cdc = d1 - d0
            _, idx_pad, idx_aniso = ctx.cached_chunks[ci]
            tg = t_pad_in[idx_pad].view(cdc, vox, S_d, B, C)
            tb_c = torch.cat([ones_p.expand(cdc, vox, 1, B, C), torch.cumprod(tg[:, :, :-1], dim=2)], dim=2)
            cg = (tb_c * go[d0:d1].unsqueeze(2)).reshape(-1, B, C)
            g_dc_pad = torch.zeros((cdc * vox + 4096, B, C), device=grad_out.device, dtype=grad_out.dtype)
            g_dc_pad.index_add_(0, idx_aniso, cg)
            g_dc = g_dc_pad[: cdc * vox].view(cdc, vox, B, C)
            g_wall.add_(g_dc.sum(dim=0))
            g_vol[d0:d1].copy_(g_dc)
        return g_wall, g_vol, None, None, None


class RadiativeTransport3D(nn.Module):
    """Exact 1-bounce 3D discrete-ordinates Beer-Lambert ray sweep + wall/volume coupling."""

    def __init__(
        self,
        depth: int = 32,
        height: int = 32,
        width: int = 32,
        num_dirs: int = 26,
        step_size: float = 1.0,
        theta_offset: float = 0.0,
        dir_chunk: int = 8,
    ) -> None:
        super().__init__()
        self.depth = depth
        self.height = height
        self.width = width
        self.num_dirs = num_dirs
        self.step_size = float(step_size)
        self.theta_offset = float(theta_offset)
        self.max_steps = int(math.ceil(math.sqrt(depth * depth + height * height + width * width) / self.step_size)) + 1
        self.dir_chunk = min(dir_chunk, num_dirs)

        dirs = fibonacci_sphere_dirs(num_dirs, theta_offset=theta_offset, dtype=torch.float32)
        self.register_buffer("dirs", dirs)
        self.register_buffer("weights", torch.full((num_dirs,), 1.0 / num_dirs))

        hw = height * width
        vox = depth * hw
        zs = torch.arange(depth, dtype=torch.float32).view(1, depth, 1, 1) + 0.5
        ys = torch.arange(height, dtype=torch.float32).view(1, 1, height, 1) + 0.5
        xs = torch.arange(width, dtype=torch.float32).view(1, 1, 1, width) + 0.5

        dx = dirs[:, 0].view(num_dirs, 1, 1, 1)
        dy = dirs[:, 1].view(num_dirs, 1, 1, 1)
        dz = dirs[:, 2].view(num_dirs, 1, 1, 1)

        sx1 = torch.floor(xs - self.step_size * dx).to(torch.long)
        sy1 = torch.floor(ys - self.step_size * dy).to(torch.long)
        sz1 = torch.floor(zs - self.step_size * dz).to(torch.long)
        in1 = (sx1 >= 0) & (sx1 < width) & (sy1 >= 0) & (sy1 < height) & (sz1 >= 0) & (sz1 < depth)
        step1 = torch.where(
            in1,
            sz1.clamp(0, depth - 1) * hw + sy1.clamp(0, height - 1) * width + sx1.clamp(0, width - 1),
            torch.full_like(sx1, vox),
        )
        self.register_buffer("step1_idx", step1.reshape(num_dirs, vox))

        reach = 1.8 * self.step_size
        sx2 = torch.floor(xs - reach * dx).to(torch.long)
        sy2 = torch.floor(ys - reach * dy).to(torch.long)
        sz2 = torch.floor(zs - reach * dz).to(torch.long)
        in2 = (sx2 >= 0) & (sx2 < width) & (sy2 >= 0) & (sy2 < height) & (sz2 >= 0) & (sz2 < depth)
        step2 = torch.where(
            in2,
            sz2.clamp(0, depth - 1) * hw + sy2.clamp(0, height - 1) * width + sx2.clamp(0, width - 1),
            torch.full_like(sx2, vox),
        )
        self.register_buffer("step2_idx", step2.reshape(num_dirs, vox))
        self.register_buffer("step2_in", in2.reshape(num_dirs, vox))
        self._chunk_idx_cache: dict[tuple[str, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}

    def phase_matrix(self, g: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """3D Henyey-Greenstein phase matrix normalized so mean_j P[i, j] == 1.0."""
        if abs(g) < 1e-6:
            return torch.ones((self.num_dirs, self.num_dirs), device=device, dtype=dtype)
        d = self.dirs.to(device=device, dtype=dtype)
        mu = (d @ d.t()).clamp(-1.0, 1.0)
        g2 = g * g
        den = (1.0 + g2 - 2.0 * g * mu).clamp(min=1e-6)
        p = (1.0 - g2) / (den * torch.sqrt(den))
        return p / (p.mean(dim=-1, keepdim=True) + 1e-12)

    def _exposed_mask(self, solid: torch.Tensor) -> torch.Tensor:
        """Return (B, D, 1, Z, Y, X) visibility mask matching CPU/CUDA edge/corner fallback."""
        B, _, Z, H, W = solid.shape
        vox = Z * H * W
        s_flat = solid.view(B, vox)
        pad1 = torch.cat([s_flat, torch.zeros((B, 1), device=solid.device, dtype=solid.dtype)], dim=1)
        exp1 = 1.0 - pad1[:, self.step1_idx]  # (B, D, vox)
        no_hit = (s_flat > 0.5) & (exp1.sum(dim=1) < 1e-6)  # (B, vox)
        if no_hit.any():
            pad2 = torch.cat([s_flat, torch.ones((B, 1), device=solid.device, dtype=solid.dtype)], dim=1)
            exp2 = torch.where(self.step2_in.unsqueeze(0), 1.0 - pad2[:, self.step2_idx], torch.zeros_like(exp1))
            exp1 = torch.where(no_hit.unsqueeze(1), exp2, exp1)
        return exp1.view(B, self.num_dirs, 1, Z, H, W)

    def compute_sources(self, rad: torch.Tensor, scene: SceneFields3D) -> tuple[torch.Tensor, torch.Tensor]:
        B, D, C, Z, H, W = rad.shape
        exposed = self._exposed_mask(scene.solid)
        w = self.weights.view(1, D, 1, 1, 1, 1).to(dtype=rad.dtype)
        we = w * exposed
        hn = we.sum(dim=1).clamp(min=1e-6)
        in_hemi = (we * rad).sum(dim=1) / hn
        wall_rad = (scene.wall_emission + scene.albedo * in_hemi) * scene.solid

        if abs(scene.phase_g) < 1e-6:
            scat = (w * rad).sum(dim=1, keepdim=True).expand(B, D, C, Z, H, W)
        else:
            P = self.phase_matrix(scene.phase_g, rad.device, rad.dtype)
            scat = torch.einsum("ij,bjczyx->biczyx", P / D, rad)
        vol_src = (scene.vol_emission.unsqueeze(1) + scene.sigma_s.unsqueeze(1) * scat) * (1.0 - scene.solid.unsqueeze(1))
        return wall_rad, vol_src

    @staticmethod
    def _exp_integrator(sigma_t: torch.Tensor, ds: float) -> tuple[torch.Tensor, torch.Tensor]:
        tau = sigma_t * ds
        trans = torch.exp(-tau)
        small = tau < 1e-4
        safe_s = torch.where(small, torch.ones_like(sigma_t), sigma_t)
        beta = torch.where(small, ds * (1.0 - 0.5 * tau + (tau * tau) / 6.0), (1.0 - trans) / safe_s)
        return trans, beta

    def transport_sweep(
        self, wall_rad: torch.Tensor, vol_src: torch.Tensor, scene: SceneFields3D
    ) -> torch.Tensor:
        """Exact chunked 3D ray-sweep along D directions matching CPU/CUDA."""
        B, D, C, Z, H, W = vol_src.shape
        hw = H * W
        vox = Z * hw
        dev = wall_rad.device
        dtype = wall_rad.dtype

        with torch.no_grad():
            sig_t = (scene.sigma_a + scene.sigma_s) * (1.0 - scene.solid)
            trans_cell, beta_cell = self._exp_integrator(sig_t, self.step_size)
            trans_cell = trans_cell * (1.0 - scene.solid)
            t_hw = trans_cell.view(B, C, vox).permute(2, 0, 1).contiguous()
            t_pad = torch.cat([t_hw, torch.ones((1, B, C), device=dev, dtype=dtype)], dim=0)

            zs = torch.arange(Z, device=dev, dtype=torch.float32).view(1, Z, 1, 1, 1) + 0.5
            ys = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1, 1) + 0.5
            xs = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W, 1) + 0.5
            steps = (torch.arange(1, self.max_steps + 1, device=dev, dtype=torch.float32) * self.step_size).view(
                1, 1, 1, 1, self.max_steps
            )

        iso = abs(scene.phase_g) < 1e-6
        wall_hw = (scene.solid * wall_rad).view(B, C, vox).permute(2, 0, 1)

        key = (str(t_pad.device), self.dir_chunk)
        can_cache = D * vox * self.max_steps <= 60_000_000
        cached_chunks = self._chunk_idx_cache.get(key) if can_cache else None
        if can_cache and cached_chunks is None:
            cached_chunks = []
            with torch.no_grad():
                for d0 in range(0, D, self.dir_chunk):
                    d1 = min(D, d0 + self.dir_chunk)
                    dc = d1 - d0
                    d_sub = self.dirs[d0:d1].to(device=dev)
                    dx, dy, dz = [d_sub[:, i].view(dc, 1, 1, 1, 1) for i in range(3)]
                    sx = torch.floor(xs - steps * dx).to(torch.long)
                    sy = torch.floor(ys - steps * dy).to(torch.long)
                    sz = torch.floor(zs - steps * dz).to(torch.long)
                    in_b = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H) & (sz >= 0) & (sz < Z)
                    spr_off = torch.arange(in_b.numel(), device=dev, dtype=torch.long).view_as(in_b) % 4096
                    raw_lin = sz.clamp(0, Z - 1) * hw + sy.clamp(0, H - 1) * W + sx.clamp(0, W - 1)
                    idx_c = torch.where(in_b, raw_lin, spr_off + vox).reshape(-1)
                    idx_pad = torch.where(in_b, raw_lin, torch.full_like(sx, vox)).reshape(-1)
                    k_off = (torch.arange(dc, device=dev, dtype=torch.long) * vox).view(dc, 1, 1, 1, 1)
                    idx_aniso = torch.where(in_b, k_off + raw_lin, dc * vox + spr_off).reshape(-1)
                    cached_chunks.append((idx_c, idx_pad, idx_aniso))
            self._chunk_idx_cache[key] = cached_chunks

        # Memory-lean fast chunked path when grad is active and tables fit cache
        if torch.is_grad_enabled() and (wall_rad.requires_grad or vol_src.requires_grad) and cached_chunks is not None:
            if iso:
                emit_vox = wall_hw + ((1.0 - scene.solid) * vol_src[:, 0] * beta_cell).view(B, C, vox).permute(2, 0, 1)
                return _FastIsotropic3dSweep.apply(
                    emit_vox, t_pad, cached_chunks, (B, D, C, Z, H, W, self.max_steps, self.dir_chunk)
                )
            e_vol = ((1.0 - scene.solid).unsqueeze(1) * vol_src * beta_cell.unsqueeze(1)).view(B, D, C, vox).permute(1, 3, 0, 2).contiguous()
            return _FastAnisotropic3dSweep.apply(
                wall_hw.contiguous(), e_vol, t_pad, cached_chunks, (B, D, C, Z, H, W, self.max_steps, self.dir_chunk)
            )

        if iso:
            emit_iso = (wall_hw + ((1.0 - scene.solid) * vol_src[:, 0] * beta_cell).view(B, C, vox).permute(2, 0, 1))
            # Spread OOB pad across 4096 rows to eliminate single-address atomicAdd contention during backward
            emit_iso_pad = torch.cat([emit_iso, torch.zeros((4096, B, C), device=dev, dtype=dtype)], dim=0)

        if not can_cache:
            zs = torch.arange(Z, device=dev, dtype=torch.float32).view(1, Z, 1, 1, 1) + 0.5
            ys = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1, 1) + 0.5
            xs = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W, 1) + 0.5
            steps = (torch.arange(1, self.max_steps + 1, device=dev, dtype=torch.float32) * self.step_size).view(
                1, 1, 1, 1, self.max_steps
            )

        out_chunks: list[torch.Tensor] = []
        ones_pref = torch.ones((1, Z, H, W, 1, B, C), device=dev, dtype=dtype)
        for ci, d0 in enumerate(range(0, D, self.dir_chunk)):
            d1 = min(D, d0 + self.dir_chunk)
            dc = d1 - d0
            with torch.no_grad():
                if cached_chunks is not None:
                    idx_c, idx_pad, idx_aniso = cached_chunks[ci]
                else:
                    d_sub = self.dirs[d0:d1].to(device=dev)
                    dx, dy, dz = [d_sub[:, i].view(dc, 1, 1, 1, 1) for i in range(3)]
                    sx = torch.floor(xs - steps * dx).to(torch.long)
                    sy = torch.floor(ys - steps * dy).to(torch.long)
                    sz = torch.floor(zs - steps * dz).to(torch.long)
                    in_b = (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H) & (sz >= 0) & (sz < Z)
                    spr_off = torch.arange(in_b.numel(), device=dev, dtype=torch.long).view_as(in_b) % 4096
                    raw_lin = sz.clamp(0, Z - 1) * hw + sy.clamp(0, H - 1) * W + sx.clamp(0, W - 1)
                    idx_c = torch.where(in_b, raw_lin, spr_off + vox).reshape(-1)
                    idx_pad = torch.where(in_b, raw_lin, torch.full_like(sx, vox)).reshape(-1)
                    k_off = (torch.arange(dc, device=dev, dtype=torch.long) * vox).view(dc, 1, 1, 1, 1)
                    idx_aniso = torch.where(in_b, k_off + raw_lin, dc * vox + spr_off).reshape(-1)
                t_g = t_pad[idx_pad].view(dc, Z, H, W, self.max_steps, B, C)
                t_before = torch.cat([ones_pref.expand(dc, Z, H, W, 1, B, C), torch.cumprod(t_g[:, :, :, :, :-1], dim=4)], dim=4)

            if iso:
                e_g = emit_iso_pad[idx_c].view(dc, Z, H, W, self.max_steps, B, C)
                rad_c = (t_before * e_g).sum(dim=4).permute(4, 0, 5, 1, 2, 3)
            else:
                e_vol = ((1.0 - scene.solid).unsqueeze(1) * vol_src[:, d0:d1] * beta_cell.unsqueeze(1))
                # Vectorized per-direction gather (zero Python loop + minimal atomic collisions)
                e_dc = wall_hw.unsqueeze(0) + e_vol.view(B, dc, C, vox).permute(1, 3, 0, 2)
                e_flat = torch.cat([e_dc.reshape(dc * vox, B, C), torch.zeros((4096, B, C), device=dev, dtype=dtype)], dim=0)
                e_g = e_flat[idx_aniso].view(dc, Z, H, W, self.max_steps, B, C)
                rad_c = (t_before * e_g).sum(dim=4).permute(4, 0, 5, 1, 2, 3)
            out_chunks.append(rad_c)

        return torch.cat(out_chunks, dim=1).contiguous()

    def step_source_iteration(self, rad: torch.Tensor, scene: SceneFields3D) -> torch.Tensor:
        w_rad, v_src = self.compute_sources(rad, scene)
        return self.transport_sweep(w_rad, v_src, scene)

    def primary_emission(self, scene: SceneFields3D) -> torch.Tensor:
        zeros = torch.zeros(
            (scene.solid.shape[0], self.num_dirs, scene.channels, self.depth, self.height, self.width),
            device=scene.solid.device,
            dtype=scene.albedo.dtype,
        )
        return self.step_source_iteration(zeros, scene)

    def fluence(self, rad: torch.Tensor) -> torch.Tensor:
        return rad.mean(dim=1)


def zero_emission_scene_3d(scene: SceneFields3D) -> SceneFields3D:
    return SceneFields3D(
        solid=scene.solid,
        albedo=scene.albedo,
        wall_emission=torch.zeros_like(scene.wall_emission),
        sigma_a=scene.sigma_a,
        sigma_s=scene.sigma_s,
        vol_emission=torch.zeros_like(scene.vol_emission),
        phase_g=scene.phase_g,
    )


def compute_rel_residual_3d(
    engine: RadiativeTransport3D,
    rad: torch.Tensor,
    scene: SceneFields3D,
    q_norm: float | None = None,
) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        qn = q_norm or (float(engine.primary_emission(scene).norm().item()) + 1e-8)
        g = engine.step_source_iteration(rad, scene)
        res = g - rad
        return float(res.norm().item()) / qn, res


def solve_source_iteration_3d(
    engine: RadiativeTransport3D,
    scene: SceneFields3D,
    max_sweeps: int = 80,
    tol: float | None = 1e-5,
) -> SolveResult:
    t0 = time.perf_counter()
    B, C, Z, H, W = scene.albedo.shape
    rad = torch.zeros((B, engine.num_dirs, C, Z, H, W), device=scene.solid.device, dtype=scene.albedo.dtype)
    hist: list[float] = []
    qn: float | None = None
    sweeps = 0
    with torch.no_grad():
        for _ in range(max_sweeps):
            nxt = engine.step_source_iteration(rad, scene)
            sweeps += 1
            if qn is None:
                qn = float(nxt.norm().item()) + 1e-8
            rel = float((nxt - rad).norm().item()) / qn
            hist.append(rel)
            rad = nxt
            if tol is not None and rel < tol:
                break
    fin_rel, _ = compute_rel_residual_3d(engine, rad, scene, q_norm=qn)
    if scene.solid.device.type == "cuda":
        torch.cuda.synchronize(scene.solid.device)
    return SolveResult(rad, sweeps, fin_rel, (time.perf_counter() - t0) * 1000.0, hist)


def preset_cornell_3d(depth: int = 32, height: int = 32, width: int = 32, device: str | torch.device = "cpu") -> SceneFields3D:
    """Exact PyTorch mirror of `SceneFields3D::preset_cornell_3d`."""
    solid = torch.zeros((1, 1, depth, height, width), dtype=torch.float32)
    solid[:, :, :2, :, :] = 1.0
    solid[:, :, -2:, :, :] = 1.0
    solid[:, :, :, :2, :] = 1.0
    solid[:, :, :, -2:, :] = 1.0
    solid[:, :, :, :, :2] = 1.0
    solid[:, :, :, :, -2:] = 1.0

    albedo = torch.full((1, 3, depth, height, width), 0.78, dtype=torch.float32)
    albedo[0, :, :, :, :2] = torch.tensor([0.92, 0.22, 0.18]).view(3, 1, 1, 1)
    albedo[0, :, :, :, -2:] = torch.tensor([0.18, 0.42, 0.92]).view(3, 1, 1, 1)

    wall_emission = torch.zeros((1, 3, depth, height, width), dtype=torch.float32)
    z0, z1 = int(depth * 0.34), int(depth * 0.66)
    x0, x1 = int(width * 0.34), int(width * 0.66)
    wall_emission[0, :, z0:z1, :2, x0:x1] = torch.tensor([6.5, 5.6, 4.4]).view(3, 1, 1, 1)

    bz0, bz1 = int(depth * 0.38), int(depth * 0.62)
    by0, by1 = int(height * 0.45), int(height * 0.72)
    bx0, bx1 = int(width * 0.38), int(width * 0.62)
    solid[0, 0, bz0:bz1, by0:by1, bx0:bx1] = 1.0
    albedo[0, :, bz0:bz1, by0:by1, bx0:bx1] = 0.72

    zz, yy, xx = torch.meshgrid(
        torch.arange(depth, dtype=torch.float32),
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    rad = min(depth, height, width) * 0.32
    blob = torch.exp(-(((zz - depth * 0.5) ** 2 + (yy - height * 0.55) ** 2 + (xx - width * 0.5) ** 2) / (rad * rad)))
    st = (0.14 * (32.0 / depth)) * blob.view(1, 1, depth, height, width) * (1.0 - solid)
    sigma_s = (st * 0.88).repeat(1, 3, 1, 1, 1)
    sigma_a = (st * 0.12).repeat(1, 3, 1, 1, 1)
    vol_emission = torch.zeros_like(albedo)

    dev = torch.device(device)
    return SceneFields3D(
        solid=solid.to(dev),
        albedo=albedo.to(dev),
        wall_emission=wall_emission.to(dev),
        sigma_a=sigma_a.to(dev),
        sigma_s=sigma_s.to(dev),
        vol_emission=vol_emission.to(dev),
        phase_g=0.0,
    )


def generate_scene_3d(
    seed: int,
    depth: int = 32,
    height: int = 32,
    width: int = 32,
    channels: int = 3,
    device: str | torch.device = "cpu",
    high_albedo: bool = True,
) -> SceneFields3D:
    """Deterministic procedural 3D participating media + geometry room from `seed`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    solid = torch.zeros((1, 1, depth, height, width), dtype=torch.float32)
    solid[:, :, :2, :, :] = 1.0
    solid[:, :, -2:, :, :] = 1.0
    solid[:, :, :, :2, :] = 1.0
    solid[:, :, :, -2:, :] = 1.0
    solid[:, :, :, :, :2] = 1.0
    solid[:, :, :, :, -2:] = 1.0

    base_alb = 0.74 if high_albedo else 0.45
    albedo = base_alb + 0.17 * torch.rand((1, channels, 1, 1, 1), generator=gen).expand(1, channels, depth, height, width).clone()
    left_c = torch.tensor([0.92, 0.25, 0.20]) if channels == 3 else torch.full((channels,), 0.85)
    right_c = torch.tensor([0.20, 0.40, 0.92]) if channels == 3 else torch.full((channels,), 0.85)
    if torch.rand((1,), generator=gen).item() < 0.7:
        albedo[0, :, :, :, :2] = left_c.view(channels, 1, 1, 1)
        albedo[0, :, :, :, -2:] = right_c.view(channels, 1, 1, 1)

    wall_emission = torch.zeros((1, channels, depth, height, width), dtype=torch.float32)
    sigma_a = torch.zeros_like(wall_emission)
    sigma_s = torch.zeros_like(wall_emission)
    vol_emission = torch.zeros_like(wall_emission)

    n_obs = int(torch.randint(2, 6, (1,), generator=gen).item())
    for _ in range(n_obs):
        oz = int(torch.randint(3, max(5, depth // 3), (1,), generator=gen).item())
        oy = int(torch.randint(3, max(5, height // 3), (1,), generator=gen).item())
        ox = int(torch.randint(3, max(5, width // 3), (1,), generator=gen).item())
        pz = int(torch.randint(3, max(4, depth - oz - 3), (1,), generator=gen).item())
        py = int(torch.randint(3, max(4, height - oy - 3), (1,), generator=gen).item())
        px = int(torch.randint(3, max(4, width - ox - 3), (1,), generator=gen).item())
        solid[0, 0, pz : pz + oz, py : py + oy, px : px + ox] = 1.0
        albedo[0, :, pz : pz + oz, py : py + oy, px : px + ox] = (0.35 + 0.57 * torch.rand((channels, 1, 1, 1), generator=gen))

    zz, yy, xx = torch.meshgrid(
        torch.arange(depth, dtype=torch.float32),
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    res_scale = 32.0 / float(min(depth, height, width))
    n_clouds = int(torch.randint(1, 4, (1,), generator=gen).item())
    for _ in range(n_clouds):
        cz = float(torch.rand((1,), generator=gen).item() * (depth - 8) + 4)
        cy = float(torch.rand((1,), generator=gen).item() * (height - 8) + 4)
        cx = float(torch.rand((1,), generator=gen).item() * (width - 8) + 4)
        rad = float(torch.rand((1,), generator=gen).item() * (min(depth, height, width) * 0.25) + 4.0)
        blob = torch.exp(-(((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (rad * rad))).view(1, 1, depth, height, width)
        dens = float(torch.rand((1,), generator=gen).item() * 0.24 + 0.04) * res_scale
        scat_alb = float(torch.rand((1,), generator=gen).item() * 0.35 + 0.60)
        tint = 0.8 + 0.2 * torch.rand((1, channels, 1, 1, 1), generator=gen)
        sig_t = dens * blob * tint
        sigma_s += sig_t * scat_alb
        sigma_a += sig_t * (1.0 - scat_alb)

    n_lights = int(torch.randint(1, 4, (1,), generator=gen).item())
    for idx in range(n_lights):
        color = 0.7 + 0.6 * torch.rand((channels,), generator=gen)
        power = float(torch.rand((1,), generator=gen).item() * 5.0 + 2.0)
        if idx == 0 and torch.rand((1,), generator=gen).item() < 0.5:
            lz = int(torch.randint(max(3, depth // 6), max(4, depth // 3) + 1, (1,), generator=gen).item())
            lx = int(torch.randint(max(3, width // 6), max(4, width // 3) + 1, (1,), generator=gen).item())
            pz = int(torch.randint(3, max(4, depth - lz - 3), (1,), generator=gen).item())
            px = int(torch.randint(3, max(4, width - lx - 3), (1,), generator=gen).item())
            wall_emission[0, :, pz : pz + lz, :2, px : px + lx] = (color * power).view(channels, 1, 1, 1)
        else:
            lr = int(torch.randint(2, 4, (1,), generator=gen).item())
            pz = int(torch.randint(4, max(5, depth - 4 - lr), (1,), generator=gen).item())
            py = int(torch.randint(4, max(5, height - 4 - lr), (1,), generator=gen).item())
            px = int(torch.randint(4, max(5, width - 4 - lr), (1,), generator=gen).item())
            solid[0, 0, pz : pz + lr, py : py + lr, px : px + lr] = 0.0
            vol_emission[0, :, pz : pz + lr, py : py + lr, px : px + lr] = (color * power).view(channels, 1, 1, 1)

    phase_g = float((torch.rand((1,), generator=gen).item() - 0.3) * 0.5)
    dev = torch.device(device)
    return SceneFields3D(
        solid=solid.to(dev),
        albedo=albedo.to(dev),
        wall_emission=wall_emission.to(dev),
        sigma_a=sigma_a.to(dev),
        sigma_s=sigma_s.to(dev),
        vol_emission=vol_emission.to(dev),
        phase_g=phase_g,
    )


def generate_dense_scene_3d(
    seed: int,
    depth: int = 32,
    height: int = 32,
    width: int = 32,
    channels: int = 3,
    device: str | torch.device = "cpu",
) -> SceneFields3D:
    """Deterministic optically thick, high-albedo closed participating-media 3D room."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    solid = torch.zeros((1, 1, depth, height, width), dtype=torch.float32)
    solid[:, :, :2, :, :] = 1.0
    solid[:, :, -2:, :, :] = 1.0
    solid[:, :, :, :2, :] = 1.0
    solid[:, :, :, -2:, :] = 1.0
    solid[:, :, :, :, :2] = 1.0
    solid[:, :, :, :, -2:] = 1.0

    albedo = torch.full((1, channels, depth, height, width), 0.93, dtype=torch.float32) + 0.05 * torch.rand(
        (1, channels, 1, 1, 1), generator=gen
    )
    wall_emission = torch.zeros((1, channels, depth, height, width), dtype=torch.float32)
    vol_emission = torch.zeros_like(wall_emission)

    n_obs = int(torch.randint(2, 5, (1,), generator=gen).item())
    for _ in range(n_obs):
        oz = int(torch.randint(4, max(6, depth // 3), (1,), generator=gen).item())
        oy = int(torch.randint(4, max(6, height // 3), (1,), generator=gen).item())
        ox = int(torch.randint(4, max(6, width // 3), (1,), generator=gen).item())
        pz = int(torch.randint(3, max(4, depth - oz - 3), (1,), generator=gen).item())
        py = int(torch.randint(3, max(4, height - oy - 3), (1,), generator=gen).item())
        px = int(torch.randint(3, max(4, width - ox - 3), (1,), generator=gen).item())
        solid[0, 0, pz : pz + oz, py : py + oy, px : px + ox] = 1.0
        albedo[0, :, pz : pz + oz, py : py + oy, px : px + ox] = 0.88 + 0.09 * torch.rand((channels, 1, 1, 1), generator=gen)

    zz, yy, xx = torch.meshgrid(
        torch.arange(depth, dtype=torch.float32),
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    res_scale = 32.0 / float(min(depth, height, width))
    base_dens = float(0.16 + 0.14 * torch.rand((1,), generator=gen).item()) * res_scale
    base_om = float(0.965 + 0.025 * torch.rand((1,), generator=gen).item())
    sigma_s = torch.full((1, channels, depth, height, width), base_dens * base_om, dtype=torch.float32)
    sigma_a = torch.full((1, channels, depth, height, width), base_dens * (1.0 - base_om), dtype=torch.float32)

    for _ in range(2):
        cz = float(torch.rand((1,), generator=gen).item() * (depth - 8) + 4)
        cy = float(torch.rand((1,), generator=gen).item() * (height - 8) + 4)
        cx = float(torch.rand((1,), generator=gen).item() * (width - 8) + 4)
        rad = float(torch.rand((1,), generator=gen).item() * (min(depth, height, width) * 0.25) + 5.0)
        blob = torch.exp(-(((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (rad * rad))).view(1, 1, depth, height, width)
        dens = float(0.32 + 0.42 * torch.rand((1,), generator=gen).item()) * res_scale
        om = float(0.96 + 0.03 * torch.rand((1,), generator=gen).item())
        tint = 0.85 + 0.15 * torch.rand((1, channels, 1, 1, 1), generator=gen)
        sigma_s += dens * blob * tint * om
        sigma_a += dens * blob * tint * (1.0 - om)

    for _ in range(2):
        lr = 3
        pz = int(torch.randint(4, max(5, depth - 4 - lr), (1,), generator=gen).item())
        py = int(torch.randint(4, max(5, height - 4 - lr), (1,), generator=gen).item())
        px = int(torch.randint(4, max(5, width - 4 - lr), (1,), generator=gen).item())
        solid[0, 0, pz : pz + lr, py : py + lr, px : px + lr] = 0.0
        vol_emission[0, :, pz : pz + lr, py : py + lr, px : px + lr] = 2.0 + 3.0 * torch.rand((channels, 1, 1, 1), generator=gen)

    phase_g = float(0.10 + 0.45 * torch.rand((1,), generator=gen).item())
    dev = torch.device(device)
    return SceneFields3D(
        solid=solid.to(dev),
        albedo=(albedo * solid).to(dev),
        wall_emission=(wall_emission * solid).to(dev),
        sigma_a=(sigma_a * (1.0 - solid)).to(dev),
        sigma_s=(sigma_s * (1.0 - solid)).to(dev),
        vol_emission=(vol_emission * (1.0 - solid)).to(dev),
        phase_g=phase_g,
    )
