"""Fused CUDA ray-marching + exact adjoint kernel for 2D Radiative Transfer + Surface GI."""

from __future__ import annotations

import glob
import math
import os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

from nlo.physics.transport import RadiativeTransport2D, SceneFields


_CUDA_EXT = None


def _ensure_msvc_in_path() -> None:
    if os.name != "nt":
        return
    import shutil
    if shutil.which("cl") is None:
        patterns = [
            "C:/Program Files/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/bin/Hostx64/x64",
            "C:/Program Files (x86)/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/bin/Hostx64/x64",
        ]
        for pat in patterns:
            hits = sorted(glob.glob(pat))
            if hits:
                os.environ["PATH"] = hits[-1] + os.pathsep + os.environ.get("PATH", "")
                break
    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{maj}.{min_}"


def _get_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is not None:
        return _CUDA_EXT

    _ensure_msvc_in_path()
    cpp_src = """
torch::Tensor ray_sweep_forward_cuda(
    torch::Tensor solid,
    torch::Tensor trans,
    torch::Tensor wall_emit,
    torch::Tensor vol_emit,
    torch::Tensor dirs,
    double step_size,
    int max_steps
);
std::vector<torch::Tensor> ray_sweep_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor solid,
    torch::Tensor trans,
    torch::Tensor dirs,
    double step_size,
    int max_steps,
    int D_src
);
"""

    cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>
#include <vector>

#define MAX_C 4

__global__ void ray_sweep_fwd_kernel(
    const float* __restrict__ solid,      // (B, H, W)
    const float* __restrict__ trans,      // (B, C, H, W)
    const float* __restrict__ wall_emit,  // (B, C, H, W)
    const float* __restrict__ vol_emit,   // (B, D_src, C, H, W)
    const float* __restrict__ dirs,       // (D, 2)
    float* __restrict__ out,              // (B, D, C, H, W)
    int B, int D, int D_src, int C, int H, int W,
    float step_size, int max_steps
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int bd = blockIdx.z;
    if (x >= W || y >= H || bd >= B * D) return;

    int b = bd / D;
    int d = bd % D;
    int HW = H * W;
    int d_src = (D_src == 1) ? 0 : d;

    float dx = dirs[d * 2 + 0];
    float dy = dirs[d * 2 + 1];
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;

    float T[MAX_C];
    float acc[MAX_C];
    for (int c = 0; c < C; ++c) {
        T[c] = 1.0f;
        acc[c] = 0.0f;
    }

    const float* solid_b = solid + b * HW;
    const float* trans_b = trans + b * C * HW;
    const float* wall_b = wall_emit + b * C * HW;
    const float* vol_bd = vol_emit + (b * D_src + d_src) * C * HW;

    for (int m = 1; m <= max_steps; ++m) {
        float dist = (float)m * step_size;
        int sx = (int)floorf(fx - dist * dx);
        int sy = (int)floorf(fy - dist * dy);
        if (sx < 0 || sx >= W || sy < 0 || sy >= H) break;

        int p = sy * W + sx;
        if (solid_b[p] > 0.5f) {
            for (int c = 0; c < C; ++c) {
                acc[c] += T[c] * wall_b[c * HW + p];
            }
            break;
        } else {
            float tmax = 0.0f;
            for (int c = 0; c < C; ++c) {
                acc[c] += T[c] * vol_bd[c * HW + p];
                T[c] *= trans_b[c * HW + p];
                if (T[c] > tmax) tmax = T[c];
            }
            if (tmax < 1e-7f) break;
        }
    }

    float* out_bd = out + bd * C * HW;
    int p_out = y * W + x;
    for (int c = 0; c < C; ++c) {
        out_bd[c * HW + p_out] = acc[c];
    }
}

__global__ void ray_sweep_bwd_kernel(
    const float* __restrict__ grad_out,   // (B, D, C, H, W)
    const float* __restrict__ solid,      // (B, H, W)
    const float* __restrict__ trans,      // (B, C, H, W)
    const float* __restrict__ dirs,       // (D, 2)
    float* __restrict__ g_wall,           // (B, C, H, W)
    float* __restrict__ g_vol,            // (B, D_src, C, H, W)
    int B, int D, int D_src, int C, int H, int W,
    float step_size, int max_steps
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int bd = blockIdx.z;
    if (x >= W || y >= H || bd >= B * D) return;

    int b = bd / D;
    int d = bd % D;
    int HW = H * W;
    int d_src = (D_src == 1) ? 0 : d;

    float dx = dirs[d * 2 + 0];
    float dy = dirs[d * 2 + 1];
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;

    int p_in = y * W + x;
    const float* go_bd = grad_out + bd * C * HW;
    float go[MAX_C];
    float T[MAX_C];
    float gmax = 0.0f;
    for (int c = 0; c < C; ++c) {
        go[c] = go_bd[c * HW + p_in];
        T[c] = 1.0f;
        float a = fabsf(go[c]);
        if (a > gmax) gmax = a;
    }
    if (gmax == 0.0f) return;

    const float* solid_b = solid + b * HW;
    const float* trans_b = trans + b * C * HW;
    float* gwall_b = g_wall + b * C * HW;
    float* gvol_bd = g_vol + (b * D_src + d_src) * C * HW;

    for (int m = 1; m <= max_steps; ++m) {
        float dist = (float)m * step_size;
        int sx = (int)floorf(fx - dist * dx);
        int sy = (int)floorf(fy - dist * dy);
        if (sx < 0 || sx >= W || sy < 0 || sy >= H) break;

        int p = sy * W + sx;
        if (solid_b[p] > 0.5f) {
            for (int c = 0; c < C; ++c) {
                atomicAdd(gwall_b + c * HW + p, T[c] * go[c]);
            }
            break;
        } else {
            float tmax = 0.0f;
            for (int c = 0; c < C; ++c) {
                atomicAdd(gvol_bd + c * HW + p, T[c] * go[c]);
                T[c] *= trans_b[c * HW + p];
                if (T[c] > tmax) tmax = T[c];
            }
            if (tmax < 1e-7f) break;
        }
    }
}

torch::Tensor ray_sweep_forward_cuda(
    torch::Tensor solid,
    torch::Tensor trans,
    torch::Tensor wall_emit,
    torch::Tensor vol_emit,
    torch::Tensor dirs,
    double step_size,
    int max_steps
) {
    int B = solid.size(0);
    int H = solid.size(2);
    int W = solid.size(3);
    int C = trans.size(1);
    int D = dirs.size(0);
    int D_src = vol_emit.size(1);
    TORCH_CHECK(C <= MAX_C, "C must be <= 4");

    auto out = torch::empty({B, D, C, H, W}, wall_emit.options());
    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16, B * D);
    ray_sweep_fwd_kernel<<<grid, block>>>(
        solid.contiguous().data_ptr<float>(),
        trans.contiguous().data_ptr<float>(),
        wall_emit.contiguous().data_ptr<float>(),
        vol_emit.contiguous().data_ptr<float>(),
        dirs.contiguous().data_ptr<float>(),
        out.data_ptr<float>(),
        B, D, D_src, C, H, W,
        (float)step_size, max_steps
    );
    return out;
}

std::vector<torch::Tensor> ray_sweep_backward_cuda(
    torch::Tensor grad_out,
    torch::Tensor solid,
    torch::Tensor trans,
    torch::Tensor dirs,
    double step_size,
    int max_steps,
    int D_src
) {
    int B = solid.size(0);
    int H = solid.size(2);
    int W = solid.size(3);
    int C = trans.size(1);
    int D = dirs.size(0);

    auto g_wall = torch::zeros({B, C, H, W}, grad_out.options());
    auto g_vol = torch::zeros({B, D_src, C, H, W}, grad_out.options());
    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16, B * D);
    ray_sweep_bwd_kernel<<<grid, block>>>(
        grad_out.contiguous().data_ptr<float>(),
        solid.contiguous().data_ptr<float>(),
        trans.contiguous().data_ptr<float>(),
        dirs.contiguous().data_ptr<float>(),
        g_wall.data_ptr<float>(),
        g_vol.data_ptr<float>(),
        B, D, D_src, C, H, W,
        (float)step_size, max_steps
    );
    return {g_wall, g_vol};
}
"""
    _CUDA_EXT = load_inline(
        name="nlo_ray_sweep_cuda_v1",
        cpp_sources=cpp_src,
        cuda_sources=cuda_src,
        functions=["ray_sweep_forward_cuda", "ray_sweep_backward_cuda"],
        extra_cflags=["/Zc:preprocessor"] if os.name == "nt" else [],
        extra_cuda_cflags=["-Xcompiler", "/Zc:preprocessor"] if os.name == "nt" else [],
        verbose=False,
    )
    return _CUDA_EXT


class _CudaRaySweepFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        wall_emit: torch.Tensor,
        vol_emit: torch.Tensor,
        solid: torch.Tensor,
        trans: torch.Tensor,
        dirs: torch.Tensor,
        step_size: float,
        max_steps: int,
    ) -> torch.Tensor:
        ext = _get_cuda_ext()
        out = ext.ray_sweep_forward_cuda(
            solid.contiguous(),
            trans.contiguous(),
            wall_emit.contiguous(),
            vol_emit.contiguous(),
            dirs.contiguous(),
            step_size,
            max_steps,
        )
        ctx.save_for_backward(solid, trans, dirs)
        ctx.step_size = step_size
        ctx.max_steps = max_steps
        ctx.d_src = vol_emit.size(1)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        solid, trans, dirs = ctx.saved_tensors
        ext = _get_cuda_ext()
        g_wall, g_vol = ext.ray_sweep_backward_cuda(
            grad_out.contiguous(),
            solid.contiguous(),
            trans.contiguous(),
            dirs.contiguous(),
            ctx.step_size,
            ctx.max_steps,
            ctx.d_src,
        )
        return g_wall, g_vol, None, None, None, None, None


class CudaRadiativeTransport2D(nn.Module):
    """Hardware-accelerated fused CUDA 2D Discrete-Ordinates transport engine.

    API-compatible drop-in replacement for RadiativeTransport2D with O(H*W) memory
    footprint (no precomputed ray index tables), supporting 128x128+ grids and D=32/64.
    """

    def __init__(
        self,
        height: int = 64,
        width: int = 64,
        num_dirs: int = 16,
        step_size: float = 1.0,
        max_steps: int | None = None,
    ) -> None:
        super().__init__()
        if step_size < 0.75:
            raise ValueError("step_size must be >= 0.75 so m=1 exits the starting cell")
        self.height = height
        self.width = width
        self.num_dirs = num_dirs
        self.step_size = float(step_size)
        self.max_steps = max_steps or int(math.ceil(math.hypot(height, width) / self.step_size)) + 1

        angles = torch.arange(num_dirs, dtype=torch.float32) * (2.0 * math.pi / num_dirs)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        self.register_buffer("angles", angles)
        self.register_buffer("dirs", torch.stack([cos_a, sin_a], dim=-1))
        self.register_buffer("weights", torch.full((num_dirs,), 1.0 / num_dirs))

        # Only compute step1_idx (D, H, W) — tiny ~64K ints instead of 6M!
        ys = torch.arange(height, dtype=torch.float32).view(1, height, 1) + 0.5
        xs = torch.arange(width, dtype=torch.float32).view(1, 1, width) + 0.5
        dx = cos_a.view(num_dirs, 1, 1)
        dy = sin_a.view(num_dirs, 1, 1)
        sx = torch.floor(xs - self.step_size * dx).to(torch.long)
        sy = torch.floor(ys - self.step_size * dy).to(torch.long)
        ok = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
        step1 = torch.where(ok, sy.clamp(0, height - 1) * width + sx.clamp(0, width - 1), torch.full_like(sx, height * width))
        self.register_buffer("step1_idx", step1)
        # Pre-trigger CUDA extension load when moved to CUDA
        self._phase_cache: dict[tuple[float, str, torch.dtype], torch.Tensor] = {}

    def set_angle_offset(self, theta_offset: float) -> None:
        """Rotate discrete-ordinates quadrature by `theta_offset` radians (e.g. for temporal spoke AA)."""
        dev = self.angles.device
        angles = torch.arange(self.num_dirs, dtype=torch.float32, device=dev) * (2.0 * math.pi / self.num_dirs) + float(theta_offset)
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)
        self.angles.copy_(angles)
        self.dirs.copy_(torch.stack([cos_a, sin_a], dim=-1))
        ys = torch.arange(self.height, dtype=torch.float32, device=dev).view(1, self.height, 1) + 0.5
        xs = torch.arange(self.width, dtype=torch.float32, device=dev).view(1, 1, self.width) + 0.5
        sx = torch.floor(xs - self.step_size * cos_a.view(self.num_dirs, 1, 1)).to(torch.long)
        sy = torch.floor(ys - self.step_size * sin_a.view(self.num_dirs, 1, 1)).to(torch.long)
        ok = (sx >= 0) & (sx < self.width) & (sy >= 0) & (sy < self.height)
        step1 = torch.where(
            ok,
            sy.clamp(0, self.height - 1) * self.width + sx.clamp(0, self.width - 1),
            torch.full_like(sx, self.height * self.width),
        )
        self.step1_idx.copy_(step1)
        self._phase_cache.clear()

    def phase_matrix(self, g: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (round(float(g), 6), str(device), dtype)
        if key in self._phase_cache:
            return self._phase_cache[key]
        if abs(g) < 1e-6:
            p = torch.ones((self.num_dirs, self.num_dirs), device=device, dtype=dtype)
        else:
            diff = self.angles.view(-1, 1) - self.angles.view(1, -1)
            g2 = g * g
            p = (1.0 - g2) / (1.0 + g2 - 2.0 * g * torch.cos(diff)).clamp(min=1e-6)
            p = (p / (p.mean(dim=-1, keepdim=True) + 1e-12)).to(device=device, dtype=dtype)
        self._phase_cache[key] = p
        return p

    def _exposed_mask(self, solid: torch.Tensor) -> torch.Tensor:
        B, _, H, W = solid.shape
        pad_solid = torch.cat(
            [solid.view(B, 1, H * W), torch.zeros((B, 1, 1), device=solid.device, dtype=solid.dtype)],
            dim=-1,
        )
        return (1.0 - pad_solid[:, 0, self.step1_idx]).unsqueeze(2)

    def compute_sources(self, rad: torch.Tensor, scene: SceneFields) -> tuple[torch.Tensor, torch.Tensor]:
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

    def transport_sweep(self, wall_radiosity: torch.Tensor, vol_source: torch.Tensor, scene: SceneFields) -> torch.Tensor:
        with torch.no_grad():
            sigma_t = (scene.sigma_a + scene.sigma_s) * (1.0 - scene.solid)
            trans_cell, beta_cell = RadiativeTransport2D._exp_integrator(sigma_t, self.step_size)
            trans_cell = trans_cell * (1.0 - scene.solid)

        wall_emit = scene.solid * wall_radiosity
        vol_scale = (1.0 - scene.solid) * beta_cell
        if abs(scene.phase_g) < 1e-6 and vol_source.shape[1] > 1:
            # Isotropic shortcut: vol_source is identical across directions -> pass D_src=1
            vol_emit = (vol_source[:, :1] * vol_scale.unsqueeze(1))
        else:
            vol_emit = vol_source * vol_scale.unsqueeze(1)

        return _CudaRaySweepFn.apply(
            wall_emit,
            vol_emit,
            scene.solid,
            trans_cell,
            self.dirs,
            self.step_size,
            self.max_steps,
        )

    def step_source_iteration(self, rad: torch.Tensor, scene: SceneFields) -> torch.Tensor:
        wall_rad, vol_src = self.compute_sources(rad, scene)
        return self.transport_sweep(wall_rad, vol_src, scene)

    def residual(self, rad: torch.Tensor, scene: SceneFields) -> torch.Tensor:
        return self.step_source_iteration(rad, scene) - rad

    def primary_emission(self, scene: SceneFields) -> torch.Tensor:
        zeros = torch.zeros(
            (scene.solid.shape[0], self.num_dirs, scene.vol_emission.shape[1], self.height, self.width),
            device=scene.solid.device,
            dtype=scene.vol_emission.dtype,
        )
        return self.step_source_iteration(zeros, scene)

    @staticmethod
    def fluence(rad: torch.Tensor) -> torch.Tensor:
        return rad.mean(dim=1)
