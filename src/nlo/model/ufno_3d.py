"""3D Spherical-Harmonic U-FNO preconditioner (`Neural3DPreconditioner`), FGMRES solver, & `.nlom3` IO."""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlo.physics.solvers import SolveResult
from nlo.physics.transport_3d import (
    RadiativeTransport3D,
    SceneFields3D,
    compute_rel_residual_3d,
    zero_emission_scene_3d,
)


NUM_SH_BASIS = 9
NLOM3_MAGIC = b"NLOM3\x00\x00\x00"


def _odd_act(x: torch.Tensor) -> torch.Tensor:
    return 0.3 * x + 0.7 * torch.tanh(x)


def sh_basis_3d(dirs: torch.Tensor) -> torch.Tensor:
    """Return (9, D) real 3D spherical harmonics matching Rust `nlom3::sh_basis_3d`."""
    x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
    return torch.stack(
        [
            torch.ones_like(x),
            1.7320508 * x,
            1.7320508 * y,
            1.7320508 * z,
            3.8729835 * x * y,
            3.8729835 * y * z,
            3.8729835 * x * z,
            1.9364917 * (x * x - y * y),
            1.118034 * (3.0 * z * z - 1.0),
        ],
        dim=0,
    )


class SpectralConv3d(nn.Module):
    """Linear zero-bias 3D Fourier Neural Operator bottleneck (`fno_w: (4, m, m, m, w2, w2, 2)`)."""

    def __init__(self, in_channels: int, out_channels: int, modes: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / math.sqrt(max(1, in_channels * out_channels))
        self.weights = nn.Parameter(
            scale * torch.randn(4, modes, modes, modes, in_channels, out_channels, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, Z, H, W = x.shape
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1), norm="ortho")
        m1 = max(1, min(self.modes, Z // 2))
        m2 = max(1, min(self.modes, H // 2))
        m3 = max(1, min(self.modes, W // 2 + 1))

        w_c = torch.view_as_complex(self.weights[:, :m1, :m2, :m3].contiguous()).to(dtype=x_ft.dtype)
        # 4 z/y octant mode blocks matching Rust (`blk = y_blk * 2 + z_blk`)
        x_modes = torch.stack(
            [
                x_ft[:, :, :m1, :m2, :m3].permute(2, 3, 4, 0, 1),
                x_ft[:, :, -m1:, :m2, :m3].permute(2, 3, 4, 0, 1),
                x_ft[:, :, :m1, -m2:, :m3].permute(2, 3, 4, 0, 1),
                x_ft[:, :, -m1:, -m2:, :m3].permute(2, 3, 4, 0, 1),
            ],
            dim=0,
        )
        y_modes = torch.matmul(x_modes, w_c).permute(0, 4, 5, 1, 2, 3)

        out_ft = torch.zeros((B, self.out_channels, Z, H, W // 2 + 1), device=x.device, dtype=x_ft.dtype)
        out_ft[:, :, :m1, :m2, :m3] = y_modes[0]
        out_ft[:, :, -m1:, :m2, :m3] = y_modes[1]
        out_ft[:, :, :m1, -m2:, :m3] = y_modes[2]
        out_ft[:, :, -m1:, -m2:, :m3] = y_modes[3]
        return torch.fft.irfftn(out_ft, s=(Z, H, W), dim=(-3, -2, -1), norm="ortho")


@dataclass
class UFNO3dOpticalCache:
    hemi_norm_w: torch.Tensor   # (BC, D, Z, Y, X)
    sig_s_open: torch.Tensor    # (BC, 1, Z, Y, X)
    phase_g: float
    basis_in_w: torch.Tensor    # (9, D, 1, 1, 1)
    basis_out_w: torch.Tensor   # (D, 9, 1, 1, 1)
    g0: torch.Tensor            # (BC, w0, Z, Y, X)
    g1: torch.Tensor            # (BC, w1, Z/2, Y/2, X/2)
    g2: torch.Tensor            # (BC, w2, Z/4, Y/4, X/4)
    g_dir: torch.Tensor         # (BC, 1, Z, Y, X)
    opt_pool: torch.Tensor      # (BC, w2)


class Neural3DPreconditioner(nn.Module):
    """Exact PyTorch twin of Rust `Ufno3dWeights` / `ufno3d_forward_cpu` / CUDA kernels."""

    def __init__(self, base_width: int = 8, modes: int = 3) -> None:
        super().__init__()
        self.base_width = base_width
        self.modes = modes
        w0 = base_width
        w1 = base_width + 4
        w2 = base_width + 8
        self.widths = (w0, w1, w2)

        self.opt_e0 = nn.Conv3d(4, w0, kernel_size=3, padding=1)
        self.opt_e1 = nn.Conv3d(w0, w1, kernel_size=3, padding=1)
        self.opt_e2 = nn.Conv3d(w1, w2, kernel_size=3, padding=1)
        self.opt_gdir = nn.Conv3d(w0, 1, kernel_size=1)

        # 14 channels: 9 SH + wb + vb_iso + phase_g*(vb_x, vb_y, vb_z)
        self.e0 = nn.Conv3d(NUM_SH_BASIS + 5, w0, kernel_size=3, padding=1, bias=False)
        self.e1 = nn.Conv3d(w0, w1, kernel_size=3, padding=1, bias=False)
        self.e2 = nn.Conv3d(w1, w2, kernel_size=3, padding=1, bias=False)

        self.fno_e2 = SpectralConv3d(w2, w2, modes=modes)
        self.w_e2 = nn.Conv3d(w2, w2, kernel_size=1, bias=False)

        self.d1 = nn.Conv3d(w2 + w1, w1, kernel_size=3, padding=1, bias=False)
        self.d0 = nn.Conv3d(w1 + w0, w0, kernel_size=3, padding=1, bias=False)
        self.harm_out = nn.Conv3d(w0, NUM_SH_BASIS, kernel_size=1, bias=False)

        self.sc = nn.Sequential(nn.Linear(w2 + w0, 16), nn.SiLU(), nn.Linear(16, 1))
        with torch.no_grad():
            self.opt_gdir.weight.mul_(0.1)
            self.opt_gdir.bias.zero_()
            self.sc[2].bias.fill_(-1.5)

    def encode_optics(self, opt4_bc: torch.Tensor):
        o0 = F.silu(self.opt_e0(opt4_bc))
        o1 = F.silu(self.opt_e1(F.avg_pool3d(o0, 2)))
        o2 = F.silu(self.opt_e2(F.avg_pool3d(o1, 2)))
        g0 = 2.0 * torch.sigmoid(o0)
        g1 = 2.0 * torch.sigmoid(o1)
        g2 = 2.0 * torch.sigmoid(o2)
        g_dir = 0.5 * torch.tanh(self.opt_gdir(o0))
        opt_pool = o2.mean(dim=(2, 3, 4))
        return g0, g1, g2, g_dir, opt_pool

    def forward(self, v: torch.Tensor, cache: UFNO3dOpticalCache) -> torch.Tensor:
        B, D, C, Z, H, W = v.shape
        BC = B * C
        v_bc = v.permute(0, 2, 1, 3, 4, 5).reshape(BC, D, Z, H, W)

        rms = torch.sqrt((v_bc * v_bc).mean(dim=(1, 2, 3, 4), keepdim=True))
        nonzero = (rms > 1e-12).to(dtype=v_bc.dtype)
        v_n = (v_bc / rms.clamp(min=1e-12)) * nonzero

        harm = F.conv3d(v_n, cache.basis_in_w)
        wb = (v_n * cache.hemi_norm_w).sum(dim=1, keepdim=True)
        vb_iso = harm[:, 0:1] * cache.sig_s_open
        vb_x = cache.phase_g * harm[:, 1:2] * cache.sig_s_open
        vb_y = cache.phase_g * harm[:, 2:3] * cache.sig_s_open
        vb_z = cache.phase_g * harm[:, 3:4] * cache.sig_s_open
        x_in = torch.cat([harm, wb, vb_iso, vb_x, vb_y, vb_z], dim=1)

        e0 = _odd_act(self.e0(x_in) * cache.g0)
        e1 = _odd_act(self.e1(F.avg_pool3d(e0, 2)) * cache.g1)
        e2 = _odd_act(self.e2(F.avg_pool3d(e1, 2)) * cache.g2)

        b2 = _odd_act(self.fno_e2(e2) + self.w_e2(e2))

        u1 = F.interpolate(b2, size=e1.shape[-3:], mode="trilinear", align_corners=False)
        d1 = _odd_act(self.d1(torch.cat([u1, e1], dim=1)))

        u0 = F.interpolate(d1, size=e0.shape[-3:], mode="trilinear", align_corners=False)
        u = _odd_act(self.d0(torch.cat([u0, e0], dim=1)))

        out_harm = self.harm_out(u)
        out_dir = F.conv3d(out_harm, cache.basis_out_w) + cache.g_dir * v_n

        u_energy = (u * u).mean(dim=(2, 3, 4))
        scale_in = torch.cat([cache.opt_pool, u_energy], dim=1)
        scale_mult = torch.exp(2.0 * torch.tanh(0.5 * self.sc(scale_in))).view(BC, 1, 1, 1, 1)

        delta_bc = out_dir * scale_mult * rms * nonzero
        return delta_bc.view(B, C, D, Z, H, W).permute(0, 2, 1, 3, 4, 5).contiguous()


def prepare_ufno3d_cache(
    engine: RadiativeTransport3D,
    scene: SceneFields3D,
    model: Neural3DPreconditioner,
    no_grad: bool = True,
) -> UFNO3dOpticalCache:
    B, C, Z, H, W = scene.albedo.shape
    D = engine.num_dirs
    BC = B * C
    dtype = scene.albedo.dtype

    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        solid_bc = scene.solid.expand(B, C, Z, H, W).reshape(BC, 1, Z, H, W)
        alb_bc = (scene.albedo * scene.solid).reshape(BC, 1, Z, H, W)
        sig_s = (scene.sigma_s * (1.0 - scene.solid)).reshape(BC, 1, Z, H, W)
        sig_a = (scene.sigma_a * (1.0 - scene.solid)).reshape(BC, 1, Z, H, W)
        sig_t = sig_s + sig_a
        opt_dens = 1.0 - torch.exp(-sig_t)
        scat_alb = (sig_s / (sig_t + 1e-4)) * (1.0 - solid_bc)
        opt4_bc = torch.cat([solid_bc, alb_bc, opt_dens, scat_alb], dim=1)

        exposed = engine._exposed_mask(scene.solid)
        w = engine.weights.view(1, D, 1, 1, 1, 1).to(device=scene.solid.device, dtype=dtype)
        we = w * exposed
        hn = we.sum(dim=1).clamp(min=1e-6)
        we_norm = (we / hn.unsqueeze(1)).expand(B, D, C, Z, H, W).permute(0, 2, 1, 3, 4, 5).reshape(BC, D, Z, H, W)
        hemi_norm_w = we_norm * alb_bc

        basis = sh_basis_3d(engine.dirs.to(device=scene.solid.device, dtype=dtype))
        basis_in_w = (basis / D).view(NUM_SH_BASIS, D, 1, 1, 1)
        basis_out_w = basis.t().contiguous().view(D, NUM_SH_BASIS, 1, 1, 1)
        g0, g1, g2, g_dir, opt_pool = model.encode_optics(opt4_bc)

    return UFNO3dOpticalCache(
        hemi_norm_w=hemi_norm_w,
        sig_s_open=sig_s,
        phase_g=float(scene.phase_g),
        basis_in_w=basis_in_w,
        basis_out_w=basis_out_w,
        g0=g0,
        g1=g1,
        g2=g2,
        g_dir=g_dir,
        opt_pool=opt_pool,
    )


def solve_fgmres_3d(
    engine: RadiativeTransport3D,
    scene: SceneFields3D,
    model: Neural3DPreconditioner | None = None,
    max_sweeps: int = 60,
    tol: float | None = 1e-3,
    restart: int = 24,
    precond_steps: int | None = None,
    blind: bool = False,
) -> SolveResult:
    dev = scene.solid.device
    dtype = scene.albedo.dtype
    zero_scene = zero_emission_scene_3d(scene)
    shape = (1, engine.num_dirs, scene.channels, engine.depth, engine.height, engine.width)
    N = int(math.prod(shape))

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    _sync()
    t0 = time.perf_counter()
    cache = prepare_ufno3d_cache(engine, scene, model, no_grad=True) if model is not None else None

    b = engine.primary_emission(scene)
    sweeps = 1
    qn = float(b.norm().item()) + 1e-8
    if max_sweeps <= 1:
        _sync()
        rel0, _ = compute_rel_residual_3d(engine, b, scene, q_norm=qn)
        return SolveResult(b, sweeps, rel0, (time.perf_counter() - t0) * 1000.0, [rel0])

    x_flat = torch.zeros(N, device=dev, dtype=dtype)
    b_flat = b.reshape(N)
    r_flat = b_flat.clone()
    history: list[float] = []
    V_flat = torch.empty((restart + 1, N), device=dev, dtype=dtype)
    Z_flat = torch.empty((restart, N), device=dev, dtype=dtype)
    p_calls = 0
    max_p = precond_steps if precond_steps is not None else 10**9

    with torch.no_grad():
        while sweeps < max_sweeps:
            beta = float(r_flat.norm().item())
            if beta / qn < (tol or 0.0):
                break
            V_flat[0].copy_(r_flat / (beta + 1e-30))
            R = [[0.0] * restart for _ in range(restart)]
            cs, sn = [0.0] * restart, [0.0] * restart
            g = [0.0] * (restart + 1)
            g[0] = beta
            m_done = 0
            converged = False

            for j in range(restart):
                if sweeps >= max_sweeps:
                    break
                v_j = V_flat[j].view(shape)
                if model is not None and p_calls < max_p:
                    v_in = torch.zeros_like(v_j) if blind else v_j
                    z_j = v_j + model(v_in, cache)
                    p_calls += 1
                else:
                    z_j = v_j
                Z_flat[j].copy_(z_j.reshape(N))

                w = z_j - engine.step_source_iteration(z_j, zero_scene)
                sweeps += 1
                w_flat = w.reshape(N)
                w_pre = float(w_flat.norm().item())
                h_col = torch.mv(V_flat[: j + 1], w_flat)
                w_flat = w_flat - torch.mv(V_flat[: j + 1].t(), h_col)
                h_next = float(w_flat.norm().item())
                if h_next < 0.7 * w_pre and h_next > 1e-30:
                    h_corr = torch.mv(V_flat[: j + 1], w_flat)
                    w_flat = w_flat - torch.mv(V_flat[: j + 1].t(), h_corr)
                    h_col = h_col + h_corr
                    h_next = float(w_flat.norm().item())
                if h_next > 1e-12:
                    V_flat[j + 1].copy_(w_flat / h_next)

                col = h_col.tolist() + [h_next]
                for i in range(j):
                    tmp = cs[i] * col[i] + sn[i] * col[i + 1]
                    col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1]
                    col[i] = tmp
                denom = math.hypot(col[j], col[j + 1])
                cs_j, sn_j = (1.0, 0.0) if denom < 1e-30 else (col[j] / denom, col[j + 1] / denom)
                cs[j], sn[j] = cs_j, sn_j
                col[j] = cs_j * col[j] + sn_j * col[j + 1]
                for i in range(j + 1):
                    R[i][j] = col[i]
                g[j + 1] = -sn_j * g[j]
                g[j] *= cs_j
                m_done = j + 1
                res_est = abs(g[j + 1]) / qn
                history.append(res_est)
                if (tol is not None and res_est < tol) or h_next <= 1e-12:
                    converged = True
                    break

            if m_done == 0:
                break
            y_list = [0.0] * m_done
            for i in range(m_done - 1, -1, -1):
                s = g[i] - sum(R[i][k] * y_list[k] for k in range(i + 1, m_done))
                d_val = R[i][i]
                y_list[i] = s / (d_val if abs(d_val) > 1e-30 else 1e-30)
            y_t = torch.tensor(y_list, device=dev, dtype=dtype)
            x_flat = x_flat + torch.mv(Z_flat[:m_done].t(), y_t)
            if converged or sweeps >= max_sweeps:
                break
            x_view = x_flat.view(shape)
            r_flat = b_flat - (x_view - engine.step_source_iteration(x_view, zero_scene)).reshape(N)
            sweeps += 1

    rad_out = x_flat.view(shape).clamp(min=0.0)
    _sync()
    fin_rel, _ = compute_rel_residual_3d(engine, rad_out, scene, q_norm=qn)
    return SolveResult(rad_out, sweeps, fin_rel, (time.perf_counter() - t0) * 1000.0, history)


def _ordered_3d_tensors(model: Neural3DPreconditioner) -> list[torch.Tensor]:
    return [
        model.opt_e0.weight,
        model.opt_e0.bias,
        model.opt_e1.weight,
        model.opt_e1.bias,
        model.opt_e2.weight,
        model.opt_e2.bias,
        model.opt_gdir.weight,
        model.opt_gdir.bias,
        model.e0.weight,
        model.e1.weight,
        model.e2.weight,
        model.fno_e2.weights,
        model.w_e2.weight,
        model.d1.weight,
        model.d0.weight,
        model.harm_out.weight,
        model.sc[0].weight,
        model.sc[0].bias,
        model.sc[2].weight,
        model.sc[2].bias,
    ]


def export_nlom3_weights(model: Neural3DPreconditioner, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<8sII", NLOM3_MAGIC, int(model.base_width), int(model.modes))
    arrays = [t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().ravel() for t in _ordered_3d_tensors(model)]
    payload = np.concatenate(arrays).astype("<f4", copy=False).tobytes()
    out.write_bytes(header + payload)
    return out


def load_nlom3_weights(path: str | Path) -> Neural3DPreconditioner:
    raw = Path(path).read_bytes()
    if len(raw) < 16:
        raise ValueError("Truncated .nlom3 header")
    magic, base_width, modes = struct.unpack("<8sII", raw[:16])
    if magic != NLOM3_MAGIC:
        raise ValueError(f"Invalid .nlom3 magic {magic!r}")
    model = Neural3DPreconditioner(base_width=base_width, modes=modes)
    flat = np.frombuffer(raw[16:], dtype="<f4")
    expected = sum(p.numel() for p in _ordered_3d_tensors(model))
    if flat.size != expected:
        raise ValueError(f"Parameter count mismatch: got {flat.size}, expected {expected}")
    offset = 0
    with torch.no_grad():
        for t in _ordered_3d_tensors(model):
            n = t.numel()
            t.copy_(torch.from_numpy(flat[offset : offset + n].copy()).view_as(t))
            offset += n
    return model
