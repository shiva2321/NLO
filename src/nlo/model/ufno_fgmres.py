"""Resolution-invariant 15-harmonic U-FNO light preconditioner and Flexible GMRES (FGMRES) solver."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from nlo.physics.solvers import SolveResult, _zero_emission_scene, compute_rel_residual
from nlo.physics.transport import RadiativeTransport2D, SceneFields


NUM_HARMONICS = 15  # 1 + 2*7 continuous angular modes (m=0..7) invariant across D>=16


def _odd_act(x: torch.Tensor) -> torch.Tensor:
    """Strictly odd unbounded activation: f(-x) = -f(x), min f'(x) >= 0.3."""
    return 0.3 * x + 0.7 * torch.tanh(x)


def _harmonic_basis(
    num_dirs: int,
    angles: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return (15, num_dirs) continuous angular harmonic basis [1, cos(a), sin(a), ..., sin(7a)]."""
    a = angles.to(device=device, dtype=dtype)
    cols = [torch.ones(num_dirs, device=device, dtype=dtype)]
    for m in range(1, 8):
        cols.append(torch.cos(m * a))
        cols.append(torch.sin(m * a))
    return torch.stack(cols, dim=0)


class SpectralConv2d(nn.Module):
    """Linear zero-bias 2D Fourier Neural Operator layer preserving oddness and resolution invariance."""

    def __init__(self, in_channels: int, out_channels: int, modes1: int = 5, modes2: int = 5) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2

        scale = 1.0 / math.sqrt(max(1, in_channels * out_channels))
        self.weights = nn.Parameter(
            scale * torch.randn(2, modes1, modes2, in_channels, out_channels, 2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        m1 = max(1, min(self.modes1, H // 2))
        m2 = max(1, min(self.modes2, W // 2 + 1))

        w_c = torch.view_as_complex(self.weights[:, :m1, :m2].contiguous()).to(dtype=x_ft.dtype)
        x_modes = torch.stack(
            [
                x_ft[:, :, :m1, :m2].permute(2, 3, 0, 1),
                x_ft[:, :, -m1:, :m2].permute(2, 3, 0, 1),
            ],
            dim=0,
        )
        y_modes = torch.matmul(x_modes, w_c).permute(0, 3, 4, 1, 2)

        out_ft = torch.zeros(
            (B, self.out_channels, H, W // 2 + 1),
            device=x.device,
            dtype=x_ft.dtype,
        )
        out_ft[:, :, :m1, :m2] = y_modes[0]
        out_ft[:, :, -m1:, :m2] = y_modes[1]
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


@dataclass
class UFNOOpticalCache:
    """Scene-level optical gates & angular weights computed once before Krylov iterations."""

    hemi_norm_w: torch.Tensor   # (BC, D, H, W)
    sig_s_open: torch.Tensor    # (BC, 1, H, W)
    phase_g: float
    basis_in_w: torch.Tensor    # (15, D, 1, 1)
    basis_out_w: torch.Tensor   # (D, 15, 1, 1)
    g0: torch.Tensor            # (BC, w0, H, W)
    g1: torch.Tensor            # (BC, w1, H//2, W//2)
    g2: torch.Tensor            # (BC, w2, H//4, W//4)
    g_dir: torch.Tensor         # (BC, 1, H, W)
    opt_pool: torch.Tensor      # (BC, w2)


class SpectralLightPreconditioner(nn.Module):
    """Resolution- and direction-invariant <100K-param U-FNO preconditioner M(v) for Krylov residuals."""

    def __init__(self, base_width: int = 16, modes: int = 5) -> None:
        super().__init__()
        self.base_width = base_width
        self.modes = modes

        w0 = base_width            # 16
        w1 = base_width + 4        # 20
        w2 = base_width + 8        # 24
        self.widths = (w0, w1, w2)

        # Scene optical encoder (runs ONCE per scene in prepare_ufno_cache)
        self.opt_e0 = nn.Conv2d(4, w0, kernel_size=3, padding=1)
        self.opt_e1 = nn.Conv2d(w0, w1, kernel_size=3, padding=1)
        self.opt_e2 = nn.Conv2d(w1, w2, kernel_size=3, padding=1)
        self.opt_gdir = nn.Conv2d(w0, 1, kernel_size=1)

        # Residual U-FNO branch: strictly zero-bias + odd activation -> M(0)=0 & M(alpha*v)=alpha*M(v)
        # Inputs: 15 angular harmonics + wb (1) + 3 scatter moments (iso, gx, gy) = 19 channels
        self.e0 = nn.Conv2d(NUM_HARMONICS + 4, w0, kernel_size=3, padding=1, bias=False)
        self.e1 = nn.Conv2d(w0, w1, kernel_size=3, padding=1, bias=False)
        self.e2 = nn.Conv2d(w1, w2, kernel_size=3, padding=1, bias=False)

        self.fno_e2 = SpectralConv2d(w2, w2, modes1=modes, modes2=modes)
        self.w_e2 = nn.Conv2d(w2, w2, kernel_size=1, bias=False)

        self.d1 = nn.Conv2d(w2 + w1, w1, kernel_size=3, padding=1, bias=False)
        self.d0 = nn.Conv2d(w1 + w0, w0, kernel_size=3, padding=1, bias=False)
        self.harm_out = nn.Conv2d(w0, NUM_HARMONICS, kernel_size=1, bias=False)

        self.sc = nn.Sequential(nn.Linear(w2 + w0, 16), nn.SiLU(), nn.Linear(16, 1))

    def encode_optics(self, opt4_bc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        o0 = F.silu(self.opt_e0(opt4_bc))
        o1 = F.silu(self.opt_e1(F.avg_pool2d(o0, 2)))
        o2 = F.silu(self.opt_e2(F.avg_pool2d(o1, 2)))
        g0 = 2.0 * torch.sigmoid(o0)
        g1 = 2.0 * torch.sigmoid(o1)
        g2 = 2.0 * torch.sigmoid(o2)
        g_dir = 0.5 * torch.tanh(self.opt_gdir(o0))
        opt_pool = o2.mean(dim=(2, 3))
        return g0, g1, g2, g_dir, opt_pool

    def forward(self, v: torch.Tensor, cache: UFNOOpticalCache) -> torch.Tensor:
        B, D, C, H, W = v.shape
        BC = B * C
        v_bc = v.permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)

        rms = torch.sqrt((v_bc * v_bc).mean(dim=(1, 2, 3), keepdim=True))
        nonzero = (rms > 1e-12).to(dtype=v_bc.dtype)
        v_n = (v_bc / rms.clamp(min=1e-12)) * nonzero

        harm = F.conv2d(v_n, cache.basis_in_w)
        wb = (v_n * cache.hemi_norm_w).sum(dim=1, keepdim=True)
        vb_iso = harm[:, 0:1] * cache.sig_s_open
        vb_x = cache.phase_g * harm[:, 1:2] * cache.sig_s_open
        vb_y = cache.phase_g * harm[:, 2:3] * cache.sig_s_open

        x_in = torch.cat([harm, wb, vb_iso, vb_x, vb_y], dim=1)

        e0 = _odd_act(self.e0(x_in) * cache.g0)
        e1 = _odd_act(self.e1(F.avg_pool2d(e0, 2)) * cache.g1)
        e2 = _odd_act(self.e2(F.avg_pool2d(e1, 2)) * cache.g2)

        b2 = _odd_act(self.fno_e2(e2) + self.w_e2(e2))

        u1 = F.interpolate(b2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = _odd_act(self.d1(torch.cat([u1, e1], dim=1)))

        u0 = F.interpolate(d1, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        u = _odd_act(self.d0(torch.cat([u0, e0], dim=1)))

        out_harm = self.harm_out(u)
        out_dir = F.conv2d(out_harm, cache.basis_out_w) + cache.g_dir * v_n

        u_energy = (u * u).mean(dim=(2, 3))
        scale_in = torch.cat([cache.opt_pool, u_energy], dim=1)
        scale_mult = torch.exp(2.0 * torch.tanh(0.5 * self.sc(scale_in))).view(BC, 1, 1, 1)

        delta_bc = out_dir * scale_mult * rms * nonzero
        return delta_bc.view(B, C, D, H, W).permute(0, 2, 1, 3, 4).contiguous()


def prepare_ufno_cache(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    model: SpectralLightPreconditioner,
    no_grad: bool = True,
) -> UFNOOpticalCache:
    """Precompute scene optical weights and static multi-scale U-FNO gates."""
    B, C, H, W = scene.albedo.shape
    D = engine.num_dirs
    BC = B * C
    dtype = scene.albedo.dtype

    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        solid_bc = scene.solid.expand(B, C, H, W).reshape(BC, 1, H, W)
        alb_bc = (scene.albedo * scene.solid).reshape(BC, 1, H, W)
        sig_s = (scene.sigma_s * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_a = (scene.sigma_a * (1.0 - scene.solid)).reshape(BC, 1, H, W)
        sig_t = sig_s + sig_a
        opt_dens = 1.0 - torch.exp(-sig_t)
        scat_alb = (sig_s / (sig_t + 1e-4)) * (1.0 - solid_bc)
        opt4_bc = torch.cat([solid_bc, alb_bc, opt_dens, scat_alb], dim=1)

        exposed = engine._exposed_mask(scene.solid)
        w = engine.weights.view(1, D, 1, 1, 1).to(device=scene.solid.device, dtype=dtype)
        we = w * exposed
        hn = we.sum(dim=1).clamp(min=1e-6)
        we_norm = (we / hn.unsqueeze(1)).expand(B, D, C, H, W).permute(0, 2, 1, 3, 4).reshape(BC, D, H, W)
        hemi_norm_w = we_norm * alb_bc

        basis = _harmonic_basis(D, engine.angles, device=scene.solid.device, dtype=dtype)
        basis_in_w = (basis / D).view(NUM_HARMONICS, D, 1, 1)
        basis_out_w = basis.t().contiguous().view(D, NUM_HARMONICS, 1, 1)
        g0, g1, g2, g_dir, opt_pool = model.encode_optics(opt4_bc)

    return UFNOOpticalCache(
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


def _solve_krylov_fgmres(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    preconditioner: SpectralLightPreconditioner | None,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    restart: int = 30,
    blind: bool = False,
) -> SolveResult:
    """Matrix-free (F)GMRES on (I - T K) x = T(Q) with exact sweep accounting."""
    if scene.solid.shape[0] != 1:
        raise ValueError("Krylov solver operates on batch size B=1")
    dev = scene.solid.device
    dtype = scene.albedo.dtype
    zero_scene = _zero_emission_scene(scene)

    shape = (1, engine.num_dirs, scene.channels, engine.height, engine.width)
    N = int(math.prod(shape))

    def _sync() -> None:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    _sync()
    t0 = time.perf_counter()

    cache = prepare_ufno_cache(engine, scene, preconditioner, no_grad=True) if preconditioner is not None else None

    # Sweep 1: b = T(Q)
    b = engine.primary_emission(scene)
    sweeps = 1
    norm_ref = q_norm or (float(b.norm().item()) + 1e-8)

    if max_sweeps <= 1:
        _sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        final_rel, _ = compute_rel_residual(engine, b, scene, q_norm=norm_ref)
        return SolveResult(b, sweeps, final_rel, elapsed_ms, [final_rel])

    x_flat = torch.zeros(N, device=dev, dtype=dtype)
    b_flat = b.reshape(N)
    r_flat = b_flat.clone()

    history: list[float] = []
    V_flat = torch.empty((restart + 1, N), device=dev, dtype=dtype)
    Z_flat = torch.empty((restart, N), device=dev, dtype=dtype)

    with torch.no_grad():
        while sweeps < max_sweeps:
            beta = float(r_flat.norm().item())
            if beta / norm_ref < (tol or 0.0):
                break
            V_flat[0].copy_(r_flat / (beta + 1e-30))

            R = [[0.0] * restart for _ in range(restart)]
            cs = [0.0] * restart
            sn = [0.0] * restart
            g = [0.0] * (restart + 1)
            g[0] = beta

            m_done = 0
            converged = False
            for j in range(restart):
                if sweeps >= max_sweeps:
                    break
                v_j = V_flat[j].view(shape)
                if preconditioner is None:
                    z_j = v_j
                else:
                    v_in = torch.zeros_like(v_j) if blind else v_j
                    z_j = v_j + preconditioner(v_in, cache)
                Z_flat[j].copy_(z_j.reshape(N))

                # Matvec A(z_j) = z_j - T(K(z_j)) (1 transport sweep)
                w = z_j - engine.step_source_iteration(z_j, zero_scene)
                sweeps += 1
                w_flat = w.reshape(N)

                # Vectorized MGS + selective second pass for float32 orthogonality
                w_norm_pre = float(w_flat.norm().item())
                h_col = torch.mv(V_flat[: j + 1], w_flat)
                w_flat = w_flat - torch.mv(V_flat[: j + 1].t(), h_col)
                h_next = float(w_flat.norm().item())
                if h_next < 0.7 * w_norm_pre and h_next > 1e-30:
                    h_corr = torch.mv(V_flat[: j + 1], w_flat)
                    w_flat = w_flat - torch.mv(V_flat[: j + 1].t(), h_corr)
                    h_col = h_col + h_corr
                    h_next = float(w_flat.norm().item())

                if h_next > 1e-12:
                    V_flat[j + 1].copy_(w_flat / h_next)

                col = h_col.tolist()
                col.append(h_next)
                for i in range(j):
                    temp = cs[i] * col[i] + sn[i] * col[i + 1]
                    col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1]
                    col[i] = temp

                denom = math.hypot(col[j], col[j + 1])
                if denom < 1e-30:
                    cs_j, sn_j = 1.0, 0.0
                else:
                    cs_j = col[j] / denom
                    sn_j = col[j + 1] / denom
                cs[j], sn[j] = cs_j, sn_j
                col[j] = cs_j * col[j] + sn_j * col[j + 1]
                for i in range(j + 1):
                    R[i][j] = col[i]

                g[j + 1] = -sn_j * g[j]
                g[j] = cs_j * g[j]
                m_done = j + 1

                res_est = abs(g[j + 1]) / norm_ref
                history.append(res_est)

                if tol is not None and res_est < tol:
                    converged = True
                    break
                if h_next <= 1e-12:
                    converged = True
                    break

            if m_done == 0:
                break

            y_list = [0.0] * m_done
            for i in range(m_done - 1, -1, -1):
                s = g[i]
                for k in range(i + 1, m_done):
                    s -= R[i][k] * y_list[k]
                diag = R[i][i]
                y_list[i] = s / (diag if abs(diag) > 1e-30 else 1e-30)
            y_t = torch.tensor(y_list, device=dev, dtype=dtype)
            x_flat = x_flat + torch.mv(Z_flat[:m_done].t(), y_t)

            if converged or sweeps >= max_sweeps:
                break

            x_view = x_flat.view(shape)
            r_flat = b_flat - (x_view - engine.step_source_iteration(x_view, zero_scene)).reshape(N)
            sweeps += 1

    rad_out = x_flat.view(shape).clamp(min=0.0)
    _sync()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    final_rel, _ = compute_rel_residual(engine, rad_out, scene, q_norm=norm_ref)
    return SolveResult(rad_out, sweeps, final_rel, elapsed_ms, history)


def solve_gmres(
    engine: RadiativeTransport2D,
    scene: SceneFields,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    restart: int = 30,
) -> SolveResult:
    """Unpreconditioned restarted GMRES baseline on (I - T K) x = T(Q)."""
    return _solve_krylov_fgmres(
        engine=engine,
        scene=scene,
        preconditioner=None,
        max_sweeps=max_sweeps,
        tol=tol,
        q_norm=q_norm,
        restart=restart,
    )


def solve_fgmres(
    engine: RadiativeTransport2D,
    model: SpectralLightPreconditioner,
    scene: SceneFields,
    max_sweeps: int = 100,
    tol: float | None = 1e-5,
    q_norm: float | None = None,
    restart: int = 30,
    blind: bool = False,
) -> SolveResult:
    """Flexible GMRES (FGMRES) with nonlinear neural preconditioner z_j = v_j + M(v_j)."""
    return _solve_krylov_fgmres(
        engine=engine,
        scene=scene,
        preconditioner=model,
        max_sweeps=max_sweeps,
        tol=tol,
        q_norm=q_norm,
        restart=restart,
        blind=blind,
    )
