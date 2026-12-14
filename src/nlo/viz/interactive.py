"""Real-time interactive 2D Global Illumination + Participating Media Studio on RTX 3060."""

from __future__ import annotations

import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import numpy as np
import torch
from PIL import Image, ImageTk

from nlo.inverse.lighting_opt import _compose_scene_with_lamps, optimize_lamp_powers
from nlo.game_gi import AAA_FAMILIES, EXP15_FAMILIES, GAME_FAMILIES, AaaRenderConfig, aces_tonemap
from nlo.mc import McCameraConfig, McSceneArrays, hdr_to_srgb_uint8, preset_mc_scene
from nlo.model.fast_v3 import FastLightOptimizerV3, solve_v3_iterative
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import TEST_SEEDS, generate_scene
from nlo.physics.solvers import solve_anderson, solve_bicgstab, solve_source_iteration
from nlo.physics.transport import RadiativeTransport2D, SceneFields
from nlo.physics.transport_3d import preset_cornell_3d
from nlo.viz.presets import PRESET_NAMES, build_preset_scene
from nlo.viz.renderer import render_scene_rgb_uint8, step_warm_neural

try:
    import nlo_rs
except ImportError:
    nlo_rs = None


STUDIO_MODES = (
    "2D GI Studio",
    "3D Volumetric + InvOpt",
    "3D Continuous MC + Online NRC",
    "Game-Scale BVH GI (HD + SVGF + ReSTIR)",
    "AAA PBR + 1M-Tri TLAS + Split-Lobe WMMA GI",
)
MC_PRESET_NAMES = ("Cornell Continuous + Fog", "Cornell Specular + Indirect Cove")


def _resolve_checkpoint(path: Path, fallback: str) -> Path:
    return path if path.exists() else Path(fallback)


def _trilinear_flat_gather(
    vol_flat: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    x: np.ndarray,
    dz: int,
    h: int,
    w: int,
) -> tuple[np.ndarray, tuple[tuple[np.ndarray, np.ndarray], ...]]:
    """Return interpolated scalar field and 8 corner weights/indices for batched trilinear sampling."""
    cz = np.clip(z, 0.0, dz - 1.0001)
    cy = np.clip(y, 0.0, h - 1.0001)
    cx = np.clip(x, 0.0, w - 1.0001)
    z0 = np.floor(cz).astype(np.int32)
    y0 = np.floor(cy).astype(np.int32)
    x0 = np.floor(cx).astype(np.int32)
    tz = cz - z0
    ty = cy - y0
    tx = cx - x0
    hw = h * w
    base = z0 * hw + y0 * w + x0
    wz0, wz1 = 1.0 - tz, tz
    wy0, wy1 = 1.0 - ty, ty
    wx0, wx1 = 1.0 - tx, tx
    corners = (
        (wz0 * wy0 * wx0, base),
        (wz0 * wy0 * wx1, base + 1),
        (wz0 * wy1 * wx0, base + w),
        (wz0 * wy1 * wx1, base + w + 1),
        (wz1 * wy0 * wx0, base + hw),
        (wz1 * wy0 * wx1, base + hw + 1),
        (wz1 * wy1 * wx0, base + hw + w),
        (wz1 * wy1 * wx1, base + hw + w + 1),
    )
    val = np.zeros(z.shape[0], dtype=np.float32)
    for wt, idx in corners:
        val += wt * vol_flat[idx]
    return val, corners


def _render_vol3d_orbit(
    solid: np.ndarray,
    albedo: np.ndarray,
    wall_emit: np.ndarray,
    vol_emit: np.ndarray,
    sigma_a: np.ndarray,
    sigma_s: np.ndarray,
    rad: np.ndarray,
    yaw_deg: float,
    pitch_deg: float,
    exposure: float,
    res: int = 128,
) -> np.ndarray:
    """Vectorized smooth trilinear volumetric perspective raymarch with solid=0.5 refinement."""
    dz, h, w = solid.shape
    vox = dz * h * w
    phi = rad.mean(axis=0)  # (3, Z, H, W)
    hdr_vox = np.zeros((3, vox), dtype=np.float32)
    sol_f = solid.reshape(-1)
    ext_f = (sigma_a + sigma_s).reshape(-1)
    sig_s_f = sigma_s.reshape(3, -1)
    alb_f = albedo.reshape(3, -1)
    wem_f = wall_emit.reshape(3, -1)
    vem_f = vol_emit.reshape(3, -1)
    phi_f = phi.reshape(3, -1)
    for c in range(3):
        wall_rgb = wem_f[c] + alb_f[c] * phi_f[c] * 1.15
        hdr_vox[c] = sol_f * wall_rgb + (1.0 - sol_f) * (vem_f[c] + (0.25 + 1.8 * sig_s_f[c]) * phi_f[c])

    target = np.array([0.5 * w, 0.46 * h, 0.55 * dz], dtype=np.float32)
    dist_cam = max(2.2, 0.55 * dz - 2.3)
    yr = math.radians(float(yaw_deg))
    pr = math.radians(float(pitch_deg))
    cam = np.array(
        [
            target[0] - dist_cam * math.sin(yr) * math.cos(pr),
            target[1] - dist_cam * math.sin(pr),
            target[2] - dist_cam * math.cos(yr) * math.cos(pr),
        ],
        dtype=np.float32,
    )
    cam[2] = max(1.6, min(float(dz - 2), float(cam[2])))
    fwd = target - cam
    fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
    right = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), fwd)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up_v = np.cross(fwd, right)

    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, res, dtype=np.float32),
        np.linspace(-1.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    dirs = (
        fwd[None, None, :]
        + 0.78 * xx[:, :, None] * right[None, None, :]
        + 0.78 * yy[:, :, None] * up_v[None, None, :]
    ).reshape(-1, 3)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-6)

    n_rays = dirs.shape[0]
    acc = np.zeros((3, n_rays), dtype=np.float32)
    tr = np.ones(n_rays, dtype=np.float32)
    active = np.ones(n_rays, dtype=bool)
    dt = 0.42
    t_prev = np.zeros(n_rays, dtype=np.float32)

    for step_idx in range(1, int(dz * 3.5)):
        idx_a = np.flatnonzero(active)
        if idx_a.size == 0:
            break
        t_cur = np.full(idx_a.size, step_idx * dt, dtype=np.float32)
        px = cam[0] + t_cur * dirs[idx_a, 0]
        py = cam[1] + t_cur * dirs[idx_a, 1]
        pz = cam[2] + t_cur * dirs[idx_a, 2]

        in_b = (px >= 0.0) & (px < w - 1.001) & (py >= 0.0) & (py < h - 1.001) & (pz >= 0.0) & (pz < dz - 1.001)
        if not np.any(in_b):
            break
        out_ids = idx_a[~in_b]
        active[out_ids] = False

        ids = idx_a[in_b]
        qx, qy, qz = px[in_b], py[in_b], pz[in_b]
        sol_val, corners = _trilinear_flat_gather(sol_f, qz, qy, qx, dz, h, w)
        hit = sol_val >= 0.5
        if np.any(hit):
            h_ids = ids[hit]
            lo = t_prev[h_ids].copy()
            hi = t_cur[in_b][hit].copy()
            for _ in range(4):
                mt = 0.5 * (lo + hi)
                sm, _ = _trilinear_flat_gather(
                    sol_f, cam[2] + mt * dirs[h_ids, 2], cam[1] + mt * dirs[h_ids, 1], cam[0] + mt * dirs[h_ids, 0], dz, h, w
                )
                go_hi = sm >= 0.5
                hi = np.where(go_hi, mt, hi)
                lo = np.where(go_hi, lo, mt)
            _, h_corn = _trilinear_flat_gather(
                sol_f, cam[2] + hi * dirs[h_ids, 2], cam[1] + hi * dirs[h_ids, 1], cam[0] + hi * dirs[h_ids, 0], dz, h, w
            )
            w_den = np.zeros(h_ids.size, dtype=np.float32)
            for wt, cidx in h_corn:
                w_den += wt * sol_f[cidx]
            safe_d = np.maximum(w_den, 1e-6)
            for c in range(3):
                c_num = np.zeros(h_ids.size, dtype=np.float32)
                for wt, cidx in h_corn:
                    c_num += wt * sol_f[cidx] * hdr_vox[c, cidx]
                acc[c, h_ids] += tr[h_ids] * (c_num / safe_d)
            active[h_ids] = False

        air = ~hit
        if np.any(air):
            a_ids = ids[air]
            ext_v = np.zeros(a_ids.size, dtype=np.float32)
            for wt, cidx in corners:
                ext_v += wt[air] * ext_f[cidx[air]]
            ext_clamped = 0.006 + 0.35 * np.maximum(ext_v, 0.0)
            alpha = 1.0 - np.exp(-dt * ext_clamped)
            for c in range(3):
                pv = np.zeros(a_ids.size, dtype=np.float32)
                for wt, cidx in corners:
                    pv += wt[air] * phi_f[c, cidx[air]]
                acc[c, a_ids] += tr[a_ids] * pv * (0.25 + 1.8 * np.maximum(ext_v, 0.0)) * alpha
            tr[a_ids] *= 1.0 - alpha
            t_prev[a_ids] = t_cur[in_b][air]
            active[a_ids[tr[a_ids] < 1e-3]] = False

    rgb_lin = acc.T.reshape(res, res, 3)
    return hdr_to_srgb_uint8(rgb_lin, exposure=exposure)


class InteractiveLightApp:
    """Interactive Tkinter RTX 3060 Studio for live GI, spoke-free 128x128 rendering, and inverse lighting."""

    def __init__(
        self,
        checkpoint_path: str | Path = "results/exp_007_ufno_plus/checkpoints/ufno_plus_w16_m5_aniso.pt",
        v3_checkpoint_path: str | Path = "results/exp_005_fast_v3/checkpoints/v3_w16_k5_ema.pt",
        nlom_path: str | Path = "results/exp_007_ufno_plus/ufno_plus.nlom",
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.H = 64
        self.W = 64
        self.D = 16
        self.canvas_size = 512
        self.scale = self.canvas_size // self.H

        self.ufno_model: SpectralLightPreconditioner | None = None
        self.v3_model: FastLightOptimizerV3 | None = None
        ckpt_resolved = _resolve_checkpoint(Path(checkpoint_path), "results/exp_006_ufno_fgmres/checkpoints/ufno_w16_m5_k5.pt")
        self._load_models(ckpt_resolved, Path(v3_checkpoint_path))

        self.rust_cuda = None
        if nlo_rs is not None and self.device.type == "cuda":
            nlom_p = Path(nlom_path)
            self.rust_cuda = nlo_rs.RustCudaSolver(str(nlom_p) if nlom_p.exists() else None, 0)

        self.engine = self._make_engine(self.H, self.W, self.D)
        self.seed_idx = 0
        self.active_preset: str | None = "Cornell Box + Fog"
        self.scene: SceneFields = build_preset_scene("Cornell Box + Fog", self.H, self.W, self.device)
        self.rad = torch.zeros((1, self.D, 3, self.H, self.W), device=self.device)
        self.accum_rgb: np.ndarray | None = None
        self.frame_idx = 0
        self.photo_ref = None
        self.inverse_note = ""
        self._last_drag_xy: tuple[int, int] | None = None

        # 3D Volumetric Grid + 3D InvOpt state (lazy init)
        self.vol3d_grid = 24
        self.vol3d_dirs = 18
        self.vol3d_solver = None
        self.vol3d_sc = None
        self.vol3d_rad: np.ndarray | None = None

        # 3D Continuous MC + Online NRC state (lazy init)
        self.mc_nrc = None
        self.mc_res = 256
        self.mc_scene: McSceneArrays | None = None
        self.mc_hdr: np.ndarray | None = None
        self.mc_scene_key: tuple[str, float] | None = None

        # Game-Scale BVH + Hash-NRC + ReSTIR + SVGF state (lazy init)
        self.game_gi = None
        self.game_hdr: np.ndarray | None = None
        self.game_scene_key: str | None = None
        self.game_light_scale: float = 1.0
        self.game_cam_base: tuple[np.ndarray, np.ndarray, float] | None = None

        # AAA TLAS/BLAS + PBR + Skinned LBS + FP16 WMMA Split-Lobe GI state (lazy init)
        self.aaa_gi = None
        self.aaa_hdr: np.ndarray | None = None
        self.aaa_scene_key: str | None = None
        self.aaa_light_scale: float = 1.0
        self.aaa_cam_base: tuple[np.ndarray, np.ndarray, float] | None = None
        self.aaa_sim_t: float = 0.0

        default_solver = "U-FNO + FGMRES (90K)" if self.ufno_model is not None else "NLO V3 (65K)"

        self.root = tk.Tk()
        self.root.title("Neural Light Optimizer Studio — 2D GI / 3D Volumetric + InvOpt / 3D Continuous MC + Online NRC")

        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main_frame, width=self.canvas_size, height=self.canvas_size, bg="black")
        self.canvas.grid(row=0, column=0, rowspan=20, padx=(0, 12))
        self.canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Button-1>", self._on_mouse_down)
        self.canvas.bind("<B1-Motion>", self._on_mouse)

        ctrl = ttk.Frame(main_frame)
        ctrl.grid(row=0, column=1, sticky="nw")

        ttk.Label(ctrl, text="Studio Mode", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.studio_mode_var = tk.StringVar(value=STUDIO_MODES[0])
        mode_cb = ttk.Combobox(ctrl, textvariable=self.studio_mode_var, values=list(STUDIO_MODES), state="readonly")
        mode_cb.pack(fill="x", pady=(2, 4))
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_studio_mode_change())

        ttk.Label(ctrl, text="Resolution & Quadrature", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.res_var = tk.StringVar(value="64x64 (D=16)")
        res_row = ttk.Frame(ctrl)
        res_row.pack(fill="x", pady=(2, 4))
        for rmode in ["64x64 (D=16)", "128x128 (D=32) HQ"]:
            ttk.Radiobutton(res_row, text=rmode, variable=self.res_var, value=rmode, command=self._on_res_change).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(ctrl, text="Compute Engine", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.backend_var = tk.StringVar(value="Rust+CUDA (Fast)" if self.rust_cuda is not None else "PyTorch")
        eng_row = ttk.Frame(ctrl)
        eng_row.pack(fill="x", pady=(2, 4))
        for bname in (["Rust+CUDA (Fast)", "PyTorch"] if self.rust_cuda is not None else ["PyTorch"]):
            ttk.Radiobutton(eng_row, text=bname, variable=self.backend_var, value=bname, command=self._reset_accum).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(ctrl, text="Solver Mode", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.solver_var = tk.StringVar(value=default_solver)
        modes = [
            "U-FNO + FGMRES (90K)",
            "One-Shot U-FNO + BiCGSTAB",
            "GMRES",
            "BiCGSTAB",
            "Anderson (m=5)",
            "NLO V3 (65K)",
            "Source Iteration",
            "Direct 1-Bounce",
            "Reference (60 sw)",
        ]
        for mode in modes:
            ttk.Radiobutton(ctrl, text=mode, variable=self.solver_var, value=mode, command=self._reset_accum).pack(anchor="w")

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=4)
        self.aa_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Spoke-Free Temporal AA (CUDA)", variable=self.aa_var, command=self._reset_accum).pack(anchor="w")
        self.warm_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Temporal Warm-Start (CUDA/V3)", variable=self.warm_var).pack(anchor="w")

        ttk.Label(ctrl, text="Sweeps per Frame (2..16)").pack(anchor="w", pady=(4, 0))
        self.sweeps_var = tk.IntVar(value=4)
        ttk.Scale(ctrl, from_=2, to=16, variable=self.sweeps_var, orient="horizontal").pack(fill="x")

        ttk.Label(ctrl, text="Fog Anisotropy phase_g (0..0.75)").pack(anchor="w", pady=(4, 0))
        self.g_var = tk.DoubleVar(value=float(self.scene.phase_g))
        ttk.Scale(ctrl, from_=0.0, to=0.75, variable=self.g_var, orient="horizontal", command=lambda _e: self._reset_accum()).pack(fill="x")

        ttk.Label(ctrl, text="Exposure").pack(anchor="w", pady=(4, 0))
        self.exp_var = tk.DoubleVar(value=1.2)
        ttk.Scale(ctrl, from_=0.2, to=4.0, variable=self.exp_var, orient="horizontal").pack(fill="x")

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(ctrl, text="Scene Preset", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.preset_var = tk.StringVar(value="Cornell Box + Fog")
        preset_cb = ttk.Combobox(ctrl, textvariable=self.preset_var, values=list(PRESET_NAMES), state="readonly")
        preset_cb.pack(fill="x", pady=2)
        preset_cb.bind("<<ComboboxSelected>>", lambda _e: self._load_preset())

        ttk.Label(ctrl, text="Mouse Brush Tool", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(4, 0))
        self.tool_var = tk.StringVar(value="Move/Paint Light")
        for tool in ["Move/Paint Light", "Paint Wall", "Erase Wall", "Paint Fog", "Clear Fog"]:
            ttk.Radiobutton(ctrl, text=tool, variable=self.tool_var, value=tool).pack(anchor="w")

        btn_row = ttk.Frame(ctrl)
        btn_row.pack(fill="x", pady=(6, 2))
        ttk.Button(btn_row, text="Next Test Scene", command=self._next_scene).pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 3))
        ttk.Button(btn_row, text="Reset", command=self._reset_rad).pack(side=tk.LEFT, fill="x", expand=True)

        ttk.Button(ctrl, text="Optimize Lamps -> Warm/Cool Target (Inverse GI)", command=self._run_inverse_opt).pack(fill="x", pady=(4, 4))

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(ctrl, text="3D Orbit & Continuous MC + Online NRC", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        orbit_row = ttk.Frame(ctrl)
        orbit_row.pack(fill="x")
        self.yaw_var = tk.DoubleVar(value=0.0)
        self.pitch_var = tk.DoubleVar(value=0.0)
        ttk.Label(orbit_row, text="Yaw").pack(side=tk.LEFT)
        ttk.Scale(orbit_row, from_=-32.0, to=32.0, variable=self.yaw_var, orient="horizontal").pack(side=tk.LEFT, fill="x", expand=True, padx=4)
        ttk.Label(orbit_row, text="Pitch").pack(side=tk.LEFT)
        ttk.Scale(orbit_row, from_=-18.0, to=18.0, variable=self.pitch_var, orient="horizontal").pack(side=tk.LEFT, fill="x", expand=True, padx=4)

        self.mc_nrc_on_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Enable Online NRC Cache (off = Equal-SPP Pure MC)", variable=self.mc_nrc_on_var).pack(anchor="w")
        mc_row = ttk.Frame(ctrl)
        mc_row.pack(fill="x", pady=2)
        self.mc_preset_var = tk.StringVar(value=MC_PRESET_NAMES[0])
        mc_cb = ttk.Combobox(mc_row, textvariable=self.mc_preset_var, values=list(MC_PRESET_NAMES), state="readonly")
        mc_cb.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 4))
        ttk.Button(mc_row, text="Reset NRC", command=self._reset_mc_cache).pack(side=tk.LEFT)

        mc_srow = ttk.Frame(ctrl)
        mc_srow.pack(fill="x")
        self.mc_steps_var = tk.IntVar(value=4)
        self.mc_light_var = tk.DoubleVar(value=1.0)
        ttk.Label(mc_srow, text="OnlineSteps").pack(side=tk.LEFT)
        ttk.Scale(mc_srow, from_=0, to=16, variable=self.mc_steps_var, orient="horizontal").pack(side=tk.LEFT, fill="x", expand=True, padx=4)
        ttk.Label(mc_srow, text="LightPwr").pack(side=tk.LEFT)
        ttk.Scale(mc_srow, from_=0.3, to=2.2, variable=self.mc_light_var, orient="horizontal").pack(side=tk.LEFT, fill="x", expand=True, padx=4)

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(ctrl, text="Game-Scale BVH GI (HD)", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        g_row = ttk.Frame(ctrl)
        g_row.pack(fill="x", pady=2)
        self.game_family_var = tk.StringVar(value=GAME_FAMILIES[0])
        g_cb = ttk.Combobox(g_row, textvariable=self.game_family_var, values=list(GAME_FAMILIES), state="readonly")
        g_cb.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 4))
        ttk.Button(g_row, text="Reset GI", command=self._reset_game_gi).pack(side=tk.LEFT)
        self.game_hyb_var = tk.BooleanVar(value=False)
        self.game_restir_var = tk.BooleanVar(value=True)
        self.game_svgf_var = tk.BooleanVar(value=True)
        g_togs = ttk.Frame(ctrl)
        g_togs.pack(fill="x")
        ttk.Checkbutton(g_togs, text="1-Bounce Hyb", variable=self.game_hyb_var).pack(side=tk.LEFT)
        ttk.Checkbutton(g_togs, text="ReSTIR", variable=self.game_restir_var).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(g_togs, text="SVGF", variable=self.game_svgf_var).pack(side=tk.LEFT)

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=4)
        ttk.Label(ctrl, text="AAA PBR + 1M-Tri TLAS + WMMA GI", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        a_row = ttk.Frame(ctrl)
        a_row.pack(fill="x", pady=2)
        self.aaa_family_var = tk.StringVar(value=EXP15_FAMILIES[0])
        a_cb = ttk.Combobox(a_row, textvariable=self.aaa_family_var, values=list(EXP15_FAMILIES), state="readonly")
        a_cb.pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 4))
        self.aaa_mode_var = tk.StringVar(value="NbsrfAdaptive")
        am_cb = ttk.Combobox(
            a_row,
            textvariable=self.aaa_mode_var,
            values=["CvNbsrfPcss", "NbsrfAdaptive", "NbsrfFullSpec", "SplitLobe", "ReSTIR_GI", "ZeroInd", "Hyb1B"],
            width=13,
            state="readonly",
        )
        am_cb.pack(side=tk.LEFT)

        self.hud_var = tk.StringVar(value="Initializing...")
        ttk.Label(ctrl, textvariable=self.hud_var, font=("Consolas", 9), justify="left").pack(anchor="w", pady=(4, 0))

    def _load_models(self, primary_path: Path, v3_path: Path) -> None:
        if primary_path.exists():
            ckpt = torch.load(primary_path, map_location=self.device, weights_only=True)
            cfg = ckpt.get("config", {})
            bw = int(cfg.get("base_width", 16))
            if "modes" in cfg:
                m = SpectralLightPreconditioner(base_width=bw, modes=int(cfg["modes"])).to(self.device)
                m.load_state_dict(ckpt["state_dict"])
                m.eval()
                self.ufno_model = m
            else:
                m = FastLightOptimizerV3(num_dirs=16, base_width=bw).to(self.device)
                m.load_state_dict(ckpt["state_dict"])
                m.eval()
                self.v3_model = m
        if self.v3_model is None and v3_path.exists():
            ckpt_v3 = torch.load(v3_path, map_location=self.device, weights_only=True)
            bw_v3 = int(ckpt_v3["config"].get("base_width", 16))
            m3 = FastLightOptimizerV3(num_dirs=16, base_width=bw_v3).to(self.device)
            m3.load_state_dict(ckpt_v3["state_dict"])
            m3.eval()
            self.v3_model = m3

    def _make_engine(self, H: int, W: int, D: int):
        if self.device.type == "cuda":
            return CudaRadiativeTransport2D(H, W, D, step_size=1.0).to(self.device)
        return RadiativeTransport2D(H, W, D, step_size=1.0, dir_chunk=D).to(self.device)

    def _reset_accum(self) -> None:
        self.accum_rgb = None
        if isinstance(self.engine, CudaRadiativeTransport2D):
            self.engine.set_angle_offset(0.0)

    def _on_res_change(self) -> None:
        if self.res_var.get().startswith("128"):
            self.H, self.W, self.D = 128, 128, 32
        else:
            self.H, self.W, self.D = 64, 64, 16
        self.scale = self.canvas_size // self.H
        self.engine = self._make_engine(self.H, self.W, self.D)
        if self.active_preset is not None:
            self.scene = build_preset_scene(self.active_preset, self.H, self.W, self.device)
        else:
            self.scene = generate_scene(TEST_SEEDS[self.seed_idx], self.H, self.W, 3, self.device)
        self.g_var.set(float(self.scene.phase_g))
        self._reset_rad()

    def _load_preset(self) -> None:
        name = self.preset_var.get()
        self.active_preset = name
        self.scene = build_preset_scene(name, self.H, self.W, self.device)
        self.g_var.set(float(self.scene.phase_g))
        self.inverse_note = ""
        self._reset_rad()

    def _next_scene(self) -> None:
        self.seed_idx = (self.seed_idx + 1) % 25
        self.active_preset = None
        self.scene = generate_scene(TEST_SEEDS[self.seed_idx], self.H, self.W, 3, self.device)
        self.g_var.set(float(self.scene.phase_g))
        self.inverse_note = ""
        self._reset_rad()

    def _reset_rad(self) -> None:
        self.rad = torch.zeros((1, self.D, 3, self.H, self.W), device=self.device)
        self._reset_accum()

    def _run_inverse_opt(self) -> None:
        if self.studio_mode_var.get() == "3D Volumetric + InvOpt":
            self._run_inverse_opt_3d()
            return
        H, W = self.H, self.W
        # Two zone lamps in open air (top-left & bottom-right) matching warm/cool target zones
        lamp_masks = torch.zeros((2, 1, H, W), device=self.device)
        r = max(2, H // 16)
        lamp_masks[0, 0, int(0.16 * H) - r : int(0.16 * H) + r, int(0.16 * W) - r : int(0.16 * W) + r] = 1.0
        lamp_masks[1, 0, int(0.84 * H) - r : int(0.84 * H) + r, int(0.84 * W) - r : int(0.84 * W) + r] = 1.0

        base_sc = SceneFields(
            solid=self.scene.solid.clone(),
            albedo=self.scene.albedo,
            wall_emission=torch.zeros_like(self.scene.wall_emission),
            sigma_a=self.scene.sigma_a,
            sigma_s=self.scene.sigma_s,
            vol_emission=torch.zeros_like(self.scene.vol_emission),
            phase_g=float(self.g_var.get()),
        )
        base_sc.solid *= (1.0 - lamp_masks.max(dim=0, keepdim=True).values)

        target_fluence = torch.zeros((1, 3, H, W), device=self.device)
        target_mask = torch.zeros((1, 1, H, W), device=self.device)
        target_fluence[:, :, : H // 2, : W // 2] = torch.tensor([1.3, 0.55, 0.12], device=self.device).view(1, 3, 1, 1)
        target_fluence[:, :, H // 2 :, W // 2 :] = torch.tensor([0.12, 0.65, 1.3], device=self.device).view(1, 3, 1, 1)
        target_mask[:, :, 2:-2, 2:-2] = 1.0 - base_sc.solid[:, :, 2:-2, 2:-2]

        init_p = torch.full((2, 3), 2.0, device=self.device)
        if self.rust_cuda is not None and self.backend_var.get().startswith("Rust"):
            masks_np = np.ascontiguousarray(lamp_masks[:, 0].detach().cpu().numpy(), dtype=np.float32)
            init_np = np.ascontiguousarray(init_p.detach().cpu().numpy(), dtype=np.float32)
            tgt_phi_np = np.ascontiguousarray(target_fluence[0].detach().cpu().numpy(), dtype=np.float32)
            tgt_msk_np = np.ascontiguousarray(target_mask[0, 0].detach().cpu().numpy(), dtype=np.float32)
            powers_np, rad_np, loss_arr, elapsed_ms = self.rust_cuda.optimize_lamps(
                *self._scene_numpy_from(base_sc),
                self.D,
                masks_np,
                init_np,
                tgt_phi_np,
                tgt_msk_np,
                28,
                0.28,
                12,
                True,
            )
            powers_t = torch.from_numpy(powers_np).to(self.device)
            self.scene = _compose_scene_with_lamps(base_sc, lamp_masks, powers_t)
            self.rad = torch.from_numpy(rad_np).unsqueeze(0).to(self.device)
            self._reset_accum()
            self.inverse_note = f"InvOpt[Rust]: {elapsed_ms:.0f} ms | loss {loss_arr[0]:.2f}->{loss_arr[-1]:.3f}"
            return

        res = optimize_lamp_powers(
            engine=self.engine,
            base_scene=base_sc,
            lamp_masks=lamp_masks,
            init_powers=init_p,
            target_fluence=target_fluence,
            target_mask=target_mask,
            steps=24,
            lr=0.30,
            neumann_steps=12,
            preconditioner=self.ufno_model,
        )
        self.scene = res.scene
        self.rad = res.radiance
        self._reset_accum()
        self.inverse_note = f"InvOpt: {res.elapsed_ms:.0f} ms | loss {res.loss_history[0]:.2f}->{res.loss_history[-1]:.3f}"

    def _ensure_vol3d(self) -> None:
        if self.vol3d_solver is None and nlo_rs is not None:
            nlom3 = Path("results/exp_011_dense_media/candidates_3d/dense3d_w10_m4/ufno3d.nlom3")
            wpath = str(nlom3) if nlom3.exists() else None
            if self.device.type == "cuda":
                self.vol3d_solver = nlo_rs.RustCudaSolver3D(wpath, 0)
            else:
                self.vol3d_solver = nlo_rs.RustCpuSolver3D(wpath)
        if self.vol3d_sc is None:
            self.vol3d_sc = preset_cornell_3d(self.vol3d_grid, self.vol3d_grid, self.vol3d_grid, device="cpu")

    def _run_inverse_opt_3d(self) -> None:
        self._ensure_vol3d()
        if self.vol3d_solver is None or self.vol3d_sc is None:
            return
        g = self.vol3d_grid
        sol = self.vol3d_sc.solid[0, 0].numpy().astype(np.float32)
        alb = self.vol3d_sc.albedo[0].numpy().astype(np.float32)
        sig_a = self.vol3d_sc.sigma_a[0].numpy().astype(np.float32)
        sig_s = self.vol3d_sc.sigma_s[0].numpy().astype(np.float32)
        base_wem = np.zeros_like(self.vol3d_sc.wall_emission[0].numpy(), dtype=np.float32)
        base_vem = np.zeros_like(self.vol3d_sc.vol_emission[0].numpy(), dtype=np.float32)
        pg = float(self.g_var.get())

        masks = np.zeros((2, g, g, g), dtype=np.float32)
        masks[0, g // 3 : 2 * g // 3, 1, 3 : g // 2] = 1.0
        masks[1, g // 3 : 2 * g // 3, 1, g // 2 : g - 3] = 1.0

        tgt_phi = np.zeros((3, g, g, g), dtype=np.float32)
        tgt_phi[:, :, :, : g // 2] = np.array([1.2, 0.48, 0.14], dtype=np.float32).reshape(3, 1, 1, 1)
        tgt_phi[:, :, :, g // 2 :] = np.array([0.14, 0.55, 1.2], dtype=np.float32).reshape(3, 1, 1, 1)
        tgt_msk = (sol < 0.5).astype(np.float32)
        init_p = np.full((2, 3), 2.5, dtype=np.float32)

        powers, rad, loss_arr, elapsed_ms = self.vol3d_solver.optimize_lamps(
            sol, alb, base_wem, sig_a, sig_s, base_vem, pg, self.vol3d_dirs,
            masks, init_p, tgt_phi, tgt_msk, 24, 1.0, 10, True,
        )
        new_wem = base_wem.copy()
        new_vem = base_vem.copy()
        for m in range(2):
            for c in range(3):
                e = masks[m] * max(0.0, float(powers[m, c]))
                new_wem[c] += e * sol
                new_vem[c] += e * (1.0 - sol)
        self.vol3d_sc.wall_emission[0] = torch.from_numpy(new_wem)
        self.vol3d_sc.vol_emission[0] = torch.from_numpy(new_vem)
        self.vol3d_sc.phase_g = pg
        self.vol3d_rad = rad
        self.inverse_note = f"InvOpt3D: {elapsed_ms:.0f} ms | loss {loss_arr[0]:.3f}->{loss_arr[-1]:.4f}"

    def _reset_mc_cache(self) -> None:
        if self.mc_nrc is not None:
            self.mc_nrc.reset(101, -4.0)
        self.mc_scene_key = None

    def _reset_game_gi(self) -> None:
        if self.game_gi is not None:
            self.game_gi.reset_all(101, -4.0)
        self.game_scene_key = None

    def _on_studio_mode_change(self) -> None:
        self.inverse_note = ""
        self._reset_accum()

    def _on_mouse_down(self, event: tk.Event) -> None:
        self._last_drag_xy = (int(event.x), int(event.y))
        self._on_mouse(event)

    def _on_mouse(self, event: tk.Event) -> None:
        if self.studio_mode_var.get() != "2D GI Studio":
            if self._last_drag_xy is not None:
                dx = float(event.x - self._last_drag_xy[0])
                dy = float(event.y - self._last_drag_xy[1])
                self.yaw_var.set(max(-32.0, min(32.0, float(self.yaw_var.get()) + 0.25 * dx)))
                self.pitch_var.set(max(-18.0, min(18.0, float(self.pitch_var.get()) + 0.20 * dy)))
            self._last_drag_xy = (int(event.x), int(event.y))
            return
        gx = max(2, min(self.W - 3, int(event.x // self.scale)))
        gy = max(2, min(self.H - 3, int(event.y // self.scale)))
        tool = self.tool_var.get()
        r = max(2, self.H // 32)
        if tool == "Move/Paint Light":
            self.scene.vol_emission.zero_()
            self.scene.wall_emission.zero_()
            self.scene.solid[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
            self.scene.vol_emission[:, 0, gy - r : gy + r + 1, gx - r : gx + r + 1] = 4.5
            self.scene.vol_emission[:, 1, gy - r : gy + r + 1, gx - r : gx + r + 1] = 3.8
            self.scene.vol_emission[:, 2, gy - r : gy + r + 1, gx - r : gx + r + 1] = 2.8
        elif tool == "Paint Wall":
            self.scene.solid[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 1.0
            self.scene.albedo[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.85
            self.scene.sigma_a[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
            self.scene.sigma_s[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
        elif tool == "Erase Wall":
            self.scene.solid[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
        elif tool == "Paint Fog":
            self.scene.solid[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
            self.scene.sigma_s[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.24 * (64.0 / self.H)
            self.scene.sigma_a[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.03 * (64.0 / self.H)
        elif tool == "Clear Fog":
            self.scene.sigma_s[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
            self.scene.sigma_a[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
        self._reset_accum()

    def _scene_numpy_from(self, sc: SceneFields) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        return (
            np.ascontiguousarray(sc.solid[0, 0].detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(sc.albedo[0].detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(sc.wall_emission[0].detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(sc.sigma_a[0].detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(sc.sigma_s[0].detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(sc.vol_emission[0].detach().cpu().numpy(), dtype=np.float32),
            float(sc.phase_g),
        )

    def _scene_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        return self._scene_numpy_from(self.scene)

    def _solve_frame(self) -> tuple[float, int, str]:
        self.scene.phase_g = float(self.g_var.get())
        mode = self.solver_var.get()
        sweeps = max(2, int(self.sweeps_var.get()))
        phase = ((self.frame_idx * 0.6180339887) % 1.0) * (2.0 * math.pi / self.D) if (self.aa_var.get() and mode != "Reference (60 sw)") else 0.0
        self.frame_idx += 1

        rust_map = {
            "U-FNO + FGMRES (90K)": ("ufno_fgmres", sweeps, None, True),
            "One-Shot U-FNO + BiCGSTAB": ("oneshot_bicgstab", sweeps, None, True),
            "GMRES": ("gmres", sweeps, None, True),
            "BiCGSTAB": ("bicgstab", sweeps, None, True),
            "Anderson (m=5)": ("anderson", sweeps, None, False),
            "Source Iteration": ("source_iter", sweeps, None, False),
            "Reference (60 sw)": ("gmres", 60, 1e-6, False),
        }

        if self.rust_cuda is not None and self.backend_var.get().startswith("Rust") and mode in rust_map:
            r_method, r_sw, r_tol, allow_warm = rust_map[mode]
            init_np = None
            if allow_warm and self.warm_var.get() and self.rad.shape == (1, self.D, 3, self.H, self.W) and float(self.rad.abs().max().item()) > 0.0:
                init_np = np.ascontiguousarray(self.rad[0].detach().cpu().numpy(), dtype=np.float32)
            rad_np, used_sw, rel_res, _k_ms, _hist = self.rust_cuda.solve(
                r_method, *self._scene_numpy(), self.D, r_sw, r_tol, float(phase), init_np
            )
            self.rad = torch.from_numpy(rad_np).unsqueeze(0).to(self.device)
            return float(rel_res), int(used_sw), "Rust+CUDA"

        if isinstance(self.engine, CudaRadiativeTransport2D):
            self.engine.set_angle_offset(phase)

        if mode == "Direct 1-Bounce":
            self.rad = self.engine.primary_emission(self.scene)
            rel_res = float((self.engine.residual(self.rad, self.scene).norm() / (self.rad.norm() + 1e-8)).item())
            used_sw = 1
        elif mode == "Reference (60 sw)":
            res = solve_gmres(self.engine, self.scene, max_sweeps=60, tol=1e-6)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "Source Iteration":
            res = solve_source_iteration(self.engine, self.scene, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "Anderson (m=5)":
            res = solve_anderson(self.engine, self.scene, history=5, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "BiCGSTAB":
            res = solve_bicgstab(self.engine, self.scene, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "GMRES":
            res = solve_gmres(self.engine, self.scene, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "NLO V3 (65K)" and self.v3_model is not None and self.D == 16:
            if self.warm_var.get() and self.rad.shape == (1, self.D, 3, self.H, self.W):
                self.rad, rel_res = step_warm_neural(self.engine, self.v3_model, self.scene, self.rad, sweeps=sweeps)
                used_sw = sweeps
            else:
                res = solve_v3_iterative(self.engine, self.v3_model, self.scene, max_sweeps=sweeps, tol=None)
                self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        else:
            if self.ufno_model is not None:
                res = solve_fgmres(self.engine, self.ufno_model, self.scene, max_sweeps=sweeps, tol=None)
            else:
                res = solve_gmres(self.engine, self.scene, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        btag = "CUDA" if isinstance(self.engine, CudaRadiativeTransport2D) else "PyTorch"
        return float(rel_res), int(used_sw), btag

    def _mc_orbit_cam(self) -> McCameraConfig:
        look = np.array([0.0, -0.02, 0.25], dtype=np.float32)
        dist = 1.19
        yr = math.radians(float(self.yaw_var.get()))
        pr = math.radians(float(self.pitch_var.get()))
        pos = (
            float(look[0] - dist * math.sin(yr) * math.cos(pr)),
            float(look[1] - dist * math.sin(pr)),
            float(look[2] - dist * math.cos(yr) * math.cos(pr)),
        )
        return McCameraConfig(pos=pos, look_at=(0.0, -0.02, 0.25), fov_deg=72.0)

    def step_once_image(self) -> tuple[np.ndarray, str]:
        """Execute one live frame for the active Studio Mode and return `(512x512x3 uint8, hud_text)`."""
        t0 = time.perf_counter()
        smode = self.studio_mode_var.get()
        exp = float(self.exp_var.get())

        if smode == "3D Volumetric + InvOpt":
            self._ensure_vol3d()
            if self.vol3d_solver is None or self.vol3d_sc is None:
                return np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8), "3D solver unavailable"
            g = self.vol3d_grid
            pg = float(self.g_var.get())
            sol = self.vol3d_sc.solid[0, 0].numpy().astype(np.float32)
            alb = self.vol3d_sc.albedo[0].numpy().astype(np.float32)
            wem = self.vol3d_sc.wall_emission[0].numpy().astype(np.float32)
            sa = self.vol3d_sc.sigma_a[0].numpy().astype(np.float32)
            ss = self.vol3d_sc.sigma_s[0].numpy().astype(np.float32)
            vem = self.vol3d_sc.vol_emission[0].numpy().astype(np.float32)
            sweeps = max(4, int(self.sweeps_var.get()))
            rad_np, used_sw, rel_res, _kms, _ = self.vol3d_solver.solve(
                "gmres", sol, alb, wem, sa, ss, vem, pg, self.vol3d_dirs, sweeps, 1e-4, 0.0,
            )
            self.vol3d_rad = rad_np
            rgb_small = _render_vol3d_orbit(
                sol, alb, wem, vem, sa, ss, rad_np,
                float(self.yaw_var.get()), float(self.pitch_var.get()), exp, res=128,
            )
            img = Image.fromarray(rgb_small, mode="RGB").resize((self.canvas_size, self.canvas_size), Image.Resampling.BILINEAR)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)
            hud = (
                f"Mode   : 3D Volumetric Grid ({g}^3 D={self.vol3d_dirs})\n"
                f"Orbit  : yaw={float(self.yaw_var.get()):+.1f} pitch={float(self.pitch_var.get()):+.1f}\n"
                f"Sweeps : {used_sw} | RelRes: {rel_res:.2e}\n"
                f"Frame  : {dt_ms:.1f} ms ({fps:.1f} FPS)\n"
                f"{self.inverse_note}"
            )
            return np.asarray(img, dtype=np.uint8), hud

        if smode == "3D Continuous MC + Online NRC":
            pname = self.mc_preset_var.get()
            lscale = float(self.mc_light_var.get())
            if self.mc_nrc is None and nlo_rs is not None and self.device.type == "cuda":
                self.mc_nrc = nlo_rs.RustMcNrcSolver3D(2048, self.mc_res, self.mc_res, 42, 0)
            if self.mc_nrc is None:
                return np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8), "CUDA MC+NRC unavailable"
            if self.mc_scene_key != (pname, lscale):
                sc_mc = preset_mc_scene(pname)
                lights_mod = sc_mc.lights.copy()
                lights_mod[:, 13:16] *= lscale
                self.mc_scene = McSceneArrays(
                    walls=sc_mc.walls, boxes=sc_mc.boxes, spheres=sc_mc.spheres, lights=lights_mod, medium=sc_mc.medium,
                )
                self.mc_nrc.set_scene(
                    self.mc_scene.walls, self.mc_scene.boxes, self.mc_scene.spheres, self.mc_scene.lights, self.mc_scene.medium,
                )
                if self.mc_scene_key is None or self.mc_scene_key[0] != pname:
                    self.mc_nrc.reset(101, -4.0)
                self.mc_scene_key = (pname, lscale)

            cam = self._mc_orbit_cam()
            self.frame_idx += 1
            spp = max(1, min(4, int(self.sweeps_var.get()) // 2))
            if self.mc_nrc_on_var.get():
                osteps = int(self.mc_steps_var.get())
                tr_ms = 0.0
                if osteps > 0:
                    tr_ms = self.mc_nrc.step_online_n(
                        osteps, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0,
                        2048, 0.012, 0.005, 1e-4, 0.92, 5000 + self.frame_idx * 19, False, True, True,
                    )
                hdr, rn_ms = self.mc_nrc.render_with_nrc(
                    cam.pos, cam.look_at, cam.up, cam.fov_deg, self.mc_res, self.mc_res,
                    spp, 0, 1000 + self.frame_idx, False, True,
                )
                k_ms = tr_ms + rn_ms
                m_tag = f"Online NRC ({osteps}upd + {spp}spp)"
            else:
                hdr, k_ms = self.mc_nrc.render_pure_mc(
                    cam.pos, cam.look_at, cam.up, cam.fov_deg, self.mc_res, self.mc_res,
                    spp, 12, 1000 + self.frame_idx,
                )
                m_tag = f"Pure MC 12-bounce ({spp}spp)"
            self.mc_hdr = hdr
            rgb_mc = hdr_to_srgb_uint8(hdr, exposure=exp)
            img = Image.fromarray(rgb_mc, mode="RGB").resize((self.canvas_size, self.canvas_size), Image.Resampling.BILINEAR)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)
            hud = (
                f"Mode   : {m_tag} @ {self.mc_res}^2\n"
                f"Scene  : {pname} (pwr={lscale:.2f}x)\n"
                f"Orbit  : yaw={float(self.yaw_var.get()):+.1f} pitch={float(self.pitch_var.get()):+.1f}\n"
                f"Kernel : {k_ms:.2f} ms | Frame: {dt_ms:.1f} ms ({fps:.1f} FPS)"
            )
            return np.asarray(img, dtype=np.uint8), hud

        if smode == "Game-Scale BVH GI (HD + SVGF + ReSTIR)":
            fam = self.game_family_var.get()
            lscale = float(self.mc_light_var.get())
            if self.game_gi is None and nlo_rs is not None and self.device.type == "cuda":
                self.game_gi = nlo_rs.RustGameGiEngine(2048, 1280, 720, 42)
            if self.game_gi is None:
                return np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8), "CUDA GameGI unavailable"
            if self.game_scene_key != fam:
                self.game_gi.set_preset(fam, seed=9500)
                self.game_gi.reset_all(101, -4.0)
                bpos, blook, bfov = self.game_gi.default_camera()
                self.game_cam_base = (np.asarray(bpos, dtype=np.float32), np.asarray(blook, dtype=np.float32), float(bfov))
                self.game_scene_key = fam
                self.game_light_scale = -1.0
            if abs(self.game_light_scale - lscale) > 1e-4:
                self.game_gi.update_lighting(light_scale=lscale, sun_scale=lscale)
                self.game_light_scale = lscale

            bpos, blook, bfov = self.game_cam_base
            rel = bpos - blook
            dist = float(np.linalg.norm(rel))
            base_yaw = math.atan2(float(rel[0]), float(rel[2]))
            base_pitch = math.asin(max(-0.95, min(0.95, float(rel[1]) / max(dist, 1e-4))))
            yaw = base_yaw + math.radians(float(self.yaw_var.get()))
            pitch = max(-1.2, min(1.2, base_pitch + math.radians(float(self.pitch_var.get()))))
            cam_pos = [
                float(blook[0]) + dist * math.cos(pitch) * math.sin(yaw),
                float(blook[1]) + dist * math.sin(pitch),
                float(blook[2]) + dist * math.cos(pitch) * math.cos(yaw),
            ]
            self.frame_idx += 1
            gw, gh = 640, 360
            gi_mode = 1 if self.game_hyb_var.get() else 0
            osteps = min(6, int(self.mc_steps_var.get()))
            nrc_on = self.mc_nrc_on_var.get()
            hdr, gstats = self.game_gi.render_frame(
                cam_pos, blook.tolist(), fov_deg=bfov, width=gw, height=gh,
                gi_mode=gi_mode, use_restir=bool(self.game_restir_var.get()),
                use_svgf=bool(self.game_svgf_var.get()), use_nrc=nrc_on,
                train_steps=(osteps if nrc_on else 0), train_rays=2048,
                lr=0.018, ema_decay=0.90, profile_stages=False, seed=7000 + self.frame_idx,
            )
            self.game_hdr = hdr
            rgb_g = aces_tonemap(hdr, exposure=exp)
            img = Image.fromarray(rgb_g, mode="RGB").resize((self.canvas_size, self.canvas_size), Image.Resampling.BILINEAR)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)
            gtag = "Hyb1B" if gi_mode == 1 else "ZeroInd"
            hud = (
                f"Mode   : BVH2+ReSTIR+HashNRC+SVGF ({gtag})\n"
                f"Scene  : {fam} ({self.game_gi.tri_count()} tris, pwr={lscale:.2f}x) @ {gw}x{gh}\n"
                f"Flags  : NRC={'ON' if nrc_on else 'OFF'} ReSTIR={'ON' if self.game_restir_var.get() else 'OFF'} SVGF={'ON' if self.game_svgf_var.get() else 'OFF'}\n"
                f"GPU    : {gstats['total_ms']:.2f} ms | Frame: {dt_ms:.1f} ms ({fps:.1f} FPS)"
            )
            return np.asarray(img, dtype=np.uint8), hud

        if smode == "AAA PBR + 1M-Tri TLAS + Split-Lobe WMMA GI":
            fam = self.aaa_family_var.get()
            lscale = float(self.mc_light_var.get())
            aw, ah = 640, 360
            if self.aaa_gi is None and nlo_rs is not None and hasattr(nlo_rs, "RustAaaGiEngine") and self.device.type == "cuda":
                self.aaa_gi = nlo_rs.RustAaaGiEngine(0)
            if self.aaa_gi is None:
                return np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8), "CUDA AAA GI unavailable"
            if self.aaa_scene_key != fam:
                self.aaa_gi.set_preset(fam, seed=11000, width=aw, height=ah)
                bpos, blook, bfov = self.aaa_gi.default_camera()
                self.aaa_cam_base = (np.asarray(bpos, dtype=np.float32), np.asarray(blook, dtype=np.float32), float(bfov))
                self.aaa_scene_key = fam
                self.aaa_light_scale = -1.0
                self.aaa_sim_t = 0.0
            if abs(self.aaa_light_scale - lscale) > 1e-4:
                self.aaa_gi.update_lighting(light_scale=lscale, sun_scale=lscale)
                self.aaa_light_scale = lscale
            if fam in ("SkinnedArena", "TexturedVilla", "ObjMuseum", "BunnyTeapotGallery", "CrytekSponza"):
                self.aaa_sim_t += 0.04
                self.aaa_gi.animate_scene(self.aaa_sim_t)

            bpos, blook, bfov = self.aaa_cam_base
            rel = bpos - blook
            dist = float(np.linalg.norm(rel))
            base_yaw = math.atan2(float(rel[0]), float(rel[2]))
            base_pitch = math.asin(max(-0.95, min(0.95, float(rel[1]) / max(dist, 1e-4))))
            yaw = base_yaw + math.radians(float(self.yaw_var.get()))
            pitch = max(-1.2, min(1.2, base_pitch + math.radians(float(self.pitch_var.get()))))
            cam_pos = [
                float(blook[0]) + dist * math.cos(pitch) * math.sin(yaw),
                float(blook[1]) + dist * math.sin(pitch),
                float(blook[2]) + dist * math.cos(pitch) * math.cos(yaw),
            ]
            self.frame_idx += 1
            mode_str = self.aaa_mode_var.get()
            mode_map = {
                "ZeroInd": 0,
                "Hyb1B": 1,
                "SplitLobe": 2,
                "ReSTIR_GI": 3,
                "NbsrfAdaptive": 4,
                "NbsrfFullSpec": 5,
                "CvNbsrfPcss": 6,
            }
            gi_mode = mode_map.get(mode_str, 6)
            nrc_on = self.mc_nrc_on_var.get()
            osteps = min(4, max(1, int(self.mc_steps_var.get()))) if nrc_on else 0
            acfg = AaaRenderConfig(
                gi_mode=gi_mode,
                use_restir=bool(self.game_restir_var.get()),
                use_svgf=bool(self.game_svgf_var.get()),
                use_nrc=nrc_on,
                train_steps=osteps,
                profile_stages=False,
            )
            hdr, astats = self.aaa_gi.render_frame(
                cam_pos, blook.tolist(), fov_deg=bfov, seed=8000 + self.frame_idx, **acfg.as_kwargs(),
            )
            self.aaa_hdr = hdr
            rgb_a = aces_tonemap(hdr, exposure=exp)
            img = Image.fromarray(rgb_a, mode="RGB").resize((self.canvas_size, self.canvas_size), Image.Resampling.BILINEAR)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 0.1)
            hud = (
                f"Mode   : AAA TLAS+PBR+WMMA+DualSVGF ({mode_str})\n"
                f"Scene  : {fam} ({self.aaa_gi.effective_tri_count():,} eff tris) @ {aw}x{ah}\n"
                f"GPU    : {astats['total_ms']:.2f} ms | Frame: {dt_ms:.1f} ms ({fps:.1f} FPS)"
            )
            return np.asarray(img, dtype=np.uint8), hud

        rel_res, used_sw, backend_tag = self._solve_frame()
        mode = self.solver_var.get()

        rgb = render_scene_rgb_uint8(self.engine, self.rad, self.scene, exposure=exp)
        if self.aa_var.get() and mode != "Reference (60 sw)":
            f = rgb.astype(np.float32)
            if self.accum_rgb is None or self.accum_rgb.shape != f.shape:
                self.accum_rgb = f
            else:
                self.accum_rgb = 0.30 * f + 0.70 * self.accum_rgb
            disp_rgb = np.clip(self.accum_rgb, 0, 255).astype(np.uint8)
        else:
            disp_rgb = rgb

        img = Image.fromarray(disp_rgb, mode="RGB").resize((self.canvas_size, self.canvas_size), Image.Resampling.BILINEAR)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(dt_ms, 0.1)
        scene_label = self.active_preset or f"test_{TEST_SEEDS[self.seed_idx]}"
        g_tag = "" if "g=" in scene_label else f" (g={self.scene.phase_g:.2f})"
        hud = (
            f"Backend: {backend_tag} {self.H}x{self.W} D={self.D}\n"
            f"Scene  : {scene_label}{g_tag}\n"
            f"Sweeps : {used_sw} | RelRes: {rel_res:.2e}\n"
            f"Frame  : {dt_ms:.1f} ms ({fps:.1f} FPS)\n"
            f"{self.inverse_note}"
        )
        return np.asarray(img, dtype=np.uint8), hud

    def _tick(self) -> None:
        disp, hud = self.step_once_image()
        img = Image.fromarray(disp, mode="RGB")
        self.photo_ref = ImageTk.PhotoImage(image=img)
        self.canvas.itemconfig(self.canvas_img_id, image=self.photo_ref)
        self.hud_var.set(hud)
        self.root.after(1, self._tick)

    def run(self) -> None:
        self._tick()
        self.root.mainloop()
