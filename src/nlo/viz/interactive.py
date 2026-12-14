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
from nlo.model.fast_v3 import FastLightOptimizerV3, solve_v3_iterative
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import TEST_SEEDS, generate_scene
from nlo.physics.solvers import solve_anderson, solve_bicgstab, solve_source_iteration
from nlo.physics.transport import RadiativeTransport2D, SceneFields
from nlo.viz.presets import PRESET_NAMES, build_preset_scene
from nlo.viz.renderer import render_scene_rgb_uint8, step_warm_neural

try:
    import nlo_rs
except ImportError:
    nlo_rs = None


def _resolve_checkpoint(path: Path, fallback: str) -> Path:
    return path if path.exists() else Path(fallback)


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

        default_solver = "U-FNO + FGMRES (90K)" if self.ufno_model is not None else "NLO V3 (65K)"

        self.root = tk.Tk()
        self.root.title("Neural Light Optimizer Studio — CUDA 128x128 + U-FNO FGMRES + Inverse GI")

        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main_frame, width=self.canvas_size, height=self.canvas_size, bg="black")
        self.canvas.grid(row=0, column=0, rowspan=16, padx=(0, 12))
        self.canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Button-1>", self._on_mouse)
        self.canvas.bind("<B1-Motion>", self._on_mouse)

        ctrl = ttk.Frame(main_frame)
        ctrl.grid(row=0, column=1, sticky="nw")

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

    def _on_mouse(self, event: tk.Event) -> None:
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

    def _tick(self) -> None:
        t0 = time.perf_counter()
        rel_res, used_sw, backend_tag = self._solve_frame()
        mode = self.solver_var.get()

        rgb = render_scene_rgb_uint8(self.engine, self.rad, self.scene, exposure=float(self.exp_var.get()))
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
        self.photo_ref = ImageTk.PhotoImage(image=img)
        self.canvas.itemconfig(self.canvas_img_id, image=self.photo_ref)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(dt_ms, 0.1)
        scene_label = self.active_preset or f"test_{TEST_SEEDS[self.seed_idx]}"
        g_tag = "" if "g=" in scene_label else f" (g={self.scene.phase_g:.2f})"
        self.hud_var.set(
            f"Backend: {backend_tag} {self.H}x{self.W} D={self.D}\n"
            f"Scene  : {scene_label}{g_tag}\n"
            f"Sweeps : {used_sw} | RelRes: {rel_res:.2e}\n"
            f"Frame  : {dt_ms:.1f} ms ({fps:.1f} FPS)\n"
            f"{self.inverse_note}"
        )
        self.root.after(1, self._tick)

    def run(self) -> None:
        self._tick()
        self.root.mainloop()
