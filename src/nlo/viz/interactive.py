"""Real-time interactive 2D Global Illumination + Participating Media sandbox on RTX 3060."""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import torch
from PIL import Image, ImageTk

from nlo.model.fast_v3 import FastLightOptimizerV3, solve_v3_iterative
from nlo.physics.scene import TEST_SEEDS, generate_scene
from nlo.physics.solvers import solve_anderson, solve_source_iteration
from nlo.physics.transport import RadiativeTransport2D, SceneFields
from nlo.viz.renderer import render_scene_rgb_uint8, step_warm_neural


class InteractiveLightApp:
    """Interactive Tkinter RTX 3060 GUI for live lighting, walls, and smoke/fog."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.H = 64
        self.W = 64
        self.D = 16
        self.canvas_size = 512
        self.scale = self.canvas_size // self.H

        self.engine = RadiativeTransport2D(self.H, self.W, self.D, step_size=1.0, dir_chunk=16).to(self.device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        bw = int(ckpt["config"]["base_width"])
        self.model = FastLightOptimizerV3(num_dirs=self.D, base_width=bw).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.seed_idx = 0
        self.scene: SceneFields = generate_scene(TEST_SEEDS[0], self.H, self.W, 3, self.device)
        self.rad = torch.zeros((1, self.D, 3, self.H, self.W), device=self.device)
        self.photo_ref = None

        self.root = tk.Tk()
        self.root.title("Neural Light Optimizer (NLO V3) — Interactive 2D GI + Smoke (RTX 3060)")

        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(main_frame, width=self.canvas_size, height=self.canvas_size, bg="black")
        self.canvas.grid(row=0, column=0, rowspan=12, padx=(0, 12))
        self.canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Button-1>", self._on_mouse)
        self.canvas.bind("<B1-Motion>", self._on_mouse)

        ctrl = ttk.Frame(main_frame)
        ctrl.grid(row=0, column=1, sticky="nw")

        ttk.Label(ctrl, text="Solver Mode", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.solver_var = tk.StringVar(value="NLO V3 (65K)")
        for mode in ["NLO V3 (65K)", "Anderson (m=5)", "Source Iteration", "Direct 1-Bounce", "Reference (60 sw)"]:
            ttk.Radiobutton(ctrl, text=mode, variable=self.solver_var, value=mode).pack(anchor="w")

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=6)
        self.warm_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="Temporal Warm-Start (NLO)", variable=self.warm_var).pack(anchor="w")

        ttk.Label(ctrl, text="Sweeps per Frame").pack(anchor="w", pady=(6, 0))
        self.sweeps_var = tk.IntVar(value=4)
        ttk.Scale(ctrl, from_=2, to=16, variable=self.sweeps_var, orient="horizontal").pack(fill="x")

        ttk.Label(ctrl, text="Exposure").pack(anchor="w", pady=(6, 0))
        self.exp_var = tk.DoubleVar(value=1.2)
        ttk.Scale(ctrl, from_=0.2, to=4.0, variable=self.exp_var, orient="horizontal").pack(fill="x")

        ttk.Separator(ctrl, orient="horizontal").pack(fill="x", pady=6)
        ttk.Label(ctrl, text="Mouse Brush Tool", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.tool_var = tk.StringVar(value="Move/Paint Light")
        for tool in ["Move/Paint Light", "Paint Wall", "Erase Wall", "Paint Fog", "Clear Fog"]:
            ttk.Radiobutton(ctrl, text=tool, variable=self.tool_var, value=tool).pack(anchor="w")

        ttk.Button(ctrl, text="Next Test Scene", command=self._next_scene).pack(fill="x", pady=(10, 4))
        ttk.Button(ctrl, text="Reset Radiance", command=self._reset_rad).pack(fill="x", pady=4)

        self.hud_var = tk.StringVar(value="Initializing...")
        ttk.Label(ctrl, textvariable=self.hud_var, font=("Consolas", 9), justify="left").pack(anchor="w", pady=(10, 0))

    def _next_scene(self) -> None:
        self.seed_idx = (self.seed_idx + 1) % 25
        self.scene = generate_scene(TEST_SEEDS[self.seed_idx], self.H, self.W, 3, self.device)
        self._reset_rad()

    def _reset_rad(self) -> None:
        self.rad.zero_()

    def _on_mouse(self, event: tk.Event) -> None:
        gx = max(2, min(self.W - 3, int(event.x // self.scale)))
        gy = max(2, min(self.H - 3, int(event.y // self.scale)))
        tool = self.tool_var.get()
        r = 2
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
            self.scene.sigma_s[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.24
            self.scene.sigma_a[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.03
        elif tool == "Clear Fog":
            self.scene.sigma_s[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0
            self.scene.sigma_a[:, :, gy - r : gy + r + 1, gx - r : gx + r + 1] = 0.0

    def _tick(self) -> None:
        t0 = time.perf_counter()
        mode = self.solver_var.get()
        sweeps = max(2, int(self.sweeps_var.get()))

        if mode == "Direct 1-Bounce":
            self.rad = self.engine.primary_emission(self.scene)
            rel_res = float((self.engine.residual(self.rad, self.scene).norm() / (self.rad.norm() + 1e-8)).item())
            used_sw = 1
        elif mode == "Reference (60 sw)":
            res = solve_anderson(self.engine, self.scene, history=5, max_sweeps=60, tol=1e-6)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "Source Iteration":
            res = solve_source_iteration(self.engine, self.scene, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        elif mode == "Anderson (m=5)":
            res = solve_anderson(self.engine, self.scene, history=5, max_sweeps=sweeps, tol=None)
            self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps
        else:
            if self.warm_var.get():
                self.rad, rel_res = step_warm_neural(self.engine, self.model, self.scene, self.rad, sweeps=sweeps)
                used_sw = sweeps
            else:
                res = solve_v3_iterative(self.engine, self.model, self.scene, max_sweeps=sweeps, tol=None)
                self.rad, rel_res, used_sw = res.radiance, res.rel_residual, res.sweeps

        rgb = render_scene_rgb_uint8(self.engine, self.rad, self.scene, exposure=float(self.exp_var.get()))
        img = Image.fromarray(rgb, mode="RGB").resize((self.canvas_size, self.canvas_size), Image.Resampling.BILINEAR)
        self.photo_ref = ImageTk.PhotoImage(image=img)
        self.canvas.itemconfig(self.canvas_img_id, image=self.photo_ref)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(dt_ms, 0.1)
        self.hud_var.set(
            f"Device : {self.device}\n"
            f"Scene  : test_{TEST_SEEDS[self.seed_idx]}\n"
            f"Sweeps : {used_sw}\n"
            f"RelRes : {rel_res:.2e}\n"
            f"Frame  : {dt_ms:.1f} ms ({fps:.1f} FPS)"
        )
        self.root.after(1, self._tick)

    def run(self) -> None:
        self._tick()
        self.root.mainloop()
