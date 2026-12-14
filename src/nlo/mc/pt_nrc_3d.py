"""Continuous 3D Monte Carlo scene generator, PyTorch NRC twin, and tonemapping helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_SEEDS_MC = range(7000, 7200)
VAL_SEEDS_MC = range(7500, 7525)
TEST_SEEDS_MC = range(8000, 8025)


@dataclass
class McCameraConfig:
    pos: tuple[float, float, float] = (0.0, -0.02, -0.94)
    look_at: tuple[float, float, float] = (0.0, -0.02, 0.25)
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    fov_deg: float = 72.0


@dataclass
class McSceneArrays:
    walls: np.ndarray     # (6, 11) float32
    boxes: np.ndarray     # (B, 19) float32
    spheres: np.ndarray   # (S, 15) float32
    lights: np.ndarray    # (L, 16) float32
    medium: np.ndarray    # (12,) float32


def pack_material(
    albedo: tuple[float, float, float],
    spec_albedo: tuple[float, float, float] = (0.04, 0.04, 0.04),
    roughness: float = 0.9,
    spec_frac: float = 0.0,
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    return np.array(
        [
            albedo[0], albedo[1], albedo[2],
            spec_albedo[0], spec_albedo[1], spec_albedo[2],
            float(roughness),
            float(spec_frac),
            emission[0], emission[1], emission[2],
        ],
        dtype=np.float32,
    )


def pack_box(
    center: tuple[float, float, float],
    half: tuple[float, float, float],
    yaw_rad: float,
    mat: np.ndarray,
) -> np.ndarray:
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    head = np.array([center[0], center[1], center[2], half[0], half[1], half[2], cy, sy], dtype=np.float32)
    return np.concatenate([head, mat]).astype(np.float32)


def pack_sphere(
    center: tuple[float, float, float],
    radius: float,
    mat: np.ndarray,
) -> np.ndarray:
    head = np.array([center[0], center[1], center[2], float(radius)], dtype=np.float32)
    return np.concatenate([head, mat]).astype(np.float32)


def pack_light(
    corner: tuple[float, float, float],
    u: tuple[float, float, float],
    v: tuple[float, float, float],
    emission: tuple[float, float, float],
) -> np.ndarray:
    u_a = np.array(u, dtype=np.float64)
    v_a = np.array(v, dtype=np.float64)
    cr = np.cross(u_a, v_a)
    area = float(max(np.linalg.norm(cr), 1e-8))
    n = (cr / area).astype(np.float32)
    return np.array(
        [
            corner[0], corner[1], corner[2],
            u[0], u[1], u[2],
            v[0], v[1], v[2],
            float(n[0]), float(n[1]), float(n[2]),
            area,
            emission[0], emission[1], emission[2],
        ],
        dtype=np.float32,
    )


def pack_medium(
    enabled: bool = False,
    min_pt: tuple[float, float, float] = (-0.85, -0.85, -0.25),
    max_pt: tuple[float, float, float] = (0.85, 0.65, 0.85),
    sigma_s: tuple[float, float, float] = (0.32, 0.34, 0.36),
    sigma_t: float = 0.40,
    phase_g: float = 0.45,
) -> np.ndarray:
    return np.array(
        [
            1.0 if enabled else 0.0,
            min_pt[0], min_pt[1], min_pt[2],
            max_pt[0], max_pt[1], max_pt[2],
            sigma_s[0], sigma_s[1], sigma_s[2],
            float(sigma_t), float(phase_g),
        ],
        dtype=np.float32,
    )


def generate_mc_scene(seed: int, force_fog: bool | None = None) -> McSceneArrays:
    """Procedurally generate a closed continuous 3D scene with multi-bounce GI, glossy objects, & optional fog."""
    rng = np.random.default_rng(int(seed))

    left_pal = [
        (0.86, 0.17, 0.14),
        (0.85, 0.42, 0.14),
        (0.22, 0.72, 0.30),
        (0.76, 0.22, 0.62),
    ]
    right_pal = [
        (0.16, 0.36, 0.88),
        (0.16, 0.68, 0.72),
        (0.82, 0.68, 0.18),
        (0.24, 0.28, 0.85),
    ]
    lc = left_pal[int(rng.integers(0, len(left_pal)))]
    rc = right_pal[int(rng.integers(0, len(right_pal)))]
    wall_alb = float(rng.uniform(0.70, 0.88))
    white = pack_material((wall_alb, wall_alb * 0.98, wall_alb * 0.95))
    back_w = pack_material((0.35, 0.35, 0.37))
    walls = np.stack([
        pack_material(lc),
        pack_material(rc),
        white,
        white,
        back_w,
        white,
    ]).astype(np.float32)

    boxes = []
    n_boxes = int(rng.integers(2, 5))
    for i in range(n_boxes):
        hx = float(rng.uniform(0.15, 0.28))
        hy = float(rng.uniform(0.22, 0.50))
        hz = float(rng.uniform(0.15, 0.28))
        cx = float(rng.uniform(-0.62 + hx, 0.62 - hx))
        cy = -1.0 + hy if i < 2 else float(rng.uniform(-0.45, 0.35))
        cz = float(rng.uniform(-0.18 + hz * 0.5, 0.68 - hz * 0.5))
        yaw = float(rng.uniform(-0.8, 0.8))
        col = tuple(float(v) for v in rng.uniform(0.45, 0.86, size=3))
        if rng.random() < 0.45:
            spec_c = tuple(float(v) for v in rng.uniform(0.75, 0.95, size=3))
            mat = pack_material(col, spec_c, float(rng.uniform(0.10, 0.35)), float(rng.uniform(0.25, 0.60)))
        else:
            mat = pack_material(col)
        boxes.append(pack_box((cx, cy, cz), (hx, hy, hz), yaw, mat))

    spheres = []
    n_sph = int(rng.integers(1, 3))
    for _ in range(n_sph):
        rad = float(rng.uniform(0.14, 0.25))
        cx = float(rng.uniform(-0.52, 0.52))
        cy = float(rng.uniform(-0.70 + rad, 0.28))
        cz = float(rng.uniform(0.0, 0.58))
        col = tuple(float(v) for v in rng.uniform(0.20, 0.85, size=3))
        if rng.random() < 0.65:
            spec_c = tuple(float(v) for v in rng.uniform(0.80, 0.96, size=3))
            mat = pack_material(col, spec_c, float(rng.uniform(0.08, 0.28)), float(rng.uniform(0.35, 0.70)))
        else:
            mat = pack_material(col)
        spheres.append(pack_sphere((cx, cy, cz), rad, mat))

    # Primary ceiling/side area lights + optional recessed cove bounce light
    lights = []
    lx0 = float(rng.uniform(-0.45, -0.15))
    lw = float(rng.uniform(0.38, 0.62))
    lz0 = float(rng.uniform(-0.08, 0.20))
    ld = float(rng.uniform(0.36, 0.56))
    tint = rng.uniform(0.75, 1.25, size=3)
    pwr = float(rng.uniform(10.0, 18.0))
    lights.append(
        pack_light(
            (lx0, 0.992, lz0),
            (lw, 0.0, 0.0),
            (0.0, 0.0, ld),
            (float(pwr * tint[0]), float(pwr * tint[1]), float(pwr * tint[2])),
        )
    )
    if rng.random() < 0.4:
        pwr2 = float(rng.uniform(5.0, 10.0))
        c2 = rng.uniform(0.6, 1.3, size=3)
        side = -0.992 if rng.random() < 0.5 else 0.992
        ux = 0.0
        u_dir = (0.0, 0.40, 0.0)
        v_dir = (0.0, 0.0, 0.40 if side < 0 else -0.40)
        lights.append(
            pack_light(
                (side, float(rng.uniform(0.1, 0.4)), float(rng.uniform(-0.1, 0.3))),
                u_dir if side < 0 else (0.0, 0.40, 0.0),
                v_dir,
                (float(pwr2 * c2[0]), float(pwr2 * c2[1]), float(pwr2 * c2[2])),
            )
        )
        _ = ux

    with_fog = force_fog if force_fog is not None else (rng.random() < 0.6)
    if with_fog:
        st = float(rng.uniform(0.22, 0.55))
        omg = float(rng.uniform(0.84, 0.95))
        ss_tint = rng.uniform(0.92, 1.0, size=3)
        ss = tuple(float(st * omg * c) for c in ss_tint)
        med = pack_medium(
            True,
            (-0.88, -0.88, float(rng.uniform(-0.35, 0.05))),
            (0.88, 0.72, 0.88),
            ss,
            st,
            float(rng.uniform(0.0, 0.65)),
        )
    else:
        med = pack_medium(False)

    return McSceneArrays(
        walls=walls,
        boxes=np.stack(boxes).astype(np.float32),
        spheres=np.stack(spheres).astype(np.float32),
        lights=np.stack(lights).astype(np.float32),
        medium=med,
    )


def preset_mc_scene(name: str = "Cornell Continuous + Fog") -> McSceneArrays:
    if name == "Cornell Specular + Indirect Cove":
        white = pack_material((0.78, 0.76, 0.72))
        walls = np.stack([
            pack_material((0.88, 0.20, 0.16)),
            pack_material((0.18, 0.40, 0.90)),
            white,
            white,
            pack_material((0.30, 0.30, 0.32)),
            white,
        ]).astype(np.float32)
        boxes = np.stack([
            pack_box((-0.36, -0.58, 0.28), (0.24, 0.42, 0.24), 0.38, pack_material((0.76, 0.72, 0.66), (0.88, 0.84, 0.80), 0.18, 0.40)),
            pack_box((0.40, -0.74, -0.10), (0.22, 0.26, 0.22), -0.45, pack_material((0.80, 0.70, 0.58))),
        ]).astype(np.float32)
        spheres = np.stack([
            pack_sphere((0.20, -0.16, 0.34), 0.23, pack_material((0.20, 0.72, 0.70), (0.94, 0.95, 0.96), 0.10, 0.65)),
        ]).astype(np.float32)
        lights = np.stack([
            pack_light((-0.26, 0.992, 0.05), (0.52, 0.0, 0.0), (0.0, 0.0, 0.46), (14.5, 12.0, 8.8)),
        ]).astype(np.float32)
        med = pack_medium(False)
        return McSceneArrays(walls=walls, boxes=boxes, spheres=spheres, lights=lights, medium=med)

    # Default: Cornell Continuous + Fog
    white = pack_material((0.74, 0.72, 0.69))
    walls = np.stack([
        pack_material((0.86, 0.16, 0.14)),
        pack_material((0.16, 0.36, 0.88)),
        white,
        white,
        pack_material((0.32, 0.32, 0.34)),
        white,
    ]).astype(np.float32)
    boxes = np.stack([
        pack_box((-0.36, -0.58, 0.28), (0.24, 0.42, 0.24), 0.38, pack_material((0.76, 0.72, 0.64), (0.85, 0.82, 0.78), 0.22, 0.35)),
        pack_box((0.42, -0.74, -0.10), (0.22, 0.26, 0.22), -0.42, pack_material((0.78, 0.68, 0.56))),
    ]).astype(np.float32)
    spheres = np.stack([
        pack_sphere((0.22, -0.18, 0.32), 0.24, pack_material((0.18, 0.72, 0.68), (0.92, 0.94, 0.95), 0.14, 0.55)),
    ]).astype(np.float32)
    lights = np.stack([
        pack_light((-0.28, 0.992, 0.05), (0.56, 0.0, 0.0), (0.0, 0.0, 0.48), (14.0, 11.5, 8.2)),
    ]).astype(np.float32)
    med = pack_medium(True, (-0.85, -0.85, -0.25), (0.85, 0.65, 0.85), (0.34, 0.35, 0.37), 0.40, 0.45)
    return McSceneArrays(walls=walls, boxes=boxes, spheres=spheres, lights=lights, medium=med)


def hdr_to_srgb_uint8(hdr: np.ndarray, exposure: float = 1.1) -> np.ndarray:
    """ACES filmic curve + sRGB gamma encode from linear HDR (H, W, 3) float32."""
    x = np.clip(hdr * float(exposure), 0.0, None)
    num = x * (2.51 * x + 0.03)
    den = x * (2.43 * x + 0.59) + 0.14
    aces = np.clip(num / np.maximum(den, 1e-6), 0.0, 1.0)
    srgb = np.power(aces, 1.0 / 2.2)
    return np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


class TorchNrcModel(nn.Module):
    """Exact PyTorch architectural twin of CUDA Online NRC (multi-res 3D grid + Fourier + 4x64 MLP)."""

    def __init__(self):
        super().__init__()
        self.g0 = nn.Parameter(torch.empty(1, 4, 6, 6, 6).uniform_(-1e-3, 1e-3))
        self.g1 = nn.Parameter(torch.empty(1, 4, 12, 12, 12).uniform_(-1e-3, 1e-3))
        self.g2 = nn.Parameter(torch.empty(1, 4, 24, 24, 24).uniform_(-1e-3, 1e-3))
        self.l0 = nn.Linear(48, 32)
        self.l1 = nn.Linear(32, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 3)
        nn.init.constant_(self.l3.bias, -2.0)

    def forward(
        self,
        pos: torch.Tensor,
        wo: torch.Tensor,
        normal: torch.Tensor,
        alb: torch.Tensor,
        rough: torch.Tensor,
        is_med: torch.Tensor,
    ) -> torch.Tensor:
        pts = pos.clamp(-1.0, 1.0).view(1, 1, 1, -1, 3)
        # align_corners=True maps [-1, 1] corners cleanly to [0, G-1]
        feats = []
        for g in (self.g0, self.g1, self.g2):
            samp = F.grid_sample(g, pts, mode="bilinear", padding_mode="border", align_corners=True)
            feats.append(samp.view(4, -1).transpose(0, 1))
        fourier = []
        for k in range(4):
            freq = math.pi * float(1 << k)
            fourier.append(torch.sin(freq * pos))
            fourier.append(torch.cos(freq * pos))
        abs_dot = (normal * wo).sum(dim=-1, keepdim=True).abs()
        ones = torch.ones_like(rough)
        x = torch.cat(
            feats + fourier + [wo, normal, rough, is_med, abs_dot, pos[:, 0:1] * 0.5, pos[:, 1:2] * 0.5, ones],
            dim=-1,
        )
        h = F.leaky_relu(self.l0(x), 0.01)
        h = F.leaky_relu(self.l1(h), 0.01)
        h = F.leaky_relu(self.l2(h), 0.01)
        return F.softplus(self.l3(h)) * alb
