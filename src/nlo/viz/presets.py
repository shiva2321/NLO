"""Resolution-independent showcase scenes for interactive Global Illumination + Participating Media."""

from __future__ import annotations

import torch

from nlo.physics.transport import SceneFields


PRESET_NAMES = (
    "Cornell Box + Fog",
    "God-Rays Slit Chamber (g=0.65)",
    "High-Albedo Labyrinth",
    "Dual-Lamp Inverse Arena",
)


def _blank_room(height: int, width: int, device: torch.device | str) -> SceneFields:
    solid = torch.zeros((1, 1, height, width), dtype=torch.float32, device=device)
    solid[:, :, :2, :] = 1.0
    solid[:, :, -2:, :] = 1.0
    solid[:, :, :, :2] = 1.0
    solid[:, :, :, -2:] = 1.0
    albedo = torch.full((1, 3, height, width), 0.78, dtype=torch.float32, device=device)
    return SceneFields(
        solid=solid,
        albedo=albedo,
        wall_emission=torch.zeros((1, 3, height, width), dtype=torch.float32, device=device),
        sigma_a=torch.zeros((1, 3, height, width), dtype=torch.float32, device=device),
        sigma_s=torch.zeros((1, 3, height, width), dtype=torch.float32, device=device),
        vol_emission=torch.zeros((1, 3, height, width), dtype=torch.float32, device=device),
        phase_g=0.0,
    )


def _add_fog_blob(
    sc: SceneFields,
    cy_frac: float,
    cx_frac: float,
    rad_frac: float,
    density: float,
    scat_alb: float = 0.88,
) -> None:
    _, _, H, W = sc.solid.shape
    dev = sc.solid.device
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32, device=dev),
        torch.arange(W, dtype=torch.float32, device=dev),
        indexing="ij",
    )
    cy = cy_frac * H
    cx = cx_frac * W
    rad = max(4.0, rad_frac * min(H, W))
    blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (rad * rad)).view(1, 1, H, W)
    sig_t = density * blob
    sc.sigma_s += sig_t * scat_alb
    sc.sigma_a += sig_t * (1.0 - scat_alb)


def build_preset_scene(name: str, height: int = 64, width: int = 64, device: torch.device | str = "cuda") -> SceneFields:
    """Build a named showcase scene scaled cleanly to (height, width)."""
    sc = _blank_room(height, width, device)
    H, W = height, width

    if name == "Cornell Box + Fog":
        sc.albedo[0, :, :, :2] = torch.tensor([0.92, 0.22, 0.18], device=device).view(3, 1, 1)
        sc.albedo[0, :, :, -2:] = torch.tensor([0.18, 0.42, 0.92], device=device).view(3, 1, 1)
        # Warm ceiling strip light
        x0, x1 = int(0.36 * W), int(0.64 * W)
        sc.wall_emission[0, :, :2, x0:x1] = torch.tensor([4.8, 3.9, 2.8], device=device).view(3, 1, 1)
        # Central floating solid block + fog halo
        y0, y1 = int(0.45 * H), int(0.72 * H)
        bx0, bx1 = int(0.38 * W), int(0.62 * W)
        sc.solid[:, :, y0:y1, bx0:bx1] = 1.0
        sc.albedo[0, :, y0:y1, bx0:bx1] = torch.tensor([0.82, 0.80, 0.76], device=device).view(3, 1, 1)
        _add_fog_blob(sc, 0.34, 0.50, 0.22, density=0.14 * (64.0 / H), scat_alb=0.90)
        return sc

    if name == "God-Rays Slit Chamber (g=0.65)":
        sc.phase_g = 0.65
        sc.albedo[:] = 0.65
        # Bright emitter strip behind left baffle wall
        sc.wall_emission[0, :, int(0.15 * H) : int(0.85 * H), :2] = torch.tensor([6.5, 5.4, 3.6], device=device).view(3, 1, 1)
        bx0, bx1 = int(0.24 * W), int(0.30 * W)
        sc.solid[:, :, 2:-2, bx0:bx1] = 1.0
        # Carve 3 diagonal-height slits to produce collimated god rays
        for f0, f1 in [(0.18, 0.28), (0.45, 0.56), (0.72, 0.82)]:
            sc.solid[:, :, int(f0 * H) : int(f1 * H), bx0:bx1] = 0.0
        # Uniform thin haze in right room to reveal scattering shafts
        haze = 0.06 * (64.0 / H)
        sc.sigma_s[:, :, :, bx1:] = haze * 0.92
        sc.sigma_a[:, :, :, bx1:] = haze * 0.08
        _add_fog_blob(sc, 0.55, 0.68, 0.22, density=0.10 * (64.0 / H), scat_alb=0.92)
        return sc

    if name == "High-Albedo Labyrinth":
        sc.albedo[:] = 0.90
        # Colorful alternating baffles forcing multi-bounce around corners
        b1x0, b1x1 = int(0.30 * W), int(0.35 * W)
        b2x0, b2x1 = int(0.62 * W), int(0.67 * W)
        sc.solid[:, :, 2 : int(0.72 * H), b1x0:b1x1] = 1.0
        sc.albedo[0, :, 2 : int(0.72 * H), b1x0:b1x1] = torch.tensor([0.92, 0.40, 0.25], device=device).view(3, 1, 1)
        sc.solid[:, :, int(0.28 * H) : H - 2, b2x0:b2x1] = 1.0
        sc.albedo[0, :, int(0.28 * H) : H - 2, b2x0:b2x1] = torch.tensor([0.25, 0.55, 0.92], device=device).view(3, 1, 1)
        # Warm glowing lamp in top-left corner
        ly0, ly1 = int(0.10 * H), int(0.20 * H)
        lx0, lx1 = int(0.10 * W), int(0.20 * W)
        sc.vol_emission[0, :, ly0:ly1, lx0:lx1] = torch.tensor([5.5, 4.2, 2.4], device=device).view(3, 1, 1)
        _add_fog_blob(sc, 0.50, 0.48, 0.25, density=0.09 * (64.0 / H), scat_alb=0.90)
        return sc

    if name == "Dual-Lamp Inverse Arena":
        sc.albedo[0, :, :, :2] = torch.tensor([0.85, 0.65, 0.55], device=device).view(3, 1, 1)
        sc.albedo[0, :, :, -2:] = torch.tensor([0.55, 0.65, 0.85], device=device).view(3, 1, 1)
        # Central partial pillar
        sc.solid[:, :, int(0.40 * H) : int(0.62 * H), int(0.44 * W) : int(0.56 * W)] = 1.0
        # Two lamps (top-left & bottom-right)
        sc.vol_emission[0, :, int(0.14 * H) : int(0.22 * H), int(0.14 * W) : int(0.22 * W)] = torch.tensor([3.0, 3.0, 3.0], device=device).view(3, 1, 1)
        sc.vol_emission[0, :, int(0.78 * H) : int(0.86 * H), int(0.78 * W) : int(0.86 * W)] = torch.tensor([3.0, 3.0, 3.0], device=device).view(3, 1, 1)
        _add_fog_blob(sc, 0.50, 0.50, 0.30, density=0.11 * (64.0 / H), scat_alb=0.88)
        return sc

    raise ValueError(f"Unknown preset: {name}")
