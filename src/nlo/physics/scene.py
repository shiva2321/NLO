"""Deterministic procedural 2D scene generator with disjoint train/val/test seed splits."""

from __future__ import annotations

import torch
from nlo.physics.transport import SceneFields

TRAIN_SEEDS = range(0, 1000)
VAL_SEEDS = range(1000, 1100)
TEST_SEEDS = range(2000, 2100)

TRAIN_SEEDS_DENSE = range(5000, 5500)
VAL_SEEDS_DENSE = range(5500, 5525)
TEST_SEEDS_DENSE = range(6000, 6025)


def generate_scene(
    seed: int,
    height: int = 64,
    width: int = 64,
    channels: int = 3,
    device: torch.device | str = "cpu",
    high_albedo: bool = True,
) -> SceneFields:
    """Generate a deterministic 2D coupled room + participating media scene from `seed`."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    solid = torch.zeros((1, 1, height, width), dtype=torch.float32)
    albedo = torch.zeros((1, channels, height, width), dtype=torch.float32)
    wall_emission = torch.zeros((1, channels, height, width), dtype=torch.float32)
    sigma_a = torch.zeros((1, channels, height, width), dtype=torch.float32)
    sigma_s = torch.zeros((1, channels, height, width), dtype=torch.float32)
    vol_emission = torch.zeros((1, channels, height, width), dtype=torch.float32)

    # Outer 2-cell walls
    solid[:, :, :2, :] = 1.0
    solid[:, :, -2:, :] = 1.0
    solid[:, :, :, :2] = 1.0
    solid[:, :, :, -2:] = 1.0

    # Cornell-box style colored walls + random neutral tint
    base_alb = 0.75 if high_albedo else 0.45
    albedo[:, :, :, :] = base_alb + 0.17 * torch.rand((1, channels, 1, 1), generator=gen)
    # Left wall warm/red tint, right wall cool/blue tint with randomized saturation
    left_color = torch.tensor([0.92, 0.25, 0.20]) if channels == 3 else torch.full((channels,), 0.85)
    right_color = torch.tensor([0.20, 0.40, 0.92]) if channels == 3 else torch.full((channels,), 0.85)
    if torch.rand((1,), generator=gen).item() < 0.7:
        albedo[0, :, :, :2] = left_color.view(channels, 1, 1)
        albedo[0, :, :, -2:] = right_color.view(channels, 1, 1)

    # 2 to 5 solid obstacles (boxes / partial walls >= 3 cells thick so zero corner leak)
    n_obs = int(torch.randint(2, 6, (1,), generator=gen).item())
    for _ in range(n_obs):
        oh = int(torch.randint(4, max(6, height // 3), (1,), generator=gen).item())
        ow = int(torch.randint(4, max(6, width // 3), (1,), generator=gen).item())
        oy = int(torch.randint(4, height - oh - 4, (1,), generator=gen).item())
        ox = int(torch.randint(4, width - ow - 4, (1,), generator=gen).item())
        solid[0, 0, oy : oy + oh, ox : ox + ow] = 1.0
        obs_alb = (0.35 + 0.57 * torch.rand((channels, 1, 1), generator=gen))
        albedo[0, :, oy : oy + oh, ox : ox + ow] = obs_alb

    # 1 to 3 heterogeneous participating media blobs (fog/smoke clouds)
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    n_clouds = int(torch.randint(1, 4, (1,), generator=gen).item())
    for _ in range(n_clouds):
        cy = float(torch.rand((1,), generator=gen).item() * (height - 16) + 8)
        cx = float(torch.rand((1,), generator=gen).item() * (width - 16) + 8)
        rad = float(torch.rand((1,), generator=gen).item() * (min(height, width) * 0.22) + 6.0)
        dist2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / (rad * rad)
        blob = torch.exp(-dist2).view(1, 1, height, width)

        density = float(torch.rand((1,), generator=gen).item() * 0.28 + 0.04)
        scat_albedo = float(torch.rand((1,), generator=gen).item() * 0.35 + 0.60)  # 0.60..0.95
        tint = 0.8 + 0.2 * torch.rand((1, channels, 1, 1), generator=gen)
        sig_t_blob = density * blob * tint
        sigma_s += sig_t_blob * scat_albedo
        sigma_a += sig_t_blob * (1.0 - scat_albedo)

    # 1 to 3 area light sources (either volumetric lamps in air or emissive wall patches)
    n_lights = int(torch.randint(1, 4, (1,), generator=gen).item())
    for idx in range(n_lights):
        color = 0.7 + 0.6 * torch.rand((channels,), generator=gen)
        power = float(torch.rand((1,), generator=gen).item() * 4.0 + 1.5)
        if idx == 0 and torch.rand((1,), generator=gen).item() < 0.5:
            # Ceiling area strip light
            lw = int(torch.randint(max(3, width // 8), max(4, width // 4) + 1, (1,), generator=gen).item())
            lx = int(torch.randint(4, max(5, width - lw - 4), (1,), generator=gen).item())
            wall_emission[0, :, :2, lx : lx + lw] = (color * power).view(channels, 1, 1)
        else:
            # Volumetric glowing lamp placed in non-solid region (carving air if needed)
            lr = int(torch.randint(2, 4, (1,), generator=gen).item())
            ly = int(torch.randint(6, height - 6 - lr, (1,), generator=gen).item())
            lx = int(torch.randint(6, width - 6 - lr, (1,), generator=gen).item())
            solid[0, 0, ly : ly + lr, lx : lx + lr] = 0.0
            vol_emission[0, :, ly : ly + lr, lx : lx + lr] = (color * power).view(channels, 1, 1)

    phase_g = float((torch.rand((1,), generator=gen).item() - 0.3) * 0.5)  # [-0.15, 0.35]

    dev = torch.device(device)
    return SceneFields(
        solid=solid.to(dev),
        albedo=(albedo * solid).to(dev),
        wall_emission=(wall_emission * solid).to(dev),
        sigma_a=(sigma_a * (1.0 - solid)).to(dev),
        sigma_s=(sigma_s * (1.0 - solid)).to(dev),
        vol_emission=(vol_emission * (1.0 - solid)).to(dev),
        phase_g=phase_g,
    )


def generate_batch(
    seeds: list[int] | range,
    height: int = 64,
    width: int = 64,
    channels: int = 3,
    device: torch.device | str = "cpu",
    high_albedo: bool = True,
) -> SceneFields:
    """Stack multiple deterministic scenes along batch dimension (phase_g averaged or 0.0)."""
    scenes = [generate_scene(s, height=height, width=width, channels=channels, device=device, high_albedo=high_albedo) for s in seeds]
    return SceneFields(
        solid=torch.cat([s.solid for s in scenes], dim=0),
        albedo=torch.cat([s.albedo for s in scenes], dim=0),
        wall_emission=torch.cat([s.wall_emission for s in scenes], dim=0),
        sigma_a=torch.cat([s.sigma_a for s in scenes], dim=0),
        sigma_s=torch.cat([s.sigma_s for s in scenes], dim=0),
        vol_emission=torch.cat([s.vol_emission for s in scenes], dim=0),
        phase_g=0.0,
    )


def generate_dense_scene(
    seed: int,
    height: int = 64,
    width: int = 64,
    channels: int = 3,
    device: torch.device | str = "cpu",
) -> SceneFields:
    """Deterministic optically thick, high-albedo closed participating-media 2D scene."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    solid = torch.zeros((1, 1, height, width), dtype=torch.float32)
    solid[:, :, :2, :] = 1.0
    solid[:, :, -2:, :] = 1.0
    solid[:, :, :, :2] = 1.0
    solid[:, :, :, -2:] = 1.0

    albedo = torch.full((1, channels, height, width), 0.94, dtype=torch.float32) + 0.04 * torch.rand(
        (1, channels, 1, 1), generator=gen
    )
    wall_emission = torch.zeros((1, channels, height, width), dtype=torch.float32)
    vol_emission = torch.zeros((1, channels, height, width), dtype=torch.float32)

    n_obs = int(torch.randint(2, 5, (1,), generator=gen).item())
    for _ in range(n_obs):
        oh = int(torch.randint(6, max(8, height // 3), (1,), generator=gen).item())
        ow = int(torch.randint(6, max(8, width // 3), (1,), generator=gen).item())
        oy = int(torch.randint(4, max(5, height - oh - 4), (1,), generator=gen).item())
        ox = int(torch.randint(4, max(5, width - ow - 4), (1,), generator=gen).item())
        solid[0, 0, oy : oy + oh, ox : ox + ow] = 1.0
        albedo[0, :, oy : oy + oh, ox : ox + ow] = 0.90 + 0.08 * torch.rand((channels, 1, 1), generator=gen)

    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    res_scale = 64.0 / float(min(height, width))
    base_dens = float(0.18 + 0.14 * torch.rand((1,), generator=gen).item()) * res_scale
    base_om = float(0.97 + 0.025 * torch.rand((1,), generator=gen).item())
    sigma_s = torch.full((1, channels, height, width), base_dens * base_om, dtype=torch.float32)
    sigma_a = torch.full((1, channels, height, width), base_dens * (1.0 - base_om), dtype=torch.float32)

    for _ in range(3):
        cy = float(torch.rand((1,), generator=gen).item() * (height - 12) + 6)
        cx = float(torch.rand((1,), generator=gen).item() * (width - 12) + 6)
        rad = float(torch.rand((1,), generator=gen).item() * (min(height, width) * 0.25) + 6.0)
        blob = torch.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (rad * rad))).view(1, 1, height, width)
        dens = float(0.35 + 0.45 * torch.rand((1,), generator=gen).item()) * res_scale
        om = float(0.96 + 0.03 * torch.rand((1,), generator=gen).item())
        tint = 0.85 + 0.15 * torch.rand((1, channels, 1, 1), generator=gen)
        sigma_s += dens * blob * tint * om
        sigma_a += dens * blob * tint * (1.0 - om)

    for _ in range(2):
        ly = int(torch.randint(6, max(7, height - 10), (1,), generator=gen).item())
        lx = int(torch.randint(6, max(7, width - 10), (1,), generator=gen).item())
        solid[0, 0, ly : ly + 3, lx : lx + 3] = 0.0
        vol_emission[0, :, ly : ly + 3, lx : lx + 3] = 1.5 + 3.0 * torch.rand((channels, 1, 1), generator=gen)

    phase_g = float(0.10 + 0.45 * torch.rand((1,), generator=gen).item())
    dev = torch.device(device)
    return SceneFields(
        solid=solid.to(dev),
        albedo=(albedo * solid).to(dev),
        wall_emission=(wall_emission * solid).to(dev),
        sigma_a=(sigma_a * (1.0 - solid)).to(dev),
        sigma_s=(sigma_s * (1.0 - solid)).to(dev),
        vol_emission=(vol_emission * (1.0 - solid)).to(dev),
        phase_g=phase_g,
    )
