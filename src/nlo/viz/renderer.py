"""Tone-mapped 2D Global Illumination + Participating Media rendering & warm-start stepping."""

from __future__ import annotations

import numpy as np
import torch

from nlo.model.fast_v3 import FastLightOptimizerV3, prepare_scene_cache
from nlo.physics.transport import RadiativeTransport2D, SceneFields


def render_scene_rgb_uint8(
    engine: RadiativeTransport2D,
    rad: torch.Tensor,
    scene: SceneFields,
    exposure: float = 1.2,
    gamma: float = 2.2,
) -> np.ndarray:
    """Render radiance field + wall surface reflectance into an sRGB uint8 (H, W, 3) array."""
    with torch.no_grad():
        phi = engine.fluence(rad)  # (B, C, H, W)
        wall_rad, _ = engine.compute_sources(rad, scene)

        # Combine open-air/fog fluence with exposed wall surface emission/reflection
        # Add slight fog scatter glow hint + subtle slate tint on interior walls so obstacles read clearly
        solid = scene.solid[0]  # (1, H, W)
        air_hdr = phi[0] * (1.0 - solid)
        wall_hdr = wall_rad[0] * solid + (scene.albedo[0] * 0.06 + 0.04) * solid
        hdr = (air_hdr + wall_hdr) * exposure

        # Reinhard tone mapping + sRGB gamma
        ldr = hdr / (1.0 + hdr)
        srgb = torch.clamp(ldr, 0.0, 1.0) ** (1.0 / gamma)
        if srgb.shape[0] == 1:
            srgb = srgb.expand(3, -1, -1)
        rgb = (srgb.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
        return rgb


def step_warm_neural(
    engine: RadiativeTransport2D,
    model: FastLightOptimizerV3,
    scene: SceneFields,
    rad_init: torch.Tensor,
    sweeps: int = 2,
    q_norm: float | None = None,
) -> tuple[torch.Tensor, float]:
    """Run `sweeps` iterations of FastLightOptimizerV3 starting from warm `rad_init`."""
    with torch.no_grad():
        cache = prepare_scene_cache(engine, scene)
        rad = rad_init
        r_prev = torch.zeros_like(rad)
        d_prev = torch.zeros_like(rad)
        norm_ref = q_norm or (float(engine.primary_emission(scene).norm().item()) + 1e-8)
        out = rad
        last_rel = 0.0
        for k in range(max(1, sweeps)):
            g = engine.step_source_iteration(rad, scene)
            r_curr = g - rad
            last_rel = float(r_curr.norm().item() / norm_ref)
            if k == sweeps - 1:
                out = g
                break
            delta = model(r_curr, r_prev, d_prev, cache)
            nxt = (g + delta).clamp(min=0.0)
            d_prev = nxt - rad
            r_prev = r_curr
            rad = nxt
            out = g
        return out, last_rel
