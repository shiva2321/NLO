"""Unit and parity tests for native 3D CPU & CUDA adjoint-equilibrium inverse lighting."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import nlo_rs
from nlo.physics.transport_3d import preset_cornell_3d


def _build_3d_lamp_problem(grid: int = 16, num_dirs: int = 18):
    sc = preset_cornell_3d(depth=grid, height=grid, width=grid, device="cpu")
    solid = sc.solid[0, 0].numpy().astype(np.float32)
    albedo = sc.albedo[0].numpy().astype(np.float32)
    wall_emit = np.zeros_like(sc.wall_emission[0].numpy(), dtype=np.float32)
    sigma_a = sc.sigma_a[0].numpy().astype(np.float32)
    sigma_s = sc.sigma_s[0].numpy().astype(np.float32)
    vol_emit = np.zeros_like(sc.vol_emission[0].numpy(), dtype=np.float32)
    phase_g = float(sc.phase_g)

    masks = np.zeros((2, grid, grid, grid), dtype=np.float32)
    masks[0, grid // 3 : 2 * grid // 3, 1, grid // 4 : grid // 2] = 1.0
    for z in range(grid // 3, 2 * grid // 3):
        for y in range(grid // 3, grid // 2):
            for x in range(grid // 2, 3 * grid // 4):
                if solid[z, y, x] < 0.5:
                    masks[1, z, y, x] = 1.0

    true_powers = np.array([[2.8, 1.2, 0.7], [0.9, 2.4, 0.5]], dtype=np.float32)
    tgt_wall = wall_emit.copy()
    tgt_vol = vol_emit.copy()
    for m in range(2):
        for c in range(3):
            e = masks[m] * true_powers[m, c]
            tgt_wall[c] += e * solid
            tgt_vol[c] += e * (1.0 - solid)

    ref_solver = nlo_rs.RustCpuSolver3D(None)
    rad, _sw, _res, _ms, _hist = ref_solver.solve(
        "gmres", solid, albedo, tgt_wall, sigma_a, sigma_s, tgt_vol, phase_g, num_dirs, 60, 1e-6, 0.0,
    )
    target_phi = rad.mean(axis=0).astype(np.float32)
    target_mask = (solid < 0.5).astype(np.float32)
    base_tuple = (solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit, phase_g)
    return base_tuple, masks, true_powers, target_phi, target_mask


def test_3d_inverse_cpu_recovery():
    base_tuple, masks, true_p, target_phi, target_mask = _build_3d_lamp_problem(grid=14, num_dirs=18)
    cpu3 = nlo_rs.RustCpuSolver3D(None)
    init_p = np.full_like(true_p, 0.5)
    pw, rad, hist, ms = cpu3.optimize_lamps(
        *base_tuple, 18, masks, init_p, target_phi, target_mask,
        steps=35, lr=1.0, neumann_steps=12, use_precond=False,
    )
    assert ms > 0.0 and np.all(np.isfinite(rad))
    assert hist[-1] < hist[0] * 1e-3
    assert np.allclose(pw, true_p, rtol=0.04, atol=0.05), f"CPU got {pw}, expected {true_p}"


def test_3d_inverse_cuda_recovery():
    try:
        cu3 = nlo_rs.RustCudaSolver3D(None)
    except RuntimeError:
        pytest.skip("CUDA unavailable")
    base_tuple, masks, true_p, target_phi, target_mask = _build_3d_lamp_problem(grid=16, num_dirs=18)
    init_p = np.full_like(true_p, 0.5)
    pw, rad, hist, ms = cu3.optimize_lamps(
        *base_tuple, 18, masks, init_p, target_phi, target_mask,
        steps=35, lr=1.0, neumann_steps=12, use_precond=False,
    )
    assert ms > 0.0 and np.all(np.isfinite(rad))
    assert hist[-1] < hist[0] * 1e-3
    assert np.allclose(pw, true_p, rtol=0.04, atol=0.05), f"CUDA got {pw}, expected {true_p}"
