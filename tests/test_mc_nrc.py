"""Tests for continuous 3D Monte Carlo Path Tracing + Online Self-Consistent Neural Radiance Cache."""

import numpy as np
import pytest
import torch

from nlo.mc import (
    TEST_SEEDS_MC,
    TRAIN_SEEDS_MC,
    VAL_SEEDS_MC,
    McCameraConfig,
    TorchNrcModel,
    generate_mc_scene,
    hdr_to_srgb_uint8,
    pack_material,
    pack_medium,
    preset_mc_scene,
)


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def test_mc_splits_disjoint_and_torch_nrc_twin_backward():
    assert set(TRAIN_SEEDS_MC).isdisjoint(VAL_SEEDS_MC)
    assert set(TRAIN_SEEDS_MC).isdisjoint(TEST_SEEDS_MC)
    assert set(VAL_SEEDS_MC).isdisjoint(TEST_SEEDS_MC)
    assert len(VAL_SEEDS_MC) >= 20 and len(TEST_SEEDS_MC) >= 20

    import nlo_rs

    solver = nlo_rs.RustMcNrcSolver3D(2048, 128, 128, 42, 0)
    torch_model = TorchNrcModel()
    assert sum(p.numel() for p in torch_model.parameters()) == solver.num_params()

    n = 64
    pos = torch.rand(n, 3) * 1.8 - 0.9
    wo = torch.randn(n, 3)
    wo = wo / wo.norm(dim=-1, keepdim=True)
    normal = torch.tensor([[0.0, 1.0, 0.0]]).expand(n, 3)
    alb = torch.full((n, 3), 0.8)
    rough = torch.full((n, 1), 0.7)
    is_med = torch.zeros((n, 1))
    out = torch_model(pos, wo, normal, alb, rough, is_med)
    assert out.shape == (n, 3) and torch.isfinite(out).all() and (out >= 0).all()
    loss = out.pow(2).mean()
    loss.backward()
    assert torch_model.g2.grad is not None and float(torch_model.g2.grad.abs().max()) > 0.0


def test_mc_white_furnace_and_cpu_cuda_parity():
    import nlo_rs

    solver = nlo_rs.RustMcNrcSolver3D(2048, 128, 128, 42, 0)
    cam = McCameraConfig()

    # Exact White Furnace: a=0.6, Le=1.0 -> I* = 2.5 everywhere
    wall_m = pack_material((0.6, 0.6, 0.6), emission=(1.0, 1.0, 1.0))
    walls = np.tile(wall_m, (6, 1)).astype(np.float32)
    empty_b = np.zeros((0, 19), dtype=np.float32)
    empty_s = np.zeros((0, 15), dtype=np.float32)
    empty_l = np.zeros((0, 16), dtype=np.float32)
    med = pack_medium(False)
    solver.set_scene(walls, empty_b, empty_s, empty_l, med)

    hdr_cu, _ = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 32, 32, 128, 32, 777)
    hdr_cpu, _ = solver.render_pure_mc_cpu(cam.pos, cam.look_at, cam.up, cam.fov_deg, 16, 16, 64, 32, 777)
    assert abs(float(hdr_cu.mean()) - 2.5) < 0.06
    assert abs(float(hdr_cpu.mean()) - 2.5) < 0.08

    # CPU vs CUDA parity on Cornell Continuous + Fog
    sc = preset_mc_scene("Cornell Continuous + Fog")
    solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
    cu_img, _ = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 32, 32, 256, 8, 999)
    cpu_img, _ = solver.render_pure_mc_cpu(cam.pos, cam.look_at, cam.up, cam.fov_deg, 32, 32, 128, 8, 999)
    rel_diff = float(np.sqrt(_mse(cu_img, cpu_img)) / max(1e-6, float(np.sqrt(np.mean(cu_img**2)))))
    assert rel_diff < 0.08
    srgb = hdr_to_srgb_uint8(cu_img)
    assert srgb.shape == (32, 32, 3) and srgb.dtype == np.uint8 and int(srgb.max()) > 100


def test_online_nrc_clears_untrained_blind_and_static_controls():
    import nlo_rs

    solver = nlo_rs.RustMcNrcSolver3D(2048, 128, 128, 42, 0)
    cam = McCameraConfig()

    sc_other = generate_mc_scene(7005, force_fog=False)
    sc_eval = preset_mc_scene("Cornell Specular + Indirect Cove")

    # Render reference on evaluation scene
    solver.set_scene(sc_eval.walls, sc_eval.boxes, sc_eval.spheres, sc_eval.lights, sc_eval.medium)
    ref_hdr, _ = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 64, 64, 512, 12, 2026)
    dir_hdr, _ = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 64, 64, 64, 1, 333)
    gt_ind = np.maximum(ref_hdr - dir_hdr, 0.0)

    # Border diffuse mask avoids central glossy specular bounce sampling diff against direct_only
    mask = np.ones((64, 64, 3), dtype=bool)
    mask[18:54, 16:50, :] = False

    # 1. Untrained control
    solver.reset(101, -4.0)
    untr_hdr, _ = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 64, 64, 64, 0, 333, False, True)

    # 2. Blind-zero control
    solver.reset(101, -4.0)
    solver.step_online_n(48, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, 0.015, 0.004, 1e-4, 0.94, 5000, True, True, True)
    blind_hdr, _ = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 64, 64, 64, 0, 333, True, True)

    # 3. Static wrong-scene control (trained on sc_other, frozen for sc_eval)
    solver.set_scene(sc_other.walls, sc_other.boxes, sc_other.spheres, sc_other.lights, sc_other.medium)
    solver.reset(101, -4.0)
    solver.step_online_n(48, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, 0.015, 0.004, 1e-4, 0.94, 5000, False, True, True)
    solver.set_scene(sc_eval.walls, sc_eval.boxes, sc_eval.spheres, sc_eval.lights, sc_eval.medium)
    static_hdr, _ = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 64, 64, 64, 0, 333, False, True)

    # 4. Live Online Self-Trained NRC on sc_eval (zero precomputed data)
    solver.reset(101, -4.0)
    solver.step_online_n(48, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, 0.015, 0.004, 1e-4, 0.94, 5000, False, True, True)
    onl_hdr, _ = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 64, 64, 64, 0, 333, False, True)

    mse_untr = _mse((untr_hdr - dir_hdr)[mask], gt_ind[mask])
    mse_blind = _mse((blind_hdr - dir_hdr)[mask], gt_ind[mask])
    mse_static = _mse((static_hdr - dir_hdr)[mask], gt_ind[mask])
    mse_onl = _mse((onl_hdr - dir_hdr)[mask], gt_ind[mask])

    assert mse_onl < mse_untr * 0.50
    assert mse_onl < mse_blind * 0.85
    assert mse_onl < mse_static * 0.80
