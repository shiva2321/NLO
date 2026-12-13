import math
import torch

from nlo.model.source_optimizer_net import (
    SourceLightOptimizer,
    solve_source_neural,
    solve_source_neural_anderson,
)
from nlo.physics.scene import generate_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_source_optimizer_parameter_count_under_50k():
    model = SourceLightOptimizer().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 1_000 < n_params < 50_000, f"Expected <50K params, got {n_params}"


def test_source_optimizer_zero_residual_fixed_point():
    model = SourceLightOptimizer(base_width=16).to(DEVICE).eval()
    scene = generate_scene(seed=1000, height=64, width=64, channels=3, device=DEVICE)
    zw = torch.zeros((1, 3, 64, 64), device=DEVICE)
    zv = torch.zeros((1, 16, 3, 64, 64), device=DEVICE)
    with torch.no_grad():
        dw, dv = model(zw, zv, zw, zv, zw, zv, scene)
    assert dw.abs().max().item() == 0.0
    assert dv.abs().max().item() == 0.0


def test_source_optimizer_scale_equivariance():
    model = SourceLightOptimizer(base_width=16).to(DEVICE).eval()
    scene = generate_scene(seed=1002, height=64, width=64, channels=3, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(21)
    rw = torch.randn((1, 3, 64, 64), generator=gen, device=DEVICE)
    rv = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    rwp = torch.randn((1, 3, 64, 64), generator=gen, device=DEVICE)
    rvp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    dwp = torch.randn((1, 3, 64, 64), generator=gen, device=DEVICE)
    dvp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)

    alpha = 73.25
    with torch.no_grad():
        dw1, dv1 = model(rw, rv, rwp, rvp, dwp, dvp, scene)
        dw2, dv2 = model(alpha * rw, alpha * rv, alpha * rwp, alpha * rvp, alpha * dwp, alpha * dvp, scene)

    err_w = (dw2 - alpha * dw1).norm() / (alpha * dw1.norm() + 1e-8)
    err_v = (dv2 - alpha * dv1).norm() / (alpha * dv1.norm() + 1e-8)
    assert err_w.item() < 1e-4 and err_v.item() < 1e-4


def test_source_optimizer_channel_equivariance():
    model = SourceLightOptimizer(base_width=16).to(DEVICE).eval()
    scene = generate_scene(seed=1003, height=64, width=64, channels=3, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(22)
    rw = torch.randn((1, 3, 64, 64), generator=gen, device=DEVICE)
    rv = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    rwp = torch.randn((1, 3, 64, 64), generator=gen, device=DEVICE)
    rvp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    dwp = torch.randn((1, 3, 64, 64), generator=gen, device=DEVICE)
    dvp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)

    perm = [2, 0, 1]
    scene_p = SceneFields(
        solid=scene.solid,
        albedo=scene.albedo[:, perm],
        wall_emission=scene.wall_emission[:, perm],
        sigma_a=scene.sigma_a[:, perm],
        sigma_s=scene.sigma_s[:, perm],
        vol_emission=scene.vol_emission[:, perm],
        phase_g=scene.phase_g,
    )
    with torch.no_grad():
        dw1, dv1 = model(rw, rv, rwp, rvp, dwp, dvp, scene)
        dw2, dv2 = model(
            rw[:, perm], rv[:, :, perm], rwp[:, perm], rvp[:, :, perm], dwp[:, perm], dvp[:, :, perm], scene_p
        )

    assert (dw2 - dw1[:, perm]).abs().max().item() < 1e-5
    assert (dv2 - dv1[:, :, perm]).abs().max().item() < 1e-5


def test_source_solvers_match_known_homogeneous_equilibrium():
    H, W, D, C = 32, 32, 16, 1
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)
    model = SourceLightOptimizer(base_width=16).to(DEVICE).eval()

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_a = torch.full((1, C, H, W), 0.35, device=DEVICE)
    sigma_s = torch.full((1, C, H, W), 0.65, device=DEVICE)
    vol_emit = torch.full((1, C, H, W), 0.70, device=DEVICE)
    scene = SceneFields(solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit)

    res = solve_source_neural_anderson(engine, model, scene, history=4, max_sweeps=50, tol=1e-5)
    center = res.radiance[0, :, 0, H // 2, W // 2].mean().item()
    assert math.isclose(center, 2.0, rel_tol=2e-2), f"Center {center} != 2.0"
    assert res.rel_residual < 1e-4
