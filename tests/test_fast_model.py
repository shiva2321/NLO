import math
import torch

from nlo.model.fast_optimizer_net import (
    FastLightOptimizerV2,
    solve_fast_neural_iterative,
    solve_neural_precond_anderson,
)
from nlo.physics.scene import generate_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_fast_v2_parameter_count_under_100k():
    model = FastLightOptimizerV2(num_dirs=16, base_width=16).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 1_000 < n_params < 100_000, f"Unexpected param count: {n_params}"


def test_fast_v2_zero_residual_fixed_point():
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    model = FastLightOptimizerV2(num_dirs=16, base_width=16).to(DEVICE).eval()
    scene = generate_scene(seed=1000, height=64, width=64, channels=3, device=DEVICE)
    zeros = torch.zeros((1, 16, 3, 64, 64), device=DEVICE)
    with torch.no_grad():
        delta = model(zeros, zeros, zeros, scene, engine=engine)
    assert delta.abs().max().item() == 0.0


def test_fast_v2_scale_equivariance():
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    model = FastLightOptimizerV2(num_dirs=16, base_width=16).to(DEVICE).eval()
    scene = generate_scene(seed=1002, height=64, width=64, channels=3, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(13)
    rc = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    rp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    dp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    alpha = 42.5
    with torch.no_grad():
        o1 = model(rc, rp, dp, scene, engine=engine)
        o2 = model(alpha * rc, alpha * rp, alpha * dp, scene, engine=engine)
    rel_err = (o2 - alpha * o1).norm() / (alpha * o1.norm() + 1e-8)
    assert rel_err.item() < 1e-4, f"Scale equivariance failed: {rel_err.item()}"


def test_fast_v2_channel_equivariance():
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    model = FastLightOptimizerV2(num_dirs=16, base_width=16).to(DEVICE).eval()
    scene = generate_scene(seed=1003, height=64, width=64, channels=3, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(17)
    rc = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    rp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    dp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    perm = [1, 2, 0]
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
        o1 = model(rc, rp, dp, scene, engine=engine)
        o2 = model(rc[:, :, perm], rp[:, :, perm], dp[:, :, perm], scene_p, engine=engine)
    assert (o2 - o1[:, :, perm]).abs().max().item() < 1e-5


def test_precond_anderson_solves_known_homogeneous_medium():
    """Even with untrained weights, preconditioned Anderson solves exact equilibrium I = q_v / sigma_a."""
    H, W, D, C = 32, 32, 16, 1
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)
    model = FastLightOptimizerV2(num_dirs=D, base_width=16).to(DEVICE).eval()

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_a = torch.full((1, C, H, W), 0.35, device=DEVICE)
    sigma_s = torch.full((1, C, H, W), 0.65, device=DEVICE)
    vol_emit = torch.full((1, C, H, W), 0.70, device=DEVICE)
    scene = SceneFields(solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit)

    res = solve_neural_precond_anderson(engine, model, scene, history=4, max_sweeps=60, tol=1e-5)
    center = res.radiance[0, :, 0, H // 2, W // 2].mean().item()
    assert math.isclose(center, 2.0, rel_tol=2e-2), f"Center {center} != 2.0"
    assert res.rel_residual < 1e-4
