import math
import torch

from nlo.model.fast_v3 import (
    FastLightOptimizerV3,
    prepare_scene_cache,
    solve_v3_iterative,
    solve_v3_precond_anderson,
)
from nlo.physics.scene import generate_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_v3_parameter_count_under_70k():
    m = FastLightOptimizerV3(num_dirs=16, base_width=16).to(DEVICE)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert 1_000 < n_params < 70_000, f"Unexpected param count: {n_params}"


def test_v3_zero_residual_fixed_point():
    eng = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    m = FastLightOptimizerV3(num_dirs=16, base_width=16).to(DEVICE).eval()
    sc = generate_scene(seed=1000, height=64, width=64, channels=3, device=DEVICE)
    cache = prepare_scene_cache(eng, sc)
    zeros = torch.zeros((1, 16, 3, 64, 64), device=DEVICE)
    with torch.no_grad():
        out = m(zeros, zeros, zeros, cache)
    assert out.abs().max().item() == 0.0


def test_v3_scale_and_channel_equivariance():
    eng = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    m = FastLightOptimizerV3(num_dirs=16, base_width=16).to(DEVICE).eval()
    sc = generate_scene(seed=1002, height=64, width=64, channels=3, device=DEVICE)
    cache = prepare_scene_cache(eng, sc)
    gen = torch.Generator(device=DEVICE).manual_seed(31)
    rc = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    rp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    dp = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)

    alpha = 88.4
    with torch.no_grad():
        o1 = m(rc, rp, dp, cache)
        o2 = m(alpha * rc, alpha * rp, alpha * dp, cache)
    rel_err = (o2 - alpha * o1).norm() / (alpha * o1.norm() + 1e-8)
    assert rel_err.item() < 1e-4

    perm = [2, 0, 1]
    sc_p = SceneFields(
        solid=sc.solid,
        albedo=sc.albedo[:, perm],
        wall_emission=sc.wall_emission[:, perm],
        sigma_a=sc.sigma_a[:, perm],
        sigma_s=sc.sigma_s[:, perm],
        vol_emission=sc.vol_emission[:, perm],
        phase_g=sc.phase_g,
    )
    cache_p = prepare_scene_cache(eng, sc_p)
    with torch.no_grad():
        op = m(rc[:, :, perm], rp[:, :, perm], dp[:, :, perm], cache_p)
    assert (op - o1[:, :, perm]).abs().max().item() < 1e-5


def test_v3_precond_anderson_known_homogeneous_equilibrium():
    H, W, D, C = 32, 32, 16, 1
    eng = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)
    m = FastLightOptimizerV3(num_dirs=D, base_width=16).to(DEVICE).eval()
    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_a = torch.full((1, C, H, W), 0.35, device=DEVICE)
    sigma_s = torch.full((1, C, H, W), 0.65, device=DEVICE)
    vol_emit = torch.full((1, C, H, W), 0.70, device=DEVICE)
    sc = SceneFields(solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit)

    res = solve_v3_precond_anderson(eng, m, sc, history=4, max_sweeps=50, tol=1e-5)
    center = res.radiance[0, :, 0, H // 2, W // 2].mean().item()
    assert math.isclose(center, 2.0, rel_tol=2e-2), f"Center {center} != 2.0"
    assert res.rel_residual < 1e-4
