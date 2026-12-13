import math
import torch
import pytest

from nlo.physics.transport import RadiativeTransport2D, SceneFields
from nlo.physics.scene import generate_scene, TRAIN_SEEDS, VAL_SEEDS, TEST_SEEDS


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _solve_reference(engine: RadiativeTransport2D, scene: SceneFields, max_iters: int = 400, tol: float = 1e-6):
    rad = torch.zeros(
        (scene.solid.shape[0], engine.num_dirs, scene.channels, engine.height, engine.width),
        device=scene.solid.device,
        dtype=scene.solid.dtype,
    )
    for _ in range(max_iters):
        nxt = engine.step_source_iteration(rad, scene)
        diff = (nxt - rad).norm() / (nxt.norm() + 1e-8)
        rad = nxt
        if diff.item() < tol:
            break
    return rad


def test_beer_lambert_exponential_decay():
    """Pure absorber with fixed emitting left wall follows exp(-sigma_a * x)."""
    H, W, D, C = 32, 48, 8, 1
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    solid[:, :, :, 0] = 1.0  # left emitting wall at x=0
    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit[:, :, :, 0] = 1.0

    sigma_a_val = 0.25
    sigma_a = torch.full((1, C, H, W), sigma_a_val, device=DEVICE)
    sigma_s = torch.zeros((1, C, H, W), device=DEVICE)
    vol_emit = torch.zeros((1, C, H, W), device=DEVICE)

    scene = SceneFields(
        solid=solid,
        albedo=albedo,
        wall_emission=wall_emit,
        sigma_a=sigma_a,
        sigma_s=sigma_s,
        vol_emission=vol_emit,
    )
    rad = torch.zeros((1, D, C, H, W), device=DEVICE)
    rad = engine.step_source_iteration(rad, scene)

    # Direction 0 is +x (theta = 0): ray from x -> x-1 -> ... hits wall at x=0 in x steps.
    # For x in [1..30] at middle row y=16, segment attenuation from step m=1..x-1 is exp(-sigma_a * (x - 1)).
    row = H // 2
    for x in range(2, 25):
        observed = rad[0, 0, 0, row, x].item()
        expected = math.exp(-sigma_a_val * (x - 1))
        assert math.isclose(observed, expected, rel_tol=1e-4, abs_tol=1e-5), (
            f"At x={x}: observed={observed}, expected={expected}"
        )


def test_homogeneous_medium_equilibrium_matches_q_over_sigma_a():
    """Uniform absorbing+scattering medium converges to I* = q_v / sigma_a in deep interior."""
    H, W, D, C = 48, 48, 16, 1
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)

    sigma_a_val = 0.30
    sigma_s_val = 0.70  # high scattering albedo = 0.7
    q_val = 0.90        # exact equilibrium = 0.90 / 0.30 = 3.0
    sigma_a = torch.full((1, C, H, W), sigma_a_val, device=DEVICE)
    sigma_s = torch.full((1, C, H, W), sigma_s_val, device=DEVICE)
    vol_emit = torch.full((1, C, H, W), q_val, device=DEVICE)

    scene = SceneFields(
        solid=solid,
        albedo=albedo,
        wall_emission=wall_emit,
        sigma_a=sigma_a,
        sigma_s=sigma_s,
        vol_emission=vol_emit,
    )
    rad = _solve_reference(engine, scene, max_iters=250, tol=1e-7)
    center_val = rad[0, :, 0, H // 2, W // 2].mean().item()
    assert math.isclose(center_val, q_val / sigma_a_val, rel_tol=5e-3), (
        f"Center radiance {center_val} != analytical {q_val / sigma_a_val}"
    )


def test_white_furnace_coupled_surface_and_heterogeneous_media():
    """Kirchhoff-balanced box with spatially varying albedo + fog holds I == L0 everywhere."""
    H, W, D, C = 40, 40, 16, 3
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    solid[:, :, :2, :] = 1.0
    solid[:, :, -2:, :] = 1.0
    solid[:, :, :, :2] = 1.0
    solid[:, :, :, -2:] = 1.0
    # Interior solid obstacle
    solid[:, :, 14:22, 16:24] = 1.0

    gen = torch.Generator(device=DEVICE).manual_seed(42)
    L0 = torch.tensor([1.0, 0.6, 0.3], device=DEVICE).view(1, C, 1, 1)
    albedo = torch.rand((1, C, H, W), generator=gen, device=DEVICE) * 0.85
    wall_emit = (1.0 - albedo) * L0

    sigma_a = 0.05 + 0.3 * torch.rand((1, C, H, W), generator=gen, device=DEVICE)
    sigma_s = 0.4 * torch.rand((1, C, H, W), generator=gen, device=DEVICE)
    vol_emit = sigma_a * L0

    scene = SceneFields(
        solid=solid,
        albedo=albedo,
        wall_emission=wall_emit,
        sigma_a=sigma_a,
        sigma_s=sigma_s,
        vol_emission=vol_emit,
    )
    # Test fixed-point property directly at I = L0 (exposed wall faces receive L0 from open air)
    rad_L0 = L0.view(1, 1, C, 1, 1).expand(1, D, C, H, W).clone()
    exposed = engine._exposed_mask(solid)
    rad_L0 = rad_L0 * torch.where(solid.unsqueeze(1) > 0.5, exposed, torch.ones_like(exposed))
    res = engine.residual(rad_L0, scene)
    air_res = res * (1.0 - solid.unsqueeze(1))
    max_err = air_res.abs().max().item()
    assert max_err < 1e-4, f"White furnace residual non-zero: {max_err}"


def test_opaque_wall_zero_leakage():
    """Light trapped inside a 2-cell-thick sealed wall box must not leak outside."""
    H, W, D, C = 32, 32, 16, 1
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    # Sealed box around [10:22, 10:22] with 2-cell thick walls
    solid[:, :, 8:24, 8:10] = 1.0
    solid[:, :, 8:24, 22:24] = 1.0
    solid[:, :, 8:10, 8:24] = 1.0
    solid[:, :, 22:24, 8:24] = 1.0

    albedo = torch.full((1, C, H, W), 0.7, device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_a = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_s = torch.zeros((1, C, H, W), device=DEVICE)
    vol_emit = torch.zeros((1, C, H, W), device=DEVICE)
    # Bright emitter strictly inside box
    vol_emit[:, :, 14:18, 14:18] = 10.0

    scene = SceneFields(solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit)
    rad = _solve_reference(engine, scene, max_iters=60, tol=1e-6)

    inside_max = rad[:, :, :, 11:21, 11:21].max().item()
    outside_top = rad[:, :, :, :7, :].max().item()
    outside_bottom = rad[:, :, :, 25:, :].max().item()
    outside_left = rad[:, :, :, :, :7].max().item()
    outside_right = rad[:, :, :, :, 25:].max().item()
    outside_max = max(outside_top, outside_bottom, outside_left, outside_right)

    assert inside_max > 1.0, f"Expected bright interior, got {inside_max}"
    assert outside_max == 0.0, f"Light leaked outside sealed wall box: {outside_max}"


def test_rgb_color_bleeding():
    """White light reflecting off a pure-red wall sends zero G/B indirect light."""
    H, W, D, C = 32, 32, 16, 3
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    solid[:, :, :2, :] = 1.0   # top pure red reflector
    solid[:, :, -2:, :] = 1.0  # bottom black absorber

    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    albedo[:, 0, :2, :] = 0.9  # red only

    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit[:, :, 12:14, :] = 0.0
    # Put a white volumetric lamp at middle of room
    vol_emit = torch.zeros((1, C, H, W), device=DEVICE)
    vol_emit[:, :, 14:18, 14:18] = 5.0
    sigma_a = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_s = torch.zeros((1, C, H, W), device=DEVICE)

    scene = SceneFields(solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit)
    rad1 = engine.step_source_iteration(torch.zeros((1, D, C, H, W), device=DEVICE), scene)
    rad2 = engine.step_source_iteration(rad1, scene)
    indirect = (rad2 - rad1).clamp(min=0.0)

    red_bounce = indirect[:, :, 0, 4:10, :].mean().item()
    green_bounce = indirect[:, :, 1, 4:10, :].max().item()
    blue_bounce = indirect[:, :, 2, 4:10, :].max().item()

    assert red_bounce > 1e-2, f"Expected red color bleed, got {red_bounce}"
    assert green_bounce == 0.0 and blue_bounce == 0.0, (
        f"Non-red bleed detected: G={green_bounce}, B={blue_bounce}"
    )


def test_scene_generator_disjoint_and_deterministic():
    assert set(TRAIN_SEEDS).isdisjoint(set(VAL_SEEDS))
    assert set(TRAIN_SEEDS).isdisjoint(set(TEST_SEEDS))
    assert set(VAL_SEEDS).isdisjoint(set(TEST_SEEDS))

    s1 = generate_scene(seed=2000, height=64, width=64, channels=3, device=DEVICE)
    s2 = generate_scene(seed=2000, height=64, width=64, channels=3, device=DEVICE)
    s3 = generate_scene(seed=2001, height=64, width=64, channels=3, device=DEVICE)

    assert torch.equal(s1.solid, s2.solid)
    assert torch.equal(s1.vol_emission, s2.vol_emission)
    assert not torch.equal(s1.solid, s3.solid)


def test_transport_sweep_autograd_matches_finite_differences():
    """Verify FastSweep custom adjoint gradient matches finite differences on scene radiation."""
    H, W, D, C = 24, 24, 8, 2
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)
    scene = generate_scene(seed=1005, height=H, width=W, channels=C, device=DEVICE)
    scene.phase_g = 0.0

    gen = torch.Generator(device=DEVICE).manual_seed(11)
    rad = (torch.rand((1, D, C, H, W), generator=gen, device=DEVICE) * 0.5).requires_grad_(True)
    weights = torch.randn((1, D, C, H, W), generator=gen, device=DEVICE)

    out = engine.step_source_iteration(rad, scene)
    loss = (out * weights).sum()
    loss.backward()
    analytic_grad = rad.grad.detach()

    # Check random entries with central finite differences (linear in rad -> eps=0.5 avoids float32 cancellation)
    eps = 0.5
    for idx_pos in [(0, 0, 0, 10, 10), (0, 3, 1, 12, 14), (0, 5, 0, 15, 8)]:
        delta = torch.zeros_like(rad)
        delta[idx_pos] = eps
        with torch.no_grad():
            lp = (engine.step_source_iteration(rad.detach() + delta, scene) * weights).sum().item()
            lm = (engine.step_source_iteration(rad.detach() - delta, scene) * weights).sum().item()
        fd = (lp - lm) / (2.0 * eps)
        ag = analytic_grad[idx_pos].item()
        assert math.isclose(ag, fd, rel_tol=1e-3, abs_tol=1e-4), f"Grad mismatch at {idx_pos}: {ag} vs {fd}"
