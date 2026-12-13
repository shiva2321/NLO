import torch
import pytest

from nlo.physics import RadiativeTransport2D, SceneFields, generate_scene
from nlo.model.ufno_fgmres import (
    SpectralLightPreconditioner,
    prepare_ufno_cache,
    solve_gmres,
    solve_fgmres,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_ufno_parameter_budget_and_symmetries():
    """SpectralLightPreconditioner must be <100K params with exact zero, signed-scale, and RGB symmetries."""
    model = SpectralLightPreconditioner().to(DEVICE).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 100_000, f"Expected <100K params, got {n_params}"

    engine = RadiativeTransport2D(24, 24, 16).to(DEVICE)
    scene = generate_scene(101, height=24, width=24, channels=3, device=DEVICE)
    cache = prepare_ufno_cache(engine, scene, model)

    # Zero fixed point
    v_zero = torch.zeros((1, 16, 3, 24, 24), device=DEVICE)
    with torch.no_grad():
        out_zero = model(v_zero, cache)
    assert out_zero.abs().max().item() < 1e-7

    # Exact linear scale equivariance across BOTH positive and negative alphas on signed Krylov residuals
    torch.manual_seed(7)
    v = torch.randn((1, 16, 3, 24, 24), device=DEVICE)
    with torch.no_grad():
        out_base = model(v, cache)
        for alpha in (3.7, -2.4, 0.25, -0.5):
            out_scaled = model(alpha * v, cache)
            rel_err = (out_scaled - alpha * out_base).abs().max().item() / (
                (alpha * out_base).abs().max().item() + 1e-8
            )
            assert rel_err < 1e-4, f"Signed scale equivariance failed for alpha={alpha}: rel_err={rel_err}"

    # Exact RGB permutation equivariance
    perm = torch.tensor([2, 0, 1], device=DEVICE)
    scene_perm = SceneFields(
        solid=scene.solid,
        albedo=scene.albedo[:, perm],
        wall_emission=scene.wall_emission[:, perm],
        sigma_a=scene.sigma_a[:, perm],
        sigma_s=scene.sigma_s[:, perm],
        vol_emission=scene.vol_emission[:, perm],
        phase_g=scene.phase_g,
    )
    cache_perm = prepare_ufno_cache(engine, scene_perm, model)
    with torch.no_grad():
        out_perm = model(v[:, :, perm], cache_perm)
    perm_err = (out_perm - out_base[:, :, perm]).abs().max().item() / (out_base.abs().max().item() + 1e-8)
    assert perm_err < 1e-5, f"RGB permutation equivariance failed: {perm_err}"


def test_ufno_resolution_and_angle_invariance():
    """Exact same weights must run on both (D=16, 64x64) and (D=32, 128x128)."""
    model = SpectralLightPreconditioner().to(DEVICE).eval()

    eng64 = RadiativeTransport2D(64, 64, 16).to(DEVICE)
    sc64 = generate_scene(2000, height=64, width=64, device=DEVICE)
    cache64 = prepare_ufno_cache(eng64, sc64, model)
    v64 = torch.randn((1, 16, 3, 64, 64), device=DEVICE)
    with torch.no_grad():
        out64 = model(v64, cache64)
    assert out64.shape == (1, 16, 3, 64, 64)
    assert torch.isfinite(out64).all()

    eng128 = RadiativeTransport2D(128, 128, 32).to(DEVICE)
    sc128 = generate_scene(2000, height=128, width=128, device=DEVICE)
    cache128 = prepare_ufno_cache(eng128, sc128, model)
    v128 = torch.randn((1, 32, 3, 128, 128), device=DEVICE)
    with torch.no_grad():
        out128 = model(v128, cache128)
    assert out128.shape == (1, 32, 3, 128, 128)
    assert torch.isfinite(out128).all()


def test_gmres_and_fgmres_analytical_furnace_medium():
    """Closed reflective chamber with uniform absorbing+scattering medium converges to I* = q_v / sigma_a = 2.0."""
    H, W, D, C = 24, 24, 16, 1
    engine = RadiativeTransport2D(H, W, D).to(DEVICE)
    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    solid[:, :, :2, :] = 1.0
    solid[:, :, -2:, :] = 1.0
    solid[:, :, :, :2] = 1.0
    solid[:, :, :, -2:] = 1.0

    scene = SceneFields(
        solid=solid,
        albedo=torch.ones((1, C, H, W), device=DEVICE),
        wall_emission=torch.zeros((1, C, H, W), device=DEVICE),
        sigma_a=torch.full((1, C, H, W), 0.5, device=DEVICE),
        sigma_s=torch.full((1, C, H, W), 0.4, device=DEVICE),
        vol_emission=torch.full((1, C, H, W), 1.0, device=DEVICE),
    )
    model = SpectralLightPreconditioner().to(DEVICE).eval()

    res_gmres = solve_gmres(engine, scene, max_sweeps=30, tol=1e-5)
    res_fgmres = solve_fgmres(engine, model, scene, max_sweeps=30, tol=1e-5)

    assert res_gmres.rel_residual < 1e-4
    assert res_fgmres.rel_residual < 1e-4

    interior_gmres = res_gmres.radiance[:, :, :, 3:-3, 3:-3]
    interior_fgmres = res_fgmres.radiance[:, :, :, 3:-3, 3:-3]
    assert (interior_gmres - 2.0).abs().max().item() < 1e-3
    assert (interior_fgmres - 2.0).abs().max().item() < 1e-3


def test_gmres_and_fgmres_monotonic_on_procedural_scene():
    """FGMRES must strictly prevent Krylov divergence even with an untrained nonlinear preconditioner."""
    engine = RadiativeTransport2D(32, 32, 16).to(DEVICE)
    scene = generate_scene(2000, height=32, width=32, device=DEVICE)
    model = SpectralLightPreconditioner().to(DEVICE).eval()

    res_g = solve_gmres(engine, scene, max_sweeps=30, tol=1e-4)
    res_fg = solve_fgmres(engine, model, scene, max_sweeps=30, tol=1e-4)
    res_blind = solve_fgmres(engine, model, scene, max_sweeps=30, tol=1e-4, blind=True)

    assert res_g.rel_residual < 1e-4
    assert res_fg.rel_residual < 1e-4
    assert res_blind.rel_residual < 1e-4

    for hist in (res_g.history_rel_res, res_fg.history_rel_res, res_blind.history_rel_res):
        assert len(hist) >= 2
        for a, b in zip(hist[:-1], hist[1:]):
            assert b <= a + 1e-5, f"Non-monotonic Krylov history: {hist}"
