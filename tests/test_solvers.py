import math
import torch

from nlo.physics.transport import RadiativeTransport2D, SceneFields
from nlo.physics.scene import generate_scene
from nlo.physics.solvers import (
    solve_source_iteration,
    solve_overrelaxed,
    solve_anderson,
    solve_bicgstab,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_all_baselines_match_analytical_homogeneous_equilibrium():
    """All classical baselines must match exact I* = q_v / sigma_a on a known-answer medium."""
    H, W, D, C = 32, 32, 16, 1
    engine = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    solid = torch.zeros((1, 1, H, W), device=DEVICE)
    albedo = torch.zeros((1, C, H, W), device=DEVICE)
    wall_emit = torch.zeros((1, C, H, W), device=DEVICE)
    sigma_a = torch.full((1, C, H, W), 0.35, device=DEVICE)
    sigma_s = torch.full((1, C, H, W), 0.65, device=DEVICE)
    vol_emit = torch.full((1, C, H, W), 0.70, device=DEVICE)  # exact = 2.0
    scene = SceneFields(solid, albedo, wall_emit, sigma_a, sigma_s, vol_emit)

    expected = 2.0
    for name, fn in [
        ("si", lambda: solve_source_iteration(engine, scene, max_sweeps=150, tol=1e-6)),
        ("sor", lambda: solve_overrelaxed(engine, scene, omega=1.2, max_sweeps=150, tol=1e-6)),
        ("anderson", lambda: solve_anderson(engine, scene, history=5, max_sweeps=150, tol=1e-6)),
        ("bicgstab", lambda: solve_bicgstab(engine, scene, max_sweeps=150, tol=1e-6)),
    ]:
        res = fn()
        center = res.radiance[0, :, 0, H // 2, W // 2].mean().item()
        assert math.isclose(center, expected, rel_tol=1e-2), f"{name} gave {center} != {expected}"
        assert res.rel_residual < 1e-4, f"{name} rel_residual too high: {res.rel_residual}"


def test_anderson_and_bicgstab_agree_with_reference_on_heterogeneous_scene():
    """Strong baselines converge to the exact same fixed point on a heterogeneous 2D room+fog scene."""
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    scene = generate_scene(seed=1001, height=64, width=64, channels=3, device=DEVICE)

    ref = solve_source_iteration(engine, scene, max_sweeps=300, tol=1e-7)
    aa = solve_anderson(engine, scene, history=5, max_sweeps=80, tol=1e-6)
    bi = solve_bicgstab(engine, scene, max_sweeps=80, tol=1e-6)

    err_aa = (aa.radiance - ref.radiance).norm() / (ref.radiance.norm() + 1e-8)
    err_bi = (bi.radiance - ref.radiance).norm() / (ref.radiance.norm() + 1e-8)

    assert err_aa.item() < 1e-4, f"Anderson diverged from reference: {err_aa.item()}"
    assert err_bi.item() < 1e-4, f"BiCGSTAB diverged from reference: {err_bi.item()}"
    assert aa.sweeps <= ref.sweeps, f"Anderson sweeps {aa.sweeps} expected <= SI sweeps {ref.sweeps}"
