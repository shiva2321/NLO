import torch
import pytest

from nlo.model.optimizer_net import NeuralLightOptimizer, solve_neural_iterative
from nlo.physics.scene import generate_scene
from nlo.physics.transport import RadiativeTransport2D


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_parameter_count_under_100k():
    model = NeuralLightOptimizer().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 1_000 < n_params < 100_000, f"Parameter count {n_params} violates <100K budget"


def test_zero_residual_preserves_exact_fixed_point():
    """At equilibrium (r_curr=0, r_prev=0, prev_step=0), predicted update must be strictly 0."""
    model = NeuralLightOptimizer().to(DEVICE)
    model.eval()
    scene = generate_scene(seed=1000, height=64, width=64, channels=3, device=DEVICE)
    zeros = torch.zeros((1, 16, 3, 64, 64), device=DEVICE)
    delta = model(zeros, zeros, zeros, scene)
    assert delta.abs().max().item() == 0.0


def test_scale_equivariance():
    """Scaling all radiation fields by alpha > 0 must scale predicted update by exact alpha."""
    model = NeuralLightOptimizer().to(DEVICE)
    model.eval()
    scene = generate_scene(seed=1002, height=64, width=64, channels=3, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(7)
    r_curr = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    r_prev = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    d_prev = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)

    alpha = 137.5
    with torch.no_grad():
        out1 = model(r_curr, r_prev, d_prev, scene)
        out2 = model(alpha * r_curr, alpha * r_prev, alpha * d_prev, scene)

    rel_err = (out2 - alpha * out1).norm() / (alpha * out1.norm() + 1e-8)
    assert rel_err.item() < 1e-4, f"Scale equivariance violated: rel_err={rel_err.item()}"


def test_channel_equivariance():
    """Permuting RGB channels in scene + residuals permutes output RGB channels identically."""
    model = NeuralLightOptimizer().to(DEVICE)
    model.eval()
    scene = generate_scene(seed=1003, height=64, width=64, channels=3, device=DEVICE)
    gen = torch.Generator(device=DEVICE).manual_seed(9)
    r_curr = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    r_prev = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)
    d_prev = torch.randn((1, 16, 3, 64, 64), generator=gen, device=DEVICE)

    perm = [2, 0, 1]
    scene_p = type(scene)(
        solid=scene.solid,
        albedo=scene.albedo[:, perm],
        wall_emission=scene.wall_emission[:, perm],
        sigma_a=scene.sigma_a[:, perm],
        sigma_s=scene.sigma_s[:, perm],
        vol_emission=scene.vol_emission[:, perm],
        phase_g=scene.phase_g,
    )
    with torch.no_grad():
        out1 = model(r_curr, r_prev, d_prev, scene)
        out2 = model(r_curr[:, :, perm], r_prev[:, :, perm], d_prev[:, :, perm], scene_p)

    diff = (out2 - out1[:, :, perm]).abs().max().item()
    assert diff < 1e-5, f"Channel permutation equivariance failed: {diff}"


def test_blind_zero_residual_differs_from_normal():
    """Zeroing residual inputs (blind test) must alter solver output on a real scene."""
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(DEVICE)
    model = NeuralLightOptimizer().to(DEVICE)
    model.eval()
    scene = generate_scene(seed=1004, height=64, width=64, channels=3, device=DEVICE)

    normal = solve_neural_iterative(engine, model, scene, max_sweeps=3, tol=None, blind=False)
    blind = solve_neural_iterative(engine, model, scene, max_sweeps=3, tol=None, blind=True)
    assert (normal.radiance - blind.radiance).norm().item() > 1e-3
