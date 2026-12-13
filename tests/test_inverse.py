import torch
import pytest

from nlo.physics import RadiativeTransport2D, SceneFields, generate_scene
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.model.ufno_fgmres import solve_gmres
from nlo.inverse.lighting_opt import (
    InverseResult,
    compute_implicit_fluence_loss,
    optimize_lamp_powers,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_engine(H: int, W: int, D: int):
    if DEVICE.type == "cuda":
        return CudaRadiativeTransport2D(H, W, D).to(DEVICE)
    return RadiativeTransport2D(H, W, D).to(DEVICE)


def _cornell_two_lamp_setup(H: int = 32, W: int = 32):
    sc = generate_scene(seed=100, height=H, width=W, channels=3, device=DEVICE)
    # Zero out existing emissions to place 2 controllable lamps cleanly
    base_scene = SceneFields(
        solid=sc.solid,
        albedo=sc.albedo,
        wall_emission=torch.zeros_like(sc.wall_emission),
        sigma_a=sc.sigma_a,
        sigma_s=sc.sigma_s,
        vol_emission=torch.zeros_like(sc.vol_emission),
        phase_g=0.0,
    )
    lamp_masks = torch.zeros((2, 1, H, W), device=DEVICE)
    # Two separated lamps in air
    lamp_masks[0, 0, 5:8, 5:8] = 1.0 - sc.solid[0, 0, 5:8, 5:8]
    lamp_masks[1, 0, H - 9 : H - 6, W - 9 : W - 6] = 1.0 - sc.solid[0, 0, H - 9 : H - 6, W - 9 : W - 6]
    # Ensure lamps sit cleanly in air (fallback if obstacle happened to cover)
    if lamp_masks[0].sum() < 1.0:
        lamp_masks[0, 0, 3:5, 3:5] = 1.0
    if lamp_masks[1].sum() < 1.0:
        lamp_masks[1, 0, H - 5 : H - 3, W - 5 : W - 3] = 1.0
    base_scene.solid[:, :, 5:8, 5:8] = 0.0
    base_scene.solid[:, :, H - 9 : H - 6, W - 9 : W - 6] = 0.0
    lamp_masks[0, 0, 5:8, 5:8] = 1.0
    lamp_masks[1, 0, H - 9 : H - 6, W - 9 : W - 6] = 1.0
    return base_scene, lamp_masks


def test_inverse_lighting_gradient_matches_finite_diff():
    """Implicit Neumann equilibrium gradients wrt lamp RGB powers must match central finite diff."""
    engine = _make_engine(32, 32, 16)
    base_scene, lamp_masks = _cornell_two_lamp_setup(32, 32)

    powers_true = torch.tensor([[3.5, 1.2, 0.5], [0.6, 2.4, 4.0]], device=DEVICE)
    true_vol = (lamp_masks * powers_true.view(2, 3, 1, 1)).sum(dim=0, keepdim=True)
    sc_true = SceneFields(
        solid=base_scene.solid,
        albedo=base_scene.albedo,
        wall_emission=base_scene.wall_emission,
        sigma_a=base_scene.sigma_a,
        sigma_s=base_scene.sigma_s,
        vol_emission=true_vol,
    )
    with torch.no_grad():
        target_phi = engine.fluence(solve_gmres(engine, sc_true, max_sweeps=60, tol=1e-6).radiance)
    target_mask = 1.0 - base_scene.solid

    p_test = torch.tensor([[1.8, 1.8, 1.8], [1.8, 1.8, 1.8]], device=DEVICE, requires_grad=True)
    loss = compute_implicit_fluence_loss(engine, base_scene, lamp_masks, p_test, target_phi, target_mask, neumann_steps=16)
    loss.backward()
    analytic_grad = p_test.grad.detach().clone()

    eps = 1e-2
    fd_grad = torch.zeros_like(analytic_grad)
    with torch.no_grad():
        for m in range(2):
            for c in range(3):
                p_plus = p_test.detach().clone(); p_plus[m, c] += eps
                p_minus = p_test.detach().clone(); p_minus[m, c] -= eps
                lp = compute_implicit_fluence_loss(engine, base_scene, lamp_masks, p_plus, target_phi, target_mask, neumann_steps=16, solve_tol=1e-6)
                lm = compute_implicit_fluence_loss(engine, base_scene, lamp_masks, p_minus, target_phi, target_mask, neumann_steps=16, solve_tol=1e-6)
                fd_grad[m, c] = (lp - lm) / (2.0 * eps)

    rel_err = ((analytic_grad - fd_grad).norm() / (fd_grad.norm() + 1e-8)).item()
    assert rel_err < 3e-2, f"Implicit adjoint gradient mismatch: rel_err={rel_err}"


def test_optimize_lamp_powers_recovers_target_cornell_fog():
    """Gradient-based inverse solver recovers hidden lamp RGB powers & <1.5% target fluence."""
    engine = _make_engine(32, 32, 16)
    base_scene, lamp_masks = _cornell_two_lamp_setup(32, 32)

    true_powers = torch.tensor([[4.0, 1.2, 0.4], [0.5, 2.5, 4.5]], device=DEVICE)
    true_vol = (lamp_masks * true_powers.view(2, 3, 1, 1)).sum(dim=0, keepdim=True)
    sc_true = SceneFields(
        solid=base_scene.solid,
        albedo=base_scene.albedo,
        wall_emission=base_scene.wall_emission,
        sigma_a=base_scene.sigma_a,
        sigma_s=base_scene.sigma_s,
        vol_emission=true_vol,
    )
    with torch.no_grad():
        target_phi = engine.fluence(solve_gmres(engine, sc_true, max_sweeps=60, tol=1e-6).radiance)

    target_mask = 1.0 - base_scene.solid
    init_powers = torch.full((2, 3), 1.5, device=DEVICE)

    res: InverseResult = optimize_lamp_powers(
        engine=engine,
        base_scene=base_scene,
        lamp_masks=lamp_masks,
        init_powers=init_powers,
        target_fluence=target_phi,
        target_mask=target_mask,
        steps=45,
        lr=0.25,
    )

    assert (res.powers >= 0.0).all()
    assert res.loss_history[-1] < 0.01 * res.loss_history[0]

    with torch.no_grad():
        pred_phi = engine.fluence(solve_gmres(engine, res.scene, max_sweeps=60, tol=1e-6).radiance)
        rel_phi_err = (((pred_phi - target_phi) * target_mask).norm() / (target_phi * target_mask).norm()).item()
    rel_pwr_err = ((res.powers - true_powers).abs() / true_powers).max().item()
    assert rel_phi_err < 1.5e-2, f"Target fluence error too large: {rel_phi_err}"
    assert rel_pwr_err < 5e-2, f"Lamp power recovery error too large: {rel_pwr_err}"


def test_optimize_lamp_powers_arbitrary_zone_coloring():
    """Optimizing a desired localized mood tint in target zone decreases loss smoothly."""
    engine = _make_engine(32, 32, 16)
    base_scene, lamp_masks = _cornell_two_lamp_setup(32, 32)

    target_fluence = torch.zeros((1, 3, 32, 32), device=DEVICE)
    target_mask = torch.zeros((1, 1, 32, 32), device=DEVICE)
    # Request warm amber glow in left half, cool cyan in bottom-right
    target_fluence[:, :, 10:20, 4:14] = torch.tensor([1.2, 0.5, 0.1], device=DEVICE).view(1, 3, 1, 1)
    target_fluence[:, :, 18:28, 18:28] = torch.tensor([0.1, 0.7, 1.2], device=DEVICE).view(1, 3, 1, 1)
    target_mask[:, :, 10:20, 4:14] = 1.0 - base_scene.solid[:, :, 10:20, 4:14]
    target_mask[:, :, 18:28, 18:28] = 1.0 - base_scene.solid[:, :, 18:28, 18:28]

    init_powers = torch.ones((2, 3), device=DEVICE)
    res = optimize_lamp_powers(
        engine=engine,
        base_scene=base_scene,
        lamp_masks=lamp_masks,
        init_powers=init_powers,
        target_fluence=target_fluence,
        target_mask=target_mask,
        steps=25,
        lr=0.25,
    )
    assert (res.powers >= 0.0).all()
    assert res.loss_history[-1] < 0.3 * res.loss_history[0]
