import math
import torch
import pytest

from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import generate_scene
from nlo.physics.transport import RadiativeTransport2D


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_sweep_matches_pytorch_reference_isotropic_and_anisotropic():
    """CUDA kernel forward output must match exact PyTorch RadiativeTransport2D on mixed walls+fog."""
    H, W, D, C = 64, 64, 16, 3
    pt_eng = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)
    cu_eng = CudaRadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    for g_val in [0.0, 0.45]:
        scene = generate_scene(seed=2005, height=H, width=W, channels=C, device=DEVICE)
        scene.phase_g = g_val
        gen = torch.Generator(device=DEVICE).manual_seed(77)
        rad = torch.rand((1, D, C, H, W), generator=gen, device=DEVICE)

        with torch.no_grad():
            pt_out = pt_eng.step_source_iteration(rad, scene)
            cu_out = cu_eng.step_source_iteration(rad, scene)

        max_diff = (pt_out - cu_out).abs().max().item()
        rel_diff = ((pt_out - cu_out).norm() / (pt_out.norm() + 1e-8)).item()
        assert rel_diff < 1e-4, f"phase_g={g_val}: rel_diff={rel_diff}, max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_sweep_autograd_matches_pytorch():
    """CUDA kernel backward gradient must match exact PyTorch autograd."""
    H, W, D, C = 32, 32, 16, 3
    pt_eng = RadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)
    cu_eng = CudaRadiativeTransport2D(height=H, width=W, num_dirs=D, step_size=1.0).to(DEVICE)

    for g_val in [0.0, 0.35]:
        scene = generate_scene(seed=1001, height=H, width=W, channels=C, device=DEVICE)
        scene.phase_g = g_val
        gen = torch.Generator(device=DEVICE).manual_seed(91)
        w = torch.randn((1, D, C, H, W), generator=gen, device=DEVICE)
        r_pt = torch.rand((1, D, C, H, W), generator=gen, device=DEVICE).requires_grad_(True)
        r_cu = r_pt.detach().clone().requires_grad_(True)

        (pt_eng.step_source_iteration(r_pt, scene) * w).sum().backward()
        (cu_eng.step_source_iteration(r_cu, scene) * w).sum().backward()

        rel_g = ((r_pt.grad - r_cu.grad).norm() / (r_pt.grad.norm() + 1e-8)).item()
        assert rel_g < 1e-4, f"phase_g={g_val}: backward rel_diff={rel_g}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_supports_high_res_128x128_d32():
    """CUDA transport must run cleanly at 128x128 with D=32 without massive index memory."""
    cu_eng = CudaRadiativeTransport2D(height=128, width=128, num_dirs=32, step_size=1.0).to(DEVICE)
    scene = generate_scene(seed=2010, height=128, width=128, channels=3, device=DEVICE)
    rad = torch.zeros((1, 32, 3, 128, 128), device=DEVICE)
    with torch.no_grad():
        out = cu_eng.step_source_iteration(rad, scene)
    assert out.shape == (1, 32, 3, 128, 128)
    assert torch.isfinite(out).all()
    assert out.max().item() > 0.0
