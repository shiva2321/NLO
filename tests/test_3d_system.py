"""End-to-end 3D verification: PyTorch vs Rust CPU vs Rust CUDA parity, physics checks, & .nlom3 IO."""

from pathlib import Path
import numpy as np
import pytest
import torch

from nlo.model.ufno_3d import (
    Neural3DPreconditioner,
    export_nlom3_weights,
    load_nlom3_weights,
    prepare_ufno3d_cache,
    solve_fgmres_3d,
)
from nlo.physics.transport_3d import (
    RadiativeTransport3D,
    SceneFields3D,
    generate_scene_3d,
    preset_cornell_3d,
    solve_source_iteration_3d,
)


def _to_np3(sc: SceneFields3D):
    return (
        sc.solid[0, 0].cpu().numpy(),
        sc.albedo[0].cpu().numpy(),
        sc.wall_emission[0].cpu().numpy(),
        sc.sigma_a[0].cpu().numpy(),
        sc.sigma_s[0].cpu().numpy(),
        sc.vol_emission[0].cpu().numpy(),
        float(sc.phase_g),
    )


def test_3d_physics_furnace_and_opaque_cavity():
    eng = RadiativeTransport3D(depth=12, height=12, width=12, num_dirs=18, step_size=1.0)
    solid = torch.zeros((1, 1, 12, 12, 12))
    solid[:, :, :2, :, :] = 1.0
    solid[:, :, -2:, :, :] = 1.0
    solid[:, :, :, :2, :] = 1.0
    solid[:, :, :, -2:, :] = 1.0
    solid[:, :, :, :, :2] = 1.0
    solid[:, :, :, :, -2:] = 1.0

    sc_furn = SceneFields3D(
        solid=solid,
        albedo=torch.ones((1, 1, 12, 12, 12)),
        wall_emission=torch.zeros((1, 1, 12, 12, 12)),
        sigma_a=torch.full((1, 1, 12, 12, 12), 0.5),
        sigma_s=torch.full((1, 1, 12, 12, 12), 0.4),
        vol_emission=torch.ones((1, 1, 12, 12, 12)),
        phase_g=0.0,
    )
    res_si = solve_source_iteration_3d(eng, sc_furn, max_sweeps=60, tol=1e-5)
    assert res_si.rel_residual < 1e-4
    assert abs(float(res_si.radiance[0, 0, 0, 6, 6, 6].item()) - 2.0) < 1e-3

    # Closed opaque cavity zero leakage
    cav = torch.zeros((1, 1, 12, 12, 12))
    cav[:, :, 3:9, 3:9, 3:9] = 1.0
    cav[:, :, 4:8, 4:8, 4:8] = 0.0
    vol_e = torch.zeros((1, 1, 12, 12, 12))
    vol_e[:, :, 5:7, 5:7, 5:7] = 10.0
    sc_cav = SceneFields3D(
        solid=cav,
        albedo=torch.zeros_like(vol_e),
        wall_emission=torch.zeros_like(vol_e),
        sigma_a=torch.zeros_like(vol_e),
        sigma_s=torch.zeros_like(vol_e),
        vol_emission=vol_e,
        phase_g=0.0,
    )
    res_cav = solve_fgmres_3d(eng, sc_cav, model=None, max_sweeps=12, tol=1e-5)
    outside = torch.ones((12, 12, 12), dtype=torch.bool)
    outside[3:9, 3:9, 3:9] = False
    assert float(res_cav.radiance[0, :, 0, outside].abs().max().item()) < 1e-7


def test_3d_ufno_symmetry_nlom3_and_rust_cuda_parity(tmp_path: Path):
    import nlo_rs

    torch.manual_seed(7)
    model = Neural3DPreconditioner(base_width=8, modes=3)
    nlom3_file = export_nlom3_weights(model, tmp_path / "test_w8_m3.nlom3")
    reloaded = load_nlom3_weights(nlom3_file)

    cpu_s = nlo_rs.RustCpuSolver3D(str(nlom3_file))
    cuda_s = nlo_rs.RustCudaSolver3D(str(nlom3_file), 0)
    assert cpu_s.num_params() == sum(p.numel() for p in model.parameters())

    for dz, h, w, d, g in [(32, 32, 32, 26, 0.55), (24, 24, 24, 18, 0.0)]:
        eng = RadiativeTransport3D(depth=dz, height=h, width=w, num_dirs=d, step_size=1.0)
        sc = generate_scene_3d(3500, depth=dz, height=h, width=w)
        sc.phase_g = g
        cache = prepare_ufno3d_cache(eng, sc, reloaded, no_grad=True)

        v = torch.randn((1, d, 3, dz, h, w), dtype=torch.float32)
        with torch.no_grad():
            pt_zero = reloaded(torch.zeros_like(v), cache)
            assert float(pt_zero.norm().item()) < 1e-7
            pt_base = reloaded(v, cache)
            pt_neg = reloaded(-2.5 * v, cache)
            rel_eq = float((pt_neg - (-2.5 * pt_base)).norm().item() / (2.5 * pt_base.norm().item() + 1e-8))
            assert rel_eq < 1e-4

        v_np = v[0].cpu().numpy()
        args = _to_np3(sc)
        cpu_out = cpu_s.ufno_forward(v_np, *args)
        cu_out = cuda_s.ufno_forward(v_np, *args)
        pt_np = pt_base[0].cpu().numpy()

        rel_cpu = float(np.linalg.norm(cpu_out - pt_np) / (np.linalg.norm(pt_np) + 1e-8))
        rel_cu = float(np.linalg.norm(cu_out - pt_np) / (np.linalg.norm(pt_np) + 1e-8))
        assert rel_cpu < 2e-4, f"3D PyTorch vs Rust CPU mismatch: {rel_cpu}"
        assert rel_cu < 2e-4, f"3D PyTorch vs Rust CUDA mismatch: {rel_cu}"

    # Verify full 3D solver parity (PyTorch vs Rust CUDA GMRES & FGMRES)
    sc_c = preset_cornell_3d(16, 16, 16)
    eng16 = RadiativeTransport3D(depth=16, height=16, width=16, num_dirs=18, step_size=1.0)
    pt_sol = solve_fgmres_3d(eng16, sc_c, model=reloaded, max_sweeps=30, tol=1e-4, restart=24)
    cu_rad, cu_sw, cu_rel, _, _ = cuda_s.solve("fgmres", *_to_np3(sc_c), 18, 30, 1e-4)
    assert cu_rel < 2e-4
    assert pt_sol.rel_residual < 2e-4
    rel_sol = float(np.linalg.norm(cu_rad - pt_sol.radiance[0].numpy()) / (np.linalg.norm(cu_rad) + 1e-8))
    assert rel_sol < 2e-4, f"3D solver PyTorch vs Rust CUDA mismatch: {rel_sol}"

    # Verify load_nlom3 cleanly clears cached workspaces across different (base_width, modes)
    m_small = Neural3DPreconditioner(base_width=6, modes=2)
    p_small = export_nlom3_weights(m_small, tmp_path / "test_w6_m2.nlom3")
    cuda_s.load_nlom3(str(p_small))
    cuda_s.solve("fgmres", *_to_np3(sc_c), 18, 12, 1e-3)
    m_big = Neural3DPreconditioner(base_width=12, modes=3)
    p_big = export_nlom3_weights(m_big, tmp_path / "test_w12_m3.nlom3")
    cuda_s.load_nlom3(str(p_big))
    pt_big = solve_fgmres_3d(eng16, sc_c, model=m_big, max_sweeps=30, tol=1e-4, restart=24)
    cu_big, _, cu_big_rel, _, _ = cuda_s.solve("fgmres", *_to_np3(sc_c), 18, 30, 1e-4)
    assert np.isfinite(cu_big).all() and cu_big_rel < 2e-4
    rel_big = float(np.linalg.norm(cu_big - pt_big.radiance[0].numpy()) / (np.linalg.norm(cu_big) + 1e-8))
    assert rel_big < 2e-4, f"Cross-width load_nlom3 CUDA vs PyTorch mismatch: {rel_big}"
