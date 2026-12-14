"""Parity tests verifying Rust CPU/CUDA kernels match PyTorch across solvers and resolutions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

nlo_rs = pytest.importorskip("nlo_rs")

from nlo.model.ufno_fgmres import SpectralLightPreconditioner, prepare_ufno_cache, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import generate_scene
from nlo.physics.solvers import solve_anderson, solve_bicgstab, solve_source_iteration


NLOM_PATH = Path("results/exp_007_ufno_plus/ufno_plus.nlom")
TUNE_LOG = Path("results/exp_007_ufno_plus/tuning_log.json")


def _load_pt_model(device: torch.device) -> SpectralLightPreconditioner:
    tlog = json.loads(TUNE_LOG.read_text(encoding="utf-8"))
    best = tlog["best_config"]
    ckpt = torch.load(f"results/exp_007_ufno_plus/checkpoints/{best}.pt", map_location=device, weights_only=True)
    bw = int(ckpt["config"]["base_width"])
    modes = int(ckpt["config"]["modes"])
    model = SpectralLightPreconditioner(base_width=bw, modes=modes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def _scene_np(sc):
    return (
        np.ascontiguousarray(sc.solid[0, 0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.albedo[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.wall_emission[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_a[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_s[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.vol_emission[0].detach().cpu().numpy(), dtype=np.float32),
        float(sc.phase_g),
    )


@pytest.mark.parametrize("h,d,g", [(64, 16, 0.0), (64, 16, 0.55), (128, 32, 0.0)])
def test_rust_cpu_and_cuda_ufno_match_pytorch(h: int, d: int, g: float) -> None:
    if not NLOM_PATH.exists():
        pytest.skip(".nlom weights not built yet")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for RustCudaSolver parity check")

    dev = torch.device("cuda")
    model = _load_pt_model(dev)
    pt_params = sum(p.numel() for p in model.parameters())

    sc = generate_scene(seed=2001, height=h, width=h, channels=3, device=dev)
    sc.phase_g = g
    eng = CudaRadiativeTransport2D(h, h, d, step_size=1.0).to(dev)

    gen = torch.Generator(device=dev).manual_seed(42)
    v = torch.randn((1, d, 3, h, h), generator=gen, device=dev, dtype=torch.float32)
    with torch.no_grad():
        cache = prepare_ufno_cache(eng, sc, model, no_grad=True)
        out_pt = model(v, cache)[0].detach().cpu().numpy()

    s_np = _scene_np(sc)
    v_np = np.ascontiguousarray(v[0].detach().cpu().numpy(), dtype=np.float32)

    cpu_solver = nlo_rs.RustCpuSolver(str(NLOM_PATH))
    assert cpu_solver.num_params() == pt_params
    out_cpu = cpu_solver.ufno_forward(v_np, *s_np)
    rel_cpu = float(np.linalg.norm(out_cpu - out_pt) / (np.linalg.norm(out_pt) + 1e-8))
    assert rel_cpu < 2e-4, f"RustCpu ufno mismatch ({h}x{h} D={d} g={g}): rel={rel_cpu}"

    cu_solver = nlo_rs.RustCudaSolver(str(NLOM_PATH), device_ordinal=0)
    out_cu = cu_solver.ufno_forward(v_np, *s_np)
    rel_cu = float(np.linalg.norm(out_cu - out_pt) / (np.linalg.norm(out_pt) + 1e-8))
    assert rel_cu < 2e-4, f"RustCuda ufno mismatch ({h}x{h} D={d} g={g}): rel={rel_cu}"


@pytest.mark.parametrize("method", ["source_iter", "anderson", "bicgstab", "gmres", "ufno_fgmres"])
def test_rust_cuda_solvers_match_pytorch(method: str) -> None:
    if not NLOM_PATH.exists():
        pytest.skip(".nlom weights not built yet")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for RustCudaSolver parity check")

    dev = torch.device("cuda")
    model = _load_pt_model(dev)
    sc = generate_scene(seed=2002, height=64, width=64, channels=3, device=dev)
    eng = CudaRadiativeTransport2D(64, 64, 16, step_size=1.0).to(dev)

    with torch.no_grad():
        if method == "source_iter":
            pt_res = solve_source_iteration(eng, sc, max_sweeps=25, tol=1e-5)
        elif method == "anderson":
            pt_res = solve_anderson(eng, sc, history=5, max_sweeps=25, tol=1e-5)
        elif method == "bicgstab":
            pt_res = solve_bicgstab(eng, sc, max_sweeps=25, tol=1e-5)
        elif method == "gmres":
            pt_res = solve_gmres(eng, sc, max_sweeps=25, tol=1e-5)
        else:
            pt_res = solve_fgmres(eng, model, sc, max_sweeps=25, tol=1e-5)
        rad_pt = pt_res.radiance[0].detach().cpu().numpy()

    s_np = _scene_np(sc)
    cu_solver = nlo_rs.RustCudaSolver(str(NLOM_PATH), device_ordinal=0)
    rad_cu, sweeps_cu, rel_cu, _ms_cu, _hist_cu = cu_solver.solve(
        method, *s_np, 16, 25, 1e-5, 0.0
    )
    rel_diff = float(np.linalg.norm(rad_cu - rad_pt) / (np.linalg.norm(rad_pt) + 1e-8))
    assert abs(int(sweeps_cu) - int(pt_res.sweeps)) <= 1, (
        f"{method} sweeps mismatch: cu={sweeps_cu} vs pt={pt_res.sweeps}"
    )
    assert rel_diff < 5e-4, f"{method} radiance mismatch: rel={rel_diff} (cu_res={rel_cu}, pt_res={pt_res.rel_residual})"


def test_rust_cuda_warm_start_and_inverse_lamps() -> None:
    if not NLOM_PATH.exists():
        pytest.skip(".nlom weights not built yet")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for RustCudaSolver test")

    dev = torch.device("cuda")
    eng = CudaRadiativeTransport2D(32, 32, 16, step_size=1.0).to(dev)
    sc = generate_scene(seed=2003, height=32, width=32, channels=3, device=dev)
    sc.wall_emission.zero_()
    sc.vol_emission.zero_()
    sc.solid[:, :, 5:8, 5:8] = 0.0
    sc.solid[:, :, 23:26, 23:26] = 0.0

    lamp_masks = np.zeros((2, 32, 32), dtype=np.float32)
    lamp_masks[0, 5:8, 5:8] = 1.0
    lamp_masks[1, 23:26, 23:26] = 1.0
    true_p = np.array([[3.5, 1.2, 0.5], [0.6, 2.4, 4.0]], dtype=np.float32)

    sc_true = generate_scene(seed=2003, height=32, width=32, channels=3, device=dev)
    sc_true.solid = sc.solid
    sc_true.wall_emission.zero_()
    sc_true.vol_emission = torch.from_numpy((lamp_masks[:, None] * true_p[:, :, None, None]).sum(axis=0, keepdims=True)).to(dev)

    cu = nlo_rs.RustCudaSolver(str(NLOM_PATH), device_ordinal=0)
    rad_true, _, _, _, _ = cu.solve("gmres", *_scene_np(sc_true), 16, 60, 1e-6, 0.0)
    target_phi = np.ascontiguousarray(rad_true.mean(axis=0), dtype=np.float32)
    target_mask = np.ascontiguousarray((1.0 - sc.solid[0, 0].cpu().numpy()), dtype=np.float32)

    init_p = np.full((2, 3), 1.5, dtype=np.float32)
    powers, rad_opt, losses, elapsed_ms = cu.optimize_lamps(
        *_scene_np(sc), 16, lamp_masks, init_p, target_phi, target_mask, 32, 0.28, 14, True
    )
    assert losses[-1] < 0.01 * losses[0]
    rel_err = float(np.max(np.abs(powers - true_p) / true_p))
    assert rel_err < 0.05, f"GPU inverse lamp error={rel_err}, powers={powers}"
    assert elapsed_ms > 0.0 and np.isfinite(rad_opt).all()

    # Check warm-start from converged radiance hits target residual in <= 3 sweeps
    _, sw_warm, rel_w, _, _ = cu.solve("bicgstab", *_scene_np(sc_true), 16, 20, 1e-4, 0.0, rad_true)
    assert rel_w < 2e-4 and sw_warm <= 3
