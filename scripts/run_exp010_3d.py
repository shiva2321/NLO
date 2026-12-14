"""Frozen 3D evaluation `exp_010_3d_gi` on TEST_SEEDS_3D (4000..4024, n=25)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import time

import nlo_rs
import numpy as np
import torch

from nlo.model.ufno_3d import Neural3DPreconditioner, export_nlom3_weights
from nlo.physics.transport_3d import TEST_SEEDS_3D, generate_scene_3d


def _ci95(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    hw = 1.96 * sd / math.sqrt(max(1, n))
    return {"mean": mean, "sd": sd, "ci95": hw, "min": float(a.min()), "max": float(a.max()), "n": n}


def _git_meta() -> dict:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"commit": sha, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": True}


def _scene_np(sc):
    return (
        sc.solid[0, 0].numpy(),
        sc.albedo[0].numpy(),
        sc.wall_emission[0].numpy(),
        sc.sigma_a[0].numpy(),
        sc.sigma_s[0].numpy(),
        sc.vol_emission[0].numpy(),
        float(sc.phase_g),
    )


def _eval_regime(
    name: str,
    dz: int,
    h: int,
    w: int,
    d: int,
    force_g: float | None,
    cu: nlo_rs.RustCudaSolver3D,
    solver_specs: dict[str, tuple[str | None, str]],
    seeds: list[int],
) -> dict:
    print(f"\n=== Regime: {name} ({dz}x{h}x{w} D={d}, g={force_g}) ===")
    scenes = []
    for s in seeds:
        sc = generate_scene_3d(s, dz, h, w, device="cpu")
        sc.phase_g = float(force_g) if force_g is not None else 0.0
        scenes.append(_scene_np(sc))

    # Exact discrete reference fluence (tol=1e-6) using GMRES
    refs = []
    for args in scenes:
        rad, _, _, _, _ = cu.solve("gmres", *args, d, 80, 1e-6)
        refs.append(rad.mean(axis=0))

    # Fixed-budget L2 fluence comparison for K=2, 4, 8
    fixed_k = {}
    for k_b in [2, 4, 8]:
        k_res = {}
        for mname, (wpath, mode) in solver_specs.items():
            if wpath is not None:
                cu.load_nlom3(wpath)
            errs = []
            for args, ref_phi in zip(scenes, refs):
                rad, _, _, _, _ = cu.solve(mode, *args, d, k_b, None)
                phi = rad.mean(axis=0)
                rel = float(np.linalg.norm(phi - ref_phi) / (np.linalg.norm(ref_phi) + 1e-8))
                errs.append(rel)
            k_res[mname] = _ci95(errs)
        fixed_k[f"K={k_b}"] = k_res

    # Convergent thresholds: tol=1e-2 and tol=1e-3 (wall + kern + sweeps + per_seed)
    thresh = {}
    for tol in [1e-2, 1e-3]:
        t_res = {}
        for mname, (wpath, mode) in solver_specs.items():
            if wpath is not None:
                cu.load_nlom3(wpath)
            cu.solve(mode, *scenes[0], d, 60, tol)
            sws, kms, wms, rels = [], [], [], []
            conv = 0
            for args in scenes:
                t0 = time.perf_counter()
                _, sw, rel, k_ms, _ = cu.solve(mode, *args, d, 60, tol)
                w_ms = (time.perf_counter() - t0) * 1000.0
                sws.append(float(sw))
                kms.append(float(k_ms))
                wms.append(float(w_ms))
                rels.append(float(rel))
                if rel <= tol * 1.05:
                    conv += 1
            t_res[mname] = {
                "converged_count": conv,
                "total_seeds": len(scenes),
                "sweeps": _ci95(sws),
                "kern_ms": _ci95(kms),
                "wall_ms": _ci95(wms),
                "rel_res": _ci95(rels),
                "per_seed_sweeps": sws,
                "per_seed_wall_ms": wms,
            }
            print(
                f"  [tol={tol:.0e} | {mname:16s}] conv={conv:2d}/{len(scenes)} | "
                f"sw={np.mean(sws):5.2f} | kern={np.mean(kms):6.2f} ms | wall={np.mean(wms):6.2f} ms"
            )
        thresh[f"tol={tol:.0e}"] = t_res

    return {"fixed_budget_phi_rel_l2": fixed_k, "thresholds": thresh}


def main() -> None:
    out_dir = Path("results/exp_010_3d_gi")
    tuning = json.loads((out_dir / "tuning_log.json").read_text(encoding="utf-8"))
    sel = tuning["selected"]
    nlom3_path = str(out_dir / "best3d.nlom3")

    # Build untrained & blind zero-weight controls matching exact selected capacity
    raw = (out_dir / "best3d.nlom3").read_bytes()
    _, b_w, b_m = struct.unpack("<8sII", raw[:16])
    torch.manual_seed(999)
    untrained_m = Neural3DPreconditioner(base_width=b_w, modes=b_m)
    untrained_path = str(export_nlom3_weights(untrained_m, out_dir / "untrained_3d.nlom3"))

    blind_m = Neural3DPreconditioner(base_width=b_w, modes=b_m)
    with torch.no_grad():
        for p in blind_m.parameters():
            p.zero_()
    blind_path = str(export_nlom3_weights(blind_m, out_dir / "blind_zero_3d.nlom3"))

    # Single CUDA solver switching weights cleanly via .load_nlom3(...)
    cu = nlo_rs.RustCudaSolver3D(nlom3_path, 0)
    solver_specs = {
        "best_ufno": (nlom3_path, sel["mode"]),
        "ufno_fgmres": (nlom3_path, "ufno_fgmres"),
        "oneshot_gmres": (nlom3_path, "oneshot_gmres"),
        "gmres": (None, "gmres"),
        "bicgstab": (None, "bicgstab"),
        "source_iter": (None, "source_iter"),
        "ctrl_untrained": (untrained_path, sel["mode"]),
        "ctrl_blind_zero": (blind_path, sel["mode"]),
    }

    # Profile micro-op latencies on 32^3 D=26 and 48^3 D=42
    ops = {}
    for label, (dz, h, w, d) in [("32_D26", (32, 32, 32, 26)), ("48_D42", (48, 48, 48, 42))]:
        sw_ms, uf_ms = cu.profile_ops(dz, h, w, d, 40, 0.0)
        ops[label] = {"sweep_ms": sw_ms, "ufno3d_ms": uf_ms}
        print(f"[Profile {label}] sweep={sw_ms:.4f} ms | ufno3d={uf_ms:.4f} ms")

    # CPU vs CUDA 3D timing on first 3 test seeds (OBSERVED n=3 because CPU 3D GMRES takes ~1-3s/scene)
    cpu_3d = nlo_rs.RustCpuSolver3D(nlom3_path)
    test_seeds = list(TEST_SEEDS_3D)
    cpu_vs_gpu = {"cpu_32_gmres_ms": [], "gpu_32_gmres_ms": [], "cpu_32_gmres_sw": [], "gpu_32_gmres_sw": []}
    for s in test_seeds[:3]:
        sc = generate_scene_3d(s, 32, 32, 32, device="cpu")
        sc.phase_g = 0.0
        args = _scene_np(sc)
        _, c_sw, _, c_ms, _ = cpu_3d.solve("gmres", *args, 26, 40, 1e-2)
        t_g = time.perf_counter()
        _, g_sw, _, g_kms, _ = cu.solve("gmres", *args, 26, 40, 1e-2)
        g_wms = (time.perf_counter() - t_g) * 1000.0
        cpu_vs_gpu["cpu_32_gmres_ms"].append(float(c_ms))
        cpu_vs_gpu["gpu_32_gmres_ms"].append(float(g_wms))
        cpu_vs_gpu["cpu_32_gmres_sw"].append(int(c_sw))
        cpu_vs_gpu["gpu_32_gmres_sw"].append(int(g_sw))
    print(
        f"[CPU vs CUDA 32^3 GMRES tol=1e-2 (n=3)] CPU={np.mean(cpu_vs_gpu['cpu_32_gmres_ms']):.1f} ms vs "
        f"CUDA_wall={np.mean(cpu_vs_gpu['gpu_32_gmres_ms']):.2f} ms "
        f"({np.mean(cpu_vs_gpu['cpu_32_gmres_ms']) / np.mean(cpu_vs_gpu['gpu_32_gmres_ms']):.1f}x)"
    )

    regimes = {
        "32x32x32_D26_g0.0": _eval_regime("32x32x32 D=26 g=0.0", 32, 32, 32, 26, 0.0, cu, solver_specs, test_seeds),
        "48x48x48_D42_g0.0": _eval_regime("48x48x48 D=42 g=0.0", 48, 48, 48, 42, 0.0, cu, solver_specs, test_seeds),
        "32x32x32_D26_g0.55": _eval_regime("32x32x32 D=26 g=0.55", 32, 32, 32, 26, 0.55, cu, solver_specs, test_seeds),
    }

    report = {
        "metadata": {
            "exp_id": "exp_010_3d_gi",
            "utc_time": datetime.now(timezone.utc).isoformat(),
            "git": _git_meta(),
            "command": "scripts/run_exp010_3d.py",
            "seeds": test_seeds,
            "config": sel,
            "base_width": b_w,
            "modes": b_m,
            "num_params": int(cpu_3d.num_params()),
            "versions": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda_device": torch.cuda.get_device_name(0),
                "numpy": np.__version__,
            },
        },
        "selected": sel,
        "op_timings": ops,
        "cpu_vs_gpu_32_n3": cpu_vs_gpu,
        "regimes": regimes,
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved frozen 3D evaluation to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
