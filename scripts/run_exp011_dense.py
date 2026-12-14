"""Frozen held-out evaluation for exp_011_dense_media on TEST_SEEDS_DENSE (6000..6024, n=25)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import time

import nlo_rs
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".integrity"))
from results_meta import build_meta, write_results  # noqa: E402

from nlo.model.export_nlom import export_nlom_weights  # noqa: E402
from nlo.model.ufno_3d import Neural3DPreconditioner, export_nlom3_weights  # noqa: E402
from nlo.model.ufno_fgmres import SpectralLightPreconditioner  # noqa: E402
from nlo.physics.scene import TEST_SEEDS_DENSE, VAL_SEEDS_DENSE, generate_dense_scene  # noqa: E402
from nlo.physics.transport_3d import TEST_SEEDS_DENSE_3D, generate_dense_scene_3d  # noqa: E402


def _ci95(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    hw = 1.96 * sd / math.sqrt(max(1, n))
    return {"mean": mean, "sd": sd, "ci95": hw, "min": float(a.min()), "max": float(a.max()), "n": n}


def _np2(sc):
    return (
        np.ascontiguousarray(sc.solid[0, 0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.albedo[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.wall_emission[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_a[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_s[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.vol_emission[0].numpy(), dtype=np.float32),
        float(sc.phase_g),
    )


def _np3(sc):
    return (
        np.ascontiguousarray(sc.solid[0, 0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.albedo[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.wall_emission[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_a[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_s[0].numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.vol_emission[0].numpy(), dtype=np.float32),
        float(sc.phase_g),
    )


def _eval_2d(out_dir: Path, sel2: dict, seeds: list[int]) -> dict:
    best_nlom = str(out_dir / "best2d.nlom")
    cand_name = sel2["name"]
    ckpt = torch.load(out_dir / f"{cand_name}.pt", map_location="cpu", weights_only=True)
    bw = int(ckpt["config"]["base_width"])
    modes = int(ckpt["config"]["modes"])

    torch.manual_seed(9501)
    untrained = SpectralLightPreconditioner(base_width=bw, modes=modes)
    untrained_nlom = str(export_nlom_weights(untrained, out_dir / "untrained_dense_2d.nlom"))
    open_nlom = "results/exp_007_ufno_plus/ufno_plus.nlom"

    cu_best = nlo_rs.RustCudaSolver(best_nlom, 0)
    cu_un = nlo_rs.RustCudaSolver(untrained_nlom, 0)
    cu_open = nlo_rs.RustCudaSolver(open_nlom, 0) if Path(open_nlom).exists() else cu_un

    solvers = [
        ("best_dense", cu_best, sel2["mode"]),
        ("ufno_fgmres", cu_best, "ufno_fgmres"),
        ("fgmres_k4", cu_best, "fgmres_k4"),
        ("oneshot_gmres", cu_best, "oneshot_gmres"),
        ("oneshot_bicgstab", cu_best, "oneshot_bicgstab"),
        ("ctrl_untrained", cu_un, sel2["mode"]),
        ("ctrl_blind_zero", cu_best, "blind_zero"),
        ("ctrl_open_transfer", cu_open, sel2["mode"]),
        ("gmres", cu_best, "gmres"),
        ("bicgstab", cu_best, "bicgstab"),
        ("source_iter", cu_best, "source_iter"),
    ]

    regimes = {}
    for label, h, d in [("2d_64x64_D16", 64, 16), ("2d_128x128_D32", 128, 32)]:
        print(f"\n=== 2D Dense Regime: {label} ===", flush=True)
        scenes = [_np2(generate_dense_scene(s, h, h, 3, "cpu")) for s in seeds]
        uf_ms, sw_ms = cu_best.profile_ops(h, h, d, 80, float(scenes[0][6]))

        refs = []
        for a in scenes:
            rad, _, _, _, _ = cu_best.solve("gmres", *a, d, 180, 1e-6, 0.0)
            refs.append(rad.mean(axis=0))

        fixed = {}
        for kb in [4, 8, 16]:
            fk = {}
            for sname, cu, mode in solvers:
                errs = []
                for a, ref_phi in zip(scenes, refs):
                    rad, _, _, _, _ = cu.solve(mode, *a, d, kb, None, 0.0)
                    phi = rad.mean(axis=0)
                    rel = float(np.linalg.norm(phi - ref_phi) / (np.linalg.norm(ref_phi) + 1e-8))
                    errs.append(rel)
                fk[sname] = _ci95(errs)
            fixed[f"K={kb}"] = fk

        thresh = {}
        for tol in [1e-2, 1e-3]:
            tr = {}
            for sname, cu, mode in solvers:
                cu.solve(mode, *scenes[0], d, 160, tol, 0.0)
                sws, kms, wms, rels = [], [], [], []
                conv = 0
                for a in scenes:
                    t0 = time.perf_counter()
                    _, sw, rel, km, _ = cu.solve(mode, *a, d, 220, tol, 0.0)
                    wm = (time.perf_counter() - t0) * 1000.0
                    sws.append(float(sw))
                    kms.append(float(km))
                    wms.append(float(wm))
                    rels.append(float(rel))
                    if rel <= tol * 1.05:
                        conv += 1
                tr[sname] = {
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
                    f"  [tol={tol:.0e} | {sname:18s}] conv={conv:2d}/{len(scenes)} | "
                    f"sw={np.mean(sws):6.2f} | kern={np.mean(kms):6.2f} ms | wall={np.mean(wms):6.2f} ms",
                    flush=True,
                )
            thresh[f"tol={tol:.0e}"] = tr
        regimes[label] = {"op_ms": {"ufno_ms": uf_ms, "sweep_ms": sw_ms}, "fixed_budget_phi_rel_l2": fixed, "thresholds": thresh}

    del cu_best, cu_un, cu_open
    torch.cuda.empty_cache()
    return regimes


def _eval_3d(out_dir: Path, sel3: dict, seeds: list[int]) -> dict:
    best_nlom3 = str(out_dir / "best3d.nlom3")
    raw = Path(best_nlom3).read_bytes()
    _, bw, modes = struct.unpack("<8sII", raw[:16])

    torch.manual_seed(9502)
    un_m = Neural3DPreconditioner(base_width=bw, modes=modes)
    un_path = str(export_nlom3_weights(un_m, out_dir / "untrained_dense_3d.nlom3"))
    bl_m = Neural3DPreconditioner(base_width=bw, modes=modes)
    with torch.no_grad():
        for p in bl_m.parameters():
            p.zero_()
    bl_path = str(export_nlom3_weights(bl_m, out_dir / "blind_zero_dense_3d.nlom3"))
    open_nlom3 = "results/exp_010_3d_gi/best3d.nlom3"

    cu = nlo_rs.RustCudaSolver3D(best_nlom3, 0)
    specs = [
        ("best_dense", best_nlom3, sel3["mode"]),
        ("ufno_fgmres", best_nlom3, "ufno_fgmres"),
        ("fgmres_k4", best_nlom3, "fgmres_k4"),
        ("oneshot_gmres", best_nlom3, "oneshot_gmres"),
        ("oneshot_bicgstab", best_nlom3, "oneshot_bicgstab"),
        ("ctrl_untrained", un_path, sel3["mode"]),
        ("ctrl_blind_zero", bl_path, sel3["mode"]),
        ("ctrl_open_transfer", open_nlom3 if Path(open_nlom3).exists() else un_path, sel3["mode"]),
        ("gmres", None, "gmres"),
        ("bicgstab", None, "bicgstab"),
        ("source_iter", None, "source_iter"),
    ]

    regimes = {}
    for label, dz, h, w, d in [("3d_32x32x32_D26", 32, 32, 32, 26), ("3d_48x48x48_D42", 48, 48, 48, 42)]:
        print(f"\n=== 3D Dense Regime: {label} ===", flush=True)
        scenes = [_np3(generate_dense_scene_3d(s, dz, h, w, device="cpu")) for s in seeds]
        cu.load_nlom3(best_nlom3)
        sw_ms, uf_ms = cu.profile_ops(dz, h, w, d, 30, 0.25)

        refs = []
        for a in scenes:
            rad, _, _, _, _ = cu.solve("gmres", *a, d, 180, 1e-6)
            refs.append(rad.mean(axis=0))

        fixed = {}
        for kb in [4, 8, 16]:
            fk = {}
            for sname, wp, mode in specs:
                if wp is not None:
                    cu.load_nlom3(wp)
                errs = []
                for a, ref_phi in zip(scenes, refs):
                    rad, _, _, _, _ = cu.solve(mode, *a, d, kb, None)
                    phi = rad.mean(axis=0)
                    rel = float(np.linalg.norm(phi - ref_phi) / (np.linalg.norm(ref_phi) + 1e-8))
                    errs.append(rel)
                fk[sname] = _ci95(errs)
            fixed[f"K={kb}"] = fk

        thresh = {}
        for tol in [1e-2, 1e-3]:
            tr = {}
            for sname, wp, mode in specs:
                if wp is not None:
                    cu.load_nlom3(wp)
                cu.solve(mode, *scenes[0], d, 160, tol)
                sws, kms, wms, rels = [], [], [], []
                conv = 0
                for a in scenes:
                    t0 = time.perf_counter()
                    _, sw, rel, km, _ = cu.solve(mode, *a, d, 220, tol)
                    wm = (time.perf_counter() - t0) * 1000.0
                    sws.append(float(sw))
                    kms.append(float(km))
                    wms.append(float(wm))
                    rels.append(float(rel))
                    if rel <= tol * 1.05:
                        conv += 1
                tr[sname] = {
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
                    f"  [tol={tol:.0e} | {sname:18s}] conv={conv:2d}/{len(scenes)} | "
                    f"sw={np.mean(sws):6.2f} | kern={np.mean(kms):6.2f} ms | wall={np.mean(wms):6.2f} ms",
                    flush=True,
                )
            thresh[f"tol={tol:.0e}"] = tr
        regimes[label] = {"op_ms": {"ufno3d_ms": uf_ms, "sweep_ms": sw_ms}, "fixed_budget_phi_rel_l2": fixed, "thresholds": thresh}

    return regimes


def main() -> None:
    out_dir = Path("results/exp_011_dense_media")
    tlog = json.loads((out_dir / "tuning_log.json").read_text(encoding="utf-8"))
    sel2 = tlog["dense_2d"]["selected"]
    sel3 = tlog["dense_3d"]["selected"]
    test_seeds = list(TEST_SEEDS_DENSE)

    reg_2d = _eval_2d(out_dir, sel2, test_seeds)
    reg_3d = _eval_3d(out_dir, sel3, list(TEST_SEEDS_DENSE_3D))

    meta = build_meta(
        exp_id="exp_011_dense_media",
        seeds=test_seeds,
        tuning_seeds=list(VAL_SEEDS_DENSE),
        config={
            "selected_2d": sel2,
            "selected_3d": sel3,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        },
        command="scripts/run_exp011_dense.py",
        repo_root=Path(__file__).resolve().parents[1],
    )
    payload = {"selected_2d": sel2, "selected_3d": sel3, "regimes_2d": reg_2d, "regimes_3d": reg_3d}
    write_results(out_dir / "results.json", payload, meta)
    print(f"\nSaved {out_dir / 'results.json'} with _meta", flush=True)


if __name__ == "__main__":
    main()
