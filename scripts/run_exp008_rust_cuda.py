"""Frozen benchmark evaluating exp_008_rust_cuda on TEST_SEEDS (2000..2024)."""

from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import nlo_rs
from nlo.eval.meta import build_metadata, save_json
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import TEST_SEEDS, generate_scene


def summary_stats(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci95, "min": min(vals), "max": max(vals)}


def _scene_np(sc) -> tuple[Any, ...]:
    return (
        np.ascontiguousarray(sc.solid[0, 0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.albedo[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.wall_emission[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_a[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_s[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.vol_emission[0].detach().cpu().numpy(), dtype=np.float32),
        float(sc.phase_g),
    )


def _eval_resolution(
    label: str,
    h: int,
    d: int,
    phase_g: float,
    seeds: list[int],
    cu_solver: nlo_rs.RustCudaSolver,
    cpu_solver: nlo_rs.RustCpuSolver,
    pt_model: SpectralLightPreconditioner,
    device: torch.device,
    eval_cpu_solvers: bool = True,
) -> dict[str, Any]:
    eng = CudaRadiativeTransport2D(h, h, d, step_size=1.0).to(device)

    # 1) Single-op kernel latency profile (100 iterations after warmup)
    ru_ms, rs_ms = cu_solver.profile_ops(h, h, d, iters=100, phase_g=phase_g)
    from nlo.model.ufno_fgmres import prepare_ufno_cache

    sc_w = generate_scene(seed=1000, height=h, width=h, channels=3, device=device)
    sc_w.phase_g = phase_g
    v_w = torch.randn((1, d, 3, h, h), device=device)
    cache_w = prepare_ufno_cache(eng, sc_w, pt_model, no_grad=True)
    with torch.no_grad():
        for _ in range(5):
            _ = pt_model(v_w, cache_w)
            _ = eng.step_source_iteration(v_w, sc_w)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = pt_model(v_w, cache_w)
        torch.cuda.synchronize(device)
        pu_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

        t0 = time.perf_counter()
        for _ in range(100):
            _ = eng.step_source_iteration(v_w, sc_w)
        torch.cuda.synchronize(device)
        ps_ms = (time.perf_counter() - t0) * 1000.0 / 100.0

    # Warmup all Krylov paths on both engines
    sw_np = _scene_np(sc_w)
    for m in ["source_iter", "anderson", "bicgstab", "gmres", "ufno_fgmres", "blind_zero"]:
        _ = cu_solver.solve(m, *sw_np, d, 4, None, 0.0)
    with torch.no_grad():
        _ = solve_fgmres(eng, pt_model, sc_w, max_sweeps=4, tol=None)
        _ = solve_gmres(eng, sc_w, max_sweeps=4, tol=None)
    torch.cuda.synchronize(device)

    # Reference converged fluence & numpy scene arrays per seed
    refs: dict[int, tuple[np.ndarray, float, Any, tuple[Any, ...]]] = {}
    for s in seeds:
        sc = generate_scene(seed=s, height=h, width=h, channels=3, device=device)
        sc.phase_g = phase_g
        with torch.no_grad():
            qn = float(eng.primary_emission(sc).norm().item()) + 1e-8
            ref_res = solve_gmres(eng, sc, max_sweeps=120, tol=1e-7, q_norm=qn)
            ref_phi = eng.fluence(ref_res.radiance)[0].detach().cpu().numpy()
        refs[s] = (ref_phi, qn, sc, _scene_np(sc))

    rust_methods = ["ufno_fgmres", "blind_zero", "gmres", "bicgstab", "anderson", "source_iter"]
    budgets = [2, 4, 8, 16]
    per_budget: dict[str, Any] = {str(b): {} for b in budgets}

    for b in budgets:
        for m in rust_methods:
            rels, img_errs, kern_ms, wall_ms = [], [], [], []
            for s in seeds:
                ref_phi, _qn, _sc, s_np = refs[s]
                t0 = time.perf_counter()
                rad, _sw, rel, k_ms, _hist = cu_solver.solve(m, *s_np, d, b, None, 0.0)
                w_ms = (time.perf_counter() - t0) * 1000.0
                phi = rad.mean(axis=0)
                img_err = float(np.linalg.norm(phi - ref_phi) / (np.linalg.norm(ref_phi) + 1e-8))
                rels.append(float(rel))
                img_errs.append(img_err)
                kern_ms.append(float(k_ms))
                wall_ms.append(float(w_ms))
            per_budget[str(b)][f"rust_cu_{m}"] = {
                "rel_residual": summary_stats(rels),
                "img_rel_l2": summary_stats(img_errs),
                "kern_ms": summary_stats(kern_ms),
                "wall_ms": summary_stats(wall_ms),
            }

        for pname in ["pt_cu_ufno_fgmres", "pt_cu_gmres"]:
            rels, img_errs, ms_l = [], [], []
            for s in seeds:
                ref_phi, qn, sc, _ = refs[s]
                with torch.no_grad():
                    res = (
                        solve_fgmres(eng, pt_model, sc, max_sweeps=b, tol=None, q_norm=qn)
                        if pname == "pt_cu_ufno_fgmres"
                        else solve_gmres(eng, sc, max_sweeps=b, tol=None, q_norm=qn)
                    )
                    phi = eng.fluence(res.radiance)[0].detach().cpu().numpy()
                img_err = float(np.linalg.norm(phi - ref_phi) / (np.linalg.norm(ref_phi) + 1e-8))
                rels.append(float(res.rel_residual))
                img_errs.append(img_err)
                ms_l.append(float(res.elapsed_ms))
            per_budget[str(b)][pname] = {
                "rel_residual": summary_stats(rels),
                "img_rel_l2": summary_stats(img_errs),
                "wall_ms": summary_stats(ms_l),
            }

    ttt: dict[str, Any] = {}
    for thr in [1e-2, 1e-3]:
        tkey = str(thr)
        ttt[tkey] = {}
        for m in rust_methods:
            sws, k_l, w_l, conv = [], [], [], 0
            for s in seeds:
                _ref_phi, _qn, _sc, s_np = refs[s]
                t0 = time.perf_counter()
                _rad, sw, rel, k_ms, _hist = cu_solver.solve(m, *s_np, d, 80, thr, 0.0)
                w_ms = (time.perf_counter() - t0) * 1000.0
                sws.append(float(sw))
                k_l.append(float(k_ms))
                w_l.append(float(w_ms))
                if rel <= thr:
                    conv += 1
            ttt[tkey][f"rust_cu_{m}"] = {
                "converged_count": conv,
                "total_seeds": len(seeds),
                "sweeps": summary_stats(sws),
                "kern_ms": summary_stats(k_l),
                "wall_ms": summary_stats(w_l),
                "per_seed_sweeps": sws,
                "per_seed_kern_ms": k_l,
                "per_seed_wall_ms": w_l,
            }

        for pname in ["pt_cu_ufno_fgmres", "pt_cu_gmres"]:
            sws, ms_l, conv = [], [], 0
            for s in seeds:
                _, qn, sc, _ = refs[s]
                with torch.no_grad():
                    res = (
                        solve_fgmres(eng, pt_model, sc, max_sweeps=80, tol=thr, q_norm=qn)
                        if pname == "pt_cu_ufno_fgmres"
                        else solve_gmres(eng, sc, max_sweeps=80, tol=thr, q_norm=qn)
                    )
                sws.append(float(res.sweeps))
                ms_l.append(float(res.elapsed_ms))
                if res.rel_residual <= thr:
                    conv += 1
            ttt[tkey][pname] = {
                "converged_count": conv,
                "total_seeds": len(seeds),
                "sweeps": summary_stats(sws),
                "wall_ms": summary_stats(ms_l),
            }

        if eval_cpu_solvers:
            for cm in ["ufno_fgmres", "gmres"]:
                sws, ms_l, conv = [], [], 0
                for s in seeds[:5]:
                    _, _, _, s_np = refs[s]
                    _, sw, rel, c_ms, _ = cpu_solver.solve(cm, *s_np, d, 80, thr, 0.0)
                    sws.append(float(sw))
                    ms_l.append(float(c_ms))
                    if rel <= thr:
                        conv += 1
                ttt[tkey][f"rust_cpu_{cm}_5seeds"] = {
                    "converged_count": conv,
                    "total_seeds": 5,
                    "sweeps": summary_stats(sws),
                    "wall_ms": summary_stats(ms_l),
                }

    # Strict PREREG falsifier checks per threshold
    falsifier = {}
    for thr in ["0.01", "0.001"]:
        row_u = ttt[thr]["rust_cu_ufno_fgmres"]
        row_g = ttt[thr]["rust_cu_gmres"]
        row_b = ttt[thr]["rust_cu_bicgstab"]
        beats_gmres_ms = row_u["wall_ms"]["mean"] < row_g["wall_ms"]["mean"]
        beats_bicg_ms = row_u["wall_ms"]["mean"] < row_b["wall_ms"]["mean"]
        beats_gmres_sw = row_u["sweeps"]["mean"] < row_g["sweeps"]["mean"]
        beats_bicg_sw = row_u["sweeps"]["mean"] < row_b["sweeps"]["mean"]
        falsifier[thr] = {
            "beats_gmres_ms": beats_gmres_ms,
            "beats_bicgstab_ms": beats_bicg_ms,
            "beats_gmres_sweeps": beats_gmres_sw,
            "beats_bicgstab_sweeps": beats_bicg_sw,
            "verdict": "SUPPORTED" if (beats_gmres_ms and beats_bicg_ms and beats_gmres_sw and beats_bicg_sw) else "REFUTED_ON_WALL_MS",
        }

    print(f"\n=== [{label}] (H={h} D={d} g={phase_g}, {len(seeds)} held-out TEST_SEEDS) ===", flush=True)
    print(f"  Single-op: U-FNO Rust={ru_ms:.3f}ms vs PT={pu_ms:.3f}ms ({pu_ms/ru_ms:.2f}x) | Sweep Rust={rs_ms:.3f}ms vs PT={ps_ms:.3f}ms ({ps_ms/rs_ms:.2f}x)", flush=True)
    for b in [4, 8, 16]:
        print(f"  -- Budget={b} --", flush=True)
        for k in ["rust_cu_ufno_fgmres", "rust_cu_blind_zero", "rust_cu_gmres", "rust_cu_bicgstab", "pt_cu_ufno_fgmres"]:
            r = per_budget[str(b)][k]
            ms = r.get("kern_ms", r["wall_ms"])["mean"]
            wms = r["wall_ms"]["mean"]
            print(f"    {k:22s} | rel_res={r['rel_residual']['mean']:.3e} | img_L2={r['img_rel_l2']['mean']:.4f} | kern={ms:.2f}ms (wall={wms:.2f}ms)", flush=True)
    for thr in [1e-2, 1e-3]:
        print(f"  -- Tol <= {thr:.0e} --", flush=True)
        for k, row in ttt[str(thr)].items():
            km = row.get("kern_ms", row["wall_ms"])["mean"]
            print(f"    {k:24s} | conv={row['converged_count']}/{row['total_seeds']} | sw={row['sweeps']['mean']:.2f}+/-{row['sweeps']['ci95']:.2f} | kern={km:.2f}ms | wall={row['wall_ms']['mean']:.2f}+/-{row['wall_ms']['ci95']:.2f}ms", flush=True)
        print(f"    PREREG Verdict (tol={thr}): {falsifier[str(thr)]}", flush=True)

    return {
        "single_op_ms": {
            "rust_ufno_ms": ru_ms,
            "pytorch_ufno_ms": pu_ms,
            "ufno_speedup": pu_ms / ru_ms,
            "rust_sweep_ms": rs_ms,
            "pytorch_sweep_ms": ps_ms,
            "sweep_speedup": ps_ms / rs_ms,
        },
        "per_budget": per_budget,
        "time_to_tol": ttt,
        "falsifier": falsifier,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("run_exp008_rust_cuda requires CUDA")

    nlom_path = "results/exp_007_ufno_plus/ufno_plus.nlom"
    tlog = json.loads(Path("results/exp_007_ufno_plus/tuning_log.json").read_text(encoding="utf-8"))
    best_name = tlog["best_config"]
    ckpt = torch.load(f"results/exp_007_ufno_plus/checkpoints/{best_name}.pt", map_location=device, weights_only=True)
    pt_model = SpectralLightPreconditioner(
        base_width=int(ckpt["config"]["base_width"]),
        modes=int(ckpt["config"]["modes"]),
    ).to(device)
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()

    cu_solver = nlo_rs.RustCudaSolver(nlom_path, 0)
    cpu_solver = nlo_rs.RustCpuSolver(nlom_path)
    seeds = list(TEST_SEEDS[:25])

    res_64 = _eval_resolution("64x64 D=16 g=0.0", 64, 16, 0.0, seeds, cu_solver, cpu_solver, pt_model, device, eval_cpu_solvers=True)
    res_128 = _eval_resolution("128x128 D=32 g=0.0 Zero-Shot", 128, 32, 0.0, seeds, cu_solver, cpu_solver, pt_model, device, eval_cpu_solvers=False)
    res_aniso = _eval_resolution("64x64 D=16 g=0.55 Aniso", 64, 16, 0.55, seeds, cu_solver, cpu_solver, pt_model, device, eval_cpu_solvers=False)

    payload = {
        "metadata": build_metadata(
            exp_id="exp_008_rust_cuda",
            seeds=seeds,
            config={"nlom_path": nlom_path, "n_params": cpu_solver.num_params(), "cuda_arch": "sm_86"},
            command=" ".join(sys.argv),
        ),
        "res_64x64_d16": res_64,
        "res_128x128_d32_zeroshot": res_128,
        "res_64x64_d16_aniso_g055": res_aniso,
    }
    save_json("results/exp_008_rust_cuda/results.json", payload)
    print("\nSaved results/exp_008_rust_cuda/results.json", flush=True)


if __name__ == "__main__":
    main()
