"""Frozen held-out test evaluation for exp_009_fast_wall on TEST_SEEDS (2000..2024)."""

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
from nlo.model.export_nlom import export_nlom_weights
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import TEST_SEEDS, generate_scene


def summary_stats(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "sd": sd, "ci95": ci95, "min": min(vals), "max": max(vals)}


def _snp(sc):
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
    cu_best: nlo_rs.RustCudaSolver,
    cu_untrained: nlo_rs.RustCudaSolver,
    best_method: str,
    device: torch.device,
) -> dict[str, Any]:
    eng = CudaRadiativeTransport2D(h, h, d, step_size=1.0).to(device)
    u_ms, s_ms = cu_best.profile_ops(h, h, d, iters=100, phase_g=phase_g)

    sc_w = generate_scene(seed=1000, height=h, width=h, channels=3, device=device)
    sc_w.phase_g = phase_g
    sw_np = _snp(sc_w)
    for m in ["gmres", "bicgstab", "ufno_fgmres", "oneshot_gmres", "fgmres_k1", "blind_zero", "source_iter"]:
        _ = cu_best.solve(m, *sw_np, d, 4, None, 0.0)
        _ = cu_untrained.solve("oneshot_gmres", *sw_np, d, 4, None, 0.0)

    refs: dict[int, tuple[np.ndarray, tuple[Any, ...], Any]] = {}
    for s in seeds:
        sc = generate_scene(seed=s, height=h, width=h, channels=3, device=device)
        sc.phase_g = phase_g
        with torch.no_grad():
            qn = float(eng.primary_emission(sc).norm().item()) + 1e-8
            ref_res = solve_gmres(eng, sc, max_sweeps=120, tol=1e-7, q_norm=qn)
            ref_phi = eng.fluence(ref_res.radiance)[0].detach().cpu().numpy()
        refs[s] = (ref_phi, _snp(sc), sc)

    # Solvers under test: (name, solver_obj, method_str)
    solver_specs = [
        (f"best_{best_method}", cu_best, best_method),
        ("lite_ufno_fgmres", cu_best, "ufno_fgmres"),
        ("lite_fgmres_k1", cu_best, "fgmres_k1"),
        ("ctrl_untrained_oneshot", cu_untrained, "oneshot_gmres"),
        ("ctrl_blind_zero", cu_best, "blind_zero"),
        ("base_gmres", cu_best, "gmres"),
        ("base_bicgstab", cu_best, "bicgstab"),
        ("base_source_iter", cu_best, "source_iter"),
    ]

    ttt: dict[str, Any] = {}
    for thr in [1e-2, 1e-3]:
        tkey = str(thr)
        ttt[tkey] = {}
        for name, solver, mstr in solver_specs:
            sws, kms, wms, conv = [], [], [], 0
            for s in seeds:
                _, s_np, _ = refs[s]
                t0 = time.perf_counter()
                _, sw, rel, k_ms, _ = solver.solve(mstr, *s_np, d, 80, thr, 0.0)
                w_ms = (time.perf_counter() - t0) * 1000.0
                sws.append(float(sw))
                kms.append(float(k_ms))
                wms.append(float(w_ms))
                if rel <= thr:
                    conv += 1
            ttt[tkey][name] = {
                "converged_count": conv,
                "total_seeds": len(seeds),
                "sweeps": summary_stats(sws),
                "kern_ms": summary_stats(kms),
                "wall_ms": summary_stats(wms),
                "per_seed_sweeps": sws,
                "per_seed_kern_ms": kms,
                "per_seed_wall_ms": wms,
            }

    # Dynamic temporal warm-start test: move a light source by 4 pixels and measure cold vs warm solve to 1e-3
    cold_sw, cold_ms, warm_sw, warm_ms = [], [], [], []
    for s in seeds:
        _, s_np, sc = refs[s]
        rad0, _, _, _, _ = cu_best.solve("gmres", *s_np, d, 80, 1e-4, 0.0)
        sc_p = sc.clone() if hasattr(sc, "clone") else sc
        solid, alb, w_em, sa, ss, v_em, pg = s_np
        v_shifted = np.roll(v_em, shift=3, axis=-1)
        v_shifted = np.ascontiguousarray(v_shifted * (1.0 - solid[None]), dtype=np.float32)
        s_moved = (solid, alb, w_em, sa, ss, v_shifted, pg)

        t0 = time.perf_counter()
        _, sw_c, _, kc, _ = cu_best.solve("bicgstab", *s_moved, d, 80, 1e-3, 0.0, None)
        tc = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _, sw_w, _, kw_m, _ = cu_best.solve("bicgstab", *s_moved, d, 80, 1e-3, 0.0, rad0)
        tw = (time.perf_counter() - t0) * 1000.0

        cold_sw.append(float(sw_c))
        cold_ms.append(float(tc))
        warm_sw.append(float(sw_w))
        warm_ms.append(float(tw))

    # Strict PREREG falsifier checks for best_<method>
    falsifier = {}
    bname = f"best_{best_method}"
    for thr in ["0.01", "0.001"]:
        rb = ttt[thr][bname]
        rg = ttt[thr]["base_gmres"]
        rbi = ttt[thr]["base_bicgstab"]
        run = ttt[thr]["ctrl_untrained_oneshot"]
        beats_gm_sw = rb["sweeps"]["mean"] < rg["sweeps"]["mean"]
        beats_bi_sw = rb["sweeps"]["mean"] < rbi["sweeps"]["mean"]
        beats_gm_wall = rb["wall_ms"]["mean"] < rg["wall_ms"]["mean"]
        beats_bi_wall = rb["wall_ms"]["mean"] < rbi["wall_ms"]["mean"]
        beats_gm_kern = rb["kern_ms"]["mean"] < rg["kern_ms"]["mean"]
        beats_bi_kern = rb["kern_ms"]["mean"] < rbi["kern_ms"]["mean"]
        beats_untrained = rb["sweeps"]["mean"] < run["sweeps"]["mean"]
        passed = beats_gm_sw and beats_bi_sw and beats_gm_wall and beats_bi_wall and beats_untrained
        falsifier[thr] = {
            "beats_gmres_sweeps": beats_gm_sw,
            "beats_bicgstab_sweeps": beats_bi_sw,
            "beats_gmres_wall": beats_gm_wall,
            "beats_bicgstab_wall": beats_bi_wall,
            "beats_gmres_kern": beats_gm_kern,
            "beats_bicgstab_kern": beats_bi_kern,
            "beats_untrained": beats_untrained,
            "verdict": "SUPPORTED" if passed else "REFUTED",
        }

    print(f"\n=== [exp_009 {label}] (ufno={u_ms:.3f}ms, sweep={s_ms:.3f}ms) ===", flush=True)
    for thr in ["0.01", "0.001"]:
        print(f"  -- Tol <= {thr} --", flush=True)
        for name, _, _ in solver_specs:
            r = ttt[thr][name]
            print(
                f"    {name:24s} | conv={r['converged_count']}/{r['total_seeds']} "
                f"| sw={r['sweeps']['mean']:.2f}+/-{r['sweeps']['ci95']:.2f} "
                f"| kern={r['kern_ms']['mean']:.2f}+/-{r['kern_ms']['ci95']:.2f}ms "
                f"| wall={r['wall_ms']['mean']:.2f}+/-{r['wall_ms']['ci95']:.2f}ms",
                flush=True,
            )
        print(f"    FALSIFIER: {falsifier[thr]}", flush=True)
    print(
        f"  -- Dynamic Perturbation Warm-Start (tol=1e-3): "
        f"Cold={summary_stats(cold_sw)['mean']:.2f} sw ({summary_stats(cold_ms)['mean']:.2f} ms) "
        f"vs Warm={summary_stats(warm_sw)['mean']:.2f} sw ({summary_stats(warm_ms)['mean']:.2f} ms)",
        flush=True,
    )

    return {
        "single_op_ms": {"ufno_ms": u_ms, "sweep_ms": s_ms},
        "time_to_tol": ttt,
        "warm_start_dynamic": {
            "cold_sweeps": summary_stats(cold_sw),
            "cold_wall_ms": summary_stats(cold_ms),
            "warm_sweeps": summary_stats(warm_sw),
            "warm_wall_ms": summary_stats(warm_ms),
        },
        "falsifier": falsifier,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("run_exp009_eval requires CUDA")

    tlog = json.loads(Path("results/exp_009_fast_wall/tuning_log.json").read_text(encoding="utf-8"))
    best_cand = tlog["best_candidate"]
    best_method = tlog["best_method"]
    nlom_path = tlog["candidates"][best_cand]["nlom_path"]

    ckpt = torch.load(f"results/exp_009_fast_wall/checkpoints/{best_cand}.pt", map_location="cpu", weights_only=True)
    bw = int(ckpt["config"]["base_width"])
    modes = int(ckpt["config"]["modes"])

    # Deterministic untrained null control of identical width/modes
    torch.manual_seed(777)
    untrained = SpectralLightPreconditioner(base_width=bw, modes=modes)
    untrained_nlom = "results/exp_009_fast_wall/untrained_ctrl.nlom"
    export_nlom_weights(untrained, untrained_nlom)

    cu_best = nlo_rs.RustCudaSolver(nlom_path, 0)
    cu_untrained = nlo_rs.RustCudaSolver(untrained_nlom, 0)
    seeds = list(TEST_SEEDS[:25])

    res_64 = _eval_resolution("64x64 D=16 g=0.0", 64, 16, 0.0, seeds, cu_best, cu_untrained, best_method, device)
    res_128 = _eval_resolution("128x128 D=32 g=0.0 Zero-Shot", 128, 32, 0.0, seeds, cu_best, cu_untrained, best_method, device)
    res_aniso = _eval_resolution("64x64 D=16 g=0.55 Aniso", 64, 16, 0.55, seeds, cu_best, cu_untrained, best_method, device)

    payload = {
        "metadata": build_metadata(
            exp_id="exp_009_fast_wall",
            seeds=seeds,
            config={
                "best_candidate": best_cand,
                "best_method": best_method,
                "nlom_path": nlom_path,
                "base_width": bw,
                "modes": modes,
                "n_params": sum(p.numel() for p in untrained.parameters()),
            },
            command=" ".join(sys.argv),
        ),
        "res_64x64_d16": res_64,
        "res_128x128_d32_zeroshot": res_128,
        "res_64x64_d16_aniso_g055": res_aniso,
    }
    save_json("results/exp_009_fast_wall/results.json", payload)
    print("\nSaved results/exp_009_fast_wall/results.json", flush=True)


if __name__ == "__main__":
    main()
