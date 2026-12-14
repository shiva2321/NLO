"""Tune 3 candidate 3D U-FNO preconditioners on TRAIN_SEEDS_3D (3000..3499) and select strictly on VAL_SEEDS_3D (3500..3524)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import nlo_rs
import numpy as np
import torch

from nlo.physics.transport_3d import VAL_SEEDS_3D, generate_scene_3d
from nlo.train.train_3d import UFNO3dTrainConfig, train_ufno3d_operator


CANDIDATES = [
    ("lite3d_w6_m2", UFNO3dTrainConfig(base_width=6, modes=2, steps=200, accum_steps=4, unroll_k=4, lr=2.0e-3, ema_decay=0.90, eval_every=50, seed=41)),
    ("std3d_w8_m3", UFNO3dTrainConfig(base_width=8, modes=3, steps=200, accum_steps=4, unroll_k=4, lr=1.7e-3, ema_decay=0.90, eval_every=50, seed=42)),
    ("wide3d_w12_m3", UFNO3dTrainConfig(base_width=12, modes=3, steps=200, accum_steps=4, unroll_k=4, lr=1.4e-3, ema_decay=0.90, eval_every=50, seed=43)),
]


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


def main() -> None:
    out_root = Path("results/exp_010_3d_gi")
    out_root.mkdir(parents=True, exist_ok=True)
    val_scenes = [_scene_np(generate_scene_3d(s, 32, 32, 32, device="cpu")) for s in VAL_SEEDS_3D]

    # Single reused CUDA context across training + back-to-back VAL_SEEDS_3D benchmark
    cu = nlo_rs.RustCudaSolver3D(None, 0)
    cu.solve("gmres", *val_scenes[0], 26, 40, 1e-3)

    trained = []
    for name, cfg in CANDIDATES:
        t0 = time.perf_counter()
        c_dir = out_root / "candidates" / name
        print(f"\n=== Training 3D candidate {name} (bw={cfg.base_width}, m={cfg.modes}, steps={cfg.steps}, k={cfg.unroll_k}) ===")
        train_sum = train_ufno3d_operator(cfg, c_dir, cu_val=cu)
        trained.append((name, train_sum, float(time.perf_counter() - t0)))

    # Evaluate baselines and all 3 trained candidates back-to-back in the same session window
    torch.cuda.empty_cache()
    val_base = {}
    for tol_tag, tol_v in [("1e-2", 1e-2), ("1e-3", 1e-3)]:
        gm_sw, gm_km, gm_wm, bi_sw, bi_km, bi_wm = [], [], [], [], [], []
        cu.solve("gmres", *val_scenes[0], 26, 40, tol_v)
        for args in val_scenes:
            t0 = time.perf_counter()
            _, sw_g, _, k_g, _ = cu.solve("gmres", *args, 26, 40, tol_v)
            w_g = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            _, sw_b, _, k_b, _ = cu.solve("bicgstab", *args, 26, 40, tol_v)
            w_b = (time.perf_counter() - t1) * 1000.0
            gm_sw.append(sw_g); gm_km.append(k_g); gm_wm.append(w_g)
            bi_sw.append(sw_b); bi_km.append(k_b); bi_wm.append(w_b)
        val_base[tol_tag] = {
            "gmres_sweeps": float(np.mean(gm_sw)),
            "gmres_kern_ms": float(np.mean(gm_km)),
            "gmres_wall_ms": float(np.mean(gm_wm)),
            "bicgstab_sweeps": float(np.mean(bi_sw)),
            "bicgstab_kern_ms": float(np.mean(bi_km)),
            "bicgstab_wall_ms": float(np.mean(bi_wm)),
            "min_base_kern_ms": min(float(np.mean(gm_km)), float(np.mean(bi_km))),
        }
        print(
            f"[VAL 32^3 tol={tol_tag}] GMRES: {np.mean(gm_sw):.2f} sw / {np.mean(gm_km):.2f} ms | "
            f"BiCG: {np.mean(bi_sw):.2f} sw / {np.mean(bi_km):.2f} ms"
        )

    tuning_log = {"val_baseline": val_base, "candidates": []}
    best_entry = None
    best_score = 1e9

    for name, train_sum, train_s in trained:
        nlom3 = train_sum["nlom3_path"]
        cu.load_nlom3(nlom3)
        sw_ms, uf_ms = cu.profile_ops(32, 32, 32, 26, 40, 0.0)
        cu.solve("ufno_fgmres", *val_scenes[0], 26, 40, 1e-3)

        cand_modes = {}
        for mode in ["ufno_fgmres", "oneshot_gmres"]:
            sws_2, kms_2, wms_2 = [], [], []
            sws_3, kms_3, wms_3 = [], [], []
            for args in val_scenes:
                t_a = time.perf_counter()
                _, sw2, _, k2, _ = cu.solve(mode, *args, 26, 40, 1e-2)
                w2 = (time.perf_counter() - t_a) * 1000.0
                t_b = time.perf_counter()
                _, sw3, _, k3, _ = cu.solve(mode, *args, 26, 40, 1e-3)
                w3 = (time.perf_counter() - t_b) * 1000.0
                sws_2.append(sw2); kms_2.append(k2); wms_2.append(w2)
                sws_3.append(sw3); kms_3.append(k3); wms_3.append(w3)
            r2 = float(np.mean(kms_2)) / max(1e-6, val_base["1e-2"]["min_base_kern_ms"])
            r3 = float(np.mean(kms_3)) / max(1e-6, val_base["1e-3"]["min_base_kern_ms"])
            mean_r = 0.5 * (r2 + r3)
            rec = {
                "val_sweeps_1e2": float(np.mean(sws_2)),
                "val_kern_ms_1e2": float(np.mean(kms_2)),
                "val_wall_ms_1e2": float(np.mean(wms_2)),
                "val_sweeps_1e3": float(np.mean(sws_3)),
                "val_kern_ms_1e3": float(np.mean(kms_3)),
                "val_wall_ms_1e3": float(np.mean(wms_3)),
                "kern_ratio_vs_best_base_1e2": r2,
                "kern_ratio_vs_best_base_1e3": r3,
                "mean_kern_ratio": mean_r,
            }
            assert np.isfinite(kms_2).all() and np.isfinite(kms_3).all(), f"Non-finite latency in {name} {mode}"
            assert np.mean(sws_3) >= 2.0, f"Suspiciously small sweep count in {name} {mode}: {np.mean(sws_3)}"
            cand_modes[mode] = rec
            print(
                f"  [{name} | {mode}] tol=1e-2: {rec['val_sweeps_1e2']:.2f} sw / {rec['val_kern_ms_1e2']:.2f} ms (r={r2:.3f}) | "
                f"tol=1e-3: {rec['val_sweeps_1e3']:.2f} sw / {rec['val_kern_ms_1e3']:.2f} ms (r={r3:.3f})"
            )
            if mean_r < best_score:
                best_score = mean_r
                best_entry = {"name": name, "mode": mode, "nlom3_path": nlom3, **rec}

        tuning_log["candidates"].append({
            "name": name,
            "num_params": train_sum["num_params"],
            "sweep_ms": sw_ms,
            "ufno_ms": uf_ms,
            "train_s": train_s,
            "init_val_sweeps": train_sum["init_val_sweeps"],
            "best_val_sweeps": train_sum["best_val_sweeps"],
            "modes": cand_modes,
        })

    tuning_log["selected"] = best_entry
    (out_root / "tuning_log.json").write_text(json.dumps(tuning_log, indent=2), encoding="utf-8")
    best_bytes = Path(best_entry["nlom3_path"]).read_bytes()
    (out_root / "best3d.nlom3").write_bytes(best_bytes)
    print(f"\nSelected strictly on VAL_SEEDS_3D: {best_entry['name']} ({best_entry['mode']}) -> best3d.nlom3")


if __name__ == "__main__":
    main()
