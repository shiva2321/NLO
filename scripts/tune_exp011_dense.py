"""Tune 2D and 3D dense-media U-FNO preconditioners strictly on VAL_SEEDS_DENSE (5500..5524)."""

from __future__ import annotations

import json
from pathlib import Path
import time

import nlo_rs
import numpy as np
import torch

from nlo.model.export_nlom import export_nlom_weights
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import VAL_SEEDS_DENSE, generate_dense_scene
from nlo.physics.transport_3d import VAL_SEEDS_DENSE_3D, generate_dense_scene_3d
from nlo.train.train_3d import UFNO3dTrainConfig, train_ufno3d_operator
from nlo.train.unsupervised_ufno import UFNOTrainConfig, train_ufno_operator


CANDS_2D = [
    UFNOTrainConfig(
        name="dense2d_w10_m6",
        steps=600,
        batch_size=4,
        unroll_k=5,
        lr=1.5e-3,
        base_width=10,
        modes=6,
        op_reg_weight=0.05,
        direct_res_weight=0.5,
        aniso_prob=0.35,
        dense_media=True,
        seed=5101,
        val_eval_every=200,
    ),
    UFNOTrainConfig(
        name="dense2d_w16_m6",
        steps=600,
        batch_size=4,
        unroll_k=5,
        lr=1.2e-3,
        base_width=16,
        modes=6,
        op_reg_weight=0.05,
        direct_res_weight=0.5,
        aniso_prob=0.35,
        dense_media=True,
        seed=5102,
        val_eval_every=200,
    ),
]

CANDS_3D = [
    (
        "dense3d_w8_m4",
        UFNO3dTrainConfig(
            base_width=8,
            modes=4,
            steps=220,
            accum_steps=4,
            unroll_k=4,
            lr=1.6e-3,
            ema_decay=0.90,
            eval_every=55,
            dense_media=True,
            seed=5201,
        ),
    ),
    (
        "dense3d_w10_m4",
        UFNO3dTrainConfig(
            base_width=10,
            modes=4,
            steps=220,
            accum_steps=4,
            unroll_k=4,
            lr=1.4e-3,
            ema_decay=0.90,
            eval_every=55,
            dense_media=True,
            seed=5202,
        ),
    ),
]


def _np2(sc):
    return (
        np.ascontiguousarray(sc.solid[0, 0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.albedo[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.wall_emission[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_a[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.sigma_s[0].detach().cpu().numpy(), dtype=np.float32),
        np.ascontiguousarray(sc.vol_emission[0].detach().cpu().numpy(), dtype=np.float32),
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


def _tune_2d(out_root: Path, dev: torch.device) -> dict:
    eng64 = CudaRadiativeTransport2D(64, 64, 16, step_size=1.0).to(dev)
    val_2d = [_np2(generate_dense_scene(s, 64, 64, 3, "cpu")) for s in VAL_SEEDS_DENSE]

    trained = []
    for cfg in CANDS_2D:
        nlom_p = out_root / f"{cfg.name}.nlom"
        ckpt_p = out_root / f"{cfg.name}.pt"
        if nlom_p.exists() and ckpt_p.exists():
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            trained.append((cfg.name, str(nlom_p), ckpt.get("summary", {}), 0.0, 0))
            print(f"[reuse 2D] {cfg.name}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n=== Training 2D Dense {cfg.name} ===", flush=True)
        model, hist, summary = train_ufno_operator(cfg, eng64, dev, log_every=200)
        export_nlom_weights(model, nlom_p)
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict(), "summary": summary}, ckpt_p)
        trained.append((cfg.name, str(nlom_p), summary, float(time.perf_counter() - t0), len(hist)))

    del eng64
    torch.cuda.empty_cache()

    cu = nlo_rs.RustCudaSolver(None, 0)
    cu.solve("gmres", *val_2d[0], 16, 120, 1e-3, 0.0)
    base = {}
    for tag, tol_v in [("1e-2", 1e-2), ("1e-3", 1e-3)]:
        gm_sw, gm_km, bi_sw, bi_km = [], [], [], []
        for a in val_2d:
            _, sg, _, kg, _ = cu.solve("gmres", *a, 16, 160, tol_v, 0.0)
            _, sb, _, kb, _ = cu.solve("bicgstab", *a, 16, 160, tol_v, 0.0)
            gm_sw.append(sg)
            gm_km.append(kg)
            bi_sw.append(sb)
            bi_km.append(kb)
        base[tag] = {
            "gmres_sw": float(np.mean(gm_sw)),
            "gmres_km": float(np.mean(gm_km)),
            "bicgstab_sw": float(np.mean(bi_sw)),
            "bicgstab_km": float(np.mean(bi_km)),
            "min_km": min(float(np.mean(gm_km)), float(np.mean(bi_km))),
        }
        print(f"[VAL 2D Dense tol={tag}] GMRES {np.mean(gm_sw):.2f}sw/{np.mean(gm_km):.2f}ms | BiCG {np.mean(bi_sw):.2f}sw/{np.mean(bi_km):.2f}ms", flush=True)

    methods = ["ufno_fgmres", "fgmres_k4", "fgmres_k2", "oneshot_gmres", "oneshot_bicgstab"]
    cands_out = {}
    best_sel = None
    best_score = 1e9
    for cname, nlom_p, summary, train_s, _ in trained:
        cu_c = nlo_rs.RustCudaSolver(nlom_p, 0)
        cu_c.solve("ufno_fgmres", *val_2d[0], 16, 40, 1e-3, 0.0)
        modes_d = {}
        for mode in methods:
            sw2, km2, sw3, km3 = [], [], [], []
            for a in val_2d:
                _, s2, _, k2, _ = cu_c.solve(mode, *a, 16, 160, 1e-2, 0.0)
                _, s3, _, k3, _ = cu_c.solve(mode, *a, 16, 160, 1e-3, 0.0)
                sw2.append(s2)
                km2.append(k2)
                sw3.append(s3)
                km3.append(k3)
            r2 = float(np.mean(km2)) / max(1e-6, base["1e-2"]["min_km"])
            r3 = float(np.mean(km3)) / max(1e-6, base["1e-3"]["min_km"])
            mr = 0.5 * (r2 + r3)
            rec = {
                "sw_1e2": float(np.mean(sw2)),
                "km_1e2": float(np.mean(km2)),
                "sw_1e3": float(np.mean(sw3)),
                "km_1e3": float(np.mean(km3)),
                "ratio_1e2": r2,
                "ratio_1e3": r3,
                "mean_ratio": mr,
            }
            modes_d[mode] = rec
            print(f"  [2D {cname} | {mode:16s}] 1e-2: {rec['sw_1e2']:.2f}sw/{rec['km_1e2']:.2f}ms | 1e-3: {rec['sw_1e3']:.2f}sw/{rec['km_1e3']:.2f}ms (r={mr:.3f})", flush=True)
            if mr < best_score:
                best_score = mr
                best_sel = {"name": cname, "mode": mode, "nlom_path": nlom_p, **rec}
        cands_out[cname] = {"summary": summary, "train_s": train_s, "nlom_path": nlom_p, "modes": modes_d}
        del cu_c

    (out_root / "best2d.nlom").write_bytes(Path(best_sel["nlom_path"]).read_bytes())
    return {"val_baseline": base, "candidates": cands_out, "selected": best_sel}


def _tune_3d(out_root: Path) -> dict:
    val_3d = [_np3(generate_dense_scene_3d(s, 32, 32, 32, device="cpu")) for s in VAL_SEEDS_DENSE_3D]
    cu = nlo_rs.RustCudaSolver3D(None, 0)

    trained = []
    for cname, cfg in CANDS_3D:
        c_dir = out_root / "candidates_3d" / cname
        sum_p = c_dir / "train_summary.json"
        nlom3_p = c_dir / "ufno3d.nlom3"
        if sum_p.exists() and nlom3_p.exists():
            ts = json.loads(sum_p.read_text(encoding="utf-8"))
            trained.append((cname, ts, 0.0))
            print(f"[reuse 3D] {cname}", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n=== Training 3D Dense {cname} ===", flush=True)
        ts = train_ufno3d_operator(cfg, c_dir, cu_val=cu)
        trained.append((cname, ts, float(time.perf_counter() - t0)))

    torch.cuda.empty_cache()
    cu.solve("gmres", *val_3d[0], 26, 60, 1e-3)
    base = {}
    for tag, tol_v in [("1e-2", 1e-2), ("1e-3", 1e-3)]:
        gm_sw, gm_km, bi_sw, bi_km = [], [], [], []
        for a in val_3d:
            _, sg, _, kg, _ = cu.solve("gmres", *a, 26, 150, tol_v)
            _, sb, _, kb, _ = cu.solve("bicgstab", *a, 26, 150, tol_v)
            gm_sw.append(sg)
            gm_km.append(kg)
            bi_sw.append(sb)
            bi_km.append(kb)
        base[tag] = {
            "gmres_sw": float(np.mean(gm_sw)),
            "gmres_km": float(np.mean(gm_km)),
            "bicgstab_sw": float(np.mean(bi_sw)),
            "bicgstab_km": float(np.mean(bi_km)),
            "min_km": min(float(np.mean(gm_km)), float(np.mean(bi_km))),
        }
        print(f"[VAL 3D Dense tol={tag}] GMRES {np.mean(gm_sw):.2f}sw/{np.mean(gm_km):.2f}ms | BiCG {np.mean(bi_sw):.2f}sw/{np.mean(bi_km):.2f}ms", flush=True)

    methods = ["ufno_fgmres", "fgmres_k4", "fgmres_k2", "oneshot_gmres", "oneshot_bicgstab"]
    cands_out = {}
    best_sel = None
    best_score = 1e9
    for cname, ts, train_s in trained:
        nlom3 = ts["nlom3_path"]
        cu.load_nlom3(nlom3)
        cu.solve("ufno_fgmres", *val_3d[0], 26, 40, 1e-3)
        modes_d = {}
        for mode in methods:
            sw2, km2, sw3, km3 = [], [], [], []
            for a in val_3d:
                _, s2, _, k2, _ = cu.solve(mode, *a, 26, 150, 1e-2)
                _, s3, _, k3, _ = cu.solve(mode, *a, 26, 150, 1e-3)
                sw2.append(s2)
                km2.append(k2)
                sw3.append(s3)
                km3.append(k3)
            r2 = float(np.mean(km2)) / max(1e-6, base["1e-2"]["min_km"])
            r3 = float(np.mean(km3)) / max(1e-6, base["1e-3"]["min_km"])
            mr = 0.5 * (r2 + r3)
            rec = {
                "sw_1e2": float(np.mean(sw2)),
                "km_1e2": float(np.mean(km2)),
                "sw_1e3": float(np.mean(sw3)),
                "km_1e3": float(np.mean(km3)),
                "ratio_1e2": r2,
                "ratio_1e3": r3,
                "mean_ratio": mr,
            }
            modes_d[mode] = rec
            print(f"  [3D {cname} | {mode:16s}] 1e-2: {rec['sw_1e2']:.2f}sw/{rec['km_1e2']:.2f}ms | 1e-3: {rec['sw_1e3']:.2f}sw/{rec['km_1e3']:.2f}ms (r={mr:.3f})", flush=True)
            if mr < best_score:
                best_score = mr
                best_sel = {"name": cname, "mode": mode, "nlom3_path": nlom3, **rec}
        cands_out[cname] = {"num_params": ts["num_params"], "train_s": train_s, "nlom3_path": nlom3, "modes": modes_d}

    (out_root / "best3d.nlom3").write_bytes(Path(best_sel["nlom3_path"]).read_bytes())
    return {"val_baseline": base, "candidates": cands_out, "selected": best_sel}


def main() -> None:
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".integrity"))
    from results_meta import build_meta, write_results

    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "2d", "3d"], default="all")
    args = ap.parse_args()

    out_root = Path("results/exp_011_dense_media")
    out_root.mkdir(parents=True, exist_ok=True)
    log_p = out_root / "tuning_log.json"
    payload = json.loads(log_p.read_text(encoding="utf-8")) if log_p.exists() else {}

    if args.phase in ("all", "2d"):
        payload["dense_2d"] = _tune_2d(out_root, torch.device("cuda"))
        torch.cuda.empty_cache()
        meta2 = build_meta("exp_011_dense_media_tune", list(VAL_SEEDS_DENSE), {"phase": args.phase}, repo_root=Path(__file__).resolve().parents[1])
        write_results(log_p, payload, meta2)

    if args.phase in ("all", "3d"):
        payload["dense_3d"] = _tune_3d(out_root)
        meta3 = build_meta("exp_011_dense_media_tune", list(VAL_SEEDS_DENSE), {"phase": args.phase}, repo_root=Path(__file__).resolve().parents[1])
        write_results(log_p, payload, meta3)

    print(f"\nSaved tuning log to {log_p}", flush=True)


if __name__ == "__main__":
    main()
