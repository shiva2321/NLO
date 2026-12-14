"""Train lightweight & one-shot residual-trained U-FNO variants on TRAIN_SEEDS (0..999) and tune on VAL_SEEDS (1000..1024)."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

import nlo_rs
from nlo.model.export_nlom import export_nlom_weights
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import VAL_SEEDS, generate_scene
from nlo.train.unsupervised_ufno import UFNOTrainConfig, train_ufno_operator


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


def eval_nlom_on_val(nlom_path: str, val_scenes: dict[tuple[int, int, float], list], methods: list[str]) -> dict:
    cu = nlo_rs.RustCudaSolver(nlom_path, 0)
    out = {}
    for (h, d, g), scenes in val_scenes.items():
        skey = f"{h}x{h}_d{d}_g{int(round(g*100))}"
        u_ms, s_ms = cu.profile_ops(h, h, d, iters=100, phase_g=g)
        out[skey] = {"ufno_ms": u_ms, "sweep_ms": s_ms}
        for m in methods:
            _ = cu.solve(m, *scenes[0], d, 10, 1e-3, 0.0)
        for thr in [1e-2, 1e-3]:
            out[skey][str(thr)] = {}
            for m in methods:
                sws, kms, wms = [], [], []
                for s_np in scenes:
                    t0 = time.perf_counter()
                    _, sw, _rel, k_ms, _ = cu.solve(m, *s_np, d, 80, thr, 0.0)
                    wms.append((time.perf_counter() - t0) * 1000.0)
                    sws.append(float(sw))
                    kms.append(float(k_ms))
                out[skey][str(thr)][m] = {
                    "sweeps": statistics.mean(sws),
                    "kern_ms": statistics.mean(kms),
                    "wall_ms": statistics.mean(wms),
                }
    return out


def main() -> None:
    dev = torch.device("cuda")
    eng64 = CudaRadiativeTransport2D(64, 64, 16, step_size=1.0).to(dev)
    out_dir = Path("results/exp_009_fast_wall")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        UFNOTrainConfig(
            name="lite_w8_m4_fgmres",
            steps=900,
            batch_size=4,
            unroll_k=5,
            lr=1.5e-3,
            base_width=8,
            modes=4,
            op_reg_weight=0.06,
            direct_res_weight=0.5,
            aniso_prob=0.35,
            seed=901,
            val_eval_every=300,
        ),
        UFNOTrainConfig(
            name="lite_w10_m4_direct",
            steps=900,
            batch_size=4,
            unroll_k=3,
            lr=1.4e-3,
            base_width=10,
            modes=4,
            op_reg_weight=0.10,
            direct_res_weight=2.5,
            aniso_prob=0.35,
            seed=902,
            val_eval_every=300,
        ),
        UFNOTrainConfig(
            name="oneshot_w16_m5_direct",
            steps=900,
            batch_size=4,
            unroll_k=2,
            lr=1.2e-3,
            base_width=16,
            modes=5,
            op_reg_weight=0.12,
            direct_res_weight=3.0,
            aniso_prob=0.35,
            seed=903,
            val_eval_every=300,
        ),
    ]

    val_seeds = list(VAL_SEEDS[:25])
    val_scenes = {}
    for (h, d, g) in [(64, 16, 0.0), (128, 32, 0.0), (64, 16, 0.55)]:
        lst = []
        for s in val_seeds:
            sc = generate_scene(seed=s, height=h, width=h, channels=3, device="cpu")
            sc.phase_g = g
            lst.append(_snp(sc))
        val_scenes[(h, d, g)] = lst

    baselines = eval_nlom_on_val("results/exp_007_ufno_plus/ufno_plus.nlom", val_scenes, ["gmres", "bicgstab", "ufno_fgmres", "oneshot_gmres"])
    candidates = {"exp007_ufno_plus": {"nlom_path": "results/exp_007_ufno_plus/ufno_plus.nlom", "val": baselines}}

    for cfg in configs:
        print(f"\n>>> Training {cfg.name} (bw={cfg.base_width}, m={cfg.modes}, unroll={cfg.unroll_k}, dir_w={cfg.direct_res_weight}) <<<", flush=True)
        ema_model, hist, train_meta = train_ufno_operator(cfg, eng64, dev, log_every=300)
        n_params = sum(p.numel() for p in ema_model.parameters())
        ckpt_p = ckpt_dir / f"{cfg.name}.pt"
        nlom_p = out_dir / f"{cfg.name}.nlom"
        torch.save({"config": cfg.__dict__, "state_dict": ema_model.state_dict(), "n_params": n_params}, ckpt_p)
        export_nlom_weights(ema_model, nlom_p)
        val_res = eval_nlom_on_val(str(nlom_p), val_scenes, ["ufno_fgmres", "oneshot_gmres", "oneshot_bicgstab", "fgmres_k1"])
        candidates[cfg.name] = {
            "n_params": n_params,
            "train_meta": train_meta,
            "nlom_path": str(nlom_p),
            "val": val_res,
        }

    # Pick best (candidate, method) minimizing average wall_ms ratio vs min(gmres, bicgstab) across all 3 setups @ 1e-2 & 1e-3
    best_score = float("inf")
    best_pair = None
    summary_rows = []
    for cname, cdata in candidates.items():
        val = cdata["val"]
        m_list = [k for k in val["64x64_d16_g0"]["0.001"].keys() if k not in ("gmres", "bicgstab")]
        for m in m_list:
            ratios = []
            for skey in ["64x64_d16_g0", "128x128_d32_g0", "64x64_d16_g55"]:
                base_val = baselines[skey]
                for thr in ["0.01", "0.001"]:
                    best_base_ms = min(base_val[thr]["gmres"]["kern_ms"], base_val[thr]["bicgstab"]["kern_ms"])
                    ratios.append(val[skey][thr][m]["kern_ms"] / best_base_ms)
            score = sum(ratios) / len(ratios)
            summary_rows.append({"candidate": cname, "method": m, "avg_kern_ratio_vs_best_base": score, "ratios": ratios})
            if score < best_score:
                best_score = score
                best_pair = (cname, m)

    print("\n=== EXP_009 VALIDATION SUMMARY (VAL_SEEDS 1000..1024) ===", flush=True)
    for skey in ["64x64_d16_g0", "128x128_d32_g0", "64x64_d16_g55"]:
        print(f"Setup {skey}: GMRES 1e-3={baselines[skey]['0.001']['gmres']} | BiCG 1e-3={baselines[skey]['0.001']['bicgstab']}", flush=True)
    for row in sorted(summary_rows, key=lambda r: r["avg_kern_ratio_vs_best_base"])[:8]:
        print(f"  {row['candidate']:22s} | {row['method']:16s} | ratio={row['avg_kern_ratio_vs_best_base']:.3f}", flush=True)
    print(f"Best pair: {best_pair} (ratio={best_score:.3f})", flush=True)

    log_payload = {
        "best_candidate": best_pair[0],
        "best_method": best_pair[1],
        "best_score": best_score,
        "summary": summary_rows,
        "candidates": candidates,
    }
    (out_dir / "tuning_log.json").write_text(json.dumps(log_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
