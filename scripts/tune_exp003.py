"""Tune up to 3 FastTrainConfig trials strictly on VAL_SEEDS (1000..1024) for exp_003."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.physics.scene import VAL_SEEDS
from nlo.physics.transport import RadiativeTransport2D
from nlo.train.unsupervised_v2 import FastTrainConfig, evaluate_fast_v2_on_val, train_fast_v2_replay


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0, dir_chunk=16).to(device)

    configs = [
        FastTrainConfig(name="v2_w16_k3_replay", steps=600, batch_size=4, unroll_k=3, lr=1.0e-3, base_width=16, fresh_frac=0.5, seed=201),
        FastTrainConfig(name="v2_w16_k4_replay", steps=700, batch_size=4, unroll_k=4, lr=8.0e-4, base_width=16, fresh_frac=0.5, seed=202),
        FastTrainConfig(name="v2_w18_k4_replay", steps=800, batch_size=4, unroll_k=4, lr=6.0e-4, base_width=18, fresh_frac=0.5, seed=203),
    ]

    ckpt_dir = Path("results/exp_003_fast_hybrid/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    best_score = float("inf")
    best_cfg_name = ""

    for cfg in configs:
        model, hist = train_fast_v2_replay(cfg, engine, device, log_every=200)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        val_m = evaluate_fast_v2_on_val(model, engine, device, val_count=25)
        ckpt_path = ckpt_dir / f"{cfg.name}.pt"
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "n_params": n_params}, ckpt_path)

        # Selection criterion: fastest pure_v2 sweeps to 1e-3 (tie-break by b4 residual)
        score = val_m["pure_v2"]["to_1e3"]["mean_sweeps"] + val_m["pure_v2"]["budget_4"]["mean_rel_res"]
        if score < best_score:
            best_score = score
            best_cfg_name = cfg.name

        trials.append({
            "config": cfg.__dict__,
            "n_params": n_params,
            "train_history": hist,
            "val_metrics": val_m,
            "checkpoint": str(ckpt_path),
        })
        pv = val_m["pure_v2"]
        pa = val_m["precond_anderson"]
        print(
            f"--> VAL [{cfg.name}] params={n_params}\n"
            f"    pure_v2:          b2={pv['budget_2']['mean_rel_res']:.4e} b4={pv['budget_4']['mean_rel_res']:.4e} b8={pv['budget_8']['mean_rel_res']:.4e} | to_1e3={pv['to_1e3']['conv']}/25 ({pv['to_1e3']['mean_sweeps']:.1f} sw, {pv['to_1e3']['mean_ms']:.1f} ms)\n"
            f"    precond_anderson: b2={pa['budget_2']['mean_rel_res']:.4e} b4={pa['budget_4']['mean_rel_res']:.4e} b8={pa['budget_8']['mean_rel_res']:.4e} | to_1e3={pa['to_1e3']['conv']}/25 ({pa['to_1e3']['mean_sweeps']:.1f} sw, {pa['to_1e3']['mean_ms']:.1f} ms)",
            flush=True,
        )

    out = {
        "metadata": build_metadata(
            exp_id="exp_003_tuning",
            seeds=list(VAL_SEEDS[:25]),
            config={"val_count": 25},
            command=" ".join(sys.argv),
        ),
        "best_config": best_cfg_name,
        "trials": trials,
    }
    save_json("results/exp_003_fast_hybrid/tuning_log.json", out)
    print(f"Saved tuning_log.json; best_config={best_cfg_name}", flush=True)


if __name__ == "__main__":
    main()
