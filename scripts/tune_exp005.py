"""Tune up to 2 V3TrainConfig trials strictly on VAL_SEEDS (1000..1024) for exp_005."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.physics.scene import VAL_SEEDS
from nlo.physics.transport import RadiativeTransport2D
from nlo.train.unsupervised_v3 import V3TrainConfig, evaluate_v3_on_val, train_v3_replay


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0, dir_chunk=16).to(device)

    configs = [
        V3TrainConfig(name="v3_w16_k4_ema", steps=800, batch_size=4, unroll_k=4, lr=6.0e-4, base_width=16, fresh_frac=0.5, seed=401),
        V3TrainConfig(name="v3_w16_k5_ema", steps=1000, batch_size=4, unroll_k=5, lr=5.0e-4, base_width=16, fresh_frac=0.4, seed=402),
    ]

    ckpt_dir = Path("results/exp_005_fast_v3/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    best_score = float("inf")
    best_cfg_name = ""

    for cfg in configs:
        model, hist = train_v3_replay(cfg, engine, device, log_every=200)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        val_m = evaluate_v3_on_val(model, engine, device, val_count=25)
        ckpt_path = ckpt_dir / f"{cfg.name}.pt"
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "n_params": n_params}, ckpt_path)

        v3 = val_m["nlo_v3"]
        va = val_m["nlo_v3_aa"]
        score = min(v3["to_1e3"]["mean_ms"], va["to_1e3"]["mean_ms"])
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
        print(
            f"--> VAL [{cfg.name}] params={n_params}\n"
            f"    nlo_v3:    b2={v3['budget_2']['mean_rel_res']:.4e} b4={v3['budget_4']['mean_rel_res']:.4e} b8={v3['budget_8']['mean_rel_res']:.4e} | to_1e3={v3['to_1e3']['conv']}/25 ({v3['to_1e3']['mean_sweeps']:.1f} sw, {v3['to_1e3']['mean_ms']:.1f} ms)\n"
            f"    nlo_v3_aa: b2={va['budget_2']['mean_rel_res']:.4e} b4={va['budget_4']['mean_rel_res']:.4e} b8={va['budget_8']['mean_rel_res']:.4e} | to_1e3={va['to_1e3']['conv']}/25 ({va['to_1e3']['mean_sweeps']:.1f} sw, {va['to_1e3']['mean_ms']:.1f} ms)",
            flush=True,
        )

    out = {
        "metadata": build_metadata(
            exp_id="exp_005_tuning",
            seeds=list(VAL_SEEDS[:25]),
            config={"val_count": 25},
            command=" ".join(sys.argv),
        ),
        "best_config": best_cfg_name,
        "trials": trials,
    }
    save_json("results/exp_005_fast_v3/tuning_log.json", out)
    print(f"Saved tuning_log.json; best_config={best_cfg_name}", flush=True)


if __name__ == "__main__":
    main()
