"""Tune scalar heuristic and up to 4 TrainConfig trials strictly on VAL_SEEDS (1000..1024)."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.physics.scene import VAL_SEEDS
from nlo.physics.transport import RadiativeTransport2D
from nlo.train.unsupervised import TrainConfig, evaluate_on_val, train_unsupervised, tune_scalar_heuristic_on_val


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0, dir_chunk=16).to(device)

    print("Tuning scalar heuristic on val_seeds...", flush=True)
    scalar_res = tune_scalar_heuristic_on_val(engine, device, val_count=25)
    print(f"Best scalar heuristic: alpha={scalar_res['best_alpha']} (omega={scalar_res['best_omega']})", flush=True)

    # Up to 4 configs per PREREG.md §5
    configs = [
        TrainConfig(name="cfg1_w16_k4_rel", steps=300, batch_size=4, unroll_k=4, lr=1.5e-3, base_width=16, loss_mode="rel_l2_weighted", seed=101),
        TrainConfig(name="cfg2_w16_k4_log", steps=400, batch_size=4, unroll_k=4, lr=1.5e-3, base_width=16, loss_mode="log_rel", seed=102),
        TrainConfig(name="cfg3_w18_k5_log", steps=500, batch_size=4, unroll_k=5, lr=1.2e-3, base_width=18, loss_mode="log_rel", seed=103),
    ]

    ckpt_dir = Path("results/exp_002_neural_solver/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    best_score = float("inf")
    best_cfg_name = ""

    for cfg in configs:
        model, train_hist = train_unsupervised(cfg, engine, device, log_every=100)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        val_metrics = evaluate_on_val(model, engine, device, val_count=25)
        ckpt_path = ckpt_dir / f"{cfg.name}.pt"
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "n_params": n_params}, ckpt_path)

        score = val_metrics["budget_4"]["mean_rel_res"]
        if score < best_score:
            best_score = score
            best_cfg_name = cfg.name

        trials.append({
            "config": cfg.__dict__,
            "n_params": n_params,
            "train_history": train_hist,
            "val_metrics": val_metrics,
            "checkpoint": str(ckpt_path),
        })
        print(
            f"--> VAL [{cfg.name}] params={n_params} | b2={val_metrics['budget_2']['mean_rel_res']:.4e} "
            f"| b4={val_metrics['budget_4']['mean_rel_res']:.4e} "
            f"| b8={val_metrics['budget_8']['mean_rel_res']:.4e} "
            f"| to_1e3={val_metrics['to_1e3']['conv']}/25 ({val_metrics['to_1e3']['mean_sweeps']:.1f} sw, {val_metrics['to_1e3']['mean_ms']:.1f} ms)",
            flush=True,
        )

    out = {
        "metadata": build_metadata(
            exp_id="exp_002_tuning",
            seeds=list(VAL_SEEDS[:25]),
            config={"val_count": 25},
            command=" ".join(sys.argv),
        ),
        "scalar_heuristic": scalar_res,
        "best_config": best_cfg_name,
        "trials": trials,
    }
    save_json("results/exp_002_neural_solver/tuning_log.json", out)
    print(f"Saved tuning_log.json; best_config={best_cfg_name}", flush=True)


if __name__ == "__main__":
    main()
