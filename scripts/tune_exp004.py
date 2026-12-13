"""Tune up to 2 SourceTrainConfig trials strictly on VAL_SEEDS (1000..1024) for exp_004."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.physics.scene import VAL_SEEDS
from nlo.physics.transport import RadiativeTransport2D
from nlo.train.unsupervised_source import SourceTrainConfig, evaluate_source_on_val, train_source_replay


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0, dir_chunk=16).to(device)

    configs = [
        SourceTrainConfig(name="src_w14_k4_r1", steps=700, batch_size=4, unroll_k=4, lr=1.0e-3, base_width=14, seed=301),
        SourceTrainConfig(name="src_w14_k5_r2", steps=900, batch_size=4, unroll_k=5, lr=7.0e-4, base_width=14, seed=302),
    ]

    ckpt_dir = Path("results/exp_004_source_space/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    best_score = float("inf")
    best_cfg_name = ""

    for cfg in configs:
        model, hist = train_source_replay(cfg, engine, device, log_every=200)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        val_m = evaluate_source_on_val(model, engine, device, val_count=25)
        ckpt_path = ckpt_dir / f"{cfg.name}.pt"
        torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "n_params": n_params}, ckpt_path)

        sn = val_m["source_nlo"]
        sa = val_m["source_nlo_aa"]
        score = sn["to_1e3"]["mean_sweeps"] + sn["budget_4"]["mean_rel_res"]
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
            f"    source_nlo:    b2={sn['budget_2']['mean_rel_res']:.4e} b4={sn['budget_4']['mean_rel_res']:.4e} b8={sn['budget_8']['mean_rel_res']:.4e} | to_1e3={sn['to_1e3']['conv']}/25 ({sn['to_1e3']['mean_sweeps']:.1f} sw, {sn['to_1e3']['mean_ms']:.1f} ms)\n"
            f"    source_nlo_aa: b2={sa['budget_2']['mean_rel_res']:.4e} b4={sa['budget_4']['mean_rel_res']:.4e} b8={sa['budget_8']['mean_rel_res']:.4e} | to_1e3={sa['to_1e3']['conv']}/25 ({sa['to_1e3']['mean_sweeps']:.1f} sw, {sa['to_1e3']['mean_ms']:.1f} ms)",
            flush=True,
        )

    out = {
        "metadata": build_metadata(
            exp_id="exp_004_tuning",
            seeds=list(VAL_SEEDS[:25]),
            config={"val_count": 25},
            command=" ".join(sys.argv),
        ),
        "best_config": best_cfg_name,
        "trials": trials,
    }
    save_json("results/exp_004_source_space/tuning_log.json", out)
    print(f"Saved tuning_log.json; best_config={best_cfg_name}", flush=True)


if __name__ == "__main__":
    main()
