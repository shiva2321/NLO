"""Run 4th (final) validation config in PREREG budget and update tuning_log.json."""

from __future__ import annotations

import json
from pathlib import Path
import torch

from nlo.physics.transport import RadiativeTransport2D
from nlo.train.unsupervised import TrainConfig, evaluate_on_val, train_unsupervised


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    engine = RadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0, dir_chunk=16).to(device)

    cfg = TrainConfig(
        name="cfg4_w18_k5_stable",
        steps=600,
        batch_size=4,
        unroll_k=5,
        lr=6e-4,
        base_width=18,
        loss_mode="log_rel",
        grad_clip=0.5,
        seed=104,
    )
    model, train_hist = train_unsupervised(cfg, engine, device, log_every=100)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    val_metrics = evaluate_on_val(model, engine, device, val_count=25)

    ckpt_path = Path("results/exp_002_neural_solver/checkpoints") / f"{cfg.name}.pt"
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "n_params": n_params}, ckpt_path)

    print(
        f"--> VAL [{cfg.name}] params={n_params} | b2={val_metrics['budget_2']['mean_rel_res']:.4e} "
        f"| b4={val_metrics['budget_4']['mean_rel_res']:.4e} "
        f"| b8={val_metrics['budget_8']['mean_rel_res']:.4e} "
        f"| to_1e3={val_metrics['to_1e3']['conv']}/25 ({val_metrics['to_1e3']['mean_sweeps']:.1f} sw, {val_metrics['to_1e3']['mean_ms']:.1f} ms)",
        flush=True,
    )

    log_path = Path("results/exp_002_neural_solver/tuning_log.json")
    log_data = json.loads(log_path.read_text(encoding="utf-8"))
    # Avoid duplicate if re-run
    log_data["trials"] = [t for t in log_data["trials"] if t["config"]["name"] != cfg.name]
    log_data["trials"].append({
        "config": cfg.__dict__,
        "n_params": n_params,
        "train_history": train_hist,
        "val_metrics": val_metrics,
        "checkpoint": str(ckpt_path),
    })
    best_trial = min(log_data["trials"], key=lambda t: t["val_metrics"]["budget_4"]["mean_rel_res"])
    log_data["best_config"] = best_trial["config"]["name"]
    log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
    print(f"Updated tuning_log.json; best_config={log_data['best_config']}", flush=True)


if __name__ == "__main__":
    main()
