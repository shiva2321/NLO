"""Tune 3 UFNOTrainConfig trials (capacity + mixed anisotropy) strictly on VAL_SEEDS for exp_007."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.model.export_nlom import export_nlom_weights
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import VAL_SEEDS, generate_scene
from nlo.physics.solvers import solve_bicgstab
from nlo.train.unsupervised_ufno import UFNOTrainConfig, train_ufno_operator


def _eval_val_subset(
    engine: CudaRadiativeTransport2D,
    val_scenes: list,
    solve_fn,
    phase_g: float = 0.0,
) -> dict[str, float]:
    for sc in val_scenes:
        sc.phase_g = phase_g
    _ = solve_fn(val_scenes[0], 60, 1e-3)
    sweeps, ms, conv, b4_vals = [], [], 0, []
    for sc in val_scenes:
        res = solve_fn(sc, 80, 1e-3)
        sweeps.append(res.sweeps)
        ms.append(res.elapsed_ms)
        if res.rel_residual <= 1e-3:
            conv += 1
        b4_vals.append(solve_fn(sc, 4, None).rel_residual)
    return {
        "conv_1e3": conv,
        "mean_sweeps_1e3": sum(sweeps) / len(sweeps),
        "mean_ms_1e3": sum(ms) / len(ms),
        "mean_rel_b4": sum(b4_vals) / len(b4_vals),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("tune_exp007 requires CUDA")

    eng64 = CudaRadiativeTransport2D(64, 64, 16, step_size=1.0).to(device)
    eng128 = CudaRadiativeTransport2D(128, 128, 32, step_size=1.0).to(device)

    val_seeds = list(VAL_SEEDS[:25])
    val64 = [generate_scene(s, height=64, width=64, device=device) for s in val_seeds]
    val128 = [generate_scene(s, height=128, width=128, device=device) for s in val_seeds]

    base64 = {
        "gmres": _eval_val_subset(eng64, val64, lambda sc, m, t: solve_gmres(eng64, sc, m, t), 0.0),
        "bicg": _eval_val_subset(eng64, val64, lambda sc, m, t: solve_bicgstab(eng64, sc, m, t), 0.0),
        "gmres_g055": _eval_val_subset(eng64, val64, lambda sc, m, t: solve_gmres(eng64, sc, m, t), 0.55),
    }
    print(f"VAL baselines: {base64}", flush=True)

    configs = [
        UFNOTrainConfig(
            name="ufno_plus_w12_m4",
            steps=1000,
            batch_size=4,
            unroll_k=5,
            lr=1.4e-3,
            base_width=12,
            modes=4,
            op_reg_weight=0.06,
            tail_frac=0.5,
            aniso_prob=0.35,
            max_phase_g=0.70,
            seed=701,
        ),
        UFNOTrainConfig(
            name="ufno_plus_w14_m5",
            steps=1200,
            batch_size=4,
            unroll_k=5,
            lr=1.2e-3,
            base_width=14,
            modes=5,
            op_reg_weight=0.06,
            tail_frac=0.5,
            aniso_prob=0.40,
            max_phase_g=0.70,
            seed=702,
        ),
        UFNOTrainConfig(
            name="ufno_plus_w16_m5_aniso",
            steps=1200,
            batch_size=4,
            unroll_k=5,
            lr=1.0e-3,
            base_width=16,
            modes=5,
            op_reg_weight=0.05,
            tail_frac=0.5,
            aniso_prob=0.40,
            max_phase_g=0.70,
            seed=703,
        ),
    ]

    ckpt_dir = Path("results/exp_007_ufno_plus/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    best_score = float("inf")
    best_cfg_name = ""

    for cfg in configs:
        model, hist, summary = train_ufno_operator(cfg, eng64, device, log_every=200)
        n_params = summary["n_params"]
        ckpt_path = ckpt_dir / f"{cfg.name}.pt"
        torch.save(
            {"state_dict": model.state_dict(), "config": cfg.__dict__, "n_params": n_params, "summary": summary},
            ckpt_path,
        )

        m64 = _eval_val_subset(eng64, val64, lambda sc, m, t: solve_fgmres(eng64, model, sc, m, t), 0.0)
        m128 = _eval_val_subset(eng128, val128, lambda sc, m, t: solve_fgmres(eng128, model, sc, m, t), 0.0)
        m64_aniso = _eval_val_subset(eng64, val64, lambda sc, m, t: solve_fgmres(eng64, model, sc, m, t), 0.55)

        # Selection score balances sweep efficiency across 64x64, 128x128 zero-shot, g=0.55, and latency
        score = m64["mean_sweeps_1e3"] + 0.5 * m128["mean_sweeps_1e3"] + 0.5 * m64_aniso["mean_sweeps_1e3"] + 0.05 * m64["mean_ms_1e3"]
        if score < best_score:
            best_score = score
            best_cfg_name = cfg.name
            export_nlom_weights(model, "results/exp_007_ufno_plus/ufno_plus.nlom")

        trials.append(
            {
                "config": cfg.__dict__,
                "n_params": n_params,
                "summary": summary,
                "train_history": hist,
                "val_64x64_g0": m64,
                "val_128x128_g0": m128,
                "val_64x64_g055": m64_aniso,
                "checkpoint": str(ckpt_path),
            }
        )
        print(
            f"--> VAL [{cfg.name}] params={n_params}\n"
            f"    64x64 g=0.0 : sw={m64['mean_sweeps_1e3']:.2f} ({m64['mean_ms_1e3']:.1f} ms), b4={m64['mean_rel_b4']:.4e}\n"
            f"    128x128 D32 : sw={m128['mean_sweeps_1e3']:.2f} ({m128['mean_ms_1e3']:.1f} ms), b4={m128['mean_rel_b4']:.4e}\n"
            f"    64x64 g=0.55: sw={m64_aniso['mean_sweeps_1e3']:.2f} ({m64_aniso['mean_ms_1e3']:.1f} ms), b4={m64_aniso['mean_rel_b4']:.4e}",
            flush=True,
        )

    out = {
        "metadata": build_metadata(
            exp_id="exp_007_tuning",
            seeds=val_seeds,
            config={"val_count": 25},
            command=" ".join(sys.argv),
        ),
        "val_baselines": base64,
        "best_config": best_cfg_name,
        "trials": trials,
    }
    save_json("results/exp_007_ufno_plus/tuning_log.json", out)
    print(f"Saved results/exp_007_ufno_plus/tuning_log.json; best_config={best_cfg_name}", flush=True)


if __name__ == "__main__":
    main()
