"""Tune up to 3 UFNOTrainConfig trials strictly on VAL_SEEDS (1000..1024) using CUDA transport."""

from __future__ import annotations

import sys
from pathlib import Path
import torch

from nlo.eval.meta import build_metadata, save_json
from nlo.model.ufno_fgmres import SpectralLightPreconditioner, solve_fgmres, solve_gmres
from nlo.physics.cuda_transport import CudaRadiativeTransport2D
from nlo.physics.scene import VAL_SEEDS, generate_scene
from nlo.physics.solvers import solve_anderson, solve_bicgstab, solve_source_iteration
from nlo.train.unsupervised_ufno import UFNOTrainConfig, train_ufno_operator


def _eval_solver_on_val(
    name: str,
    engine: CudaRadiativeTransport2D,
    val_scenes: list,
    solve_fn,
) -> dict[str, float]:
    # Warmup once before timing
    _ = solve_fn(val_scenes[0], 100, 1e-3)
    sweeps, ms, conv = [], [], 0
    for sc in val_scenes:
        res = solve_fn(sc, 100, 1e-3)
        sweeps.append(res.sweeps)
        ms.append(res.elapsed_ms)
        if res.rel_residual <= 1e-3:
            conv += 1
    b4_vals = [solve_fn(sc, 4, None).rel_residual for sc in val_scenes]
    return {
        "conv_1e3": conv,
        "mean_sweeps_1e3": sum(sweeps) / len(sweeps),
        "mean_ms_1e3": sum(ms) / len(ms),
        "mean_rel_b4": sum(b4_vals) / len(b4_vals),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("tune_exp006 requires CUDA")

    eng64 = CudaRadiativeTransport2D(height=64, width=64, num_dirs=16, step_size=1.0).to(device)
    eng128 = CudaRadiativeTransport2D(height=128, width=128, num_dirs=32, step_size=1.0).to(device)

    val_seeds = list(VAL_SEEDS[:25])
    val64 = [generate_scene(s, height=64, width=64, device=device) for s in val_seeds]
    val128 = [generate_scene(s, height=128, width=128, device=device) for s in val_seeds]

    # Reference classical validation baselines
    base64 = {
        "si": _eval_solver_on_val("si", eng64, val64, lambda sc, m, t: solve_source_iteration(eng64, sc, m, t)),
        "and": _eval_solver_on_val("and", eng64, val64, lambda sc, m, t: solve_anderson(eng64, sc, history=5, max_sweeps=m, tol=t)),
        "bicg": _eval_solver_on_val("bicg", eng64, val64, lambda sc, m, t: solve_bicgstab(eng64, sc, max_sweeps=m, tol=t)),
        "gmres": _eval_solver_on_val("gmres", eng64, val64, lambda sc, m, t: solve_gmres(eng64, sc, max_sweeps=m, tol=t)),
    }
    base128 = {
        "bicg": _eval_solver_on_val("bicg", eng128, val128, lambda sc, m, t: solve_bicgstab(eng128, sc, max_sweeps=m, tol=t)),
        "gmres": _eval_solver_on_val("gmres", eng128, val128, lambda sc, m, t: solve_gmres(eng128, sc, max_sweeps=m, tol=t)),
    }
    print(f"VAL 64x64 baselines: {base64}", flush=True)
    print(f"VAL 128x128 baselines: {base128}", flush=True)

    configs = [
        UFNOTrainConfig(
            name="ufno_w16_m5_k4",
            steps=800,
            batch_size=4,
            unroll_k=4,
            lr=1.2e-3,
            base_width=16,
            modes=5,
            op_reg_weight=0.08,
            tail_frac=0.5,
            seed=601,
        ),
        UFNOTrainConfig(
            name="ufno_w16_m5_k5",
            steps=1000,
            batch_size=4,
            unroll_k=5,
            lr=1.0e-3,
            base_width=16,
            modes=5,
            op_reg_weight=0.05,
            tail_frac=0.5,
            seed=602,
        ),
        UFNOTrainConfig(
            name="ufno_w14_m5_k5",
            steps=1000,
            batch_size=4,
            unroll_k=5,
            lr=1.2e-3,
            base_width=14,
            modes=5,
            op_reg_weight=0.10,
            tail_frac=0.25,
            seed=603,
        ),
    ]

    for c in configs:
        tmp = SpectralLightPreconditioner(base_width=c.base_width, modes=c.modes)
        np = sum(p.numel() for p in tmp.parameters())
        assert np < 100_000, f"Config {c.name} exceeds 100K params: {np}"

    ckpt_dir = Path("results/exp_006_ufno_fgmres/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    best_score = float("inf")
    best_cfg_name = ""

    for cfg in configs:
        model, hist, summary = train_ufno_operator(cfg, eng64, device, log_every=200)
        n_params = summary["n_params"]
        ckpt_path = ckpt_dir / f"{cfg.name}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": cfg.__dict__,
                "n_params": n_params,
                "summary": summary,
            },
            ckpt_path,
        )

        m64 = _eval_solver_on_val(cfg.name, eng64, val64, lambda sc, m, t: solve_fgmres(eng64, model, sc, max_sweeps=m, tol=t))
        m128 = _eval_solver_on_val(cfg.name, eng128, val128, lambda sc, m, t: solve_fgmres(eng128, model, sc, max_sweeps=m, tol=t))
        # Selection score balances 64x64 runtime/sweeps and zero-shot 128x128 sweeps/runtime
        score = m64["mean_ms_1e3"] + 0.5 * m128["mean_ms_1e3"]
        if score < best_score:
            best_score = score
            best_cfg_name = cfg.name

        trials.append(
            {
                "config": cfg.__dict__,
                "n_params": n_params,
                "summary": summary,
                "train_history": hist,
                "val_64x64": m64,
                "val_128x128_zeroshot": m128,
                "checkpoint": str(ckpt_path),
            }
        )
        print(
            f"--> VAL [{cfg.name}] params={n_params}\n"
            f"    64x64 D=16 : conv={m64['conv_1e3']}/25, sw={m64['mean_sweeps_1e3']:.2f}, ms={m64['mean_ms_1e3']:.2f}, b4={m64['mean_rel_b4']:.4e}\n"
            f"    128x128 D32: conv={m128['conv_1e3']}/25, sw={m128['mean_sweeps_1e3']:.2f}, ms={m128['mean_ms_1e3']:.2f}, b4={m128['mean_rel_b4']:.4e}",
            flush=True,
        )

    out = {
        "metadata": build_metadata(
            exp_id="exp_006_tuning",
            seeds=val_seeds,
            config={"val_count": 25},
            command=" ".join(sys.argv),
        ),
        "val_baselines_64x64": base64,
        "val_baselines_128x128": base128,
        "best_config": best_cfg_name,
        "trials": trials,
    }
    save_json("results/exp_006_ufno_fgmres/tuning_log.json", out)
    print(f"Saved tuning_log.json; best_config={best_cfg_name}", flush=True)


if __name__ == "__main__":
    main()
