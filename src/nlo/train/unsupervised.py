"""Unsupervised physics-residual training utilities."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import torch

from nlo.model.optimizer_net import NeuralLightOptimizer, solve_neural_iterative
from nlo.physics.scene import TRAIN_SEEDS, VAL_SEEDS, generate_batch, generate_scene
from nlo.physics.solvers import solve_overrelaxed
from nlo.physics.transport import RadiativeTransport2D


@dataclass
class TrainConfig:
    name: str
    steps: int = 400
    batch_size: int = 4
    unroll_k: int = 4
    lr: float = 1.5e-3
    base_width: int = 16
    loss_mode: str = "rel_l2_weighted"  # "rel_l2_weighted" or "log_rel"
    grad_clip: float = 1.0
    seed: int = 42


def train_unsupervised(
    cfg: TrainConfig,
    engine: RadiativeTransport2D,
    device: torch.device,
    log_every: int = 50,
) -> tuple[NeuralLightOptimizer, list[dict[str, float]]]:
    """Train NeuralLightOptimizer strictly from physics equation residuals on TRAIN_SEEDS."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    train_pool = list(TRAIN_SEEDS)

    model = NeuralLightOptimizer(num_dirs=engine.num_dirs, base_width=cfg.base_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=cfg.lr * 0.05)

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    model.train()
    for step in range(1, cfg.steps + 1):
        batch_seeds = rng.sample(train_pool, cfg.batch_size)
        # Mix high-albedo hard scenes (80%) and moderate-albedo scenes (20%)
        high_alb = (step % 5 != 0)
        scene = generate_batch(
            batch_seeds,
            height=engine.height,
            width=engine.width,
            channels=3,
            device=device,
            high_albedo=high_alb,
        )

        optimizer.zero_grad()
        B = cfg.batch_size
        rad = torch.zeros((B, engine.num_dirs, 3, engine.height, engine.width), device=device)
        rp = torch.zeros_like(rad)
        dp = torch.zeros_like(rad)

        with torch.no_grad():
            g = engine.step_source_iteration(rad, scene)
            qn = torch.sqrt((g ** 2).sum(dim=(1, 2, 3, 4)) + 1e-12)  # (B,)

        total_loss = torch.zeros((), device=device)
        step_rels: list[float] = []

        for k in range(cfg.unroll_k):
            rc = g - rad
            delta = model(rc, rp, dp, scene)
            nxt = torch.relu(g + delta)
            dp = nxt - rad
            rp = rc
            rad = nxt
            g = engine.step_source_iteration(rad, scene)

            res_norm = torch.sqrt(((g - rad) ** 2).sum(dim=(1, 2, 3, 4)) + 1e-12)
            rel_k = res_norm / qn  # (B,)
            step_rels.append(float(rel_k.mean().item()))

            if cfg.loss_mode == "log_rel":
                total_loss = total_loss + torch.log(rel_k + 1e-4).mean()
            else:
                # Emphasize deeper convergence steps without ignoring early jump
                weight = 1.0 + 0.5 * k
                total_loss = total_loss + weight * rel_k.mean()

        total_loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % log_every == 0 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            rec = {
                "step": float(step),
                "loss": float(total_loss.item()),
                "rel_step1": step_rels[0],
                "rel_last": step_rels[-1],
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"[{cfg.name}] step {step:4d}/{cfg.steps} | loss={rec['loss']:.4f} "
                f"| rel1={rec['rel_step1']:.4e} | rel{cfg.unroll_k}={rec['rel_last']:.4e} "
                f"| {elapsed:.1f}s",
                flush=True,
            )

    model.eval()
    return model, history


def evaluate_on_val(
    model: NeuralLightOptimizer,
    engine: RadiativeTransport2D,
    device: torch.device,
    val_count: int = 25,
) -> dict[str, Any]:
    """Evaluate trained model on disjoint VAL_SEEDS."""
    seeds = list(VAL_SEEDS[:val_count])
    metrics: dict[str, Any] = {}
    for budget in [2, 4, 8]:
        rels, times = [], []
        for s in seeds:
            sc = generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
            qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
            res = solve_neural_iterative(engine, model, sc, max_sweeps=budget, tol=None, q_norm=qn)
            rels.append(res.rel_residual)
            times.append(res.elapsed_ms)
        metrics[f"budget_{budget}"] = {
            "mean_rel_res": sum(rels) / len(rels),
            "max_rel_res": max(rels),
            "mean_ms": sum(times) / len(times),
        }

    # Time / sweeps to 1e-3
    sweeps_1e3, ms_1e3, conv = [], [], 0
    for s in seeds:
        sc = generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
        qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
        res = solve_neural_iterative(engine, model, sc, max_sweeps=64, tol=1e-3, q_norm=qn)
        sweeps_1e3.append(float(res.sweeps))
        ms_1e3.append(res.elapsed_ms)
        if res.rel_residual <= 1e-3:
            conv += 1
    metrics["to_1e3"] = {
        "conv": conv,
        "total": len(seeds),
        "mean_sweeps": sum(sweeps_1e3) / len(sweeps_1e3),
        "mean_ms": sum(ms_1e3) / len(ms_1e3),
    }
    return metrics


def tune_scalar_heuristic_on_val(
    engine: RadiativeTransport2D, device: torch.device, val_count: int = 25
) -> dict[str, Any]:
    """Tune scalar heuristic alpha in I_{k+1} = max(0, G_k + alpha * r_k) on VAL_SEEDS."""
    seeds = list(VAL_SEEDS[:val_count])
    best_alpha = 0.0
    best_rel = float("inf")
    trials = []
    for alpha in [0.1, 0.2, 0.3, 0.5]:
        rels = []
        for s in seeds:
            sc = generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
            qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
            # Notice G_k + alpha * r_k = (1 + alpha)*G_k - alpha*I_k -> omega = 1 + alpha!
            res = solve_overrelaxed(engine, sc, omega=1.0 + alpha, max_sweeps=4, tol=None, q_norm=qn)
            rels.append(res.rel_residual)
        mean_rel = sum(rels) / len(rels)
        trials.append({"alpha": alpha, "mean_rel_at_4_sweeps": mean_rel})
        if mean_rel < best_rel:
            best_rel = mean_rel
            best_alpha = alpha
    return {"best_alpha": best_alpha, "best_omega": 1.0 + best_alpha, "trials": trials}
