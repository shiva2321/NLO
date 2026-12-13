"""Replay-buffer unsupervised physics-residual trainer for FastLightOptimizerV2."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import torch

from nlo.model.fast_optimizer_net import (
    FastLightOptimizerV2,
    solve_fast_neural_iterative,
    solve_neural_precond_anderson,
)
from nlo.physics.scene import TRAIN_SEEDS, VAL_SEEDS, generate_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class FastTrainConfig:
    name: str
    steps: int = 600
    batch_size: int = 4
    unroll_k: int = 3
    lr: float = 1e-3
    base_width: int = 16
    replay_pool_size: int = 32
    max_replay_age: int = 15
    fresh_frac: float = 0.5
    grad_clip: float = 0.5
    seed: int = 201


def _stack_scenes(scenes: list[SceneFields]) -> SceneFields:
    return SceneFields(
        solid=torch.cat([s.solid for s in scenes], dim=0),
        albedo=torch.cat([s.albedo for s in scenes], dim=0),
        wall_emission=torch.cat([s.wall_emission for s in scenes], dim=0),
        sigma_a=torch.cat([s.sigma_a for s in scenes], dim=0),
        sigma_s=torch.cat([s.sigma_s for s in scenes], dim=0),
        vol_emission=torch.cat([s.vol_emission for s in scenes], dim=0),
        phase_g=0.0,
    )


def _new_slot(
    rng: random.Random,
    train_pool: list[int],
    engine: RadiativeTransport2D,
    device: torch.device,
    high_albedo_prob: float = 0.8,
) -> dict[str, Any]:
    s = rng.choice(train_pool)
    sc = generate_scene(
        seed=s,
        height=engine.height,
        width=engine.width,
        channels=3,
        device=device,
        high_albedo=(rng.random() < high_albedo_prob),
    )
    sc.phase_g = 0.0
    rad = torch.zeros((1, engine.num_dirs, 3, engine.height, engine.width), device=device)
    with torch.no_grad():
        g = engine.step_source_iteration(rad, sc)
        qn = torch.sqrt((g ** 2).sum(dim=(1, 2, 3, 4)) + 1e-12)
    return {
        "scene": sc,
        "rad": rad,
        "g": g,
        "rp": torch.zeros_like(rad),
        "dp": torch.zeros_like(rad),
        "qn": qn,
        "age": 0,
    }


def train_fast_v2_replay(
    cfg: FastTrainConfig,
    engine: RadiativeTransport2D,
    device: torch.device,
    log_every: int = 100,
) -> tuple[FastLightOptimizerV2, list[dict[str, float]]]:
    """Train FastLightOptimizerV2 unsupervised from physics residuals + trajectory replay."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    train_pool = list(TRAIN_SEEDS)

    model = FastLightOptimizerV2(num_dirs=engine.num_dirs, base_width=cfg.base_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=cfg.lr * 0.05)

    pool = [_new_slot(rng, train_pool, engine, device) for _ in range(cfg.replay_pool_size)]
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    n_fresh = max(1, int(round(cfg.batch_size * cfg.fresh_frac)))
    n_replay = cfg.batch_size - n_fresh

    model.train()
    for step in range(1, cfg.steps + 1):
        fresh_slots = [_new_slot(rng, train_pool, engine, device) for _ in range(n_fresh)]
        replay_indices = rng.sample(range(cfg.replay_pool_size), n_replay) if n_replay > 0 else []
        chosen_slots = fresh_slots + [pool[idx] for idx in replay_indices]

        scene = _stack_scenes([sl["scene"] for sl in chosen_slots])
        rad = torch.cat([sl["rad"] for sl in chosen_slots], dim=0)
        g = torch.cat([sl["g"] for sl in chosen_slots], dim=0)
        rp = torch.cat([sl["rp"] for sl in chosen_slots], dim=0)
        dp = torch.cat([sl["dp"] for sl in chosen_slots], dim=0)
        qn = torch.cat([sl["qn"] for sl in chosen_slots], dim=0)

        optimizer.zero_grad()
        total_loss = torch.zeros((), device=device)
        step_rels: list[float] = []

        for _ in range(cfg.unroll_k):
            rc = g - rad
            delta = model(rc, rp, dp, scene, engine=engine)
            nxt = torch.relu(g + delta)
            dp = nxt - rad
            rp = rc
            rad = nxt
            g = engine.step_source_iteration(rad, scene)

            res_norm = torch.sqrt(((g - rad) ** 2).sum(dim=(1, 2, 3, 4)) + 1e-12)
            rel_k = res_norm / qn
            step_rels.append(float(rel_k.mean().item()))
            total_loss = total_loss + torch.log(rel_k + 1e-5).mean()

        total_loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        # Update replay pool with detached states (resetting converged or old trajectories)
        with torch.no_grad():
            final_rel = torch.sqrt(((g - rad) ** 2).sum(dim=(1, 2, 3, 4)) + 1e-12) / qn
            for b_i, sl in enumerate(chosen_slots):
                age_new = sl["age"] + cfg.unroll_k
                if age_new >= cfg.max_replay_age or float(final_rel[b_i].item()) < 1e-4:
                    updated = _new_slot(rng, train_pool, engine, device)
                else:
                    updated = {
                        "scene": sl["scene"],
                        "rad": rad[b_i : b_i + 1].detach(),
                        "g": g[b_i : b_i + 1].detach(),
                        "rp": rp[b_i : b_i + 1].detach(),
                        "dp": dp[b_i : b_i + 1].detach(),
                        "qn": sl["qn"],
                        "age": age_new,
                    }
                if b_i < n_fresh:
                    # Insert fresh trajectories into random replay slots to keep pool diverse
                    pool[rng.randrange(cfg.replay_pool_size)] = updated
                else:
                    pool[replay_indices[b_i - n_fresh]] = updated

        if step == 1 or step % log_every == 0 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            rec = {
                "step": float(step),
                "loss": float(total_loss.item()),
                "rel_start": step_rels[0],
                "rel_end": step_rels[-1],
                "elapsed_s": elapsed,
            }
            history.append(rec)
            print(
                f"[{cfg.name}] step {step:4d}/{cfg.steps} | loss={rec['loss']:.4f} "
                f"| rel_start={rec['rel_start']:.4e} | rel_end={rec['rel_end']:.4e} | {elapsed:.1f}s",
                flush=True,
            )

    model.eval()
    return model, history


def evaluate_fast_v2_on_val(
    model: FastLightOptimizerV2,
    engine: RadiativeTransport2D,
    device: torch.device,
    val_count: int = 25,
) -> dict[str, Any]:
    """Evaluate both pure FastV2 and FastV2-preconditioned Anderson on VAL_SEEDS."""
    seeds = list(VAL_SEEDS[:val_count])
    results: dict[str, Any] = {}

    for mode_name, fn_budget, fn_thr in [
        (
            "pure_v2",
            lambda sc, b, qn: solve_fast_neural_iterative(engine, model, sc, max_sweeps=b, tol=None, q_norm=qn),
            lambda sc, qn: solve_fast_neural_iterative(engine, model, sc, max_sweeps=64, tol=1e-3, q_norm=qn),
        ),
        (
            "precond_anderson",
            lambda sc, b, qn: solve_neural_precond_anderson(engine, model, sc, history=4, max_sweeps=b, tol=None, q_norm=qn),
            lambda sc, qn: solve_neural_precond_anderson(engine, model, sc, history=4, max_sweeps=64, tol=1e-3, q_norm=qn),
        ),
    ]:
        mode_res: dict[str, Any] = {}
        for budget in [2, 4, 8]:
            rels, times = [], []
            for s in seeds:
                sc = generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
                qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
                res = fn_budget(sc, budget, qn)
                rels.append(res.rel_residual)
                times.append(res.elapsed_ms)
            mode_res[f"budget_{budget}"] = {
                "mean_rel_res": sum(rels) / len(rels),
                "max_rel_res": max(rels),
                "mean_ms": sum(times) / len(times),
            }
        sws, ms_l, conv = [], [], 0
        for s in seeds:
            sc = generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
            qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
            res = fn_thr(sc, qn)
            sws.append(float(res.sweeps))
            ms_l.append(res.elapsed_ms)
            if res.rel_residual <= 1e-3:
                conv += 1
        mode_res["to_1e3"] = {
            "conv": conv,
            "total": len(seeds),
            "mean_sweeps": sum(sws) / len(sws),
            "mean_ms": sum(ms_l) / len(ms_l),
        }
        results[mode_name] = mode_res
    return results
