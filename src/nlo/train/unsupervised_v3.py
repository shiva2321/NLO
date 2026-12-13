"""Unsupervised replay trainer with EMA stabilization for FastLightOptimizerV3."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from typing import Any

import torch

from nlo.model.fast_v3 import (
    FastLightOptimizerV3,
    prepare_scene_cache,
    solve_v3_iterative,
    solve_v3_precond_anderson,
)
from nlo.physics.scene import TRAIN_SEEDS, VAL_SEEDS, generate_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class V3TrainConfig:
    name: str
    steps: int = 800
    batch_size: int = 4
    unroll_k: int = 4
    lr: float = 6.0e-4
    base_width: int = 16
    replay_pool_size: int = 32
    max_replay_age: int = 16
    fresh_frac: float = 0.5
    ema_decay: float = 0.985
    grad_clip: float = 0.5
    seed: int = 401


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
) -> dict[str, Any]:
    s = rng.choice(train_pool)
    sc = generate_scene(
        seed=s,
        height=engine.height,
        width=engine.width,
        channels=3,
        device=device,
        high_albedo=(rng.random() < 0.8),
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


def train_v3_replay(
    cfg: V3TrainConfig,
    engine: RadiativeTransport2D,
    device: torch.device,
    log_every: int = 200,
) -> tuple[FastLightOptimizerV3, list[dict[str, float]]]:
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    train_pool = list(TRAIN_SEEDS)

    model = FastLightOptimizerV3(num_dirs=engine.num_dirs, base_width=cfg.base_width).to(device)
    ema_model = copy.deepcopy(model).eval()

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
        cache = prepare_scene_cache(engine, scene)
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
            delta = model(rc, rp, dp, cache)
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

        # Update EMA weights
        with torch.no_grad():
            d = cfg.ema_decay
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(d).add_(p.data, alpha=1.0 - d)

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

    ema_model.eval()
    return ema_model, history


def evaluate_v3_on_val(
    model: FastLightOptimizerV3,
    engine: RadiativeTransport2D,
    device: torch.device,
    val_count: int = 25,
) -> dict[str, Any]:
    seeds = list(VAL_SEEDS[:val_count])
    results: dict[str, Any] = {}
    for mode_name, fn_b, fn_thr in [
        (
            "nlo_v3",
            lambda sc, b, qn: solve_v3_iterative(engine, model, sc, max_sweeps=b, tol=None, q_norm=qn),
            lambda sc, qn: solve_v3_iterative(engine, model, sc, max_sweeps=64, tol=1e-3, q_norm=qn),
        ),
        (
            "nlo_v3_aa",
            lambda sc, b, qn: solve_v3_precond_anderson(engine, model, sc, history=4, max_sweeps=b, tol=None, q_norm=qn),
            lambda sc, qn: solve_v3_precond_anderson(engine, model, sc, history=4, max_sweeps=64, tol=1e-3, q_norm=qn),
        ),
    ]:
        mode_res: dict[str, Any] = {}
        for budget in [2, 4, 8]:
            rels, times = [], []
            for s in seeds:
                sc = generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
                qn = float(engine.primary_emission(sc).norm().item()) + 1e-8
                res = fn_b(sc, budget, qn)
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
