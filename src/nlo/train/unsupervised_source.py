"""Unsupervised Source-Space replay trainer for SourceLightOptimizer."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any

import torch

from nlo.model.source_optimizer_net import (
    SourceLightOptimizer,
    solve_source_neural,
    solve_source_neural_anderson,
)
from nlo.physics.scene import TRAIN_SEEDS, VAL_SEEDS, generate_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class SourceTrainConfig:
    name: str
    steps: int = 800
    batch_size: int = 4
    unroll_k: int = 4
    lr: float = 1.0e-3
    base_width: int = 14
    replay_pool_size: int = 32
    max_replay_age: int = 16
    fresh_frac: float = 0.5
    grad_clip: float = 0.5
    seed: int = 301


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


def _new_source_slot(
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
    D = engine.num_dirs
    H, W = engine.height, engine.width
    sw = sc.wall_emission * sc.solid
    sv = sc.vol_emission.unsqueeze(1).expand(1, D, 3, H, W) * (1.0 - sc.solid.unsqueeze(1))

    with torch.no_grad():
        rad = engine.transport_sweep(sw, sv, sc)
        gw, gv = engine.compute_sources(rad, sc)
        rw0 = gw - sw
        rv0 = gv - sv
        s0_norm = torch.sqrt((rw0 ** 2).sum(dim=(1, 2, 3)) + (rv0.mean(dim=1) ** 2).sum(dim=(1, 2, 3)) + 1e-12)

    return {
        "scene": sc,
        "sw": sw,
        "sv": sv,
        "gw": gw,
        "gv": gv,
        "rwp": torch.zeros_like(sw),
        "rvp": torch.zeros_like(sv),
        "dwp": torch.zeros_like(sw),
        "dvp": torch.zeros_like(sv),
        "s0_norm": s0_norm,
        "age": 0,
    }


def train_source_replay(
    cfg: SourceTrainConfig,
    engine: RadiativeTransport2D,
    device: torch.device,
    log_every: int = 200,
) -> tuple[SourceLightOptimizer, list[dict[str, float]]]:
    """Train SourceLightOptimizer unsupervised from Source-Space physics residuals."""
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    train_pool = list(TRAIN_SEEDS)

    model = SourceLightOptimizer(base_width=cfg.base_width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=cfg.lr * 0.05)

    pool = [_new_source_slot(rng, train_pool, engine, device) for _ in range(cfg.replay_pool_size)]
    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    n_fresh = max(1, int(round(cfg.batch_size * cfg.fresh_frac)))
    n_replay = cfg.batch_size - n_fresh

    model.train()
    for step in range(1, cfg.steps + 1):
        fresh_slots = [_new_source_slot(rng, train_pool, engine, device) for _ in range(n_fresh)]
        replay_indices = rng.sample(range(cfg.replay_pool_size), n_replay) if n_replay > 0 else []
        chosen = fresh_slots + [pool[idx] for idx in replay_indices]

        scene = _stack_scenes([sl["scene"] for sl in chosen])
        sw = torch.cat([sl["sw"] for sl in chosen], dim=0)
        sv = torch.cat([sl["sv"] for sl in chosen], dim=0)
        gw = torch.cat([sl["gw"] for sl in chosen], dim=0)
        gv = torch.cat([sl["gv"] for sl in chosen], dim=0)
        rwp = torch.cat([sl["rwp"] for sl in chosen], dim=0)
        rvp = torch.cat([sl["rvp"] for sl in chosen], dim=0)
        dwp = torch.cat([sl["dwp"] for sl in chosen], dim=0)
        dvp = torch.cat([sl["dvp"] for sl in chosen], dim=0)
        s0_norm = torch.cat([sl["s0_norm"] for sl in chosen], dim=0)

        optimizer.zero_grad()
        total_loss = torch.zeros((), device=device)
        step_rels: list[float] = []

        for _ in range(cfg.unroll_k):
            rw = gw - sw
            rv = gv - sv
            dw, dv = model(rw, rv, rwp, rvp, dwp, dvp, scene)
            sw_nxt = torch.relu(gw + dw) * scene.solid
            sv_nxt = torch.relu(gv + dv) * (1.0 - scene.solid.unsqueeze(1))

            dwp = sw_nxt - sw
            dvp = sv_nxt - sv
            rwp = rw
            rvp = rv
            sw = sw_nxt
            sv = sv_nxt

            rad = engine.transport_sweep(sw, sv, scene)
            gw, gv = engine.compute_sources(rad, scene)

            rw_post = gw - sw
            rv_post = gv - sv
            res_s = torch.sqrt(
                (rw_post ** 2).sum(dim=(1, 2, 3)) + (rv_post.mean(dim=1) ** 2).sum(dim=(1, 2, 3)) + 1e-12
            )
            rel_k = res_s / s0_norm
            step_rels.append(float(rel_k.mean().item()))
            total_loss = total_loss + torch.log(rel_k + 1e-5).mean()

        total_loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            rw_end = gw - sw
            rv_end = gv - sv
            final_rel = (
                torch.sqrt((rw_end ** 2).sum(dim=(1, 2, 3)) + (rv_end.mean(dim=1) ** 2).sum(dim=(1, 2, 3)) + 1e-12)
                / s0_norm
            )
            for b_i, sl in enumerate(chosen):
                age_new = sl["age"] + cfg.unroll_k
                if age_new >= cfg.max_replay_age or float(final_rel[b_i].item()) < 1e-4:
                    updated = _new_source_slot(rng, train_pool, engine, device)
                else:
                    updated = {
                        "scene": sl["scene"],
                        "sw": sw[b_i : b_i + 1].detach(),
                        "sv": sv[b_i : b_i + 1].detach(),
                        "gw": gw[b_i : b_i + 1].detach(),
                        "gv": gv[b_i : b_i + 1].detach(),
                        "rwp": rwp[b_i : b_i + 1].detach(),
                        "rvp": rvp[b_i : b_i + 1].detach(),
                        "dwp": dwp[b_i : b_i + 1].detach(),
                        "dvp": dvp[b_i : b_i + 1].detach(),
                        "s0_norm": sl["s0_norm"],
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
                f"| rel_s0={rec['rel_start']:.4e} | rel_s{cfg.unroll_k}={rec['rel_end']:.4e} | {elapsed:.1f}s",
                flush=True,
            )

    model.eval()
    return model, history


def evaluate_source_on_val(
    model: SourceLightOptimizer,
    engine: RadiativeTransport2D,
    device: torch.device,
    val_count: int = 25,
) -> dict[str, Any]:
    """Evaluate pure SourceLightOptimizer and Source+Anderson on VAL_SEEDS."""
    seeds = list(VAL_SEEDS[:val_count])
    results: dict[str, Any] = {}
    for mode_name, fn_b, fn_thr in [
        (
            "source_nlo",
            lambda sc, b, qn: solve_source_neural(engine, model, sc, max_sweeps=b, tol=None, q_norm=qn),
            lambda sc, qn: solve_source_neural(engine, model, sc, max_sweeps=64, tol=1e-3, q_norm=qn),
        ),
        (
            "source_nlo_aa",
            lambda sc, b, qn: solve_source_neural_anderson(engine, model, sc, history=4, max_sweeps=b, tol=None, q_norm=qn),
            lambda sc, qn: solve_source_neural_anderson(engine, model, sc, history=4, max_sweeps=64, tol=1e-3, q_norm=qn),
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
