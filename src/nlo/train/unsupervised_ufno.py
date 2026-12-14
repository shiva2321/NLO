"""Strictly unsupervised differentiable FGMRES-K trainer with residual-tail replay."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from typing import Any

import torch

from nlo.model.ufno_fgmres import (
    SpectralLightPreconditioner,
    prepare_ufno_cache,
    solve_fgmres,
)
from nlo.physics.scene import (
    TRAIN_SEEDS,
    TRAIN_SEEDS_DENSE,
    VAL_SEEDS,
    VAL_SEEDS_DENSE,
    generate_dense_scene,
    generate_scene,
)
from nlo.physics.solvers import _zero_emission_scene
from nlo.physics.transport import RadiativeTransport2D, SceneFields


@dataclass
class UFNOTrainConfig:
    name: str
    steps: int = 800
    batch_size: int = 4
    unroll_k: int = 4
    lr: float = 1.2e-3
    base_width: int = 16
    modes: int = 5
    op_reg_weight: float = 0.08
    tail_frac: float = 0.5
    pool_size: int = 64
    ema_decay: float = 0.985
    grad_clip: float = 1.0
    seed: int = 601
    val_eval_every: int = 200
    aniso_prob: float = 0.0
    max_phase_g: float = 0.70
    direct_res_weight: float = 0.0
    dense_media: bool = False


def _stack_scenes(scenes: list[SceneFields], phase_g: float = 0.0) -> SceneFields:
    return SceneFields(
        solid=torch.cat([s.solid for s in scenes], dim=0),
        albedo=torch.cat([s.albedo for s in scenes], dim=0),
        wall_emission=torch.cat([s.wall_emission for s in scenes], dim=0),
        sigma_a=torch.cat([s.sigma_a for s in scenes], dim=0),
        sigma_s=torch.cat([s.sigma_s for s in scenes], dim=0),
        vol_emission=torch.cat([s.vol_emission for s in scenes], dim=0),
        phase_g=float(phase_g),
    )


def _extract_single_scene(scene: SceneFields, idx: int) -> SceneFields:
    return SceneFields(
        solid=scene.solid[idx : idx + 1],
        albedo=scene.albedo[idx : idx + 1],
        wall_emission=scene.wall_emission[idx : idx + 1],
        sigma_a=scene.sigma_a[idx : idx + 1],
        sigma_s=scene.sigma_s[idx : idx + 1],
        vol_emission=scene.vol_emission[idx : idx + 1],
        phase_g=scene.phase_g,
    )


def _fresh_item(
    rng: random.Random,
    train_pool: list[int],
    engine: RadiativeTransport2D,
    device: torch.device,
    phase_g: float = 0.0,
    dense_media: bool = False,
) -> tuple[SceneFields, torch.Tensor]:
    seed = rng.choice(train_pool)
    if dense_media:
        sc = generate_dense_scene(seed=seed, height=engine.height, width=engine.width, channels=3, device=device)
    else:
        sc = generate_scene(
            seed=seed,
            height=engine.height,
            width=engine.width,
            channels=3,
            device=device,
            high_albedo=(rng.random() < 0.85),
        )
    sc.phase_g = float(phase_g)
    with torch.no_grad():
        b = engine.primary_emission(sc)
        bn = float(b.norm().item()) + 1e-8
        v0 = b / bn
    return sc, v0


def _eval_val_sweeps(
    model: SpectralLightPreconditioner,
    engine: RadiativeTransport2D,
    val_count: int = 25,
    device: torch.device | str = "cuda",
    aniso_eval: bool = False,
    dense_media: bool = False,
) -> tuple[float, float, float]:
    """Evaluate strictly on disjoint VAL_SEEDS: return (mean_sweeps_1e3, mean_ms_1e3, mean_res4)."""
    sweeps_list: list[int] = []
    ms_list: list[float] = []
    res4_list: list[float] = []
    model.eval()
    val_pool = list((VAL_SEEDS_DENSE if dense_media else VAL_SEEDS)[:val_count])
    max_sw = 120 if dense_media else 40
    for idx, s in enumerate(val_pool):
        sc = generate_dense_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device) if dense_media else generate_scene(seed=s, height=engine.height, width=engine.width, channels=3, device=device)
        if aniso_eval and idx % 3 == 2:
            sc.phase_g = 0.55
        r_thr = solve_fgmres(engine, model, sc, max_sweeps=max_sw, tol=1e-3)
        sweeps_list.append(r_thr.sweeps)
        ms_list.append(r_thr.elapsed_ms)
        r_4 = solve_fgmres(engine, model, sc, max_sweeps=4, tol=None)
        res4_list.append(r_4.rel_residual)
    return (
        sum(sweeps_list) / len(sweeps_list),
        sum(ms_list) / len(ms_list),
        sum(res4_list) / len(res4_list),
    )


def train_ufno_operator(
    cfg: UFNOTrainConfig,
    engine: RadiativeTransport2D,
    device: torch.device,
    log_every: int = 200,
) -> tuple[SpectralLightPreconditioner, list[dict[str, float]], dict[str, Any]]:
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    train_pool = list(TRAIN_SEEDS_DENSE if cfg.dense_media else TRAIN_SEEDS)

    model = SpectralLightPreconditioner(base_width=cfg.base_width, modes=cfg.modes).to(device)
    ema_model = copy.deepcopy(model).eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=cfg.lr * 0.05)

    # Seed tail-residual replay pool with fresh normalized emission residuals
    pool: list[tuple[SceneFields, torch.Tensor]] = [
        _fresh_item(rng, train_pool, engine, device, dense_media=cfg.dense_media) for _ in range(cfg.pool_size)
    ]

    best_state = copy.deepcopy(ema_model.state_dict())
    best_val_sweeps = float("inf")
    best_val_res4 = float("inf")
    best_step = 0

    n_tail = int(round(cfg.batch_size * cfg.tail_frac))
    n_fresh = max(1, cfg.batch_size - n_tail)
    n_tail = cfg.batch_size - n_fresh

    shape_1 = (1, engine.num_dirs, 3, engine.height, engine.width)
    N = shape_1[1] * shape_1[2] * shape_1[3] * shape_1[4]

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for step in range(1, cfg.steps + 1):
        model.train()
        batch_g = 0.0
        if cfg.aniso_prob > 0.0 and rng.random() < cfg.aniso_prob:
            batch_g = rng.uniform(0.15, cfg.max_phase_g)

        batch_items = [_fresh_item(rng, train_pool, engine, device, phase_g=batch_g, dense_media=cfg.dense_media) for _ in range(n_fresh)]
        if n_tail > 0:
            tail_indices = rng.sample(range(cfg.pool_size), n_tail)
            batch_items.extend([pool[i] for i in tail_indices])

        scenes = [it[0] for it in batch_items]
        scene_b = _stack_scenes(scenes, phase_g=batch_g)
        zero_b = _zero_emission_scene(scene_b)
        b_unit = torch.cat([it[1] for it in batch_items], dim=0).view(cfg.batch_size, N)

        optimizer.zero_grad()
        cache = prepare_ufno_cache(engine, scene_b, model, no_grad=False)

        V = [b_unit]
        W_cols: list[torch.Tensor] = []
        total_loss = torch.zeros((), device=device)
        rel_final = torch.ones(cfg.batch_size, device=device)
        res_tail = b_unit

        for k in range(cfg.unroll_k):
            v_k = V[k].view(cfg.batch_size, engine.num_dirs, 3, engine.height, engine.width)
            m_k = model(v_k, cache)
            z_k = v_k + m_k
            tk_z = engine.step_source_iteration(z_k, zero_b)
            w_k = (z_k - tk_z).view(cfg.batch_size, N)
            W_cols.append(w_k)

            # Exact small float64 Krylov projection min_y ||b_unit - W y||
            W_mat = torch.stack(W_cols, dim=2)  # (B, N, k+1)
            G64 = torch.bmm(W_mat.transpose(1, 2), W_mat).to(torch.float64)
            eye = torch.eye(k + 1, device=device, dtype=torch.float64).unsqueeze(0)
            rhs64 = torch.bmm(W_mat.transpose(1, 2), b_unit.unsqueeze(2)).to(torch.float64)
            y = torch.linalg.solve(G64 + 1e-7 * eye, rhs64).to(dtype=W_mat.dtype)
            res_k = b_unit - torch.bmm(W_mat, y).squeeze(2)
            rel_k = torch.sqrt((res_k * res_k).sum(dim=1) + 1e-12)

            step_loss = torch.log(rel_k + 1e-5).mean()
            if k == 0 and cfg.direct_res_weight > 0.0:
                dir_err = torch.sqrt(((b_unit - w_k) ** 2).sum(dim=1) + 1e-12)
                step_loss = step_loss + cfg.direct_res_weight * torch.log(dir_err + 1e-5).mean()
            if cfg.op_reg_weight > 0.0:
                op_err = torch.sqrt(((m_k - tk_z).view(cfg.batch_size, N) ** 2).sum(dim=1) + 1e-12)
                step_loss = step_loss + cfg.op_reg_weight * op_err.mean()

            total_loss = total_loss + step_loss
            rel_final = rel_k
            res_tail = res_k

            if k < cfg.unroll_k - 1:
                u = w_k
                for vi in V:
                    u = u - (u * vi).sum(dim=1, keepdim=True) * vi
                for vi in V:
                    u = u - (u * vi).sum(dim=1, keepdim=True) * vi
                u_norm = torch.sqrt((u * u).sum(dim=1, keepdim=True) + 1e-12)
                V.append(u / u_norm)

        total_loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            d = cfg.ema_decay
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(d).add_(p.data, alpha=1.0 - d)

            # Store unsolved normalized tail residuals for continued multi-sweep training
            for b_i in range(cfg.batch_size):
                rn = float(res_tail[b_i].norm().item())
                if rn > 1e-4 and rng.random() < 0.75:
                    v_tail = (res_tail[b_i] / rn).view(shape_1).detach()
                    pool[rng.randrange(cfg.pool_size)] = (_extract_single_scene(scene_b, b_i), v_tail)
                else:
                    pool[rng.randrange(cfg.pool_size)] = _fresh_item(rng, train_pool, engine, device, dense_media=cfg.dense_media)

        if step == 1 or step % log_every == 0 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            rec: dict[str, float] = {
                "step": float(step),
                "loss": float(total_loss.item()),
                "rel_k": float(rel_final.mean().item()),
                "elapsed_s": elapsed,
            }
            if step % cfg.val_eval_every == 0 or step == cfg.steps:
                val_sw, val_ms, val_r4 = _eval_val_sweeps(
                    ema_model,
                    engine,
                    val_count=25,
                    device=device,
                    aniso_eval=(cfg.aniso_prob > 0.0),
                    dense_media=cfg.dense_media,
                )
                rec["val_sweeps_1e3"] = val_sw
                rec["val_ms_1e3"] = val_ms
                rec["val_res4"] = val_r4
                if (val_sw, val_r4) < (best_val_sweeps, best_val_res4):
                    best_val_sweeps = val_sw
                    best_val_res4 = val_r4
                    best_step = step
                    best_state = copy.deepcopy(ema_model.state_dict())
                print(
                    f"[{cfg.name}] step {step:4d}/{cfg.steps} | rel_k={rec['rel_k']:.4e} "
                    f"| val_sw@1e-3={val_sw:.2f} ({val_ms:.1f} ms) | val_r4={val_r4:.4e} | {elapsed:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[{cfg.name}] step {step:4d}/{cfg.steps} | rel_k={rec['rel_k']:.4e} | {elapsed:.1f}s",
                    flush=True,
                )
            history.append(rec)

    ema_model.load_state_dict(best_state)
    ema_model.eval()
    summary = {
        "best_step": best_step,
        "best_val_sweeps_1e3": best_val_sweeps,
        "best_val_res4": best_val_res4,
        "n_params": sum(p.numel() for p in ema_model.parameters()),
    }
    return ema_model, history, summary
