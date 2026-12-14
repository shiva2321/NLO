"""Strictly unsupervised differentiable-FGMRES trainer for Neural3DPreconditioner."""

from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import random
import time

import nlo_rs
import torch
from torch.utils.checkpoint import checkpoint

from nlo.model.ufno_3d import (
    Neural3DPreconditioner,
    UFNO3dOpticalCache,
    export_nlom3_weights,
    prepare_ufno3d_cache,
)
from nlo.physics.transport_3d import (
    RadiativeTransport3D,
    SceneFields3D,
    TRAIN_SEEDS_3D,
    TRAIN_SEEDS_DENSE_3D,
    VAL_SEEDS_3D,
    VAL_SEEDS_DENSE_3D,
    generate_dense_scene_3d,
    generate_scene_3d,
    zero_emission_scene_3d,
)


@dataclass
class UFNO3dTrainConfig:
    depth: int = 32
    height: int = 32
    width: int = 32
    num_dirs: int = 26
    base_width: int = 8
    modes: int = 3
    steps: int = 200
    accum_steps: int = 4
    unroll_k: int = 4
    lr: float = 1.8e-3
    min_lr: float = 1e-4
    direct_res_weight: float = 0.5
    op_reg_weight: float = 0.06
    ema_decay: float = 0.90
    pool_size: int = 32
    tail_prob: float = 0.25
    train_phase_g: bool = True
    eval_every: int = 50
    val_tol: float = 1e-3
    seed: int = 42
    device: str = "cuda"
    dense_media: bool = False


def _fresh_3d_item(
    rng: random.Random,
    train_seeds: list[int],
    eng: RadiativeTransport3D,
    device: torch.device,
    phase_g: float,
    dense_media: bool = False,
):
    seed = rng.choice(train_seeds)
    if dense_media:
        sc = generate_dense_scene_3d(seed, eng.depth, eng.height, eng.width, device=device)
    else:
        sc = generate_scene_3d(
            seed,
            eng.depth,
            eng.height,
            eng.width,
            device=device,
            high_albedo=(rng.random() < 0.85),
        )
    sc.phase_g = float(phase_g)
    with torch.no_grad():
        b = eng.primary_emission(sc)
        bn = float(b.norm().item()) + 1e-8
        v0 = b / bn
    return sc, v0


def _eval_val_sweeps_3d(
    cu_val: nlo_rs.RustCudaSolver3D,
    model: Neural3DPreconditioner,
    val_np_scenes: list,
    num_dirs: int,
    tol: float,
    tmp_path: Path,
    max_sweeps: int = 40,
) -> tuple[float, float, float]:
    """Return (mean_fgmres_sw, mean_oneshot_sw, mean_res3) strictly on VAL_SEEDS_3D via reused CUDA solver."""
    model.eval()
    export_nlom3_weights(model, tmp_path)
    cu_val.load_nlom3(str(tmp_path))
    fg_sw, os_sw, r3_list = 0.0, 0.0, 0.0
    for args in val_np_scenes:
        _, s1, _, _, _ = cu_val.solve("ufno_fgmres", *args, num_dirs, max_sweeps, tol)
        _, s2, _, _, _ = cu_val.solve("oneshot_gmres", *args, num_dirs, max_sweeps, tol)
        _, _, rel3, _, _ = cu_val.solve("ufno_fgmres", *args, num_dirs, 3, None)
        fg_sw += s1
        os_sw += s2
        r3_list += rel3
    n = max(1, len(val_np_scenes))
    model.train()
    return fg_sw / n, os_sw / n, r3_list / n


def train_ufno3d_operator(
    cfg: UFNO3dTrainConfig,
    out_dir: str | Path,
    cu_val: nlo_rs.RustCudaSolver3D | None = None,
) -> dict:
    """Train `Neural3DPreconditioner` via differentiable K-step FGMRES residual + EMA + fresh-reset tail pool."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    eng = RadiativeTransport3D(
        depth=cfg.depth,
        height=cfg.height,
        width=cfg.width,
        num_dirs=cfg.num_dirs,
        step_size=1.0,
    ).to(dev)
    model = Neural3DPreconditioner(base_width=cfg.base_width, modes=cfg.modes).to(dev)
    ema_model = copy.deepcopy(model).eval()

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    total_updates = max(1, cfg.steps // max(1, cfg.accum_steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=cfg.min_lr)

    train_seed_list = list(TRAIN_SEEDS_DENSE_3D if cfg.dense_media else TRAIN_SEEDS_3D)
    val_seeds_use = VAL_SEEDS_DENSE_3D if cfg.dense_media else VAL_SEEDS_3D
    val_max_sw = 120 if cfg.dense_media else 40
    val_np_scenes = []
    for s in list(val_seeds_use):
        sc = (
            generate_dense_scene_3d(s, cfg.depth, cfg.height, cfg.width, device="cpu")
            if cfg.dense_media
            else generate_scene_3d(s, cfg.depth, cfg.height, cfg.width, device="cpu")
        )
        val_np_scenes.append(
            (
                sc.solid[0, 0].numpy(),
                sc.albedo[0].numpy(),
                sc.wall_emission[0].numpy(),
                sc.sigma_a[0].numpy(),
                sc.sigma_s[0].numpy(),
                sc.vol_emission[0].numpy(),
                float(sc.phase_g),
            )
        )
    val_tmp = out_p / "_val_tmp.nlom3"
    owns_cu = cu_val is None
    if cu_val is None:
        cu_val = nlo_rs.RustCudaSolver3D(None, 0)

    pool = []
    for _ in range(cfg.pool_size):
        sc0, v0 = _fresh_3d_item(rng, train_seed_list, eng, dev, 0.0, dense_media=cfg.dense_media)
        pool.append(
            (
                sc0.solid.cpu(),
                sc0.albedo.cpu(),
                sc0.wall_emission.cpu(),
                sc0.sigma_a.cpu(),
                sc0.sigma_s.cpu(),
                sc0.vol_emission.cpu(),
                float(sc0.phase_g),
                v0.cpu(),
            )
        )

    init_fg, init_os, init_r3 = _eval_val_sweeps_3d(
        cu_val, ema_model, val_np_scenes, cfg.num_dirs, cfg.val_tol, val_tmp, max_sweeps=val_max_sw
    )
    print(f"[train3d] init val@{cfg.val_tol:.0e}: fg={init_fg:.2f} os={init_os:.2f} r3={init_r3:.4f}", flush=True)
    best_score = (init_fg + 0.5 * init_os, init_r3)
    best_fg, best_os = init_fg, init_os
    best_state = {k: v.detach().clone() for k, v in ema_model.state_dict().items()}
    history: list[dict] = []

    N = cfg.num_dirs * 3 * cfg.depth * cfg.height * cfg.width
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    accum_loss = 0.0
    steps_since_eval = 0

    for step in range(1, cfg.steps + 1):
        model.train()
        batch_g = 0.0
        if cfg.train_phase_g and rng.random() < 0.25:
            batch_g = rng.uniform(0.10, 0.65)

        # Keep most micro-steps fresh and inject controlled tail residuals without starving fresh emission
        use_tail = (cfg.accum_steps > 1 and step % cfg.accum_steps == 0) or (
            cfg.accum_steps == 1 and rng.random() < cfg.tail_prob
        )
        pool_idx = None
        if use_tail:
            pool_idx = rng.randrange(cfg.pool_size)
            sol_c, alb_c, we_c, sa_c, ss_c, ve_c, pg_c, v_c = pool[pool_idx]
            sc = SceneFields3D(
                sol_c.to(dev),
                alb_c.to(dev),
                we_c.to(dev),
                sa_c.to(dev),
                ss_c.to(dev),
                ve_c.to(dev),
                float(pg_c),
            )
            v0_flat = v_c.to(dev).view(1, N)
        else:
            sc, v0 = _fresh_3d_item(rng, train_seed_list, eng, dev, batch_g, dense_media=cfg.dense_media)
            v0_flat = v0.view(1, N)

        zero_sc = zero_emission_scene_3d(sc)
        cache = prepare_ufno3d_cache(eng, sc, model, no_grad=False)

        V = [v0_flat]
        W_cols = []
        total_loss = torch.zeros((), device=dev)
        res_tail = v0_flat
        rel_final = torch.ones((1,), device=dev)

        def _step_k(vk_in, g0_i, g1_i, g2_i, gd_i, op_i):
            st_cache = UFNO3dOpticalCache(
                hemi_norm_w=cache.hemi_norm_w,
                sig_s_open=cache.sig_s_open,
                phase_g=cache.phase_g,
                basis_in_w=cache.basis_in_w,
                basis_out_w=cache.basis_out_w,
                g0=g0_i,
                g1=g1_i,
                g2=g2_i,
                g_dir=gd_i,
                opt_pool=op_i,
            )
            mk_out = model(vk_in, st_cache)
            tk_out = eng.step_source_iteration(vk_in + mk_out, zero_sc)
            return mk_out, tk_out

        for k in range(cfg.unroll_k):
            v_k = V[k].view(1, cfg.num_dirs, 3, cfg.depth, cfg.height, cfg.width)
            m_k, tk_z = checkpoint(
                _step_k,
                v_k,
                cache.g0,
                cache.g1,
                cache.g2,
                cache.g_dir,
                cache.opt_pool,
                use_reentrant=False,
            )
            w_k = (v_k + m_k - tk_z).view(1, N)
            W_cols.append(w_k)

            W_mat = torch.stack(W_cols, dim=2)  # (1, N, k+1)
            G64 = torch.bmm(W_mat.transpose(1, 2), W_mat).to(torch.float64)
            eye = torch.eye(k + 1, device=dev, dtype=torch.float64).unsqueeze(0)
            rhs64 = torch.bmm(W_mat.transpose(1, 2), v0_flat.unsqueeze(2)).to(torch.float64)
            y = torch.linalg.solve(G64 + 1e-7 * eye, rhs64).to(dtype=W_mat.dtype)
            res_k = v0_flat - torch.bmm(W_mat, y).squeeze(2)
            rel_k = torch.sqrt((res_k * res_k).sum(dim=1) + 1e-12)

            step_loss = torch.log(rel_k + 1e-5).mean()
            if k == 0 and cfg.direct_res_weight > 0.0:
                dir_err = torch.sqrt(((v0_flat - w_k) ** 2).sum(dim=1) + 1e-12)
                step_loss = step_loss + cfg.direct_res_weight * torch.log(dir_err + 1e-5).mean()
            if cfg.op_reg_weight > 0.0:
                op_err = torch.sqrt(((m_k - tk_z).view(1, N) ** 2).sum(dim=1) + 1e-12)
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
                un = torch.sqrt((u * u).sum(dim=1, keepdim=True) + 1e-12)
                V.append(u / un)

        loss_val = float(total_loss.item())
        accum_loss += loss_val
        steps_since_eval += 1
        rel_val = float(rel_final.item())
        (total_loss / float(cfg.accum_steps)).backward()

        with torch.no_grad():
            rn = float(res_tail.norm().item())
            slot = pool_idx if pool_idx is not None else rng.randrange(cfg.pool_size)
            if rn > 1e-4 and rng.random() < 0.70:
                res_unit = (res_tail / rn).view(1, cfg.num_dirs, 3, cfg.depth, cfg.height, cfg.width).cpu()
                pool[slot] = (
                    sc.solid.cpu(),
                    sc.albedo.cpu(),
                    sc.wall_emission.cpu(),
                    sc.sigma_a.cpu(),
                    sc.sigma_s.cpu(),
                    sc.vol_emission.cpu(),
                    float(sc.phase_g),
                    res_unit,
                )
            else:
                scf, v0f = _fresh_3d_item(rng, train_seed_list, eng, dev, 0.0, dense_media=cfg.dense_media)
                pool[slot] = (
                    scf.solid.cpu(),
                    scf.albedo.cpu(),
                    scf.wall_emission.cpu(),
                    scf.sigma_a.cpu(),
                    scf.sigma_s.cpu(),
                    scf.vol_emission.cpu(),
                    float(scf.phase_g),
                    v0f.cpu(),
                )
        del cache, W_cols, V, res_k, m_k, tk_z, w_k, total_loss, rel_final

        if step % cfg.accum_steps == 0 or step == cfg.steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(cfg.ema_decay).add_(pm, alpha=1.0 - cfg.ema_decay)
            torch.cuda.empty_cache()

        if step % 20 == 0 and step % cfg.eval_every != 0:
            torch.cuda.empty_cache()
            print(f"  step {step:3d}/{cfg.steps} | loss_acc={accum_loss / max(1, steps_since_eval):+.3f} rel={rel_val:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

        if step % cfg.eval_every == 0 or step == cfg.steps:
            torch.cuda.empty_cache()
            val_fg, val_os, val_r3 = _eval_val_sweeps_3d(
                cu_val, ema_model, val_np_scenes, cfg.num_dirs, cfg.val_tol, val_tmp, max_sweeps=val_max_sw
            )
            score = (val_fg + 0.5 * val_os, val_r3)
            if score < best_score:
                best_score = score
                best_fg, best_os = val_fg, val_os
                best_state = {k: v.detach().clone() for k, v in ema_model.state_dict().items()}
            mean_loss = accum_loss / max(1, steps_since_eval)
            accum_loss = 0.0
            steps_since_eval = 0
            rec = {
                "step": step,
                "loss": mean_loss,
                "rel_final": rel_val,
                "val_fgmres_sw": float(val_fg),
                "val_oneshot_sw": float(val_os),
                "val_res3": float(val_r3),
                "elapsed_s": float(time.perf_counter() - t0),
            }
            history.append(rec)
            print(
                f"  step {step:3d}/{cfg.steps} | loss={mean_loss:+.3f} rel={rel_val:.3f} | "
                f"val@{cfg.val_tol:.0e} fg={val_fg:.2f} os={val_os:.2f} r3={val_r3:.4f} "
                f"(best fg={best_fg:.2f} os={best_os:.2f}) | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    if val_tmp.exists():
        val_tmp.unlink()
    if owns_cu:
        del cu_val
    ema_model.load_state_dict(best_state)
    nlom3_path = export_nlom3_weights(ema_model, out_p / "ufno3d.nlom3")
    torch.save({"config": asdict(cfg), "state_dict": best_state, "history": history}, out_p / "ckpt3d.pt")
    summary = {
        "config": asdict(cfg),
        "num_params": int(sum(p.numel() for p in ema_model.parameters())),
        "init_val_sweeps": float(init_fg),
        "init_oneshot_sweeps": float(init_os),
        "best_val_sweeps": float(best_fg),
        "best_oneshot_sweeps": float(best_os),
        "nlom3_path": str(nlom3_path),
        "history": history,
    }
    meta_mod = Path(__file__).resolve().parents[3] / ".integrity" / "results_meta.py"
    if meta_mod.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("results_meta", meta_mod)
        rm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rm)
        repo_root = Path(__file__).resolve().parents[3]
        meta = rm.build_meta(
            exp_id="train_3d_dense" if cfg.dense_media else "train_3d",
            seeds=[int(s) for s in val_seeds_use],
            config=asdict(cfg),
            repo_root=repo_root,
        )
        rm.write_results(out_p / "train_summary.json", summary, meta)
    else:
        (out_p / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    torch.cuda.empty_cache()
    return summary
