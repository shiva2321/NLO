"""Generate disjoint SyntheticTrainWorld sequences and train NeuralReconWMMA via 4-frame BPTT (exp_025).

Strict train/val hygiene (GEMINI.md §2.7, §4):
- Training scenes:   AaaSceneFamily::SyntheticTrainWorld, seeds 71000..71239 (240 scenes x 6 frames = 1,440 frames)
- Validation scenes: AaaSceneFamily::SyntheticTrainWorld, seeds 71300..71323 (24 scenes x 6 frames = 144 frames)
- Ground truth:      256-spp 6-bounce unbiased Monte Carlo path tracer @ 640x360.
- Zero exposure to any of the 10 held-out EXP25 benchmark families or seeds.
- Saves trained weights to `data/neural_recon_wmma.bin` and logs metrics to
  `results/exp_025_neural_pt_wmma/offline_train_log.json` with `.integrity` metadata.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP25_FAMILIES,
    OFFLINE_TRAIN_SEEDS_EXP25,
    OFFLINE_VAL_SEEDS_EXP25,
    TEST_SEEDS_EXP25,
    VAL_SEEDS_EXP25,
    camera_sweep_frames,
    tm_mse,
)
from nlo.neural_recon_wmma import (
    NRW_TOTAL_PARAMS,
    NeuralReconWMMA,
    decode_wmma_hdr,
    load_wmma_unet_bin,
    nrw_temporal_loss,
    save_wmma_unet_bin,
)


def warp_hidden_state(h_prev: torch.Tensor, warp_idx: torch.Tensor) -> torch.Tensor:
    """Gather `[B, 16, H/2, W/2]` recurrent state using exact CUDA `warp_idx` `[B, H/2, W/2]`."""
    bsz, ch, h2, w2 = h_prev.shape
    flat_h = h_prev.reshape(bsz, ch, h2 * w2)
    flat_idx = warp_idx.reshape(bsz, h2 * w2).long()
    valid = (flat_idx >= 0).unsqueeze(1)
    safe_idx = flat_idx.clamp(min=0).unsqueeze(1).expand(bsz, ch, h2 * w2)
    warped = torch.gather(flat_h, 2, safe_idx) * valid.to(h_prev.dtype)
    return warped.reshape(bsz, ch, h2, w2)


def open_split_memmaps(
    cache_dir: Path,
    split_name: str,
    n_scenes: int,
    n_frames: int,
    height: int,
    width: int,
    mode: str,
) -> Dict[str, np.memmap]:
    split_dir = cache_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    h2, w2 = height // 2, width // 2
    specs = {
        "pix24": (np.float16, (n_scenes, n_frames, 24, height, width)),
        "aux16": (np.float16, (n_scenes, n_frames, 16, height, width)),
        "warp": (np.int32, (n_scenes, n_frames, h2, w2)),
        "gt": (np.float16, (n_scenes, n_frames, 3, height, width)),
    }
    return {
        k: np.memmap(str(split_dir / f"{k}.dat"), dtype=dt, mode=mode, shape=sh)
        for k, (dt, sh) in specs.items()
    }


def collect_split_memmap(
    eng: nlo_rs.RustAaaGiEngine,
    cache_dir: Path,
    split_name: str,
    seeds: List[int],
    width: int = 640,
    height: int = 360,
    n_frames: int = 6,
    spp: int = 256,
) -> Dict[str, np.memmap]:
    done_flag = cache_dir / split_name / "DONE.json"
    if done_flag.exists():
        info = json.loads(done_flag.read_text(encoding="utf-8"))
        if (
            info.get("n_scenes") == len(seeds)
            and info.get("n_frames") == n_frames
            and info.get("width") == width
            and info.get("height") == height
            and info.get("spp") == spp
        ):
            print(f"Reusing completed {split_name} memmap cache at {cache_dir / split_name}")
            return open_split_memmaps(cache_dir, split_name, len(seeds), n_frames, height, width, "r+")

    mm = open_split_memmaps(cache_dir, split_name, len(seeds), n_frames, height, width, "w+")
    t0 = time.perf_counter()

    for idx, s in enumerate(seeds):
        eng.set_preset("SyntheticTrainWorld", seed=s, width=width, height=height, use_vk_hw_rt=True)
        eng.reset_cache(s)
        eng.reset_temporal()
        p0, l0, fov = eng.default_camera()
        cams = camera_sweep_frames(p0, l0, fov, n_frames=n_frames, dx=0.18, dz=0.10)
        for f, (cp, cl, cfov) in enumerate(cams):
            eng.animate_scene(f * 0.05)
            pix24, aux16, widx, gt_hwc = eng.capture_wmma_unet_sample(
                cp,
                cl,
                fov_deg=cfov,
                gi_mode=15,
                use_nrc=True,
                dual_lobe=True,
                train_steps=2,
                train_rays=2048,
                lr=0.008,
                ema_decay=0.985,
                seed=s * 31 + f + 1,
                spp=spp,
            )
            mm["pix24"][idx, f] = pix24.astype(np.float16)
            mm["aux16"][idx, f] = aux16.astype(np.float16)
            mm["warp"][idx, f] = widx.astype(np.int32)
            mm["gt"][idx, f] = np.transpose(gt_hwc, (2, 0, 1)).astype(np.float16)

        if (idx + 1) % 20 == 0 or (idx + 1) == len(seeds):
            for arr in mm.values():
                arr.flush()
            elapsed = time.perf_counter() - t0
            eta = (elapsed / (idx + 1)) * (len(seeds) - idx - 1)
            print(
                f"  [{split_name}] {idx + 1}/{len(seeds)} SyntheticTrainWorld scenes "
                f"({(idx + 1) * n_frames} frames, {elapsed:.1f}s elapsed, ETA {eta / 60.0:.1f}m)",
                flush=True,
            )

    done_flag.write_text(
        json.dumps(
            {
                "n_scenes": len(seeds),
                "n_frames": n_frames,
                "width": width,
                "height": height,
                "spp": spp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return mm


def eval_live_end_to_end(
    weights: np.ndarray,
    seeds: List[int],
    width: int = 640,
    height: int = 360,
    n_frames: int = 6,
    spp: int = 256,
) -> Tuple[List[float], List[float]]:
    """Run actual Rust/Vulkan/CUDA pipeline on held-out SyntheticTrainWorld val scenes (trained vs random init)."""
    eng = nlo_rs.RustAaaGiEngine(0)
    trained_mses: List[float] = []
    untrained_mses: List[float] = []
    for s in seeds:
        eng.set_preset("SyntheticTrainWorld", seed=s, width=width, height=height, use_vk_hw_rt=True)
        p0, l0, fov = eng.default_camera()
        cams = camera_sweep_frames(p0, l0, fov, n_frames=n_frames, dx=0.18, dz=0.10)
        cp, cl, cfov = cams[-1]
        eng.animate_scene((n_frames - 1) * 0.05)
        ref, _ = eng.render_pure_mc(cp, cl, fov_deg=cfov, spp=spp, max_bounces=6, use_alias_table=True, seed=s * 31 + n_frames + 7)

        eng.set_wmma_unet_weights(weights)
        eng.reset_cache(s)
        eng.reset_temporal()
        for fi, (xp, xl, xf) in enumerate(cams):
            eng.animate_scene(fi * 0.05)
            h_tr, _ = eng.render_frame(
                xp, xl, fov_deg=xf, gi_mode=15, use_restir=False, use_svgf=False,
                use_nrc=True, dual_lobe=True, train_steps=2, train_rays=2048,
                lr=0.008, ema_decay=0.985, use_hwrt=True, seed=s * 31 + fi + 1,
            )
        trained_mses.append(float(tm_mse(h_tr, ref)))

        eng.clear_wmma_unet_weights(seed=s + 99)
        eng.reset_cache(s)
        eng.reset_temporal()
        for fi, (xp, xl, xf) in enumerate(cams):
            eng.animate_scene(fi * 0.05)
            h_un, _ = eng.render_frame(
                xp, xl, fov_deg=xf, gi_mode=15, use_restir=False, use_svgf=False,
                use_nrc=True, dual_lobe=True, train_steps=2, train_rays=2048,
                lr=0.008, ema_decay=0.985, use_hwrt=True, seed=s * 31 + fi + 1,
            )
        untrained_mses.append(float(tm_mse(h_un, ref)))
    del eng
    return trained_mses, untrained_mses


def sequence_step_loss(
    net: NeuralReconWMMA,
    pix_seq: torch.Tensor,   # [B, T, 24, H, W]
    aux_seq: torch.Tensor,   # [B, T, 16, H, W]
    warp_seq: torch.Tensor,  # [B, T, H2, W2]
    gt_seq: torch.Tensor,    # [B, T, 3, H, W]
    h_init: torch.Tensor,    # [B, 16, H2, W2]
    t_start: int,
    t_end: int,
    frame_weights: List[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    h_state = h_init
    total_loss = torch.zeros((), device=pix_seq.device, dtype=torch.float32)
    w_sum = 0.0
    prev_err_tm: torch.Tensor | None = None

    for t in range(t_start, t_end):
        h_in = warp_hidden_state(h_state, warp_seq[:, t])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            raw8, h_next = net(pix_seq[:, t], h_in)
        pred_hdr, _, _ = decode_wmma_hdr(raw8.float(), aux_seq[:, t].float())
        gt_f = gt_seq[:, t].float().clamp(min=0.0)
        loss_t = nrw_temporal_loss(pred_hdr, gt_f)

        # Temporal error-consistency regularizer (reduces temporal shimmer on valid warped pixels)
        err_tm = (pred_hdr / (1.0 + pred_hdr)) - (gt_f / (1.0 + gt_f))
        if prev_err_tm is not None and t > 0:
            # Downsample error to 2x2 cell resolution to align cleanly with warp_idx
            err_half = F.avg_pool2d(err_tm, 2)
            prev_half = F.avg_pool2d(prev_err_tm, 2)
            warped_prev_err = warp_hidden_state(prev_half, warp_seq[:, t])
            valid_mask = (warp_seq[:, t] >= 0).unsqueeze(1).float()
            loss_temp = (torch.abs(err_half - warped_prev_err) * valid_mask).mean()
            loss_t = loss_t + 0.15 * loss_temp
        prev_err_tm = err_tm.detach()

        wt = frame_weights[t]
        total_loss = total_loss + wt * loss_t
        w_sum += wt
        h_state = h_next.float()

    return total_loss / max(w_sum, 1e-6), h_state


def eval_memmap_split(
    net: NeuralReconWMMA,
    mm: Dict[str, np.memmap],
    n_scenes: int,
    n_frames: int,
    dev: torch.device,
    batch_size: int = 4,
) -> Tuple[float, float]:
    net.eval()
    h2, w2 = mm["warp"].shape[2], mm["warp"].shape[3]
    loss_acc = 0.0
    n_batches = 0
    tm_vals: List[float] = []
    with torch.no_grad():
        for b0 in range(0, n_scenes, batch_size):
            b1 = min(b0 + batch_size, n_scenes)
            pix_b = torch.from_numpy(np.array(mm["pix24"][b0:b1])).to(device=dev, dtype=torch.float32)
            aux_b = torch.from_numpy(np.array(mm["aux16"][b0:b1])).to(device=dev, dtype=torch.float32)
            wrp_b = torch.from_numpy(np.array(mm["warp"][b0:b1])).to(device=dev)
            gt_b = torch.from_numpy(np.array(mm["gt"][b0:b1])).to(device=dev, dtype=torch.float32)

            h_state = torch.zeros((b1 - b0, 16, h2, w2), device=dev, dtype=torch.float32)
            for t in range(n_frames):
                h_in = warp_hidden_state(h_state, wrp_b[:, t])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    raw8, h_next = net(pix_b[:, t], h_in)
                pred_hdr, _, _ = decode_wmma_hdr(raw8.float(), aux_b[:, t])
                h_state = h_next.float()
                if t >= 2:
                    loss_acc += float(nrw_temporal_loss(pred_hdr, gt_b[:, t]).item())
                    n_batches += 1
                    p_np = np.transpose(pred_hdr.cpu().numpy(), (0, 2, 3, 1))
                    g_np = np.transpose(gt_b[:, t].cpu().numpy(), (0, 2, 3, 1))
                    for k in range(p_np.shape[0]):
                        tm_vals.append(float(tm_mse(p_np[k], g_np[k])))
    return loss_acc / max(n_batches, 1), float(np.mean(tm_vals))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "scratch" / "nrw_cache_exp025")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--spp", type=int, default=256)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--cleanup-cache", action="store_true")
    args = parser.parse_args()

    out_bin = ROOT / "data" / "neural_recon_wmma.bin"
    log_path = ROOT / "results" / "exp_025_neural_pt_wmma" / "offline_train_log.json"

    train_s = set(OFFLINE_TRAIN_SEEDS_EXP25)
    val_s = set(OFFLINE_VAL_SEEDS_EXP25)
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(set(TEST_SEEDS_EXP25))
    assert train_s.isdisjoint(set(VAL_SEEDS_EXP25))
    assert len(val_s) >= 20
    assert "SyntheticTrainWorld" not in EXP25_FAMILIES

    if args.eval_only:
        weights = load_wmma_unet_bin(out_bin)
        trained_mses, untrained_mses = eval_live_end_to_end(weights, OFFLINE_VAL_SEEDS_EXP25, spp=args.spp)
        meta = build_meta(
            exp_id="exp_025_offline_wmma_train",
            seeds=list(OFFLINE_VAL_SEEDS_EXP25),
            tuning_seeds=list(OFFLINE_TRAIN_SEEDS_EXP25),
            config={
                "train_family": "SyntheticTrainWorld",
                "n_train_scenes": len(OFFLINE_TRAIN_SEEDS_EXP25),
                "n_val_scenes": len(OFFLINE_VAL_SEEDS_EXP25),
                "n_frames": 6,
                "resolution": [640, 360],
                "gt_spp": args.spp,
                "params": NRW_TOTAL_PARAMS,
                "weights_bin": "data/neural_recon_wmma.bin",
            },
            repo_root=ROOT,
        )
        payload = {
            "eval_only": True,
            "val_trained_tm_mse": float(np.mean(trained_mses)),
            "val_untrained_tm_mse": float(np.mean(untrained_mses)),
            "per_scene_trained": trained_mses,
            "per_scene_untrained": untrained_mses,
        }
        write_results(log_path, payload, meta)
        print(
            f"OfflineVal (n={len(trained_mses)}): trained tm_mse={payload['val_trained_tm_mse']:.5f} "
            f"vs untrained={payload['val_untrained_tm_mse']:.5f} -> {log_path}"
        )
        return

    eng = nlo_rs.RustAaaGiEngine(0)
    print(
        f"Collecting SyntheticTrainWorld memmap cache ({len(OFFLINE_TRAIN_SEEDS_EXP25)} train + "
        f"{len(OFFLINE_VAL_SEEDS_EXP25)} val scenes x 6 frames @ 640x360, {args.spp}-spp 6-bounce MC)...",
        flush=True,
    )
    mm_tr = collect_split_memmap(
        eng, args.cache_dir, "train", OFFLINE_TRAIN_SEEDS_EXP25, width=640, height=360, n_frames=6, spp=args.spp
    )
    mm_va = collect_split_memmap(
        eng, args.cache_dir, "val", OFFLINE_VAL_SEEDS_EXP25, width=640, height=360, n_frames=6, spp=args.spp
    )
    del eng

    dev = torch.device("cuda")
    torch.manual_seed(20261217)
    rng = np.random.default_rng(20261217)

    net = NeuralReconWMMA().to(dev)
    assert net.total_params() == NRW_TOTAL_PARAMS
    opt = torch.optim.AdamW(net.parameters(), lr=2.4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-4)

    n_tr = len(OFFLINE_TRAIN_SEEDS_EXP25)
    n_va = len(OFFLINE_VAL_SEEDS_EXP25)
    h2, w2 = 180, 320
    frame_weights = [0.55, 0.80, 1.00, 1.00, 1.10, 1.15]

    best_val_mse = float("inf")
    best_weights = net.export_flat_weights()
    history: List[Dict[str, float]] = []

    init_loss, init_mse = eval_memmap_split(net, mm_va, n_va, 6, dev, batch_size=args.batch_size)
    print(f"Epoch 0 (init): val_loss={init_loss:.5f}, val_tm_mse={init_mse:.5f}", flush=True)

    t_train0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = rng.permutation(n_tr)
        tr_losses: List[float] = []

        for b0 in range(0, n_tr, args.batch_size):
            b_idx = np.sort(perm[b0 : b0 + args.batch_size])
            pix_b = torch.from_numpy(np.array(mm_tr["pix24"][b_idx])).to(device=dev, dtype=torch.float32)
            aux_b = torch.from_numpy(np.array(mm_tr["aux16"][b_idx])).to(device=dev, dtype=torch.float32)
            wrp_b = torch.from_numpy(np.array(mm_tr["warp"][b_idx])).to(device=dev)
            gt_b = torch.from_numpy(np.array(mm_tr["gt"][b_idx])).to(device=dev, dtype=torch.float32)

            # Truncated BPTT window 1: frames 0..3 (4-frame BPTT)
            h0 = torch.zeros((len(b_idx), 16, h2, w2), device=dev, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            loss_a, h_mid = sequence_step_loss(net, pix_b, aux_b, wrp_b, gt_b, h0, 0, 4, frame_weights)
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            # Truncated BPTT window 2: frames 4..5 carrying detached hidden state h_mid
            opt.zero_grad(set_to_none=True)
            loss_b, _ = sequence_step_loss(net, pix_b, aux_b, wrp_b, gt_b, h_mid.detach(), 4, 6, frame_weights)
            loss_b.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            tr_losses.append(0.5 * (float(loss_a.item()) + float(loss_b.item())))

        sched.step()
        val_loss, val_mse = eval_memmap_split(net, mm_va, n_va, 6, dev, batch_size=args.batch_size)
        tr_mean = float(np.mean(tr_losses))
        history.append({"epoch": ep, "train_loss": tr_mean, "val_loss": val_loss, "val_tm_mse": val_mse})
        print(
            f"Epoch {ep:02d}/{args.epochs}: train_loss={tr_mean:.5f}, val_loss={val_loss:.5f}, "
            f"val_tm_mse={val_mse:.5f}, elapsed={time.perf_counter() - t_train0:.1f}s",
            flush=True,
        )
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_weights = net.export_flat_weights()
            save_wmma_unet_bin(out_bin, best_weights)

    save_wmma_unet_bin(out_bin, best_weights)
    print(f"Saved best NeuralReconWMMA weights ({NRW_TOTAL_PARAMS} params) to {out_bin} (best val_tm_mse={best_val_mse:.5f})")

    # Release memmap handles before optional cleanup and live verification
    for d in (mm_tr, mm_va):
        for arr in d.values():
            if getattr(arr, "_mmap", None) is not None:
                arr._mmap.close()
        d.clear()
    gc.collect()
    if args.cleanup_cache and args.cache_dir.exists():
        shutil.rmtree(args.cache_dir, ignore_errors=True)
        print(f"Cleaned temporary memmap cache at {args.cache_dir}")

    print("Running live end-to-end Rust/Vulkan/CUDA verification on OFFLINE_VAL_SEEDS_EXP25 (n=24)...", flush=True)
    trained_mses, untrained_mses = eval_live_end_to_end(best_weights, OFFLINE_VAL_SEEDS_EXP25, spp=args.spp)

    meta = build_meta(
        exp_id="exp_025_offline_wmma_train",
        seeds=list(OFFLINE_VAL_SEEDS_EXP25),
        tuning_seeds=list(OFFLINE_TRAIN_SEEDS_EXP25),
        config={
            "train_family": "SyntheticTrainWorld",
            "n_train_scenes": len(OFFLINE_TRAIN_SEEDS_EXP25),
            "n_val_scenes": len(OFFLINE_VAL_SEEDS_EXP25),
            "n_frames": 6,
            "bptt_windows": [[0, 4], [4, 6]],
            "resolution": [640, 360],
            "gt_spp": args.spp,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": 2.4e-3,
            "params": NRW_TOTAL_PARAMS,
            "weights_bin": "data/neural_recon_wmma.bin",
        },
        repo_root=ROOT,
    )
    payload = {
        "best_val_tm_mse": best_val_mse,
        "live_val_trained_tm_mse": float(np.mean(trained_mses)),
        "live_val_untrained_tm_mse": float(np.mean(untrained_mses)),
        "per_scene_live_trained": trained_mses,
        "per_scene_live_untrained": untrained_mses,
        "history": history,
    }
    write_results(log_path, payload, meta)
    print(
        f"Live OfflineVal (n={len(trained_mses)}): trained tm_mse={payload['live_val_trained_tm_mse']:.5f} "
        f"vs untrained={payload['live_val_untrained_tm_mse']:.5f} -> {log_path}"
    )


if __name__ == "__main__":
    main()
