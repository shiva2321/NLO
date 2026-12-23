"""Generate disjoint SyntheticTrainWorld sequences and train NeuralReconWMMA2 via 4-frame BPTT (exp_026).

Strict train/val hygiene (GEMINI.md §2.7, §4):
- Training scenes:   AaaSceneFamily::SyntheticTrainWorld, seeds 72000..72239 (240 scenes x 4 frames)
- Validation scenes: AaaSceneFamily::SyntheticTrainWorld, seeds 72300..72323 (24 scenes x 4 frames)
- Ground truth:      128-spp 6-bounce unbiased Monte Carlo path tracer @ 384x224.
- Zero exposure to any of the 10 held-out EXP25 benchmark families or seeds.
- Saves trained weights to `data/neural_recon_wmma2.bin` and logs metrics to
  `results/exp_026_neural_pt_res/offline_train_log.json` with `.integrity` metadata.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP25_FAMILIES,
    TEST_SEEDS_EXP25,
    VAL_SEEDS_EXP25,
    camera_sweep_frames,
    tm_mse,
)
from nlo.neural_recon_wmma2 import (
    NRW2_AUX_CH,
    NRW2_TOTAL_PARAMS,
    NeuralReconWMMA2,
    decode_wmma2_hdr,
    load_wmma2_unet_bin,
    nrw2_temporal_loss,
    save_wmma2_unet_bin,
)

OFFLINE_TRAIN_SEEDS_EXP26 = list(range(72000, 72240))
OFFLINE_VAL_SEEDS_EXP26 = list(range(72300, 72324))
DEFAULT_ARTIFACT_CACHE = Path(
    r"C:\Users\Asta\.gemini\antigravity\brain\9968c7ce-dbbe-4517-9b93-2764164edaa6\scratch\nrw2_cache_exp026"
)


def warp_h2_state(h_prev: torch.Tensor, warp_h2: torch.Tensor) -> torch.Tensor:
    bsz, ch, h2, w2 = h_prev.shape
    flat_h = h_prev.reshape(bsz, ch, h2 * w2)
    flat_idx = warp_h2.reshape(bsz, h2 * w2).long()
    valid = (flat_idx >= 0).unsqueeze(1)
    safe_idx = flat_idx.clamp(min=0).unsqueeze(1).expand(bsz, ch, h2 * w2)
    warped = torch.gather(flat_h, 2, safe_idx) * valid.to(h_prev.dtype)
    return warped.reshape(bsz, ch, h2, w2)


def warp_full_ind(ind_prev: torch.Tensor, warp_full: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, ch, hh, ww = ind_prev.shape
    hw = hh * ww
    flat_idx = warp_full.reshape(bsz, hw).long()
    valid = (flat_idx >= 0).reshape(bsz, 1, hh, ww)
    safe_idx = flat_idx.clamp(min=0).unsqueeze(1).expand(bsz, ch, hw)
    warped = torch.gather(ind_prev.reshape(bsz, ch, hw), 2, safe_idx).reshape(bsz, ch, hh, ww)
    return torch.where(valid, warped, torch.zeros_like(warped)), valid


def rebuild_pix24(aux39: torch.Tensor, extra5: torch.Tensor) -> torch.Tensor:
    """Reconstruct `[B, 24, H, W]` U-Net input deterministically from `(aux39, extra5)`."""
    bsz, _, hh, ww = aux39.shape
    out = torch.zeros((bsz, 24, hh, ww), device=aux39.device, dtype=torch.float32)
    out[:, 0:3] = torch.log1p(aux39[:, 3:6].clamp(min=0.0))    # dd_filt
    out[:, 3:6] = extra5[:, 0:3]                                # norm.xyz
    out[:, 6:9] = torch.log1p(aux39[:, 12:15].clamp(min=0.0))   # nn_diff
    out[:, 9:12] = torch.log1p(aux39[:, 15:18].clamp(min=0.0))  # nn_spec
    out[:, 12:15] = torch.log1p(aux39[:, 18:21].clamp(min=0.0)) # probe_gth
    out[:, 18:21] = torch.log1p(aux39[:, 21:24].clamp(min=0.0)) # spec_cb
    out[:, 21:22] = extra5[:, 3:4]                              # depth
    out[:, 22:23] = aux39[:, 34:35]                             # rough
    out[:, 23:24] = extra5[:, 4:5]                              # ind_flag
    return out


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
        "extra5": (np.float16, (n_scenes, n_frames, 5, height, width)),
        "aux39": (np.float16, (n_scenes, n_frames, NRW2_AUX_CH, height, width)),
        "wf": (np.int32, (n_scenes, n_frames, height, width)),
        "swf": (np.int32, (n_scenes, n_frames, height, width)),
        "wh2": (np.int32, (n_scenes, n_frames, h2, w2)),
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
    width: int = 384,
    height: int = 224,
    n_frames: int = 4,
    spp: int = 128,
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
            pix24, aux39, wf, swf, wh2, gt_hwc = eng.capture_wmma2_unet_sample(
                cp,
                cl,
                fov_deg=cfov,
                gi_mode=16,
                use_nrc=True,
                dual_lobe=True,
                train_steps=2,
                train_rays=2048,
                lr=0.014,
                ema_decay=0.97,
                seed=s * 31 + f + 1,
                spp=spp,
            )
            extra5 = np.concatenate([pix24[3:6], pix24[21:22], pix24[23:24]], axis=0)
            mm["extra5"][idx, f] = np.clip(np.nan_to_num(extra5, nan=0.0), -60000.0, 60000.0).astype(np.float16)
            mm["aux39"][idx, f] = np.clip(np.nan_to_num(aux39, nan=0.0, posinf=60000.0, neginf=-60000.0), -60000.0, 60000.0).astype(np.float16)
            mm["wf"][idx, f] = wf.astype(np.int32)
            mm["swf"][idx, f] = swf.astype(np.int32)
            mm["wh2"][idx, f] = wh2.astype(np.int32)
            mm["gt"][idx, f] = np.clip(np.nan_to_num(np.transpose(gt_hwc, (2, 0, 1)), nan=0.0, posinf=60000.0, neginf=0.0), 0.0, 60000.0).astype(np.float16)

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
    width: int = 384,
    height: int = 224,
    n_frames: int = 6,
    spp: int = 128,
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

        eng.set_wmma2_unet_weights(weights)
        eng.reset_cache(s)
        eng.reset_temporal()
        for fi, (xp, xl, xf) in enumerate(cams):
            eng.animate_scene(fi * 0.05)
            h_tr, _ = eng.render_frame(
                xp, xl, fov_deg=xf, gi_mode=16, use_restir=False, use_svgf=False,
                use_nrc=True, dual_lobe=True, train_steps=2, train_rays=2048,
                lr=0.014, ema_decay=0.97, use_hwrt=True, seed=s * 31 + fi + 1,
            )
        trained_mses.append(float(tm_mse(h_tr, ref)))

        eng.clear_wmma2_unet_weights(seed=s + 99)
        eng.reset_cache(s)
        eng.reset_temporal()
        for fi, (xp, xl, xf) in enumerate(cams):
            eng.animate_scene(fi * 0.05)
            h_un, _ = eng.render_frame(
                xp, xl, fov_deg=xf, gi_mode=16, use_restir=False, use_svgf=False,
                use_nrc=True, dual_lobe=True, train_steps=2, train_rays=2048,
                lr=0.014, ema_decay=0.97, use_hwrt=True, seed=s * 31 + fi + 1,
            )
        untrained_mses.append(float(tm_mse(h_un, ref)))
    del eng
    return trained_mses, untrained_mses


def sequence_bptt_loss(
    net: NeuralReconWMMA2,
    extra_seq: torch.Tensor, # [B, T, 5, H, W]
    aux_seq: torch.Tensor,   # [B, T, 39, H, W]
    wf_seq: torch.Tensor,    # [B, T, H, W]
    swf_seq: torch.Tensor,   # [B, T, H, W]
    wh2_seq: torch.Tensor,   # [B, T, H2, W2]
    gt_seq: torch.Tensor,    # [B, T, 3, H, W]
    frame_weights: List[float],
) -> torch.Tensor:
    bsz, n_t, _, hh, ww = aux_seq.shape
    h2, w2 = hh // 2, ww // 2
    dev = aux_seq.device

    h_state = torch.zeros((bsz, 16, h2, w2), device=dev, dtype=torch.float32)
    prev_dd = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)
    prev_ds = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)
    prev_id = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)
    prev_sp = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)

    total_loss = torch.zeros((), device=dev, dtype=torch.float32)
    w_sum = 0.0
    prev_err_tm: torch.Tensor | None = None

    for t in range(n_t):
        h_in = warp_h2_state(h_state, wh2_seq[:, t])
        pix_in = rebuild_pix24(aux_seq[:, t], extra_seq[:, t])
        if t > 0:
            id_w, v_w = warp_full_ind(prev_id, wf_seq[:, t])
            pix_in[:, 15:18] = torch.where(v_w, torch.log1p(id_w.clamp(min=0.0)), torch.zeros_like(id_w))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            head48, h_next = net.forward_head48(pix_in, h_in)

        pred_hdr, st = decode_wmma2_hdr(
            head48.float(),
            aux_seq[:, t],
            prev_dd,
            prev_ds,
            prev_id,
            prev_sp,
            wf_seq[:, t].reshape(bsz, hh * ww),
            swf_seq[:, t].reshape(bsz, hh * ww),
        )
        gt_f = gt_seq[:, t].float().clamp(min=0.0)
        loss_t = nrw2_temporal_loss(pred_hdr, gt_f)

        err_tm = (pred_hdr / (1.0 + pred_hdr)) - (gt_f / (1.0 + gt_f))
        if prev_err_tm is not None and t > 0:
            warped_prev_err, v_err = warp_full_ind(prev_err_tm, wf_seq[:, t])
            loss_temp = (torch.abs(err_tm - warped_prev_err) * v_err.float()).mean()
            loss_t = loss_t + 0.18 * loss_temp
        prev_err_tm = err_tm.detach()

        wt = frame_weights[t]
        total_loss = total_loss + wt * loss_t
        w_sum += wt

        h_state = h_next.float()
        prev_dd = st["dir_d"]
        prev_ds = st["dir_s"]
        prev_id = st["ind_d"]
        prev_sp = st["spec"]

    return total_loss / max(w_sum, 1e-6)


def eval_memmap_split(
    net: NeuralReconWMMA2,
    mm: Dict[str, np.memmap],
    n_scenes: int,
    n_frames: int,
    dev: torch.device,
    batch_size: int = 4,
) -> Tuple[float, float]:
    net.eval()
    hh, ww = mm["wf"].shape[2], mm["wf"].shape[3]
    h2, w2 = hh // 2, ww // 2
    loss_acc = 0.0
    n_batches = 0
    tm_vals: List[float] = []
    with torch.no_grad():
        for b0 in range(0, n_scenes, batch_size):
            b1 = min(b0 + batch_size, n_scenes)
            bsz = b1 - b0
            ext_b = torch.from_numpy(np.array(mm["extra5"][b0:b1])).to(device=dev, dtype=torch.float32)
            aux_b = torch.from_numpy(np.array(mm["aux39"][b0:b1])).to(device=dev, dtype=torch.float32)
            wf_b = torch.from_numpy(np.array(mm["wf"][b0:b1])).to(device=dev)
            swf_b = torch.from_numpy(np.array(mm["swf"][b0:b1])).to(device=dev)
            wh2_b = torch.from_numpy(np.array(mm["wh2"][b0:b1])).to(device=dev)
            gt_b = torch.from_numpy(np.array(mm["gt"][b0:b1])).to(device=dev, dtype=torch.float32)

            h_state = torch.zeros((bsz, 16, h2, w2), device=dev, dtype=torch.float32)
            prev_dd = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)
            prev_ds = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)
            prev_id = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)
            prev_sp = torch.zeros((bsz, 3, hh, ww), device=dev, dtype=torch.float32)

            for t in range(n_frames):
                h_in = warp_h2_state(h_state, wh2_b[:, t])
                pix_in = rebuild_pix24(aux_b[:, t], ext_b[:, t])
                if t > 0:
                    id_w, v_w = warp_full_ind(prev_id, wf_b[:, t])
                    pix_in[:, 15:18] = torch.where(v_w, torch.log1p(id_w.clamp(min=0.0)), torch.zeros_like(id_w))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    head48, h_next = net.forward_head48(pix_in, h_in)
                pred_hdr, st = decode_wmma2_hdr(
                    head48.float(), aux_b[:, t], prev_dd, prev_ds, prev_id, prev_sp,
                    wf_b[:, t].reshape(bsz, hh * ww), swf_b[:, t].reshape(bsz, hh * ww),
                )
                h_state = h_next.float()
                prev_dd, prev_ds, prev_id, prev_sp = st["dir_d"], st["dir_s"], st["ind_d"], st["spec"]
                if t >= 2:
                    loss_acc += float(nrw2_temporal_loss(pred_hdr, gt_b[:, t]).item())
                    n_batches += 1
                    p_np = np.transpose(pred_hdr.cpu().numpy(), (0, 2, 3, 1))
                    g_np = np.transpose(gt_b[:, t].cpu().numpy(), (0, 2, 3, 1))
                    for k in range(p_np.shape[0]):
                        tm_vals.append(float(tm_mse(p_np[k], g_np[k])))
    return loss_acc / max(n_batches, 1), float(np.mean(tm_vals))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ARTIFACT_CACHE)
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--spp", type=int, default=128)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--cleanup-cache", action="store_true")
    args = parser.parse_args()

    out_bin = ROOT / "data" / "neural_recon_wmma2.bin"
    log_path = ROOT / "results" / "exp_026_neural_pt_res" / "offline_train_log.json"

    train_s = set(OFFLINE_TRAIN_SEEDS_EXP26)
    val_s = set(OFFLINE_VAL_SEEDS_EXP26)
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(set(TEST_SEEDS_EXP25))
    assert train_s.isdisjoint(set(VAL_SEEDS_EXP25))
    assert len(val_s) >= 20
    assert "SyntheticTrainWorld" not in EXP25_FAMILIES

    if args.eval_only:
        weights = load_wmma2_unet_bin(out_bin)
        trained_mses, untrained_mses = eval_live_end_to_end(weights, OFFLINE_VAL_SEEDS_EXP26, spp=args.spp)
        meta = build_meta(
            exp_id="exp_026_offline_wmma2_train",
            seeds=list(OFFLINE_VAL_SEEDS_EXP26),
            tuning_seeds=list(OFFLINE_TRAIN_SEEDS_EXP26),
            config={
                "train_family": "SyntheticTrainWorld",
                "n_train_scenes": len(OFFLINE_TRAIN_SEEDS_EXP26),
                "n_val_scenes": len(OFFLINE_VAL_SEEDS_EXP26),
                "n_frames": 4,
                "resolution": [384, 224],
                "gt_spp": args.spp,
                "params": NRW2_TOTAL_PARAMS,
                "weights_bin": "data/neural_recon_wmma2.bin",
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
        f"Collecting SyntheticTrainWorld memmap cache ({len(OFFLINE_TRAIN_SEEDS_EXP26)} train + "
        f"{len(OFFLINE_VAL_SEEDS_EXP26)} val scenes x 4 frames @ 384x224, {args.spp}-spp 6-bounce MC) "
        f"into {args.cache_dir}...",
        flush=True,
    )
    mm_tr = collect_split_memmap(
        eng, args.cache_dir, "train", OFFLINE_TRAIN_SEEDS_EXP26, width=384, height=224, n_frames=4, spp=args.spp
    )
    mm_va = collect_split_memmap(
        eng, args.cache_dir, "val", OFFLINE_VAL_SEEDS_EXP26, width=384, height=224, n_frames=4, spp=args.spp
    )
    del eng

    dev = torch.device("cuda")
    torch.manual_seed(20261218)
    rng = np.random.default_rng(20261218)

    net = NeuralReconWMMA2().to(dev)
    assert net.total_params() == NRW2_TOTAL_PARAMS
    opt = torch.optim.AdamW(net.parameters(), lr=2.4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.2e-4)

    n_tr = len(OFFLINE_TRAIN_SEEDS_EXP26)
    n_va = len(OFFLINE_VAL_SEEDS_EXP26)
    frame_weights = [0.35, 0.70, 1.00, 1.25]

    val0_loss, val0_tm = eval_memmap_split(net, mm_va, n_va, 4, dev, batch_size=args.batch_size)
    best_val_loss = val0_loss
    best_weights = net.export_flat_weights()
    save_wmma2_unet_bin(out_bin, best_weights)
    print(f"Epoch 0 (init): val_loss={val0_loss:.5f}, val_tm_mse={val0_tm:.5f}", flush=True)

    history: List[Dict[str, float]] = [{"epoch": 0, "train_loss": val0_loss, "val_loss": val0_loss, "val_tm_mse": val0_tm}]

    for ep in range(1, args.epochs + 1):
        net.train()
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        n_steps = 0
        for b0 in range(0, n_tr, args.batch_size):
            b_idx = perm[b0 : b0 + args.batch_size]
            ext_b = torch.from_numpy(np.array(mm_tr["extra5"][b_idx])).to(device=dev, dtype=torch.float32)
            aux_b = torch.from_numpy(np.array(mm_tr["aux39"][b_idx])).to(device=dev, dtype=torch.float32)
            wf_b = torch.from_numpy(np.array(mm_tr["wf"][b_idx])).to(device=dev)
            swf_b = torch.from_numpy(np.array(mm_tr["swf"][b_idx])).to(device=dev)
            wh2_b = torch.from_numpy(np.array(mm_tr["wh2"][b_idx])).to(device=dev)
            gt_b = torch.from_numpy(np.array(mm_tr["gt"][b_idx])).to(device=dev, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            loss = sequence_bptt_loss(net, ext_b, aux_b, wf_b, swf_b, wh2_b, gt_b, frame_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            n_steps += 1

        sched.step()
        val_loss, val_tm = eval_memmap_split(net, mm_va, n_va, 4, dev, batch_size=args.batch_size)
        tr_avg = ep_loss / max(n_steps, 1)
        history.append({"epoch": ep, "train_loss": tr_avg, "val_loss": val_loss, "val_tm_mse": val_tm})
        print(
            f"Epoch {ep:2d}/{args.epochs}: train_loss={tr_avg:.5f}, val_loss={val_loss:.5f}, val_tm_mse={val_tm:.5f}",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = net.export_flat_weights()
            save_wmma2_unet_bin(out_bin, best_weights)

    for mm in (mm_tr, mm_va):
        for arr in mm.values():
            mmap_obj = getattr(arr, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
    del mm_tr, mm_va
    gc.collect()

    print("Running live end-to-end Rust/Vulkan/CUDA check on 24 SyntheticTrainWorld val scenes...", flush=True)
    trained_mses, untrained_mses = eval_live_end_to_end(best_weights, OFFLINE_VAL_SEEDS_EXP26, spp=args.spp)

    meta = build_meta(
        exp_id="exp_026_offline_wmma2_train",
        seeds=list(OFFLINE_VAL_SEEDS_EXP26),
        tuning_seeds=list(OFFLINE_TRAIN_SEEDS_EXP26),
        config={
            "train_family": "SyntheticTrainWorld",
            "n_train_scenes": len(OFFLINE_TRAIN_SEEDS_EXP26),
            "n_val_scenes": len(OFFLINE_VAL_SEEDS_EXP26),
            "n_frames": 4,
            "resolution": [384, 224],
            "gt_spp": args.spp,
            "epochs": args.epochs,
            "bptt_horizon": 4,
            "params": NRW2_TOTAL_PARAMS,
            "weights_bin": "data/neural_recon_wmma2.bin",
        },
        repo_root=ROOT,
    )
    payload = {
        "best_val_loss": best_val_loss,
        "live_val_trained_tm_mse": float(np.mean(trained_mses)),
        "live_val_untrained_tm_mse": float(np.mean(untrained_mses)),
        "per_scene_trained": trained_mses,
        "per_scene_untrained": untrained_mses,
        "history": history,
    }
    write_results(log_path, payload, meta)
    print(
        f"Saved {out_bin} ({NRW2_TOTAL_PARAMS} params). Live OfflineVal (n={len(trained_mses)}): "
        f"trained tm_mse={payload['live_val_trained_tm_mse']:.5f} vs untrained={payload['live_val_untrained_tm_mse']:.5f}",
        flush=True,
    )

    if args.cleanup_cache and args.cache_dir.exists():
        shutil.rmtree(args.cache_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
