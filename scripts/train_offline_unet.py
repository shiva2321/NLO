"""Generate disjoint procedural SyntheticTrainRoom dataset and train OfflineGenUNet (exp_024 Option 3).

Strict train/val hygiene:
- Training scenes:   AaaSceneFamily::SyntheticTrainRoom, seeds 70000..70119 (120 scenes x 4 frames = 480 samples)
- Validation scenes: AaaSceneFamily::SyntheticTrainRoom, seeds 70200..70215 (16 scenes x 4 frames = 64 samples)
- Zero exposure to any of the 9 held-out benchmark scene families or seeds.
- Evaluates strictly against 256-spp 6-bounce unbiased MC references; saves weights to `data/offline_gen_recon.bin`.
"""

from __future__ import annotations

import json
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
from results_meta import build_meta, validate_meta
from nlo.game_gi import (
    EXP24_FAMILIES,
    OFFLINE_TRAIN_SEEDS_EXP24,
    OFFLINE_VAL_SEEDS_EXP24,
    TEST_SEEDS_EXP24,
    VAL_SEEDS_EXP24,
    camera_sweep_frames,
    tm_mse,
)
from nlo.neural_recon import (
    UNET_TOTAL_PARAMS,
    OfflineGenUNet,
    composite_hdr_and_tm_loss,
    decode_and_remodulate,
    save_unet_weights_bin,
)


def collect_split(
    eng: nlo_rs.RustAaaGiEngine,
    seeds: List[int],
    width: int = 640,
    height: int = 360,
    n_frames: int = 4,
    spp: int = 256,
    reset_each_frame: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xs: List[np.ndarray] = []
    auxs: List[np.ndarray] = []
    gts: List[np.ndarray] = []
    t0 = time.perf_counter()

    for idx, s in enumerate(seeds):
        eng.set_preset("SyntheticTrainRoom", seed=s, width=width, height=height, use_vk_hw_rt=True)
        eng.reset_cache(s)
        eng.reset_temporal()
        p0, l0, fov = eng.default_camera()
        cams = camera_sweep_frames(p0, l0, fov, n_frames=n_frames, dx=0.18, dz=0.10)
        for f, (cp, cl, cfov) in enumerate(cams):
            if reset_each_frame:
                eng.reset_temporal()
            eng.animate_scene(f * 0.05)
            u_in, aux10, gt_hwc = eng.capture_offline_unet_sample(
                cp, cl, fov_deg=cfov, gi_mode=13, seed=s * 31 + f + 1, spp=spp
            )
            xs.append(u_in.astype(np.float16))
            auxs.append(aux10.astype(np.float16))
            gts.append(np.transpose(gt_hwc, (2, 0, 1)).astype(np.float16))
        if (idx + 1) % 20 == 0 or (idx + 1) == len(seeds):
            print(f"  collected {idx + 1}/{len(seeds)} SyntheticTrainRoom scenes ({len(xs)} frames, {time.perf_counter() - t0:.1f}s)")

    return (
        torch.from_numpy(np.stack(xs, axis=0)),
        torch.from_numpy(np.stack(auxs, axis=0)),
        torch.from_numpy(np.stack(gts, axis=0)),
    )


def main() -> None:
    parser = __import__("argparse").ArgumentParser()
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing data/offline_gen_recon.bin on OFFLINE_VAL_SEEDS_EXP24 and log metadata.")
    args = parser.parse_args()

    out_bin = ROOT / "data" / "offline_gen_recon.bin"
    log_path = ROOT / "results" / "exp_024_pure_neural_vs_offline_gen" / "offline_train_log.json"

    # Sanity disjointness assertions (GEMINI.md §2.7)
    train_s = set(OFFLINE_TRAIN_SEEDS_EXP24)
    val_s = set(OFFLINE_VAL_SEEDS_EXP24)
    assert train_s.isdisjoint(val_s)
    assert train_s.isdisjoint(set(TEST_SEEDS_EXP24))
    assert train_s.isdisjoint(set(VAL_SEEDS_EXP24))
    assert "SyntheticTrainRoom" not in EXP24_FAMILIES

    if args.eval_only:
        from nlo.neural_recon import load_unet_weights_bin
        weights = load_unet_weights_bin(out_bin)
        eng = nlo_rs.RustAaaGiEngine(0)
        eng.set_offline_unet_weights(weights)
        trained_mses: List[float] = []
        untrained_mses: List[float] = []
        for s in OFFLINE_VAL_SEEDS_EXP24:
            eng.set_preset("SyntheticTrainRoom", seed=s, width=640, height=360, use_vk_hw_rt=True)
            p0, l0, fov = eng.default_camera()
            cams = camera_sweep_frames(p0, l0, fov, n_frames=4, dx=0.18, dz=0.10)
            cp, cl, cfov = cams[-1]
            eng.animate_scene(3 * 0.05)
            ref, _ = eng.render_pure_mc(cp, cl, fov_deg=cfov, spp=256, max_bounces=6, use_alias_table=True, seed=s * 31 + 4)
            eng.set_offline_unet_weights(weights)
            eng.reset_cache(s); eng.reset_temporal()
            for fi, (xp, xl, xf) in enumerate(cams):
                eng.animate_scene(fi * 0.05)
                h_tr, _ = eng.render_frame(xp, xl, fov_deg=xf, gi_mode=13, use_restir=False, use_svgf=False, use_nrc=False, train_steps=0, use_hwrt=True, seed=s * 31 + fi + 1)
            trained_mses.append(tm_mse(h_tr, ref))
            eng.clear_offline_unet_weights(seed=s + 99)
            eng.reset_cache(s); eng.reset_temporal()
            for fi, (xp, xl, xf) in enumerate(cams):
                eng.animate_scene(fi * 0.05)
                h_un, _ = eng.render_frame(xp, xl, fov_deg=xf, gi_mode=13, use_restir=False, use_svgf=False, use_nrc=False, train_steps=0, use_hwrt=True, seed=s * 31 + fi + 1)
            untrained_mses.append(tm_mse(h_un, ref))
        del eng
        meta = build_meta(
            exp_id="exp_024_offline_unet_train",
            seeds=list(OFFLINE_VAL_SEEDS_EXP24),
            tuning_seeds=list(OFFLINE_TRAIN_SEEDS_EXP24),
            config={"train_family": "SyntheticTrainRoom", "n_train_scenes": len(OFFLINE_TRAIN_SEEDS_EXP24), "n_val_scenes": len(OFFLINE_VAL_SEEDS_EXP24), "resolution": [640, 360], "gt_spp": 256, "params": UNET_TOTAL_PARAMS, "weights_bin": "data/offline_gen_recon.bin"},
            repo_root=ROOT,
        )
        payload = {"eval_only": True, "val_trained_tm_mse": float(np.mean(trained_mses)), "val_untrained_tm_mse": float(np.mean(untrained_mses)), "per_scene_trained": trained_mses, "per_scene_untrained": untrained_mses}
        assert not validate_meta(meta, min_seeds=1); log_path.parent.mkdir(parents=True, exist_ok=True); log_path.write_text(json.dumps({**payload, "_meta": meta}, indent=2), encoding="utf-8")
        print(f"OfflineVal (n={len(trained_mses)}): trained tm_mse={payload['val_trained_tm_mse']:.5f} vs untrained={payload['val_untrained_tm_mse']:.5f} -> wrote {log_path}")
        return

    eng = nlo_rs.RustAaaGiEngine(0)
    print(f"Pass 1: Collecting single-frame (has_prev=0) offline train split ({len(OFFLINE_TRAIN_SEEDS_EXP24)} scenes x 4 = {len(OFFLINE_TRAIN_SEEDS_EXP24)*4} frames @ 640x360, 256-spp MC)...")
    x_tr0, aux_tr, gt_tr = collect_split(
        eng, OFFLINE_TRAIN_SEEDS_EXP24, width=640, height=360, n_frames=4, spp=256, reset_each_frame=True
    )
    print(f"Pass 1: Collecting single-frame offline val split ({len(OFFLINE_VAL_SEEDS_EXP24)} scenes x 4 = {len(OFFLINE_VAL_SEEDS_EXP24)*4} frames @ 640x360, 256-spp MC)...")
    x_va0, aux_va, gt_va = collect_split(
        eng, OFFLINE_VAL_SEEDS_EXP24, width=640, height=360, n_frames=4, spp=256, reset_each_frame=True
    )

    dev = torch.device("cuda")
    torch.manual_seed(20261217)
    rng = np.random.default_rng(20261217)

    net = OfflineGenUNet().to(dev)
    opt1 = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs_s1 = 18
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs_s1, eta_min=2e-4)

    n_tr0 = x_tr0.shape[0]
    batch_size = 8
    best_s1_mse = float("inf")
    best_s1_weights = net.export_flat_weights()
    history: List[Dict[str, float]] = []

    def eval_split(x_s: torch.Tensor, a_s: torch.Tensor, g_s: torch.Tensor) -> Tuple[float, float]:
        net.eval()
        v_loss = 0.0
        tm_vals: List[float] = []
        n_s = x_s.shape[0]
        with torch.no_grad():
            for b0 in range(0, n_s, batch_size):
                xb = x_s[b0 : b0 + batch_size].to(device=dev, dtype=torch.float32)
                ab = a_s[b0 : b0 + batch_size].to(device=dev, dtype=torch.float32)
                gb = g_s[b0 : b0 + batch_size].to(device=dev, dtype=torch.float32)
                pred_hdr, _, _ = decode_and_remodulate(net(xb), ab)
                v_loss += float(composite_hdr_and_tm_loss(pred_hdr, gb).item())
                p_np = np.transpose(pred_hdr.cpu().numpy(), (0, 2, 3, 1))
                g_np = np.transpose(gb.cpu().numpy(), (0, 2, 3, 1))
                for k in range(p_np.shape[0]):
                    tm_vals.append(tm_mse(p_np[k], g_np[k]))
        return v_loss / max((n_s + batch_size - 1) // batch_size, 1), float(np.mean(tm_vals))

    t_train0 = time.perf_counter()
    print("Stage 1: Single-frame pretraining (18 epochs)...")
    for ep in range(1, epochs_s1 + 1):
        net.train()
        perm = rng.permutation(n_tr0)
        tr_loss_sum = 0.0
        tr_steps = 0
        for b0 in range(0, n_tr0, batch_size):
            b_idx = perm[b0 : b0 + batch_size]
            cy = int(rng.integers(0, 360 - 256 + 1))
            cx = int(rng.integers(0, 640 - 256 + 1))
            xb = x_tr0[b_idx, :, cy : cy + 256, cx : cx + 256].to(device=dev, dtype=torch.float32)
            ab = aux_tr[b_idx, :, cy : cy + 256, cx : cx + 256].to(device=dev, dtype=torch.float32)
            gb = gt_tr[b_idx, :, cy : cy + 256, cx : cx + 256].to(device=dev, dtype=torch.float32)
            opt1.zero_grad(set_to_none=True)
            pred_hdr, _, _ = decode_and_remodulate(net(xb), ab)
            loss = composite_hdr_and_tm_loss(pred_hdr, gb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt1.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1
        sched1.step()
        val_loss_mean, val_tm_mean = eval_split(x_va0, aux_va, gt_va)
        if val_tm_mean < best_s1_mse:
            best_s1_mse = val_tm_mean
            best_s1_weights = net.export_flat_weights()
        history.append({"stage": 1, "epoch": ep, "train_loss": tr_loss_sum / max(tr_steps, 1), "val_loss": val_loss_mean, "val_tm_mse": val_tm_mean})
        if ep % 6 == 0 or ep == 1 or ep == epochs_s1:
            print(f"  [S1] ep {ep:2d}/{epochs_s1} | tr={tr_loss_sum / max(tr_steps, 1):.5f} | val_tm_mse={val_tm_mean:.5f} (best={best_s1_mse:.5f})")

    print("Pass 2: Capturing authentic temporal-history inputs (has_prev=1) with Stage-1 UNet (spp=1)...")
    eng.set_offline_unet_weights(best_s1_weights)
    x_tr_seq, aux_tr_seq, _ = collect_split(
        eng, OFFLINE_TRAIN_SEEDS_EXP24, width=640, height=360, n_frames=4, spp=1, reset_each_frame=False
    )
    x_va_seq, aux_va_seq, _ = collect_split(
        eng, OFFLINE_VAL_SEEDS_EXP24, width=640, height=360, n_frames=4, spp=1, reset_each_frame=False
    )
    del eng
    torch.cuda.empty_cache()

    # Sample randomly from cold-start (has_prev=0) or temporal-history (has_prev=1) without duplicating gt/aux tensors
    x_tr_both = [x_tr0, x_tr_seq]
    aux_tr_both = [aux_tr, aux_tr_seq]
    x_va_both = [x_va0, x_va_seq]
    aux_va_both = [aux_va, aux_va_seq]

    def eval_both(x_pair: List[torch.Tensor], a_pair: List[torch.Tensor], g_s: torch.Tensor) -> Tuple[float, float]:
        l0, m0 = eval_split(x_pair[0], a_pair[0], g_s)
        l1, m1 = eval_split(x_pair[1], a_pair[1], g_s)
        return 0.5 * (l0 + l1), 0.5 * (m0 + m1)

    net.load_flat_weights(best_s1_weights)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    n_tr = n_tr0 * 2
    best_val_tm_mse = float("inf")
    best_weights = best_s1_weights

    print(f"Stage 2: Joint temporal + cold-start training ({epochs} epochs on {n_tr} frames)...", flush=True)
    for ep in range(1, epochs + 1):
        net.train()
        perm = rng.permutation(n_tr)
        tr_loss_sum = 0.0
        tr_steps = 0
        for b0 in range(0, n_tr, batch_size):
            b_idx = perm[b0 : b0 + batch_size]
            xb_list, ab_list, gb_list = [], [], []
            if ep <= 18:
                cy = int(rng.integers(0, 360 - 256 + 1))
                cx = int(rng.integers(0, 640 - 256 + 1))
                for idx_raw in b_idx:
                    src = 0 if idx_raw < n_tr0 else 1
                    ii = int(idx_raw % n_tr0)
                    xb_list.append(x_tr_both[src][ii, :, cy : cy + 256, cx : cx + 256])
                    ab_list.append(aux_tr_both[src][ii, :, cy : cy + 256, cx : cx + 256])
                    gb_list.append(gt_tr[ii, :, cy : cy + 256, cx : cx + 256])
            else:
                for idx_raw in b_idx:
                    src = 0 if idx_raw < n_tr0 else 1
                    ii = int(idx_raw % n_tr0)
                    xb_list.append(x_tr_both[src][ii])
                    ab_list.append(aux_tr_both[src][ii])
                    gb_list.append(gt_tr[ii])
            xb = torch.stack(xb_list, dim=0).to(device=dev, dtype=torch.float32)
            ab = torch.stack(ab_list, dim=0).to(device=dev, dtype=torch.float32)
            gb = torch.stack(gb_list, dim=0).to(device=dev, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            out12 = net(xb)
            pred_hdr, _, _ = decode_and_remodulate(out12, ab)
            loss = composite_hdr_and_tm_loss(pred_hdr, gb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1

        sched.step()
        val_loss_mean, val_tm_mean = eval_both(x_va_both, aux_va_both, gt_va)
        tr_loss_mean = tr_loss_sum / max(tr_steps, 1)
        history.append(
            {
                "stage": 2,
                "epoch": ep,
                "train_loss": tr_loss_mean,
                "val_loss": val_loss_mean,
                "val_tm_mse": val_tm_mean,
            }
        )
        if val_tm_mean < best_val_tm_mse:
            best_val_tm_mse = val_tm_mean
            best_weights = net.export_flat_weights()

        if ep % 4 == 0 or ep == 1 or ep == epochs:
            print(
                f"  [S2] ep {ep:2d}/{epochs} | train_loss={tr_loss_mean:.5f} | val_loss={val_loss_mean:.5f} | "
                f"val_tm_mse={val_tm_mean:.5f} (best={best_val_tm_mse:.5f})",
                flush=True,
            )

    out_bin = ROOT / "data" / "offline_gen_recon.bin"
    save_unet_weights_bin(out_bin, best_weights)
    print(f"Saved best OfflineGenUNet ({UNET_TOTAL_PARAMS} params, best val_tm_mse={best_val_tm_mse:.5f}) -> {out_bin} in {time.perf_counter() - t_train0:.1f}s")

    log_path = ROOT / "results" / "exp_024_pure_neural_vs_offline_gen" / "offline_train_log.json"
    meta = build_meta(
        exp_id="exp_024_offline_unet_train",
        seeds=list(OFFLINE_VAL_SEEDS_EXP24),
        tuning_seeds=list(OFFLINE_TRAIN_SEEDS_EXP24),
        config={
            "train_family": "SyntheticTrainRoom",
            "n_train_scenes": len(OFFLINE_TRAIN_SEEDS_EXP24),
            "n_val_scenes": len(OFFLINE_VAL_SEEDS_EXP24),
            "n_frames_per_scene": 4,
            "resolution": [640, 360],
            "gt_spp": 256,
            "epochs_stage1": epochs_s1,
            "epochs_stage2": epochs,
            "params": UNET_TOTAL_PARAMS,
            "weights_bin": "data/offline_gen_recon.bin",
        },
        repo_root=ROOT,
    )
    payload = {
        "best_val_tm_mse": best_val_tm_mse,
        "history": history,
    }
    assert not validate_meta(meta, min_seeds=1); log_path.parent.mkdir(parents=True, exist_ok=True); log_path.write_text(json.dumps({**payload, "_meta": meta}, indent=2), encoding="utf-8")
    print(f"Wrote {log_path}")


if __name__ == "__main__":
    main()
