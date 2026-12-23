"""Capture disjoint SyntheticTrainWorld sequences and train KPCN-WMMA via 4-frame BPTT (exp_031).

Strict train/val hygiene (GEMINI.md §2.7, §4):
- Training:   SyntheticTrainWorld, OFFLINE_TRAIN_SEEDS_EXP25 (71000..71239, 240 scenes x 4 frames @ 384x224)
- Validation: SyntheticTrainWorld, OFFLINE_VAL_SEEDS_EXP25   (71300..71323, 24 scenes x 4 frames @ 384x224)
- Ground truth: 256-spp 6-bounce unbiased Monte Carlo path tracer.
- Zero exposure to any of the 10 held-out EXP25 benchmark families or seeds.
- Saves trained weights to `data/kpcn_wmma.bin` and logs metrics to
  `results/exp_031_kpcn_wmma/offline_train_log.json` with `.integrity` metadata.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    OFFLINE_TRAIN_SEEDS_EXP25,
    OFFLINE_VAL_SEEDS_EXP25,
    camera_sweep_frames,
)
from nlo.kpcn_wmma import (
    KPCN_TOTAL_PARAMS,
    KpcnWmmaNet,
    kpcn_apply_differentiable,
    kpcn_composite_torch,
    kpcn_loss,
    save_kpcn_bin,
)


def _slog1p(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs().clamp(max=1e4))


def _plog1p(x: torch.Tensor) -> torch.Tensor:
    return torch.log1p(x.clamp(min=0.0, max=1e4))


def _luma3(x: torch.Tensor) -> torch.Tensor:
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def _warp_2d(x: torch.Tensor, warp_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather `[B, C, H, W]` using exact CUDA nearest prev pixel index `[B, H, W]`. Returns `(warped, valid)`."""
    bsz, ch, h, w = x.shape
    flat_x = x.reshape(bsz, ch, h * w)
    flat_i = warp_idx.reshape(bsz, h * w).long()
    valid = (flat_i >= 0).float()
    safe_i = flat_i.clamp(min=0).unsqueeze(1).expand(bsz, ch, h * w)
    warped = torch.gather(flat_x, 2, safe_i) * valid.unsqueeze(1)
    return warped.reshape(bsz, ch, h, w), valid.reshape(bsz, 1, h, w)


def _local_std_3x3(luma: torch.Tensor) -> torch.Tensor:
    """Fast box-approximation 3x3 std matching kpcn_pack_unshuffle_nhwc_kernel scale."""
    m1 = F.avg_pool2d(luma, 3, stride=1, padding=1)
    m2 = F.avg_pool2d(luma * luma, 3, stride=1, padding=1)
    return (m2 - m1 * m1).clamp(min=0.0).sqrt()


def build_pix24_torch(
    diff_cur: torch.Tensor,
    spec_cur: torch.Tensor,
    dir_cur: torch.Tensor,
    diff_prev_w: torch.Tensor,
    spec_prev_w: torch.Tensor,
    dir_prev_w: torch.Tensor,
    val_d: torch.Tensor,
    val_s: torch.Tensor,
    pos_t: torch.Tensor,
    norm_r: torch.Tensor,
    spec_hit_t: torch.Tensor,
    d_std: torch.Tensor,
    s_std: torch.Tensor,
) -> torch.Tensor:
    valid = (pos_t[:, 3:4] >= 0.0).float()
    depth = pos_t[:, 3:4].clamp(min=0.0)
    sht = spec_hit_t.clamp(min=0.0)
    pix24 = torch.cat([
        _slog1p(diff_cur),
        _plog1p(spec_cur),
        _plog1p(_luma3(dir_cur)),
        _plog1p(d_std),
        _plog1p(s_std),
        _slog1p(diff_prev_w),
        _plog1p(spec_prev_w),
        _plog1p(_luma3(dir_prev_w)),
        val_d,
        val_s,
        norm_r[:, 0:3],
        norm_r[:, 3:4],
        _plog1p(depth) * 0.25,
        torch.where(spec_hit_t > 0.0, _plog1p(sht) * 0.25, torch.zeros_like(sht)),
    ], dim=1)
    return (pix24 * valid).clamp(-12.0, 12.0)


def open_memmaps(cache_dir: Path, split: str, n_sc: int, n_fr: int, h: int, w: int, mode: str) -> Dict[str, np.memmap]:
    sd = cache_dir / split
    sd.mkdir(parents=True, exist_ok=True)
    h2, w2 = h // 2, w // 2
    specs = {
        "diff_cur": (np.float16, (n_sc, n_fr, 3, h, w)),
        "spec_cur": (np.float16, (n_sc, n_fr, 3, h, w)),
        "dir_cur":  (np.float16, (n_sc, n_fr, 3, h, w)),
        "vol":      (np.float16, (n_sc, n_fr, 3, h, w)),
        "pos_t":    (np.float16, (n_sc, n_fr, 4, h, w)),
        "norm_r":   (np.float16, (n_sc, n_fr, 4, h, w)),
        "diff_alb": (np.float16, (n_sc, n_fr, 4, h, w)),
        "spec_alb": (np.float16, (n_sc, n_fr, 4, h, w)),
        "emit":     (np.float16, (n_sc, n_fr, 3, h, w)),
        "mat_id":   (np.int32,   (n_sc, n_fr, 1, h, w)),
        "sht":      (np.float16, (n_sc, n_fr, 1, h, w)),
        "warp_d":   (np.int32,   (n_sc, n_fr, h, w)),
        "warp_s":   (np.int32,   (n_sc, n_fr, h, w)),
        "warp_h2":  (np.int32,   (n_sc, n_fr, h2, w2)),
        "gt":       (np.float16, (n_sc, n_fr, 3, h, w)),
    }
    return {k: np.memmap(str(sd / f"{k}.dat"), dtype=dt, mode=mode, shape=sh) for k, (dt, sh) in specs.items()}


def collect_split(
    eng: nlo_rs.RustAaaGiEngine,
    cache_dir: Path,
    split: str,
    seeds: List[int],
    w: int,
    h: int,
    n_frames: int,
    spp: int,
) -> Dict[str, np.memmap]:
    done = cache_dir / split / "DONE.json"
    if done.exists():
        info = json.loads(done.read_text(encoding="utf-8"))
        if info.get("n_scenes") == len(seeds) and info.get("n_frames") == n_frames and info.get("w") == w and info.get("h") == h and info.get("spp") == spp:
            print(f"Reusing cached {split} memmap at {cache_dir / split}", flush=True)
            return open_memmaps(cache_dir, split, len(seeds), n_frames, h, w, "r")

    mm = open_memmaps(cache_dir, split, len(seeds), n_frames, h, w, "w+")
    t0 = time.perf_counter()
    for i, s in enumerate(seeds):
        eng.set_preset("SyntheticTrainWorld", seed=s, width=w, height=h, use_vk_hw_rt=True)
        eng.reset_cache(s + 101)
        eng.reset_temporal()
        p0, l0, fov = eng.default_camera()
        cams = camera_sweep_frames(p0, l0, fov, n_frames=n_frames, dx=0.18, dz=0.10)
        for fi, (cp, cl, cf) in enumerate(cams):
            eng.animate_scene(fi * 0.05)
            d = eng.capture_kpcn_sample(cp, cl, fov_deg=cf, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, seed=s * 41 + fi, spp=spp)
            mm["diff_cur"][i, fi] = np.transpose(d["diff_cur"][:, :, :3], (2, 0, 1)).astype(np.float16)
            mm["spec_cur"][i, fi] = np.transpose(d["spec_cur"][:, :, :3], (2, 0, 1)).astype(np.float16)
            mm["dir_cur"][i, fi]  = np.transpose(d["dir_cur"][:, :, :3], (2, 0, 1)).astype(np.float16)
            mm["vol"][i, fi]      = np.transpose(d["vol"][:, :, :3], (2, 0, 1)).astype(np.float16)
            mm["pos_t"][i, fi]    = np.transpose(d["pos_t"], (2, 0, 1)).astype(np.float16)
            mm["norm_r"][i, fi]   = np.transpose(d["norm_r"], (2, 0, 1)).astype(np.float16)
            mm["diff_alb"][i, fi] = np.transpose(d["diff_alb"], (2, 0, 1)).astype(np.float16)
            mm["spec_alb"][i, fi] = np.transpose(d["spec_alb"], (2, 0, 1)).astype(np.float16)
            mm["emit"][i, fi]     = np.transpose(d["emit"][:, :, :3], (2, 0, 1)).astype(np.float16)
            mm["mat_id"][i, fi]   = d["mat_id"][None, :, :].astype(np.int32)
            mm["sht"][i, fi]      = d["spec_hit_t"][None, :, :].astype(np.float16)
            mm["warp_d"][i, fi]   = d["warp_d"]
            mm["warp_s"][i, fi]   = d["warp_s"]
            mm["warp_h2"][i, fi]  = d["warp_h2"]
            mm["gt"][i, fi]       = np.transpose(d["gt_hdr"], (2, 0, 1)).astype(np.float16)
        if (i + 1) % 24 == 0 or i + 1 == len(seeds):
            print(f"  [{split}] {i+1:3d}/{len(seeds)} scenes ({time.perf_counter()-t0:.1f}s)", flush=True)
    for m in mm.values():
        m.flush()
    done.write_text(json.dumps({"n_scenes": len(seeds), "n_frames": n_frames, "w": w, "h": h, "spp": spp}), encoding="utf-8")
    return mm


def run_sequence_bptt(
    model: KpcnWmmaNet,
    mm: Dict[str, np.memmap],
    idxs: np.ndarray,
    n_frames: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Run exact 4-frame recurrent BPTT feeding the model's OWN predicted history into t+1."""
    def load(k: str, t: int, dtype=torch.float32) -> torch.Tensor:
        return torch.from_numpy(np.array(mm[k][idxs, t], copy=True)).to(device=device, dtype=dtype)

    bsz = len(idxs)
    h, w = mm["gt"].shape[-2], mm["gt"].shape[-1]
    h2, w2 = h // 2, w // 2
    h_state = torch.zeros((bsz, 16, h2, w2), device=device, dtype=torch.float32)
    diff_hist = torch.zeros((bsz, 3, h, w), device=device, dtype=torch.float32)
    spec_hist = torch.zeros((bsz, 3, h, w), device=device, dtype=torch.float32)
    dir_hist = torch.zeros((bsz, 3, h, w), device=device, dtype=torch.float32)

    losses = []
    tm_mses = []
    for t in range(n_frames):
        diff_cur = load("diff_cur", t).clamp(-50.0, 200.0)
        spec_cur = load("spec_cur", t).clamp(0.0, 200.0)
        dir_cur = load("dir_cur", t).clamp(0.0, 200.0)
        vol = load("vol", t).clamp(0.0, 50.0)
        pos_t = load("pos_t", t)
        norm_r = load("norm_r", t)
        diff_alb = load("diff_alb", t)
        spec_alb = load("spec_alb", t)
        emit = load("emit", t)
        mat_id = load("mat_id", t, torch.float32)
        sht = load("sht", t)
        warp_d = load("warp_d", t, torch.int64)
        warp_s = load("warp_s", t, torch.int64)
        warp_h2 = load("warp_h2", t, torch.int64)
        gt = load("gt", t).clamp(0.0, 100.0)

        if t == 0:
            diff_pw = torch.zeros_like(diff_cur)
            spec_pw = torch.zeros_like(spec_cur)
            dir_pw = torch.zeros_like(dir_cur)
            val_d = torch.zeros((bsz, 1, h, w), device=device)
            val_s = torch.zeros((bsz, 1, h, w), device=device)
            h_pw = h_state
        else:
            diff_pw, val_d = _warp_2d(diff_hist, warp_d)
            dir_pw, _ = _warp_2d(dir_hist, warp_d)
            spec_pw, val_s = _warp_2d(spec_hist, warp_s)
            h_pw, _ = _warp_2d(h_state, warp_h2)

        d_std = _local_std_3x3(_luma3(diff_cur))
        s_std = _local_std_3x3(_luma3(spec_cur))
        pix24 = build_pix24_torch(diff_cur, spec_cur, dir_cur, diff_pw, spec_pw, dir_pw, val_d, val_s, pos_t, norm_r, sht, d_std, s_std)
        ctrl28, h_state = model(pix24, h_pw)
        diff_den, spec_den, dir_den, diff_hist, spec_hist, dir_hist = kpcn_apply_differentiable(
            ctrl28, diff_cur, spec_cur, dir_cur, diff_pw, spec_pw, dir_pw, val_d, val_s, pos_t, norm_r, mat_id
        )
        pred_hdr = kpcn_composite_torch(diff_den, spec_den, dir_den, diff_alb, spec_alb, emit, pos_t, vol)
        w_t = 0.5 if t == 0 else (1.0 if t < n_frames - 1 else 1.5)
        losses.append(w_t * kpcn_loss(pred_hdr, gt))
        with torch.no_grad():
            ptm = pred_hdr.clamp(0.0, 100.0)
            ptm = ptm / (1.0 + ptm)
            gtm = gt / (1.0 + gt)
            tm_mses.append(float(F.mse_loss(ptm, gtm).item()))
    total_loss = sum(losses) / (0.5 + max(n_frames - 2, 0) * 1.0 + 1.5)
    return total_loss, float(np.mean(tm_mses[1:]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=384)
    ap.add_argument("--h", type=int, default=224)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(20261221)
    np.random.seed(20261221)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = ROOT / "scratch" / "kpcn_cache_exp031"
    out_dir = ROOT / "results" / "exp_031_kpcn_wmma"
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = ROOT / "data" / "kpcn_wmma.bin"
    t_start = time.perf_counter()

    print(f"Collecting disjoint SyntheticTrainWorld ({len(OFFLINE_TRAIN_SEEDS_EXP25)} train + {len(OFFLINE_VAL_SEEDS_EXP25)} val x {args.frames}f @ {args.w}x{args.h}, {args.spp}-spp)...", flush=True)
    eng = nlo_rs.RustAaaGiEngine(0)
    mm_tr = collect_split(eng, cache_dir, "train", list(OFFLINE_TRAIN_SEEDS_EXP25), args.w, args.h, args.frames, args.spp)
    mm_va = collect_split(eng, cache_dir, "val", list(OFFLINE_VAL_SEEDS_EXP25), args.w, args.h, args.frames, args.spp)
    del eng
    gc.collect()

    model = KpcnWmmaNet().to(device)
    print(f"Training KpcnWmmaNet ({KPCN_TOTAL_PARAMS} params) on {device} for {args.epochs} epochs...", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    def eval_val() -> float:
        model.eval()
        vals = []
        with torch.no_grad():
            n_va = len(OFFLINE_VAL_SEEDS_EXP25)
            for s0 in range(0, n_va, args.batch):
                idx = np.arange(s0, min(s0 + args.batch, n_va))
                _, tm = run_sequence_bptt(model, mm_va, idx, args.frames, device)
                vals.append(tm * len(idx))
        return float(sum(vals) / n_va)

    untrained_val = eval_val()
    print(f"  epoch  0 (untrained): val_tm_mse={untrained_val:.5f}", flush=True)
    best_val = untrained_val
    best_wts = model.export_flat_weights()
    best_ep = 0
    history = [{"epoch": 0, "train_loss": None, "val_tm_mse": untrained_val}]

    rng = np.random.default_rng(20261221)
    n_tr = len(OFFLINE_TRAIN_SEEDS_EXP25)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        ep_losses = []
        t_ep = time.perf_counter()
        for s0 in range(0, n_tr, args.batch):
            idx = order[s0 : s0 + args.batch]
            opt.zero_grad(set_to_none=True)
            loss, _ = run_sequence_bptt(model, mm_tr, idx, args.frames, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()
        val_tm = eval_val()
        tr_l = float(np.mean(ep_losses))
        history.append({"epoch": ep, "train_loss": tr_l, "val_tm_mse": val_tm, "lr": float(sched.get_last_lr()[0])})
        mark = ""
        if val_tm < best_val:
            best_val = val_tm
            best_ep = ep
            best_wts = model.export_flat_weights()
            save_kpcn_bin(bin_path, best_wts)
            mark = " *BEST*"
        print(f"  epoch {ep:2d}/{args.epochs}: train_loss={tr_l:.5f} val_tm_mse={val_tm:.5f} ({time.perf_counter()-t_ep:.1f}s){mark}", flush=True)

    del mm_tr, mm_va
    gc.collect()
    if not args.keep_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
        print(f"Deleted temp cache {cache_dir}", flush=True)

    meta = build_meta(
        "exp_031_kpcn_wmma_train",
        list(OFFLINE_VAL_SEEDS_EXP25),
        {"train_seeds": len(OFFLINE_TRAIN_SEEDS_EXP25), "val_seeds": len(OFFLINE_VAL_SEEDS_EXP25), "w": args.w, "h": args.h, "frames": args.frames, "spp": args.spp, "epochs": args.epochs, "batch": args.batch, "lr": args.lr},
        repo_root=ROOT,
    )
    write_results(out_dir / "offline_train_log.json", {
        "elapsed_s": float(time.perf_counter() - t_start),
        "params": KPCN_TOTAL_PARAMS,
        "untrained_val_tm_mse": untrained_val,
        "best_val_tm_mse": best_val,
        "best_epoch": best_ep,
        "weights_path": str(bin_path),
        "history": history,
    }, meta)
    print(f"Saved best epoch {best_ep} (val_tm_mse={best_val:.5f} vs untrained {untrained_val:.5f}) to {bin_path}", flush=True)


if __name__ == "__main__":
    main()
