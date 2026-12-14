"""Validation hyperparameter tuning on VAL_SEEDS_GAME = 9000..9020 (disjoint from TEST_SEEDS_GAME)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta
from nlo.game_gi import (
    GAME_FAMILIES,
    VAL_SEEDS_GAME,
    GameRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
)


def compute_metrics(pred_hdr: np.ndarray, ref_hdr: np.ndarray) -> dict[str, float]:
    mse = hdr_mse(pred_hdr, ref_hdr)
    p_u8 = aces_tonemap(pred_hdr).astype(np.float64) / 255.0
    r_u8 = aces_tonemap(ref_hdr).astype(np.float64) / 255.0
    s_mse = float(np.mean((p_u8 - r_u8) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(s_mse, 1e-12)))
    return {"mse": mse, "psnr": psnr}


def main() -> None:
    eng = nlo_rs.RustGameGiEngine(max_train_rays=2048, max_width=1280, max_height=720, seed=42)
    w, h = 640, 360

    # Precompute 128-spp reference for all 21 disjoint validation scenes (7 per family)
    val_refs = []
    for idx, sd in enumerate(VAL_SEEDS_GAME):
        fam = GAME_FAMILIES[idx % len(GAME_FAMILIES)]
        eng.set_preset(fam, seed=sd)
        pos, look, fov = eng.default_camera()
        dx = 0.16 if fam == "ArchVilla" else 0.12
        frames = camera_sweep_frames(tuple(pos), tuple(look), fov, n_frames=16, dx=dx, dz=0.08)
        f_pos, f_look, f_fov = frames[-1]
        ref_hdr, ref_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, width=w, height=h, spp=128, max_bounces=10, seed=90000 + sd)
        val_refs.append((sd, fam, frames, ref_hdr))
    print(f"Prepared {len(val_refs)} validation references ({w}x{h}, 128 spp).")

    candidates = [
        {"name": "cfg_lr010_s2", "train_steps": 2, "train_rays": 1536, "lr": 0.010, "ema_decay": 0.90},
        {"name": "cfg_lr015_s2", "train_steps": 2, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.90},
        {"name": "cfg_lr015_s3", "train_steps": 3, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.90},
        {"name": "cfg_lr020_s2", "train_steps": 2, "train_rays": 2048, "lr": 0.020, "ema_decay": 0.88},
        {"name": "cfg_lr012_s3", "train_steps": 3, "train_rays": 1536, "lr": 0.012, "ema_decay": 0.92},
        {"name": "cfg_lr018_s3", "train_steps": 3, "train_rays": 2048, "lr": 0.018, "ema_decay": 0.90},
    ]

    logs = []
    best = None
    best_score = 1e18

    for c in candidates:
        mses_z, mses_h, ms_z_list, ms_h_list = [], [], [], []
        for sd, fam, frames, ref_hdr in val_refs:
            eng.set_preset(fam, seed=sd)
            # gi_mode = 0
            eng.reset_all(seed=101 + sd, out_bias=-4.0)
            cfg_z = GameRenderConfig(
                gi_mode=0, train_steps=c["train_steps"], train_rays=c["train_rays"], lr=c["lr"], ema_decay=c["ema_decay"], profile_stages=False
            ).as_kwargs()
            hz = None
            tz = 0.0
            for fi, (fp, fl, ff) in enumerate(frames):
                hz, st = eng.render_frame(fp, fl, fov_deg=ff, width=w, height=h, seed=4000 + sd * 31 + fi, **cfg_z)
                tz = st["total_ms"]
            mses_z.append(hdr_mse(hz, ref_hdr))
            ms_z_list.append(tz)

            # gi_mode = 1
            eng.reset_all(seed=101 + sd, out_bias=-4.0)
            cfg_h = GameRenderConfig(
                gi_mode=1, train_steps=c["train_steps"], train_rays=c["train_rays"], lr=c["lr"], ema_decay=c["ema_decay"], profile_stages=False
            ).as_kwargs()
            hh = None
            th = 0.0
            for fi, (fp, fl, ff) in enumerate(frames):
                hh, st = eng.render_frame(fp, fl, fov_deg=ff, width=w, height=h, seed=4000 + sd * 31 + fi, **cfg_h)
                th = st["total_ms"]
            mses_h.append(hdr_mse(hh, ref_hdr))
            ms_h_list.append(th)

        mz = float(np.mean(mses_z))
        mh = float(np.mean(mses_h))
        row = {
            **c,
            "val_zero_mse": mz,
            "val_hyb1b_mse": mh,
            "val_zero_ms": float(np.mean(ms_z_list)),
            "val_hyb1b_ms": float(np.mean(ms_h_list)),
            "combined_score": 0.5 * (mz + mh),
        }
        logs.append(row)
        print(
            f"[val] {c['name']:14s} | ZeroInd={mz:.5f} ({row['val_zero_ms']:.2f}ms) | Hyb1B={mh:.5f} ({row['val_hyb1b_ms']:.2f}ms)"
        )
        if row["combined_score"] < best_score:
            best_score = row["combined_score"]
            best = row

    out_dir = REPO_ROOT / "results" / "exp_013_game_gi"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "candidates": logs,
        "selected": best,
        "_meta": build_meta(
            exp_id="exp_013_game_gi",
            seeds=list(VAL_SEEDS_GAME),
            config={"resolution": f"{w}x{h}", "candidates_tried": len(candidates)},
            command="python scripts/tune_exp013_game.py",
            repo_root=REPO_ROOT,
        ),
    }
    with open(out_dir / "tuning_log.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved {out_dir / 'tuning_log.json'} | selected={best['name']}")


if __name__ == "__main__":
    main()
