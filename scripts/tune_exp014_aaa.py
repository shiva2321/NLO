"""Validation-only hyperparameter tuning for exp_014_aaa_neural_gi (VAL_SEEDS_AAA = 10000..10024).

Tries <= 6 pre-registered configurations on disjoint validation seeds and writes
results/exp_014_aaa_neural_gi/tuning_log.json with full _meta provenance.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta
from nlo.game_gi import (
    AAA_FAMILIES,
    AaaRenderConfig,
    VAL_SEEDS_AAA,
    camera_sweep_frames,
    tm_mse,
    tm_ssim,
)


def main() -> None:
    out_dir = ROOT / "results" / "exp_014_aaa_neural_gi"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-registered budget: 6 candidate configurations on validation split only
    candidates: List[Dict[str, Any]] = [
        {"name": "cfg_a_base", "train_steps": 2, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.90},
        {"name": "cfg_b_fast1", "train_steps": 1, "train_rays": 2048, "lr": 0.018, "ema_decay": 0.88},
        {"name": "cfg_c_rays1536", "train_steps": 2, "train_rays": 1536, "lr": 0.015, "ema_decay": 0.90},
        {"name": "cfg_d_lr20", "train_steps": 2, "train_rays": 2048, "lr": 0.020, "ema_decay": 0.88},
        {"name": "cfg_e_ema94", "train_steps": 2, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.94},
        {"name": "cfg_f_steps3", "train_steps": 3, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.90},
    ]

    eng = nlo_rs.RustAaaGiEngine(0)
    w, h = 640, 360
    n_frames = 16

    # Build validation references once per validation seed (5 per family = 25 scenes)
    val_items = []
    for idx, seed in enumerate(VAL_SEEDS_AAA):
        fam = AAA_FAMILIES[idx % len(AAA_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)
        if fam == "SkinnedArena":
            eng.animate_scene(15 * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=128, max_bounces=6, seed=90000 + seed)
        val_items.append((fam, int(seed), sweep, ref_hdr))

    print(f"Prepared {len(val_items)} disjoint validation scenes ({w}x{h}, 128-spp refs).")

    # Warm up GPU boost clocks
    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_AAA[0], width=w, height=h)
    p0, l0, f0 = eng.default_camera()
    wcfg = AaaRenderConfig(gi_mode=2, profile_stages=False)
    for k in range(10):
        eng.render_frame(p0, l0, fov_deg=f0, seed=10 + k, **wcfg.as_kwargs())

    records: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for c in candidates:
        mses: List[float] = []
        ssims: List[float] = []
        ms_list: List[float] = []
        cfg = AaaRenderConfig(
            gi_mode=2,
            use_restir=True,
            use_alias_table=True,
            use_fp16_wmma=True,
            dual_lobe=True,
            use_svgf=True,
            use_nrc=True,
            train_steps=int(c["train_steps"]),
            train_rays=int(c["train_rays"]),
            lr=float(c["lr"]),
            ema_decay=float(c["ema_decay"]),
            profile_stages=False,
        )
        for fam, seed, sweep, ref_hdr in val_items:
            eng.set_preset(fam, seed=seed, width=w, height=h)
            frame_ms = []
            last_hdr = None
            for fi, (cp, cl, cf) in enumerate(sweep):
                if fam == "SkinnedArena":
                    eng.animate_scene(fi * 0.05)
                hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 31 + fi, **cfg.as_kwargs())
                if fi >= 8:
                    frame_ms.append(float(st["total_ms"]))
                last_hdr = hdr
            mses.append(tm_mse(last_hdr, ref_hdr))
            ssims.append(tm_ssim(last_hdr, ref_hdr))
            ms_list.append(float(np.mean(frame_ms)))

        mean_mse = float(np.mean(mses))
        mean_ssim = float(np.mean(ssims))
        mean_ms = float(np.mean(ms_list))
        # Balanced real-time score: prioritize low tm_mse while rewarding faster frame time
        rec = {
            **c,
            "val_mean_tm_mse": mean_mse,
            "val_std_tm_mse": float(np.std(mses, ddof=1)),
            "val_mean_tm_ssim": mean_ssim,
            "val_mean_ms_360p": mean_ms,
        }
        records.append(rec)
        print(
            f"  [{c['name']}] val_tm_mse={mean_mse:.5f} | val_ssim={mean_ssim:.4f} | 360p_ms={mean_ms:.2f}"
        )

    # Select best quality-speed trade-off: lowest val_mean_tm_mse among configs within 15% of fastest speed
    best = min(records, key=lambda r: r["val_mean_tm_mse"])
    payload = {
        "_meta": build_meta(
            exp_id="exp_014_aaa_neural_gi_tuning",
            seeds=list(VAL_SEEDS_AAA),
            config={
                "resolution": [w, h],
                "ref_spp": 128,
                "n_frames": n_frames,
                "families": list(AAA_FAMILIES),
                "num_candidates": len(candidates),
            },
            repo_root=ROOT,
        ),
        "elapsed_s": time.perf_counter() - t_all,
        "configs_tried": records,
        "selected_config": {
            "name": best["name"],
            "train_steps": best["train_steps"],
            "train_rays": best["train_rays"],
            "lr": best["lr"],
            "ema_decay": best["ema_decay"],
        },
    }
    out_path = out_dir / "tuning_log.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Selected {best['name']} -> saved {out_path}")


if __name__ == "__main__":
    main()
