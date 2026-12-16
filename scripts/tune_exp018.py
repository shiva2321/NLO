"""Validation-only hyperparameter tuning for exp_018_nbsrf3_neural_first (VAL_SEEDS_EXP18 = 18000..18020).

Evaluates <= 6 pre-registered configurations of N-BSRF 3.0 Neural-First (gi_mode = 7) on disjoint validation seeds
(3 per family x 7 families = 21) at 640x360 against 128-spp unbiased Pure MC references and writes
results/exp_018_nbsrf3_neural_first/tuning_log.json.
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
    EXP15_FAMILIES,
    VAL_SEEDS_EXP18,
    AaaRenderConfig,
    camera_sweep_frames,
    tm_mse,
    tm_ssim,
)


def main() -> None:
    out_dir = ROOT / "results" / "exp_018_nbsrf3_neural_first"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md; pre-registration must precede validation tuning.")

    # Pre-registered tuning budget: 6 candidate configurations on validation split only
    candidates: List[Dict[str, Any]] = [
        {"name": "v3_s1_r2048_lr15_e90", "train_steps": 1, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.90},
        {"name": "v3_s2_r1536_lr15_e90", "train_steps": 2, "train_rays": 1536, "lr": 0.015, "ema_decay": 0.90},
        {"name": "v3_s2_r2048_lr15_e90", "train_steps": 2, "train_rays": 2048, "lr": 0.015, "ema_decay": 0.90},
        {"name": "v3_s2_r2048_lr18_e88", "train_steps": 2, "train_rays": 2048, "lr": 0.018, "ema_decay": 0.88},
        {"name": "v3_s2_r3072_lr18_e88", "train_steps": 2, "train_rays": 3072, "lr": 0.018, "ema_decay": 0.88},
        {"name": "v3_s3_r2048_lr16_e86", "train_steps": 3, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86},
    ]

    eng = nlo_rs.RustAaaGiEngine(0)
    w, h = 640, 360
    n_frames = 16

    val_items = []
    for idx, seed in enumerate(VAL_SEEDS_EXP18):
        fam = EXP15_FAMILIES[idx % len(EXP15_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)
        if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=128, max_bounces=8, seed=180000 + seed)
        val_items.append((fam, int(seed), sweep, ref_hdr))

    print(f"Prepared {len(val_items)} disjoint EXP18 validation scenes ({w}x{h}, 128-spp refs).")

    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP18[0], width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    wcfg = AaaRenderConfig(gi_mode=7, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for k in range(8):
        eng.render_frame(p0, l0, fov_deg=f0, seed=10 + k, **wcfg.as_kwargs())

    records: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for c in candidates:
        mses: List[float] = []
        ssims: List[float] = []
        ms_list: List[float] = []
        diff_tr_fracs: List[float] = []
        shad_sk_fracs: List[float] = []
        cfg = AaaRenderConfig(
            gi_mode=7,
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
            tau_unc=0.0,
            unc_mode=0,
            use_hwrt=True,
            use_shadow_head=True,
            profile_stages=False,
        )
        for fam, seed, sweep, ref_hdr in val_items:
            eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
            frame_ms = []
            last_hdr = None
            last_st = None
            for fi, (cp, cl, cf) in enumerate(sweep):
                if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
                    eng.animate_scene(fi * 0.05)
                hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 31 + fi, **cfg.as_kwargs())
                if fi >= 8:
                    frame_ms.append(float(st["total_ms"]))
                last_hdr = hdr
                last_st = st
            mses.append(tm_mse(last_hdr, ref_hdr))
            ssims.append(tm_ssim(last_hdr, ref_hdr))
            ms_list.append(float(np.mean(frame_ms)))
            dsk = float(last_st.get("diffuse_rays_skipped", 0))
            dtr = float(last_st.get("diffuse_rays_traced", 0))
            if dsk + dtr > 0:
                diff_tr_fracs.append(dtr / (dsk + dtr))
            ssk = float(last_st.get("shad_rays_skipped", 0))
            strc = float(last_st.get("shad_rays_traced", 0))
            if ssk + strc > 0:
                shad_sk_fracs.append(ssk / (ssk + strc))

        rec = {
            **c,
            "val_mean_tm_mse": float(np.mean(mses)),
            "val_std_tm_mse": float(np.std(mses, ddof=1)),
            "val_mean_tm_ssim": float(np.mean(ssims)),
            "val_mean_ms_360p": float(np.mean(ms_list)),
            "val_diff_trace_frac": float(np.mean(diff_tr_fracs)) if diff_tr_fracs else 0.0,
            "val_shad_skip_frac": float(np.mean(shad_sk_fracs)) if shad_sk_fracs else 0.0,
        }
        records.append(rec)
        print(
            f"  [{c['name']}] val_tm_mse={rec['val_mean_tm_mse']:.5f} | ssim={rec['val_mean_tm_ssim']:.4f} | "
            f"360p_ms={rec['val_mean_ms_360p']:.2f} | diff_traced={rec['val_diff_trace_frac']*100:.1f}% | "
            f"shad_skip={rec['val_shad_skip_frac']*100:.1f}%"
        )

    best = min(records, key=lambda r: r["val_mean_tm_mse"])
    payload = {
        "_meta": build_meta(
            exp_id="exp_018_nbsrf3_neural_first_tuning",
            seeds=list(VAL_SEEDS_EXP18),
            config={
                "resolution": [w, h],
                "ref_spp": 128,
                "n_frames": n_frames,
                "families": list(EXP15_FAMILIES),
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
