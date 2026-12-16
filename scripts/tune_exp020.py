"""Validation-only hyperparameter tuning for exp_020_nbsrf4_self_reliant (VAL_SEEDS_EXP20 = 22000..22020).

Evaluates <= 6 pre-registered configurations of N-BSRF 4.0 Self-Reliant (gi_mode = 8) on disjoint validation
seeds (3 per family x 7 families = 21) at 640x360 against 128-spp unbiased Pure MC references and writes
results/exp_020_nbsrf4_self_reliant/tuning_log.json.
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
    VAL_SEEDS_EXP20,
    AaaRenderConfig,
    camera_sweep_frames,
    tm_mse,
    tm_ssim,
)

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")


def main() -> None:
    out_dir = ROOT / "results" / "exp_020_nbsrf4_self_reliant"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md; pre-registration must precede validation tuning.")

    # Pre-registered tuning budget: 6 candidate configurations on validation split only
    candidates: List[Dict[str, Any]] = [
        {"name": "v4_s1_r2048_lr20_e85_t24", "train_steps": 1, "train_rays": 2048, "lr": 0.020, "ema_decay": 0.85, "tau_unc": 0.24},
        {"name": "v4_s1_r2048_lr22_e85_t28", "train_steps": 1, "train_rays": 2048, "lr": 0.022, "ema_decay": 0.85, "tau_unc": 0.28},
        {"name": "v4_s2_r1536_lr18_e86_t22", "train_steps": 2, "train_rays": 1536, "lr": 0.018, "ema_decay": 0.86, "tau_unc": 0.22},
        {"name": "v4_s2_r1536_lr18_e86_t28", "train_steps": 2, "train_rays": 1536, "lr": 0.018, "ema_decay": 0.86, "tau_unc": 0.28},
        {"name": "v4_s2_r2048_lr16_e86_t22", "train_steps": 2, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.22},
        {"name": "v4_s3_r2048_lr16_e86_t24", "train_steps": 3, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.24},
    ]

    eng = nlo_rs.RustAaaGiEngine(0)
    w, h = 640, 360
    n_frames = 16

    val_items = []
    for idx, seed in enumerate(VAL_SEEDS_EXP20):
        fam = EXP15_FAMILIES[idx % len(EXP15_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)
        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=128, max_bounces=8, seed=220000 + seed)
        val_items.append((fam, int(seed), sweep, ref_hdr))

    print(f"Prepared {len(val_items)} disjoint EXP20 validation scenes ({w}x{h}, 128-spp refs).", flush=True)

    # Warmup
    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP20[0], width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    wcfg = AaaRenderConfig(gi_mode=8, use_hwrt=True, use_shadow_head=True, tau_unc=0.22, profile_stages=False)
    for k in range(8):
        eng.render_frame(p0, l0, fov_deg=f0, seed=10 + k, **wcfg.as_kwargs())

    records: List[Dict[str, Any]] = []
    t_all = time.perf_counter()
    for c in candidates:
        mses: List[float] = []
        ssims: List[float] = []
        ms_list: List[float] = []
        diff_sk_fracs: List[float] = []
        spec_sk_fracs: List[float] = []
        shad_sk_fracs: List[float] = []
        cfg = AaaRenderConfig(
            gi_mode=8,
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
            tau_unc=float(c["tau_unc"]),
            unc_mode=0,
            use_hwrt=True,
            use_shadow_head=True,
            profile_stages=False,
        )
        for fam, seed, sweep, ref_hdr in val_items:
            eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
            last_hdr = None
            last_st = None
            fms = []
            for fi, (cp, cl, cf) in enumerate(sweep):
                if fam in ANIM_FAMILIES:
                    eng.animate_scene(fi * 0.05)
                hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
                if fi >= 8:
                    fms.append(float(st["total_ms"]))
                last_hdr = hdr
                last_st = st
            mses.append(tm_mse(last_hdr, ref_hdr))
            ssims.append(tm_ssim(last_hdr, ref_hdr))
            ms_list.append(float(np.mean(fms)))
            d_sk = int(last_st["diffuse_rays_skipped"])
            d_tr = int(last_st["diffuse_rays_traced"])
            s_sk = int(last_st["glossy_rays_skipped"])
            s_tr = int(last_st["glossy_rays_traced"])
            sh_sk = int(last_st["shad_rays_skipped"])
            sh_tr = int(last_st["shad_rays_traced"])
            if d_sk + d_tr > 0:
                diff_sk_fracs.append(d_sk / (d_sk + d_tr))
            if s_sk + s_tr > 0:
                spec_sk_fracs.append(s_sk / (s_sk + s_tr))
            if sh_sk + sh_tr > 0:
                shad_sk_fracs.append(sh_sk / (sh_sk + sh_tr))

        rec = {
            "name": c["name"],
            "config": c,
            "mean_tm_mse": float(np.mean(mses)),
            "mean_tm_ssim": float(np.mean(ssims)),
            "mean_total_ms": float(np.mean(ms_list)),
            "mean_diff_skip_frac": float(np.mean(diff_sk_fracs)) if diff_sk_fracs else 0.0,
            "mean_spec_skip_frac": float(np.mean(spec_sk_fracs)) if spec_sk_fracs else 0.0,
            "mean_shad_skip_frac": float(np.mean(shad_sk_fracs)) if shad_sk_fracs else 0.0,
        }
        records.append(rec)
        print(
            f"  [VAL {c['name']}] tmMSE={rec['mean_tm_mse']:.5f} SSIM={rec['mean_tm_ssim']:.4f} "
            f"ms={rec['mean_total_ms']:.2f} diff_skip={100*rec['mean_diff_skip_frac']:.1f}% "
            f"spec_skip={100*rec['mean_spec_skip_frac']:.1f}% shad_skip={100*rec['mean_shad_skip_frac']:.1f}%",
            flush=True,
        )

    del eng

    # Select best balanced candidate meeting PREREG targets (bounce skips >= 75%, fastest clean tmMSE)
    eligible = [
        r for r in records
        if r["mean_diff_skip_frac"] >= 0.75 and r["mean_spec_skip_frac"] >= 0.72
    ]
    pool = eligible if eligible else records
    # Balance tm_mse + frame latency cleanly
    best = min(pool, key=lambda r: r["mean_tm_mse"] + 0.00010 * r["mean_total_ms"])
    meta = build_meta(
        exp_id="exp_020_nbsrf4_self_reliant_val",
        seeds=list(VAL_SEEDS_EXP20),
        config={"resolution": [w, h], "n_candidates": len(candidates)},
        command="python scripts/tune_exp020.py",
        repo_root=ROOT,
    )
    payload = {
        "_meta": meta,
        "val_seeds": VAL_SEEDS_EXP20,
        "n_configs_tried": len(candidates),
        "candidates": records,
        "selected": best,
        "elapsed_s": float(time.perf_counter() - t_all),
    }
    (out_dir / "tuning_log.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Selected on validation: {best['name']} -> tmMSE={best['mean_tm_mse']:.5f} ms={best['mean_total_ms']:.2f}", flush=True)


if __name__ == "__main__":
    main()
