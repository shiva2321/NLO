"""Validation-only tuning for exp_029_nbsrf61_sh2_clean (VAL_SEEDS_EXP25, n=21, legacy 7 families ONLY)."""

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
from results_meta import build_meta, write_results
from nlo.game_gi import VAL_SEEDS_EXP25, AaaRenderConfig, camera_sweep_frames, hdr_mse, tm_mse, tm_ssim

VAL_FAMILIES = ("CrytekSponza", "BunnyTeapotGallery", "InstancedColonnade1M", "TexturedVilla", "SkinnedArena", "CyberHallPBR", "ObjMuseum")
ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")


def main() -> None:
    out_dir = ROOT / "results" / "exp_029_nbsrf61_sh2_clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h, n_frames = 1280, 720, 16
    eng = nlo_rs.RustAaaGiEngine(0)

    configs = [
        {"name": "v61_s6_lr014_e86_eps04",  "train_steps": 6,  "train_rays": 2048, "lr": 0.014, "ema_decay": 0.86, "tau_unc": 0.04},
        {"name": "v61_s8_lr012_e88_eps04",  "train_steps": 8,  "train_rays": 2048, "lr": 0.012, "ema_decay": 0.88, "tau_unc": 0.04},
        {"name": "v61_s8_lr016_e86_eps04",  "train_steps": 8,  "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.04},
        {"name": "v61_s12_lr012_e88_eps04", "train_steps": 12, "train_rays": 2048, "lr": 0.012, "ema_decay": 0.88, "tau_unc": 0.04},
        {"name": "v61_s12_lr010_e90_eps04", "train_steps": 12, "train_rays": 2048, "lr": 0.010, "ema_decay": 0.90, "tau_unc": 0.04},
    ]
    per_cfg = {c["name"]: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "total_ms": [], "nrc_train_ms": [], "energy_ratio": []} for c in configs}

    t0 = time.time()
    for si, seed in enumerate(VAL_SEEDS_EXP25):
        fam = VAL_FAMILIES[si % len(VAL_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=256, max_bounces=6, use_alias_table=True, seed=290000 + seed)
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref)), 1e-6)
        print(f"[val {si+1}/{len(VAL_SEEDS_EXP25)}] {fam} (#{seed})", flush=True)

        for c in configs:
            cfg = AaaRenderConfig(
                gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
                unc_mode=0, tau_unc=c["tau_unc"], train_steps=c["train_steps"],
                train_rays=c["train_rays"], lr=c["lr"], ema_decay=c["ema_decay"], profile_stages=True,
            )
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            for fi, (cp, cl, cf) in enumerate(sweep):
                if anim:
                    eng.animate_scene(fi * 0.05)
                out, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
            per_cfg[c["name"]]["tm_mse"].append(float(tm_mse(out, ref)))
            per_cfg[c["name"]]["hdr_mse"].append(float(hdr_mse(out, ref)))
            per_cfg[c["name"]]["tm_ssim"].append(float(tm_ssim(out, ref)))
            per_cfg[c["name"]]["total_ms"].append(float(st["total_ms"]))
            per_cfg[c["name"]]["nrc_train_ms"].append(float(st["nrc_train_ms"]))
            per_cfg[c["name"]]["energy_ratio"].append(float(np.mean(out)) / ref_mean)

    rows = []
    print("\n=== EXP_029 VAL_SEEDS_EXP25 (n=21) ===", flush=True)
    for c in configs:
        m = per_cfg[c["name"]]
        r = {
            "name": c["name"], "config": c, "n_val": len(VAL_SEEDS_EXP25),
            "tm_mse_mean": float(np.mean(m["tm_mse"])), "hdr_mse_mean": float(np.mean(m["hdr_mse"])),
            "tm_ssim_mean": float(np.mean(m["tm_ssim"])), "total_ms_mean": float(np.mean(m["total_ms"])),
            "nrc_train_ms_mean": float(np.mean(m["nrc_train_ms"])), "energy_ratio_mean": float(np.mean(m["energy_ratio"])),
        }
        rows.append(r)
        print(f"  {r['name']:24s}: tm={r['tm_mse_mean']:.5f} hdr={r['hdr_mse_mean']:.4f} ssim={r['tm_ssim_mean']:.4f} e={r['energy_ratio_mean']:.3f} tr={r['nrc_train_ms_mean']:.2f} tot={r['total_ms_mean']:.2f}ms", flush=True)

    within = [r for r in rows if r["total_ms_mean"] <= 28.0]
    best = min(within if within else rows, key=lambda r: r["tm_mse_mean"])
    print(f"\nSELECTED: {best['name']}", flush=True)
    meta = build_meta("exp_029_nbsrf61_sh2_clean_tune", list(VAL_SEEDS_EXP25), {"configs_tried": len(configs)}, repo_root=ROOT)
    write_results(out_dir / "tuning_log.json", {"elapsed_s": float(time.time() - t0), "configs": rows, "selected": best["name"], "selected_config": best["config"]}, meta)


if __name__ == "__main__":
    main()
