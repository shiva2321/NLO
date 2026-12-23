"""Validation-only tuning for exp_028_nbsrf6_sh_cv (VAL_SEEDS_EXP25, n=21, legacy 7 families ONLY).

Zero unseen families (BotanicalAtrium, NordicFoundry, CathedralVault) and zero TEST_SEEDS_EXP25 touched.
Writes full log to results/exp_028_nbsrf6_sh_cv/tuning_log.json.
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
    VAL_SEEDS_EXP25,
    AaaRenderConfig,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)

VAL_FAMILIES = (
    "CrytekSponza",
    "BunnyTeapotGallery",
    "InstancedColonnade1M",
    "TexturedVilla",
    "SkinnedArena",
    "CyberHallPBR",
    "ObjMuseum",
)
ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")


def main() -> None:
    out_dir = ROOT / "results" / "exp_028_nbsrf6_sh_cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    n_frames = 16
    eng = nlo_rs.RustAaaGiEngine(0)

    # Pre-build validation scenes (7 legacy families x 3 seeds = 21 instances) with 256-spp val refs
    val_items: List[Dict[str, Any]] = []
    for idx, seed in enumerate(VAL_SEEDS_EXP25):
        fam = VAL_FAMILIES[idx % len(VAL_FAMILIES)]
        val_items.append({"fam": fam, "seed": int(seed)})

    # 8-config tuning budget (<= 12 pre-registered) covering train_steps, lr, ema_decay, loss_eps
    configs: List[Dict[str, Any]] = [
        {"name": "v6_s8_lr016_e86_eps04",  "train_steps": 8,  "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.04},
        {"name": "v6_s12_lr016_e86_eps04", "train_steps": 12, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.04},
        {"name": "v6_s16_lr016_e86_eps04", "train_steps": 16, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.04},
        {"name": "v6_s12_lr012_e88_eps04", "train_steps": 12, "train_rays": 2048, "lr": 0.012, "ema_decay": 0.88, "tau_unc": 0.04},
        {"name": "v6_s12_lr024_e84_eps04", "train_steps": 12, "train_rays": 2048, "lr": 0.024, "ema_decay": 0.84, "tau_unc": 0.04},
        {"name": "v6_s12_lr016_e82_eps04", "train_steps": 12, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.82, "tau_unc": 0.04},
        {"name": "v6_s12_lr016_e86_eps01", "train_steps": 12, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.01},
        {"name": "v6_s16_lr024_e84_eps01", "train_steps": 16, "train_rays": 2048, "lr": 0.024, "ema_decay": 0.84, "tau_unc": 0.01},
    ]

    # Accumulate per-config metrics cleanly by iterating over scenes once (cache val ref in RAM one scene at a time!)
    per_cfg: Dict[str, Dict[str, List[float]]] = {
        c["name"]: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "total_ms": [], "nrc_train_ms": [], "energy_ratio": []}
        for c in configs
    }

    t_start = time.time()
    for si, item in enumerate(val_items):
        fam = item["fam"]
        seed = item["seed"]
        anim = fam in ANIM_FAMILIES
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref, _ = eng.render_pure_mc(
            sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
            spp=256, max_bounces=6, use_alias_table=True, seed=290000 + seed,
        )
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref)), 1e-6)
        print(f"[val {si+1}/{len(val_items)}] {fam} (#{seed}) ref_mean={ref_mean:.4f}", flush=True)

        for c in configs:
            cfg = AaaRenderConfig(
                gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
                unc_mode=0, tau_unc=c["tau_unc"],
                train_steps=c["train_steps"], train_rays=c["train_rays"],
                lr=c["lr"], ema_decay=c["ema_decay"], profile_stages=True,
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

    summary_rows: List[Dict[str, Any]] = []
    print("\n=== VAL_SEEDS_EXP25 (n=21) TUNING SUMMARY ===", flush=True)
    for c in configs:
        name = c["name"]
        m = per_cfg[name]
        row = {
            "name": name,
            "config": c,
            "n_val": len(val_items),
            "tm_mse_mean": float(np.mean(m["tm_mse"])),
            "tm_mse_sd": float(np.std(m["tm_mse"], ddof=1)),
            "hdr_mse_mean": float(np.mean(m["hdr_mse"])),
            "tm_ssim_mean": float(np.mean(m["tm_ssim"])),
            "total_ms_mean": float(np.mean(m["total_ms"])),
            "nrc_train_ms_mean": float(np.mean(m["nrc_train_ms"])),
            "energy_ratio_mean": float(np.mean(m["energy_ratio"])),
            "per_seed_tm_mse": m["tm_mse"],
        }
        summary_rows.append(row)
        print(
            f"  {name:24s}: tm_mse={row['tm_mse_mean']:.5f} hdr={row['hdr_mse_mean']:.4f} "
            f"ssim={row['tm_ssim_mean']:.4f} e_ratio={row['energy_ratio_mean']:.3f} "
            f"tr={row['nrc_train_ms_mean']:.2f}ms tot={row['total_ms_mean']:.2f}ms",
            flush=True,
        )

    # Select best config meeting <= 28.0 ms speed budget (or lowest tm_mse overall if none <= 28.0 ms)
    within = [r for r in summary_rows if r["total_ms_mean"] <= 28.0]
    pool = within if within else summary_rows
    best = min(pool, key=lambda r: r["tm_mse_mean"])
    print(f"\nSELECTED (validation only): {best['name']} (tm_mse={best['tm_mse_mean']:.5f}, tot={best['total_ms_mean']:.2f}ms)", flush=True)

    payload = {
        "meta": build_meta("exp_028_nbsrf6_sh_cv_tune", list(VAL_SEEDS_EXP25), {"configs_tried": len(configs), "n_val": len(val_items)}),
        "elapsed_s": float(time.time() - t_start),
        "val_items": val_items,
        "configs": summary_rows,
        "selected": best["name"],
        "selected_config": best["config"],
    }
    (out_dir / "tuning_log.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / 'tuning_log.json'}", flush=True)


if __name__ == "__main__":
    main()
