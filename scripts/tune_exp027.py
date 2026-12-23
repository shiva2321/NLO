"""Validation-only hyperparameter tuning for ZeroData_N2N_KPN (gi_mode=17) in exp_027.

Strictly uses VAL_SEEDS_EXP25 (32000..32020, 7 original families x 3 seeds = 21 scenes, >= 20).
Zero exposure to TEST_SEEDS_EXP25 (33000..33039), BotanicalAtrium, NordicFoundry, or CathedralVault.
Budget: 4 configurations logged to `results/exp_027_zerodata_kpn/tuning_log.json`.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP15_FAMILIES,
    TEST_SEEDS_EXP25,
    VAL_SEEDS_EXP25,
    AaaRenderConfig,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")


def tm_grad_l1(pred: np.ndarray, ref: np.ndarray) -> float:
    """Mean L1 difference of finite-difference luminance gradients on Reinhard-tonemapped HDR."""
    w = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float64)
    p = np.maximum(np.asarray(pred, dtype=np.float64), 0.0)
    r = np.maximum(np.asarray(ref, dtype=np.float64), 0.0)
    lp = np.sum(p / (1.0 + p) * w, axis=-1)
    lr = np.sum(r / (1.0 + r) * w, axis=-1)
    dx = np.abs((lp[:, 1:] - lp[:, :-1]) - (lr[:, 1:] - lr[:, :-1]))
    dy = np.abs((lp[1:, :] - lp[:-1, :]) - (lr[1:, :] - lr[:-1, :]))
    return 0.5 * (float(np.mean(dx)) + float(np.mean(dy)))


def summarize(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(len(arr))
    mean = float(np.mean(arr)) if n > 0 else 0.0
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * sd / math.sqrt(max(n, 1))) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": float(np.min(arr)) if n > 0 else 0.0,
        "max": float(np.max(arr)) if n > 0 else 0.0,
    }


def main() -> None:
    assert set(VAL_SEEDS_EXP25).isdisjoint(set(TEST_SEEDS_EXP25))
    assert len(VAL_SEEDS_EXP25) >= 20
    for f in EXP15_FAMILIES:
        assert f not in ("BotanicalAtrium", "NordicFoundry", "CathedralVault")

    out_dir = ROOT / "results" / "exp_027_zerodata_kpn"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError(f"Pre-register first: missing {out_dir / 'PREREG.md'}")

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    ref_bounces = 6

    # 4 pre-registered zero-data online KPN + N-BSRF 5.0 configurations
    candidates: List[Tuple[str, AaaRenderConfig]] = [
        ("cfg0_s4_r2048_lr016_e86", AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        )),
        ("cfg1_s4_r2048_lr012_e90", AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.012, ema_decay=0.90, profile_stages=False,
        )),
        ("cfg2_s3_r2048_lr016_e88", AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=3, train_rays=2048, lr=0.016, ema_decay=0.88, profile_stages=False,
        )),
        ("cfg3_s4_r1536_lr016_e92", AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=1536, lr=0.016, ema_decay=0.92, profile_stages=False,
        )),
    ]

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP25[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    for k in range(8):
        eng.render_frame(wp, wl, fov_deg=wf, seed=70 + k, **candidates[0][1].as_kwargs())

    per_cfg: Dict[str, Dict[str, List[float]]] = {
        name: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "grad_l1": [], "total_ms": []}
        for name, _ in candidates
    }
    t0 = time.perf_counter()

    for idx, seed in enumerate(VAL_SEEDS_EXP25):
        fam = EXP15_FAMILIES[idx % len(EXP15_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=ref_bounces,
            use_alias_table=True, seed=320000 + seed,
        )
        if fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)

        for off, (cname, cfg) in enumerate(candidates):
            eng.reset_cache(seed + 101 + off)
            eng.reset_temporal()
            frame_ms: List[float] = []
            last_hdr = None
            for fi, (cp, cl, cf) in enumerate(sweep):
                if fam in ANIM_FAMILIES:
                    eng.animate_scene(fi * 0.05)
                hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
                if fi >= 8:
                    frame_ms.append(float(st["total_ms"]))
                last_hdr = hdr
            per_cfg[cname]["tm_mse"].append(tm_mse(last_hdr, ref_hdr))
            per_cfg[cname]["hdr_mse"].append(hdr_mse(last_hdr, ref_hdr))
            per_cfg[cname]["tm_ssim"].append(tm_ssim(last_hdr, ref_hdr))
            per_cfg[cname]["grad_l1"].append(tm_grad_l1(last_hdr, ref_hdr))
            per_cfg[cname]["total_ms"].append(float(np.mean(frame_ms)))

        print(
            f"  [val {idx+1:2d}/{len(VAL_SEEDS_EXP25)} {fam:20s}] "
            + " | ".join(
                f"{cn[:4]}={per_cfg[cn]['tm_mse'][-1]:.5f}({per_cfg[cn]['total_ms'][-1]:.1f}ms)"
                for cn, _ in candidates
            ),
            flush=True,
        )

    del eng

    summary_rows: List[Dict[str, Any]] = []
    for cname, cfg in candidates:
        row = {
            "name": cname,
            "params": {
                "train_steps": cfg.train_steps,
                "train_rays": cfg.train_rays,
                "lr": cfg.lr,
                "ema_decay": cfg.ema_decay,
            },
            "tm_mse": summarize(per_cfg[cname]["tm_mse"]),
            "hdr_mse": summarize(per_cfg[cname]["hdr_mse"]),
            "tm_ssim": summarize(per_cfg[cname]["tm_ssim"]),
            "grad_l1": summarize(per_cfg[cname]["grad_l1"]),
            "total_ms": summarize(per_cfg[cname]["total_ms"]),
        }
        summary_rows.append(row)

    best_row = min(summary_rows, key=lambda r: r["tm_mse"]["mean"])
    under_budget = [r for r in summary_rows if r["total_ms"]["mean"] <= 27.0]
    best_fast = min(under_budget, key=lambda r: r["tm_mse"]["mean"]) if under_budget else min(
        summary_rows, key=lambda r: r["total_ms"]["mean"]
    )

    print("\n=== exp_027 Validation Summary (n=21, 7 original families, 1280x720) ===")
    for r in summary_rows:
        print(
            f"  {r['name']:24s}: tm_mse={r['tm_mse']['mean']:.5f} ssim={r['tm_ssim']['mean']:.4f} "
            f"grad_l1={r['grad_l1']['mean']:.5f} ms={r['total_ms']['mean']:.2f}"
        )
    print(f"Selected best_val_mse={best_row['name']} | best_fast={best_fast['name']}", flush=True)

    meta = build_meta(
        exp_id="exp_027_tune_val",
        seeds=list(VAL_SEEDS_EXP25),
        tuning_seeds=[],
        config={
            "resolution": f"{w}x{h}",
            "families": list(EXP15_FAMILIES),
            "n_configs": len(candidates),
            "ref_spp": ref_spp,
            "n_frames": n_frames,
            "offline_weights": False,
        },
        repo_root=ROOT,
    )
    payload = {
        "elapsed_s": time.perf_counter() - t0,
        "selected_best_mse": best_row["name"],
        "selected_best_fast": best_fast["name"],
        "configs": summary_rows,
    }
    write_results(out_dir / "tuning_log.json", payload, meta)
    print(f"Saved {out_dir / 'tuning_log.json'}", flush=True)


if __name__ == "__main__":
    main()
