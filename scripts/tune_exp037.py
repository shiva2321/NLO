"""Validation-only tuning for exp_037_nedo_flux_solver (VAL_SEEDS_EXP25, n=21, legacy 7 families ONLY).

Zero unseen families (BotanicalAtrium, NordicFoundry, CathedralVault) and zero TEST_SEEDS_EXP25 touched.
Sweeps exactly 8 pre-registered configs alongside Phase1_Anchor (u9) at HighCov (tau_unc=1.0) @ 1280x720.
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
sys.path.insert(0, str(ROOT / "scripts"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    VAL_SEEDS_EXP25,
    AaaRenderConfig,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import ANIM_FAMILIES, query_gpu_env, tm_grad_l1

EXP_ID = "exp_037_nedo_flux_solver"
VAL_FAMILIES = (
    "CrytekSponza",
    "BunnyTeapotGallery",
    "InstancedColonnade1M",
    "TexturedVilla",
    "SkinnedArena",
    "CyberHallPBR",
    "ObjMuseum",
)


def main() -> None:
    out_dir = ROOT / "results" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h, n_frames, ref_spp = 1280, 720, 16, 256
    t_start = time.perf_counter()
    print(f"Starting {EXP_ID} tuning on VAL_SEEDS_EXP25 (n={len(VAL_SEEDS_EXP25)} @ {w}x{h})", flush=True)
    print(f"GPU start: {query_gpu_env()}", flush=True)

    configs: List[Dict[str, Any]] = [
        {"name": "cfg0_f8_sh16_t4_lr1e2_e05", "node_mode": 1, "cap_mode": 0, "n_tiles": 4, "lr": 0.010, "eps": 0.05},
        {"name": "cfg1_sn_sh16_t4_lr1e2_e05", "node_mode": 1, "cap_mode": 1, "n_tiles": 4, "lr": 0.010, "eps": 0.05},
        {"name": "cfg2_f8_pi16_t4_lr1e2_e05", "node_mode": 0, "cap_mode": 0, "n_tiles": 4, "lr": 0.010, "eps": 0.05},
        {"name": "cfg3_sn_pi16_t4_lr1e2_e05", "node_mode": 0, "cap_mode": 1, "n_tiles": 4, "lr": 0.010, "eps": 0.05},
        {"name": "cfg4_sn_sh8_t4_lr1e2_e05",  "node_mode": 2, "cap_mode": 1, "n_tiles": 4, "lr": 0.010, "eps": 0.05},
        {"name": "cfg5_f8_sh8_t4_lr3e2_e05",  "node_mode": 2, "cap_mode": 0, "n_tiles": 4, "lr": 0.030, "eps": 0.05},
        {"name": "cfg6_sn_sh16_t8_lr3e3_e10", "node_mode": 1, "cap_mode": 1, "n_tiles": 8, "lr": 0.003, "eps": 0.10},
        {"name": "cfg7_sn_sh16_t8_lr3e2_e05", "node_mode": 1, "cap_mode": 1, "n_tiles": 8, "lr": 0.030, "eps": 0.05},
    ]

    eng = nlo_rs.RustAaaGiEngine(0)
    per_cfg: Dict[str, Dict[str, List[float]]] = {
        k: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "grad_l1": [], "e_ratio": [], "solver_ms": [], "gpu_only_ms": [], "total_ms": []}
        for k in ["Phase1_Anchor_u9"] + [c["name"] for c in configs]
    }

    for idx, seed in enumerate(VAL_SEEDS_EXP25):
        fam = VAL_FAMILIES[idx % len(VAL_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref_hdr, _ = eng.render_pure_mc(
            sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
            spp=ref_spp, max_bounces=6, use_alias_table=True, seed=390000 + seed,
        )
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)
        print(f"[val {idx+1}/{len(VAL_SEEDS_EXP25)}] {fam} (#{seed}) ref_mean={ref_mean:.4f}", flush=True)

        # Phase 1 Anchor (u9, tau_unc=1.0)
        cfg_p1 = AaaRenderConfig(
            gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
            unc_mode=9, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        )
        eng.reset_cache(seed + 101)
        eng.reset_temporal()
        sv_ms, gp_ms, tot_ms = [], [], []
        for fi, (cp, cl, cf) in enumerate(sweep):
            if anim:
                eng.animate_scene(fi * 0.05)
            out, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg_p1.as_kwargs())
            if fi >= 4:
                sv_ms.append(float(st["solver_ms"]))
                gp_ms.append(float(st["gpu_only_ms"]))
                tot_ms.append(float(st["total_ms"]))
        m = per_cfg["Phase1_Anchor_u9"]
        m["tm_mse"].append(float(tm_mse(out, ref_hdr)))
        m["hdr_mse"].append(float(hdr_mse(out, ref_hdr)))
        m["tm_ssim"].append(float(tm_ssim(out, ref_hdr)))
        m["grad_l1"].append(float(tm_grad_l1(out, ref_hdr)))
        m["e_ratio"].append(float(np.mean(out)) / ref_mean)
        m["solver_ms"].append(float(np.mean(sv_ms)))
        m["gpu_only_ms"].append(float(np.mean(gp_ms)))
        m["total_ms"].append(float(np.mean(tot_ms)))

        # 8 NeDO configs (u10, tau_unc=1.0)
        for c in configs:
            cfg = AaaRenderConfig(
                gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
                unc_mode=10, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
            )
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            eng.configure_nedo(
                node_mode=c["node_mode"], cap_mode=c["cap_mode"], n_tiles=c["n_tiles"],
                lr=c["lr"], eps=c["eps"], seed=seed + 101,
            )
            sv_ms, gp_ms, tot_ms = [], [], []
            for fi, (cp, cl, cf) in enumerate(sweep):
                if anim:
                    eng.animate_scene(fi * 0.05)
                out, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
                if fi >= 4:
                    sv_ms.append(float(st["solver_ms"]))
                    gp_ms.append(float(st["gpu_only_ms"]))
                    tot_ms.append(float(st["total_ms"]))
            m = per_cfg[c["name"]]
            m["tm_mse"].append(float(tm_mse(out, ref_hdr)))
            m["hdr_mse"].append(float(hdr_mse(out, ref_hdr)))
            m["tm_ssim"].append(float(tm_ssim(out, ref_hdr)))
            m["grad_l1"].append(float(tm_grad_l1(out, ref_hdr)))
            m["e_ratio"].append(float(np.mean(out)) / ref_mean)
            m["solver_ms"].append(float(np.mean(sv_ms)))
            m["gpu_only_ms"].append(float(np.mean(gp_ms)))
            m["total_ms"].append(float(np.mean(tot_ms)))

    p1_med_solver = float(np.median(per_cfg["Phase1_Anchor_u9"]["solver_ms"]))
    p1_row = {
        "name": "Phase1_Anchor_u9",
        **{k: float(np.mean(v)) for k, v in per_cfg["Phase1_Anchor_u9"].items()},
        "solver_ms_med": p1_med_solver,
        "gpu_only_ms_med": float(np.median(per_cfg["Phase1_Anchor_u9"]["gpu_only_ms"])),
    }
    print(f"\n=== VAL_SEEDS_EXP25 (n=21) SUMMARY ===")
    print(f"Phase1_Anchor_u9: tm={p1_row['tm_mse']:.6f} hdr={p1_row['hdr_mse']:.4f} ssim={p1_row['tm_ssim']:.5f} grad={p1_row['grad_l1']:.5f} e={p1_row['e_ratio']:.3f} solver_med={p1_med_solver:.3f}ms gpu_med={p1_row['gpu_only_ms_med']:.2f}ms", flush=True)

    rows: List[Dict[str, Any]] = []
    for c in configs:
        name = c["name"]
        m = per_cfg[name]
        s_med = float(np.median(m["solver_ms"]))
        row = {
            "name": name,
            "params": c,
            **{k: float(np.mean(v)) for k, v in m.items()},
            "solver_ms_med": s_med,
            "gpu_only_ms_med": float(np.median(m["gpu_only_ms"])),
            "delta_solver_ms": s_med - p1_med_solver,
            "clears_speed_gate": (s_med - p1_med_solver) <= 0.5,
        }
        rows.append(row)
        print(
            f"{name:28s}: tm={row['tm_mse']:.6f} hdr={row['hdr_mse']:.4f} ssim={row['tm_ssim']:.5f} "
            f"grad={row['grad_l1']:.5f} e={row['e_ratio']:.3f} solver_med={s_med:.3f}ms ({row['delta_solver_ms']:+.3f}) "
            f"gpu_med={row['gpu_only_ms_med']:.2f}ms gate={row['clears_speed_gate']}",
            flush=True,
        )

    # Pre-registered selection: fastest/best clearing solver_ms <= Phase1 + 0.5 ms with lowest val tm_mse
    eligible = [r for r in rows if r["clears_speed_gate"]]
    if eligible:
        selected = min(eligible, key=lambda r: (r["tm_mse"], r["solver_ms_med"]))
    else:
        selected = min(rows, key=lambda r: (r["solver_ms_med"], r["tm_mse"]))
    print(f"\nSELECTED: {selected['name']} ({selected['params']}) clears_speed_gate={selected['clears_speed_gate']}", flush=True)

    meta = build_meta(
        exp_id=f"{EXP_ID}_tune",
        seeds=[int(s) for s in VAL_SEEDS_EXP25],
        config={"configs_tried": len(configs), "n_val": len(VAL_SEEDS_EXP25), "ref_spp": ref_spp, "res": [w, h]},
        command="python -u scripts/tune_exp037.py",
        repo_root=ROOT,
    )
    write_results(out_dir / "tuning_log.json", {
        "elapsed_s": float(time.perf_counter() - t_start),
        "phase1_anchor": p1_row,
        "configs": rows,
        "selected": selected["name"],
        "selected_params": selected["params"],
        "gpu_env_end": query_gpu_env(),
    }, meta)


if __name__ == "__main__":
    main()
