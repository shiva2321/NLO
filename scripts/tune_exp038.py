"""Validation-only tuning for exp_038_lobe_split_nedo_spec (VAL_SEEDS_EXP25, n=21, legacy 7 families ONLY).

Zero unseen families and zero TEST_SEEDS_EXP25 touched.
Sweeps exactly 8 pre-registered configs alongside Phase1_Anchor (u9) at HighCov (tau_unc=1.0) @ 1280x720.
"""

from __future__ import annotations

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

EXP_ID = "exp_038_lobe_split_nedo_spec"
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
        {"name": "c0_full_lzd2_lzs2_te4_t4_lr3e2",  "lobe_mode": 0, "cap_d": 2, "cap_s": 2, "train_every": 4, "n_tiles": 4, "lr": 0.03, "eps": 0.05},
        {"name": "c1_full_lzd2_f8s0_te4_t4_lr3e2",  "lobe_mode": 0, "cap_d": 2, "cap_s": 0, "train_every": 4, "n_tiles": 4, "lr": 0.03, "eps": 0.05},
        {"name": "c2_h9d_f8s0_te4_t4_lr3e2",        "lobe_mode": 1, "cap_d": 2, "cap_s": 0, "train_every": 4, "n_tiles": 4, "lr": 0.03, "eps": 0.05},
        {"name": "c3_h9d_lzs2_te4_t4_lr3e2",        "lobe_mode": 1, "cap_d": 2, "cap_s": 2, "train_every": 4, "n_tiles": 4, "lr": 0.03, "eps": 0.05},
        {"name": "c4_h9d_f8s0_te2_t2_lr3e2",        "lobe_mode": 1, "cap_d": 2, "cap_s": 0, "train_every": 2, "n_tiles": 2, "lr": 0.03, "eps": 0.05},
        {"name": "c5_h9d_f8s0_te4_t8_lr3e2",        "lobe_mode": 1, "cap_d": 2, "cap_s": 0, "train_every": 4, "n_tiles": 8, "lr": 0.03, "eps": 0.05},
        {"name": "c6_h9d_f8s0_te4_t4_lr1e2",        "lobe_mode": 1, "cap_d": 2, "cap_s": 0, "train_every": 4, "n_tiles": 4, "lr": 0.01, "eps": 0.05},
        {"name": "c7_h9d_lzs2_te2_t2_lr3e2",        "lobe_mode": 1, "cap_d": 2, "cap_s": 2, "train_every": 2, "n_tiles": 2, "lr": 0.03, "eps": 0.05},
    ]

    eng = nlo_rs.RustAaaGiEngine(0)
    per_cfg: Dict[str, Dict[str, List[float]]] = {
        k: {
            "tm_mse": [], "hdr_mse": [], "tm_ssim": [], "grad_l1": [], "e_ratio": [],
            "solver_ms": [], "train_solver_ms": [], "infer_solver_ms": [], "gpu_only_ms": [], "total_ms": [],
        }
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
        m["infer_solver_ms"].append(float(np.mean(sv_ms)))
        m["gpu_only_ms"].append(float(np.mean(gp_ms)))
        m["total_ms"].append(float(np.mean(tot_ms)))

        # 8 exp_038 configs (u13, tau_unc=1.0)
        for c in configs:
            cfg = AaaRenderConfig(
                gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
                unc_mode=13, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
            )
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            eng.configure_nedo38(
                lobe_mode=c["lobe_mode"], cap_d=c["cap_d"], cap_s=c["cap_s"],
                train_every=c["train_every"], n_tiles=c["n_tiles"],
                lr=c["lr"], eps=c["eps"], seed=seed + 101,
            )
            sv_ms, tr_ms, in_ms, gp_ms, tot_ms = [], [], [], [], []
            for fi, (cp, cl, cf) in enumerate(sweep):
                if anim:
                    eng.animate_scene(fi * 0.05)
                out, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
                if fi >= 4:
                    sv = float(st["solver_ms"])
                    sv_ms.append(sv)
                    if st.get("nedo_did_train", False):
                        tr_ms.append(sv)
                    else:
                        in_ms.append(sv)
                    gp_ms.append(float(st["gpu_only_ms"]))
                    tot_ms.append(float(st["total_ms"]))
            m = per_cfg[c["name"]]
            m["tm_mse"].append(float(tm_mse(out, ref_hdr)))
            m["hdr_mse"].append(float(hdr_mse(out, ref_hdr)))
            m["tm_ssim"].append(float(tm_ssim(out, ref_hdr)))
            m["grad_l1"].append(float(tm_grad_l1(out, ref_hdr)))
            m["e_ratio"].append(float(np.mean(out)) / ref_mean)
            m["solver_ms"].append(float(np.mean(sv_ms)))
            if tr_ms:
                m["train_solver_ms"].append(float(np.mean(tr_ms)))
            if in_ms:
                m["infer_solver_ms"].append(float(np.mean(in_ms)))
            m["gpu_only_ms"].append(float(np.mean(gp_ms)))
            m["total_ms"].append(float(np.mean(tot_ms)))

    p1_mean_solver = float(np.mean(per_cfg["Phase1_Anchor_u9"]["solver_ms"]))
    p1_mean_ssim = float(np.mean(per_cfg["Phase1_Anchor_u9"]["tm_ssim"]))
    p1_row = {
        "name": "Phase1_Anchor_u9",
        **{k: float(np.mean(v)) if v else 0.0 for k, v in per_cfg["Phase1_Anchor_u9"].items()},
        "solver_ms_med": float(np.median(per_cfg["Phase1_Anchor_u9"]["solver_ms"])),
        "gpu_only_ms_med": float(np.median(per_cfg["Phase1_Anchor_u9"]["gpu_only_ms"])),
    }
    print("\n=== VAL_SEEDS_EXP25 (n=21) SUMMARY (speed gate uses MEAN solver_ms incl. ALL training spikes!) ===")
    print(
        f"Phase1_Anchor_u9              : tm={p1_row['tm_mse']:.6f} hdr={p1_row['hdr_mse']:.4f} "
        f"ssim={p1_row['tm_ssim']:.5f} grad={p1_row['grad_l1']:.5f} e={p1_row['e_ratio']:.3f} "
        f"sv_mean={p1_mean_solver:.3f}ms gpu_mean={p1_row['gpu_only_ms']:.2f}ms",
        flush=True,
    )

    rows: List[Dict[str, Any]] = []
    for c in configs:
        name = c["name"]
        m = per_cfg[name]
        s_mean = float(np.mean(m["solver_ms"]))
        s_med = float(np.median(m["solver_ms"]))
        ssim_mean = float(np.mean(m["tm_ssim"]))
        clears_spd = (s_mean - p1_mean_solver) <= 0.50
        clears_ssim = ssim_mean >= (p1_mean_ssim - 0.002)
        row = {
            "name": name,
            "params": c,
            **{k: float(np.mean(v)) if v else 0.0 for k, v in m.items()},
            "solver_ms_med": s_med,
            "gpu_only_ms_med": float(np.median(m["gpu_only_ms"])),
            "delta_solver_ms_mean": s_mean - p1_mean_solver,
            "clears_speed_gate": clears_spd,
            "clears_ssim_gate": clears_ssim,
        }
        rows.append(row)
        print(
            f"{name:30s}: tm={row['tm_mse']:.6f} hdr={row['hdr_mse']:.4f} ssim={row['tm_ssim']:.5f} "
            f"grad={row['grad_l1']:.5f} e={row['e_ratio']:.3f} sv_mean={s_mean:.3f}ms ({row['delta_solver_ms_mean']:+.3f}) "
            f"tr={row['train_solver_ms']:.2f} in={row['infer_solver_ms']:.2f} spd={clears_spd} ssim_ok={clears_ssim}",
            flush=True,
        )

    # Pre-registered selection rule (PREREG.md section 4)
    both_ok = [r for r in rows if r["clears_speed_gate"] and r["clears_ssim_gate"]]
    ssim_ok = [r for r in rows if r["clears_ssim_gate"]]
    if both_ok:
        selected = min(both_ok, key=lambda r: (r["tm_mse"], r["hdr_mse"]))
    elif ssim_ok:
        selected = min(ssim_ok, key=lambda r: (r["solver_ms"], r["tm_mse"]))
    else:
        selected = min(rows, key=lambda r: (r["solver_ms"], r["tm_mse"]))
    print(f"\nSELECTED: {selected['name']} ({selected['params']}) spd={selected['clears_speed_gate']} ssim_ok={selected['clears_ssim_gate']}", flush=True)

    meta = build_meta(
        exp_id=f"{EXP_ID}_tune",
        seeds=[int(s) for s in VAL_SEEDS_EXP25],
        config={"configs_tried": len(configs), "n_val": len(VAL_SEEDS_EXP25), "ref_spp": ref_spp, "res": [w, h]},
        command="python -u scripts/tune_exp038.py",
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
