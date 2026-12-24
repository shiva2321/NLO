"""Frozen test evaluation: exp_037_nedo_flux_solver (TEST_SEEDS_EXP25, n=40 @ 1280x720).

Single-factor swap of Stage 5 spatial filter inside unc_mode=9 to NeDO symmetric bounded-conductance
residual solver (unc_mode=10 Online, 11 FrozenInit, 12 Ablation_GeoEMA_Only).
Loads validation-selected NeDO hyperparameters directly from results/exp_037_nedo_flux_solver/tuning_log.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))
sys.path.insert(0, str(ROOT / "scripts"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP25_FAMILIES,
    TEST_SEEDS_EXP25,
    VAL_SEEDS_EXP25,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import (
    ANIM_FAMILIES,
    VISUAL_FAMILIES,
    build_2x2_panel,
    query_gpu_env,
    summarize,
    thermal_guard,
    tm_f2f_diff,
    tm_grad_l1,
)
from analyze_exp028_paired import paired_cluster_bootstrap

EXP_ID = "exp_037_nedo_flux_solver"
TIMING_KEYS = ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "solver_ms", "gpu_only_ms", "total_ms")


def run_sweep_ext(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep,
    cfg: AaaRenderConfig,
    measure_f2f: bool = False,
    dt_step: float = 0.05,
):
    anim = fam in ANIM_FAMILIES
    prev_hdr = None
    f2f_diffs: List[float] = []
    agg: Dict[str, List[float]] = {k: [] for k in TIMING_KEYS}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if anim:
            eng.animate_scene(fi * dt_step)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= 4:
            for k in TIMING_KEYS:
                agg[k].append(float(st.get(k, 0.0)))
            if measure_f2f and prev_hdr is not None:
                f2f_diffs.append(tm_f2f_diff(hdr, prev_hdr))
        prev_hdr = hdr
        last_hdr = hdr
    return last_hdr, {k: float(np.mean(v)) for k, v in agg.items()}, (float(np.mean(f2f_diffs)) if f2f_diffs else 0.0)


def main() -> None:
    out_dir = ROOT / "results" / EXP_ID
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")
    tune_path = out_dir / "tuning_log.json"
    if not tune_path.exists():
        raise FileNotFoundError("Missing tuning_log.json; run scripts/tune_exp037.py first")
    tune_data = json.loads(tune_path.read_text(encoding="utf-8"))
    nedo_p = tune_data["selected_params"]
    nedo_name = tune_data["selected"]

    w, h, n_frames, ref_spp, ref_bounces = 1280, 720, 16, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} n={len(TEST_SEEDS_EXP25)} selected={nedo_name} ({nedo_p})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    # Variants per PREREG.md section 3
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool, bool]] = {
        "H10_NeDO_Flux_Online":     (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=10, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, True),
        "H11_Null_NeDO_FrozenInit": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=11, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, True),
        "H12_Ablation_GeoEMA_Only": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=12, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, True),
        "H9_Phase1_Anchor":         (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=9,  tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, False),
        "T10_NeDO_Flux_Online":     (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=10, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, True),
        "T11_Null_NeDO_FrozenInit": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=11, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, True),
        "T9_Phase1_Anchor":         (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=9,  tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, False),
        "ReBLUR_Fixed_MIS":         (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1,  tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, False),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0,  tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True, False),
        "Null_BlindZero_NeDO":      (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=10, tau_unc=1.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False), False, True),
    }

    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]}
    clean2048_diag: List[Dict[str, Any]] = []
    saved_vis_fams = set()

    for idx, seed in enumerate(TEST_SEEDS_EXP25):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        thermal_guard()
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)

        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref_hdr, _ = eng.render_pure_mc(
            sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
            spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=330000 + seed,
        )
        ref_2k = None
        if idx < len(EXP25_FAMILIES):
            ref_2k, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=880000 + seed,
            )
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)

        vis_quads: Dict[str, Tuple[Image.Image, str]] = {}
        diag_2k: Dict[str, Any] = {"fam": fam, "seed": int(seed)} if ref_2k is not None else {}
        for mname, (cfg, do_f2f, is_nedo) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            if is_nedo:
                eng.configure_nedo(
                    node_mode=int(nedo_p["node_mode"]),
                    cap_mode=int(nedo_p["cap_mode"]),
                    n_tiles=int(nedo_p["n_tiles"]),
                    lr=float(nedo_p["lr"]),
                    eps=float(nedo_p["eps"]),
                    seed=seed + 101,
                )
            hdr, st, f2f = run_sweep_ext(eng, fam, seed, sweep, cfg, measure_f2f=do_f2f)
            tm_m, hd_m, ss_m, gr_m = tm_mse(hdr, ref_hdr), hdr_mse(hdr, ref_hdr), tm_ssim(hdr, ref_hdr), tm_grad_l1(hdr, ref_hdr)
            er = float(np.mean(hdr)) / ref_mean
            mx = float(np.max(hdr))
            records[mname].append({
                "seed": int(seed), "fam": fam,
                "tm_mse": float(tm_m), "hdr_mse": float(hd_m), "tm_ssim": float(ss_m),
                "grad_l1": float(gr_m), "e_ratio": er, "f2f": float(f2f), "max_hdr": mx,
                **st,
            })
            if ref_2k is not None and mname in ("H10_NeDO_Flux_Online", "H11_Null_NeDO_FrozenInit", "H12_Ablation_GeoEMA_Only", "H9_Phase1_Anchor", "T10_NeDO_Flux_Online", "T9_Phase1_Anchor", "ReBLUR_Fixed_MIS"):
                diag_2k[mname] = {
                    "tm_mse": float(tm_mse(hdr, ref_2k)),
                    "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)),
                    "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / max(float(np.mean(ref_2k)), 1e-6),
                }
            if fam in VISUAL_FAMILIES and fam not in saved_vis_fams and mname in ("H10_NeDO_Flux_Online", "H11_Null_NeDO_FrozenInit", "H9_Phase1_Anchor"):
                img = Image.fromarray(aces_tonemap(hdr))
                sub = f"tm={tm_m:.4f} h={hd_m:.3f} ssim={ss_m:.4f} e={er:.2f} sv={st['solver_ms']:.2f}ms"
                vis_quads[mname] = (img, sub)

        if ref_2k is not None:
            diag_2k["ref512_vs_2k"] = {
                "tm_mse": float(tm_mse(ref_hdr, ref_2k)),
                "hdr_mse": float(hdr_mse(ref_hdr, ref_2k)),
                "tm_ssim": float(tm_ssim(ref_hdr, ref_2k)),
            }
            clean2048_diag.append(diag_2k)

        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        for pname, spp in (("PureMC_1spp", 1), ("PureMC_EqualTime", 4)):
            mc_h, mc_ms = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=spp, max_bounces=ref_bounces, use_alias_table=True, seed=550000 + seed * 7 + spp,
            )
            records[pname].append({
                "seed": int(seed), "fam": fam,
                "tm_mse": float(tm_mse(mc_h, ref_hdr)),
                "hdr_mse": float(hdr_mse(mc_h, ref_hdr)),
                "tm_ssim": float(tm_ssim(mc_h, ref_hdr)),
                "grad_l1": float(tm_grad_l1(mc_h, ref_hdr)),
                "e_ratio": float(np.mean(mc_h)) / ref_mean,
                "max_hdr": float(np.max(mc_h)),
                "total_ms": float(mc_ms), "gpu_only_ms": float(mc_ms), "solver_ms": 0.0,
            })

        if fam in VISUAL_FAMILIES and fam not in saved_vis_fams and len(vis_quads) == 3:
            gt_src = ref_2k if ref_2k is not None else ref_hdr
            gt_lbl = "2048-spp MC Ref (Clean)" if ref_2k is not None else "512-spp MC Ref"
            build_2x2_panel(
                fam, seed,
                [
                    ("H9 Phase1 Anchor (u9, 1.0)", *vis_quads["H9_Phase1_Anchor"]),
                    ("H11 Null FrozenInit (u11, 1.0)", *vis_quads["H11_Null_NeDO_FrozenInit"]),
                    ("H10 NeDO Flux Online (u10, 1.0)", *vis_quads["H10_NeDO_Flux_Online"]),
                    (gt_lbl, Image.fromarray(aces_tonemap(gt_src)), f"mean={float(np.mean(gt_src)):.4f}"),
                ],
                renders_dir / f"{fam}_compare_2x2.png",
                exp_label=EXP_ID,
            )
            saved_vis_fams.add(fam)

        r10 = records["H10_NeDO_Flux_Online"][-1]
        r11 = records["H11_Null_NeDO_FrozenInit"][-1]
        r9 = records["H9_Phase1_Anchor"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:20s} (#{seed}) "
            f"H10={r10['tm_mse']:.5f}/{r10['tm_ssim']:.4f}(sv={r10['solver_ms']:.2f} gpu={r10['gpu_only_ms']:.1f}) "
            f"H11={r11['tm_mse']:.5f}/{r11['tm_ssim']:.4f}(sv={r11['solver_ms']:.2f}) "
            f"H9={r9['tm_mse']:.5f}/{r9['tm_ssim']:.4f}(sv={r9['solver_ms']:.2f})",
            flush=True,
        )

    # Dynamic 24-frame SkinnedArena stress test (matches exp_035c protocol exactly)
    dyn_seed, n_dyn, dt_dyn = 34004, 24, 0.12
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    dyn_sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_dyn, dx=0.22, dz=0.10)
    eng.animate_scene((n_dyn - 1) * dt_dyn)
    dyn_ref, _ = eng.render_pure_mc(dyn_sweep[-1][0], dyn_sweep[-1][1], fov_deg=dyn_sweep[-1][2], spp=512, max_bounces=ref_bounces, use_alias_table=True, seed=340999)
    eng.animate_scene(0.0)
    dyn_res: Dict[str, Any] = {}
    dyn_vis: Dict[str, Tuple[Image.Image, str]] = {}
    for off, mname in enumerate(("H10_NeDO_Flux_Online", "H11_Null_NeDO_FrozenInit", "H12_Ablation_GeoEMA_Only", "H9_Phase1_Anchor", "T10_NeDO_Flux_Online", "T9_Phase1_Anchor", "ReBLUR_Fixed_MIS")):
        cfg, _, is_nedo = cfgs[mname]
        eng.reset_cache(dyn_seed + 301 + off)
        eng.reset_temporal()
        if is_nedo:
            eng.configure_nedo(
                node_mode=int(nedo_p["node_mode"]),
                cap_mode=int(nedo_p["cap_mode"]),
                n_tiles=int(nedo_p["n_tiles"]),
                lr=float(nedo_p["lr"]),
                eps=float(nedo_p["eps"]),
                seed=dyn_seed + 301 + off,
            )
        dh, ds, df2f = run_sweep_ext(eng, "SkinnedArena", dyn_seed, dyn_sweep, cfg, measure_f2f=True, dt_step=dt_dyn)
        dtm, dhd, dss, dgr = tm_mse(dh, dyn_ref), hdr_mse(dh, dyn_ref), tm_ssim(dh, dyn_ref), tm_grad_l1(dh, dyn_ref)
        dyn_res[mname] = {
            "tm_mse": float(dtm), "hdr_mse": float(dhd), "tm_ssim": float(dss), "grad_l1": float(dgr),
            "f2f": float(df2f), "e_ratio": float(np.mean(dh)) / max(float(np.mean(dyn_ref)), 1e-6),
            "solver_ms": float(ds["solver_ms"]), "gpu_only_ms": float(ds["gpu_only_ms"]), "total_ms": float(ds["total_ms"]),
        }
        if mname in ("H10_NeDO_Flux_Online", "H11_Null_NeDO_FrozenInit", "H9_Phase1_Anchor"):
            dyn_vis[mname] = (Image.fromarray(aces_tonemap(dh)), f"tm={dtm:.5f} h={dhd:.3f} ssim={dss:.4f} sv={ds['solver_ms']:.2f}ms")
    build_2x2_panel(
        "SkinnedArena_DynamicFast", dyn_seed,
        [
            ("H9 Phase1 Anchor (u9, 1.0)", *dyn_vis["H9_Phase1_Anchor"]),
            ("H11 Null FrozenInit (u11, 1.0)", *dyn_vis["H11_Null_NeDO_FrozenInit"]),
            ("H10 NeDO Flux Online (u10, 1.0)", *dyn_vis["H10_NeDO_Flux_Online"]),
            ("512-spp MC Ref", Image.fromarray(aces_tonemap(dyn_ref)), "Dynamic Frame 23 Ref"),
        ],
        renders_dir / "SkinnedArena_DynamicFast_compare_2x2.png",
        exp_label=EXP_ID,
    )

    summary: Dict[str, Any] = {}
    for mname, rows in records.items():
        summary[mname] = {
            k: summarize([r[k] for r in rows if k in r])
            for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f", "max_hdr", "solver_ms", "gpu_only_ms", "total_ms")
            if any(k in r for r in rows)
        }
        summary[mname]["solver_ms_med"] = float(np.median([r.get("solver_ms", 0.0) for r in rows]))
        summary[mname]["gpu_only_ms_med"] = float(np.median([r.get("gpu_only_ms", 0.0) for r in rows]))
        summary[mname]["total_ms_med"] = float(np.median([r.get("total_ms", 0.0) for r in rows]))
        u3 = [r for r in rows if r["fam"] in ("BotanicalAtrium", "NordicFoundry", "CathedralVault")]
        if u3:
            summary[mname]["unseen3_tm_mse"] = float(np.mean([r["tm_mse"] for r in u3]))
            summary[mname]["unseen3_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in u3]))

    # Paired 10-family cluster bootstrap (B = 10,000)
    pairs = [
        ("H10_NeDO_Flux_Online", "H9_Phase1_Anchor", "H10 NeDO Online vs H9 Phase1 Anchor"),
        ("H10_NeDO_Flux_Online", "H11_Null_NeDO_FrozenInit", "H10 NeDO Online vs H11 FrozenInit"),
        ("H10_NeDO_Flux_Online", "H12_Ablation_GeoEMA_Only", "H10 NeDO Online vs H12 GeoEMA_Only"),
        ("H11_Null_NeDO_FrozenInit", "H9_Phase1_Anchor", "H11 FrozenInit vs H9 Phase1 Anchor"),
        ("T10_NeDO_Flux_Online", "T9_Phase1_Anchor", "T10 NeDO Online vs T9 Phase1 Anchor"),
        ("T10_NeDO_Flux_Online", "T11_Null_NeDO_FrozenInit", "T10 NeDO Online vs T11 FrozenInit"),
        ("H10_NeDO_Flux_Online", "ReBLUR_Fixed_MIS", "H10 NeDO Online vs ReBLUR m17"),
        ("H10_NeDO_Flux_Online", "NBSRF5_NoShadowHead_HWRT", "H10 NeDO Online vs NBSRF5 m10"),
        ("H10_NeDO_Flux_Online", "Null_BlindZero_NeDO", "H10 NeDO Online vs BlindZero"),
    ]
    paired: Dict[str, Any] = {}
    for a, b, lbl in pairs:
        if a in records and b in records:
            res = {"label": lbl}
            for met, lib in (("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("solver_ms", True), ("gpu_only_ms", True), ("total_ms", True)):
                res[met] = paired_cluster_bootstrap(records[a], records[b], met, lower_is_better=lib)
            paired[f"{a}_minus_{b}"] = res

    gpu_env_end = query_gpu_env()
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=[int(s) for s in TEST_SEEDS_EXP25],
        tuning_seeds=[int(s) for s in VAL_SEEDS_EXP25],
        config={"resolution": [w, h], "n_frames": n_frames, "ref_spp": ref_spp, "ref_bounces": ref_bounces, "selected_name": nedo_name, "selected_params": nedo_p},
        command="python -u scripts/run_exp037.py",
        repo_root=ROOT,
    )
    write_results(out_dir / "results.json", {
        "elapsed_s": float(time.perf_counter() - t_start),
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "summary": summary,
        "paired_analysis": paired,
        "dynamic_stress": dyn_res,
        "clean2048_diag": clean2048_diag,
        "records": records,
    }, meta)
    pa_meta = dict(meta)
    pa_meta["derived_from"] = "results.json"
    write_results(out_dir / "paired_analysis.json", paired, pa_meta)

    print(f"\n=== DONE {EXP_ID} in {time.perf_counter() - t_start:.1f}s ===", flush=True)
    for m, s in summary.items():
        print(
            f"{m:26s}: tm={s['tm_mse']['mean']:.5f} hdr={s['hdr_mse']['mean']:.4f} ssim={s['tm_ssim']['mean']:.4f} "
            f"grad={s['grad_l1']['mean']:.5f} e={s['e_ratio']['mean']:.3f} sv_med={s['solver_ms_med']:.3f}ms gpu_med={s['gpu_only_ms_med']:.2f}ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
