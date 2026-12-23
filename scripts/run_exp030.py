"""Frozen held-out evaluation for exp_030_clean_baseline_ablation (TEST_SEEDS_EXP25, n=40 @ 1280x720).

Zero offline weights, zero synthetic training datasets, zero RGB hallucination, zero new tuning.
Isolates:
  1. Bug-fixed ReBLUR_Fixed_MIS (m17, unc=1, now WITH do_spec_mis/sp_iters matching m10/m11/m18).
  2. ec_mode ablation: NBSRF61_SH2_OldReBLUR (m18, unc=4, ec_mode=0) vs NBSRF61_SH2_EC (m18, unc=0, ec_mode=1).
  3. SH2-CV raw pre-denoiser reproducibility: NBSRF61_SH2_RawCV vs NBSRF61_SH0_RawCV vs NBSRF5_RawCV.
plus 24-frame fast-motion SkinnedArena dynamic stress test and 10-family cluster bootstrap.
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
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import ANIM_FAMILIES, VISUAL_FAMILIES, build_2x2_panel, query_gpu_env, run_sweep, summarize, thermal_guard, tm_grad_l1
from analyze_exp028_paired import paired_cluster_bootstrap

EXP_ID = "exp_030_clean_baseline_ablation"


def main() -> None:
    out_dir = ROOT / "results" / EXP_ID
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    # Frozen exp_029 selected hyperparameters (NO new tuning on test)
    tune_path = ROOT / "results" / "exp_029_nbsrf61_sh2_clean" / "tuning_log.json"
    tdata = json.loads(tune_path.read_text(encoding="utf-8"))
    tuned_name = tdata["selected"]
    tp = tdata["selected_config"]
    ts, tr, lr, ema, tau = int(tp["train_steps"]), int(tp["train_rays"]), float(tp["lr"]), float(tp["ema_decay"]), float(tp["tau_unc"])

    w, h, n_frames, ref_spp, ref_bounces = 1280, 720, 16, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} n={len(TEST_SEEDS_EXP25)}, frozen_v6={tuned_name} ({tp})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        "NBSRF61_SH2_EC": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True), True),
        "NBSRF61_SH2_OldReBLUR": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=4, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True), True),
        "NBSRF61_SH0_EC": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True), True),
        "NBSRF61_SH2_RawCV": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, use_svgf=False, unc_mode=5, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "NBSRF61_SH0_RawCV": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, use_svgf=False, unc_mode=7, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "Null_Untrained_V6": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=6, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "Null_BlindZero_V6": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=tau, blind_zero=True, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "ReBLUR_Fixed_MIS": (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF5_RawCV": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, use_svgf=False, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False), False),
        "MullerNRC_SVGF_HWRT": (AaaRenderConfig(gi_mode=11, use_hwrt=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
    }

    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]}
    saved_vis_fams = set()
    ec_diag_fams = {"CrytekSponza", "NordicFoundry"}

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
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)

        vis_quads: Dict[str, Tuple[Image.Image, str]] = {}
        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep(eng, fam, seed, sweep, cfg, measure_f2f=do_f2f)
            tm_m, hd_m, ss_m, gr_m = tm_mse(hdr, ref_hdr), hdr_mse(hdr, ref_hdr), tm_ssim(hdr, ref_hdr), tm_grad_l1(hdr, ref_hdr)
            e_ratio = float(np.mean(hdr)) / ref_mean
            records[mname].append({
                "fam": fam, "seed": int(seed),
                "tm_mse": tm_m, "hdr_mse": hd_m, "tm_ssim": ss_m, "grad_l1": gr_m,
                "energy_ratio": e_ratio, "mean_lum": float(np.mean(hdr)), "max_hdr": float(np.max(hdr)), "ref_mean": ref_mean,
                "f2f": f2f,
                "total_ms": float(st["steady_total_ms"]),
                "nrc_train_ms": float(st["steady_nrc_train_ms"]),
                "nrc_eval_ms": float(st["steady_nrc_eval_ms"]),
                "svgf_ms": float(st["steady_svgf_ms"]),
            })
            if fam in VISUAL_FAMILIES and fam not in saved_vis_fams and mname in ("NBSRF61_SH2_OldReBLUR", "NBSRF61_SH2_EC", "ReBLUR_Fixed_MIS", "NBSRF5_NoShadowHead_HWRT"):
                vis_quads[mname] = (Image.fromarray(aces_tonemap(hdr)), f"tm={tm_m:.5f} SSIM={ss_m:.4f} e={e_ratio:.2f} {st['steady_total_ms']:.1f}ms")

        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        for pname, spp_n in (("PureMC_1spp", 1), ("PureMC_EqualTime", 4)):
            mc_hdr, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=spp_n, max_bounces=ref_bounces, use_alias_table=True, seed=550000 + seed + spp_n,
            )
            records[pname].append({
                "fam": fam, "seed": int(seed),
                "tm_mse": tm_mse(mc_hdr, ref_hdr), "hdr_mse": hdr_mse(mc_hdr, ref_hdr),
                "tm_ssim": tm_ssim(mc_hdr, ref_hdr), "grad_l1": tm_grad_l1(mc_hdr, ref_hdr),
                "energy_ratio": float(np.mean(mc_hdr)) / ref_mean, "mean_lum": float(np.mean(mc_hdr)), "max_hdr": float(np.max(mc_hdr)), "ref_mean": ref_mean,
                "f2f": 0.0, "total_ms": 0.0, "nrc_train_ms": 0.0, "nrc_eval_ms": 0.0, "svgf_ms": 0.0,
            })
        if anim:
            eng.animate_scene(0.0)

        if fam in VISUAL_FAMILIES and fam not in saved_vis_fams:
            saved_vis_fams.add(fam)
            build_2x2_panel(
                fam, seed,
                [
                    ("N-BSRF 5.0 (m10)", *vis_quads["NBSRF5_NoShadowHead_HWRT"]),
                    ("ReBLUR_Fixed MIS (m17)", *vis_quads["ReBLUR_Fixed_MIS"]),
                    ("N-BSRF 6.1 OldReBLUR (m18 ec=0)", *vis_quads["NBSRF61_SH2_OldReBLUR"]),
                    (f"{ref_spp}-spp MC Ref", Image.fromarray(aces_tonemap(ref_hdr)), f"mean={ref_mean:.4f}"),
                ],
                renders_dir / f"{fam}_compare_2x2.png",
                exp_label=EXP_ID,
            )
            if fam in ec_diag_fams:
                build_2x2_panel(
                    f"{fam}_EC_Ablation", seed,
                    [
                        ("N-BSRF 6.1 EC (m18 ec=1)", *vis_quads["NBSRF61_SH2_EC"]),
                        ("N-BSRF 6.1 OldReBLUR (m18 ec=0)", *vis_quads["NBSRF61_SH2_OldReBLUR"]),
                        ("ReBLUR_Fixed MIS (m17)", *vis_quads["ReBLUR_Fixed_MIS"]),
                        (f"{ref_spp}-spp MC Ref", Image.fromarray(aces_tonemap(ref_hdr)), f"mean={ref_mean:.4f}"),
                    ],
                    renders_dir / f"{fam}_ec_ablation_2x2.png",
                    exp_label=EXP_ID,
                )

        oldr = records["NBSRF61_SH2_OldReBLUR"][-1]
        ecr = records["NBSRF61_SH2_EC"][-1]
        m17r = records["ReBLUR_Fixed_MIS"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:20s} #{seed}: "
            f"ec0={oldr['tm_mse']:.5f}(s={oldr['tm_ssim']:.4f},{oldr['total_ms']:.1f}ms) "
            f"ec1={ecr['tm_mse']:.5f}(s={ecr['tm_ssim']:.4f}) "
            f"m17={m17r['tm_mse']:.5f}(s={m17r['tm_ssim']:.4f},{m17r['total_ms']:.1f}ms)",
            flush=True,
        )

    # Dynamic 24-frame SkinnedArena stress test
    dyn_seed, n_dyn, dt_dyn = 34004, 24, 0.12
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    pos, look, fov = eng.default_camera()
    sweep_d = camera_sweep_frames(pos, look, fov, n_frames=n_dyn, dx=0.22, dz=0.10)
    eng.animate_scene((n_dyn - 1) * dt_dyn)
    ref_d, _ = eng.render_pure_mc(sweep_d[-1][0], sweep_d[-1][1], fov_deg=sweep_d[-1][2], spp=512, max_bounces=6, use_alias_table=True, seed=340999)
    eng.animate_scene(0.0)
    dyn_res: Dict[str, Any] = {}
    dyn_vis: Dict[str, Tuple[Image.Image, str]] = {"Ref": (Image.fromarray(aces_tonemap(ref_d)), "Dynamic Frame 23 Ref")}
    for off, mname in enumerate(("NBSRF61_SH2_OldReBLUR", "NBSRF61_SH2_EC", "ReBLUR_Fixed_MIS", "NBSRF5_NoShadowHead_HWRT", "MullerNRC_SVGF_HWRT")):
        eng.reset_cache(dyn_seed + 301 + off)
        eng.reset_temporal()
        hd, sd, f2fd = run_sweep(eng, "SkinnedArena", dyn_seed, sweep_d, cfgs[mname][0], measure_f2f=True, dt_step=dt_dyn)
        dyn_res[mname] = {
            "tm_mse": tm_mse(hd, ref_d), "hdr_mse": hdr_mse(hd, ref_d), "tm_ssim": tm_ssim(hd, ref_d),
            "grad_l1": tm_grad_l1(hd, ref_d), "f2f": f2fd, "total_ms": float(sd["steady_total_ms"]),
        }
        dyn_vis[mname] = (Image.fromarray(aces_tonemap(hd)), f"tm={dyn_res[mname]['tm_mse']:.5f} SSIM={dyn_res[mname]['tm_ssim']:.4f} {dyn_res[mname]['total_ms']:.1f}ms")
    build_2x2_panel(
        "SkinnedArena_DynamicFast", dyn_seed,
        [
            ("N-BSRF 6.1 EC (m18 ec=1)", *dyn_vis["NBSRF61_SH2_EC"]),
            ("N-BSRF 6.1 OldReBLUR (m18 ec=0)", *dyn_vis["NBSRF61_SH2_OldReBLUR"]),
            ("ReBLUR_Fixed MIS (m17)", *dyn_vis["ReBLUR_Fixed_MIS"]),
            ("512-spp MC Ref", *dyn_vis["Ref"]),
        ],
        renders_dir / "SkinnedArena_dynamic_compare_2x2.png",
        exp_label=EXP_ID,
    )

    unseen3 = {"BotanicalAtrium", "NordicFoundry", "CathedralVault"}
    summary: Dict[str, Any] = {}
    print(f"\n=== EXP_030 HELD-OUT SUMMARY (n=40 @ 1280x720) ===", flush=True)
    for mname, rows in records.items():
        s = {k: summarize([r[k] for r in rows]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "energy_ratio", "max_hdr", "f2f", "total_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")}
        s["unseen3_tm_mse"] = float(np.mean([r["tm_mse"] for r in rows if r["fam"] in unseen3]))
        s["unseen3_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in rows if r["fam"] in unseen3]))
        s["cathedral_tm_mse"] = float(np.mean([r["tm_mse"] for r in rows if r["fam"] == "CathedralVault"]))
        s["sponza_energy_ratio"] = float(np.mean([r["energy_ratio"] for r in rows if r["fam"] == "CrytekSponza"]))
        summary[mname] = s
        print(
            f"  {mname:26s}: tm={s['tm_mse']['mean']:.5f}±{s['tm_mse']['ci95']:.5f} "
            f"hdr={s['hdr_mse']['mean']:.4f} mx={s['max_hdr']['mean']:.1f} ssim={s['tm_ssim']['mean']:.4f} "
            f"e={s['energy_ratio']['mean']:.3f}(spz={s['sponza_energy_ratio']:.3f}) f2f={s['f2f']['mean']:.5f} "
            f"ms={s['total_ms']['mean']:.2f}(tr={s['nrc_train_ms']['mean']:.2f},sg={s['svgf_ms']['mean']:.2f})",
            flush=True,
        )

    pairs = [
        ("NBSRF61_SH2_OldReBLUR", "NBSRF61_SH2_EC", "ec_mode=0 vs ec_mode=1 (V6.1 SH2)"),
        ("NBSRF61_SH2_OldReBLUR", "ReBLUR_Fixed_MIS", "V6.1 OldReBLUR vs ReBLUR_Fixed_MIS (m17)"),
        ("NBSRF61_SH2_OldReBLUR", "NBSRF5_NoShadowHead_HWRT", "V6.1 OldReBLUR vs N-BSRF 5.0 (m10)"),
        ("NBSRF61_SH2_OldReBLUR", "MullerNRC_SVGF_HWRT", "V6.1 OldReBLUR vs Muller-2021 (m11)"),
        ("ReBLUR_Fixed_MIS", "NBSRF5_NoShadowHead_HWRT", "ReBLUR_Fixed_MIS (m17) vs N-BSRF 5.0 (m10)"),
        ("NBSRF61_SH2_EC", "NBSRF61_SH0_EC", "SH2 vs SH0 (EC)"),
        ("NBSRF61_SH2_RawCV", "NBSRF61_SH0_RawCV", "SH2 vs SH0 (RawCV)"),
        ("NBSRF61_SH2_RawCV", "NBSRF5_RawCV", "V6.1 SH2 vs V5 (RawCV)"),
        ("NBSRF61_SH2_OldReBLUR", "Null_Untrained_V6", "V6.1 OldReBLUR vs Null_Untrained_V6"),
        ("NBSRF61_SH2_OldReBLUR", "Null_BlindZero_V6", "V6.1 OldReBLUR vs Null_BlindZero_V6"),
        ("NBSRF61_SH2_OldReBLUR", "PureMC_EqualTime", "V6.1 OldReBLUR vs PureMC_EqualTime"),
    ]
    audit: Dict[str, Any] = {}
    for a, b, label in pairs:
        key = f"{a}_minus_{b}"
        audit[key] = {"label": label}
        print(f"\n=== {label} ===", flush=True)
        for m, lib in (("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("total_ms", True)):
            if m == "total_ms" and (a.endswith("RawCV") or b.endswith("RawCV") or b.startswith("PureMC")):
                continue
            r = paired_cluster_bootstrap(records[a], records[b], m, lower_is_better=lib)
            audit[key][m] = r
            print(f"  {m:10s}: {r['mean_delta']:+.6f} CI95=[{r['ci95_lo']:+.6f}, {r['ci95_hi']:+.6f}] wins={r['wins']} fam={r['family_wins']} u3={r['unseen3_wins']} cat={r['cathedral_wins']}", flush=True)

    gpu_env_end = query_gpu_env()
    meta = build_meta(EXP_ID, list(TEST_SEEDS_EXP25), {"frozen_v6_from": "exp_029", "tuned": tuned_name, "tuned_params": tp, "w": w, "h": h, "ref_spp": ref_spp, "m17_do_spec_mis_fixed": True}, repo_root=ROOT)
    write_results(out_dir / "results.json", {
        "gpu_env_start": gpu_env_start, "gpu_env_end": gpu_env_end,
        "elapsed_s": float(time.perf_counter() - t_start),
        "summary": summary, "records": records, "dynamic_stress": dyn_res,
    }, meta)
    (out_dir / "paired_analysis.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s. GPU end: {gpu_env_end}", flush=True)


if __name__ == "__main__":
    main()
