"""Frozen held-out evaluation for exp_033b_restir_mis_fix (TEST_SEEDS_EXP25, n=40 @ 1280x720).

Single-factor fix: complementary balance-heuristic w_mis_d on direct_diff in ReSTIR DI spatial finish (SW + HWRT)
+ matching separate_sun=1 (p_sun=0 for emissives, 1 for sun) in tlas_v5_gi_shade_hits_kernel.
Logs full metrics, per-family component e_ratio (dd/id/sp/ev), 6-stage timings, dynamic SkinnedArena, and 2x2 renders.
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
from run_exp028 import ANIM_FAMILIES, VISUAL_FAMILIES, build_2x2_panel, query_gpu_env, summarize, thermal_guard, tm_f2f_diff, tm_grad_l1
from analyze_exp028_paired import paired_cluster_bootstrap

EXP_ID = "exp_033b_restir_mis_fix"
TIMING_KEYS = ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")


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

    w, h, n_frames, ref_spp, ref_bounces = 1280, 720, 16, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} n={len(TEST_SEEDS_EXP25)}", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        "UnbiasedGeo_Fixed": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "ReBLUR_Fixed_MIS": (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "MullerNRC_SVGF_HWRT": (AaaRenderConfig(gi_mode=11, use_hwrt=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "Null_BlindZero_V5": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False), False),
    }

    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]}
    comp_records: List[Dict[str, Any]] = []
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
        dec = eng.render_pure_mc_decomp(
            sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
            spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=330000 + seed,
        )
        gt_dd = dec["dir_diff"]
        gt_id = dec["ind_diff"]
        gt_sp = dec["dir_spec"] + dec["ind_spec"]
        gt_ev = dec["emit_vol"]
        ref_hdr = gt_dd + gt_sp + gt_id + gt_ev
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)

        vis_quads: Dict[str, Tuple[Image.Image, str]] = {}
        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep_ext(eng, fam, seed, sweep, cfg, measure_f2f=do_f2f)
            tm_m, hd_m, ss_m, gr_m = tm_mse(hdr, ref_hdr), hdr_mse(hdr, ref_hdr), tm_ssim(hdr, ref_hdr), tm_grad_l1(hdr, ref_hdr)
            e_ratio = float(np.mean(hdr)) / ref_mean
            records[mname].append({
                "fam": fam, "seed": int(seed),
                "tm_mse": tm_m, "hdr_mse": hd_m, "tm_ssim": ss_m, "grad_l1": gr_m,
                "energy_ratio": e_ratio, "mean_lum": float(np.mean(hdr)), "max_hdr": float(np.max(hdr)), "ref_mean": ref_mean,
                "f2f": f2f, **st,
            })
            if mname == "UnbiasedGeo_Fixed":
                sp = eng.read_exp033a_pred_split()
                val = (sp["pos_t"][:, :, 3:4] >= 0.0).astype(np.float32)
                dk = np.maximum(sp["diff_alb"][:, :, :3] * sp["diff_alb"][:, :, 3:4], 0.03)
                sk = np.maximum(sp["spec_alb"][:, :, :3] * sp["spec_alb"][:, :, 3:4], 0.03)
                dd_den = np.maximum(sp["dir_denoised"][:, :, :3], 0.0) * dk * val
                dd_raw = np.maximum(sp["dir_raw"][:, :, :3], 0.0) * dk * val
                id_den = np.maximum(sp["diff_denoised"][:, :, :3], 0.0) * dk * val
                sp_den = np.maximum(sp["spec_denoised"][:, :, :3], 0.0) * sk * val
                ev_p = sp["emit"][:, :, :3] + np.maximum(sp["vol"][:, :, :3], 0.0) * val
                er = lambda a, b: float(np.mean(a)) / float(np.mean(b)) if float(np.mean(b)) > 1e-6 else 1.0
                comp_records.append({
                    "fam": fam, "seed": int(seed),
                    "dd_raw_e": er(dd_raw, gt_dd), "dd_den_e": er(dd_den, gt_dd),
                    "id_den_e": er(id_den, gt_id), "sp_den_e": er(sp_den, gt_sp),
                    "ev_e": er(ev_p, gt_ev),
                    "dd_raw_max": float(np.max(dd_raw)),
                    "dd_hdr_mse": hdr_mse(dd_den, gt_dd),
                    "id_hdr_mse": hdr_mse(id_den, gt_id),
                    "sp_hdr_mse": hdr_mse(sp_den, gt_sp),
                })
            if fam in VISUAL_FAMILIES and fam not in saved_vis_fams and mname in ("UnbiasedGeo_Fixed", "ReBLUR_Fixed_MIS", "NBSRF5_NoShadowHead_HWRT"):
                vis_quads[mname] = (Image.fromarray(aces_tonemap(hdr)), f"tm={tm_m:.5f} SSIM={ss_m:.4f} e={e_ratio:.2f} {st['total_ms']:.1f}ms")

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
                "f2f": 0.0, **{k: 0.0 for k in TIMING_KEYS},
            })
        if anim:
            eng.animate_scene(0.0)

        if fam in VISUAL_FAMILIES and fam not in saved_vis_fams:
            saved_vis_fams.add(fam)
            build_2x2_panel(
                fam, seed,
                [
                    ("ReBLUR_Fixed MIS (m17)", *vis_quads["ReBLUR_Fixed_MIS"]),
                    ("UnbiasedGeo_Fixed MIS (m19)", *vis_quads["UnbiasedGeo_Fixed"]),
                    ("N-BSRF 5.0 MIS (m10)", *vis_quads["NBSRF5_NoShadowHead_HWRT"]),
                    (f"{ref_spp}-spp MC Ref", Image.fromarray(aces_tonemap(ref_hdr)), f"mean={ref_mean:.4f}"),
                ],
                renders_dir / f"{fam}_compare_2x2.png",
                exp_label=EXP_ID,
            )

        ug = records["UnbiasedGeo_Fixed"][-1]
        m17r = records["ReBLUR_Fixed_MIS"][-1]
        cr = comp_records[-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:20s} #{seed}: "
            f"Geo={ug['tm_mse']:.5f}(h={ug['hdr_mse']:.3f},s={ug['tm_ssim']:.4f},e={ug['energy_ratio']:.2f},dd={cr['dd_den_e']:.2f}[mx={cr['dd_raw_max']:.1f}],id={cr['id_den_e']:.2f},sp={cr['sp_den_e']:.2f},{ug['total_ms']:.1f}ms) "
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
    for off, mname in enumerate(("UnbiasedGeo_Fixed", "ReBLUR_Fixed_MIS", "NBSRF5_NoShadowHead_HWRT")):
        eng.reset_cache(dyn_seed + 301 + off)
        eng.reset_temporal()
        hd, sd, f2fd = run_sweep_ext(eng, "SkinnedArena", dyn_seed, sweep_d, cfgs[mname][0], measure_f2f=True, dt_step=dt_dyn)
        dyn_res[mname] = {
            "tm_mse": tm_mse(hd, ref_d), "hdr_mse": hdr_mse(hd, ref_d), "tm_ssim": tm_ssim(hd, ref_d),
            "grad_l1": tm_grad_l1(hd, ref_d), "f2f": f2fd, "total_ms": sd["total_ms"],
        }
        dyn_vis[mname] = (Image.fromarray(aces_tonemap(hd)), f"tm={dyn_res[mname]['tm_mse']:.5f} SSIM={dyn_res[mname]['tm_ssim']:.4f} {dyn_res[mname]['total_ms']:.1f}ms")
    build_2x2_panel(
        "SkinnedArena_DynamicFast", dyn_seed,
        [
            ("ReBLUR_Fixed MIS (m17)", *dyn_vis["ReBLUR_Fixed_MIS"]),
            ("UnbiasedGeo_Fixed MIS (m19)", *dyn_vis["UnbiasedGeo_Fixed"]),
            ("N-BSRF 5.0 MIS (m10)", *dyn_vis["NBSRF5_NoShadowHead_HWRT"]),
            ("512-spp MC Ref", *dyn_vis["Ref"]),
        ],
        renders_dir / "SkinnedArena_dynamic_compare_2x2.png",
        exp_label=EXP_ID,
    )

    summary: Dict[str, Any] = {}
    print("\n=== SUMMARY (n=40 @ 1280x720) ===", flush=True)
    for mname, rs in records.items():
        s = {k: summarize([r[k] for r in rs]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "energy_ratio", "max_hdr", "f2f", *TIMING_KEYS)}
        u3 = [r for r in rs if r["fam"] in ("BotanicalAtrium", "NordicFoundry", "CathedralVault")]
        cat = [r for r in rs if r["fam"] == "CathedralVault"]
        spz = [r for r in rs if r["fam"] == "CrytekSponza"]
        col = [r for r in rs if r["fam"] == "InstancedColonnade1M"]
        s["unseen3_tm_mse"] = float(np.mean([r["tm_mse"] for r in u3]))
        s["unseen3_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in u3]))
        s["cathedral_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in cat]))
        s["colonnade_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in col]))
        s["sponza_energy_ratio"] = float(np.mean([r["energy_ratio"] for r in spz]))
        s["median_total_ms"] = float(np.median([r["total_ms"] for r in rs]))
        summary[mname] = s
        print(
            f"  {mname:26s} | tm={s['tm_mse']['mean']:.5f}±{s['tm_mse']['ci95']:.5f} hdr={s['hdr_mse']['mean']:.4f} "
            f"ssim={s['tm_ssim']['mean']:.4f} grad={s['grad_l1']['mean']:.5f} e={s['energy_ratio']['mean']:.3f}(spz={s['sponza_energy_ratio']:.3f}) "
            f"f2f={s['f2f']['mean']:.5f} col_s={s['colonnade_tm_ssim']:.4f} ms={s['total_ms']['mean']:.2f}(med {s['median_total_ms']:.2f})",
            flush=True,
        )

    print("\n=== PER-FAMILY COMPONENT ENERGY RATIOS (UnbiasedGeo_Fixed) ===", flush=True)
    fams = sorted({c["fam"] for c in comp_records})
    per_fam_comp: Dict[str, Any] = {}
    for fam in fams:
        cs = [c for c in comp_records if c["fam"] == fam]
        rs = [r for r in records["UnbiasedGeo_Fixed"] if r["fam"] == fam]
        per_fam_comp[fam] = {k: float(np.mean([c[k] for c in cs])) for k in ("dd_raw_e", "dd_den_e", "id_den_e", "sp_den_e", "ev_e", "dd_raw_max", "dd_hdr_mse", "id_hdr_mse", "sp_hdr_mse")}
        per_fam_comp[fam]["tm_mse"] = float(np.mean([r["tm_mse"] for r in rs]))
        per_fam_comp[fam]["tm_ssim"] = float(np.mean([r["tm_ssim"] for r in rs]))
        p = per_fam_comp[fam]
        print(f"  {fam:20s} | tm={p['tm_mse']:.5f} s={p['tm_ssim']:.4f} | dd={p['dd_raw_e']:.3f}/{p['dd_den_e']:.3f}(mx={p['dd_raw_max']:.1f}) id={p['id_den_e']:.3f} sp={p['sp_den_e']:.3f}", flush=True)

    pairs = [
        ("UnbiasedGeo_Fixed", "ReBLUR_Fixed_MIS", "UnbiasedGeo_Fixed vs ReBLUR_Fixed_MIS (m17)"),
        ("UnbiasedGeo_Fixed", "NBSRF5_NoShadowHead_HWRT", "UnbiasedGeo_Fixed vs N-BSRF 5.0 (m10)"),
        ("UnbiasedGeo_Fixed", "MullerNRC_SVGF_HWRT", "UnbiasedGeo_Fixed vs Muller-2021 (m11)"),
        ("UnbiasedGeo_Fixed", "Null_BlindZero_V5", "UnbiasedGeo_Fixed vs Null_BlindZero_V5"),
        ("UnbiasedGeo_Fixed", "PureMC_EqualTime", "UnbiasedGeo_Fixed vs PureMC_EqualTime"),
    ]
    audit: Dict[str, Any] = {}
    for a, b, label in pairs:
        key = f"{a}_minus_{b}"
        audit[key] = {"label": label}
        print(f"\n=== {label} ===", flush=True)
        for m, lib in (("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("total_ms", True)):
            if m == "total_ms" and b.startswith("PureMC"):
                continue
            r = paired_cluster_bootstrap(records[a], records[b], m, lower_is_better=lib)
            audit[key][m] = r
            print(f"  {m:10s}: {r['mean_delta']:+.6f} CI95=[{r['ci95_lo']:+.6f}, {r['ci95_hi']:+.6f}] wins={r['wins']} fam={r['family_wins']} u3={r['unseen3_wins']} cat={r['cathedral_wins']}", flush=True)

    gpu_env_end = query_gpu_env()
    meta = build_meta(EXP_ID, list(TEST_SEEDS_EXP25), {"w": w, "h": h, "ref_spp": ref_spp}, "scripts/run_exp033b.py", repo_root=ROOT)
    write_results(out_dir / "results.json", {
        "gpu_env_start": gpu_env_start, "gpu_env_end": gpu_env_end,
        "elapsed_s": float(time.perf_counter() - t_start),
        "summary": summary, "records": records, "comp_records": comp_records,
        "per_family_comp": per_fam_comp, "dynamic_stress": dyn_res,
    }, meta)
    (out_dir / "paired_analysis.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s. GPU end: {gpu_env_end}", flush=True)


if __name__ == "__main__":
    main()
