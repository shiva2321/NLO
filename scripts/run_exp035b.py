"""Frozen held-out evaluation for exp_035b_unbiased_taa_envbrdf (TEST_SEEDS_EXP25, n=40 @ 1280x720).

Clean 3-step single-factor ablation ladder on top of exp_035a pure-HWRT MB3 tiled SplitRes_NoGuide:
  u4: Karis TAA (exact exp_035a control)
  u6: Unbiased linear-HDR YCoCg variance-clipped TAA (kpcn_taa_unbiased_kernel)
  u7: + analytic Karis/Lazarov + Turquin MS-GGX EnvBRDF specular demodulation
  u8: + responsive temporal caps (n_d<=12, n_s<=8..16, all-roughness dg_s reset)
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

EXP_ID = "exp_035b_unbiased_taa_envbrdf"
TIMING_KEYS = ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")


def run_sweep_ext(eng: nlo_rs.RustAaaGiEngine, fam: str, seed: int, sweep, cfg: AaaRenderConfig, measure_f2f: bool = False, dt_step: float = 0.05):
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
        "HighCov_KarisTAA": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=4, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "HighCov_LinTAA": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=6, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "HighCov_LinTAA_EnvBRDF": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=7, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "HighCov_LinTAA_EnvBRDF_Resp": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=8, tau_unc=1.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "Tiled_LinTAA_EnvBRDF_Resp": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=8, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "ReBLUR_Fixed_MIS": (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "MullerNRC_SVGF_HWRT": (AaaRenderConfig(gi_mode=11, use_hwrt=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "Null_BlindZero_V5": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=8, tau_unc=1.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False), False),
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
            if ref_2k is not None and mname in (
                "HighCov_KarisTAA", "HighCov_LinTAA", "HighCov_LinTAA_EnvBRDF",
                "HighCov_LinTAA_EnvBRDF_Resp", "Tiled_LinTAA_EnvBRDF_Resp",
                "ReBLUR_Fixed_MIS", "NBSRF5_NoShadowHead_HWRT", "MullerNRC_SVGF_HWRT",
            ):
                diag_2k[mname] = {
                    "tm_mse": tm_mse(hdr, ref_2k), "hdr_mse": hdr_mse(hdr, ref_2k),
                    "tm_ssim": tm_ssim(hdr, ref_2k),
                    "e_ratio": float(np.mean(hdr)) / max(float(np.mean(ref_2k)), 1e-6),
                }
            if fam in VISUAL_FAMILIES and fam not in saved_vis_fams and mname in ("ReBLUR_Fixed_MIS", "HighCov_KarisTAA", "HighCov_LinTAA_EnvBRDF_Resp"):
                vis_quads[mname] = (Image.fromarray(aces_tonemap(hdr)), f"tm={tm_m:.5f} h={hd_m:.3f} SSIM={ss_m:.4f} e={e_ratio:.2f} {st['total_ms']:.1f}ms")

        if ref_2k is not None:
            diag_2k["ref512_vs_2k"] = {"tm_mse": tm_mse(ref_hdr, ref_2k), "tm_ssim": tm_ssim(ref_hdr, ref_2k)}
            clean2048_diag.append(diag_2k)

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
            show_ref = ref_2k if ref_2k is not None else ref_hdr
            show_lbl = "2048-spp MC Ref (Clean)" if ref_2k is not None else f"{ref_spp}-spp MC Ref"
            build_2x2_panel(
                fam, seed,
                [
                    ("ReBLUR_Fixed MIS (m17, Karis TAA)", *vis_quads["ReBLUR_Fixed_MIS"]),
                    ("HighCov KarisTAA (u4, exp_035a)", *vis_quads["HighCov_KarisTAA"]),
                    ("HighCov LinTAA+EnvBRDF+Resp (u8)", *vis_quads["HighCov_LinTAA_EnvBRDF_Resp"]),
                    (show_lbl, Image.fromarray(aces_tonemap(show_ref)), f"mean={float(np.mean(show_ref)):.4f}"),
                ],
                renders_dir / f"{fam}_compare_2x2.png",
                exp_label=EXP_ID,
            )

        u4 = records["HighCov_KarisTAA"][-1]
        u6 = records["HighCov_LinTAA"][-1]
        u7 = records["HighCov_LinTAA_EnvBRDF"][-1]
        u8 = records["HighCov_LinTAA_EnvBRDF_Resp"][-1]
        t8 = records["Tiled_LinTAA_EnvBRDF_Resp"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:20s} #{seed}: "
            f"u4={u4['tm_mse']:.5f}(h={u4['hdr_mse']:.3f},e={u4['energy_ratio']:.2f}) "
            f"u6={u6['tm_mse']:.5f}(h={u6['hdr_mse']:.3f},s={u6['tm_ssim']:.4f},e={u6['energy_ratio']:.2f}) "
            f"u7={u7['tm_mse']:.5f}(h={u7['hdr_mse']:.3f},s={u7['tm_ssim']:.4f}) "
            f"u8={u8['tm_mse']:.5f}(h={u8['hdr_mse']:.3f},s={u8['tm_ssim']:.4f},{u8['total_ms']:.1f}ms) "
            f"t8={t8['tm_mse']:.5f}({t8['total_ms']:.1f}ms)",
            flush=True,
        )

    dyn_seed, n_dyn, dt_dyn = 34004, 24, 0.12
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    pos, look, fov = eng.default_camera()
    sweep_d = camera_sweep_frames(pos, look, fov, n_frames=n_dyn, dx=0.22, dz=0.10)
    eng.animate_scene((n_dyn - 1) * dt_dyn)
    ref_d, _ = eng.render_pure_mc(sweep_d[-1][0], sweep_d[-1][1], fov_deg=sweep_d[-1][2], spp=512, max_bounces=6, use_alias_table=True, seed=340999)
    eng.animate_scene(0.0)
    dyn_res: Dict[str, Any] = {}
    dyn_vis: Dict[str, Tuple[Image.Image, str]] = {"Ref": (Image.fromarray(aces_tonemap(ref_d)), "Dynamic Frame 23 Ref")}
    for off, mname in enumerate(("HighCov_KarisTAA", "HighCov_LinTAA", "HighCov_LinTAA_EnvBRDF", "HighCov_LinTAA_EnvBRDF_Resp", "Tiled_LinTAA_EnvBRDF_Resp", "ReBLUR_Fixed_MIS")):
        eng.reset_cache(dyn_seed + 301 + off)
        eng.reset_temporal()
        hd, sd, f2fd = run_sweep_ext(eng, "SkinnedArena", dyn_seed, sweep_d, cfgs[mname][0], measure_f2f=True, dt_step=dt_dyn)
        dyn_res[mname] = {
            "tm_mse": tm_mse(hd, ref_d), "hdr_mse": hdr_mse(hd, ref_d), "tm_ssim": tm_ssim(hd, ref_d),
            "grad_l1": tm_grad_l1(hd, ref_d), "f2f": f2fd, "total_ms": sd["total_ms"],
        }
        dyn_vis[mname] = (Image.fromarray(aces_tonemap(hd)), f"tm={dyn_res[mname]['tm_mse']:.5f} h={dyn_res[mname]['hdr_mse']:.3f} SSIM={dyn_res[mname]['tm_ssim']:.4f} {dyn_res[mname]['total_ms']:.1f}ms")
    build_2x2_panel(
        "SkinnedArena_DynamicFast", dyn_seed,
        [
            ("ReBLUR_Fixed MIS (m17, Karis TAA)", *dyn_vis["ReBLUR_Fixed_MIS"]),
            ("HighCov KarisTAA (u4, exp_035a)", *dyn_vis["HighCov_KarisTAA"]),
            ("HighCov LinTAA+EnvBRDF+Resp (u8)", *dyn_vis["HighCov_LinTAA_EnvBRDF_Resp"]),
            ("512-spp MC Ref", *dyn_vis["Ref"]),
        ],
        renders_dir / "SkinnedArena_dynamic_compare_2x2.png",
        exp_label=EXP_ID,
    )

    summary: Dict[str, Any] = {}
    print("\n=== SUMMARY (n=40 @ 1280x720, frozen 512-spp ref) ===", flush=True)
    for mname, rs in records.items():
        s = {k: summarize([r[k] for r in rs]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "energy_ratio", "max_hdr", "f2f", *TIMING_KEYS)}
        u3 = [r for r in rs if r["fam"] in ("BotanicalAtrium", "NordicFoundry", "CathedralVault")]
        s["unseen3_tm_mse"] = float(np.mean([r["tm_mse"] for r in u3]))
        s["unseen3_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in u3]))
        s["median_total_ms"] = float(np.median([r["total_ms"] for r in rs]))
        summary[mname] = s
        print(
            f"  {mname:28s} | tm={s['tm_mse']['mean']:.5f}±{s['tm_mse']['ci95']:.5f} hdr={s['hdr_mse']['mean']:.4f} "
            f"ssim={s['tm_ssim']['mean']:.4f} grad={s['grad_l1']['mean']:.5f} e={s['energy_ratio']['mean']:.3f} "
            f"f2f={s['f2f']['mean']:.5f} ms={s['total_ms']['mean']:.2f}(med {s['median_total_ms']:.2f}, ev={s['nrc_eval_ms']['mean']:.2f}, dn={s['svgf_ms']['mean']:.2f})",
            flush=True,
        )

    fam_means: Dict[str, Any] = {}
    for fam in EXP25_FAMILIES:
        fam_means[fam] = {}
        for mname in ("HighCov_KarisTAA", "HighCov_LinTAA", "HighCov_LinTAA_EnvBRDF", "HighCov_LinTAA_EnvBRDF_Resp", "Tiled_LinTAA_EnvBRDF_Resp", "ReBLUR_Fixed_MIS"):
            sub = [r for r in records[mname] if r["fam"] == fam]
            fam_means[fam][mname] = {k: float(np.mean([r[k] for r in sub])) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "energy_ratio", "max_hdr", "total_ms", "nrc_eval_ms", "svgf_ms")}

    pairs = [
        ("HighCov_LinTAA", "HighCov_KarisTAA", "LinTAA (u6) vs KarisTAA (u4)"),
        ("HighCov_LinTAA_EnvBRDF", "HighCov_LinTAA", "LinTAA+EnvBRDF (u7) vs LinTAA (u6)"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "HighCov_LinTAA_EnvBRDF", "u8 (+Resp) vs u7"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "HighCov_KarisTAA", "u8 vs KarisTAA (u4)"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "ReBLUR_Fixed_MIS", "u8 vs ReBLUR_Fixed_MIS (m17)"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "NBSRF5_NoShadowHead_HWRT", "u8 vs N-BSRF 5.0 (m10)"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "MullerNRC_SVGF_HWRT", "u8 vs Muller-2021 (m11)"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "Null_BlindZero_V5", "u8 vs Null_BlindZero_V5"),
        ("HighCov_LinTAA_EnvBRDF_Resp", "PureMC_EqualTime", "u8 vs PureMC_EqualTime"),
        ("HighCov_LinTAA", "ReBLUR_Fixed_MIS", "LinTAA (u6) vs ReBLUR_Fixed_MIS (m17)"),
        ("HighCov_LinTAA_EnvBRDF", "ReBLUR_Fixed_MIS", "u7 vs ReBLUR_Fixed_MIS (m17)"),
        ("Tiled_LinTAA_EnvBRDF_Resp", "ReBLUR_Fixed_MIS", "Tiled (u8,0.28/0.30) vs m17"),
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
    elapsed_s = time.perf_counter() - t_start
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=list(TEST_SEEDS_EXP25),
        config={"width": w, "height": h, "n_frames": n_frames, "ref_spp": ref_spp, "ref_bounces": ref_bounces, "linear_hdr_taa": True, "envbrdf_demod": True, "resp_alpha": True, "hwrt_mb3": True, "packed_tiled": True},
        command=f"python scripts/{Path(__file__).name}",
        repo_root=ROOT,
    )
    write_results(out_dir / "results.json", {
        "exp_id": EXP_ID,
        "elapsed_s": elapsed_s,
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "summary": summary,
        "per_family_mean": fam_means,
        "clean2048_diagnostic": clean2048_diag,
        "dynamic_skinned_arena_24f": dyn_res,
        "paired_analysis": audit,
        "records": records,
    }, meta)
    (out_dir / "paired_analysis.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nDone {EXP_ID} in {elapsed_s:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
