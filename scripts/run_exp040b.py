"""Frozen benchmark for exp_040b_sm86_deep_opt.

Tests:
  - Part A (exact quality-neutral): OPT-5a (WMMA eval_tail) + OPT-5b (lean eval_primary, 64KB L1, 2 blocks/SM)
  - Part B (warmup-then-amortize): 4 steps on fi < 12, then 2 or 1 step steady-state (48-frame sweeps + Dyn24f)
  - Part C (non-exact Pareto levers): checkerboard eval_primary (bit 64) and cv_max_levels=8
Evaluated on TEST_SEEDS_EXP25 (n=40, 48f + 10x 2048-spp), SkinnedArena 24f (W8 warmup), and exp_039b external (n=20, 48f, 2048-spp).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))
sys.path.insert(0, str(ROOT / "scripts"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    AaaRenderConfig,
    TEST_SEEDS_EXP25,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import query_gpu_env, summarize, thermal_guard, tm_f2f_diff, tm_grad_l1
from run_exp039a import ANIM_FAMILIES, EXP25_FAMILIES, TIMING_KEYS
from run_exp040 import paired_family_bootstrap

EXP_ID = "exp_040b_sm86_deep_opt"
EXT_ASSETS = ROOT / "assets" / "benchmarks" / "external_exp039b"


def run_sweep_ss(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep,
    cfg: AaaRenderConfig,
    anim: bool,
    avg_from: int,
    measure_f2f: bool = False,
):
    prev_hdr = None
    f2f_diffs: List[float] = []
    agg: Dict[str, List[float]] = {k: [] for k in TIMING_KEYS}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if anim:
            eng.animate_scene(fi * 0.05)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= avg_from:
            for k in TIMING_KEYS:
                agg[k].append(float(st.get(k, 0.0)))
            if measure_f2f and prev_hdr is not None:
                f2f_diffs.append(tm_f2f_diff(hdr, prev_hdr))
        prev_hdr = hdr
        last_hdr = hdr
    return last_hdr, {k: float(np.mean(v)) for k, v in agg.items()}, (float(np.mean(f2f_diffs)) if f2f_diffs else 0.0)


def run_ext_sweep_ss(
    eng: nlo_rs.RustAaaGiEngine,
    seed: int,
    sweep,
    cfg: AaaRenderConfig,
    avg_from: int,
    measure_f2f: bool = False,
):
    prev_hdr = None
    f2f_diffs: List[float] = []
    agg: Dict[str, List[float]] = {k: [] for k in TIMING_KEYS}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= avg_from:
            for k in TIMING_KEYS:
                agg[k].append(float(st.get(k, 0.0)))
            if measure_f2f and prev_hdr is not None:
                f2f_diffs.append(tm_f2f_diff(hdr, prev_hdr))
        prev_hdr = hdr
        last_hdr = hdr
    return last_hdr, {k: float(np.mean(v)) for k, v in agg.items()}, (float(np.mean(f2f_diffs)) if f2f_diffs else 0.0)


def main() -> None:
    out_dir = ROOT / "results" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    w, h, n_frames, avg_from, ref_spp, ref_bounces = 1280, 720, 48, 32, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} ({len(TEST_SEEDS_EXP25)} EXP25 x {n_frames}f + {len(EXP25_FAMILIES)}x 2048-spp + Dyn24f + ext 2048-spp)", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    base = dict(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, lr=0.016, ema_decay=0.86, profile_stages=True, train_every=1)
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        "Anchor40_u18":              (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=15), True),
        "Opt40b_u18_Exact":          (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63), True),
        "Opt40b_u19_Exact":          (AaaRenderConfig(**base, unc_mode=19, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63), True),
        "Opt40b_u18_W12_s2":         (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63, warmup_frames=12, steady_steps=2), True),
        "Opt40b_u18_W12_s1":         (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63, warmup_frames=12, steady_steps=1), True),
        "Opt40b_u19_W12_s2":         (AaaRenderConfig(**base, unc_mode=19, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63, warmup_frames=12, steady_steps=2), True),
        "Opt40b_u18_W12_s2_Chkr":    (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=127, warmup_frames=12, steady_steps=2), True),
        "Opt40b_u18_W12_s1_Chkr_L8": (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=127, warmup_frames=12, steady_steps=1, cv_max_levels=8), True),
        "Opt40b_T9_W12_s2":          (AaaRenderConfig(**base, unc_mode=18, tau_unc=0.0, train_steps=4, train_rays=2048, fast_opts=63, warmup_frames=12, steady_steps=2), True),
        "Opt40b_T19_W12_s2":         (AaaRenderConfig(**base, unc_mode=19, tau_unc=0.0, train_steps=4, train_rays=2048, fast_opts=63, warmup_frames=12, steady_steps=2), True),
        "Opt40b_T9_W12_s1_Chkr_L8":  (AaaRenderConfig(**base, unc_mode=18, tau_unc=0.0, train_steps=4, train_rays=2048, fast_opts=127, warmup_frames=12, steady_steps=1, cv_max_levels=8), True),
        "ReBLUR_Fixed_MIS":          (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True, fast_opts=0), True),
        "Null_BlindZero_u18":        (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=18, tau_unc=1.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False, fast_opts=63), False),
    }

    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    clean2048_diag: List[Dict[str, Any]] = []
    diag2k_arms = [k for k in cfgs if k != "Null_BlindZero_u18"]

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
            spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=340000 + seed,
        )
        ref_2k = None
        if idx < len(EXP25_FAMILIES):
            ref_2k, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=890000 + seed,
            )
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)
        diag_2k: Dict[str, Any] = {"fam": fam, "seed": int(seed)} if ref_2k is not None else {}

        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep_ss(eng, fam, seed, sweep, cfg, anim=anim, avg_from=avg_from, measure_f2f=do_f2f)
            tm_m, hd_m, ss_m, gr_m = tm_mse(hdr, ref_hdr), hdr_mse(hdr, ref_hdr), tm_ssim(hdr, ref_hdr), tm_grad_l1(hdr, ref_hdr)
            er = float(np.mean(hdr)) / ref_mean
            records[mname].append({
                "seed": int(seed), "fam": fam,
                "tm_mse": float(tm_m), "hdr_mse": float(hd_m), "tm_ssim": float(ss_m),
                "grad_l1": float(gr_m), "e_ratio": er, "f2f": float(f2f), **st,
            })
            if ref_2k is not None and mname in diag2k_arms:
                ref2k_mean = max(float(np.mean(ref_2k)), 1e-6)
                diag_2k[mname] = {
                    "tm_mse": float(tm_mse(hdr, ref_2k)),
                    "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)),
                    "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / ref2k_mean,
                }
        if ref_2k is not None:
            clean2048_diag.append(diag_2k)

        a = records["Anchor40_u18"][-1]
        e = records["Opt40b_u18_Exact"][-1]
        s2 = records["Opt40b_u18_W12_s2"][-1]
        cl = records["Opt40b_u18_W12_s1_Chkr_L8"][-1]
        t9 = records["Opt40b_T9_W12_s1_Chkr_L8"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:22s} #{seed} | "
            f"a40={a['gpu_only_ms']:.2f}/{a['tm_mse']:.5f} ex={e['gpu_only_ms']:.2f}/{e['tm_mse']:.5f} "
            f"s2={s2['gpu_only_ms']:.2f}/{s2['tm_mse']:.5f} s1c={cl['gpu_only_ms']:.2f}/{cl['tm_mse']:.5f} "
            f"T9c={t9['gpu_only_ms']:.2f}/{t9['tm_mse']:.5f}",
            flush=True,
        )

    # Dynamic SkinnedArena 24-frame lag check (warmup_frames=8 for W12 arms)
    dyn_seed = 34004
    dyn_n = 24
    thermal_guard()
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    dyn_sweep = camera_sweep_frames(p0, l0, f0, n_frames=dyn_n, dx=0.14, dz=0.06)
    eng.animate_scene((dyn_n - 1) * 0.05)
    dyn_ref, _ = eng.render_pure_mc(
        dyn_sweep[-1][0], dyn_sweep[-1][1], fov_deg=dyn_sweep[-1][2],
        spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=940000 + dyn_seed,
    )
    eng.animate_scene(0.0)
    dyn_res: Dict[str, Any] = {}
    for mname, (cfg, do_f2f) in cfgs.items():
        if mname == "Null_BlindZero_u18":
            continue
        dcfg = cfg
        if cfg.warmup_frames > 0:
            dcfg = AaaRenderConfig(**{**cfg.__dict__, "warmup_frames": 8})
        eng.reset_cache(dyn_seed + 101)
        eng.reset_temporal()
        hdr, st, f2f = run_sweep_ss(eng, "SkinnedArena", dyn_seed, dyn_sweep, dcfg, anim=True, avg_from=12, measure_f2f=do_f2f)
        dyn_res[mname] = {
            "tm_mse": float(tm_mse(hdr, dyn_ref)),
            "hdr_mse": float(hdr_mse(hdr, dyn_ref)),
            "tm_ssim": float(tm_ssim(hdr, dyn_ref)),
            "grad_l1": float(tm_grad_l1(hdr, dyn_ref)),
            "f2f": float(f2f),
            **st,
        }
    print("Dyn24f done:", {k: (round(v["tm_mse"], 6), round(v["gpu_only_ms"], 2)) for k, v in dyn_res.items()}, flush=True)

    # External exp_039b 2048-spp suite (48 frames steady-state)
    ext_manifest = json.loads((EXT_ASSETS / "manifest.json").read_text(encoding="utf-8"))
    ext_arms = [
        "Anchor40_u18", "Opt40b_u18_Exact", "Opt40b_u19_Exact", "Opt40b_u18_W12_s2", "Opt40b_u18_W12_s1",
        "Opt40b_u19_W12_s2", "Opt40b_u18_W12_s2_Chkr", "Opt40b_u18_W12_s1_Chkr_L8",
        "Opt40b_T9_W12_s2", "Opt40b_T9_W12_s1_Chkr_L8", "ReBLUR_Fixed_MIS", "Null_BlindZero_u18",
    ]
    ext_records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ext_arms}
    shot_idx = 0
    for sc in ext_manifest["scenes"]:
        sname = sc["name"]
        obj_path = EXT_ASSETS / sc["obj"]
        env = sc["env"]
        for v_idx, view in enumerate(sc["views"]):
            seed = 39000 + shot_idx
            shot_idx += 1
            thermal_guard()
            eng.load_obj_file(str(obj_path), width=w, height=h, seed=seed, use_vk_hw_rt=True)
            eng.set_env_sun(
                env["sun_dir"], env["sun_rad"],
                sun_cos_half=env["sun_cos_half"],
                sky_horizon=env["sky_horizon"],
                sky_zenith=env["sky_zenith"],
                fog_sigma_t=env["fog_sigma_t"],
            )
            sweep = camera_sweep_frames(view["pos"], view["look"], view["fov"], n_frames=n_frames, dx=0.10, dz=0.04)
            ref_2k, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=920000 + seed,
            )
            ref_mean = max(float(np.mean(ref_2k)), 1e-6)
            for mname in ext_arms:
                cfg, do_f2f = cfgs[mname]
                eng.reset_cache(seed + 101)
                eng.reset_temporal()
                hdr, st, f2f = run_ext_sweep_ss(eng, seed, sweep, cfg, avg_from=avg_from, measure_f2f=do_f2f)
                ext_records[mname].append({
                    "seed": seed, "fam": sname, "view": v_idx,
                    "tm_mse": float(tm_mse(hdr, ref_2k)),
                    "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)),
                    "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / ref_mean,
                    "f2f": float(f2f),
                    **st,
                })
            print(
                f"EXT [{shot_idx:2d}] {sname:18s} v{v_idx} | "
                f"ex={ext_records['Opt40b_u18_Exact'][-1]['gpu_only_ms']:.2f} "
                f"s2={ext_records['Opt40b_u18_W12_s2'][-1]['gpu_only_ms']:.2f} "
                f"s1c={ext_records['Opt40b_u18_W12_s1_Chkr_L8'][-1]['gpu_only_ms']:.2f} "
                f"T9c={ext_records['Opt40b_T9_W12_s1_Chkr_L8'][-1]['gpu_only_ms']:.2f}",
                flush=True,
            )

    def build_summary(rec_dict: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out = {}
        for mname, rows in rec_dict.items():
            out[mname] = {
                k: summarize([r[k] for r in rows if k in r])
                for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f") + TIMING_KEYS
                if any(k in r for r in rows)
            }
            out[mname]["gpu_only_ms_med"] = float(np.median([r["gpu_only_ms"] for r in rows]))
            out[mname]["total_ms_med"] = float(np.median([r["total_ms"] for r in rows]))
        return out

    summary = build_summary(records)
    ext_summary = build_summary(ext_records)
    clean2048_summary = {
        m: {k: float(np.mean([d[m][k] for d in clean2048_diag])) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio")}
        for m in diag2k_arms
    }

    comparisons = [
        ("Opt40b_u18_Exact", "Anchor40_u18"),
        ("Opt40b_u18_W12_s2", "Opt40b_u18_Exact"),
        ("Opt40b_u18_W12_s1", "Opt40b_u18_Exact"),
        ("Opt40b_u19_W12_s2", "Opt40b_u19_Exact"),
        ("Opt40b_u18_W12_s2_Chkr", "Opt40b_u18_W12_s2"),
        ("Opt40b_u18_W12_s1_Chkr_L8", "Opt40b_u18_Exact"),
        ("Opt40b_u18_W12_s2", "ReBLUR_Fixed_MIS"),
        ("Opt40b_u18_W12_s1", "ReBLUR_Fixed_MIS"),
        ("Opt40b_u18_W12_s2_Chkr", "ReBLUR_Fixed_MIS"),
        ("Opt40b_u18_W12_s1_Chkr_L8", "ReBLUR_Fixed_MIS"),
        ("Opt40b_T9_W12_s2", "ReBLUR_Fixed_MIS"),
        ("Opt40b_T9_W12_s1_Chkr_L8", "ReBLUR_Fixed_MIS"),
        ("Opt40b_u18_Exact", "Null_BlindZero_u18"),
    ]
    paired: Dict[str, Any] = {}
    for a, b in comparisons:
        paired[f"{a} - {b}"] = {
            k: paired_family_bootstrap(records[a], records[b], k, lower_is_better=lib)
            for k, lib in (("gpu_only_ms", True), ("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("e_ratio", True))
        }

    gpu_env_end = query_gpu_env()
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=[int(s) for s in TEST_SEEDS_EXP25],
        tuning_seeds=[],
        config={"resolution": [w, h], "n_frames": n_frames, "avg_from": avg_from, "ref_spp": ref_spp, "ref_bounces": ref_bounces, "configs_tuned": 0, "ext_shots": shot_idx},
        command="python -u scripts/run_exp040b.py",
        repo_root=ROOT,
    )
    write_results(out_dir / "paired_analysis.json", paired, meta)
    write_results(out_dir / "results.json", {
        "elapsed_s": float(time.perf_counter() - t_start),
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "summary": summary,
        "clean2048_summary": clean2048_summary,
        "clean2048_diag": clean2048_diag,
        "dyn24f": dyn_res,
        "ext_summary": ext_summary,
        "ext_records": ext_records,
        "records": records,
    }, meta)

    print(f"\n=== DONE {EXP_ID} in {time.perf_counter() - t_start:.1f}s ===", flush=True)
    for m, s in summary.items():
        print(
            f"{m:26s} | gpu={s['gpu_only_ms']['mean']:5.2f} (med {s['gpu_only_ms_med']:5.2f}) "
            f"tr={s['nrc_train_ms']['mean']:4.2f} ev={s['nrc_eval_ms']['mean']:5.2f} "
            f"tm={s['tm_mse']['mean']:.5f} hdr={s['hdr_mse']['mean']:.4f} ssim={s['tm_ssim']['mean']:.4f} "
            f"grad={s['grad_l1']['mean']:.5f} e={s['e_ratio']['mean']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
