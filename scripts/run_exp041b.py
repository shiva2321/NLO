"""Frozen benchmark for exp_041b_true_mirror_ggx.

Fixes the 8 legacy GGX alpha >= 0.012f clamps in tlas_trace.cu behind runtime toggle
`fast_opts & 1024` (and `eng.set_ggx_alpha_min(val)` for pure MC refs) -> `alpha >= 0.001f`
plus cancellation-safe `ggx_d_f` and `cos2` sampling.

Compares Base_OldGGX_u18, Base_TrueGGX_u18, PSR_TrueGGX_u18, PSR_TrueGGX_u19,
ReBLUR_TrueGGX_m17, and Null_BlindZero_PSR_TrueGGX against true-mirror (`alpha_min=0.001`)
2048-spp 6-bounce references on n=14 shots (10 internal EXP25 families + 4 external shots),
plus OldRef (0.012) vs TrueRef (0.001) numerical parity audit on FireMirrorsRoom v0/v1/v2 & CyberHallPBR.
Saves local side-by-side PNGs (never committed).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))
sys.path.insert(0, str(ROOT / "scripts"))

import nlo_rs
from results_meta import build_meta, validate_meta, write_results
from nlo.game_gi import (
    AaaRenderConfig,
    TEST_SEEDS_EXP25,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import query_gpu_env, summarize, thermal_guard, tm_grad_l1
from run_exp039a import ANIM_FAMILIES, EXP25_FAMILIES
from run_exp040b import run_ext_sweep_ss, run_sweep_ss

EXP_ID = "exp_041b_true_mirror_ggx"
EXT_ASSETS = ROOT / "assets" / "benchmarks" / "external_exp039b"


def to_srgb_u8(hdr: np.ndarray) -> np.ndarray:
    c = np.clip(hdr, 0.0, 100.0)
    tm = np.clip((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0)
    srgb = np.where(tm <= 0.0031308, 12.92 * tm, 1.055 * np.power(tm, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def save_2x2(out_path: Path, panels: List[Tuple[str, np.ndarray]]) -> None:
    h, w, _ = panels[0][1].shape
    pw, ph = w // 2, h // 2
    canvas = Image.new("RGB", (w, h + 44), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for i, (label, hdr) in enumerate(panels[:4]):
        im = Image.fromarray(to_srgb_u8(hdr)).resize((pw, ph), Image.Resampling.LANCZOS)
        ox = (i % 2) * pw
        oy = (i // 2) * (ph + 22)
        canvas.paste(im, (ox, oy + 22))
        draw.text((ox + 8, oy + 4), label, fill=(235, 240, 248))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def paired_delta(rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]], key: str, lower_better: bool = True) -> Dict[str, Any]:
    diffs = np.array([a[key] - b[key] for a, b in zip(rows_a, rows_b)], dtype=np.float64)
    mean = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
    ci = 1.96 * sd / max(np.sqrt(len(diffs)), 1.0)
    wins = int(np.sum(diffs < 0.0)) if lower_better else int(np.sum(diffs > 0.0))
    return {"mean": mean, "ci95": [mean - ci, mean + ci], "wins": wins, "n": int(len(diffs))}


def has_bad_vals(arr: np.ndarray) -> int:
    return int(np.sum(~np.isfinite(arr)))


def main() -> None:
    smoke_only = "--smoke" in sys.argv
    out_dir = ROOT / "results" / EXP_ID
    renders_dir = out_dir / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    ext_targets_chk = [39000, 39001, 39002, 39003, 39004, 39005, 39010, 39011, 39012, 39015]
    pre_meta = build_meta(
        EXP_ID,
        seeds=ext_targets_chk + [int(s) for s in TEST_SEEDS_EXP25[:10]],
        config={"preflight": True},
        command=" ".join(sys.argv),
        repo_root=ROOT,
    )
    pre_probs = validate_meta(pre_meta)
    if pre_probs:
        raise ValueError("Preflight meta validation failed: " + "; ".join(pre_probs))

    w, h, n_frames, avg_from, ref_bounces = 1280, 720, 48, 32, 6
    ref_spp = 256 if smoke_only else 2048
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} (smoke={smoke_only}, ref_spp={ref_spp})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    base = dict(
        gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
        lr=0.016, ema_decay=0.86, profile_stages=True,
        train_every=1, warmup_frames=12, steady_steps=2, train_steps=4, train_rays=2048,
    )
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        "Base_OldGGX_u18":            (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, fast_opts=127), True),
        "Base_TrueGGX_u18":           (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, fast_opts=127 | 1024), True),
        "PSR_TrueGGX_u18":            (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, fast_opts=127 | 256 | 1024), True),
        "PSR_TrueGGX_u19":            (AaaRenderConfig(**base, unc_mode=19, tau_unc=1.0, fast_opts=63 | 256 | 1024), True),
        "ReBLUR_TrueGGX_m17":         (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True, fast_opts=1024), True),
        "Null_BlindZero_PSR_TrueGGX": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=18, tau_unc=1.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False, fast_opts=127 | 256 | 1024), False),
    }

    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    ref_parity: List[Dict[str, Any]] = []
    bad_count = 0

    ext_manifest = json.loads((EXT_ASSETS / "manifest.json").read_text(encoding="utf-8"))
    ext_targets = [
        ("FireMirrorsRoom", 0, 39000),
        ("FireMirrorsRoom", 1, 39001),
        ("FireMirrorsRoom", 2, 39002),
        ("FireMirrorsRoom", 3, 39003),
        ("FireMirrorsRoom", 4, 39004),
        ("ThinWallLanternLab", 0, 39005),
        ("AtelierStillLife", 0, 39010),
        ("AtelierStillLife", 1, 39011),
        ("AtelierStillLife", 2, 39012),
        ("LatticePavilion", 0, 39015),
    ]
    if smoke_only:
        ext_targets = [("FireMirrorsRoom", 0, 39000), ("FireMirrorsRoom", 2, 39002)]

    for sname, v_idx, seed in ext_targets:
        sc = next(s for s in ext_manifest["scenes"] if s["name"] == sname)
        view = sc["views"][v_idx]
        env = sc["env"]
        obj_path = EXT_ASSETS / sc["obj"]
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

        eng.set_ggx_alpha_min(0.001)
        ref_true, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=920000 + seed)
        bad_count += has_bad_vals(ref_true)
        ref_m = max(float(np.mean(ref_true)), 1e-6)

        ref_old = None
        if sname == "FireMirrorsRoom":
            eng.set_ggx_alpha_min(0.012)
            ref_old, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=920000 + seed)
            bad_count += has_bad_vals(ref_old)
            ref_parity.append({
                "fam": f"{sname}_v{v_idx}", "seed": seed,
                "old_mean": float(np.mean(ref_old)), "true_mean": float(np.mean(ref_true)),
                "true_over_old": float(np.mean(ref_true)) / max(float(np.mean(ref_old)), 1e-6),
                "ssim_old_vs_true": float(tm_ssim(ref_old, ref_true)),
                "tm_mse_old_vs_true": float(tm_mse(ref_old, ref_true)),
            })
            print(f"  REF PARITY {sname}_v{v_idx}: true/old={ref_parity[-1]['true_over_old']:.4f} ssim={ref_parity[-1]['ssim_old_vs_true']:.4f}", flush=True)

        saved: Dict[str, np.ndarray] = {}
        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_ext_sweep_ss(eng, seed, sweep, cfg, avg_from=avg_from, measure_f2f=do_f2f)
            bad_count += has_bad_vals(hdr)
            records[mname].append({
                "seed": seed, "fam": f"{sname}_v{v_idx}", "group": "ext",
                "is_mirror": sname == "FireMirrorsRoom",
                "tm_mse": float(tm_mse(hdr, ref_true)), "hdr_mse": float(hdr_mse(hdr, ref_true)),
                "tm_ssim": float(tm_ssim(hdr, ref_true)), "grad_l1": float(tm_grad_l1(hdr, ref_true)),
                "e_ratio": float(np.mean(hdr)) / ref_m, "f2f": float(f2f), **st,
            })
            if sname == "FireMirrorsRoom" and v_idx in (0, 2) and mname in ("Base_TrueGGX_u18", "PSR_TrueGGX_u18"):
                saved[mname] = hdr

        if sname == "FireMirrorsRoom" and v_idx in (0, 2):
            bt = records["Base_TrueGGX_u18"][-1]
            pt = records["PSR_TrueGGX_u18"][-1]
            tag = "smoke_" if smoke_only else ""
            save_2x2(renders_dir / f"{tag}FireMirrorsRoom_v{v_idx}_trueggx.png", [
                (f"TrueRef alpha>=0.001 ({ref_spp}-spp)", ref_true),
                (f"OldRef alpha>=0.012 ({ref_spp}-spp)", ref_old),
                (f"Base_TrueGGX_u18 | ssim={bt['tm_ssim']:.4f} e={bt['e_ratio']:.3f} {bt['gpu_only_ms']:.1f}ms", saved["Base_TrueGGX_u18"]),
                (f"PSR_TrueGGX_u18 | ssim={pt['tm_ssim']:.4f} e={pt['e_ratio']:.3f} {pt['gpu_only_ms']:.1f}ms", saved["PSR_TrueGGX_u18"]),
            ])

    if not smoke_only:
        for idx, seed in enumerate(TEST_SEEDS_EXP25[:10]):
            fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
            anim = fam in ANIM_FAMILIES
            thermal_guard()
            eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
            p0, l0, f0 = eng.default_camera()
            sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
            if anim:
                eng.animate_scene((n_frames - 1) * 0.05)
            eng.set_ggx_alpha_min(0.001)
            ref_true, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=960000 + seed)
            bad_count += has_bad_vals(ref_true)
            ref_m = max(float(np.mean(ref_true)), 1e-6)
            if fam == "CyberHallPBR":
                eng.set_ggx_alpha_min(0.012)
                ref_old, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=960000 + seed)
                bad_count += has_bad_vals(ref_old)
                ref_parity.append({
                    "fam": fam, "seed": int(seed),
                    "old_mean": float(np.mean(ref_old)), "true_mean": float(np.mean(ref_true)),
                    "true_over_old": float(np.mean(ref_true)) / max(float(np.mean(ref_old)), 1e-6),
                    "ssim_old_vs_true": float(tm_ssim(ref_old, ref_true)),
                    "tm_mse_old_vs_true": float(tm_mse(ref_old, ref_true)),
                })
                print(f"  REF PARITY {fam}: true/old={ref_parity[-1]['true_over_old']:.4f} ssim={ref_parity[-1]['ssim_old_vs_true']:.4f}", flush=True)
            if anim:
                eng.animate_scene(0.0)

            saved = {}
            for mname, (cfg, do_f2f) in cfgs.items():
                eng.reset_cache(seed + 101)
                eng.reset_temporal()
                hdr, st, f2f = run_sweep_ss(eng, fam, seed, sweep, cfg, anim=anim, avg_from=avg_from, measure_f2f=do_f2f)
                bad_count += has_bad_vals(hdr)
                records[mname].append({
                    "seed": int(seed), "fam": fam, "group": "int",
                    "is_mirror": False,
                    "tm_mse": float(tm_mse(hdr, ref_true)), "hdr_mse": float(hdr_mse(hdr, ref_true)),
                    "tm_ssim": float(tm_ssim(hdr, ref_true)), "grad_l1": float(tm_grad_l1(hdr, ref_true)),
                    "e_ratio": float(np.mean(hdr)) / ref_m, "f2f": float(f2f), **st,
                })
                if fam in ("CyberHallPBR", "CathedralVault") and mname in ("Base_TrueGGX_u18", "PSR_TrueGGX_u18", "ReBLUR_TrueGGX_m17"):
                    saved[mname] = hdr

            if fam in ("CyberHallPBR", "CathedralVault"):
                bt = records["Base_TrueGGX_u18"][-1]
                pt = records["PSR_TrueGGX_u18"][-1]
                rm = records["ReBLUR_TrueGGX_m17"][-1]
                save_2x2(renders_dir / f"{fam}_trueggx.png", [
                    (f"TrueRef alpha>=0.001 ({ref_spp}-spp)", ref_true),
                    (f"Base_TrueGGX_u18 | ssim={bt['tm_ssim']:.4f} e={bt['e_ratio']:.3f} {bt['gpu_only_ms']:.1f}ms", saved["Base_TrueGGX_u18"]),
                    (f"PSR_TrueGGX_u18 | ssim={pt['tm_ssim']:.4f} e={pt['e_ratio']:.3f} {pt['gpu_only_ms']:.1f}ms", saved["PSR_TrueGGX_u18"]),
                    (f"ReBLUR_TrueGGX_m17 | ssim={rm['tm_ssim']:.4f} e={rm['e_ratio']:.3f} {rm['gpu_only_ms']:.1f}ms", saved["ReBLUR_TrueGGX_m17"]),
                ])
            print(f"  done [{idx+1}/10] {fam} (seed={seed}): BaseT={records['Base_TrueGGX_u18'][-1]['tm_ssim']:.4f} PSRT={records['PSR_TrueGGX_u18'][-1]['tm_ssim']:.4f}", flush=True)

    summary = {}
    for mname, rows in records.items():
        summary[mname] = {k: summarize([r[k] for r in rows]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f", "gpu_only_ms")}

    fm_idx = [i for i, r in enumerate(records["Base_TrueGGX_u18"]) if r["is_mirror"]]
    fm_sub = {m: [records[m][i] for i in fm_idx] for m in records}
    fm_summary = {
        m: {k: float(np.mean([r[k] for r in rows])) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "gpu_only_ms")}
        for m, rows in fm_sub.items()
    }

    paired = {
        "PSR_True_vs_Base_True_all": {
            k: paired_delta(records["PSR_TrueGGX_u18"], records["Base_TrueGGX_u18"], k, lb)
            for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("gpu_only_ms", True)]
        },
        "PSR_True_vs_Base_True_FireMirrors": {
            k: paired_delta(fm_sub["PSR_TrueGGX_u18"], fm_sub["Base_TrueGGX_u18"], k, lb)
            for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("gpu_only_ms", True)]
        },
        "Base_True_vs_ReBLUR_True_all": {
            k: paired_delta(records["Base_TrueGGX_u18"], records["ReBLUR_TrueGGX_m17"], k, lb)
            for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("gpu_only_ms", True)]
        },
        "Base_True_vs_Base_Old_all": {
            k: paired_delta(records["Base_TrueGGX_u18"], records["Base_OldGGX_u18"], k, lb)
            for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("gpu_only_ms", True)]
        },
        "PSR_True_vs_ReBLUR_True_all": {
            k: paired_delta(records["PSR_TrueGGX_u18"], records["ReBLUR_TrueGGX_m17"], k, lb)
            for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("gpu_only_ms", True)]
        },
        "PSR_True_vs_BlindZero_all": {
            k: paired_delta(records["PSR_TrueGGX_u18"], records["Null_BlindZero_PSR_TrueGGX"], k, lb)
            for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True)]
        },
    }

    elapsed = time.perf_counter() - t_start
    gpu_env_end = query_gpu_env()
    print(f"Finished {EXP_ID} in {elapsed:.1f}s | non-finite={bad_count}", flush=True)
    print("FireMirrors mean:", json.dumps(fm_summary, indent=2), flush=True)
    print("Paired Base_True vs Base_Old (all):", json.dumps(paired["Base_True_vs_Base_Old_all"], indent=2), flush=True)
    print("Paired Base_True vs ReBLUR_True (all):", json.dumps(paired["Base_True_vs_ReBLUR_True_all"], indent=2), flush=True)
    print("Paired PSR_True vs Base_True (all):", json.dumps(paired["PSR_True_vs_Base_True_all"], indent=2), flush=True)
    print("Paired PSR_True vs ReBLUR_True (all):", json.dumps(paired["PSR_True_vs_ReBLUR_True_all"], indent=2), flush=True)

    if smoke_only:
        return

    meta = build_meta(
        EXP_ID,
        seeds=[int(r["seed"]) for r in records["Base_TrueGGX_u18"]],
        config={"w": w, "h": h, "n_frames": n_frames, "avg_from": avg_from, "ref_spp": ref_spp, "ref_bounces": ref_bounces, "alpha_min_true": 0.001, "alpha_min_old": 0.012, "psr_rough_max": 0.05, "psr_sf_min": 0.75},
        command=" ".join(sys.argv),
        repo_root=ROOT,
    )
    write_results(out_dir / "results.json", {
        "elapsed_s": elapsed,
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "non_finite_count": bad_count,
        "ref_parity": ref_parity,
        "summary": summary,
        "fire_mirrors_summary": fm_summary,
        "paired": paired,
        "records": records,
    }, meta)


if __name__ == "__main__":
    main()
