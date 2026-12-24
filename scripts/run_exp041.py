"""Frozen benchmark for exp_041_mirror_psr_bdnbsrf (+ exp_041a 2x2 decoupling probe).

Part A (exp_041a): 2x2 {NoSplit, Split} x {FixedEMA, Resp} decoupling probe on VAL_SEEDS_EXP25 (n=10, 48f, 2048-spp).
Part B (exp_041):  2-Bounce Mirror PSR (fast_opts & 256) and Bidirectional Emissive-Seeded Online Training
                   BD-NBSRF (fast_opts & 512) on TEST_SEEDS_EXP25 (n=40 x 48f + 10x 2048-spp), SkinnedArena 24f,
                   and exp_039b external suite (n=20 x 48f, 2048-spp).
Saves local side-by-side PNGs for FireMirrorsRoom v0/v1/v2 (never committed).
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
from results_meta import build_meta, write_results
from nlo.game_gi import (
    AaaRenderConfig,
    TEST_SEEDS_EXP25,
    VAL_SEEDS_EXP25,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import query_gpu_env, summarize, thermal_guard, tm_f2f_diff, tm_grad_l1
from run_exp039a import ANIM_FAMILIES, EXP25_FAMILIES, TIMING_KEYS
from run_exp040 import paired_family_bootstrap
from run_exp040b import run_ext_sweep_ss, run_sweep_ss

EXP_ID = "exp_041_mirror_psr_bdnbsrf"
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


def main() -> None:
    out_dir = ROOT / "results" / EXP_ID
    renders_dir = out_dir / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    w, h, n_frames, avg_from, ref_spp, ref_bounces = 1280, 720, 48, 32, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} (exp_041a VAL 2x2 + {len(TEST_SEEDS_EXP25)} EXP25 + ext 2048-spp)", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    base = dict(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, lr=0.016, ema_decay=0.86, profile_stages=True, train_every=1, warmup_frames=12, steady_steps=2)

    # Part A: exp_041a 2x2 decoupling probe on VAL_SEEDS_EXP25
    val_cfgs = {
        "Split_Resp_u9":       AaaRenderConfig(**base, unc_mode=9,  tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63),
        "Split_FixedEMA_u4":   AaaRenderConfig(**base, unc_mode=4,  tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63),
        "NoSplit_Resp_u20":    AaaRenderConfig(**base, unc_mode=20, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63),
        "NoSplit_FixedEMA_u18":AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63),
    }
    val_records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in val_cfgs}
    for idx, seed in enumerate(VAL_SEEDS_EXP25[:10]):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        thermal_guard()
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref_2k, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=960000 + seed)
        if anim:
            eng.animate_scene(0.0)
        ref_m = max(float(np.mean(ref_2k)), 1e-6)
        for mname, cfg in val_cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep_ss(eng, fam, seed, sweep, cfg, anim=anim, avg_from=avg_from, measure_f2f=True)
            val_records[mname].append({
                "seed": int(seed), "fam": fam,
                "tm_mse": float(tm_mse(hdr, ref_2k)), "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                "tm_ssim": float(tm_ssim(hdr, ref_2k)), "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                "e_ratio": float(np.mean(hdr)) / ref_m, "f2f": float(f2f), **st,
            })
    val_summary = {
        m: {k: float(np.mean([r[k] for r in rows])) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f", "gpu_only_ms")}
        for m, rows in val_records.items()
    }
    print("exp_041a 2x2 VAL summary:", json.dumps(val_summary, indent=2), flush=True)

    # Part B: exp_041 frozen arms
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        "Base_u18":               (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=127), True),
        "Base_u19":               (AaaRenderConfig(**base, unc_mode=19, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63), True),
        "PSR_u18":                (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=127 | 256), True),
        "BD_u18":                 (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=127 | 512), True),
        "PSR_BD_u18":             (AaaRenderConfig(**base, unc_mode=18, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=127 | 256 | 512), True),
        "PSR_BD_u19":             (AaaRenderConfig(**base, unc_mode=19, tau_unc=1.0, train_steps=4, train_rays=2048, fast_opts=63 | 256 | 512), True),
        "PSR_BD_T9":              (AaaRenderConfig(**base, unc_mode=18, tau_unc=0.0, train_steps=4, train_rays=2048, fast_opts=127 | 256 | 512), True),
        "ReBLUR_Fixed_MIS":       (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True, fast_opts=0), True),
        "Null_BlindZero_PSR_u18": (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=18, tau_unc=1.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False, fast_opts=127 | 256), False),
    }

    # External exp_039b 2048-spp suite FIRST so we see FireMirrorsRoom PNGs & v1/v2 e_ratio early!
    ext_manifest = json.loads((EXT_ASSETS / "manifest.json").read_text(encoding="utf-8"))
    ext_records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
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
            ref_2k, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=920000 + seed)
            ref_mean = max(float(np.mean(ref_2k)), 1e-6)
            saved_hdrs: Dict[str, np.ndarray] = {}
            for mname, (cfg, do_f2f) in cfgs.items():
                eng.reset_cache(seed + 101)
                eng.reset_temporal()
                hdr, st, f2f = run_ext_sweep_ss(eng, seed, sweep, cfg, avg_from=avg_from, measure_f2f=do_f2f)
                ext_records[mname].append({
                    "seed": seed, "fam": sname, "view": v_idx,
                    "tm_mse": float(tm_mse(hdr, ref_2k)), "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)), "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / ref_mean, "f2f": float(f2f), **st,
                })
                if sname == "FireMirrorsRoom" and v_idx in (0, 1, 2) and mname in ("Base_u18", "PSR_u18", "PSR_BD_u18"):
                    saved_hdrs[mname] = hdr
            if sname == "FireMirrorsRoom" and v_idx in (0, 1, 2):
                b18 = ext_records["Base_u18"][-1]
                p18 = ext_records["PSR_u18"][-1]
                pb18 = ext_records["PSR_BD_u18"][-1]
                save_2x2(renders_dir / f"FireMirrorsRoom_v{v_idx}_compare.png", [
                    (f"2048-spp MC Ref (v{v_idx})", ref_2k),
                    (f"Base_u18 | ssim={b18['tm_ssim']:.4f} e={b18['e_ratio']:.3f} {b18['gpu_only_ms']:.1f}ms", saved_hdrs["Base_u18"]),
                    (f"PSR_u18 | ssim={p18['tm_ssim']:.4f} e={p18['e_ratio']:.3f} {p18['gpu_only_ms']:.1f}ms", saved_hdrs["PSR_u18"]),
                    (f"PSR_BD_u18 | ssim={pb18['tm_ssim']:.4f} e={pb18['e_ratio']:.3f} {pb18['gpu_only_ms']:.1f}ms", saved_hdrs["PSR_BD_u18"]),
                ])
            b = ext_records["Base_u18"][-1]; bd = ext_records["BD_u18"][-1]; pb = ext_records["PSR_BD_u18"][-1]
            print(
                f"EXT [{shot_idx:2d}] {sname:18s} v{v_idx} | "
                f"base={b['gpu_only_ms']:.2f}/e={b['e_ratio']:.3f}/{b['tm_ssim']:.4f} "
                f"bd=e={bd['e_ratio']:.3f}/{bd['tm_ssim']:.4f} "
                f"psrbd={pb['gpu_only_ms']:.2f}/e={pb['e_ratio']:.3f}/{pb['tm_ssim']:.4f}",
                flush=True,
            )

    # Internal TEST_SEEDS_EXP25 (n=40, 48f + 10x 2048-spp)
    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    clean2048_diag: List[Dict[str, Any]] = []
    diag2k_arms = [k for k in cfgs if k != "Null_BlindZero_PSR_u18"]
    for idx, seed in enumerate(TEST_SEEDS_EXP25):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        thermal_guard()
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref_hdr, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=340000 + seed)
        ref_2k = None
        if idx < len(EXP25_FAMILIES):
            ref_2k, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=890000 + seed)
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)
        diag_2k: Dict[str, Any] = {"fam": fam, "seed": int(seed)} if ref_2k is not None else {}
        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep_ss(eng, fam, seed, sweep, cfg, anim=anim, avg_from=avg_from, measure_f2f=do_f2f)
            records[mname].append({
                "seed": int(seed), "fam": fam,
                "tm_mse": float(tm_mse(hdr, ref_hdr)), "hdr_mse": float(hdr_mse(hdr, ref_hdr)),
                "tm_ssim": float(tm_ssim(hdr, ref_hdr)), "grad_l1": float(tm_grad_l1(hdr, ref_hdr)),
                "e_ratio": float(np.mean(hdr)) / ref_mean, "f2f": float(f2f), **st,
            })
            if ref_2k is not None and mname in diag2k_arms:
                ref2k_mean = max(float(np.mean(ref_2k)), 1e-6)
                diag_2k[mname] = {
                    "tm_mse": float(tm_mse(hdr, ref_2k)), "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)), "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / ref2k_mean,
                }
        if ref_2k is not None:
            clean2048_diag.append(diag_2k)
        b = records["Base_u18"][-1]; p = records["PSR_u18"][-1]; pb = records["PSR_BD_u18"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:22s} #{seed} | "
            f"base={b['gpu_only_ms']:.2f}/{b['tm_mse']:.5f}/e={b['e_ratio']:.3f} "
            f"psr={p['gpu_only_ms']:.2f}/{p['tm_mse']:.5f} "
            f"psrbd={pb['gpu_only_ms']:.2f}/{pb['tm_mse']:.5f}/e={pb['e_ratio']:.3f}",
            flush=True,
        )

    # SkinnedArena 24f dynamic lag test
    dyn_seed, dyn_n = 34004, 24
    thermal_guard()
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    dyn_sweep = camera_sweep_frames(p0, l0, f0, n_frames=dyn_n, dx=0.14, dz=0.06)
    eng.animate_scene((dyn_n - 1) * 0.05)
    dyn_ref, _ = eng.render_pure_mc(dyn_sweep[-1][0], dyn_sweep[-1][1], fov_deg=dyn_sweep[-1][2], spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=940000 + dyn_seed)
    eng.animate_scene(0.0)
    dyn_res: Dict[str, Any] = {}
    for mname, (cfg, do_f2f) in cfgs.items():
        if mname == "Null_BlindZero_PSR_u18":
            continue
        dcfg = AaaRenderConfig(**{**cfg.__dict__, "warmup_frames": 8}) if cfg.warmup_frames > 0 else cfg
        eng.reset_cache(dyn_seed + 101)
        eng.reset_temporal()
        hdr, st, f2f = run_sweep_ss(eng, "SkinnedArena", dyn_seed, dyn_sweep, dcfg, anim=True, avg_from=12, measure_f2f=do_f2f)
        dyn_res[mname] = {
            "tm_mse": float(tm_mse(hdr, dyn_ref)), "hdr_mse": float(hdr_mse(hdr, dyn_ref)),
            "tm_ssim": float(tm_ssim(hdr, dyn_ref)), "grad_l1": float(tm_grad_l1(hdr, dyn_ref)),
            "f2f": float(f2f), **st,
        }

    def build_summary(rec_dict: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        out = {}
        for mname, rows in rec_dict.items():
            out[mname] = {
                k: summarize([r[k] for r in rows if k in r])
                for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f") + TIMING_KEYS
                if any(k in r for r in rows)
            }
            out[mname]["gpu_only_ms_med"] = float(np.median([r["gpu_only_ms"] for r in rows]))
        return out

    summary = build_summary(records)
    ext_summary = build_summary(ext_records)
    clean2048_summary = {
        m: {k: float(np.mean([d[m][k] for d in clean2048_diag])) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio")}
        for m in diag2k_arms
    }
    comparisons = [
        ("PSR_u18", "Base_u18"),
        ("BD_u18", "Base_u18"),
        ("PSR_BD_u18", "Base_u18"),
        ("PSR_BD_u19", "Base_u19"),
        ("PSR_BD_u18", "ReBLUR_Fixed_MIS"),
        ("PSR_BD_u19", "ReBLUR_Fixed_MIS"),
        ("PSR_BD_T9", "ReBLUR_Fixed_MIS"),
        ("PSR_BD_u18", "Null_BlindZero_PSR_u18"),
    ]
    paired: Dict[str, Any] = {}
    for a, b in comparisons:
        paired[f"{a} - {b}"] = {
            k: paired_family_bootstrap(records[a], records[b], k, lower_is_better=lib)
            for k, lib in (("gpu_only_ms", True), ("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("e_ratio", True))
        }
    paired_ext: Dict[str, Any] = {}
    for a, b in comparisons:
        paired_ext[f"{a} - {b}"] = {
            k: paired_family_bootstrap(ext_records[a], ext_records[b], k, lower_is_better=lib)
            for k, lib in (("gpu_only_ms", True), ("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("e_ratio", True))
        }

    gpu_env_end = query_gpu_env()
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=[int(s) for s in TEST_SEEDS_EXP25],
        tuning_seeds=[int(s) for s in VAL_SEEDS_EXP25[:10]],
        config={"resolution": [w, h], "n_frames": n_frames, "avg_from": avg_from, "ref_spp": ref_spp, "ref_bounces": ref_bounces, "configs_tuned": 0, "ext_shots": shot_idx},
        command="python -u scripts/run_exp041.py",
        repo_root=ROOT,
    )
    write_results(out_dir / "paired_analysis.json", {"internal": paired, "external": paired_ext}, meta)
    write_results(out_dir / "results.json", {
        "elapsed_s": float(time.perf_counter() - t_start),
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "val_2x2_summary": val_summary,
        "val_2x2_records": val_records,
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
            f"{m:24s} | gpu={s['gpu_only_ms']['mean']:5.2f} tm={s['tm_mse']['mean']:.5f} hdr={s['hdr_mse']['mean']:.4f} "
            f"ssim={s['tm_ssim']['mean']:.4f} grad={s['grad_l1']['mean']:.5f} e={s['e_ratio']['mean']:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
