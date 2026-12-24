"""Frozen benchmark for exp_042_path_b_nvc (Path B Online Neural Visibility Cache).

Part 1 (--val-only / smoke): Checks numerical stability, visual renders (FireMirrorsRoom v0, CyberHallPBR,
CrytekSponza), and measures PathB_NVC_Both shadow keep-rate on VAL_SEEDS_EXP25[:4] to freeze p_uni.

Part 2 (frozen test): Benchmarks all 10 arms on TEST_SEEDS_EXP25 (n=40 x 48f + 10x 2048-spp),
SkinnedArena 24f dynamic test, and exp_039b external 2048-spp suite (n=20 x 48f), all under
true-mirror GGX (fast_opts & 1024, alpha_min=0.001f).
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

EXP_ID = "exp_042_path_b_nvc"
EXT_ASSETS = ROOT / "assets" / "benchmarks" / "external_exp039b"
NVC_KEYS = TIMING_KEYS + ("nvc_rs_traced", "nvc_rs_active", "nvc_sh_traced", "nvc_sh_active")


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


def run_sweep_nvc(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    anim: bool = False,
    avg_from: int = 32,
    measure_f2f: bool = False,
    is_ext: bool = False,
) -> Tuple[np.ndarray, Dict[str, float], float]:
    kw = cfg.as_kwargs()
    acc = {k: [] for k in NVC_KEYS}
    hdr = None
    prev_tm = None
    f2fs: List[float] = []
    for fi, (cp, cl, cf) in enumerate(sweep):
        if anim and not is_ext:
            eng.animate_scene(fi * 0.05)
        fseed = seed + fi * 17
        hdr, info = eng.render_frame(cp, cl, fov_deg=cf, seed=fseed, **kw)
        if fi >= avg_from:
            for k in NVC_KEYS:
                acc[k].append(float(info.get(k, 0.0)))
            if measure_f2f:
                tm = np.clip(hdr / (1.0 + np.maximum(hdr, 0.0)), 0.0, 1.0)
                if prev_tm is not None:
                    f2fs.append(float(tm_f2f_diff(prev_tm, tm)))
                prev_tm = tm
    st = {k: float(np.mean(v)) if v else 0.0 for k, v in acc.items()}
    st["rs_keep_frac"] = st["nvc_rs_traced"] / max(st["nvc_rs_active"], 1.0) if st["nvc_rs_active"] > 0 else 1.0
    st["sh_keep_frac"] = st["nvc_sh_traced"] / max(st["nvc_sh_active"], 1.0) if st["nvc_sh_active"] > 0 else 1.0
    return hdr, st, (float(np.mean(f2fs)) if f2fs else 0.0)


def run_dyn24(eng: nlo_rs.RustAaaGiEngine, seed: int, cfg: AaaRenderConfig, w: int, h: int) -> float:
    eng.set_preset("SkinnedArena", seed=seed, width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    sweep = camera_sweep_frames(p0, l0, f0, n_frames=24, dx=0.18, dz=0.08)
    eng.animate_scene(23 * 0.05)
    eng.set_ggx_alpha_min(0.001)
    ref, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=512, max_bounces=6, use_alias_table=True, seed=940000 + seed)
    eng.animate_scene(0.0)
    eng.reset_cache(seed + 101)
    eng.reset_temporal()
    hdr, _, _ = run_sweep_nvc(eng, "SkinnedArena", seed, sweep, cfg, anim=True, avg_from=16)
    return float(tm_mse(hdr, ref))


def make_cfgs(p_uni: float) -> Dict[str, Tuple[AaaRenderConfig, bool]]:
    base = dict(
        gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
        lr=0.016, ema_decay=0.86, profile_stages=True,
        train_every=1, warmup_frames=12, steady_steps=2, train_steps=4, train_rays=2048,
        unc_mode=18, tau_unc=1.0, fast_opts=127 | 1024,
    )
    return {
        "PathA_u18_Base":       (AaaRenderConfig(**base, nvc_mode=0, nvc_p_uni=1.0), True),
        "PathA_u18_CompactRS":  (AaaRenderConfig(**base, nvc_mode=1, nvc_p_uni=1.0), True),
        "PathB_NVC_RS":         (AaaRenderConfig(**base, nvc_mode=2, nvc_p_uni=p_uni), True),
        "PathB_NVC_Both":       (AaaRenderConfig(**base, nvc_mode=3, nvc_p_uni=p_uni), True),
        "PathB_NVC_T9":         (AaaRenderConfig(**{**base, "tau_unc": 0.0}, nvc_mode=3, nvc_p_uni=p_uni), True),
        "Null_NVC_UniformSkip": (AaaRenderConfig(**base, nvc_mode=4, nvc_p_uni=p_uni), True),
        "Null_NVC_Untrained":   (AaaRenderConfig(**base, nvc_mode=5, nvc_p_uni=p_uni), True),
        "Null_NVC_HashOnly":    (AaaRenderConfig(**base, nvc_mode=6, nvc_p_uni=p_uni), True),
        "ReBLUR_Fixed_MIS":     (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True, fast_opts=1024, nvc_mode=0), True),
        "Null_BlindZero_u18":   (AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=18, tau_unc=1.0, blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False, fast_opts=127 | 1024, nvc_mode=0), False),
    }


def main() -> None:
    smoke_only = "--smoke" in sys.argv
    p_uni_arg = None
    for a in sys.argv[1:]:
        if a.startswith("--p-uni="):
            p_uni_arg = float(a.split("=", 1)[1])

    out_dir = ROOT / "results" / EXP_ID
    renders_dir = out_dir / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    pre_meta = build_meta(
        EXP_ID,
        seeds=[int(s) for s in TEST_SEEDS_EXP25],
        tuning_seeds=[int(s) for s in VAL_SEEDS_EXP25[:4]],
        config={"preflight": True},
        command=" ".join(sys.argv),
        repo_root=ROOT,
    )
    pre_probs = validate_meta(pre_meta)
    if pre_probs:
        raise ValueError("Preflight meta validation failed: " + "; ".join(pre_probs))

    w, h, n_frames, avg_from, ref_spp, ref_bounces = 1280, 720, 48, 32, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} (smoke={smoke_only})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)

    # Step 1: Smoke + VAL keep-rate calibration on VAL_SEEDS_EXP25[:4] to freeze p_uni
    val_keeps_rs: List[float] = []
    val_keeps_sh: List[float] = []
    val_log: List[Dict[str, Any]] = []
    if p_uni_arg is None or smoke_only:
        cfg_p = make_cfgs(0.5)["PathB_NVC_Both"][0]
        cfg_a = make_cfgs(0.5)["PathA_u18_CompactRS"][0]
        cfg_u = make_cfgs(0.5)["Null_NVC_HashOnly"][0]
        for idx, seed in enumerate(VAL_SEEDS_EXP25[:4]):
            fam = EXP25_FAMILIES[idx]
            eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
            p0, l0, f0 = eng.default_camera()
            sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
            eng.set_ggx_alpha_min(0.001)
            ref, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=512 if not smoke_only else 256, max_bounces=ref_bounces, use_alias_table=True, seed=950000 + seed)
            eng.reset_cache(seed + 101); eng.reset_temporal()
            h_a, st_a, _ = run_sweep_nvc(eng, fam, seed, sweep, cfg_a, avg_from=avg_from)
            eng.reset_cache(seed + 101); eng.reset_temporal()
            h_b, st_b, _ = run_sweep_nvc(eng, fam, seed, sweep, cfg_p, avg_from=avg_from)
            eng.reset_cache(seed + 101); eng.reset_temporal()
            h_h, st_h, _ = run_sweep_nvc(eng, fam, seed, sweep, cfg_u, avg_from=avg_from)
            bad = int(np.sum(~np.isfinite(h_b)) + np.sum(~np.isfinite(h_h)))
            val_keeps_rs.append(st_b["rs_keep_frac"])
            val_keeps_sh.append(st_b["sh_keep_frac"])
            row = {
                "fam": fam, "seed": int(seed), "non_finite": bad,
                "a_ms": st_a["gpu_only_ms"], "b_ms": st_b["gpu_only_ms"], "h_ms": st_h["gpu_only_ms"],
                "a_tm": float(tm_mse(h_a, ref)), "b_tm": float(tm_mse(h_b, ref)), "h_tm": float(tm_mse(h_h, ref)),
                "a_ssim": float(tm_ssim(h_a, ref)), "b_ssim": float(tm_ssim(h_b, ref)),
                "b_rs_keep": st_b["rs_keep_frac"], "b_sh_keep": st_b["sh_keep_frac"],
                "h_rs_keep": st_h["rs_keep_frac"], "h_sh_keep": st_h["sh_keep_frac"],
                "a_rs_act": st_a["nvc_rs_active"], "b_sh_act": st_b["nvc_sh_active"],
            }
            val_log.append(row)
            print(f"  VAL {fam}: A={row['a_ms']:.2f}ms(tm={row['a_tm']:.5f}) B={row['b_ms']:.2f}ms(tm={row['b_tm']:.5f}, rs_k={row['b_rs_keep']:.3f}, sh_k={row['b_sh_keep']:.3f}) H={row['h_ms']:.2f}ms(tm={row['h_tm']:.5f}, rs_k={row['h_rs_keep']:.3f}) nf={bad}", flush=True)
            if idx == 0 or smoke_only and fam == "CrytekSponza":
                save_2x2(renders_dir / f"smoke_{fam}_nvc.png", [
                    (f"Ref MC ({fam})", ref),
                    (f"PathA_CompactRS | {row['a_ms']:.1f}ms ssim={row['a_ssim']:.4f}", h_a),
                    (f"PathB_NVC_Both | {row['b_ms']:.1f}ms ssim={row['b_ssim']:.4f} rs={row['b_rs_keep']:.2f}", h_b),
                    (f"HashOnly_NVC | {row['h_ms']:.1f}ms tm={row['h_tm']:.5f} rs={row['h_rs_keep']:.2f}", h_h),
                ])
        # Also smoke FireMirrorsRoom v0 (!has_godrays -> true compacted rs_vk!)
        ext_m = json.loads((EXT_ASSETS / "manifest.json").read_text(encoding="utf-8"))
        sc = next(s for s in ext_m["scenes"] if s["name"] == "FireMirrorsRoom")
        view = sc["views"][0]; env = sc["env"]
        eng.load_obj_file(str(EXT_ASSETS / sc["obj"]), width=w, height=h, seed=39000, use_vk_hw_rt=True)
        eng.set_env_sun(env["sun_dir"], env["sun_rad"], sun_cos_half=env["sun_cos_half"], sky_horizon=env["sky_horizon"], sky_zenith=env["sky_zenith"], fog_sigma_t=env["fog_sigma_t"])
        sw_fm = camera_sweep_frames(view["pos"], view["look"], view["fov"], n_frames=n_frames, dx=0.10, dz=0.04)
        eng.set_ggx_alpha_min(0.001)
        ref_fm, _ = eng.render_pure_mc(sw_fm[-1][0], sw_fm[-1][1], fov_deg=sw_fm[-1][2], spp=256 if smoke_only else 512, max_bounces=ref_bounces, use_alias_table=True, seed=920000 + 39000)
        eng.reset_cache(39101); eng.reset_temporal()
        h_a, st_a, _ = run_sweep_nvc(eng, "FireMirrorsRoom", 39000, sw_fm, cfg_a, avg_from=avg_from, is_ext=True)
        eng.reset_cache(39101); eng.reset_temporal()
        h_b, st_b, _ = run_sweep_nvc(eng, "FireMirrorsRoom", 39000, sw_fm, cfg_p, avg_from=avg_from, is_ext=True)
        eng.reset_cache(39101); eng.reset_temporal()
        h_h, st_h, _ = run_sweep_nvc(eng, "FireMirrorsRoom", 39000, sw_fm, cfg_u, avg_from=avg_from, is_ext=True)
        print(f"  SMOKE FireMirrorsRoom: A={st_a['gpu_only_ms']:.2f}ms(tm={tm_mse(h_a,ref_fm):.5f}) B={st_b['gpu_only_ms']:.2f}ms(tm={tm_mse(h_b,ref_fm):.5f}, rs_k={st_b['rs_keep_frac']:.3f}, sh_k={st_b['sh_keep_frac']:.3f}) H={st_h['gpu_only_ms']:.2f}ms(tm={tm_mse(h_h,ref_fm):.5f})", flush=True)
        save_2x2(renders_dir / "smoke_FireMirrorsRoom_nvc.png", [
            ("Ref MC (FireMirrors v0)", ref_fm),
            (f"PathA_CompactRS | {st_a['gpu_only_ms']:.1f}ms ssim={tm_ssim(h_a,ref_fm):.4f}", h_a),
            (f"PathB_NVC_Both | {st_b['gpu_only_ms']:.1f}ms ssim={tm_ssim(h_b,ref_fm):.4f} rs={st_b['rs_keep_frac']:.2f}", h_b),
            (f"HashOnly_NVC | {st_h['gpu_only_ms']:.1f}ms ssim={tm_ssim(h_h,ref_fm):.4f} rs={st_h['rs_keep_frac']:.2f}", h_h),
        ])
        if smoke_only:
            return
        p_uni = float(np.clip(np.mean(val_keeps_rs + val_keeps_sh), 0.30, 0.95))
    else:
        p_uni = float(p_uni_arg)

    print(f"Frozen Null_NVC_UniformSkip p_uni = {p_uni:.4f}", flush=True)
    cfgs = make_cfgs(p_uni)

    # Step 2: Internal EXP25 frozen suite (n=40 x 48f + 10x 2048-spp)
    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    records_2k: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    bad_count = 0
    for idx, seed in enumerate(TEST_SEEDS_EXP25):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        thermal_guard()
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        eng.set_ggx_alpha_min(0.001)
        ref_512, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=900000 + seed)
        ref_2k = None
        if idx < 10:
            ref_2k, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=960000 + seed)
        if anim:
            eng.animate_scene(0.0)
        ref_m = max(float(np.mean(ref_512)), 1e-6)
        saved_hdrs: Dict[str, np.ndarray] = {}
        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep_nvc(eng, fam, seed, sweep, cfg, anim=anim, avg_from=avg_from, measure_f2f=do_f2f)
            bad_count += int(np.sum(~np.isfinite(hdr)))
            records[mname].append({
                "seed": int(seed), "fam": fam,
                "tm_mse": float(tm_mse(hdr, ref_512)), "hdr_mse": float(hdr_mse(hdr, ref_512)),
                "tm_ssim": float(tm_ssim(hdr, ref_512)), "grad_l1": float(tm_grad_l1(hdr, ref_512)),
                "e_ratio": float(np.mean(hdr)) / ref_m, "f2f": float(f2f), **st,
            })
            if ref_2k is not None:
                r2m = max(float(np.mean(ref_2k)), 1e-6)
                records_2k[mname].append({
                    "seed": int(seed), "fam": fam,
                    "tm_mse": float(tm_mse(hdr, ref_2k)), "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)), "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / r2m,
                })
                if fam in ("CrytekSponza", "CyberHallPBR") and mname in ("PathA_u18_CompactRS", "PathB_NVC_Both", "ReBLUR_Fixed_MIS"):
                    saved_hdrs[mname] = hdr
        if ref_2k is not None and fam in ("CrytekSponza", "CyberHallPBR"):
            ra = records_2k["PathA_u18_CompactRS"][-1]; rb = records_2k["PathB_NVC_Both"][-1]; rm = records_2k["ReBLUR_Fixed_MIS"][-1]
            save_2x2(renders_dir / f"{fam}_nvc_2k.png", [
                (f"TrueRef 2048-spp ({fam})", ref_2k),
                (f"PathA_CompactRS | ssim={ra['tm_ssim']:.4f} {records['PathA_u18_CompactRS'][-1]['gpu_only_ms']:.1f}ms", saved_hdrs["PathA_u18_CompactRS"]),
                (f"PathB_NVC_Both | ssim={rb['tm_ssim']:.4f} {records['PathB_NVC_Both'][-1]['gpu_only_ms']:.1f}ms", saved_hdrs["PathB_NVC_Both"]),
                (f"ReBLUR_m17 | ssim={rm['tm_ssim']:.4f} {records['ReBLUR_Fixed_MIS'][-1]['gpu_only_ms']:.1f}ms", saved_hdrs["ReBLUR_Fixed_MIS"]),
            ])
        if (idx + 1) % 5 == 0 or idx == 0:
            print(f"  INT [{idx+1}/{len(TEST_SEEDS_EXP25)}] {fam}: A={records['PathA_u18_CompactRS'][-1]['gpu_only_ms']:.2f}ms B={records['PathB_NVC_Both'][-1]['gpu_only_ms']:.2f}ms(rs_k={records['PathB_NVC_Both'][-1]['rs_keep_frac']:.2f},sh_k={records['PathB_NVC_Both'][-1]['sh_keep_frac']:.2f}) T9={records['PathB_NVC_T9'][-1]['gpu_only_ms']:.2f}ms", flush=True)

    # Step 3: SkinnedArena 24f dynamic lag test
    dyn24: Dict[str, float] = {}
    for mname in ("PathA_u18_CompactRS", "PathB_NVC_RS", "PathB_NVC_Both", "PathB_NVC_T9", "Null_NVC_UniformSkip", "Null_NVC_HashOnly", "ReBLUR_Fixed_MIS"):
        dyn24[mname] = run_dyn24(eng, 34004, cfgs[mname][0], w, h)
    print("Dyn24f:", json.dumps(dyn24, indent=2), flush=True)

    # Step 4: External exp_039b 2048-spp suite (n=20 x 48f)
    ext_manifest = json.loads((EXT_ASSETS / "manifest.json").read_text(encoding="utf-8"))
    ext_records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    shot_idx = 0
    for sc in ext_manifest["scenes"]:
        sname = sc["name"]; obj_path = EXT_ASSETS / sc["obj"]; env = sc["env"]
        for v_idx, view in enumerate(sc["views"]):
            seed = 39000 + shot_idx; shot_idx += 1
            thermal_guard()
            eng.load_obj_file(str(obj_path), width=w, height=h, seed=seed, use_vk_hw_rt=True)
            eng.set_env_sun(env["sun_dir"], env["sun_rad"], sun_cos_half=env["sun_cos_half"], sky_horizon=env["sky_horizon"], sky_zenith=env["sky_zenith"], fog_sigma_t=env["fog_sigma_t"])
            sweep = camera_sweep_frames(view["pos"], view["look"], view["fov"], n_frames=n_frames, dx=0.10, dz=0.04)
            eng.set_ggx_alpha_min(0.001)
            ref_2k, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=2048, max_bounces=ref_bounces, use_alias_table=True, seed=920000 + seed)
            ref_m = max(float(np.mean(ref_2k)), 1e-6)
            for mname, (cfg, do_f2f) in cfgs.items():
                eng.reset_cache(seed + 101); eng.reset_temporal()
                hdr, st, f2f = run_sweep_nvc(eng, sname, seed, sweep, cfg, avg_from=avg_from, measure_f2f=do_f2f, is_ext=True)
                bad_count += int(np.sum(~np.isfinite(hdr)))
                ext_records[mname].append({
                    "seed": seed, "fam": sname, "view": v_idx,
                    "tm_mse": float(tm_mse(hdr, ref_2k)), "hdr_mse": float(hdr_mse(hdr, ref_2k)),
                    "tm_ssim": float(tm_ssim(hdr, ref_2k)), "grad_l1": float(tm_grad_l1(hdr, ref_2k)),
                    "e_ratio": float(np.mean(hdr)) / ref_m, "f2f": float(f2f), **st,
                })
            if (shot_idx) % 5 == 0:
                print(f"  EXT [{shot_idx}/20] {sname} v{v_idx}: A={ext_records['PathA_u18_CompactRS'][-1]['gpu_only_ms']:.2f}ms B={ext_records['PathB_NVC_Both'][-1]['gpu_only_ms']:.2f}ms(rs_k={ext_records['PathB_NVC_Both'][-1]['rs_keep_frac']:.2f},sh_k={ext_records['PathB_NVC_Both'][-1]['sh_keep_frac']:.2f})", flush=True)

    summary = {m: {k: summarize([r[k] for r in rows]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f", "gpu_only_ms", "rs_keep_frac", "sh_keep_frac", "restir_ms", "nrc_train_ms", "nrc_eval_ms")} for m, rows in records.items()}
    summary_2k = {m: {k: float(np.mean([r[k] for r in rows])) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio")} for m, rows in records_2k.items()}
    summary_ext = {m: {k: summarize([r[k] for r in rows]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio", "f2f", "gpu_only_ms", "rs_keep_frac", "sh_keep_frac")} for m, rows in ext_records.items()}

    def pair_set(recs: Dict[str, List[Dict[str, Any]]], a: str, b: str) -> Dict[str, Any]:
        return {k: paired_family_bootstrap(recs[a], recs[b], k, lb) for k, lb in [("tm_mse", True), ("hdr_mse", True), ("tm_ssim", False), ("grad_l1", True), ("gpu_only_ms", True)]}

    paired = {
        "CompactRS_vs_Base": pair_set(records, "PathA_u18_CompactRS", "PathA_u18_Base"),
        "NVC_RS_vs_CompactRS": pair_set(records, "PathB_NVC_RS", "PathA_u18_CompactRS"),
        "NVC_Both_vs_CompactRS": pair_set(records, "PathB_NVC_Both", "PathA_u18_CompactRS"),
        "NVC_Both_vs_UniformSkip": pair_set(records, "PathB_NVC_Both", "Null_NVC_UniformSkip"),
        "NVC_Both_vs_Untrained": pair_set(records, "PathB_NVC_Both", "Null_NVC_Untrained"),
        "NVC_Both_vs_HashOnly": pair_set(records, "PathB_NVC_Both", "Null_NVC_HashOnly"),
        "NVC_Both_vs_ReBLUR": pair_set(records, "PathB_NVC_Both", "ReBLUR_Fixed_MIS"),
        "NVC_Both_vs_BlindZero": pair_set(records, "PathB_NVC_Both", "Null_BlindZero_u18"),
        "NVC_T9_vs_ReBLUR": pair_set(records, "PathB_NVC_T9", "ReBLUR_Fixed_MIS"),
    }
    paired_ext = {
        "NVC_Both_vs_CompactRS": pair_set(ext_records, "PathB_NVC_Both", "PathA_u18_CompactRS"),
        "NVC_Both_vs_UniformSkip": pair_set(ext_records, "PathB_NVC_Both", "Null_NVC_UniformSkip"),
        "NVC_Both_vs_HashOnly": pair_set(ext_records, "PathB_NVC_Both", "Null_NVC_HashOnly"),
        "NVC_Both_vs_ReBLUR": pair_set(ext_records, "PathB_NVC_Both", "ReBLUR_Fixed_MIS"),
        "NVC_T9_vs_ReBLUR": pair_set(ext_records, "PathB_NVC_T9", "ReBLUR_Fixed_MIS"),
    }

    gpu_env_end = query_gpu_env()
    meta = build_meta(
        exp_id=EXP_ID,
        seeds=[int(s) for s in TEST_SEEDS_EXP25],
        tuning_seeds=[int(s) for s in VAL_SEEDS_EXP25[:4]],
        config={"w": w, "h": h, "n_frames": n_frames, "avg_from": avg_from, "ref_spp": ref_spp, "ref_bounces": ref_bounces, "p_uni": p_uni, "p_min": 0.30, "alpha_min": 0.001},
        command=" ".join(sys.argv),
        repo_root=ROOT,
    )
    write_results(out_dir / "paired_analysis.json", {"internal": paired, "external": paired_ext}, meta)
    write_results(out_dir / "results.json", {
        "elapsed_s": float(time.perf_counter() - t_start),
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "non_finite_count": bad_count,
        "p_uni": p_uni,
        "val_log": val_log,
        "dyn24": dyn24,
        "summary": summary,
        "summary_2k": summary_2k,
        "summary_ext": summary_ext,
        "records": records,
        "records_2k": records_2k,
        "ext_records": ext_records,
    }, meta)
    print(f"Finished {EXP_ID} in {time.perf_counter() - t_start:.1f}s | non-finite={bad_count}", flush=True)


if __name__ == "__main__":
    main()
