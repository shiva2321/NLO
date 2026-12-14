"""Frozen held-out evaluation for exp_015_nbsrf_hwrt_gi (TEST_SEEDS_EXP15 = 13000..13027, n=28).

Evaluates at 1280x720 (720p) against converged 512-spp unbiased Pure MC references across 7 scene families
(including official Crytek Sponza 262K tris, Stanford Bunny + Utah Teapot 149K tris, and 1.01M-tri InstancedColonnade1M):
  1. N-BSRF_Unified_HWRT (Dual-Head N-BSRF + Uncertainty Gate + Dual SVGF + Zero-Copy Vulkan VK_KHR_ray_query HW RT)
  2. N-BSRF_SW_TLAS      (Exact same Dual-Head N-BSRF + Uncertainty Gate on CUDA SW TLAS — isolates HW RT speedup)
  3. N-BSRF_FullSpec     (Dual-Head N-BSRF with tau_unc=0 — isolates Dual-Head vs Single-Head quality)
  4. SingleHead_NRC_Split(exp_014 SplitLobe baseline)
  5. SingleHead_NRC_ZeroInd (Müller-style 0-ray baseline)
  6. ReSTIR_GI           (Ouyang et al. 2021-style spatiotemporal indirect resampling baseline)
  7. PureMC_1spp & PureMC_EqualTime (unbiased MC baselines)
  8. 5 Mandatory Null Controls: Null_NoNRC, Null_Untrained, Null_BlindZero, Null_StaticWrong, Null_RandomRayDrop
Plus:
  - Specular Uncertainty Correlation & Calibration Audit (Pearson r between sigma_spec and |L_pred - L_ref|)
  - 1920x1080 (1080p) Real-Time Throughput Table (Unified HW RT vs SW TLAS)
  - 6cm Thin-Wall Anti-Leak Verification & Zero-Copy CUDA->Vulkan Interop Check
  - 7-row visual showcase board (results/exp_015_nbsrf_hwrt_gi/exp015_official_showcase.png)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta
from nlo.game_gi import (
    EXP15_FAMILIES,
    TEST_SEEDS_EXP15,
    VAL_SEEDS_EXP15,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    hdr_rel_l2,
    tm_mse,
    tm_ssim,
)


def summarize(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * sd / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_seed": [float(v) for v in arr],
    }


def run_sequence(
    eng: "nlo_rs.RustAaaGiEngine",
    fam: str,
    seed: int,
    w: int,
    h: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    reset_cache_only: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if reset_cache_only:
        eng.reset_cache(seed)
    else:
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=cfg.use_hwrt)

    stage_keys = (
        "gbuf_ms",
        "restir_ms",
        "nrc_train_ms",
        "nrc_eval_ms",
        "svgf_ms",
        "total_ms",
        "glossy_rays_skipped",
        "glossy_rays_traced",
    )
    acc: Dict[str, List[float]] = {k: [] for k in stage_keys}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
            eng.animate_scene(fi * 0.05)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 37 + fi, **cfg.as_kwargs())
        if fi >= len(sweep) // 2:
            for k in stage_keys:
                acc[k].append(float(st[k]))
        last_hdr = hdr
    avg = {k: float(np.mean(v)) for k, v in acc.items()}
    return last_hdr, avg


def build_showcase_png(
    panels: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]],
    out_path: Path,
) -> None:
    """Create a 7-row x 5-col comparison board:
    PureMC 1spp | ReSTIR GI | SingleHead SplitLobe | N-BSRF + Unified HW RT | Ref 512spp
    """
    tw, th = 420, 236
    header_h = 34
    row_h = th + header_h
    cols = 5
    canvas = Image.new("RGB", (tw * cols, row_h * len(panels) + 40), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    col_titles = [
        "Pure MC 1-spp (Unbiased Noisy)",
        "ReSTIR GI Baseline (Ouyang'21)",
        "Single-Head SplitLobe (exp_014)",
        "N-BSRF + Unified Vulkan HW RT (Ours)",
        "Converged 512-spp Reference",
    ]
    for ci, ct in enumerate(col_titles):
        draw.text((ci * tw + 12, 11), ct, fill=(235, 240, 248))

    for ri, (fam, mc1, rgi_hdr, single_hdr, hw_hdr, ref_hdr, info) in enumerate(panels):
        y0 = 40 + ri * row_h
        banner = (
            f"{fam} ({int(info['eff_tris']):,} tris) | "
            f"Ours(HW-RT): tmMSE={info['hw_mse']:.5f}, SSIM={info['hw_ssim']:.3f}, "
            f"{info['hw_fps']:.1f} FPS (vs SW {info['sw_fps']:.1f}) | "
            f"SingleHead={info['single_mse']:.5f} | ReSTIR_GI={info['rgi_mse']:.5f} | PureMC1={info['mc1_mse']:.5f}"
        )
        draw.rectangle([0, y0, tw * cols, y0 + header_h], fill=(26, 30, 38))
        draw.text((12, y0 + 9), banner, fill=(130, 224, 255))
        for ci, img_hdr in enumerate((mc1, rgi_hdr, single_hdr, hw_hdr, ref_hdr)):
            srgb = aces_tonemap(img_hdr, exposure=1.0)
            im = Image.fromarray(srgb).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (ci * tw, y0 + header_h))
    canvas.save(out_path)


def main() -> None:
    out_dir = ROOT / "results" / "exp_015_nbsrf_hwrt_gi"
    tuning_path = out_dir / "tuning_log.json"
    if not tuning_path.exists():
        raise FileNotFoundError(f"Missing {tuning_path}; run scripts/tune_exp015_nbsrf.py first.")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    sel = tuning["selected_config"]

    assert set(VAL_SEEDS_EXP15).isdisjoint(set(TEST_SEEDS_EXP15)), "Seed leakage between val and test!"

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    eng = nlo_rs.RustAaaGiEngine(0)

    # Lock GPU boost clocks before timing
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_EXP15[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    wcfg = AaaRenderConfig(gi_mode=4, tau_unc=float(sel["tau_unc"]), use_hwrt=True, profile_stages=False)
    for k in range(10):
        eng.render_frame(wp, wl, fov_deg=wf, seed=700 + k, **wcfg.as_kwargs())

    base_kw = dict(
        train_steps=int(sel["train_steps"]),
        train_rays=int(sel["train_rays"]),
        lr=float(sel["lr"]),
        ema_decay=float(sel["ema_decay"]),
        use_restir=True,
        use_alias_table=True,
        use_fp16_wmma=True,
        dual_lobe=True,
        use_svgf=True,
        use_nrc=True,
        profile_stages=True,
    )
    tau_unc = float(sel["tau_unc"])

    cfg_nbsrf_hw = AaaRenderConfig(gi_mode=4, tau_unc=tau_unc, unc_mode=0, use_hwrt=True, **base_kw)
    cfg_nbsrf_sw = AaaRenderConfig(gi_mode=4, tau_unc=tau_unc, unc_mode=0, use_hwrt=False, **base_kw)
    cfg_nbsrf_full = AaaRenderConfig(gi_mode=5, tau_unc=0.0, unc_mode=0, use_hwrt=False, **base_kw)
    cfg_single = AaaRenderConfig(gi_mode=2, use_hwrt=False, **base_kw)
    cfg_zero = AaaRenderConfig(gi_mode=0, use_hwrt=False, **base_kw)
    cfg_restir_gi = AaaRenderConfig(gi_mode=3, use_hwrt=False, **base_kw)

    # Mandatory null controls
    cfg_nonrc = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "use_nrc": False, "train_steps": 0, "profile_stages": False})
    cfg_untrained = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "train_steps": 0, "profile_stages": False})
    cfg_blind = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "blind_zero": True, "profile_stages": False})

    methods = [
        "N-BSRF_Unified_HWRT",
        "N-BSRF_SW_TLAS",
        "N-BSRF_FullSpec",
        "SingleHead_NRC_Split",
        "SingleHead_NRC_ZeroInd",
        "ReSTIR_GI",
        "PureMC_1spp",
        "PureMC_EqualTime",
        "Null_NoNRC",
        "Null_Untrained",
        "Null_BlindZero",
        "Null_StaticWrong",
        "Null_RandomRayDrop",
    ]
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "hdr_mse": [], "hdr_rel_l2": [], "tm_ssim": [], "total_ms": []}
        for m in methods
    }
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {k: [] for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")}
        for m in ("N-BSRF_Unified_HWRT", "N-BSRF_SW_TLAS", "SingleHead_NRC_Split", "ReSTIR_GI")
    }
    per_family: Dict[str, Dict[str, List[float]]] = {
        fam: {
            "hw_tm_mse": [], "sw_tm_mse": [], "full_tm_mse": [], "single_tm_mse": [],
            "zero_tm_mse": [], "rgi_tm_mse": [], "rand_tm_mse": [], "eq_tm_mse": [],
            "hw_ssim": [], "single_ssim": [], "rgi_ssim": [], "eq_ssim": [],
            "hw_ms": [], "sw_ms": [], "single_ms": [], "rgi_ms": [],
            "glossy_skip_frac": [],
        }
        for fam in EXP15_FAMILIES
    }
    unc_corrs: List[float] = []
    unc_low_errs: List[float] = []
    unc_high_errs: List[float] = []

    showcase_panels = []
    t_start = time.perf_counter()

    print(f"=== Running Frozen exp_015_nbsrf_hwrt_gi ({len(TEST_SEEDS_EXP15)} test seeds @ {w}x{h}, Ref={ref_spp} spp) ===")
    for idx, seed in enumerate(TEST_SEEDS_EXP15):
        fam = EXP15_FAMILIES[idx % len(EXP15_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        eff_tris = eng.effective_tri_count()
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        # 1. Converged 512-spp unbiased reference at final frame
        if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, ref_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=8, seed=200000 + seed)

        # 2. Primary Methods + Baselines on identical scene/camera sweep
        # Reset scene geometry cleanly before running time-dependent sweep if SkinnedArena/Sponza/Bunny
        need_re_gen = fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")

        hw_hdr, hw_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_nbsrf_hw, reset_cache_only=not need_re_gen)
        # Measure uncertainty correlation against 512-spp ref on glossy pixels where sigma > 0
        unc_map = eng.read_uncertainty_map()
        sig_flat = unc_map[..., 3].reshape(-1)
        g_mask = sig_flat > 1e-4
        if np.sum(g_mask) >= 64:
            # Specular pixel local error vs converged ref (using N-BSRF final HDR vs ref HDR)
            pix_err = np.mean(np.abs(np.log1p(np.maximum(hw_hdr, 0.0)) - np.log1p(np.maximum(ref_hdr, 0.0))), axis=2).reshape(-1)
            sg = sig_flat[g_mask]
            eg = pix_err[g_mask]
            if np.std(sg) > 1e-6 and np.std(eg) > 1e-6:
                corr = float(np.corrcoef(sg, eg)[0, 1])
                if np.isfinite(corr):
                    unc_corrs.append(corr)
                med = float(np.median(sg))
                unc_low_errs.append(float(np.mean(eg[sg <= med])))
                unc_high_errs.append(float(np.mean(eg[sg > med])))

        sw_hdr, sw_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_nbsrf_sw, reset_cache_only=not need_re_gen)
        full_hdr, full_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_nbsrf_full, reset_cache_only=not need_re_gen)
        single_hdr, single_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_single, reset_cache_only=not need_re_gen)
        zero_hdr, zero_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_zero, reset_cache_only=not need_re_gen)
        rgi_hdr, rgi_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_restir_gi, reset_cache_only=not need_re_gen)

        # Ray-budget-matched RandomRayDrop null control using exact observed skip fraction from hw_st!
        sk_obs = hw_st["glossy_rays_skipped"]
        tr_obs = hw_st["glossy_rays_traced"]
        drop_frac = (sk_obs / (sk_obs + tr_obs)) if (sk_obs + tr_obs) > 0.0 else 0.0
        cfg_rand = AaaRenderConfig(gi_mode=4, tau_unc=float(drop_frac), unc_mode=2, use_hwrt=False, **base_kw)
        rand_hdr, rand_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_rand, reset_cache_only=not need_re_gen)

        # Null controls: NoNRC, Untrained, BlindZero, StaticWrong
        nonrc_hdr, nonrc_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_nonrc, reset_cache_only=not need_re_gen)
        untr_hdr, untr_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_untrained, reset_cache_only=not need_re_gen)
        blind_hdr, blind_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_blind, reset_cache_only=not need_re_gen)

        # StaticWrong: train on mismatched dim/cyan lighting, then freeze & apply to true lighting
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=False)
        eng.update_lighting(light_scale=0.1, sun_scale=0.1, color_tint=[0.2, 0.8, 1.5])
        for fi, (cp, cl, cf) in enumerate(sweep[:10]):
            if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
                eng.animate_scene(fi * 0.05)
            eng.render_frame(cp, cl, fov_deg=cf, seed=550000 + seed * 17 + fi, **cfg_zero.as_kwargs())
        eng.update_lighting(light_scale=1.0, sun_scale=1.0, color_tint=[1.0, 1.0, 1.0])
        eng.reset_temporal()
        cfg_frozen_wrong = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "train_steps": 0, "profile_stages": False})
        swr_hdr = None
        swr_ms = 0.0
        for fi, (cp, cl, cf) in enumerate(sweep):
            if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
                eng.animate_scene(fi * 0.05)
            swr_hdr, swr_st = eng.render_frame(cp, cl, fov_deg=cf, seed=600000 + seed * 17 + fi, **cfg_frozen_wrong.as_kwargs())
            swr_ms = float(swr_st["total_ms"])

        # Pure MC 1-spp and Equal-Time Pure MC matched to N-BSRF_Unified_HWRT frame time
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=False)
        if need_re_gen:
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=8, seed=300000 + seed)
        eq_spp = max(2, int(round(hw_st["total_ms"] / max(mc1_ms, 0.5))))
        eq_hdr, eq_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=8, seed=400000 + seed)

        results_map = {
            "N-BSRF_Unified_HWRT": (hw_hdr, hw_st["total_ms"]),
            "N-BSRF_SW_TLAS": (sw_hdr, sw_st["total_ms"]),
            "N-BSRF_FullSpec": (full_hdr, full_st["total_ms"]),
            "SingleHead_NRC_Split": (single_hdr, single_st["total_ms"]),
            "SingleHead_NRC_ZeroInd": (zero_hdr, zero_st["total_ms"]),
            "ReSTIR_GI": (rgi_hdr, rgi_st["total_ms"]),
            "PureMC_1spp": (mc1_hdr, mc1_ms),
            "PureMC_EqualTime": (eq_hdr, eq_ms),
            "Null_NoNRC": (nonrc_hdr, nonrc_st["total_ms"]),
            "Null_Untrained": (untr_hdr, untr_st["total_ms"]),
            "Null_BlindZero": (blind_hdr, blind_st["total_ms"]),
            "Null_StaticWrong": (swr_hdr, swr_ms),
            "Null_RandomRayDrop": (rand_hdr, rand_st["total_ms"]),
        }
        for mname, (hdr_m, ms_m) in results_map.items():
            metrics[mname]["tm_mse"].append(tm_mse(hdr_m, ref_hdr))
            metrics[mname]["hdr_mse"].append(hdr_mse(hdr_m, ref_hdr))
            metrics[mname]["hdr_rel_l2"].append(hdr_rel_l2(hdr_m, ref_hdr))
            metrics[mname]["tm_ssim"].append(tm_ssim(hdr_m, ref_hdr))
            metrics[mname]["total_ms"].append(float(ms_m))

        for mname, st_d in (
            ("N-BSRF_Unified_HWRT", hw_st),
            ("N-BSRF_SW_TLAS", sw_st),
            ("SingleHead_NRC_Split", single_st),
            ("ReSTIR_GI", rgi_st),
        ):
            for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms"):
                stage_timings[mname][k].append(float(st_d[k]))

        pf = per_family[fam]
        pf["hw_tm_mse"].append(metrics["N-BSRF_Unified_HWRT"]["tm_mse"][-1])
        pf["sw_tm_mse"].append(metrics["N-BSRF_SW_TLAS"]["tm_mse"][-1])
        pf["full_tm_mse"].append(metrics["N-BSRF_FullSpec"]["tm_mse"][-1])
        pf["single_tm_mse"].append(metrics["SingleHead_NRC_Split"]["tm_mse"][-1])
        pf["zero_tm_mse"].append(metrics["SingleHead_NRC_ZeroInd"]["tm_mse"][-1])
        pf["rgi_tm_mse"].append(metrics["ReSTIR_GI"]["tm_mse"][-1])
        pf["rand_tm_mse"].append(metrics["Null_RandomRayDrop"]["tm_mse"][-1])
        pf["eq_tm_mse"].append(metrics["PureMC_EqualTime"]["tm_mse"][-1])
        pf["hw_ssim"].append(metrics["N-BSRF_Unified_HWRT"]["tm_ssim"][-1])
        pf["single_ssim"].append(metrics["SingleHead_NRC_Split"]["tm_ssim"][-1])
        pf["rgi_ssim"].append(metrics["ReSTIR_GI"]["tm_ssim"][-1])
        pf["eq_ssim"].append(metrics["PureMC_EqualTime"]["tm_ssim"][-1])
        pf["hw_ms"].append(hw_st["total_ms"])
        pf["sw_ms"].append(sw_st["total_ms"])
        pf["single_ms"].append(single_st["total_ms"])
        pf["rgi_ms"].append(rgi_st["total_ms"])
        pf["glossy_skip_frac"].append(float(drop_frac))

        if idx < len(EXP15_FAMILIES):
            showcase_panels.append((
                fam, mc1_hdr, rgi_hdr, single_hdr, hw_hdr, ref_hdr,
                {
                    "eff_tris": eff_tris,
                    "hw_mse": metrics["N-BSRF_Unified_HWRT"]["tm_mse"][-1],
                    "hw_ssim": metrics["N-BSRF_Unified_HWRT"]["tm_ssim"][-1],
                    "hw_fps": 1000.0 / max(hw_st["total_ms"], 0.1),
                    "sw_fps": 1000.0 / max(sw_st["total_ms"], 0.1),
                    "single_mse": metrics["SingleHead_NRC_Split"]["tm_mse"][-1],
                    "rgi_mse": metrics["ReSTIR_GI"]["tm_mse"][-1],
                    "mc1_mse": metrics["PureMC_1spp"]["tm_mse"][-1],
                },
            ))

        print(
            f"  [{idx+1:02d}/{len(TEST_SEEDS_EXP15)}] {fam:20s} s={seed} | "
            f"HW_NBSRF={metrics['N-BSRF_Unified_HWRT']['tm_mse'][-1]:.5f} ({hw_st['total_ms']:.1f}ms/{1000.0/hw_st['total_ms']:.1f}fps, skip={drop_frac*100:.0f}%) | "
            f"SW={sw_st['total_ms']:.1f}ms | Single={metrics['SingleHead_NRC_Split']['tm_mse'][-1]:.5f} | "
            f"RGI={metrics['ReSTIR_GI']['tm_mse'][-1]:.5f} | EqMC({eq_spp})={metrics['PureMC_EqualTime']['tm_mse'][-1]:.5f} | Ref512={ref_ms/1000.0:.1f}s"
        )

    # ---- B. 1920x1080 (1080p) Real-Time Throughput: Unified Vulkan HW RT vs SW CUDA TLAS across all 7 families ----
    print("\n=== Measuring 1920x1080 (1080p) Real-Time Throughput across 7 Families ===")
    perf_1080p: Dict[str, Any] = {}
    for fam in EXP15_FAMILIES:
        eng.set_preset(fam, seed=TEST_SEEDS_EXP15[0], width=1920, height=1080, use_vk_hw_rt=True)
        p1, l1, f1 = eng.default_camera()
        for k in range(6):
            eng.render_frame(p1, l1, fov_deg=f1, seed=10 + k, **cfg_nbsrf_hw.as_kwargs())
        hw_acc, sw_acc = [], []
        for k in range(6):
            _, shw = eng.render_frame(p1, l1, fov_deg=f1, seed=50 + k, **cfg_nbsrf_hw.as_kwargs())
            hw_acc.append(shw)
        for k in range(6):
            _, ssw = eng.render_frame(p1, l1, fov_deg=f1, seed=90 + k, **cfg_nbsrf_sw.as_kwargs())
            sw_acc.append(ssw)
        hw_m = float(np.mean([x["total_ms"] for x in hw_acc]))
        sw_m = float(np.mean([x["total_ms"] for x in sw_acc]))
        perf_1080p[fam] = {
            "effective_tris": int(eng.effective_tri_count()),
            "hwrt_ms": hw_m,
            "hwrt_fps": 1000.0 / max(hw_m, 0.1),
            "sw_tlas_ms": sw_m,
            "sw_tlas_fps": 1000.0 / max(sw_m, 0.1),
            "hwrt_speedup": sw_m / max(hw_m, 0.1),
            "hwrt_stages_ms": {
                k: float(np.mean([x[k] for x in hw_acc]))
                for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")
            },
        }
        print(
            f"  [1080p] {fam:20s}: HW_RT={hw_m:.2f}ms ({1000.0/hw_m:.1f} FPS) vs SW_TLAS={sw_m:.2f}ms ({1000.0/sw_m:.1f} FPS) [{sw_m/hw_m:.2f}x]"
        )

    # ---- C. Zero-Copy Vulkan Verification & 6cm Thin-Wall Anti-Leak Separation ----
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_EXP15[0], width=640, height=360, use_vk_hw_rt=False)
    vk_zero_copy = dict(eng.verify_vk_zero_copy())

    for k in range(16):
        eng.render_frame([0.2, 1.8, 3.6], [0.2, 1.2, -1.8], fov_deg=55.0, seed=700 + k, **cfg_zero.as_kwargs())
    hdr_room_a, _ = eng.render_frame([0.2, 1.8, 3.6], [0.2, 1.2, -1.8], fov_deg=55.0, seed=799, **cfg_zero.as_kwargs())
    eng.reset_temporal()
    for k in range(8):
        hdr_room_b, _ = eng.render_frame([4.3, 1.7, 1.2], [2.66, 1.5, -1.8], fov_deg=55.0, seed=810 + k, **cfg_zero.as_kwargs())
    room_a_lum = float(np.mean(hdr_room_a))
    room_b_lum = float(np.mean(hdr_room_b))
    thin_wall_check = {
        "room_a_mean_hdr": room_a_lum,
        "room_b_mean_hdr": room_b_lum,
        "separation_ratio": room_a_lum / max(room_b_lum, 1e-6),
    }

    showcase_path = out_dir / "exp015_official_showcase.png"
    build_showcase_png(showcase_panels, showcase_path)

    summary_table = {m: {k: summarize(v) for k, v in md.items()} for m, md in metrics.items()}
    stage_summary = {m: {k: summarize(v) for k, v in sd.items()} for m, sd in stage_timings.items()}
    family_summary = {fam: {k: summarize(v) for k, v in fd.items()} for fam, fd in per_family.items()}

    payload = {
        "_meta": build_meta(
            exp_id="exp_015_nbsrf_hwrt_gi",
            seeds=list(TEST_SEEDS_EXP15),
            tuning_seeds=list(VAL_SEEDS_EXP15),
            config={
                "resolution": [w, h],
                "ref_spp": ref_spp,
                "n_frames": n_frames,
                "families": list(EXP15_FAMILIES),
                "selected_tuning_config": sel,
            },
            repo_root=ROOT,
        ),
        "elapsed_s": time.perf_counter() - t_start,
        "summary_720p": summary_table,
        "stage_breakdown_720p": stage_summary,
        "per_family_720p": family_summary,
        "perf_1080p": perf_1080p,
        "uncertainty_audit": {
            "pearson_r": summarize(unc_corrs) if unc_corrs else None,
            "low_uncertainty_mean_err": float(np.mean(unc_low_errs)) if unc_low_errs else 0.0,
            "high_uncertainty_mean_err": float(np.mean(unc_high_errs)) if unc_high_errs else 0.0,
        },
        "vulkan_zero_copy_interop": vk_zero_copy,
        "thin_wall_6cm_check": thin_wall_check,
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== EXP_015_NBSRF_HWRT_GI HEADLINE SUMMARY (720p vs 512-spp Ref, n=28) ===")
    for m in methods:
        tm = summary_table[m]["tm_mse"]
        ss = summary_table[m]["tm_ssim"]
        ms = summary_table[m]["total_ms"]
        print(
            f"  {m:24s}: tmMSE={tm['mean']:.5f} +/- {tm['ci95']:.5f} | "
            f"SSIM={ss['mean']:.4f} +/- {ss['ci95']:.4f} | "
            f"{ms['mean']:.2f} ms ({1000.0/max(ms['mean'],0.1):.1f} FPS)"
        )
    print(f"Wrote {res_path} and {showcase_path}")


if __name__ == "__main__":
    main()
