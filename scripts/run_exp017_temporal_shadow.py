"""Frozen held-out evaluation for exp_017_temporal_shadow_nbsrf (TEST_SEEDS_EXP17 = 17000..17027, n=28).

Evaluates at 1280x720 (720p) against converged 512-spp 8-bounce unbiased Pure MC references across 7 families:
  1. CV-NBSRF_TAA_HWRT     (gi_mode=6: Temporal Sun/Direct Shadow + Stabilized CV-NBSRF + Mirror CB + HDR TAA on HWRT)
  2. CV-NBSRF_TAA_SW       (gi_mode=6 on CUDA SW TLAS — isolates HW RT speedup & parity)
  3. N-BSRF_Gated_ep15     (gi_mode=4, tau_unc=0.70 — prior exp_015 system)
  4. SingleHead_NRC_Split  (gi_mode=2)
  5. SingleHead_NRC_ZeroInd (gi_mode=0)
  6. ReSTIR_GI             (gi_mode=3)
  7. PureMC_1spp & PureMC_EqualTime
  8. 5 Mandatory Null Controls: Null_UniformCV (exact ray-budget matched!), Null_NoNRC, Null_Untrained, Null_BlindZero, Null_StaticWrong
Plus:
  - Temporal Stability (`f2f = mean(|HDR[t] - HDR[t-1]|)`) across primary methods
  - Specular Uncertainty Correlation & Calibration Audit (Pearson r between sigma_spec and |L_pred - L_ref|)
  - 1920x1080 (1080p) Real-Time Throughput Table (CV-NBSRF_TAA HWRT vs SW TLAS)
  - Out-of-Distribution Arbitrary External .obj/.mtl Courtyard Generalization Check (vs 256-spp MC ref)
  - 6cm Thin-Wall Anti-Leak & Zero-Copy CUDA->Vulkan Interop Checks
  - 7-row visual showcase board (results/exp_017_temporal_shadow_nbsrf/exp017_official_showcase.png)
"""

from __future__ import annotations

import json
import math
import subprocess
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
    TEST_SEEDS_EXP17,
    VAL_SEEDS_EXP17,
    AaaRenderConfig,
    aces_tonemap,
    build_stress_obj_room,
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


def query_gpu_env() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,temperature.gpu,power.draw", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return {"nvidia_smi_gpu": out}
    except Exception as exc:
        return {"nvidia_smi_error": str(exc)}


def run_sequence(
    eng: "nlo_rs.RustAaaGiEngine",
    fam: str,
    seed: int,
    w: int,
    h: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    reset_cache_only: bool = True,
    measure_f2f: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if reset_cache_only:
        eng.reset_cache(seed)
        eng.reset_temporal()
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
        "diffuse_rays_skipped",
        "diffuse_rays_traced",
    )
    acc: Dict[str, List[float]] = {k: [] for k in stage_keys}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery"):
            eng.animate_scene(fi * 0.05)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 37 + fi, **cfg.as_kwargs())
        if fi >= len(sweep) // 2:
            for k in stage_keys:
                acc[k].append(float(st.get(k, 0.0)))
        last_hdr = hdr
    avg = {k: float(np.mean(vals)) for k, vals in acc.items()}

    if measure_f2f:
        f2f_vals: List[float] = []
        sp, sl, sf = sweep[-1]
        prev_h = last_hdr
        for k in range(4):
            nh, _ = eng.render_frame(sp, sl, fov_deg=sf, seed=seed * 97 + 100 + k, **cfg.as_kwargs())
            f2f_vals.append(float(np.mean(np.abs(nh - prev_h))))
            prev_h = nh
        avg["f2f_hdr"] = float(np.mean(f2f_vals))
    else:
        avg["f2f_hdr"] = 0.0

    return last_hdr, avg


def build_showcase_png(
    panels: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]],
    out_path: Path,
) -> None:
    """7-row x 5-col board: PureMC 1spp | ReSTIR GI | N-BSRF ep15 | CV-NBSRF_TAA + HWRT (Ours) | Ref 512spp."""
    tw, th = 420, 236
    header_h = 34
    row_h = th + header_h
    cols = 5
    canvas = Image.new("RGB", (tw * cols, row_h * len(panels) + 40), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    col_titles = [
        "Pure MC 1-spp (Unbiased Noisy)",
        "ReSTIR GI Baseline (Ouyang'21)",
        "N-BSRF Gated (exp_015, gi_mode=4)",
        "CV-NBSRF + Temporal Shadow + TAA (Ours)",
        "Converged 512-spp Reference",
    ]
    for ci, ct in enumerate(col_titles):
        draw.text((ci * tw + 12, 11), ct, fill=(235, 240, 248))

    for ri, (fam, mc1, rgi_hdr, ep15_hdr, hw_hdr, ref_hdr, info) in enumerate(panels):
        y0 = 40 + ri * row_h
        banner = (
            f"{fam} ({int(info['eff_tris']):,} tris) | "
            f"Ours(exp17): tmMSE={info['hw_mse']:.5f}, SSIM={info['hw_ssim']:.3f}, "
            f"{info['hw_fps']:.1f} FPS (f2f={info['hw_f2f']:.3f}) | "
            f"ep15={info['ep15_mse']:.5f} | RGI={info['rgi_mse']:.5f} | MC1={info['mc1_mse']:.5f}"
        )
        draw.rectangle([0, y0, tw * cols, y0 + header_h], fill=(24, 28, 36))
        draw.text((12, y0 + 9), banner, fill=(130, 224, 255))
        for ci, img_hdr in enumerate((mc1, rgi_hdr, ep15_hdr, hw_hdr, ref_hdr)):
            srgb = aces_tonemap(img_hdr, exposure=1.0)
            im = Image.fromarray(srgb).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (ci * tw, y0 + header_h))
    canvas.save(out_path)


def main() -> None:
    out_dir = ROOT / "results" / "exp_017_temporal_shadow_nbsrf"
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")
    tuning_path = out_dir / "tuning_log.json"
    if not tuning_path.exists():
        raise FileNotFoundError(f"Missing {tuning_path}; run scripts/tune_exp017_temporal.py first.")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    sel = tuning["selected_config"]

    assert set(VAL_SEEDS_EXP17).isdisjoint(set(TEST_SEEDS_EXP17)), "Seed leakage between val and test!"

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    gpu_env_start = query_gpu_env()
    eng = nlo_rs.RustAaaGiEngine(0)

    # Lock GPU boost clocks before timing
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_EXP17[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    wcfg = AaaRenderConfig(gi_mode=6, use_hwrt=True, profile_stages=False)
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

    cfg_cv_hw = AaaRenderConfig(gi_mode=6, tau_unc=0.0, unc_mode=0, use_hwrt=True, **base_kw)
    cfg_cv_sw = AaaRenderConfig(gi_mode=6, tau_unc=0.0, unc_mode=0, use_hwrt=False, **base_kw)
    cfg_ep15 = AaaRenderConfig(gi_mode=4, tau_unc=0.70, unc_mode=0, use_hwrt=False, **base_kw)
    cfg_single = AaaRenderConfig(gi_mode=2, use_hwrt=False, **base_kw)
    cfg_zero = AaaRenderConfig(gi_mode=0, use_hwrt=False, **base_kw)
    cfg_restir_gi = AaaRenderConfig(gi_mode=3, use_hwrt=False, **base_kw)

    cfg_nonrc = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "use_nrc": False, "train_steps": 0, "profile_stages": False})
    cfg_untrained = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "train_steps": 0, "profile_stages": False})
    cfg_blind = AaaRenderConfig(gi_mode=0, use_hwrt=False, **{**base_kw, "blind_zero": True, "profile_stages": False})

    methods = [
        "CV-NBSRF_TAA_HWRT",
        "CV-NBSRF_TAA_SW",
        "N-BSRF_Gated_ep15",
        "SingleHead_NRC_Split",
        "SingleHead_NRC_ZeroInd",
        "ReSTIR_GI",
        "PureMC_1spp",
        "PureMC_EqualTime",
        "Null_UniformCV",
        "Null_NoNRC",
        "Null_Untrained",
        "Null_BlindZero",
        "Null_StaticWrong",
    ]
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "hdr_mse": [], "hdr_rel_l2": [], "tm_ssim": [], "total_ms": []}
        for m in methods
    }
    f2f_metrics: Dict[str, List[float]] = {
        m: [] for m in ("CV-NBSRF_TAA_HWRT", "N-BSRF_Gated_ep15", "SingleHead_NRC_Split", "ReSTIR_GI")
    }
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {k: [] for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")}
        for m in ("CV-NBSRF_TAA_HWRT", "CV-NBSRF_TAA_SW", "N-BSRF_Gated_ep15", "ReSTIR_GI")
    }
    per_family: Dict[str, Dict[str, List[float]]] = {
        fam: {
            "hw_tm_mse": [], "sw_tm_mse": [], "ep15_tm_mse": [], "single_tm_mse": [],
            "zero_tm_mse": [], "rgi_tm_mse": [], "unif_tm_mse": [], "eq_tm_mse": [],
            "hw_ssim": [], "ep15_ssim": [], "rgi_ssim": [], "unif_ssim": [], "eq_ssim": [],
            "hw_ms": [], "sw_ms": [], "ep15_ms": [], "rgi_ms": [],
            "hw_f2f": [], "ep15_f2f": [], "rgi_f2f": [],
            "diff_skip_frac": [], "glossy_skip_frac": [], "total_trace_frac": [],
        }
        for fam in EXP15_FAMILIES
    }
    unc_corrs: List[float] = []
    unc_low_errs: List[float] = []
    unc_high_errs: List[float] = []

    showcase_panels = []
    t_start = time.perf_counter()

    print(f"=== Running Frozen exp_017_temporal_shadow_nbsrf ({len(TEST_SEEDS_EXP17)} test seeds @ {w}x{h}, Ref={ref_spp} spp) ===")
    for idx, seed in enumerate(TEST_SEEDS_EXP17):
        fam = EXP15_FAMILIES[idx % len(EXP15_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        eff_tris = eng.effective_tri_count()
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        need_re_gen = fam in ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")
        if need_re_gen:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, ref_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=8, seed=240000 + seed)

        hw_hdr, hw_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_cv_hw, reset_cache_only=not need_re_gen, measure_f2f=True)
        unc_map = eng.read_uncertainty_map()
        sig_flat = unc_map[..., 3].reshape(-1)
        g_mask = sig_flat > 1e-4
        if np.sum(g_mask) >= 64:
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

        sw_hdr, sw_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_cv_sw, reset_cache_only=not need_re_gen, measure_f2f=False)
        ep15_hdr, ep15_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_ep15, reset_cache_only=not need_re_gen, measure_f2f=True)
        single_hdr, single_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_single, reset_cache_only=not need_re_gen, measure_f2f=True)
        zero_hdr, zero_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_zero, reset_cache_only=not need_re_gen, measure_f2f=False)
        rgi_hdr, rgi_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_restir_gi, reset_cache_only=not need_re_gen, measure_f2f=True)

        dsk = hw_st["diffuse_rays_skipped"]
        dtr = hw_st["diffuse_rays_traced"]
        gsk = hw_st["glossy_rays_skipped"]
        gtr = hw_st["glossy_rays_traced"]
        tot_cand = dsk + dtr + gsk + gtr
        trace_frac = ((dtr + gtr) / tot_cand) if tot_cand > 0.0 else 0.30
        diff_skip_frac = (dsk / (dsk + dtr)) if (dsk + dtr) > 0.0 else 0.0
        glossy_skip_frac = (gsk / (gsk + gtr)) if (gsk + gtr) > 0.0 else 0.0
        cfg_unif_cv = AaaRenderConfig(gi_mode=6, tau_unc=float(trace_frac), unc_mode=3, use_hwrt=False, **base_kw)
        unif_hdr, unif_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_unif_cv, reset_cache_only=not need_re_gen)

        nonrc_hdr, nonrc_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_nonrc, reset_cache_only=not need_re_gen)
        untr_hdr, untr_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_untrained, reset_cache_only=not need_re_gen)
        blind_hdr, blind_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_blind, reset_cache_only=not need_re_gen)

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

        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=False)
        if need_re_gen:
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=8, seed=340000 + seed)
        eq_spp = max(2, int(round(hw_st["total_ms"] / max(mc1_ms, 0.5))))
        eq_hdr, eq_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=8, seed=440000 + seed)

        results_map = {
            "CV-NBSRF_TAA_HWRT": (hw_hdr, hw_st["total_ms"]),
            "CV-NBSRF_TAA_SW": (sw_hdr, sw_st["total_ms"]),
            "N-BSRF_Gated_ep15": (ep15_hdr, ep15_st["total_ms"]),
            "SingleHead_NRC_Split": (single_hdr, single_st["total_ms"]),
            "SingleHead_NRC_ZeroInd": (zero_hdr, zero_st["total_ms"]),
            "ReSTIR_GI": (rgi_hdr, rgi_st["total_ms"]),
            "PureMC_1spp": (mc1_hdr, mc1_ms),
            "PureMC_EqualTime": (eq_hdr, eq_ms),
            "Null_UniformCV": (unif_hdr, unif_st["total_ms"]),
            "Null_NoNRC": (nonrc_hdr, nonrc_st["total_ms"]),
            "Null_Untrained": (untr_hdr, untr_st["total_ms"]),
            "Null_BlindZero": (blind_hdr, blind_st["total_ms"]),
            "Null_StaticWrong": (swr_hdr, swr_ms),
        }
        for mname, (hdr_m, ms_m) in results_map.items():
            metrics[mname]["tm_mse"].append(tm_mse(hdr_m, ref_hdr))
            metrics[mname]["hdr_mse"].append(hdr_mse(hdr_m, ref_hdr))
            metrics[mname]["hdr_rel_l2"].append(hdr_rel_l2(hdr_m, ref_hdr))
            metrics[mname]["tm_ssim"].append(tm_ssim(hdr_m, ref_hdr))
            metrics[mname]["total_ms"].append(float(ms_m))

        f2f_metrics["CV-NBSRF_TAA_HWRT"].append(hw_st["f2f_hdr"])
        f2f_metrics["N-BSRF_Gated_ep15"].append(ep15_st["f2f_hdr"])
        f2f_metrics["SingleHead_NRC_Split"].append(single_st["f2f_hdr"])
        f2f_metrics["ReSTIR_GI"].append(rgi_st["f2f_hdr"])

        for mname, st_d in (
            ("CV-NBSRF_TAA_HWRT", hw_st),
            ("CV-NBSRF_TAA_SW", sw_st),
            ("N-BSRF_Gated_ep15", ep15_st),
            ("ReSTIR_GI", rgi_st),
        ):
            for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms"):
                stage_timings[mname][k].append(float(st_d[k]))

        pf = per_family[fam]
        pf["hw_tm_mse"].append(metrics["CV-NBSRF_TAA_HWRT"]["tm_mse"][-1])
        pf["sw_tm_mse"].append(metrics["CV-NBSRF_TAA_SW"]["tm_mse"][-1])
        pf["ep15_tm_mse"].append(metrics["N-BSRF_Gated_ep15"]["tm_mse"][-1])
        pf["single_tm_mse"].append(metrics["SingleHead_NRC_Split"]["tm_mse"][-1])
        pf["zero_tm_mse"].append(metrics["SingleHead_NRC_ZeroInd"]["tm_mse"][-1])
        pf["rgi_tm_mse"].append(metrics["ReSTIR_GI"]["tm_mse"][-1])
        pf["unif_tm_mse"].append(metrics["Null_UniformCV"]["tm_mse"][-1])
        pf["eq_tm_mse"].append(metrics["PureMC_EqualTime"]["tm_mse"][-1])
        pf["hw_ssim"].append(metrics["CV-NBSRF_TAA_HWRT"]["tm_ssim"][-1])
        pf["ep15_ssim"].append(metrics["N-BSRF_Gated_ep15"]["tm_ssim"][-1])
        pf["rgi_ssim"].append(metrics["ReSTIR_GI"]["tm_ssim"][-1])
        pf["unif_ssim"].append(metrics["Null_UniformCV"]["tm_ssim"][-1])
        pf["eq_ssim"].append(metrics["PureMC_EqualTime"]["tm_ssim"][-1])
        pf["hw_ms"].append(hw_st["total_ms"])
        pf["sw_ms"].append(sw_st["total_ms"])
        pf["ep15_ms"].append(ep15_st["total_ms"])
        pf["rgi_ms"].append(rgi_st["total_ms"])
        pf["hw_f2f"].append(hw_st["f2f_hdr"])
        pf["ep15_f2f"].append(ep15_st["f2f_hdr"])
        pf["rgi_f2f"].append(rgi_st["f2f_hdr"])
        pf["diff_skip_frac"].append(float(diff_skip_frac))
        pf["glossy_skip_frac"].append(float(glossy_skip_frac))
        pf["total_trace_frac"].append(float(trace_frac))

        if idx < len(EXP15_FAMILIES):
            showcase_panels.append((
                fam, mc1_hdr, rgi_hdr, ep15_hdr, hw_hdr, ref_hdr,
                {
                    "eff_tris": eff_tris,
                    "hw_mse": metrics["CV-NBSRF_TAA_HWRT"]["tm_mse"][-1],
                    "hw_ssim": metrics["CV-NBSRF_TAA_HWRT"]["tm_ssim"][-1],
                    "hw_fps": 1000.0 / max(hw_st["total_ms"], 0.1),
                    "hw_f2f": hw_st["f2f_hdr"],
                    "ep15_mse": metrics["N-BSRF_Gated_ep15"]["tm_mse"][-1],
                    "rgi_mse": metrics["ReSTIR_GI"]["tm_mse"][-1],
                    "mc1_mse": metrics["PureMC_1spp"]["tm_mse"][-1],
                },
            ))

        print(
            f"  [{idx+1:02d}/{len(TEST_SEEDS_EXP17)}] {fam:20s} s={seed} | "
            f"EXP17_HW={metrics['CV-NBSRF_TAA_HWRT']['tm_mse'][-1]:.5f} (ssim={metrics['CV-NBSRF_TAA_HWRT']['tm_ssim'][-1]:.3f}, {hw_st['total_ms']:.1f}ms, f2f={hw_st['f2f_hdr']:.3f}, tr={trace_frac*100:.0f}%) | "
            f"ep15={metrics['N-BSRF_Gated_ep15']['tm_mse'][-1]:.5f} | UnifCV={metrics['Null_UniformCV']['tm_mse'][-1]:.5f} | Ref={ref_ms/1000.0:.1f}s"
        )

    # ---- B. 1920x1080 (1080p) Real-Time Throughput ----
    print("\n=== Measuring 1920x1080 (1080p) Real-Time Throughput across 7 Families ===")
    perf_1080p: Dict[str, Any] = {}
    for fam in EXP15_FAMILIES:
        eng.set_preset(fam, seed=TEST_SEEDS_EXP17[0], width=1920, height=1080, use_vk_hw_rt=True)
        p1, l1, f1 = eng.default_camera()
        for k in range(6):
            eng.render_frame(p1, l1, fov_deg=f1, seed=10 + k, **cfg_cv_hw.as_kwargs())
        hw_acc, sw_acc = [], []
        for k in range(6):
            _, shw = eng.render_frame(p1, l1, fov_deg=f1, seed=50 + k, **cfg_cv_hw.as_kwargs())
            hw_acc.append(shw)
        for k in range(6):
            _, ssw = eng.render_frame(p1, l1, fov_deg=f1, seed=90 + k, **cfg_cv_sw.as_kwargs())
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

    # ---- C. Out-of-Distribution Arbitrary External OBJ/MTL Generalization + 6cm Anti-Leak + Zero-Copy ----
    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_ood, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=256, max_bounces=8, seed=888)
    eng.reset_cache(42); eng.reset_temporal()
    cfg_ood = AaaRenderConfig(gi_mode=6, use_hwrt=True, **base_kw)
    for fi in range(16):
        h_ood, s_ood = eng.render_frame(po, lo, fov_deg=fo, seed=700 + fi, **cfg_ood.as_kwargs())
    eng.reset_cache(42); eng.reset_temporal()
    for fi in range(16):
        h_ood_untr, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + fi, **cfg_untrained.as_kwargs())
    ood_check = {
        "tm_mse": tm_mse(h_ood, ref_ood),
        "tm_ssim": tm_ssim(h_ood, ref_ood),
        "total_ms_360p": float(s_ood["total_ms"]),
        "null_untrained_tm_mse": tm_mse(h_ood_untr, ref_ood),
    }

    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_EXP17[0], width=640, height=360, use_vk_hw_rt=False)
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

    showcase_path = out_dir / "exp017_official_showcase.png"
    build_showcase_png(showcase_panels, showcase_path)

    summary_table = {m: {k: summarize(v) for k, v in md.items()} for m, md in metrics.items()}
    f2f_summary = {m: summarize(v) for m, v in f2f_metrics.items()}
    stage_summary = {m: {k: summarize(v) for k, v in sd.items()} for m, sd in stage_timings.items()}
    family_summary = {fam: {k: summarize(v) for k, v in fd.items()} for fam, fd in per_family.items()}
    gpu_env_end = query_gpu_env()

    payload = {
        "_meta": build_meta(
            exp_id="exp_017_temporal_shadow_nbsrf",
            seeds=list(TEST_SEEDS_EXP17),
            tuning_seeds=list(VAL_SEEDS_EXP17),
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
        "gpu_env": {"start": gpu_env_start, "end": gpu_env_end},
        "summary_720p": summary_table,
        "temporal_f2f_720p": f2f_summary,
        "stage_breakdown_720p": stage_summary,
        "per_family_720p": family_summary,
        "perf_1080p": perf_1080p,
        "uncertainty_audit": {
            "pearson_r": summarize(unc_corrs) if unc_corrs else None,
            "low_uncertainty_mean_err": float(np.mean(unc_low_errs)) if unc_low_errs else 0.0,
            "high_uncertainty_mean_err": float(np.mean(unc_high_errs)) if unc_high_errs else 0.0,
        },
        "ood_obj_generalization_360p": ood_check,
        "vulkan_zero_copy_interop": vk_zero_copy,
        "thin_wall_6cm_check": thin_wall_check,
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== EXP_017_TEMPORAL_SHADOW_NBSRF HEADLINE SUMMARY (720p vs 512-spp Ref, n=28) ===")
    for m in methods:
        tm = summary_table[m]["tm_mse"]
        ss = summary_table[m]["tm_ssim"]
        ms = summary_table[m]["total_ms"]
        print(
            f"  {m:24s}: tmMSE={tm['mean']:.5f} +/- {tm['ci95']:.5f} | "
            f"SSIM={ss['mean']:.4f} +/- {ss['ci95']:.4f} | "
            f"{ms['mean']:.2f} ms ({1000.0/max(ms['mean'],0.1):.1f} FPS)"
        )
    print("\n=== Temporal Flicker (f2f_hdr on static frames, lower is better) ===")
    for m, fs in f2f_summary.items():
        print(f"  {m:24s}: f2f={fs['mean']:.4f} +/- {fs['ci95']:.4f}")
    print(f"OOD Custom OBJ: mse={ood_check['tm_mse']:.5f}, ssim={ood_check['tm_ssim']:.4f} (Null_Untrained={ood_check['null_untrained_tm_mse']:.5f})")
    print(f"Wrote {res_path} and {showcase_path}")


if __name__ == "__main__":
    main()
