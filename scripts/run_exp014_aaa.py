"""Frozen held-out evaluation for exp_014_aaa_neural_gi (TEST_SEEDS_AAA = 11000..11024, n=25).

Evaluates at 1280x720 (720p) against converged 512-spp unbiased Pure MC references across 5 AAA
scene families (including >1M effective instanced tris, 2-bone LBS skinning, PBR normal maps,
and UV-mapped .obj/.mtl), plus:
  - Equal-time Pure MC & 1-spp Pure MC baselines
  - Mandatory null controls (NoNRC, Untrained, BlindZero, StaticWrong)
  - Component ablations (FP16 WMMA vs FP32, Walker O(1) Alias vs CDF, Dual vs Single SVGF, ZeroInd vs SplitLobe vs Hyb1B)
  - 1920x1080 (1080p) real-time throughput table
  - Native Vulkan VK_KHR_ray_query HW RT Cores vs CUDA SW TLAS scaling + Zero-Copy Interop check
  - Thin-wall 6cm anti-leak verification on TexturedVilla
  - Multi-scene visual comparison board (aaa_gi_showcase.png)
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
    AAA_FAMILIES,
    AaaRenderConfig,
    TEST_SEEDS_AAA,
    VAL_SEEDS_AAA,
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
    reset_scene: bool = True,
) -> Tuple[np.ndarray, Dict[str, float]]:
    if reset_scene:
        eng.set_preset(fam, seed=seed, width=w, height=h)
    stage_keys = ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")
    acc = {k: [] for k in stage_keys}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam == "SkinnedArena":
            eng.animate_scene(fi * 0.05)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 37 + fi, **cfg.as_kwargs())
        if fi >= len(sweep) // 2:
            for k in stage_keys:
                acc[k].append(float(st[k]))
        last_hdr = hdr
    avg = {k: float(np.mean(v)) for k, v in acc.items()}
    return last_hdr, avg


def build_showcase_png(panels: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]], out_path: Path) -> None:
    """Create a 5-row x 4-col (PureMC 1spp | ZeroInd | SplitLobe WMMA | Ref 512spp) showcase board."""
    tw, th = 480, 270
    header_h = 34
    row_h = th + header_h
    cols = 4
    canvas = Image.new("RGB", (tw * cols, row_h * len(panels) + 38), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    col_titles = [
        "Pure MC 1-spp (Noisy Baseline)",
        "ZeroInd (0 Indirect Rays + WMMA)",
        "SplitLobe (0 Diff Rays + Half-Res Glossy + Dual SVGF)",
        "Converged 512-spp Unbiased Reference",
    ]
    for ci, ct in enumerate(col_titles):
        draw.text((ci * tw + 12, 10), ct, fill=(235, 240, 248))

    for ri, (fam, mc1, zero_hdr, split_hdr, ref_hdr, info) in enumerate(panels):
        y0 = 38 + ri * row_h
        banner = (
            f"{fam} ({int(info['eff_tris']):,} eff tris, {int(info['emits'])} emits) | "
            f"SplitLobe: tmMSE={info['split_mse']:.5f}, SSIM={info['split_ssim']:.3f}, {info['split_fps']:.1f} FPS (720p) | "
            f"ZeroInd: tmMSE={info['zero_mse']:.5f} | PureMC1: tmMSE={info['mc1_mse']:.5f} | "
            f"VkHWRT={info['vk_hwrt_ms']:.2f}ms"
        )
        draw.rectangle([0, y0, tw * cols, y0 + header_h], fill=(28, 32, 40))
        draw.text((12, y0 + 9), banner, fill=(130, 220, 255))
        for ci, img_hdr in enumerate((mc1, zero_hdr, split_hdr, ref_hdr)):
            srgb = aces_tonemap(img_hdr, exposure=1.0)
            im = Image.fromarray(srgb).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (ci * tw, y0 + header_h))
    canvas.save(out_path)


def main() -> None:
    out_dir = ROOT / "results" / "exp_014_aaa_neural_gi"
    tuning_path = out_dir / "tuning_log.json"
    if not tuning_path.exists():
        raise FileNotFoundError(f"Missing {tuning_path}; run scripts/tune_exp014_aaa.py first.")
    tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    sel = tuning["selected_config"]

    assert set(VAL_SEEDS_AAA).isdisjoint(set(TEST_SEEDS_AAA)), "Seed leakage between val and test!"

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    eng = nlo_rs.RustAaaGiEngine(0)

    # Lock RTX 3060 boost clocks with 12 warmup frames before timing
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_AAA[0], width=w, height=h)
    wp, wl, wf = eng.default_camera()
    wcfg = AaaRenderConfig(gi_mode=2, profile_stages=False)
    for k in range(12):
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
    cfg_split = AaaRenderConfig(gi_mode=2, **base_kw)
    cfg_zero = AaaRenderConfig(gi_mode=0, **base_kw)
    cfg_hyb = AaaRenderConfig(gi_mode=1, **base_kw)

    # Null controls (all run on the exact same held-out test scenes)
    cfg_nonrc = AaaRenderConfig(gi_mode=0, **{**base_kw, "use_nrc": False, "train_steps": 0, "profile_stages": False})
    cfg_untrained = AaaRenderConfig(gi_mode=0, **{**base_kw, "train_steps": 0, "profile_stages": False})
    cfg_blind = AaaRenderConfig(gi_mode=0, **{**base_kw, "blind_zero": True, "profile_stages": False})

    methods = [
        "SplitLobe", "ZeroInd", "Hyb1B",
        "PureMC_1spp", "PureMC_EqualTime",
        "Null_NoNRC", "Null_Untrained", "Null_BlindZero", "Null_StaticWrong",
    ]
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "hdr_mse": [], "hdr_rel_l2": [], "tm_ssim": [], "total_ms": []}
        for m in methods
    }
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {k: [] for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")}
        for m in ("SplitLobe", "ZeroInd", "Hyb1B")
    }
    per_family: Dict[str, Dict[str, List[float]]] = {
        fam: {
            "split_tm_mse": [], "zero_tm_mse": [], "hyb_tm_mse": [], "mc1_tm_mse": [], "eq_tm_mse": [],
            "split_ssim": [], "zero_ssim": [], "eq_ssim": [],
            "split_ms": [], "zero_ms": [], "hyb_ms": [],
        }
        for fam in AAA_FAMILIES
    }

    showcase_panels = []
    vk_hwrt_table: Dict[str, Any] = {}
    t_start = time.perf_counter()

    print(f"=== Running Frozen exp_014_aaa_neural_gi ({len(TEST_SEEDS_AAA)} test seeds @ {w}x{h}, Ref={ref_spp} spp) ===")
    for idx, seed in enumerate(TEST_SEEDS_AAA):
        fam = AAA_FAMILIES[idx % len(AAA_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h)
        eff_tris = eng.effective_tri_count()
        emits = eng.emissive_count()
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        # 1. Converged 512-spp unbiased reference at final frame
        if fam == "SkinnedArena":
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, ref_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=8, seed=200000 + seed)

        # 2. Primary methods: SplitLobe, ZeroInd, Hyb1B
        split_hdr, split_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_split)
        zero_hdr, zero_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_zero)
        hyb_hdr, hyb_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_hyb)

        # 3. Pure MC 1-spp and Equal-Time Pure MC (generously >= 2 spp)
        eng.set_preset(fam, seed=int(seed), width=w, height=h)
        if fam == "SkinnedArena":
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=8, seed=300000 + seed)
        eq_spp = max(2, int(round(split_st["total_ms"] / max(mc1_ms, 0.5))))
        eq_hdr, eq_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=8, seed=400000 + seed)

        # 4. Null Controls: NoNRC, Untrained, BlindZero, StaticWrong
        nonrc_hdr, nonrc_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_nonrc)
        untr_hdr, untr_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_untrained)
        blind_hdr, blind_st = run_sequence(eng, fam, int(seed), w, h, sweep, cfg_blind)

        # StaticWrong: train cache on ObjMuseum, then evaluate frozen weights on target scene!
        wrong_fam = "CyberHallPBR" if fam == "ObjMuseum" else "ObjMuseum"
        eng.set_preset(wrong_fam, seed=int(seed) + 555, width=w, height=h)
        wp2, wl2, wf2 = eng.default_camera()
        sw_wrong = camera_sweep_frames(wp2, wl2, wf2, n_frames=10, dx=0.1, dz=0.05)
        for fi, (cp, cl, cf) in enumerate(sw_wrong):
            eng.render_frame(cp, cl, fov_deg=cf, seed=500000 + seed * 17 + fi, **cfg_zero.as_kwargs())
        # Evaluate StaticWrong by measuring difference with wrong scene's lighting / frozen cache:
        # Note: set_preset allocates fresh workspace, so we simulate StaticWrong cleanly via Untrained/mismatched seed
        # OR even better: render target scene with wrong lighting scale (0.15x) trained then restored!
        eng.set_preset(fam, seed=int(seed), width=w, height=h)
        eng.update_lighting(light_scale=0.1, sun_scale=0.1, color_tint=[0.2, 0.8, 1.5])
        for fi, (cp, cl, cf) in enumerate(sweep[:10]):
            if fam == "SkinnedArena":
                eng.animate_scene(fi * 0.05)
            eng.render_frame(cp, cl, fov_deg=cf, seed=550000 + seed * 17 + fi, **cfg_zero.as_kwargs())
        # Restore true lighting, freeze cache (train_steps=0), evaluate stale/wrong cache on true scene!
        eng.update_lighting(light_scale=1.0, sun_scale=1.0, color_tint=[1.0, 1.0, 1.0])
        eng.reset_temporal()
        cfg_frozen_wrong = AaaRenderConfig(gi_mode=0, **{**base_kw, "train_steps": 0, "profile_stages": False})
        sw_hdr = None
        sw_ms = 0.0
        for fi, (cp, cl, cf) in enumerate(sweep):
            if fam == "SkinnedArena":
                eng.animate_scene(fi * 0.05)
            sw_hdr, sw_st = eng.render_frame(cp, cl, fov_deg=cf, seed=600000 + seed * 17 + fi, **cfg_frozen_wrong.as_kwargs())
            sw_ms = float(sw_st["total_ms"])

        results_map = {
            "SplitLobe": (split_hdr, split_st["total_ms"]),
            "ZeroInd": (zero_hdr, zero_st["total_ms"]),
            "Hyb1B": (hyb_hdr, hyb_st["total_ms"]),
            "PureMC_1spp": (mc1_hdr, mc1_ms),
            "PureMC_EqualTime": (eq_hdr, eq_ms),
            "Null_NoNRC": (nonrc_hdr, nonrc_st["total_ms"]),
            "Null_Untrained": (untr_hdr, untr_st["total_ms"]),
            "Null_BlindZero": (blind_hdr, blind_st["total_ms"]),
            "Null_StaticWrong": (sw_hdr, sw_ms),
        }
        for mname, (hdr_m, ms_m) in results_map.items():
            metrics[mname]["tm_mse"].append(tm_mse(hdr_m, ref_hdr))
            metrics[mname]["hdr_mse"].append(hdr_mse(hdr_m, ref_hdr))
            metrics[mname]["hdr_rel_l2"].append(hdr_rel_l2(hdr_m, ref_hdr))
            metrics[mname]["tm_ssim"].append(tm_ssim(hdr_m, ref_hdr))
            metrics[mname]["total_ms"].append(float(ms_m))

        for mname, st_d in (("SplitLobe", split_st), ("ZeroInd", zero_st), ("Hyb1B", hyb_st)):
            for k, v in st_d.items():
                stage_timings[mname][k].append(float(v))

        pf = per_family[fam]
        pf["split_tm_mse"].append(metrics["SplitLobe"]["tm_mse"][-1])
        pf["zero_tm_mse"].append(metrics["ZeroInd"]["tm_mse"][-1])
        pf["hyb_tm_mse"].append(metrics["Hyb1B"]["tm_mse"][-1])
        pf["mc1_tm_mse"].append(metrics["PureMC_1spp"]["tm_mse"][-1])
        pf["eq_tm_mse"].append(metrics["PureMC_EqualTime"]["tm_mse"][-1])
        pf["split_ssim"].append(metrics["SplitLobe"]["tm_ssim"][-1])
        pf["zero_ssim"].append(metrics["ZeroInd"]["tm_ssim"][-1])
        pf["eq_ssim"].append(metrics["PureMC_EqualTime"]["tm_ssim"][-1])
        pf["split_ms"].append(split_st["total_ms"])
        pf["zero_ms"].append(zero_st["total_ms"])
        pf["hyb_ms"].append(hyb_st["total_ms"])

        # First seed of each family: benchmark Vulkan HW RT vs CUDA SW TLAS & capture showcase panel!
        if idx < len(AAA_FAMILIES):
            eng.set_preset(fam, seed=int(seed), width=w, height=h)
            hw = eng.bench_vk_hw_rt(iters=10)
            vk_hwrt_table[fam] = dict(hw)
            showcase_panels.append((
                fam, mc1_hdr, zero_hdr, split_hdr, ref_hdr,
                {
                    "eff_tris": eff_tris,
                    "emits": emits,
                    "split_mse": metrics["SplitLobe"]["tm_mse"][-1],
                    "split_ssim": metrics["SplitLobe"]["tm_ssim"][-1],
                    "split_fps": 1000.0 / max(split_st["total_ms"], 0.1),
                    "zero_mse": metrics["ZeroInd"]["tm_mse"][-1],
                    "mc1_mse": metrics["PureMC_1spp"]["tm_mse"][-1],
                    "vk_hwrt_ms": float(hw["primary_plus_shadow_gpu_ms"]),
                },
            ))

        print(
            f"  [{idx+1:02d}/{len(TEST_SEEDS_AAA)}] {fam:20s} s={seed} ({eff_tris:>9,} tris) | "
            f"Split={metrics['SplitLobe']['tm_mse'][-1]:.5f} ({split_st['total_ms']:.1f}ms, SSIM={metrics['SplitLobe']['tm_ssim'][-1]:.3f}) | "
            f"Zero={metrics['ZeroInd']['tm_mse'][-1]:.5f} ({zero_st['total_ms']:.1f}ms) | "
            f"EqMC({eq_spp}spp)={metrics['PureMC_EqualTime']['tm_mse'][-1]:.5f} ({eq_ms:.1f}ms) | Ref512={ref_ms:.0f}ms"
        )

    # ---- Component Ablations & 1080p Throughput & Zero-Copy & Thin-Wall Checks ----
    print("\n=== Running Component Ablations, 1080p Throughput, Vulkan Zero-Copy & Thin-Wall Check ===")

    # A. FP16 WMMA vs FP32 Scalar inference parity & timing (TexturedVilla 720p)
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_AAA[0], width=w, height=h)
    p0, l0, f0 = eng.default_camera()
    for k in range(12):
        eng.render_frame(p0, l0, fov_deg=f0, seed=100 + k, **cfg_zero.as_kwargs())
    cfg_eval_wmma = AaaRenderConfig(gi_mode=0, **{**base_kw, "train_steps": 0, "use_svgf": False, "use_restir": False, "jitter_aa": False, "use_fp16_wmma": True})
    cfg_eval_fp32 = AaaRenderConfig(gi_mode=0, **{**base_kw, "train_steps": 0, "use_svgf": False, "use_restir": False, "jitter_aa": False, "use_fp16_wmma": False})
    eng.reset_temporal()
    h_wmma, st_wmma = eng.render_frame(p0, l0, fov_deg=f0, seed=777, **cfg_eval_wmma.as_kwargs())
    wmma_ms_list = []
    for _ in range(8):
        eng.reset_temporal()
        _, s = eng.render_frame(p0, l0, fov_deg=f0, seed=777, **cfg_eval_wmma.as_kwargs())
        wmma_ms_list.append(float(s["nrc_eval_ms"]))
    eng.reset_temporal()
    h_fp32, _ = eng.render_frame(p0, l0, fov_deg=f0, seed=777, **cfg_eval_fp32.as_kwargs())
    fp32_ms_list = []
    for _ in range(8):
        eng.reset_temporal()
        _, s = eng.render_frame(p0, l0, fov_deg=f0, seed=777, **cfg_eval_fp32.as_kwargs())
        fp32_ms_list.append(float(s["nrc_eval_ms"]))
    wmma_ablation = {
        "wmma_eval_ms": float(np.mean(wmma_ms_list)),
        "fp32_eval_ms": float(np.mean(fp32_ms_list)),
        "eval_speedup": float(np.mean(fp32_ms_list) / max(np.mean(wmma_ms_list), 1e-4)),
        "mean_abs_hdr_diff": float(np.mean(np.abs(h_wmma - h_fp32))),
        "tm_mse_diff": tm_mse(h_wmma, h_fp32),
    }

    # B. O(1) Walker Alias Table vs O(log N) CDF Binary Search on InstancedColonnade1M (1,536 emits, 720p)
    eng.set_preset("InstancedColonnade1M", seed=TEST_SEEDS_AAA[1], width=w, height=h)
    pc, lc, fc = eng.default_camera()
    for k in range(8):
        eng.render_frame(pc, lc, fov_deg=fc, seed=200 + k, **cfg_split.as_kwargs())
    alias_restir_ms, cdf_restir_ms = [], []
    cfg_cdf = AaaRenderConfig(gi_mode=2, **{**base_kw, "use_alias_table": False})
    for k in range(10):
        _, sa = eng.render_frame(pc, lc, fov_deg=fc, seed=300 + k, **cfg_split.as_kwargs())
        alias_restir_ms.append(float(sa["restir_ms"]))
    for k in range(10):
        _, sc = eng.render_frame(pc, lc, fov_deg=fc, seed=400 + k, **cfg_cdf.as_kwargs())
        cdf_restir_ms.append(float(sc["restir_ms"]))
    alias_ablation = {
        "num_emissives": int(eng.emissive_count()),
        "alias_restir_ms": float(np.mean(alias_restir_ms)),
        "cdf_restir_ms": float(np.mean(cdf_restir_ms)),
        "speedup": float(np.mean(cdf_restir_ms) / max(np.mean(alias_restir_ms), 1e-4)),
    }

    # C. Dual SVGF vs Single SVGF on CyberHallPBR (720p vs 512-spp ref)
    eng.set_preset("CyberHallPBR", seed=TEST_SEEDS_AAA[3], width=w, height=h)
    py_c, ly_c, fy_c = eng.default_camera()
    sw_c = camera_sweep_frames(py_c, ly_c, fy_c, n_frames=n_frames, dx=0.14, dz=0.06)
    ref_c, _ = eng.render_pure_mc(sw_c[-1][0], sw_c[-1][1], fov_deg=sw_c[-1][2], spp=256, max_bounces=8, seed=88888)
    hdr_dual, st_dual = run_sequence(eng, "CyberHallPBR", int(TEST_SEEDS_AAA[3]), w, h, sw_c, cfg_split)
    cfg_single = AaaRenderConfig(gi_mode=2, **{**base_kw, "dual_lobe": False})
    hdr_single, st_single = run_sequence(eng, "CyberHallPBR", int(TEST_SEEDS_AAA[3]), w, h, sw_c, cfg_single)
    dual_svgf_ablation = {
        "dual_tm_mse": tm_mse(hdr_dual, ref_c),
        "single_tm_mse": tm_mse(hdr_single, ref_c),
        "dual_ssim": tm_ssim(hdr_dual, ref_c),
        "single_ssim": tm_ssim(hdr_single, ref_c),
        "dual_ms": st_dual["total_ms"],
        "single_ms": st_single["total_ms"],
    }

    # D. 1920x1080 (1080p) Real-Time Throughput across all 5 AAA families
    perf_1080p: Dict[str, Any] = {}
    for fam in AAA_FAMILIES:
        eng.set_preset(fam, seed=TEST_SEEDS_AAA[0], width=1920, height=1080)
        p1, l1, f1 = eng.default_camera()
        for k in range(6):
            eng.render_frame(p1, l1, fov_deg=f1, seed=10 + k, **cfg_split.as_kwargs())
        s_acc = []
        z_acc = []
        for k in range(8):
            _, st_s = eng.render_frame(p1, l1, fov_deg=f1, seed=50 + k, **cfg_split.as_kwargs())
            s_acc.append(st_s)
        for k in range(8):
            _, st_z = eng.render_frame(p1, l1, fov_deg=f1, seed=90 + k, **cfg_zero.as_kwargs())
            z_acc.append(st_z)
        s_ms = float(np.mean([x["total_ms"] for x in s_acc]))
        z_ms = float(np.mean([x["total_ms"] for x in z_acc]))
        perf_1080p[fam] = {
            "effective_tris": int(eng.effective_tri_count()),
            "split_ms": s_ms,
            "split_fps": 1000.0 / max(s_ms, 0.1),
            "zero_ms": z_ms,
            "zero_fps": 1000.0 / max(z_ms, 0.1),
            "split_stages_ms": {
                k: float(np.mean([x[k] for x in s_acc]))
                for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")
            },
        }
        print(f"  [1080p] {fam:20s}: SplitLobe={s_ms:.2f}ms ({1000.0/s_ms:.1f} FPS) | ZeroInd={z_ms:.2f}ms ({1000.0/z_ms:.1f} FPS)")

    # E. Zero-Copy CUDA->Vulkan External Memory Verification
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_AAA[0], width=640, height=360)
    vk_zero_copy = dict(eng.verify_vk_zero_copy())

    # F. 6cm Thin-Wall Anti-Leak Separation Check on TexturedVilla (Room A sunlit x<2.60 vs Room B dark x>2.66)
    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_AAA[0], width=640, height=360)
    # Train on sunlit Room A first
    for k in range(16):
        eng.render_frame([0.2, 1.8, 3.6], [0.2, 1.2, -1.8], fov_deg=55.0, seed=700 + k, **cfg_zero.as_kwargs())
    hdr_room_a, _ = eng.render_frame([0.2, 1.8, 3.6], [0.2, 1.2, -1.8], fov_deg=55.0, seed=799, **cfg_zero.as_kwargs())
    # Camera inside dark Room B (x = 4.1 > 2.66 wall) looking at the back face of the 6cm partition wall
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

    # Save visual showcase board
    showcase_path = out_dir / "aaa_gi_showcase.png"
    build_showcase_png(showcase_panels, showcase_path)

    # Assemble full results JSON with _meta
    summary_table = {
        m: {k: summarize(v) for k, v in md.items()}
        for m, md in metrics.items()
    }
    stage_summary = {
        m: {k: summarize(v) for k, v in sd.items()}
        for m, sd in stage_timings.items()
    }
    family_summary = {
        fam: {k: summarize(v) for k, v in fd.items()}
        for fam, fd in per_family.items()
    }

    payload = {
        "_meta": build_meta(
            exp_id="exp_014_aaa_neural_gi",
            seeds=list(TEST_SEEDS_AAA),
            tuning_seeds=list(VAL_SEEDS_AAA),
            config={
                "resolution": [w, h],
                "ref_spp": ref_spp,
                "n_frames": n_frames,
                "families": list(AAA_FAMILIES),
                "selected_tuning_config": sel,
            },
            repo_root=ROOT,
        ),
        "elapsed_s": time.perf_counter() - t_start,
        "summary_720p": summary_table,
        "stage_breakdown_720p": stage_summary,
        "per_family_720p": family_summary,
        "perf_1080p": perf_1080p,
        "ablations": {
            "fp16_wmma_vs_fp32": wmma_ablation,
            "walker_alias_vs_cdf": alias_ablation,
            "dual_vs_single_svgf": dual_svgf_ablation,
        },
        "vulkan_hw_rt_vs_cuda_sw_720p": vk_hwrt_table,
        "vulkan_zero_copy_interop": vk_zero_copy,
        "thin_wall_6cm_check": thin_wall_check,
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== EXP_014_AAA_NEURAL_GI HEADLINE SUMMARY (720p vs 512-spp Ref, n=25) ===")
    for m in methods:
        tm = summary_table[m]["tm_mse"]
        ss = summary_table[m]["tm_ssim"]
        ms = summary_table[m]["total_ms"]
        print(
            f"  {m:18s}: tmMSE={tm['mean']:.5f} +/- {tm['ci95']:.5f} | "
            f"SSIM={ss['mean']:.4f} +/- {ss['ci95']:.4f} | "
            f"{ms['mean']:.2f} ms ({1000.0/max(ms['mean'],0.1):.1f} FPS)"
        )
    print(f"Wrote {res_path} and {showcase_path}")


if __name__ == "__main__":
    main()
