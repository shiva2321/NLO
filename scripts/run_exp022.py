"""Frozen held-out evaluation for exp_022_nbsrf5_neural_first (TEST_SEEDS_EXP22 = 27000..27027, n=28).

Runs all 18 systems/baselines/ablations/null controls at 1280x720 against converged 512-spp 8-bounce
unbiased Pure MC references, plus 1920x1080 throughput, static f2f flicker, OOD .obj/.mtl check,
6cm thin-wall check, Vulkan zero-copy parity, and 7-family official showcase grid.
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
    TEST_SEEDS_EXP22,
    VAL_SEEDS_EXP22,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)

SUNLIT_FAMILIES = ("CrytekSponza", "InstancedColonnade1M", "TexturedVilla", "SkinnedArena", "ObjMuseum")
ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")


def summarize(vals: List[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = int(len(arr))
    mean = float(np.mean(arr)) if n > 0 else 0.0
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    ci95 = float(1.96 * sd / math.sqrt(max(n, 1))) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "ci95": ci95,
        "min": float(np.min(arr)) if n > 0 else 0.0,
        "max": float(np.max(arr)) if n > 0 else 0.0,
        "values": [float(v) for v in arr],
    }


def query_gpu_env() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu": parts[0] if len(parts) > 0 else "",
            "util_pct": float(parts[1]) if len(parts) > 1 else -1.0,
            "vram_mb": float(parts[2]) if len(parts) > 2 else -1.0,
            "power_w": float(parts[3]) if len(parts) > 3 else -1.0,
            "temp_c": float(parts[4]) if len(parts) > 4 else -1.0,
            "sm_mhz": float(parts[5]) if len(parts) > 5 else -1.0,
        }
    except Exception as exc:
        return {"error": str(exc)}


def thermal_guard() -> None:
    env = query_gpu_env()
    temp = float(env.get("temp_c", 0.0))
    if temp >= 83.0:
        print(f"  [thermal_guard] GPU at {temp:.0f}C, pausing 4s...", flush=True)
        time.sleep(4.0)


def build_ood_courtyard_obj() -> Tuple[str, str]:
    mtl = "\n".join([
        "newmtl stone_paving",
        "Kd 0.54 0.51 0.46",
        "Pr 0.78",
        "newmtl bronze_arch",
        "Kd 0.68 0.48 0.24",
        "Ks 0.88 0.72 0.42",
        "Pm 0.85",
        "Pr 0.24",
        "newmtl slate_bridge",
        "Kd 0.22 0.24 0.28",
        "Ks 0.55 0.58 0.62",
        "Pr 0.16",
        "newmtl lantern_glow",
        "Kd 0.0 0.0 0.0",
        "Ke 14.0 9.5 4.2",
    ])
    verts: List[Tuple[float, float, float]] = []
    faces: List[Tuple[str, Tuple[int, int, int]]] = []

    def add_box(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, mat: str) -> None:
        b = len(verts) + 1
        pts = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        verts.extend(pts)
        quads = [
            (0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7),
            (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0),
        ]
        for a, c1, c2, d in quads:
            faces.append((mat, (b + a, b + c1, b + c2)))
            faces.append((mat, (b + a, b + c2, b + d)))

    add_box(-6.0, -0.2, -6.0, 6.0, 0.0, 6.0, "stone_paving")
    add_box(-6.0, 0.0, -6.0, 6.0, 3.6, -5.6, "stone_paving")
    add_box(-6.0, 0.0, -6.0, -5.6, 3.6, 6.0, "stone_paving")
    add_box(5.6, 0.0, -6.0, 6.0, 3.6, 6.0, "stone_paving")
    add_box(-1.6, 0.0, -4.0, 1.6, 0.35, 3.2, "slate_bridge")
    add_box(-1.6, 0.35, -4.0, -1.35, 0.95, 3.2, "bronze_arch")
    add_box(1.35, 0.35, -4.0, 1.6, 0.95, 3.2, "bronze_arch")
    add_box(-2.4, 0.0, -3.5, -1.8, 3.4, -2.9, "bronze_arch")
    add_box(1.8, 0.0, -3.5, 2.4, 3.4, -2.9, "bronze_arch")
    add_box(-2.6, 3.4, -3.6, 2.6, 4.0, -2.8, "stone_paving")
    add_box(-3.6, 0.0, -0.5, -2.9, 2.8, 0.2, "bronze_arch")
    add_box(2.9, 0.0, -0.5, 3.6, 2.8, 0.2, "bronze_arch")
    add_box(-0.35, 2.9, -3.3, 0.35, 3.3, -2.7, "lantern_glow")
    add_box(-3.45, 2.8, -0.35, -3.05, 3.15, 0.05, "lantern_glow")

    lines = ["mtllib courtyard.mtl"]
    lines.extend(f"v {x:.5f} {y:.5f} {z:.5f}" for (x, y, z) in verts)
    cur_m = None
    for m, (i0, i1, i2) in faces:
        if m != cur_m:
            lines.append(f"usemtl {m}")
            cur_m = m
        lines.append(f"f {i0} {i1} {i2}")
    return "\n".join(lines), mtl


def run_sweep(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    measure_f2f: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    frame_times: List[float] = []
    gbufs, restirs, trains, evals, svgfs = [], [], [], [], []
    last_hdr = None
    last_st: Dict[str, Any] = {}
    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam in ANIM_FAMILIES:
            eng.animate_scene(fi * 0.05)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= 8:
            frame_times.append(float(st["total_ms"]))
            if cfg.profile_stages:
                gbufs.append(float(st["gbuf_ms"]))
                restirs.append(float(st["restir_ms"]))
                trains.append(float(st["nrc_train_ms"]))
                evals.append(float(st["nrc_eval_ms"]))
                svgfs.append(float(st["svgf_ms"]))
        last_hdr = hdr
        last_st = st

    f2f_val = 0.0
    if measure_f2f and last_hdr is not None:
        cp, cl, cf = sweep[-1]
        prev = last_hdr
        diffs = []
        for sf in range(16, 20):
            hdr_s, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + sf, **cfg.as_kwargs())
            diffs.append(float(np.mean(np.abs(hdr_s.astype(np.float64) - prev.astype(np.float64)))))
            prev = hdr_s
        f2f_val = float(np.mean(diffs))

    agg_st = dict(last_st)
    agg_st["steady_total_ms"] = float(np.mean(frame_times))
    if gbufs:
        agg_st["steady_gbuf_ms"] = float(np.mean(gbufs))
        agg_st["steady_restir_ms"] = float(np.mean(restirs))
        agg_st["steady_nrc_train_ms"] = float(np.mean(trains))
        agg_st["steady_nrc_eval_ms"] = float(np.mean(evals))
        agg_st["steady_svgf_ms"] = float(np.mean(svgfs))
    return last_hdr, agg_st, f2f_val


def make_showcase_board(
    tiles: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    cols = ["PureMC_1spp", "NBSRF3_HWRT", "NBSRF35_HWRT", "NBSRF5_HWRT", "Ref_512spp"]
    col_titles = [
        "Pure MC 1-spp",
        "N-BSRF 3.0 (m7)",
        "N-BSRF 3.5 Hybrid (m9)",
        "N-BSRF 5.0 Neural-First (m10)",
        "512-spp 8-Bounce MC Ref",
    ]
    tw, th = 384, 216
    pad_top = 34
    pad_row = 26
    w_img = tw * len(cols)
    h_img = pad_top + (th + pad_row) * len(EXP15_FAMILIES)
    board = Image.new("RGB", (w_img, h_img), (16, 18, 22))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, w_img, pad_top], fill=(22, 26, 34))
    for ci, title in enumerate(col_titles):
        draw.text((ci * tw + 12, 10), title, fill=(140, 230, 255) if ci == 3 else (220, 226, 235))
    for ri, fam in enumerate(EXP15_FAMILIES):
        y0 = pad_top + ri * (th + pad_row)
        draw.rectangle([0, y0, w_img, y0 + pad_row], fill=(24, 28, 36))
        draw.text((12, y0 + 6), fam, fill=(255, 220, 130))
        for ci, ckey in enumerate(cols):
            rgb = tiles[fam][ckey]
            im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
            board.paste(im, (ci * tw, y0 + pad_row))
    board.save(out_path)


def main() -> None:
    out_dir = ROOT / "results" / "exp_022_nbsrf5_neural_first"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")
    tuning_path = out_dir / "tuning_log.json"
    if not tuning_path.exists():
        raise FileNotFoundError("Missing tuning_log.json; run scripts/tune_exp022.py first.")
    sel = json.loads(tuning_path.read_text(encoding="utf-8"))["selected"]["config"]

    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting exp_022_nbsrf5_neural_first with selected config: {sel}", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512

    hw_methods = [
        "NBSRF5_HWRT",
        "Ablation_NoGuide",
        "Ablation_NoShadowHead",
        "NBSRF35_HWRT",
        "NBSRF3_HWRT",
        "NBSRF4_HWRT",
        "CV-NBSRF_TAA_HWRT",
        "Null_UniformCV",
        "Null_NoNRC",
        "Null_Untrained",
        "Null_BlindZero",
        "Null_StaticWrong",
    ]
    sw_methods = [
        "NBSRF5_SW",
        "N-BSRF_Gated_ep15",
        "SingleHead_NRC_Split",
        "SingleHead_NRC_ZeroInd",
        "ReSTIR_GI",
    ]
    all_methods = hw_methods + ["PureMC_1spp", "PureMC_EqualTime"] + sw_methods
    f2f_targets = ["NBSRF5_HWRT", "Ablation_NoGuide", "NBSRF35_HWRT", "NBSRF3_HWRT", "NBSRF4_HWRT", "CV-NBSRF_TAA_HWRT", "N-BSRF_Gated_ep15", "SingleHead_NRC_Split", "ReSTIR_GI"]
    stage_targets = ["NBSRF5_HWRT", "NBSRF5_SW", "Ablation_NoGuide", "Ablation_NoShadowHead", "NBSRF35_HWRT", "NBSRF3_HWRT", "NBSRF4_HWRT", "CV-NBSRF_TAA_HWRT"]

    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "tm_ssim": [], "hdr_mse": [], "total_ms": [], "max_hdr": []}
        for m in all_methods
    }
    ray_stats: Dict[str, Dict[str, List[float]]] = {
        m: {"shad_skip": [], "shad_skip_sunlit": [], "diff_skip": [], "spec_skip": [], "total_bounce_rays": []}
        for m in ("NBSRF5_HWRT", "NBSRF5_SW", "Ablation_NoGuide", "Ablation_NoShadowHead", "NBSRF35_HWRT", "NBSRF3_HWRT", "NBSRF4_HWRT", "Null_UniformCV")
    }
    f2f_metrics: Dict[str, List[float]] = {m: [] for m in f2f_targets}
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {"gbuf_ms": [], "restir_ms": [], "nrc_train_ms": [], "nrc_eval_ms": [], "svgf_ms": [], "total_ms": []}
        for m in stage_targets
    }
    per_family: Dict[str, Dict[str, List[float]]] = {
        fam: {
            "NBSRF5_HWRT_tm_mse": [],
            "NBSRF5_HWRT_tm_ssim": [],
            "NBSRF5_HWRT_ms": [],
            "NBSRF5_HWRT_shad_skip": [],
            "NBSRF5_HWRT_diff_skip": [],
            "NBSRF5_HWRT_spec_skip": [],
            "NBSRF5_SW_tm_mse": [],
            "NBSRF5_SW_ms": [],
            "Ablation_NoGuide_tm_mse": [],
            "Ablation_NoShadowHead_tm_mse": [],
            "NBSRF35_HWRT_tm_mse": [],
            "NBSRF35_HWRT_tm_ssim": [],
            "NBSRF35_HWRT_ms": [],
            "NBSRF3_HWRT_tm_mse": [],
            "NBSRF3_HWRT_tm_ssim": [],
            "NBSRF3_HWRT_ms": [],
            "NBSRF4_HWRT_tm_mse": [],
            "NBSRF4_HWRT_ms": [],
            "CV-NBSRF_TAA_HWRT_tm_mse": [],
            "Null_UniformCV_tm_mse": [],
            "ReSTIR_GI_tm_mse": [],
            "PureMC_EqualTime_tm_mse": [],
        }
        for fam in EXP15_FAMILIES
    }

    eng = nlo_rs.RustAaaGiEngine(0)

    cfg_v5_hw = AaaRenderConfig(
        gi_mode=10,
        use_restir=True,
        use_alias_table=True,
        use_fp16_wmma=True,
        dual_lobe=True,
        use_svgf=True,
        use_nrc=True,
        train_steps=int(sel["train_steps"]),
        train_rays=int(sel["train_rays"]),
        lr=float(sel["lr"]),
        ema_decay=float(sel["ema_decay"]),
        tau_unc=0.0,
        unc_mode=0,
        use_hwrt=True,
        use_shadow_head=True,
        profile_stages=True,
    )
    cfg_v5_noguide = AaaRenderConfig(**{**cfg_v5_hw.__dict__, "unc_mode": 5})
    cfg_v5_noshad = AaaRenderConfig(**{**cfg_v5_hw.__dict__, "use_shadow_head": False})
    cfg_v35_hw = AaaRenderConfig(
        gi_mode=9,
        use_restir=True,
        use_alias_table=True,
        use_fp16_wmma=True,
        dual_lobe=True,
        use_svgf=True,
        use_nrc=True,
        train_steps=4,
        train_rays=2048,
        lr=0.016,
        ema_decay=0.86,
        tau_unc=0.0,
        unc_mode=0,
        use_hwrt=True,
        use_shadow_head=True,
        profile_stages=True,
    )
    cfg_v3_hw = AaaRenderConfig(**{**cfg_v35_hw.__dict__, "gi_mode": 7})
    cfg_v4_hw = AaaRenderConfig(
        gi_mode=8,
        use_restir=True,
        use_alias_table=True,
        use_fp16_wmma=True,
        dual_lobe=True,
        use_svgf=True,
        use_nrc=True,
        train_steps=2,
        train_rays=1536,
        lr=0.018,
        ema_decay=0.86,
        tau_unc=0.22,
        unc_mode=0,
        use_hwrt=True,
        use_shadow_head=True,
        profile_stages=True,
    )
    cfg_m6_hw = AaaRenderConfig(**{**cfg_v3_hw.__dict__, "gi_mode": 6, "train_steps": 3, "use_shadow_head": False})
    cfg_null_nonrc = AaaRenderConfig(
        gi_mode=10, use_hwrt=True, use_shadow_head=False, use_nrc=False, train_steps=0, profile_stages=False
    )
    cfg_null_untrained = AaaRenderConfig(
        gi_mode=10, use_hwrt=True, use_shadow_head=True, use_nrc=True, train_steps=0, tau_unc=0.0, profile_stages=False
    )
    cfg_null_blind = AaaRenderConfig(**{**cfg_v5_hw.__dict__, "blind_zero": True, "profile_stages": False})
    cfg_null_static_eval = AaaRenderConfig(**{**cfg_v5_hw.__dict__, "train_steps": 0, "profile_stages": False})

    # Warmup 10 frames before benchmarking
    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP22[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    for k in range(10):
        eng.render_frame(wp, wl, fov_deg=wf, seed=70 + k, **cfg_v5_hw.as_kwargs())

    ref_cache_f32: List[np.ndarray] = []
    sweeps_cache: List[Tuple[str, int, List[Tuple[List[float], List[float], float]]]] = []
    showcase_tiles: Dict[str, Dict[str, np.ndarray]] = {fam: {} for fam in EXP15_FAMILIES}

    # === PHASE A: Persistent Vulkan HW RT + 512-spp PureMC refs across all 28 scenes ===
    print("\n[Phase A/2] Running HWRT methods + 512-spp MC references across n=28 scenes...", flush=True)
    for idx, seed in enumerate(TEST_SEEDS_EXP22):
        fam = EXP15_FAMILIES[idx % len(EXP15_FAMILIES)]
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)
        sweeps_cache.append((fam, int(seed), sweep))

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=8, use_alias_table=True, seed=270000 + seed)
        ref_cache_f32.append(ref_hdr.copy())
        if idx < len(EXP15_FAMILIES):
            showcase_tiles[fam]["Ref_512spp"] = aces_tonemap(ref_hdr)

        if fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)

        def record_hw(mname: str, hdr: np.ndarray, st: Dict[str, Any], f2f: float, do_stages: bool = True) -> float:
            mse = tm_mse(hdr, ref_hdr)
            ssim = tm_ssim(hdr, ref_hdr)
            hmse = hdr_mse(hdr, ref_hdr)
            ms = float(st["steady_total_ms"])
            metrics[mname]["tm_mse"].append(mse)
            metrics[mname]["tm_ssim"].append(ssim)
            metrics[mname]["hdr_mse"].append(hmse)
            metrics[mname]["total_ms"].append(ms)
            metrics[mname]["max_hdr"].append(float(np.max(hdr)))
            if mname in f2f_metrics:
                f2f_metrics[mname].append(f2f)
            if do_stages and mname in stage_timings:
                for k in stage_timings[mname]:
                    stage_timings[mname][k].append(float(st[f"steady_{k}"]))
            if mname in ray_stats:
                d_sk, d_tr = float(st["diffuse_rays_skipped"]), float(st["diffuse_rays_traced"])
                s_sk, s_tr = float(st["glossy_rays_skipped"]), float(st["glossy_rays_traced"])
                sh_sk, sh_tr = float(st["shad_rays_skipped"]), float(st["shad_rays_traced"])
                ray_stats[mname]["shad_skip"].append(sh_sk / max(sh_sk + sh_tr, 1.0))
                if fam in SUNLIT_FAMILIES:
                    ray_stats[mname]["shad_skip_sunlit"].append(sh_sk / max(sh_sk + sh_tr, 1.0))
                ray_stats[mname]["diff_skip"].append(d_sk / max(d_sk + d_tr, 1.0))
                ray_stats[mname]["spec_skip"].append(s_sk / max(s_sk + s_tr, 1.0))
                ray_stats[mname]["total_bounce_rays"].append(d_tr + s_tr)
            return mse

        # 1. NBSRF5_HWRT (Primary)
        eng.reset_cache(seed + 101)
        hdr_v5, st_v5, f2f_v5 = run_sweep(eng, fam, seed, sweep, cfg_v5_hw, measure_f2f=True)
        mse_v5 = record_hw("NBSRF5_HWRT", hdr_v5, st_v5, f2f_v5)
        ms_v5 = float(st_v5["steady_total_ms"])
        d_sk, d_tr = float(st_v5["diffuse_rays_skipped"]), float(st_v5["diffuse_rays_traced"])
        s_sk, s_tr = float(st_v5["glossy_rays_skipped"]), float(st_v5["glossy_rays_traced"])
        sh_sk, sh_tr = float(st_v5["shad_rays_skipped"]), float(st_v5["shad_rays_traced"])
        diff_sk_frac = d_sk / max(d_sk + d_tr, 1.0)
        spec_sk_frac = s_sk / max(s_sk + s_tr, 1.0)
        shad_sk_frac = sh_sk / max(sh_sk + sh_tr, 1.0)
        matched_bounce_frac = (d_tr + s_tr) / max(d_sk + d_tr + s_sk + s_tr, 1.0)
        per_family[fam]["NBSRF5_HWRT_tm_mse"].append(mse_v5)
        per_family[fam]["NBSRF5_HWRT_tm_ssim"].append(tm_ssim(hdr_v5, ref_hdr))
        per_family[fam]["NBSRF5_HWRT_ms"].append(ms_v5)
        per_family[fam]["NBSRF5_HWRT_shad_skip"].append(shad_sk_frac)
        per_family[fam]["NBSRF5_HWRT_diff_skip"].append(diff_sk_frac)
        per_family[fam]["NBSRF5_HWRT_spec_skip"].append(spec_sk_frac)
        if idx < len(EXP15_FAMILIES):
            showcase_tiles[fam]["NBSRF5_HWRT"] = aces_tonemap(hdr_v5)

        # 2. Ablation_NoGuide (disables Folded-vMF path guiding, unc_mode = 5)
        eng.reset_cache(seed + 102)
        hdr_ng, st_ng, f2f_ng = run_sweep(eng, fam, seed, sweep, cfg_v5_noguide, measure_f2f=True)
        mse_ng = record_hw("Ablation_NoGuide", hdr_ng, st_ng, f2f_ng)
        per_family[fam]["Ablation_NoGuide_tm_mse"].append(mse_ng)

        # 3. Ablation_NoShadowHead
        eng.reset_cache(seed + 103)
        hdr_ns, st_ns, _ = run_sweep(eng, fam, seed, sweep, cfg_v5_noshad)
        mse_ns = record_hw("Ablation_NoShadowHead", hdr_ns, st_ns, 0.0)
        per_family[fam]["Ablation_NoShadowHead_tm_mse"].append(mse_ns)

        # 4. NBSRF35_HWRT (exp_021 baseline)
        eng.reset_cache(seed + 104)
        hdr_v35, st_v35, f2f_v35 = run_sweep(eng, fam, seed, sweep, cfg_v35_hw, measure_f2f=True)
        mse_v35 = record_hw("NBSRF35_HWRT", hdr_v35, st_v35, f2f_v35)
        per_family[fam]["NBSRF35_HWRT_tm_mse"].append(mse_v35)
        per_family[fam]["NBSRF35_HWRT_tm_ssim"].append(tm_ssim(hdr_v35, ref_hdr))
        per_family[fam]["NBSRF35_HWRT_ms"].append(float(st_v35["steady_total_ms"]))
        if idx < len(EXP15_FAMILIES):
            showcase_tiles[fam]["NBSRF35_HWRT"] = aces_tonemap(hdr_v35)

        # 5. NBSRF3_HWRT (exp_019 baseline)
        eng.reset_cache(seed + 105)
        hdr_v3, st_v3, f2f_v3 = run_sweep(eng, fam, seed, sweep, cfg_v3_hw, measure_f2f=True)
        mse_v3 = record_hw("NBSRF3_HWRT", hdr_v3, st_v3, f2f_v3)
        per_family[fam]["NBSRF3_HWRT_tm_mse"].append(mse_v3)
        per_family[fam]["NBSRF3_HWRT_tm_ssim"].append(tm_ssim(hdr_v3, ref_hdr))
        per_family[fam]["NBSRF3_HWRT_ms"].append(float(st_v3["steady_total_ms"]))
        if idx < len(EXP15_FAMILIES):
            showcase_tiles[fam]["NBSRF3_HWRT"] = aces_tonemap(hdr_v3)

        # 6. NBSRF4_HWRT (exp_020 baseline)
        eng.reset_cache(seed + 106)
        hdr_v4, st_v4, f2f_v4 = run_sweep(eng, fam, seed, sweep, cfg_v4_hw, measure_f2f=True)
        mse_v4 = record_hw("NBSRF4_HWRT", hdr_v4, st_v4, f2f_v4)
        per_family[fam]["NBSRF4_HWRT_tm_mse"].append(mse_v4)
        per_family[fam]["NBSRF4_HWRT_ms"].append(float(st_v4["steady_total_ms"]))

        # 7. CV-NBSRF_TAA_HWRT (exp_017 baseline)
        eng.reset_cache(seed + 107)
        hdr_m6, st_m6, f2f_m6 = run_sweep(eng, fam, seed, sweep, cfg_m6_hw, measure_f2f=True)
        mse_m6 = record_hw("CV-NBSRF_TAA_HWRT", hdr_m6, st_m6, f2f_m6)
        per_family[fam]["CV-NBSRF_TAA_HWRT_tm_mse"].append(mse_m6)

        # 8. Null_UniformCV (ray-budget-matched uniform random CV probability)
        cfg_ucv = AaaRenderConfig(**{**cfg_v5_hw.__dict__, "unc_mode": 3, "tau_unc": matched_bounce_frac, "profile_stages": False})
        eng.reset_cache(seed + 108)
        hdr_ucv, st_ucv, _ = run_sweep(eng, fam, seed, sweep, cfg_ucv)
        mse_ucv = record_hw("Null_UniformCV", hdr_ucv, st_ucv, 0.0, do_stages=False)
        per_family[fam]["Null_UniformCV_tm_mse"].append(mse_ucv)

        # 9. Null_NoNRC, Null_Untrained, Null_BlindZero
        for nm, ncfg in [
            ("Null_NoNRC", cfg_null_nonrc),
            ("Null_Untrained", cfg_null_untrained),
            ("Null_BlindZero", cfg_null_blind),
        ]:
            eng.reset_cache(seed + 109)
            nh, nst, _ = run_sweep(eng, fam, seed, sweep, ncfg)
            record_hw(nm, nh, nst, 0.0, do_stages=False)

        # 10. Null_StaticWrong
        eng.reset_cache(seed + 110)
        eng.update_lighting(light_scale=0.12, sun_scale=0.10, color_tint=[0.18, 0.72, 1.05])
        run_sweep(eng, fam, seed, sweep[:12], cfg_v5_hw)
        eng.update_lighting(light_scale=1.0, sun_scale=1.0, color_tint=[1.0, 1.0, 1.0])
        eng.reset_temporal()
        sh, sst, _ = run_sweep(eng, fam, seed, sweep, cfg_null_static_eval)
        record_hw("Null_StaticWrong", sh, sst, 0.0, do_stages=False)

        # 11. PureMC_1spp & PureMC_EqualTime
        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=8, use_alias_table=True, seed=9000 + seed)
        metrics["PureMC_1spp"]["tm_mse"].append(tm_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["tm_ssim"].append(tm_ssim(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["hdr_mse"].append(hdr_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["total_ms"].append(float(mc1_ms))
        if idx < len(EXP15_FAMILIES):
            showcase_tiles[fam]["PureMC_1spp"] = aces_tonemap(mc1_hdr)

        eq_spp = max(2, int(round(ms_v5 / max(float(mc1_ms), 0.5))))
        mce_hdr, mce_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=8, use_alias_table=True, seed=9500 + seed)
        mse_mce = tm_mse(mce_hdr, ref_hdr)
        metrics["PureMC_EqualTime"]["tm_mse"].append(mse_mce)
        metrics["PureMC_EqualTime"]["tm_ssim"].append(tm_ssim(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["hdr_mse"].append(hdr_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["total_ms"].append(float(mce_ms))
        per_family[fam]["PureMC_EqualTime_tm_mse"].append(mse_mce)

        print(
            f"  [HWRT {idx+1:2d}/28 {fam:20s}] v5_mse={mse_v5:.5f} (ng={mse_ng:.5f}, v35={mse_v35:.5f}, v3={mse_v3:.5f}) "
            f"ms={ms_v5:.1f} d_sk={diff_sk_frac*100:.1f}% s_sk={spec_sk_frac*100:.1f}% sh_sk={shad_sk_frac*100:.1f}%",
            flush=True,
        )
        thermal_guard()

    # === PHASE B: CUDA SW TLAS across the exact same 28 scenes ===
    print("\n[Phase B/2] Running SW TLAS baselines + NBSRF5_SW across n=28 scenes...", flush=True)
    cfg_v5_sw = AaaRenderConfig(**{**cfg_v5_hw.__dict__, "use_hwrt": False, "profile_stages": True})
    cfg_ep15 = AaaRenderConfig(
        gi_mode=4, train_steps=3, train_rays=2048, lr=0.015, ema_decay=0.90,
        tau_unc=0.70, unc_mode=0, use_hwrt=False, profile_stages=False,
    )
    cfg_sh_split = AaaRenderConfig(
        gi_mode=2, train_steps=3, train_rays=2048, lr=0.015, ema_decay=0.90,
        use_hwrt=False, profile_stages=False,
    )
    cfg_sh_zero = AaaRenderConfig(
        gi_mode=0, train_steps=3, train_rays=2048, lr=0.015, ema_decay=0.90,
        use_hwrt=False, profile_stages=False,
    )
    cfg_restir = AaaRenderConfig(
        gi_mode=3, use_nrc=False, train_steps=0, use_hwrt=False, profile_stages=False,
    )

    for idx, (fam, seed, sweep) in enumerate(sweeps_cache):
        ref_hdr = ref_cache_f32[idx]
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=False)

        eng.reset_cache(seed + 101)
        hdr_sw, st_sw, _ = run_sweep(eng, fam, seed, sweep, cfg_v5_sw)
        mse_sw = tm_mse(hdr_sw, ref_hdr)
        ms_sw = float(st_sw["steady_total_ms"])
        metrics["NBSRF5_SW"]["tm_mse"].append(mse_sw)
        metrics["NBSRF5_SW"]["tm_ssim"].append(tm_ssim(hdr_sw, ref_hdr))
        metrics["NBSRF5_SW"]["hdr_mse"].append(hdr_mse(hdr_sw, ref_hdr))
        metrics["NBSRF5_SW"]["total_ms"].append(ms_sw)
        metrics["NBSRF5_SW"]["max_hdr"].append(float(np.max(hdr_sw)))
        per_family[fam]["NBSRF5_SW_tm_mse"].append(mse_sw)
        per_family[fam]["NBSRF5_SW_ms"].append(ms_sw)
        for k in stage_timings["NBSRF5_SW"]:
            stage_timings["NBSRF5_SW"][k].append(float(st_sw[f"steady_{k}"]))
        sh_sw_sk, sh_sw_tr = float(st_sw["shad_rays_skipped"]), float(st_sw["shad_rays_traced"])
        shad_sw = sh_sw_sk / max(sh_sw_sk + sh_sw_tr, 1.0)
        ray_stats["NBSRF5_SW"]["shad_skip"].append(shad_sw)
        if fam in SUNLIT_FAMILIES:
            ray_stats["NBSRF5_SW"]["shad_skip_sunlit"].append(shad_sw)
        ray_stats["NBSRF5_SW"]["diff_skip"].append(float(st_sw["diffuse_rays_skipped"]) / max(float(st_sw["diffuse_rays_skipped"]) + float(st_sw["diffuse_rays_traced"]), 1.0))
        ray_stats["NBSRF5_SW"]["spec_skip"].append(float(st_sw["glossy_rays_skipped"]) / max(float(st_sw["glossy_rays_skipped"]) + float(st_sw["glossy_rays_traced"]), 1.0))
        ray_stats["NBSRF5_SW"]["total_bounce_rays"].append(float(st_sw["diffuse_rays_traced"]) + float(st_sw["glossy_rays_traced"]))

        for nm, bcfg, do_f2f in [
            ("N-BSRF_Gated_ep15", cfg_ep15, True),
            ("SingleHead_NRC_Split", cfg_sh_split, True),
            ("SingleHead_NRC_ZeroInd", cfg_sh_zero, False),
            ("ReSTIR_GI", cfg_restir, True),
        ]:
            eng.reset_cache(seed + 201)
            bh, bst, bf2f = run_sweep(eng, fam, seed, sweep, bcfg, measure_f2f=do_f2f)
            bmse = tm_mse(bh, ref_hdr)
            metrics[nm]["tm_mse"].append(bmse)
            metrics[nm]["tm_ssim"].append(tm_ssim(bh, ref_hdr))
            metrics[nm]["hdr_mse"].append(hdr_mse(bh, ref_hdr))
            metrics[nm]["total_ms"].append(float(bst["steady_total_ms"]))
            if do_f2f:
                f2f_metrics[nm].append(bf2f)
            if nm == "ReSTIR_GI":
                per_family[fam]["ReSTIR_GI_tm_mse"].append(bmse)

        print(f"  [SW   {idx+1:2d}/28 {fam:20s}] sw_mse={mse_sw:.5f} sw_ms={ms_sw:.1f}", flush=True)
        thermal_guard()

    # === 1080p Throughput (all 7 families, HW then SW) ===
    print("\n[1080p Throughput] Benchmarking 1920x1080 across all 7 families...", flush=True)
    perf_1080p: Dict[str, Any] = {}
    for fi, fam in enumerate(EXP15_FAMILIES):
        seed = TEST_SEEDS_EXP22[fi]
        eng.set_preset(fam, seed=seed, width=1920, height=1080, use_vk_hw_rt=True)
        p, l, f = eng.default_camera()
        swp = camera_sweep_frames(p, l, f, n_frames=12, dx=0.14, dz=0.06)
        _, st_hw1080, _ = run_sweep(eng, fam, seed, swp, cfg_v5_hw)
        perf_1080p[fam] = {
            "effective_tris": eng.effective_tri_count(),
            "hw_ms": float(st_hw1080["steady_total_ms"]),
            "hw_fps": 1000.0 / max(float(st_hw1080["steady_total_ms"]), 0.1),
            "hw_shad_skip": float(st_hw1080["shad_rays_skipped"]) / max(float(st_hw1080["shad_rays_skipped"]) + float(st_hw1080["shad_rays_traced"]), 1.0),
            "hw_stages_ms": {
                k: float(st_hw1080[f"steady_{k}"])
                for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")
            },
        }
        thermal_guard()
    for fi, fam in enumerate(EXP15_FAMILIES):
        seed = TEST_SEEDS_EXP22[fi]
        eng.set_preset(fam, seed=seed, width=1920, height=1080, use_vk_hw_rt=False)
        p, l, f = eng.default_camera()
        swp = camera_sweep_frames(p, l, f, n_frames=12, dx=0.14, dz=0.06)
        _, st_sw1080, _ = run_sweep(eng, fam, seed, swp, cfg_v5_sw)
        sw_ms = float(st_sw1080["steady_total_ms"])
        hw_ms = perf_1080p[fam]["hw_ms"]
        perf_1080p[fam]["sw_ms"] = sw_ms
        perf_1080p[fam]["sw_fps"] = 1000.0 / max(sw_ms, 0.1)
        perf_1080p[fam]["hw_vs_sw_speedup"] = sw_ms / max(hw_ms, 0.1)
        print(f"  [1080p {fam:20s}] HW={hw_ms:.2f} ms ({1000.0/hw_ms:.1f} FPS) vs SW={sw_ms:.2f} ms ({sw_ms/hw_ms:.2f}x)", flush=True)
        thermal_guard()

    # === OOD External .obj/.mtl Generalization (640x360 vs 256-spp Pure MC) ===
    print("\n[OOD Check] External procedural courtyard+bridge .obj/.mtl...", flush=True)
    obj_txt, mtl_txt = build_ood_courtyard_obj()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=777, use_vk_hw_rt=True)
    eng.set_env_sun([0.42, 0.78, 0.45], [220.0, 178.0, 122.0], sun_cos_half=0.9985, fog_sigma_t=0.0025)
    ood_sweep = camera_sweep_frames([-3.2, 2.25, 5.2], [0.0, 1.0, -1.0], 55.0, n_frames=16, dx=0.12, dz=0.05)
    op, ol, of = ood_sweep[-1]
    ood_ref, _ = eng.render_pure_mc(op, ol, fov_deg=of, spp=256, max_bounces=8, use_alias_table=True, seed=199999)
    eng.reset_cache(777)
    ood_hdr, ood_st, _ = run_sweep(eng, "OOD", 777, ood_sweep, cfg_v5_hw)
    eng.reset_cache(777)
    ood_untr, _, _ = run_sweep(eng, "OOD", 777, ood_sweep, cfg_null_untrained)
    ood_check = {
        "tm_mse": tm_mse(ood_hdr, ood_ref),
        "tm_ssim": tm_ssim(ood_hdr, ood_ref),
        "ms_360p": float(ood_st["steady_total_ms"]),
        "shad_skip": float(ood_st["shad_rays_skipped"]) / max(float(ood_st["shad_rays_skipped"]) + float(ood_st["shad_rays_traced"]), 1.0),
        "null_untrained_tm_mse": tm_mse(ood_untr, ood_ref),
    }

    # === Vulkan Zero-Copy Check + 6cm Thin-Wall Check ===
    eng.set_preset("CrytekSponza", seed=TEST_SEEDS_EXP22[0], width=640, height=360, use_vk_hw_rt=False)
    vk_zero_copy = eng.verify_vk_zero_copy()

    eng.set_preset("TexturedVilla", seed=TEST_SEEDS_EXP22[0], width=1280, height=720, use_vk_hw_rt=True)
    vp, vl, vf = eng.default_camera()
    for fi in range(16):
        eng.render_frame(vp, vl, fov_deg=vf, seed=5500 + fi, **cfg_v5_hw.as_kwargs())
    hdr_a, _ = eng.render_frame([1.85, 1.50, 1.60], [1.85, 1.45, -3.50], fov_deg=42.0, seed=5520, **cfg_v5_hw.as_kwargs())
    eng.reset_temporal()
    hdr_b_noleak, _ = eng.render_frame([3.55, 1.50, 1.60], [3.55, 1.45, -3.50], fov_deg=42.0, seed=5522, **cfg_v5_hw.as_kwargs())
    room_a_mean = float(np.mean(hdr_a))
    room_b_mean = float(np.mean(hdr_b_noleak))
    thin_wall_check = {
        "room_a_mean_hdr": room_a_mean,
        "room_b_mean_hdr": room_b_mean,
        "contrast_ratio": room_a_mean / max(room_b_mean, 1e-6),
    }

    del eng

    showcase_path = out_dir / "exp022_official_showcase.png"
    make_showcase_board(showcase_tiles, showcase_path)

    summary_table = {m: {k: summarize(v) for k, v in md.items() if len(v) > 0} for m, md in metrics.items()}
    ray_summary = {m: {k: summarize(v) for k, v in rd.items()} for m, rd in ray_stats.items()}
    f2f_summary = {m: summarize(v) for m, v in f2f_metrics.items()}
    stage_summary = {m: {k: summarize(v) for k, v in sd.items()} for m, sd in stage_timings.items()}
    family_summary = {fam: {k: summarize(v) for k, v in fd.items()} for fam, fd in per_family.items()}
    gpu_env_end = query_gpu_env()

    payload = {
        "_meta": build_meta(
            exp_id="exp_022_nbsrf5_neural_first",
            seeds=list(TEST_SEEDS_EXP22),
            tuning_seeds=list(VAL_SEEDS_EXP22),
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
        "ray_savings_720p": ray_summary,
        "temporal_f2f_720p": f2f_summary,
        "stage_breakdown_720p": stage_summary,
        "per_family_720p": family_summary,
        "perf_1080p": perf_1080p,
        "ood_obj_generalization_360p": ood_check,
        "vulkan_zero_copy_interop": vk_zero_copy,
        "thin_wall_6cm_check": thin_wall_check,
    }
    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== EXP_022_NBSRF5_NEURAL_FIRST HEADLINE SUMMARY (720p vs 512-spp Ref, n=28) ===")
    for m in all_methods:
        tm = summary_table[m]["tm_mse"]
        ss = summary_table[m]["tm_ssim"]
        ms = summary_table[m]["total_ms"]
        print(
            f"  {m:24s}: tmMSE={tm['mean']:.5f} +/- {tm['ci95']:.5f} | "
            f"SSIM={ss['mean']:.4f} +/- {ss['ci95']:.4f} | "
            f"{ms['mean']:.2f} ms ({1000.0/max(ms['mean'],0.1):.1f} FPS)"
        )
    print("\n=== Temporal Flicker (f2f_hdr on static frames 16..19, lower is better) ===")
    for m, fs in f2f_summary.items():
        print(f"  {m:24s}: f2f={fs['mean']:.4f} +/- {fs['ci95']:.4f}")
    print("\n=== Ray Reduction (NBSRF5_HWRT vs NBSRF35_HWRT vs NBSRF3_HWRT) ===")
    for label in ("NBSRF5_HWRT", "NBSRF35_HWRT", "NBSRF3_HWRT", "NBSRF4_HWRT"):
        rs = ray_summary[label]
        print(
            f"  {label:14s}: shad_skip(all)={rs['shad_skip']['mean']*100:.1f}% | "
            f"shad_skip(sunlit)={rs['shad_skip_sunlit']['mean']*100:.1f}% | "
            f"diff_skip={rs['diff_skip']['mean']*100:.1f}% | spec_skip={rs['spec_skip']['mean']*100:.1f}%"
        )
    print(
        f"OOD Custom OBJ: mse={ood_check['tm_mse']:.5f}, ssim={ood_check['tm_ssim']:.4f}, "
        f"shad_skip={ood_check['shad_skip']*100:.1f}% (Null_Untrained={ood_check['null_untrained_tm_mse']:.5f})"
    )
    print(
        f"6cm Thin-Wall Separation: RoomA={room_a_mean:.4f}, RoomB={room_b_mean:.4f}, ratio={thin_wall_check['contrast_ratio']:.2f}x"
    )
    print(f"Wrote {res_path} and {showcase_path}")


if __name__ == "__main__":
    main()
