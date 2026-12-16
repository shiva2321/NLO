"""Frozen consolidation audit for exp_023_consolidation_audit (TEST_SEEDS_EXP23 = 28000..28031, n=32).

Evaluates N-BSRF 5.0 (use_shadow_head=False) vs N-BSRF 5.0 (WithShadowHead), N-BSRF 3.0,
faithful Muller et al. (2021) 4x64 Area-Spread NRC + SVGF (gi_mode=11), old SingleHead_NRC (gi_mode=1),
and null controls across 8 scene families x 4 seeds = 32 held-out scenes (including brand-new
never-tuned BotanicalAtrium as the 8th family) at 1280x720 against 512-spp 6-bounce unbiased MC.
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
    EXP23_FAMILIES,
    TEST_SEEDS_EXP23,
    VAL_SEEDS_EXP22,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery", "BotanicalAtrium")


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


def tm_f2f_diff(a: np.ndarray, b: np.ndarray) -> float:
    ta = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    tb = np.maximum(np.asarray(b, dtype=np.float64), 0.0)
    return float(np.mean(((ta / (1.0 + ta)) - (tb / (1.0 + tb))) ** 2))


def run_sweep(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    measure_f2f: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    frame_times: List[float] = []
    stages: Dict[str, List[float]] = {k: [] for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")}
    last_hdr = None
    prev_hdr = None
    f2f_diffs: List[float] = []
    last_st: Dict[str, Any] = {}

    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam in ANIM_FAMILIES:
            eng.animate_scene(fi * 0.05)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= 8:
            frame_times.append(float(st["total_ms"]))
            if cfg.profile_stages:
                for k in stages:
                    stages[k].append(float(st[k]))
        if measure_f2f and fi >= 10 and prev_hdr is not None:
            f2f_diffs.append(tm_f2f_diff(hdr, prev_hdr))
        prev_hdr = hdr
        last_hdr = hdr
        last_st = st

    agg_st = dict(last_st)
    agg_st["steady_total_ms"] = float(np.mean(frame_times))
    if stages["gbuf_ms"]:
        for k, vals in stages.items():
            agg_st[f"steady_{k}"] = float(np.mean(vals))
    return last_hdr, agg_st, float(np.mean(f2f_diffs)) if f2f_diffs else 0.0


def make_showcase_board(
    tiles: Dict[str, Dict[str, np.ndarray]],
    out_path: Path,
) -> None:
    cols = [
        "PureMC_1spp",
        "SingleHead_NRC_Old",
        "MullerNRC_SVGF_HWRT",
        "NBSRF3_HWRT",
        "NBSRF5_NoShadowHead_HWRT",
        "Ref_512spp",
    ]
    col_titles = [
        "Pure MC 1-spp",
        "Old SingleHead NRC (m1)",
        "Muller-21 4x64 NRC+SVGF (m11)",
        "N-BSRF 3.0 (m7)",
        "N-BSRF 5.0 NoShad (m10)",
        "512-spp 6-Bounce MC Ref",
    ]
    tw, th = 320, 180
    pad_top = 34
    pad_row = 24
    w_img = tw * len(cols)
    h_img = pad_top + (th + pad_row) * len(EXP23_FAMILIES)
    board = Image.new("RGB", (w_img, h_img), (16, 18, 22))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, w_img, pad_top], fill=(22, 26, 34))
    for ci, title in enumerate(col_titles):
        fill = (140, 230, 255) if ci in (2, 4) else (220, 226, 235)
        draw.text((ci * tw + 8, 10), title, fill=fill)
    for ri, fam in enumerate(EXP23_FAMILIES):
        y0 = pad_top + ri * (th + pad_row)
        draw.rectangle([0, y0, w_img, y0 + pad_row], fill=(24, 28, 36))
        tag = f"{fam} [UNSEEN 8TH FAMILY]" if fam == "BotanicalAtrium" else fam
        draw.text((10, y0 + 5), tag, fill=(130, 255, 180) if fam == "BotanicalAtrium" else (255, 220, 130))
        for ci, ckey in enumerate(cols):
            rgb = tiles[fam][ckey]
            im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
            board.paste(im, (ci * tw, y0 + pad_row))
    board.save(out_path)


def main() -> None:
    out_dir = ROOT / "results" / "exp_023_consolidation_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting exp_023_consolidation_audit across n={len(TEST_SEEDS_EXP23)} ({len(EXP23_FAMILIES)} families)", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    ref_bounces = 6

    eng = nlo_rs.RustAaaGiEngine(0)

    # Frozen PREREG configurations
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        # Controls first (GEMINI.md §4.3)
        "Null_UniformCV_NoShad": (AaaRenderConfig(
            gi_mode=10, use_hwrt=True, use_shadow_head=False, unc_mode=3, tau_unc=0.25,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        ), False),
        "Null_Untrained_V5": (AaaRenderConfig(
            gi_mode=10, use_hwrt=True, use_shadow_head=False, use_nrc=False,
            train_steps=0, tau_unc=0.0, profile_stages=False,
        ), False),
        "Null_Untrained_Muller": (AaaRenderConfig(
            gi_mode=11, use_hwrt=True, use_nrc=True, train_steps=0, profile_stages=False,
        ), False),
        "Null_BlindZero_Muller": (AaaRenderConfig(
            gi_mode=11, use_hwrt=True, use_nrc=True, blind_zero=True,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        ), False),
        # Baselines & Hero
        "MullerNRC_SVGF_HWRT": (AaaRenderConfig(
            gi_mode=11, use_hwrt=True, use_nrc=True,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True),
        "SingleHead_NRC_Old": (AaaRenderConfig(
            gi_mode=1, use_hwrt=True, use_nrc=True,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        ), True),
        "NBSRF3_HWRT": (AaaRenderConfig(
            gi_mode=7, use_hwrt=True, use_shadow_head=True, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True),
        "NBSRF3_NoShad_HWRT": (AaaRenderConfig(
            gi_mode=7, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True),
        "NBSRF5_WithShadowHead_HWRT": (AaaRenderConfig(
            gi_mode=10, use_hwrt=True, use_shadow_head=True, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(
            gi_mode=10, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True),
    }
    all_methods = list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]

    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "total_ms": [], "f2f": [], "max_hdr": []}
        for m in all_methods
    }
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {"gbuf_ms": [], "restir_ms": [], "nrc_train_ms": [], "nrc_eval_ms": [], "svgf_ms": [], "total_ms": []}
        for m, (c, _) in cfgs.items() if c.profile_stages
    }
    ray_stats: Dict[str, Dict[str, List[float]]] = {
        m: {"diff_skip": [], "spec_skip": [], "shad_skip": [], "total_bounce_rays": []}
        for m in ("NBSRF5_NoShadowHead_HWRT", "NBSRF5_WithShadowHead_HWRT", "NBSRF3_HWRT", "NBSRF3_NoShad_HWRT", "MullerNRC_SVGF_HWRT", "Null_UniformCV_NoShad")
    }
    scenes_meta: List[Dict[str, Any]] = []
    showcase_tiles: Dict[str, Dict[str, np.ndarray]] = {fam: {} for fam in EXP23_FAMILIES}

    # GPU warmup before timing
    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP22[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    warm_cfg = cfgs["NBSRF5_NoShadowHead_HWRT"][0]
    for k in range(10):
        eng.render_frame(wp, wl, fov_deg=wf, seed=70 + k, **warm_cfg.as_kwargs())

    for idx, seed in enumerate(TEST_SEEDS_EXP23):
        fam = EXP23_FAMILIES[idx % len(EXP23_FAMILIES)]
        scenes_meta.append({"idx": idx, "seed": int(seed), "family": fam})
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=ref_bounces,
            use_alias_table=True, seed=280000 + seed,
        )
        if idx < len(EXP23_FAMILIES):
            showcase_tiles[fam]["Ref_512spp"] = aces_tonemap(ref_hdr)
        if fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)

        ms_hero = 24.0
        for offset, (mname, (cfg, do_f2f)) in enumerate(cfgs.items()):
            eng.reset_cache(seed + 101 + offset)
            hdr, st, f2f_v = run_sweep(eng, fam, seed, sweep, cfg, measure_f2f=do_f2f)
            tm_m = tm_mse(hdr, ref_hdr)
            hd_m = hdr_mse(hdr, ref_hdr)
            ss_m = tm_ssim(hdr, ref_hdr)
            t_ms = float(st["steady_total_ms"])
            metrics[mname]["tm_mse"].append(tm_m)
            metrics[mname]["hdr_mse"].append(hd_m)
            metrics[mname]["tm_ssim"].append(ss_m)
            metrics[mname]["total_ms"].append(t_ms)
            metrics[mname]["max_hdr"].append(float(np.max(hdr)))
            if do_f2f:
                metrics[mname]["f2f"].append(f2f_v)
            if mname in stage_timings:
                for k in stage_timings[mname]:
                    stage_timings[mname][k].append(float(st[f"steady_{k}"]))
            if mname in ray_stats:
                d_sk, d_tr = float(st["diffuse_rays_skipped"]), float(st["diffuse_rays_traced"])
                s_sk, s_tr = float(st["glossy_rays_skipped"]), float(st["glossy_rays_traced"])
                sh_sk, sh_tr = float(st["shad_rays_skipped"]), float(st["shad_rays_traced"])
                ray_stats[mname]["diff_skip"].append(d_sk / max(d_sk + d_tr, 1.0))
                ray_stats[mname]["spec_skip"].append(s_sk / max(s_sk + s_tr, 1.0))
                ray_stats[mname]["shad_skip"].append(sh_sk / max(sh_sk + sh_tr, 1.0))
                ray_stats[mname]["total_bounce_rays"].append(d_tr + s_tr)
            if mname == "NBSRF5_NoShadowHead_HWRT":
                ms_hero = t_ms
            if idx < len(EXP23_FAMILIES) and mname in (
                "SingleHead_NRC_Old", "MullerNRC_SVGF_HWRT", "NBSRF3_HWRT", "NBSRF5_NoShadowHead_HWRT"
            ):
                showcase_tiles[fam][mname] = aces_tonemap(hdr)

        # PureMC_1spp & PureMC_EqualTime
        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=ref_bounces, use_alias_table=True, seed=9000 + seed
        )
        metrics["PureMC_1spp"]["tm_mse"].append(tm_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["hdr_mse"].append(hdr_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["tm_ssim"].append(tm_ssim(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["total_ms"].append(float(mc1_ms))
        if idx < len(EXP23_FAMILIES):
            showcase_tiles[fam]["PureMC_1spp"] = aces_tonemap(mc1_hdr)

        eq_spp = max(2, int(round(ms_hero / max(float(mc1_ms), 0.5))))
        mce_hdr, mce_ms = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=ref_bounces, use_alias_table=True, seed=9500 + seed
        )
        metrics["PureMC_EqualTime"]["tm_mse"].append(tm_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["hdr_mse"].append(hdr_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["tm_ssim"].append(tm_ssim(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["total_ms"].append(float(mce_ms))

        i_ns = metrics["NBSRF5_NoShadowHead_HWRT"]
        i_m = metrics["MullerNRC_SVGF_HWRT"]
        i_v3 = metrics["NBSRF3_HWRT"]
        print(
            f"  [{idx+1:2d}/32 {fam:20s}] v5ns={i_ns['tm_mse'][-1]:.5f}({i_ns['total_ms'][-1]:.1f}ms) "
            f"mul={i_m['tm_mse'][-1]:.5f}({i_m['total_ms'][-1]:.1f}ms) v3={i_v3['tm_mse'][-1]:.5f}({i_v3['total_ms'][-1]:.1f}ms)",
            flush=True,
        )
        thermal_guard()

    del eng

    showcase_path = out_dir / "exp023_official_showcase.png"
    make_showcase_board(showcase_tiles, showcase_path)

    summary_table = {
        m: {k: summarize(v) for k, v in md.items() if len(v) > 0}
        for m, md in metrics.items()
    }
    stage_summary = {
        m: {k: summarize(v) for k, v in sd.items()}
        for m, sd in stage_timings.items()
    }
    ray_summary = {
        m: {k: summarize(v) for k, v in rd.items()}
        for m, rd in ray_stats.items()
    }

    # Unseen 8th family (BotanicalAtrium) standalone breakdown
    atrium_idxs = [s["idx"] for s in scenes_meta if s["family"] == "BotanicalAtrium"]
    atrium_summary = {
        m: {
            k: summarize([md[k][i] for i in atrium_idxs])
            for k in ("tm_mse", "hdr_mse", "tm_ssim", "total_ms")
        }
        for m, md in metrics.items()
    }

    payload = {
        "_meta": build_meta(
            exp_id="exp_023_consolidation_audit",
            seeds=list(TEST_SEEDS_EXP23),
            tuning_seeds=[],
            config={
                "resolution": f"{w}x{h}",
                "n_families": len(EXP23_FAMILIES),
                "families": list(EXP23_FAMILIES),
                "unseen_8th_family": "BotanicalAtrium",
                "ref_spp": ref_spp,
                "ref_bounces": ref_bounces,
                "n_frames": n_frames,
                "muller_c": 0.01,
            },
            repo_root=ROOT,
        ),
        "elapsed_s": time.perf_counter() - t_start,
        "gpu_env": {"start": gpu_env_start, "end": query_gpu_env()},
        "scenes": scenes_meta,
        "summary_table": summary_table,
        "atrium_unseen_summary": atrium_summary,
        "stage_timings_ms": stage_summary,
        "ray_stats": ray_summary,
        "showcase_png": str(showcase_path.relative_to(ROOT)),
    }

    res_path = out_dir / "results.json"
    res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {res_path} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
