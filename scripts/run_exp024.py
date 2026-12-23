"""Frozen held-out evaluation for exp_024_pure_neural_vs_offline_gen (TEST_SEEDS_EXP24 = 30000..30035, n=36).

Evaluates Option 1 (PureNeural_Online, gi_mode=12, 0 SVGF/TAA/ReSTIR/CV),
Option 3 Zero-Shot (OfflineGen_ZeroShot, gi_mode=13, trained on disjoint SyntheticTrainRoom),
and Option 3 + Online Adaptation (OfflineGen_OnlineAdapt, gi_mode=14) against
MullerNRC_SVGF_HWRT (gi_mode=11), NBSRF5_NoShadowHead_HWRT (gi_mode=10), PureMC_1spp,
PureMC_EqualTime, and 6 null controls across 9 scene families x 4 seeds = 36 held-out 1280x720 scenes
(including unseen BotanicalAtrium and brand-new never-tuned NordicFoundry).
"""

from __future__ import annotations

import argparse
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
from results_meta import build_meta, write_results
from nlo.neural_recon import load_unet_weights_bin
from nlo.game_gi import (
    EXP24_FAMILIES,
    TEST_SEEDS_EXP24,
    VAL_SEEDS_EXP24,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery", "BotanicalAtrium", "NordicFoundry")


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
        "MullerNRC_SVGF_HWRT",
        "NBSRF5_NoShadowHead_HWRT",
        "PureNeural_Online",
        "OfflineGen_ZeroShot",
        "OfflineGen_OnlineAdapt",
        "Ref_512spp",
    ]
    col_titles = [
        "Pure MC 1-spp",
        "Muller-21 NRC+SVGF (m11)",
        "N-BSRF 5.0 NoShad (m10)",
        "Opt1: PureNeural Online (m12)",
        "Opt3: OfflineGen ZeroShot (m13)",
        "Opt3+: OfflineGen+Adapt (m14)",
        "512-spp 6-Bounce MC Ref",
    ]
    tw, th = 280, 158
    pad_top = 34
    pad_row = 24
    w_img = tw * len(cols)
    h_img = pad_top + (th + pad_row) * len(EXP24_FAMILIES)
    board = Image.new("RGB", (w_img, h_img), (16, 18, 22))
    draw = ImageDraw.Draw(board)
    draw.rectangle([0, 0, w_img, pad_top], fill=(22, 26, 34))
    for ci, title in enumerate(col_titles):
        fill = (140, 230, 255) if ci in (3, 4, 5) else (220, 226, 235)
        draw.text((ci * tw + 6, 10), title, fill=fill)
    for ri, fam in enumerate(EXP24_FAMILIES):
        y0 = pad_top + ri * (th + pad_row)
        draw.rectangle([0, y0, w_img, y0 + pad_row], fill=(24, 28, 36))
        if fam == "NordicFoundry":
            tag = f"{fam} [NEVER-TUNED 9TH FAMILY]"
            tfill = (130, 255, 180)
        elif fam == "BotanicalAtrium":
            tag = f"{fam} [UNSEEN 8TH FAMILY]"
            tfill = (160, 235, 255)
        else:
            tag = fam
            tfill = (255, 220, 130)
        draw.text((10, y0 + 5), tag, fill=tfill)
        for ci, ckey in enumerate(cols):
            rgb = tiles[fam][ckey]
            im = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
            board.paste(im, (ci * tw, y0 + pad_row))
    board.save(out_path)


def load_tuned_opt1_params(out_dir: Path, selector_key: str) -> Tuple[str, Dict[str, Any]]:
    tune_path = out_dir / "tuning_log.json"
    if not tune_path.exists():
        raise FileNotFoundError(f"Run scripts/tune_exp024.py first; missing {tune_path}")
    tdata = json.loads(tune_path.read_text(encoding="utf-8"))
    target_name = tdata[selector_key]
    for row in tdata["configs"]:
        if row["name"] == target_name:
            return target_name, row["params"]
    raise KeyError(f"Missing config {target_name} in tuning_log.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opt1-selector", default="selected_best_mse", choices=["selected_best_mse", "selected_best_fast"])
    args = parser.parse_args()

    out_dir = ROOT / "results" / "exp_024_pure_neural_vs_offline_gen"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    weights_path = ROOT / "data" / "offline_gen_recon.bin"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing trained OfflineGenUNet weights: {weights_path}")
    unet_weights = load_unet_weights_bin(weights_path)

    opt1_name, opt1_p = load_tuned_opt1_params(out_dir, args.opt1_selector)
    ts = int(opt1_p["train_steps"])
    tr = int(opt1_p["train_rays"])
    lr = float(opt1_p["lr"])
    ema = float(opt1_p["ema_decay"])

    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting exp_024 across n={len(TEST_SEEDS_EXP24)} ({len(EXP24_FAMILIES)} families), Opt1={opt1_name} ({opt1_p})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    ref_bounces = 6

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_offline_unet_weights(unet_weights)

    # Frozen PREREG configurations (null controls first per GEMINI.md §4.3)
    # tuple: (config, measure_f2f, weight_mode: "none" | "loaded" | "untrained")
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool, str]] = {
        "Null_NoRecon_NeuralFieldOnly": (AaaRenderConfig(
            gi_mode=12, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=True,
            unc_mode=1, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False,
        ), False, "none"),
        "Null_RawSparseNoNet": (AaaRenderConfig(
            gi_mode=12, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=False,
            unc_mode=2, train_steps=0, profile_stages=False,
        ), False, "none"),
        "Null_Untrained_PureNeural": (AaaRenderConfig(
            gi_mode=12, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=False,
            unc_mode=0, train_steps=0, profile_stages=False,
        ), False, "none"),
        "Null_BlindZero_PureNeural": (AaaRenderConfig(
            gi_mode=12, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=True,
            unc_mode=0, blind_zero=True, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False,
        ), False, "none"),
        "Null_Untrained_OfflineGen": (AaaRenderConfig(
            gi_mode=13, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=False,
            train_steps=0, profile_stages=False,
        ), False, "untrained"),
        "Null_BlindZero_OfflineGen": (AaaRenderConfig(
            gi_mode=13, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=False,
            blind_zero=True, train_steps=0, profile_stages=False,
        ), False, "loaded"),
        # Classical + neural baselines & Option 1 / Option 3 systems
        "MullerNRC_SVGF_HWRT": (AaaRenderConfig(
            gi_mode=11, use_hwrt=True, use_nrc=True,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True, "none"),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(
            gi_mode=10, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        ), True, "none"),
        "PureNeural_Online": (AaaRenderConfig(
            gi_mode=12, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=True,
            unc_mode=0, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True,
        ), True, "none"),
        "OfflineGen_ZeroShot": (AaaRenderConfig(
            gi_mode=13, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=False,
            train_steps=0, profile_stages=True,
        ), True, "loaded"),
        "OfflineGen_OnlineAdapt": (AaaRenderConfig(
            gi_mode=14, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=True,
            train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True,
        ), True, "loaded"),
    }
    all_methods = list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]

    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "total_ms": [], "f2f": [], "max_hdr": []}
        for m in all_methods
    }
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {"gbuf_ms": [], "restir_ms": [], "nrc_train_ms": [], "nrc_eval_ms": [], "svgf_ms": [], "total_ms": []}
        for m, (c, _, _) in cfgs.items() if c.profile_stages
    }
    ray_stats: Dict[str, Dict[str, List[float]]] = {
        m: {"diff_skip": [], "spec_skip": [], "shad_skip": [], "total_bounce_rays": []}
        for m in ("MullerNRC_SVGF_HWRT", "NBSRF5_NoShadowHead_HWRT", "PureNeural_Online", "OfflineGen_ZeroShot", "OfflineGen_OnlineAdapt")
    }
    scenes_meta: List[Dict[str, Any]] = []
    showcase_tiles: Dict[str, Dict[str, np.ndarray]] = {fam: {} for fam in EXP24_FAMILIES}

    # GPU warmup before timing
    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP24[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    warm_cfg = cfgs["PureNeural_Online"][0]
    for k in range(10):
        eng.render_frame(wp, wl, fov_deg=wf, seed=70 + k, **warm_cfg.as_kwargs())

    for idx, seed in enumerate(TEST_SEEDS_EXP24):
        fam = EXP24_FAMILIES[idx % len(EXP24_FAMILIES)]
        scenes_meta.append({"idx": idx, "seed": int(seed), "family": fam})
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=ref_bounces,
            use_alias_table=True, seed=310000 + seed,
        )
        if idx < len(EXP24_FAMILIES):
            showcase_tiles[fam]["Ref_512spp"] = aces_tonemap(ref_hdr)
        if fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)

        ms_eq_target = 25.0
        cur_weight_state = "loaded"
        for offset, (mname, (cfg, do_f2f, w_mode)) in enumerate(cfgs.items()):
            if w_mode == "untrained":
                eng.clear_offline_unet_weights(seed=seed + 503)
                cur_weight_state = "untrained"
            elif w_mode == "loaded" and cur_weight_state != "loaded":
                eng.set_offline_unet_weights(unet_weights)
                cur_weight_state = "loaded"

            eng.reset_cache(seed + 101 + offset)
            eng.reset_temporal()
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
            if mname == "PureNeural_Online":
                ms_eq_target = t_ms
            if idx < len(EXP24_FAMILIES) and mname in (
                "MullerNRC_SVGF_HWRT", "NBSRF5_NoShadowHead_HWRT",
                "PureNeural_Online", "OfflineGen_ZeroShot", "OfflineGen_OnlineAdapt",
            ):
                showcase_tiles[fam][mname] = aces_tonemap(hdr)

        # Ensure weights are restored if needed before next scene
        if cur_weight_state != "loaded":
            eng.set_offline_unet_weights(unet_weights)

        # PureMC_1spp & PureMC_EqualTime (matched to faster of Opt1/Opt3)
        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=ref_bounces, use_alias_table=True, seed=9000 + seed
        )
        metrics["PureMC_1spp"]["tm_mse"].append(tm_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["hdr_mse"].append(hdr_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["tm_ssim"].append(tm_ssim(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["total_ms"].append(float(mc1_ms))
        if idx < len(EXP24_FAMILIES):
            showcase_tiles[fam]["PureMC_1spp"] = aces_tonemap(mc1_hdr)

        eq_target = min(ms_eq_target, float(metrics["OfflineGen_ZeroShot"]["total_ms"][-1]))
        eq_spp = max(2, int(round(eq_target / max(float(mc1_ms), 0.5))))
        mce_hdr, mce_ms = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=ref_bounces, use_alias_table=True, seed=9500 + seed
        )
        metrics["PureMC_EqualTime"]["tm_mse"].append(tm_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["hdr_mse"].append(hdr_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["tm_ssim"].append(tm_ssim(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["total_ms"].append(float(mce_ms))

        i_o1 = metrics["PureNeural_Online"]
        i_o3 = metrics["OfflineGen_ZeroShot"]
        i_oa = metrics["OfflineGen_OnlineAdapt"]
        i_m = metrics["MullerNRC_SVGF_HWRT"]
        print(
            f"  [{idx+1:2d}/36 {fam:20s}] opt1={i_o1['tm_mse'][-1]:.5f}({i_o1['total_ms'][-1]:.1f}ms) "
            f"opt3={i_o3['tm_mse'][-1]:.5f}({i_o3['total_ms'][-1]:.1f}ms) "
            f"opt3+={i_oa['tm_mse'][-1]:.5f}({i_oa['total_ms'][-1]:.1f}ms) "
            f"mul={i_m['tm_mse'][-1]:.5f}({i_m['total_ms'][-1]:.1f}ms)",
            flush=True,
        )
        thermal_guard()

    del eng

    showcase_path = out_dir / "exp024_official_showcase.png"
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

    def subset_summary(pred_fn) -> Dict[str, Any]:
        idxs = [s["idx"] for s in scenes_meta if pred_fn(s["family"])]
        return {
            m: {
                k: summarize([md[k][i] for i in idxs])
                for k in ("tm_mse", "hdr_mse", "tm_ssim", "total_ms")
            }
            for m, md in metrics.items()
        }

    meta = build_meta(
        exp_id="exp_024_pure_neural_vs_offline_gen",
        seeds=list(TEST_SEEDS_EXP24),
        tuning_seeds=list(VAL_SEEDS_EXP24),
        config={
            "resolution": f"{w}x{h}",
            "n_families": len(EXP24_FAMILIES),
            "families": list(EXP24_FAMILIES),
            "unseen_families": ["BotanicalAtrium", "NordicFoundry"],
            "never_tuned_9th_family": "NordicFoundry",
            "ref_spp": ref_spp,
            "ref_bounces": ref_bounces,
            "n_frames": n_frames,
            "opt1_selected": opt1_name,
            "opt1_params": opt1_p,
            "offline_weights_bin": str(weights_path.relative_to(ROOT)),
        },
        repo_root=ROOT,
    )
    payload = {
        "elapsed_s": time.perf_counter() - t_start,
        "gpu_env": {"start": gpu_env_start, "end": query_gpu_env()},
        "scenes": scenes_meta,
        "summary_table": summary_table,
        "unseen2_summary": subset_summary(lambda f: f in ("BotanicalAtrium", "NordicFoundry")),
        "foundry_unseen_summary": subset_summary(lambda f: f == "NordicFoundry"),
        "atrium_unseen_summary": subset_summary(lambda f: f == "BotanicalAtrium"),
        "stage_timings_ms": stage_summary,
        "ray_stats": ray_summary,
        "showcase_png": str(showcase_path.relative_to(ROOT)),
    }
    write_results(out_dir / "results.json", payload, meta)
    print(f"\nSaved {out_dir / 'results.json'} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
