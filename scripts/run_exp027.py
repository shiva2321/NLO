"""Frozen held-out evaluation for exp_027_zerodata_kpn (TEST_SEEDS_EXP25 = 33000..33039, n=40).

Zero offline weights, zero synthetic training datasets, zero RGB hallucination.
Evaluates ZeroData_N2N_KPN (gi_mode=17, unc_mode=0) against:
  - ZeroData_ReBLUR_Fixed (gi_mode=17, unc_mode=1)
  - Null_Untrained_KPN (gi_mode=17, unc_mode=2, randomized KPN)
  - Null_UniformKernel (gi_mode=17, unc_mode=3, uniform spatial kernel)
  - Null_BlindZero_KPN (gi_mode=17, blind_zero=True)
  - NBSRF5_NoShadowHead_HWRT (gi_mode=10)
  - MullerNRC_SVGF_HWRT (gi_mode=11)
  - PureMC_1spp & PureMC_EqualTime
plus a 24-frame fast-motion SkinnedArena dynamic stress check.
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP25_FAMILIES,
    TEST_SEEDS_EXP25,
    VAL_SEEDS_EXP25,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery", "BotanicalAtrium", "NordicFoundry", "CathedralVault")
VISUAL_FAMILIES = ("CrytekSponza", "CyberHallPBR", "BunnyTeapotGallery", "BotanicalAtrium", "NordicFoundry", "CathedralVault")


def tm_grad_l1(pred: np.ndarray, ref: np.ndarray) -> float:
    w = np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float64)
    p = np.maximum(np.asarray(pred, dtype=np.float64), 0.0)
    r = np.maximum(np.asarray(ref, dtype=np.float64), 0.0)
    lp = np.sum(p / (1.0 + p) * w, axis=-1)
    lr = np.sum(r / (1.0 + r) * w, axis=-1)
    dx = np.abs((lp[:, 1:] - lp[:, :-1]) - (lr[:, 1:] - lr[:, :-1]))
    dy = np.abs((lp[1:, :] - lp[:-1, :]) - (lr[1:, :] - lr[:-1, :]))
    return 0.5 * (float(np.mean(dx)) + float(np.mean(dy)))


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


def get_header_font(size: int = 26) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_2x2_panel(
    fam: str,
    seed: int,
    panels: List[Tuple[str, Image.Image, str]],
    out_path: Path,
) -> None:
    pw, ph = 1280, 720
    hdr_h = 56
    pad = 12
    w_tot = pw * 2 + pad
    h_tot = (ph + hdr_h) * 2 + pad
    canvas = Image.new("RGB", (w_tot, h_tot), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    font = get_header_font(26)

    coords = [(0, 0), (pw + pad, 0), (0, ph + hdr_h + pad), (pw + pad, ph + hdr_h + pad)]
    for (title, im, stats_txt), (x0, y0) in zip(panels, coords):
        draw.rectangle([x0, y0, x0 + pw, y0 + hdr_h], fill=(24, 28, 36))
        draw.text((x0 + 16, y0 + 14), f"{fam} (#{seed}) | {title} | {stats_txt}", fill=(240, 244, 252), font=font)
        canvas.paste(im, (x0, y0 + hdr_h))
    canvas.save(out_path)


def run_sweep(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    measure_f2f: bool = False,
    dt_step: float = 0.05,
) -> Tuple[np.ndarray, Dict[str, Any], float]:
    frame_times: List[float] = []
    stages: Dict[str, List[float]] = {k: [] for k in ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")}
    last_hdr = None
    prev_hdr = None
    f2f_diffs: List[float] = []
    last_st: Dict[str, Any] = {}

    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam in ANIM_FAMILIES:
            eng.animate_scene(fi * dt_step)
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


def load_tuned_params(out_dir: Path, selector_key: str) -> Tuple[str, Dict[str, Any]]:
    tune_path = out_dir / "tuning_log.json"
    if not tune_path.exists():
        raise FileNotFoundError(f"Run scripts/tune_exp027.py first; missing {tune_path}")
    tdata = json.loads(tune_path.read_text(encoding="utf-8"))
    target_name = tdata[selector_key]
    for row in tdata["configs"]:
        if row["name"] == target_name:
            return target_name, row["params"]
    raise KeyError(f"Missing config {target_name} in tuning_log.json")


def run_dynamic_stress(
    eng: nlo_rs.RustAaaGiEngine,
    renders_dir: Path,
    kpn_cfg: AaaRenderConfig,
    nbsrf5_cfg: AaaRenderConfig,
    muller_cfg: AaaRenderConfig,
) -> Dict[str, Any]:
    """24-frame fast-motion SkinnedArena stress test (dt=0.12s + faster camera pan) comparing lag/ghosting."""
    w, h = 1280, 720
    dyn_seed = 34004
    n_dyn = 24
    dt_dyn = 0.12
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    pos, look, fov = eng.default_camera()
    sweep = camera_sweep_frames(pos, look, fov, n_frames=n_dyn, dx=0.22, dz=0.10)

    eng.animate_scene((n_dyn - 1) * dt_dyn)
    f_pos, f_look, f_fov = sweep[-1]
    ref_hdr, _ = eng.render_pure_mc(
        f_pos, f_look, fov_deg=f_fov, spp=512, max_bounces=6, use_alias_table=True, seed=340999
    )
    eng.animate_scene(0.0)

    reblur_fix_cfg = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=1, tau_unc=0.0,
        train_steps=kpn_cfg.train_steps, train_rays=kpn_cfg.train_rays, lr=kpn_cfg.lr, ema_decay=kpn_cfg.ema_decay,
        profile_stages=False,
    )
    dyn_cfgs = {
        "ZeroData_N2N_KPN": kpn_cfg,
        "ZeroData_ReBLUR_Fixed": reblur_fix_cfg,
        "NBSRF5_NoShadowHead_HWRT": nbsrf5_cfg,
        "MullerNRC_SVGF_HWRT": muller_cfg,
    }
    dyn_res: Dict[str, Any] = {}
    vis: Dict[str, Tuple[Image.Image, str]] = {"Ref": (Image.fromarray(aces_tonemap(ref_hdr)), "Dynamic Frame 23 Ref")}
    for off, (mname, cfg) in enumerate(dyn_cfgs.items()):
        eng.reset_cache(dyn_seed + 301 + off)
        eng.reset_temporal()
        hdr, st, f2f = run_sweep(eng, "SkinnedArena", dyn_seed, sweep, cfg, measure_f2f=True, dt_step=dt_dyn)
        tm_m = tm_mse(hdr, ref_hdr)
        hd_m = hdr_mse(hdr, ref_hdr)
        ss_m = tm_ssim(hdr, ref_hdr)
        gr_m = tm_grad_l1(hdr, ref_hdr)
        t_ms = float(st["steady_total_ms"])
        dyn_res[mname] = {
            "tm_mse": tm_m, "hdr_mse": hd_m, "tm_ssim": ss_m, "grad_l1": gr_m, "f2f": f2f, "total_ms": t_ms
        }
        vis[mname] = (Image.fromarray(aces_tonemap(hdr)), f"tm_mse={tm_m:.5f} SSIM={ss_m:.4f} {t_ms:.1f}ms")

    build_2x2_panel(
        "SkinnedArena_DynamicFast",
        dyn_seed,
        [
            ("N-BSRF 5.0 (m10)", *vis["NBSRF5_NoShadowHead_HWRT"]),
            ("Muller-2021 + SVGF (m11)", *vis["MullerNRC_SVGF_HWRT"]),
            ("ZeroData_N2N_KPN (m17)", *vis["ZeroData_N2N_KPN"]),
            ("512-spp 6-Bounce MC Ref", *vis["Ref"]),
        ],
        renders_dir / "SkinnedArena_dynamic_compare_2x2.png",
    )
    return dyn_res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selector", default="selected_best_mse", choices=["selected_best_mse", "selected_best_fast"])
    args = parser.parse_args()

    out_dir = ROOT / "results" / "exp_027_zerodata_kpn"
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    tuned_name, tuned_p = load_tuned_params(out_dir, args.selector)
    ts = int(tuned_p["train_steps"])
    tr = int(tuned_p["train_rays"])
    lr = float(tuned_p["lr"])
    ema = float(tuned_p["ema_decay"])

    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting exp_027 across n={len(TEST_SEEDS_EXP25)} ({len(EXP25_FAMILIES)} families), tuned={tuned_name} ({tuned_p})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    ref_bounces = 6

    eng = nlo_rs.RustAaaGiEngine(0)

    kpn_cfg = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
        train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True,
    )
    nbsrf5_cfg = AaaRenderConfig(
        gi_mode=10, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
    )
    muller_cfg = AaaRenderConfig(
        gi_mode=11, use_hwrt=True, use_nrc=True,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
    )

    cfgs: Dict[str, Tuple[AaaRenderConfig, bool, str]] = {
        "ZeroData_ReBLUR_Fixed": (AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=1, tau_unc=0.0,
            train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True,
        ), True, "none"),
        "Null_Untrained_KPN": (AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=2, tau_unc=0.0,
            train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False,
        ), False, "untrained_kpn"),
        "Null_UniformKernel": (AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=3, tau_unc=0.0,
            train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False,
        ), False, "none"),
        "Null_BlindZero_KPN": (AaaRenderConfig(
            gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            blind_zero=True, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False,
        ), False, "none"),
        "MullerNRC_SVGF_HWRT": (muller_cfg, True, "none"),
        "NBSRF5_NoShadowHead_HWRT": (nbsrf5_cfg, True, "none"),
        "ZeroData_N2N_KPN": (kpn_cfg, True, "none"),
    }
    all_methods = list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]

    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"tm_mse": [], "hdr_mse": [], "tm_ssim": [], "grad_l1": [], "total_ms": [], "f2f": [], "max_hdr": []}
        for m in all_methods
    }
    stage_timings: Dict[str, Dict[str, List[float]]] = {
        m: {"gbuf_ms": [], "restir_ms": [], "nrc_train_ms": [], "nrc_eval_ms": [], "svgf_ms": [], "total_ms": []}
        for m, (c, _, _) in cfgs.items() if c.profile_stages
    }
    ray_stats: Dict[str, Dict[str, List[float]]] = {
        m: {"diff_rays": [], "spec_rays": [], "total_bounce_rays": []}
        for m in ("MullerNRC_SVGF_HWRT", "NBSRF5_NoShadowHead_HWRT", "ZeroData_ReBLUR_Fixed", "ZeroData_N2N_KPN")
    }
    scenes_meta: List[Dict[str, Any]] = []

    eng.set_preset("TexturedVilla", seed=VAL_SEEDS_EXP25[0], width=w, height=h, use_vk_hw_rt=True)
    wp, wl, wf = eng.default_camera()
    for k in range(10):
        eng.render_frame(wp, wl, fov_deg=wf, seed=70 + k, **kpn_cfg.as_kwargs())

    for idx, seed in enumerate(TEST_SEEDS_EXP25):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        scenes_meta.append({"idx": idx, "seed": int(seed), "family": fam})
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        f_pos, f_look, f_fov = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=ref_spp, max_bounces=ref_bounces,
            use_alias_table=True, seed=330000 + seed,
        )
        if fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)

        save_visual = idx < len(EXP25_FAMILIES) and fam in VISUAL_FAMILIES
        vis_imgs: Dict[str, Tuple[Image.Image, str]] = {}
        if save_visual:
            im_ref = Image.fromarray(aces_tonemap(ref_hdr))
            im_ref.save(renders_dir / f"{fam}_Ref512spp.png")
            vis_imgs["Ref_512spp"] = (im_ref, "Ground Truth Reference")

        ms_eq_target = 25.0
        for offset, (mname, (cfg, do_f2f, k_mode)) in enumerate(cfgs.items()):
            eng.reset_cache(seed + 101 + offset)
            eng.reset_temporal()
            if k_mode == "untrained_kpn":
                eng.randomize_kpn_weights(seed + 777)
            hdr, st, f2f_v = run_sweep(eng, fam, seed, sweep, cfg, measure_f2f=do_f2f)
            tm_m = tm_mse(hdr, ref_hdr)
            hd_m = hdr_mse(hdr, ref_hdr)
            ss_m = tm_ssim(hdr, ref_hdr)
            gr_m = tm_grad_l1(hdr, ref_hdr)
            t_ms = float(st["steady_total_ms"])
            metrics[mname]["tm_mse"].append(tm_m)
            metrics[mname]["hdr_mse"].append(hd_m)
            metrics[mname]["tm_ssim"].append(ss_m)
            metrics[mname]["grad_l1"].append(gr_m)
            metrics[mname]["total_ms"].append(t_ms)
            metrics[mname]["max_hdr"].append(float(np.max(hdr)))
            if do_f2f:
                metrics[mname]["f2f"].append(f2f_v)
            if mname in stage_timings:
                for k in stage_timings[mname]:
                    stage_timings[mname][k].append(float(st[f"steady_{k}"]))
            if mname in ray_stats:
                d_tr = float(st["diffuse_rays_traced"])
                s_tr = float(st["glossy_rays_traced"])
                ray_stats[mname]["diff_rays"].append(d_tr)
                ray_stats[mname]["spec_rays"].append(s_tr)
                ray_stats[mname]["total_bounce_rays"].append(d_tr + s_tr)
            if mname == "ZeroData_N2N_KPN":
                ms_eq_target = t_ms
            if save_visual and mname in (
                "ZeroData_N2N_KPN", "ZeroData_ReBLUR_Fixed", "NBSRF5_NoShadowHead_HWRT", "MullerNRC_SVGF_HWRT", "Null_UniformKernel"
            ):
                im_m = Image.fromarray(aces_tonemap(hdr))
                if mname == "ZeroData_N2N_KPN":
                    im_m.save(renders_dir / f"{fam}_ZeroData_N2N_KPN.png")
                elif mname == "NBSRF5_NoShadowHead_HWRT":
                    im_m.save(renders_dir / f"{fam}_NBSRF5_m10.png")
                vis_imgs[mname] = (im_m, f"tm_mse={tm_m:.5f} SSIM={ss_m:.4f} {t_ms:.1f}ms")

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        mc1_hdr, mc1_ms = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=1, max_bounces=ref_bounces, use_alias_table=True, seed=9000 + seed
        )
        metrics["PureMC_1spp"]["tm_mse"].append(tm_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["hdr_mse"].append(hdr_mse(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["tm_ssim"].append(tm_ssim(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["grad_l1"].append(tm_grad_l1(mc1_hdr, ref_hdr))
        metrics["PureMC_1spp"]["total_ms"].append(float(mc1_ms))

        if save_visual:
            build_2x2_panel(
                fam,
                int(seed),
                [
                    ("N-BSRF 5.0 (m10)", *vis_imgs["NBSRF5_NoShadowHead_HWRT"]),
                    ("Muller-2021 + SVGF (m11)", *vis_imgs["MullerNRC_SVGF_HWRT"]),
                    ("ZeroData_N2N_KPN (m17)", *vis_imgs["ZeroData_N2N_KPN"]),
                    ("512-spp 6-Bounce MC Ref", *vis_imgs["Ref_512spp"]),
                ],
                renders_dir / f"{fam}_compare_2x2.png",
            )
            if fam in ("CrytekSponza", "CyberHallPBR", "NordicFoundry", "CathedralVault"):
                build_2x2_panel(
                    fam,
                    int(seed),
                    [
                        ("Null: UniformKernel", *vis_imgs["Null_UniformKernel"]),
                        ("ZeroData_ReBLUR_Fixed (0 KPN)", *vis_imgs["ZeroData_ReBLUR_Fixed"]),
                        ("ZeroData_N2N_KPN (m17 full)", *vis_imgs["ZeroData_N2N_KPN"]),
                        ("512-spp 6-Bounce MC Ref", *vis_imgs["Ref_512spp"]),
                    ],
                    renders_dir / f"{fam}_ablations_2x2.png",
                )

        eq_spp = max(2, int(round(ms_eq_target / max(float(mc1_ms), 0.5))))
        mce_hdr, mce_ms = eng.render_pure_mc(
            f_pos, f_look, fov_deg=f_fov, spp=eq_spp, max_bounces=ref_bounces, use_alias_table=True, seed=9500 + seed
        )
        metrics["PureMC_EqualTime"]["tm_mse"].append(tm_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["hdr_mse"].append(hdr_mse(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["tm_ssim"].append(tm_ssim(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["grad_l1"].append(tm_grad_l1(mce_hdr, ref_hdr))
        metrics["PureMC_EqualTime"]["total_ms"].append(float(mce_ms))

        i_k = metrics["ZeroData_N2N_KPN"]
        i_f = metrics["ZeroData_ReBLUR_Fixed"]
        i_v5 = metrics["NBSRF5_NoShadowHead_HWRT"]
        i_m = metrics["MullerNRC_SVGF_HWRT"]
        print(
            f"  [{idx+1:2d}/{len(TEST_SEEDS_EXP25)} {fam:18s}] kpn={i_k['tm_mse'][-1]:.5f}({i_k['total_ms'][-1]:.1f}ms, s={i_k['tm_ssim'][-1]:.3f}) "
            f"fix={i_f['tm_mse'][-1]:.5f} v5={i_v5['tm_mse'][-1]:.5f}({i_v5['total_ms'][-1]:.1f}ms) mul={i_m['tm_mse'][-1]:.5f}",
            flush=True,
        )
        thermal_guard()

    dyn_stress = run_dynamic_stress(eng, renders_dir, kpn_cfg, nbsrf5_cfg, muller_cfg)
    print(f"\nDynamic stress check (SkinnedArena 24f fast motion): {dyn_stress}", flush=True)
    del eng

    summary_table = {m: {k: summarize(v) for k, v in md.items() if len(v) > 0} for m, md in metrics.items()}
    stage_summary = {m: {k: summarize(v) for k, v in sd.items()} for m, sd in stage_timings.items()}
    ray_summary = {m: {k: summarize(v) for k, v in rd.items()} for m, rd in ray_stats.items()}

    def subset_summary(pred_fn) -> Dict[str, Any]:
        idxs = [s["idx"] for s in scenes_meta if pred_fn(s["family"])]
        return {
            m: {k: summarize([md[k][i] for i in idxs]) for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "total_ms")}
            for m, md in metrics.items()
        }

    meta = build_meta(
        exp_id="exp_027_zerodata_kpn",
        seeds=list(TEST_SEEDS_EXP25),
        tuning_seeds=list(VAL_SEEDS_EXP25),
        config={
            "resolution": f"{w}x{h}",
            "n_families": len(EXP25_FAMILIES),
            "families": list(EXP25_FAMILIES),
            "unseen_families": ["BotanicalAtrium", "NordicFoundry", "CathedralVault"],
            "never_tuned_10th_family": "CathedralVault",
            "ref_spp": ref_spp,
            "ref_bounces": ref_bounces,
            "n_frames": n_frames,
            "tuned_selected": tuned_name,
            "tuned_params": tuned_p,
            "offline_weights": False,
        },
        repo_root=ROOT,
    )
    payload = {
        "elapsed_s": time.perf_counter() - t_start,
        "gpu_env": {"start": gpu_env_start, "end": query_gpu_env()},
        "scenes": scenes_meta,
        "summary_table": summary_table,
        "unseen3_summary": subset_summary(lambda f: f in ("BotanicalAtrium", "NordicFoundry", "CathedralVault")),
        "cathedral_unseen_summary": subset_summary(lambda f: f == "CathedralVault"),
        "foundry_unseen_summary": subset_summary(lambda f: f == "NordicFoundry"),
        "atrium_unseen_summary": subset_summary(lambda f: f == "BotanicalAtrium"),
        "stage_timings_ms": stage_summary,
        "ray_stats": ray_summary,
        "dynamic_stress_skinned_arena_24f": dyn_stress,
    }
    write_results(out_dir / "results.json", payload, meta)
    print(f"\nSaved {out_dir / 'results.json'} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
