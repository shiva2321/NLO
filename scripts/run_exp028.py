"""Frozen held-out evaluation for exp_028_nbsrf6_sh_cv (TEST_SEEDS_EXP25, n=40 @ 1280x720).

Zero offline weights, zero synthetic training datasets, zero RGB hallucination.
Evaluates:
  - NBSRF6_SH2_EC         (m18, unc=0: SH2 + HWRT Replay + Prime Hash + EC ReBLUR)
  - NBSRF6_SH0_EC         (m18, unc=1: SH off ablation)
  - NBSRF6_SH1_EC         (m18, unc=2: linear SH1 ablation)
  - NBSRF6_SH2_NoReplay   (m18, unc=3: 4x2048 SW training ablation)
  - NBSRF6_SH2_OldReBLUR  (m18, unc=4: exp_027 ReBLUR filter ablation)
  - NBSRF6_SH2_RawCV      (m18, unc=5, use_svgf=False: raw pre-denoiser Path B test)
  - NBSRF6_SH0_RawCV      (m18, unc=7, use_svgf=False: raw pre-denoiser SH-off control)
  - Null_Untrained_V6     (m18, unc=6)
  - Null_BlindZero_V6     (m18, unc=0, blind_zero=True)
  - ZeroData_ReBLUR_Fixed (m17, unc=1 baseline)
  - NBSRF5_NoShadowHead_HWRT (m10 baseline)
  - NBSRF5_RawCV          (m10, use_svgf=False raw baseline)
  - MullerNRC_SVGF_HWRT   (m11 baseline)
  - PureMC_1spp & PureMC_EqualTime
plus 24-frame SkinnedArena dynamic stress test and CrytekSponza 1024-spp noise-floor check.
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP25_FAMILIES,
    TEST_SEEDS_EXP25,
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


def tm_f2f_diff(a: np.ndarray, b: np.ndarray) -> float:
    ta = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    tb = np.maximum(np.asarray(b, dtype=np.float64), 0.0)
    return float(np.mean(((ta / (1.0 + ta)) - (tb / (1.0 + tb))) ** 2))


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


def get_header_font(size: int = 26) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/consolab.ttf"):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def build_2x2_panel(
    title: str,
    seed: int,
    quads: List[Tuple[str, Image.Image, str]],
    out_path: Path,
    exp_label: str = "exp_028_nbsrf6_sh_cv",
) -> None:
    pw, ph = 960, 540
    hdr_h = 46
    top_h = 54
    gap = 10
    canvas = Image.new("RGB", (pw * 2 + gap * 3, top_h + (ph + hdr_h) * 2 + gap * 3), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    ft = get_header_font(30)
    fh = get_header_font(22)
    draw.text((gap, 11), f"{title} (#{seed}) — {exp_label} (1280x720, zero offline data)", fill=(235, 240, 248), font=ft)
    for qi, (lbl, im, sub) in enumerate(quads[:4]):
        r, c = qi // 2, qi % 2
        x0 = gap + c * (pw + gap)
        y0 = top_h + gap + r * (ph + hdr_h + gap)
        draw.rectangle([x0, y0, x0 + pw, y0 + hdr_h], fill=(28, 32, 42))
        draw.text((x0 + 12, y0 + 10), f"{lbl}  |  {sub}", fill=(220, 232, 248), font=fh)
        im_rs = im.resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im_rs, (x0, y0 + hdr_h))
    canvas.save(out_path)


def run_sweep(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
    measure_f2f: bool = False,
    dt_step: float = 0.05,
) -> Tuple[np.ndarray, Dict[str, float], float]:
    anim = fam in ANIM_FAMILIES
    prev_hdr = None
    f2f_diffs: List[float] = []
    agg_lists: Dict[str, List[float]] = {k: [] for k in ("total_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "diffuse_rays_traced", "glossy_rays_traced")}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if anim:
            eng.animate_scene(fi * dt_step)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= 4:
            for k in agg_lists:
                if k in st:
                    agg_lists[k].append(float(st[k]))
            if measure_f2f and prev_hdr is not None:
                f2f_diffs.append(tm_f2f_diff(hdr, prev_hdr))
        prev_hdr = hdr
        last_hdr = hdr
    agg_st = {f"steady_{k}": (float(np.mean(v)) if v else 0.0) for k, v in agg_lists.items()}
    return last_hdr, agg_st, (float(np.mean(f2f_diffs)) if f2f_diffs else 0.0)


def main() -> None:
    out_dir = ROOT / "results" / "exp_028_nbsrf6_sh_cv"
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    tune_path = out_dir / "tuning_log.json"
    if not tune_path.exists():
        raise FileNotFoundError(f"Run scripts/tune_exp028.py first; missing {tune_path}")
    tdata = json.loads(tune_path.read_text(encoding="utf-8"))
    tuned_name = tdata["selected"]
    tp = tdata["selected_config"]
    ts = int(tp["train_steps"])
    tr = int(tp["train_rays"])
    lr = float(tp["lr"])
    ema = float(tp["ema_decay"])
    tau = float(tp["tau_unc"])

    w, h = 1280, 720
    n_frames = 16
    ref_spp = 512
    ref_bounces = 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting exp_028 n={len(TEST_SEEDS_EXP25)} ({len(EXP25_FAMILIES)} families), tuned={tuned_name} ({tp})", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)

    v6_full_cfg = AaaRenderConfig(
        gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True,
        unc_mode=0, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True,
    )
    cfgs: Dict[str, Tuple[AaaRenderConfig, bool]] = {
        "NBSRF6_SH2_EC": (v6_full_cfg, True),
        "NBSRF6_SH0_EC": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True), True),
        "NBSRF6_SH1_EC": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=2, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True), True),
        "NBSRF6_SH2_NoReplay": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=3, tau_unc=tau, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF6_SH2_OldReBLUR": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=4, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=True), True),
        "NBSRF6_SH2_RawCV": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, use_svgf=False, unc_mode=5, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "NBSRF6_SH0_RawCV": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, use_svgf=False, unc_mode=7, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "Null_Untrained_V6": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=6, tau_unc=tau, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "Null_BlindZero_V6": (AaaRenderConfig(gi_mode=18, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=tau, blind_zero=True, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False), False),
        "ZeroData_ReBLUR_Fixed": (AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF5_NoShadowHead_HWRT": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
        "NBSRF5_RawCV": (AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, use_svgf=False, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False), False),
        "MullerNRC_SVGF_HWRT": (AaaRenderConfig(gi_mode=11, use_hwrt=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True), True),
    }

    records: Dict[str, List[Dict[str, Any]]] = {k: [] for k in list(cfgs.keys()) + ["PureMC_1spp", "PureMC_EqualTime"]}
    sponza_1024: List[Dict[str, Any]] = []
    saved_vis_fams = set()

    for idx, seed in enumerate(TEST_SEEDS_EXP25):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        thermal_guard()
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        ref_hdr, _ = eng.render_pure_mc(
            sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
            spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=330000 + seed,
        )
        ref_1024 = None
        if fam == "CrytekSponza":
            ref_1024, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=1024, max_bounces=ref_bounces, use_alias_table=True, seed=990000 + seed,
            )
        if anim:
            eng.animate_scene(0.0)
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)

        vis_quads: Dict[str, Tuple[Image.Image, str]] = {}
        for mname, (cfg, do_f2f) in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, st, f2f = run_sweep(eng, fam, seed, sweep, cfg, measure_f2f=do_f2f)
            tm_m = tm_mse(hdr, ref_hdr)
            hd_m = hdr_mse(hdr, ref_hdr)
            ss_m = tm_ssim(hdr, ref_hdr)
            gr_m = tm_grad_l1(hdr, ref_hdr)
            e_ratio = float(np.mean(hdr)) / ref_mean
            rec = {
                "fam": fam, "seed": int(seed),
                "tm_mse": tm_m, "hdr_mse": hd_m, "tm_ssim": ss_m, "grad_l1": gr_m,
                "energy_ratio": e_ratio, "mean_lum": float(np.mean(hdr)), "ref_mean": ref_mean,
                "f2f": f2f,
                "total_ms": float(st["steady_total_ms"]),
                "nrc_train_ms": float(st["steady_nrc_train_ms"]),
                "nrc_eval_ms": float(st["steady_nrc_eval_ms"]),
                "svgf_ms": float(st["steady_svgf_ms"]),
            }
            records[mname].append(rec)
            if ref_1024 is not None and mname in ("NBSRF6_SH2_EC", "NBSRF6_SH0_EC", "NBSRF6_SH2_RawCV", "NBSRF6_SH0_RawCV", "NBSRF5_NoShadowHead_HWRT", "ZeroData_ReBLUR_Fixed"):
                sponza_1024.append({
                    "method": mname, "seed": int(seed),
                    "tm_mse_1024": tm_mse(hdr, ref_1024), "tm_ssim_1024": tm_ssim(hdr, ref_1024),
                    "hdr_mse_1024": hdr_mse(hdr, ref_1024),
                    "energy_ratio_1024": float(np.mean(hdr)) / max(float(np.mean(ref_1024)), 1e-6),
                })
            if fam in VISUAL_FAMILIES and fam not in saved_vis_fams and mname in ("NBSRF6_SH2_EC", "NBSRF5_NoShadowHead_HWRT", "ZeroData_ReBLUR_Fixed", "NBSRF6_SH2_RawCV", "NBSRF6_SH0_RawCV", "NBSRF6_SH2_OldReBLUR"):
                vis_quads[mname] = (Image.fromarray(aces_tonemap(hdr)), f"tm={tm_m:.5f} SSIM={ss_m:.4f} e={e_ratio:.2f} {st['steady_total_ms']:.1f}ms")

        # PureMC_1spp & PureMC_EqualTime (4 spp ~ matched time)
        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        for pname, spp_n in (("PureMC_1spp", 1), ("PureMC_EqualTime", 4)):
            mc_hdr, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=spp_n, max_bounces=ref_bounces, use_alias_table=True, seed=550000 + seed + spp_n,
            )
            records[pname].append({
                "fam": fam, "seed": int(seed),
                "tm_mse": tm_mse(mc_hdr, ref_hdr), "hdr_mse": hdr_mse(mc_hdr, ref_hdr),
                "tm_ssim": tm_ssim(mc_hdr, ref_hdr), "grad_l1": tm_grad_l1(mc_hdr, ref_hdr),
                "energy_ratio": float(np.mean(mc_hdr)) / ref_mean, "mean_lum": float(np.mean(mc_hdr)), "ref_mean": ref_mean,
                "f2f": 0.0, "total_ms": 0.0, "nrc_train_ms": 0.0, "nrc_eval_ms": 0.0, "svgf_ms": 0.0,
            })
        if anim:
            eng.animate_scene(0.0)

        if fam in VISUAL_FAMILIES and fam not in saved_vis_fams:
            saved_vis_fams.add(fam)
            ref_im = Image.fromarray(aces_tonemap(ref_hdr))
            build_2x2_panel(
                fam, seed,
                [
                    ("N-BSRF 5.0 (m10)", *vis_quads["NBSRF5_NoShadowHead_HWRT"]),
                    ("ReBLUR_Fixed (m17)", *vis_quads["ZeroData_ReBLUR_Fixed"]),
                    ("N-BSRF 6.0 SH2+EC (m18)", *vis_quads["NBSRF6_SH2_EC"]),
                    (f"{ref_spp}-spp MC Ref", ref_im, f"mean={ref_mean:.4f}"),
                ],
                renders_dir / f"{fam}_compare_2x2.png",
            )
            if fam == "CrytekSponza":
                build_2x2_panel(
                    f"{fam}_Ablations", seed,
                    [
                        ("SH0 RawCV (no filter)", *vis_quads["NBSRF6_SH0_RawCV"]),
                        ("SH2 RawCV (no filter)", *vis_quads["NBSRF6_SH2_RawCV"]),
                        ("SH2 + OldReBLUR", *vis_quads["NBSRF6_SH2_OldReBLUR"]),
                        ("SH2 + EC ReBLUR", *vis_quads["NBSRF6_SH2_EC"]),
                    ],
                    renders_dir / "CrytekSponza_ablations_2x2.png",
                )

        v6r = records["NBSRF6_SH2_EC"][-1]
        v5r = records["NBSRF5_NoShadowHead_HWRT"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:20s} #{seed}: "
            f"V6={v6r['tm_mse']:.5f}({v6r['total_ms']:.1f}ms,e={v6r['energy_ratio']:.2f}) "
            f"V5={v5r['tm_mse']:.5f}({v5r['total_ms']:.1f}ms,e={v5r['energy_ratio']:.2f})",
            flush=True,
        )

    # Dynamic 24-frame fast-motion SkinnedArena stress test
    dyn_seed = 34004
    n_dyn = 24
    dt_dyn = 0.12
    eng.set_preset("SkinnedArena", seed=dyn_seed, width=w, height=h, use_vk_hw_rt=True)
    pos, look, fov = eng.default_camera()
    sweep_d = camera_sweep_frames(pos, look, fov, n_frames=n_dyn, dx=0.22, dz=0.10)
    eng.animate_scene((n_dyn - 1) * dt_dyn)
    ref_d, _ = eng.render_pure_mc(sweep_d[-1][0], sweep_d[-1][1], fov_deg=sweep_d[-1][2], spp=512, max_bounces=6, use_alias_table=True, seed=340999)
    eng.animate_scene(0.0)
    dyn_res: Dict[str, Any] = {}
    dyn_vis: Dict[str, Tuple[Image.Image, str]] = {"Ref": (Image.fromarray(aces_tonemap(ref_d)), "Dynamic Frame 23 Ref")}
    for off, mname in enumerate(("NBSRF6_SH2_EC", "ZeroData_ReBLUR_Fixed", "NBSRF5_NoShadowHead_HWRT", "MullerNRC_SVGF_HWRT")):
        dcfg = cfgs[mname][0]
        eng.reset_cache(dyn_seed + 301 + off)
        eng.reset_temporal()
        hd, sd, f2fd = run_sweep(eng, "SkinnedArena", dyn_seed, sweep_d, dcfg, measure_f2f=True, dt_step=dt_dyn)
        dyn_res[mname] = {
            "tm_mse": tm_mse(hd, ref_d), "hdr_mse": hdr_mse(hd, ref_d), "tm_ssim": tm_ssim(hd, ref_d),
            "grad_l1": tm_grad_l1(hd, ref_d), "f2f": f2fd, "total_ms": float(sd["steady_total_ms"]),
        }
        dyn_vis[mname] = (Image.fromarray(aces_tonemap(hd)), f"tm={dyn_res[mname]['tm_mse']:.5f} SSIM={dyn_res[mname]['tm_ssim']:.4f} {dyn_res[mname]['total_ms']:.1f}ms")
    build_2x2_panel(
        "SkinnedArena_DynamicFast", dyn_seed,
        [
            ("N-BSRF 5.0 (m10)", *dyn_vis["NBSRF5_NoShadowHead_HWRT"]),
            ("ReBLUR_Fixed (m17)", *dyn_vis["ZeroData_ReBLUR_Fixed"]),
            ("N-BSRF 6.0 SH2+EC (m18)", *dyn_vis["NBSRF6_SH2_EC"]),
            ("512-spp MC Ref", *dyn_vis["Ref"]),
        ],
        renders_dir / "SkinnedArena_dynamic_compare_2x2.png",
    )

    unseen3 = {"BotanicalAtrium", "NordicFoundry", "CathedralVault"}
    summary: Dict[str, Any] = {}
    print("\n=== EXP_028 HELD-OUT SUMMARY (n=40 @ 1280x720) ===", flush=True)
    for mname, rows in records.items():
        s = {
            k: summarize([r[k] for r in rows])
            for k in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "energy_ratio", "f2f", "total_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms")
        }
        u3 = [r for r in rows if r["fam"] in unseen3]
        cat = [r for r in rows if r["fam"] == "CathedralVault"]
        spz = [r for r in rows if r["fam"] == "CrytekSponza"]
        s["unseen3_tm_mse"] = float(np.mean([r["tm_mse"] for r in u3]))
        s["unseen3_tm_ssim"] = float(np.mean([r["tm_ssim"] for r in u3]))
        s["cathedral_tm_mse"] = float(np.mean([r["tm_mse"] for r in cat]))
        s["sponza_energy_ratio"] = float(np.mean([r["energy_ratio"] for r in spz]))
        summary[mname] = s
        print(
            f"  {mname:26s}: tm={s['tm_mse']['mean']:.5f}±{s['tm_mse']['ci95']:.5f} "
            f"hdr={s['hdr_mse']['mean']:.4f} ssim={s['tm_ssim']['mean']:.4f} "
            f"e={s['energy_ratio']['mean']:.3f}(spz={s['sponza_energy_ratio']:.3f}) "
            f"ms={s['total_ms']['mean']:.2f}(tr={s['nrc_train_ms']['mean']:.2f},sg={s['svgf_ms']['mean']:.2f})",
            flush=True,
        )

    gpu_env_end = query_gpu_env()
    meta = build_meta("exp_028_nbsrf6_sh_cv", list(TEST_SEEDS_EXP25), {"tuned": tuned_name, "tuned_params": tp, "w": w, "h": h, "ref_spp": ref_spp})
    payload = {
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "elapsed_s": float(time.perf_counter() - t_start),
        "summary": summary,
        "records": records,
        "dynamic_stress": dyn_res,
        "sponza_1024": sponza_1024,
    }
    write_results(out_dir / "results.json", payload, meta)
    print(f"Done in {payload['elapsed_s']:.1f}s. GPU end: {gpu_env_end}", flush=True)


if __name__ == "__main__":
    main()
