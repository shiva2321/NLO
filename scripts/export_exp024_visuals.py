"""Generate native 1280x720 renders and full-resolution 2x2 per-scene comparison panels for exp_024.

Produces readable, pixel-accurate 1280x720 individual PNGs and 2560x1440+ 2x2 side-by-side
comparison boards for CrytekSponza, BunnyTeapotGallery, CyberHallPBR, BotanicalAtrium, and NordicFoundry.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nlo_rs
from nlo.game_gi import (
    EXP24_FAMILIES,
    TEST_SEEDS_EXP24,
    AaaRenderConfig,
    aces_tonemap,
    camera_sweep_frames,
    tm_mse,
    tm_ssim,
)
from nlo.neural_recon import load_unet_weights_bin

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery", "BotanicalAtrium", "NordicFoundry")
TARGET_FAMILIES = ("CrytekSponza", "BunnyTeapotGallery", "CyberHallPBR", "BotanicalAtrium", "NordicFoundry")


def run_sweep_hdr(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep: List[Tuple[List[float], List[float], float]],
    cfg: AaaRenderConfig,
):
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if fam in ANIM_FAMILIES:
            eng.animate_scene(fi * 0.05)
        last_hdr, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
    return last_hdr


def get_header_font(size: int = 28) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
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
    font = get_header_font(28)

    coords = [(0, 0), (pw + pad, 0), (0, ph + hdr_h + pad), (pw + pad, ph + hdr_h + pad)]
    for (title, im, stats_txt), (x0, y0) in zip(panels, coords):
        draw.rectangle([x0, y0, x0 + pw, y0 + hdr_h], fill=(24, 28, 36))
        draw.text((x0 + 16, y0 + 13), f"{fam} (#{seed}) | {title} | {stats_txt}", fill=(240, 244, 252), font=font)
        canvas.paste(im, (x0, y0 + hdr_h))

    canvas.save(out_path)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repack-only", action="store_true", help="Rebuild 2x2 panels from existing PNGs + results.json.")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "exp_024_pure_neural_vs_offline_gen"
    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    if args.repack_only:
        res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        st_tbl = res["summary_table"]
        for idx, seed in enumerate(TEST_SEEDS_EXP24[: len(EXP24_FAMILIES)]):
            fam = EXP24_FAMILIES[idx]
            if fam not in TARGET_FAMILIES:
                continue
            fam_dir = renders_dir / fam
            def _stats(m: str) -> str:
                return f"tm_mse={st_tbl[m]['tm_mse']['values'][idx]:.5f}  SSIM={st_tbl[m]['tm_ssim']['values'][idx]:.4f}"
            quads = [
                ("N-BSRF 5.0 (m10)", Image.open(fam_dir / "NBSRF5_NoShadowHead_HWRT.png"), _stats("NBSRF5_NoShadowHead_HWRT")),
                ("Opt1: PureNeural Online (m12)", Image.open(fam_dir / "PureNeural_Online.png"), _stats("PureNeural_Online")),
                ("Opt3: OfflineGen ZeroShot (m13)", Image.open(fam_dir / "OfflineGen_ZeroShot.png"), _stats("OfflineGen_ZeroShot")),
                ("512-spp 6-Bounce MC Ref", Image.open(fam_dir / "Ref_512spp.png"), "Ground Truth Reference"),
            ]
            build_2x2_panel(fam, seed, quads, renders_dir / f"{fam}_compare_2x2.png")
            print(f"Repacked readable 2x2 panel for {fam} (seed={seed})", flush=True)
        return

    tune = json.loads((out_dir / "tuning_log.json").read_text(encoding="utf-8"))
    sel_name = tune["selected_best_mse"]
    opt1_p = next(r["params"] for r in tune["configs"] if r["name"] == sel_name)
    ts = int(opt1_p["train_steps"])
    tr = int(opt1_p["train_rays"])
    lr = float(opt1_p["lr"])
    ema = float(opt1_p["ema_decay"])

    unet_w = load_unet_weights_bin(ROOT / "data" / "offline_gen_recon.bin")
    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_offline_unet_weights(unet_w)

    cfgs: Dict[str, AaaRenderConfig] = {
        "NBSRF5_NoShadowHead_HWRT": AaaRenderConfig(
            gi_mode=10, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        ),
        "MullerNRC_SVGF_HWRT": AaaRenderConfig(
            gi_mode=11, use_hwrt=True, use_nrc=True,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        ),
        "PureNeural_Online": AaaRenderConfig(
            gi_mode=12, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=True,
            unc_mode=0, train_steps=ts, train_rays=tr, lr=lr, ema_decay=ema, profile_stages=False,
        ),
        "OfflineGen_ZeroShot": AaaRenderConfig(
            gi_mode=13, use_hwrt=True, use_restir=False, use_svgf=False, use_nrc=False,
            train_steps=0, profile_stages=False,
        ),
    }

    w, h, n_frames = 1280, 720, 16
    for idx, seed in enumerate(TEST_SEEDS_EXP24[: len(EXP24_FAMILIES)]):
        fam = EXP24_FAMILIES[idx]
        if fam not in TARGET_FAMILIES:
            continue
        fam_dir = renders_dir / fam
        fam_dir.mkdir(parents=True, exist_ok=True)
        eng.set_preset(fam, seed=int(seed), width=w, height=h, use_vk_hw_rt=True)
        pos, look, fov = eng.default_camera()
        sweep = camera_sweep_frames(pos, look, fov, n_frames=n_frames, dx=0.14, dz=0.06)

        if fam in ANIM_FAMILIES:
            eng.animate_scene((n_frames - 1) * 0.05)
        fp, fl, ff = sweep[-1]
        ref_hdr, _ = eng.render_pure_mc(fp, fl, fov_deg=ff, spp=512, max_bounces=6, use_alias_table=True, seed=310000 + seed)
        ref_im = Image.fromarray(aces_tonemap(ref_hdr))
        ref_im.save(fam_dir / "Ref_512spp.png")
        if fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)

        rendered: Dict[str, Tuple[Image.Image, str]] = {}
        for off, (mname, cfg) in enumerate(cfgs.items()):
            eng.reset_cache(seed + 101 + off)
            eng.reset_temporal()
            hdr = run_sweep_hdr(eng, fam, seed, sweep, cfg)
            im = Image.fromarray(aces_tonemap(hdr))
            im.save(fam_dir / f"{mname}.png")
            stats_str = f"tm_mse={tm_mse(hdr, ref_hdr):.5f}  SSIM={tm_ssim(hdr, ref_hdr):.4f}"
            rendered[mname] = (im, stats_str)

        # Full-resolution 2x2 comparison panel (1280x720 per quadrant!)
        quads = [
            ("N-BSRF 5.0 NoShad (m10)", rendered["NBSRF5_NoShadowHead_HWRT"][0], rendered["NBSRF5_NoShadowHead_HWRT"][1]),
            ("Opt1: PureNeural Online (m12, 0 SVGF/TAA)", rendered["PureNeural_Online"][0], rendered["PureNeural_Online"][1]),
            ("Opt3: OfflineGen ZeroShot (m13, 0 SVGF/TAA)", rendered["OfflineGen_ZeroShot"][0], rendered["OfflineGen_ZeroShot"][1]),
            ("Reference 512-spp 6-Bounce MC", ref_im, "Ground Truth Reference"),
        ]
        build_2x2_panel(fam, seed, quads, renders_dir / f"{fam}_compare_2x2.png")
        print(f"Exported native 1280x720 renders & 2x2 panel for {fam} (seed={seed})", flush=True)


if __name__ == "__main__":
    main()
