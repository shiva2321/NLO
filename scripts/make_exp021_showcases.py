"""Generate 5 real 1280x720 side-by-side MP4/GIF showcase reels for exp_021_nbsrf35_hybrid."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nlo_rs
from nlo.game_gi import AaaRenderConfig, aces_tonemap

ANIM_FAMILIES = ("SkinnedArena", "CrytekSponza", "BunnyTeapotGallery")


def find_ffmpeg() -> str:
    p = shutil.which("ffmpeg")
    if p:
        return p
    cand = Path(r"F:\tools\ffmpeg\bin\ffmpeg.exe")
    if cand.exists():
        return str(cand)
    raise FileNotFoundError("ffmpeg not found on PATH or F:\\tools\\ffmpeg\\bin\\ffmpeg.exe")


def encode_mp4_and_gif(frames: List[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24) -> None:
    ffmpeg = find_ffmpeg()
    h, w, _ = frames[0].shape
    log_path = mp4_path.with_suffix(".ffmpeg.log")
    with open(log_path, "w", encoding="utf-8") as log_f:
        cmd_mp4 = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
            str(mp4_path),
        ]
        proc = subprocess.Popen(cmd_mp4, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_f)
        assert proc.stdin is not None
        for frm in frames:
            proc.stdin.write(frm.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg MP4 failed ({rc}): {log_path.read_text(encoding='utf-8', errors='replace')}")
    log_path.unlink(missing_ok=True)

    cmd_gif = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path),
        "-vf", f"fps={fps},scale=854:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        str(gif_path),
    ]
    subprocess.run(cmd_gif, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_wipe_reel(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    w: int,
    h: int,
    n_frames: int,
    cfg_right: AaaRenderConfig,
    cam_fn: Callable[[int, int], Tuple[List[float], List[float], float]],
    left_label: str,
    right_label: str,
    animate: bool,
    left_mode: str = "mc1",
) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, float]]:
    eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
    eff_tris = eng.effective_tri_count()
    p0, l0, f0 = cam_fn(0, n_frames)
    for k in range(8):
        if animate and fam in ANIM_FAMILIES:
            eng.animate_scene(0.0)
        eng.render_frame(p0, l0, fov_deg=f0, seed=seed * 17 + k, **cfg_right.as_kwargs())

    cfg_v3 = AaaRenderConfig(**{**cfg_right.__dict__, "gi_mode": 7, "train_steps": 4, "train_rays": 2048, "lr": 0.016, "ema_decay": 0.86, "tau_unc": 0.0})
    cfg_v4 = AaaRenderConfig(**{**cfg_right.__dict__, "gi_mode": 8, "train_steps": 2, "train_rays": 1536, "lr": 0.018, "ema_decay": 0.86, "tau_unc": 0.22})
    cfg_m6 = AaaRenderConfig(**{**cfg_v3.__dict__, "gi_mode": 6, "train_steps": 3, "use_shadow_head": False})
    cfg_m2 = AaaRenderConfig(**{**cfg_v3.__dict__, "gi_mode": 2, "train_steps": 3, "use_shadow_head": False, "use_hwrt": True})

    frames: List[np.ndarray] = []
    thumbs: List[np.ndarray] = []
    sample_idx = {0, n_frames // 3, (2 * n_frames) // 3, n_frames - 1}
    ms_list: List[float] = []
    shad_skips: List[float] = []
    diff_skips: List[float] = []
    spec_skips: List[float] = []

    for fi in range(n_frames):
        cp, cl, cf = cam_fn(fi, n_frames)
        if animate and fam in ANIM_FAMILIES:
            eng.animate_scene(fi * 0.04)

        phase = 0.5 + 0.30 * math.sin(2.0 * math.pi * fi / max(n_frames, 1))
        split_x = int(phase * w)

        hdr_r, st_r = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 97 + fi, **cfg_right.as_kwargs())
        right_rgb = aces_tonemap(hdr_r)
        if fi >= 8:
            ms_list.append(float(st_r["total_ms"]))
            dsk = float(st_r.get("diffuse_rays_skipped", 0))
            dtr = float(st_r.get("diffuse_rays_traced", 0))
            ssk_g = float(st_r.get("glossy_rays_skipped", 0))
            str_g = float(st_r.get("glossy_rays_traced", 0))
            ssk = float(st_r.get("shad_rays_skipped", 0))
            strc = float(st_r.get("shad_rays_traced", 0))
            if dsk + dtr > 0:
                diff_skips.append(dsk / (dsk + dtr))
            if ssk_g + str_g > 0:
                spec_skips.append(ssk_g / (ssk_g + str_g))
            if ssk + strc > 0:
                shad_skips.append(ssk / (ssk + strc))

        if left_mode == "mc1":
            hdr_l, _ = eng.render_pure_mc(cp, cl, fov_deg=cf, spp=1, max_bounces=8, use_alias_table=True, seed=seed * 131 + fi)
            left_rgb = aces_tonemap(hdr_l)
        elif left_mode == "v3":
            hdr_l, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 97 + fi, **cfg_v3.as_kwargs())
            left_rgb = aces_tonemap(hdr_l)
        elif left_mode == "v4":
            hdr_l, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 97 + fi, **cfg_v4.as_kwargs())
            left_rgb = aces_tonemap(hdr_l)
        elif left_mode == "m6":
            hdr_l, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 97 + fi, **cfg_m6.as_kwargs())
            left_rgb = aces_tonemap(hdr_l)
        elif left_mode == "m2":
            hdr_l, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 97 + fi, **cfg_m2.as_kwargs())
            left_rgb = aces_tonemap(hdr_l)
        else:
            left_rgb = right_rgb

        comp = right_rgb.copy()
        comp[:, :split_x, :] = left_rgb[:, :split_x, :]
        comp[:, max(0, split_x - 2):min(w, split_x + 2), :] = np.array([255, 225, 110], dtype=np.uint8)

        im = Image.fromarray(comp)
        draw = ImageDraw.Draw(im)
        hud_bar = 28
        draw.rectangle([0, 0, w, hud_bar], fill=(16, 18, 24))
        ms = float(st_r["total_ms"])
        dsk = int(st_r.get("diffuse_rays_skipped", 0))
        dtr = int(st_r.get("diffuse_rays_traced", 0))
        ssk_g = int(st_r.get("glossy_rays_skipped", 0))
        str_g = int(st_r.get("glossy_rays_traced", 0))
        ssk = int(st_r.get("shad_rays_skipped", 0))
        strc = int(st_r.get("shad_rays_traced", 0))
        diff_pct = 100.0 * dsk / max(dsk + dtr, 1)
        spec_pct = 100.0 * ssk_g / max(ssk_g + str_g, 1)
        shad_pct = 100.0 * ssk / max(ssk + strc, 1)
        draw.text(
            (10, 7),
            f"{left_label} <|> {right_label} | {fam} ({eff_tris:,} tris) @ {w}x{h} | {ms:.1f} ms ({1000.0/max(ms,0.1):.1f} FPS) | D:{diff_pct:.0f}% S:{spec_pct:.0f}% Sh:{shad_pct:.0f}%",
            fill=(150, 230, 255),
        )
        arr = np.asarray(im, dtype=np.uint8)
        frames.append(arr)
        if fi in sample_idx:
            thumbs.append(arr)

    summary = {
        "mean_ms": float(np.mean(ms_list)) if ms_list else 0.0,
        "mean_fps": float(1000.0 / max(float(np.mean(ms_list)), 0.1)) if ms_list else 0.0,
        "mean_diff_skip": float(np.mean(diff_skips)) if diff_skips else 0.0,
        "mean_spec_skip": float(np.mean(spec_skips)) if spec_skips else 0.0,
        "mean_shad_skip": float(np.mean(shad_skips)) if shad_skips else 0.0,
    }
    return frames, thumbs, summary


def main() -> None:
    out_dir = ROOT / "results" / "exp_021_nbsrf35_hybrid"
    tuning_path = out_dir / "tuning_log.json"
    sel = json.loads(tuning_path.read_text(encoding="utf-8"))["selected"]["config"]
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    cfg_hw = AaaRenderConfig(
        gi_mode=9,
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
        profile_stages=False,
    )

    eng = nlo_rs.RustAaaGiEngine(0)
    specs = [
        {
            "slug": "reel1_sponza_mc1_vs_nbsrf35_720p",
            "fam": "CrytekSponza",
            "seed": 25000,
            "w": 1280,
            "h": 720,
            "n_frames": 96,
            "animate": True,
            "left_mode": "mc1",
            "left_label": "Pure MC 1-spp",
            "right_label": "N-BSRF 3.5 Hybrid (m9)",
            "cam_fn": lambda f, n: (
                [-6.8 + 7.2 * (f / max(n - 1, 1)), 1.75 + 0.25 * math.sin(2.0 * math.pi * f / n), 0.35 * math.sin(2.0 * math.pi * f / n)],
                [1.8, 1.85, 0.0],
                58.0,
            ),
        },
        {
            "slug": "reel2_bunny_teapot_v4_vs_v35_720p",
            "fam": "BunnyTeapotGallery",
            "seed": 25001,
            "w": 1280,
            "h": 720,
            "n_frames": 96,
            "animate": True,
            "left_mode": "v4",
            "left_label": "N-BSRF 4.0 (m8)",
            "right_label": "N-BSRF 3.5 Hybrid (m9)",
            "cam_fn": lambda f, n: (
                [1.85 * math.sin(0.85 * math.pi * (f / max(n - 1, 1) - 0.5)), 1.38 + 0.15 * math.cos(2.0 * math.pi * f / n), 2.75],
                [0.0, 0.65, -0.35],
                52.0,
            ),
        },
        {
            "slug": "reel3_colonnade_1m_720p",
            "fam": "InstancedColonnade1M",
            "seed": 25002,
            "w": 1280,
            "h": 720,
            "n_frames": 96,
            "animate": False,
            "left_mode": "v4",
            "left_label": "N-BSRF 4.0 (m8)",
            "right_label": "N-BSRF 3.5 Hybrid (1.01M tris)",
            "cam_fn": lambda f, n: (
                [0.45 * math.sin(2.0 * math.pi * f / n), 1.55, 5.2 - 7.0 * (f / max(n - 1, 1))],
                [0.0, 1.35, -14.0],
                58.0,
            ),
        },
        {
            "slug": "reel4_skinned_arena_lbs_720p",
            "fam": "SkinnedArena",
            "seed": 25004,
            "w": 1280,
            "h": 720,
            "n_frames": 96,
            "animate": True,
            "left_mode": "mc1",
            "left_label": "Pure MC 1-spp",
            "right_label": "N-BSRF 3.5 Hybrid + 2-Bone LBS",
            "cam_fn": lambda f, n: (
                [3.6 * math.sin(2.0 * math.pi * f / n), 2.15, 3.8 * math.cos(2.0 * math.pi * f / n)],
                [0.0, 1.05, 0.0],
                54.0,
            ),
        },
        {
            "slug": "reel5_cyberhall_mirrors_720p",
            "fam": "CyberHallPBR",
            "seed": 25005,
            "w": 1280,
            "h": 720,
            "n_frames": 96,
            "animate": False,
            "left_mode": "v3",
            "left_label": "N-BSRF 3.0 (m7)",
            "right_label": "N-BSRF 3.5 Hybrid (3x3 SVGF)",
            "cam_fn": lambda f, n: (
                [0.55 * math.sin(2.0 * math.pi * f / n), 1.48, 3.6 - 5.0 * (f / max(n - 1, 1))],
                [0.0, 1.15, -9.0],
                58.0,
            ),
        },
    ]

    all_thumbs: List[Tuple[str, List[np.ndarray]]] = []
    manifest: List[Dict[str, Any]] = []
    for sp in specs:
        print(f"Rendering {sp['slug']} ({sp['fam']} @ {sp['w']}x{sp['h']}, {sp['n_frames']}f)...", flush=True)
        frames, thumbs, summary = render_wipe_reel(
            eng,
            sp["fam"],
            int(sp["seed"]),
            int(sp["w"]),
            int(sp["h"]),
            int(sp["n_frames"]),
            cfg_hw,
            sp["cam_fn"],
            sp["left_label"],
            sp["right_label"],
            bool(sp["animate"]),
            left_mode=str(sp["left_mode"]),
        )
        mp4_p = vid_dir / f"{sp['slug']}.mp4"
        gif_p = vid_dir / f"{sp['slug']}.gif"
        encode_mp4_and_gif(frames, mp4_p, gif_p, fps=24)
        all_thumbs.append((sp["slug"], thumbs))
        manifest.append({
            "slug": sp["slug"],
            "family": sp["fam"],
            "width": sp["w"],
            "height": sp["h"],
            "frames": sp["n_frames"],
            "mp4_bytes": mp4_p.stat().st_size,
            "gif_bytes": gif_p.stat().st_size,
            **summary,
        })
        print(
            f"  Saved {mp4_p.name} ({mp4_p.stat().st_size // 1024} KB) & {gif_p.name} ({gif_p.stat().st_size // 1024} KB) | "
            f"{summary['mean_ms']:.1f} ms ({summary['mean_fps']:.1f} FPS) DiffSkip={summary['mean_diff_skip']*100:.0f}% SpecSkip={summary['mean_spec_skip']*100:.0f}% ShadSkip={summary['mean_shad_skip']*100:.0f}%",
            flush=True,
        )

    del eng

    tw, th = 420, 236
    pad_top = 28
    sheet = Image.new("RGB", (tw * 4, (th + pad_top) * len(all_thumbs)), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for ri, (slug, tlist) in enumerate(all_thumbs):
        y0 = ri * (th + pad_top)
        draw.rectangle([0, y0, tw * 4, y0 + pad_top], fill=(24, 28, 36))
        draw.text((10, y0 + 7), slug, fill=(150, 230, 255))
        for ci, frm in enumerate(tlist[:4]):
            im = Image.fromarray(frm).resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(im, (ci * tw, y0 + pad_top))
    sheet_path = vid_dir / "exp021_contact_sheet.png"
    sheet.save(sheet_path)

    lines = ["# exp_021 Showcase Reels", "", "| Slug | Family | Resolution | Frames | MP4 (KB) | GIF (KB) | Mean ms (FPS) | DiffSkip | SpecSkip | ShadSkip |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m in manifest:
        lines.append(
            f"| `{m['slug']}` | {m['family']} | {m['width']}x{m['height']} | {m['frames']} | "
            f"{m['mp4_bytes']//1024} | {m['gif_bytes']//1024} | {m['mean_ms']:.1f} ({m['mean_fps']:.1f}) | "
            f"{m['mean_diff_skip']*100:.0f}% | {m['mean_spec_skip']*100:.0f}% | {m['mean_shad_skip']*100:.0f}% |"
        )
    (vid_dir / "manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved showcase contact sheet -> {sheet_path}", flush=True)


if __name__ == "__main__":
    main()
