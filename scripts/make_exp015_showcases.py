"""Render 1080p / 720p photorealistic MP4 + GIF gameplay & neural-uncertainty reels for exp_015_nbsrf_hwrt_gi."""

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
from nlo.game_gi import EXP15_FAMILIES, AaaRenderConfig, aces_tonemap


def inferno_colormap(val_01: np.ndarray) -> np.ndarray:
    """Map normalized [0, 1] 2D float array to crisp RGB uint8 heatmap (black->purple->orange->yellow)."""
    v = np.clip(val_01, 0.0, 1.0)
    xp = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    rp = np.array([12, 110, 220, 252, 255], dtype=np.float32)
    gp = np.array([10, 28, 72, 180, 250], dtype=np.float32)
    bp = np.array([28, 128, 64, 30, 165], dtype=np.float32)
    r = np.interp(v, xp, rp)
    g = np.interp(v, xp, gp)
    b = np.interp(v, xp, bp)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # optional fallback if system ffmpeg unavailable
    return imageio_ffmpeg.get_ffmpeg_exe()


def encode_mp4_and_gif(frames_rgb: List[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24) -> None:
    h, w, _ = frames_rgb[0].shape
    ffmpeg_exe = _find_ffmpeg()
    cmd_mp4 = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "17", "-preset", "fast", str(mp4_path),
    ]
    proc = subprocess.run(cmd_mp4, input=b"".join(f.tobytes() for f in frames_rgb), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mp4 failed: {proc.stderr.decode('utf-8', errors='replace')}")

    gif_w = min(w, 960)
    gif_h = int(round(gif_w * h / w))
    gif_h -= gif_h % 2
    cmd_gif = [
        ffmpeg_exe, "-y", "-i", str(mp4_path),
        "-vf", f"fps=20,scale={gif_w}:{gif_h}:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192[p];[s1][p]paletteuse=dither=bayer",
        "-loop", "0", str(gif_path),
    ]
    proc_g = subprocess.run(cmd_gif, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc_g.returncode != 0:
        raise RuntimeError(f"ffmpeg gif failed: {proc_g.stderr.decode('utf-8', errors='replace')}")


def render_wipe_reel(
    eng: "nlo_rs.RustAaaGiEngine",
    fam: str,
    seed: int,
    w: int,
    h: int,
    n_frames: int,
    cfg: AaaRenderConfig,
    cam_fn: Callable[[int, int], Tuple[List[float], List[float], float]],
    left_label: str,
    right_label: str,
    animate_flag: bool,
    split_mode: str = "mc1",  # "mc1", "single_head", "unc_heatmap"
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=cfg.use_hwrt)
    eng2 = None
    if split_mode == "single_head":
        eng2 = nlo_rs.RustAaaGiEngine(0)
        eng2.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=False)

    # Warmup initial frames cleanly before recording
    p0, l0, f0 = cam_fn(0, n_frames)
    for k in range(6):
        eng.render_frame(p0, l0, fov_deg=f0, seed=100 + k, **cfg.as_kwargs())
        if eng2 is not None:
            c2 = AaaRenderConfig(gi_mode=2, train_steps=cfg.train_steps, train_rays=cfg.train_rays, use_hwrt=False, profile_stages=False)
            eng2.render_frame(p0, l0, fov_deg=f0, seed=100 + k, **c2.as_kwargs())

    frames: List[np.ndarray] = []
    thumbs: List[np.ndarray] = []
    sample_idx = {0, n_frames // 3, (2 * n_frames) // 3, n_frames - 1}
    eff_tris = eng.effective_tri_count()

    for fi in range(n_frames):
        if animate_flag:
            t_s = fi * 0.045
            eng.animate_scene(t_s)
            if eng2 is not None:
                eng2.animate_scene(t_s)
        cp, cl, cf = cam_fn(fi, n_frames)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=5000 + fi, **cfg.as_kwargs())
        right_rgb = aces_tonemap(hdr, exposure=1.0)

        # Wipe position oscillates smoothly from 0.28 -> 0.52 -> 0.28
        wipe_frac = 0.36 + 0.14 * math.sin(2.0 * math.pi * fi / max(n_frames - 1, 1))
        split_x = int(w * wipe_frac)

        if split_mode == "mc1":
            mc1_hdr, _ = eng.render_pure_mc(cp, cl, fov_deg=cf, spp=1, max_bounces=6, seed=9000 + fi)
            left_rgb = aces_tonemap(mc1_hdr, exposure=1.0)
        elif split_mode == "single_head" and eng2 is not None:
            c2 = AaaRenderConfig(gi_mode=2, train_steps=cfg.train_steps, train_rays=cfg.train_rays, use_hwrt=False, profile_stages=False)
            h2, _ = eng2.render_frame(cp, cl, fov_deg=cf, seed=5000 + fi, **c2.as_kwargs())
            left_rgb = aces_tonemap(h2, exposure=1.0)
        else:
            unc = eng.read_uncertainty_map()
            sig = unc[..., 3]
            left_rgb = inferno_colormap(sig / max(float(np.percentile(sig[sig > 1e-4], 95)) if np.any(sig > 1e-4) else 1.0, 0.25))

        comp = right_rgb.copy()
        comp[:, :split_x, :] = left_rgb[:, :split_x, :]
        # Crisp divider bar
        comp[:, max(0, split_x - 2):min(w, split_x + 2), :] = np.array([255, 225, 110], dtype=np.uint8)

        im = Image.fromarray(comp)
        draw = ImageDraw.Draw(im)
        hud_bar = 28
        draw.rectangle([0, 0, w, hud_bar], fill=(16, 18, 24))
        ms = float(st["total_ms"])
        sk = int(st.get("glossy_rays_skipped", 0))
        tr = int(st.get("glossy_rays_traced", 0))
        skip_str = f" | Skip={100.0*sk/max(sk+tr,1):.0f}%" if (sk + tr) > 0 else ""
        draw.text(
            (10, 7),
            f"{left_label}   <|>   {right_label}   | {fam} ({eff_tris:,} tris) @ {w}x{h} | {ms:.1f} ms ({1000.0/max(ms,0.1):.1f} FPS){skip_str}",
            fill=(150, 230, 255),
        )
        arr = np.asarray(im, dtype=np.uint8)
        frames.append(arr)
        if fi in sample_idx:
            thumbs.append(arr)

    return frames, thumbs


def main() -> None:
    out_dir = ROOT / "results" / "exp_015_nbsrf_hwrt_gi"
    tuning_path = out_dir / "tuning_log.json"
    tau_unc = 0.70
    train_steps = 2
    train_rays = 2048
    lr = 0.015
    ema_decay = 0.90
    if tuning_path.exists():
        sel = json.loads(tuning_path.read_text(encoding="utf-8"))["selected_config"]
        tau_unc = float(sel["tau_unc"])
        train_steps = int(sel["train_steps"])
        train_rays = int(sel["train_rays"])
        lr = float(sel.get("lr", 0.015))
        ema_decay = float(sel.get("ema_decay", 0.90))

    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    eng = nlo_rs.RustAaaGiEngine(0)

    cfg_hw = AaaRenderConfig(
        gi_mode=4,
        train_steps=train_steps,
        train_rays=train_rays,
        lr=lr,
        ema_decay=ema_decay,
        tau_unc=tau_unc,
        use_hwrt=True,
        profile_stages=False,
    )

    specs = [
        {
            "slug": "reel1_crytek_sponza_1080p",
            "fam": "CrytekSponza",
            "seed": 13000,
            "w": 1920,
            "h": 1080,
            "n_frames": 96,
            "animate": True,
            "split_mode": "mc1",
            "left_label": "Pure MC 1-spp",
            "right_label": "N-BSRF + Unified Vulkan HW RT (Ours)",
            "cam_fn": lambda f, n: (
                [-11.5 + 8.5 * (f / max(n - 1, 1)), 2.15 + 0.25 * math.sin(2.0 * math.pi * f / n), -0.35 + 0.45 * math.sin(2.0 * math.pi * f / n)],
                [6.0, 2.75, -0.25],
                56.0,
            ),
        },
        {
            "slug": "reel2_bunny_teapot_1080p",
            "fam": "BunnyTeapotGallery",
            "seed": 13001,
            "w": 1920,
            "h": 1080,
            "n_frames": 96,
            "animate": True,
            "split_mode": "single_head",
            "left_label": "Single-Head NRC (exp_014)",
            "right_label": "Dual-Head N-BSRF + HW RT (Ours)",
            "cam_fn": lambda f, n: (
                [0.95 * math.sin(2.0 * math.pi * f / n), 1.48 + 0.18 * math.cos(2.0 * math.pi * f / n), 3.15 - 0.55 * (1.0 - math.cos(2.0 * math.pi * f / n)) * 0.5],
                [0.0, 0.88, -0.70],
                52.0,
            ),
        },
        {
            "slug": "reel3_colonnade_1m_1080p",
            "fam": "InstancedColonnade1M",
            "seed": 13002,
            "w": 1920,
            "h": 1080,
            "n_frames": 96,
            "animate": False,
            "split_mode": "mc1",
            "left_label": "Pure MC 1-spp",
            "right_label": "N-BSRF + Unified Vulkan HW RT (Ours)",
            "cam_fn": lambda f, n: (
                [0.35 * math.sin(2.0 * math.pi * f / n), 1.75, 2.5 - 10.5 * (f / max(n - 1, 1))],
                [0.0, 1.55, -18.0],
                58.0,
            ),
        },
        {
            "slug": "reel4_skinned_arena_1080p",
            "fam": "SkinnedArena",
            "seed": 13004,
            "w": 1920,
            "h": 1080,
            "n_frames": 96,
            "animate": True,
            "split_mode": "mc1",
            "left_label": "Pure MC 1-spp",
            "right_label": "N-BSRF + HW RT + 2-Bone LBS",
            "cam_fn": lambda f, n: (
                [2.2 * math.sin(math.pi * (f / max(n - 1, 1) - 0.5)), 2.25, 5.1],
                [0.0, 1.05, 0.0],
                54.0,
            ),
        },
        {
            "slug": "reel5_cyberhall_uncertainty_720p",
            "fam": "CyberHallPBR",
            "seed": 13005,
            "w": 1280,
            "h": 720,
            "n_frames": 96,
            "animate": True,
            "split_mode": "unc_heatmap",
            "left_label": "Learned Specular Uncertainty sigma_spec",
            "right_label": "N-BSRF + Unified HW RT",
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
        print(f"Rendering {sp['slug']} ({sp['fam']} @ {sp['w']}x{sp['h']}, {sp['n_frames']}f)...")
        frames, thumbs = render_wipe_reel(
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
            split_mode=sp["split_mode"],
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
        })
        print(f"  Saved {mp4_p.name} ({mp4_p.stat().st_size // 1024} KB) & {gif_p.name} ({gif_p.stat().st_size // 1024} KB)")

    # Build crisp contact sheet across all 5 reels (4 frames per reel)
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
    sheet_path = vid_dir / "exp015_contact_sheet.png"
    sheet.save(sheet_path)
    lines = ["# exp_015 Showcase Reels", "", "| Slug | Family | Resolution | Frames | MP4 (KB) | GIF (KB) |", "|---|---|---|---|---|---|"]
    for m in manifest:
        lines.append(f"| `{m['slug']}` | {m['family']} | {m['width']}x{m['height']} | {m['frames']} | {m['mp4_bytes']//1024} | {m['gif_bytes']//1024} |")
    (vid_dir / "manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved showcase contact sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
