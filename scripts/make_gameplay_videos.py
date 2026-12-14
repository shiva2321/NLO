"""Render real-time gameplay MP4 videos and animated GIFs powered by RustGameGiEngine.

All frames are rendered live on GPU from `nlo_rs.RustGameGiEngine`, overlaid with genuine
per-frame measured GPU timings (never synthetic numbers), and encoded cleanly via ffmpeg.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import nlo_rs
from nlo.game_gi import aces_tonemap, build_stress_obj_room

OUT_DIR = REPO_ROOT / "results" / "exp_013_game_gi" / "videos"


def _font(sz: int = 16) -> ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


FONT_HD = _font(17)
FONT_SM = _font(14)


def draw_hud(rgb: np.ndarray, top_left: str, top_right: str = "", split_x: int | None = None,
             split_labels: tuple[str, str] | None = None) -> np.ndarray:
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, _ = img.size
    if split_x is not None:
        draw.line([(split_x, 0), (split_x, img.height)], fill=(255, 255, 255, 220), width=2)
        if split_labels is not None:
            draw.rectangle([10, img.height - 38, 290, img.height - 8], fill=(12, 14, 18, 195))
            draw.text((18, img.height - 32), split_labels[0], fill=(255, 190, 140), font=FONT_SM)
            draw.rectangle([w - 310, img.height - 38, w - 10, img.height - 8], fill=(12, 14, 18, 195))
            draw.text((w - 302, img.height - 32), split_labels[1], fill=(140, 245, 210), font=FONT_SM)

    draw.rectangle([10, 10, min(w - 10, 12 + len(top_left) * 10 + 16), 38], fill=(10, 12, 18, 190))
    draw.text((18, 15), top_left, fill=(238, 244, 252), font=FONT_HD)
    if top_right:
        rw = len(top_right) * 10 + 18
        draw.rectangle([w - rw - 10, 10, w - 10, 38], fill=(10, 12, 18, 190))
        draw.text((w - rw, 15), top_right, fill=(145, 245, 195), font=FONT_HD)
    return np.asarray(img, dtype=np.uint8)


def encode_mp4_and_gif(
    name: str,
    width: int,
    height: int,
    fps_mp4: int,
    gif_width: int,
    fps_gif: int,
    frame_gen: Callable[[], list[np.ndarray]],
) -> tuple[Path, Path, list[np.ndarray]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = frame_gen()
    mp4_path = OUT_DIR / f"{name}.mp4"
    gif_path = OUT_DIR / f"{name}.gif"

    cmd_mp4 = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(fps_mp4), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd_mp4, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 failed for {name} (exit={rc})")

    # Two-pass palette-optimized GIF directly from the crisp MP4
    cmd_gif = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vf", f"fps={fps_gif},scale={gif_width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a",
        str(gif_path),
    ]
    subprocess.run(cmd_gif, check=True)
    return mp4_path, gif_path, frames


def render_archvilla_walkthrough(eng: nlo_rs.RustGameGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1280, 720, 144
    eng.set_preset("ArchVilla", seed=9500)
    eng.reset_all(101, -4.0)

    # Warmup first-frame allocator & Hash-NRC cache smoothly (4 steps)
    p0, l0, fov = eng.default_camera()
    for i in range(6):
        eng.render_frame(p0, l0, fov_deg=fov, width=w, height=h, gi_mode=1, train_steps=3, lr=0.018, ema_decay=0.90, profile_stages=False, seed=1 + i)

    frames: list[np.ndarray] = []
    ms_acc: list[float] = []
    for f in range(n_frames):
        t = f / (n_frames - 1)
        # Smooth strafe & push down central threshold while panning from West doorway portal to East cool gallery
        px = -0.15 + 0.52 * math.sin(math.pi * t * 0.85)
        py = 1.62 + 0.05 * math.sin(2.0 * math.pi * t)
        pz = -4.1 + 2.65 * t
        lx = -0.15 + 1.65 * (0.5 - 0.5 * math.cos(math.pi * t))
        ly = 1.42
        lz = 2.4 + 1.8 * t

        # Mid-walkthrough: overhead lamps swing + pulse power smoothly
        if f >= 48 and f % 2 == 0:
            ang = 2.0 * math.pi * ((f - 48) / 96.0)
            lscale = 1.0 + 0.60 * math.sin(ang * 1.5)
            eng.shift_lights(0.45 * math.sin(ang), 0.0, 0.30 * math.cos(ang), light_scale=lscale)
            state_lbl = f"DynLights Pwr={lscale:.2f}x"
        elif f < 48:
            state_lbl = "Static 1.0x"
        else:
            ang = 2.0 * math.pi * ((f - 48) / 96.0)
            lscale = 1.0 + 0.60 * math.sin(ang * 1.5)
            state_lbl = f"DynLights Pwr={lscale:.2f}x"

        hdr, st = eng.render_frame(
            [px, py, pz], [lx, ly, lz], fov_deg=fov, width=w, height=h,
            gi_mode=1, use_restir=True, use_svgf=True, use_nrc=True,
            train_steps=3, train_rays=2048, lr=0.018, ema_decay=0.90, profile_stages=False, seed=100 + f,
        )
        gms = float(st["total_ms"])
        ms_acc.append(gms)
        rgb = aces_tonemap(hdr, exposure=1.05)
        rgb = draw_hud(
            rgb,
            f"ArchVilla (3,896 tris) | Hyb1B BVH2+ReSTIR+HashNRC+SVGF | {state_lbl}",
            f"GPU: {gms:.1f} ms ({1000.0 / max(gms, 0.1):.1f} FPS) | {w}x{h}",
        )
        frames.append(rgb)
    print(f"[Clip 1] ArchVilla mean GPU ms={np.mean(ms_acc):.2f} ({1000.0/np.mean(ms_acc):.1f} FPS)")
    return encode_mp4_and_gif("01_archvilla_dyn_lights", w, h, 24, 640, 18, lambda: frames)


def render_colonnade_split(eng: nlo_rs.RustGameGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1280, 720, 144
    eng.set_preset("Colonnade", seed=9501)
    eng.reset_all(101, -4.0)
    p0, l0, fov = eng.default_camera()
    for i in range(6):
        eng.render_frame(p0, l0, fov_deg=fov, width=w, height=h, gi_mode=1, train_steps=3, lr=0.018, ema_decay=0.90, profile_stages=False, seed=1 + i)

    frames: list[np.ndarray] = []
    gi_ms_list, mc_ms_list = [], []
    for f in range(n_frames):
        t = f / (n_frames - 1)
        px = 2.0 * math.sin(math.pi * t * 1.1 - 0.55)
        py = 2.15 + 0.35 * math.sin(math.pi * t)
        pz = -7.0 + 4.4 * t
        cam_p = [px, py, pz]
        cam_l = [0.0, 1.85, 1.5]

        # Daylight noon -> Golden dusk -> Twilight blue sky + glowing archway torches
        if t < 0.35:
            sun_s, l_s, fog_d, tint = 1.15, 0.55, 0.0, [1.0, 1.0, 1.0]
            tod = "Noon Sun"
        elif t < 0.70:
            u = (t - 0.35) / 0.35
            sun_s = 1.15 - 0.85 * u
            l_s = 0.55 + 1.45 * u
            fog_d = 0.012 * u
            tint = [1.0 + 0.25 * math.sin(math.pi * u), 1.0 - 0.12 * u, 1.0 - 0.35 * u]
            tod = "Golden Sunset"
        else:
            u = (t - 0.70) / 0.30
            sun_s = 0.30 - 0.24 * u
            l_s = 2.0 + 0.8 * u
            fog_d = 0.012 + 0.006 * u
            tint = [0.95, 0.92, 1.05]
            tod = "Twilight + Torches"
        eng.update_lighting(light_scale=l_s, sun_scale=sun_s, fog_density=fog_d, color_tint=tint)

        hdr_gi, st_gi = eng.render_frame(
            cam_p, cam_l, fov_deg=fov, width=w, height=h,
            gi_mode=1, train_steps=3, train_rays=2048, lr=0.018, ema_decay=0.90, profile_stages=False, seed=2000 + f,
        )
        hdr_mc, mc_ms = eng.render_pure_mc(
            cam_p, cam_l, fov_deg=fov, width=w, height=h, spp=1, max_bounces=10, seed=3000 + f,
        )
        gms = float(st_gi["total_ms"])
        gi_ms_list.append(gms)
        mc_ms_list.append(float(mc_ms))

        rgb_gi = aces_tonemap(hdr_gi, exposure=1.05)
        rgb_mc = aces_tonemap(hdr_mc, exposure=1.05)
        # Animated wipe near center (sweeps slightly so viewer sees direct side-by-side over pillars & bronze sphere)
        sx = int(w * (0.50 + 0.18 * math.sin(2.0 * math.pi * t)))
        comp = rgb_gi.copy()
        comp[:, :sx] = rgb_mc[:, :sx]
        comp = draw_hud(
            comp,
            f"Colonnade (4,548 tris) | Time: {tod}",
            f"Ours: {gms:.1f}ms vs PureMC 1spp: {mc_ms:.1f}ms",
            split_x=sx,
            split_labels=("LEFT: PureMC 1-spp Path Trace", "RIGHT: Our GameGI Hyb1B"),
        )
        frames.append(comp)
    print(f"[Clip 2] Colonnade Ours={np.mean(gi_ms_list):.2f}ms vs PureMC1={np.mean(mc_ms_list):.2f}ms")
    return encode_mp4_and_gif("02_colonnade_split_vs_puremc", w, h, 24, 640, 18, lambda: frames)


def render_neoncorridor_flythrough(eng: nlo_rs.RustGameGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1280, 720, 144
    eng.set_preset("NeonCorridor", seed=9502)
    eng.reset_all(101, -4.0)
    p0, l0, fov = eng.default_camera()
    for i in range(6):
        eng.render_frame(p0, l0, fov_deg=fov, width=w, height=h, gi_mode=0, train_steps=3, lr=0.018, ema_decay=0.90, profile_stages=False, seed=1 + i)

    frames: list[np.ndarray] = []
    z_ms, h_ms = [], []
    for f in range(n_frames):
        t = f / (n_frames - 1)
        px = 0.28 * math.sin(2.0 * math.pi * t * 1.3)
        py = 1.42 + 0.12 * math.cos(2.0 * math.pi * t * 2.0)
        pz = -1.5 + 10.2 * t
        lx = 0.38 * math.sin(2.0 * math.pi * t * 1.3 + 0.4)
        ly = 1.35
        lz = pz + 5.5

        # Pulsing RGB neon color wave through fog
        phase = 2.0 * math.pi * t * 1.5
        tint = [
            0.85 + 0.45 * math.sin(phase),
            0.85 + 0.45 * math.sin(phase + 2.094),
            0.95 + 0.40 * math.sin(phase + 4.188),
        ]
        eng.update_lighting(light_scale=1.25, sun_scale=1.0, fog_density=0.055, color_tint=tint)

        # First 84 frames: Zero-Indirect (0 indirect bounce rays!); last 60 frames: Hybrid 1-Bounce!
        gi_mode = 0 if f < 84 else 1
        hdr, st = eng.render_frame(
            [px, py, pz], [lx, ly, lz], fov_deg=fov, width=w, height=h,
            gi_mode=gi_mode, train_steps=3, train_rays=2048, lr=0.018, ema_decay=0.90, profile_stages=False, seed=4000 + f,
        )
        gms = float(st["total_ms"])
        (z_ms if gi_mode == 0 else h_ms).append(gms)
        m_lbl = "ZeroInd (0 indirect rays/px)" if gi_mode == 0 else "Hyb1B (+1 glossy bounce ray/px)"
        rgb = aces_tonemap(hdr, exposure=1.0)
        rgb = draw_hud(
            rgb,
            f"NeonCorridor (288 emitters + Fog) | {m_lbl}",
            f"GPU: {gms:.1f} ms ({1000.0 / max(gms, 0.1):.1f} FPS) | {w}x{h}",
        )
        frames.append(rgb)
    print(f"[Clip 3] NeonCorridor ZeroInd={np.mean(z_ms):.2f}ms ({1000.0/np.mean(z_ms):.1f} FPS) | Hyb1B={np.mean(h_ms):.2f}ms")
    return encode_mp4_and_gif("03_neoncorridor_flythrough", w, h, 24, 640, 18, lambda: frames)


def render_obj_moving_light(eng: nlo_rs.RustGameGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 960, 540, 120
    obj_txt, mtl_txt = build_stress_obj_room(subdiv=16)
    tris, emits = eng.load_obj_str(obj_txt, mtl_txt)
    eng.reset_all(777, -4.0)
    cam_look = [0.15, 1.15, 0.85]
    for i in range(6):
        eng.render_frame([0.0, 1.5, -2.5], cam_look, fov_deg=65.0, width=w, height=h, gi_mode=1, train_steps=3, lr=0.018, ema_decay=0.90, profile_stages=False, seed=1 + i)

    frames: list[np.ndarray] = []
    ms_list = []
    for f in range(n_frames):
        t = f / (n_frames - 1)
        yaw = math.radians(-26.0 + 52.0 * (0.5 - 0.5 * math.cos(math.pi * t)))
        dist = 3.2 - 0.65 * math.sin(math.pi * t)
        cam_p = [cam_look[0] + dist * math.sin(yaw), 1.48 + 0.25 * math.sin(2.0 * math.pi * t), cam_look[2] - dist * math.cos(yaw)]

        # Orbit ceiling luminaire in a circle to sweep moving soft shadows + reflections!
        ang = 2.0 * math.pi * t * 1.5
        eng.shift_lights(1.15 * math.sin(ang), 0.0, 0.95 * math.cos(ang), light_scale=1.15)

        hdr, st = eng.render_frame(
            cam_p, cam_look, fov_deg=65.0, width=w, height=h,
            gi_mode=1, train_steps=3, train_rays=2048, lr=0.018, ema_decay=0.90, profile_stages=False, seed=6000 + f,
        )
        gms = float(st["total_ms"])
        ms_list.append(gms)
        rgb = aces_tonemap(hdr, exposure=1.0)
        rgb = draw_hud(
            rgb,
            f"Imported Wavefront .OBJ ({tris} tris / {emits} emits) | Moving Lamp + Orbit",
            f"Hyb1B GPU: {gms:.1f} ms ({1000.0 / max(gms, 0.1):.1f} FPS)",
        )
        frames.append(rgb)
    print(f"[Clip 4] OBJ Moving Light mean GPU ms={np.mean(ms_list):.2f} ({1000.0/np.mean(ms_list):.1f} FPS)")
    return encode_mp4_and_gif("04_obj_moving_luminaire", w, h, 24, 560, 18, lambda: frames)


def save_contact_sheet(all_clips: list[tuple[str, list[np.ndarray]]]) -> Path:
    tw, th = 420, 236
    pad = 8
    rows = len(all_clips)
    cols = 4
    canvas = Image.new("RGB", (pad + cols * (tw + pad), pad + rows * (th + 24 + pad)), (16, 18, 24))
    draw = ImageDraw.Draw(canvas)
    for r, (label, frs) in enumerate(all_clips):
        y0 = pad + r * (th + 24 + pad)
        idxs = [0, len(frs) // 3, (2 * len(frs)) // 3, len(frs) - 1]
        for c, fi in enumerate(idxs):
            x0 = pad + c * (tw + pad)
            draw.text((x0 + 4, y0 + 4), f"{label} | frame {fi+1}/{len(frs)}", fill=(225, 232, 242), font=FONT_SM)
            tile = Image.fromarray(frs[fi]).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(tile, (x0, y0 + 22))
    out = OUT_DIR / "gameplay_contact_sheet.png"
    canvas.save(out)
    return out


def main() -> None:
    eng = nlo_rs.RustGameGiEngine(max_train_rays=2048, max_width=1280, max_height=720, seed=42)
    outputs = []
    contact = []
    for title, fn in [
        ("01 ArchVilla", render_archvilla_walkthrough),
        ("02 Colonnade Split", render_colonnade_split),
        ("03 NeonCorridor", render_neoncorridor_flythrough),
        ("04 OBJ Moving Light", render_obj_moving_light),
    ]:
        mp4, gif, frs = fn(eng)
        outputs.append((mp4, gif))
        contact.append((title, frs))
        print(f"Saved {mp4} ({mp4.stat().st_size // 1024} KB) + {gif} ({gif.stat().st_size // 1024} KB)")

    sheet = save_contact_sheet(contact)
    print(f"Saved keyframe storyboard contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
