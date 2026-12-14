"""Render 1080p/720p AAA PBR + 1M-Tri TLAS + Skinned LBS + Split-Lobe WMMA gameplay MP4s & GIFs.

All frames are rendered live on RTX 3060 GPU from `nlo_rs.RustAaaGiEngine` with genuine per-frame
measured GPU timings overlaid in the HUD (never synthetic numbers), encoded via ffmpeg, plus a
visual storyboard contact sheet (`aaa_gameplay_contact_sheet.png`).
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
from nlo.game_gi import AaaRenderConfig, aces_tonemap

OUT_DIR = REPO_ROOT / "results" / "exp_014_aaa_neural_gi" / "videos"


def _font(sz: int = 16) -> ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


FONT_HD = _font(17)
FONT_SM = _font(14)


def draw_hud(
    rgb: np.ndarray,
    top_left: str,
    top_right: str = "",
    split_x: int | None = None,
    split_labels: tuple[str, str] | None = None,
) -> np.ndarray:
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    if split_x is not None:
        draw.line([(split_x, 0), (split_x, h)], fill=(255, 255, 255, 225), width=3)
        if split_labels is not None:
            draw.rectangle([10, h - 40, 340, h - 8], fill=(10, 12, 18, 200))
            draw.text((18, h - 33), split_labels[0], fill=(255, 190, 140), font=FONT_SM)
            draw.rectangle([w - 380, h - 40, w - 10, h - 8], fill=(10, 12, 18, 200))
            draw.text((w - 372, h - 33), split_labels[1], fill=(140, 248, 210), font=FONT_SM)

    draw.rectangle([10, 10, min(w - 10, 16 + len(top_left) * 10 + 14), 40], fill=(10, 12, 18, 195))
    draw.text((18, 15), top_left, fill=(238, 245, 252), font=FONT_HD)
    if top_right:
        rw = len(top_right) * 10 + 18
        draw.rectangle([w - rw - 10, 10, w - 10, 40], fill=(10, 12, 18, 195))
        draw.text((w - rw, 15), top_right, fill=(145, 248, 195), font=FONT_HD)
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

    cmd_gif = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-vf", f"fps={fps_gif},scale={gif_width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a",
        str(gif_path),
    ]
    subprocess.run(cmd_gif, check=True)
    return mp4_path, gif_path, frames


def render_colonnade_1m_split(eng: nlo_rs.RustAaaGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1280, 720, 120
    eng.set_preset("InstancedColonnade1M", seed=11001, width=w, height=h)
    eff_tris = eng.effective_tri_count()
    emits = eng.emissive_count()
    cfg = AaaRenderConfig(gi_mode=2, train_steps=3, profile_stages=False)
    p0, l0, fov = eng.default_camera()
    for i in range(10):
        eng.render_frame(p0, l0, fov_deg=fov, seed=10 + i, **cfg.as_kwargs())

    def _gen() -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        ms_acc: list[float] = []
        for f in range(n_frames):
            t = f / (n_frames - 1)
            # Daylight -> warm sunset twilight transition as camera glides down the 1M-tri colonnade canal!
            sun_scale = max(0.08, 1.0 - 0.92 * t)
            lantern_scale = 0.65 + 1.35 * t
            sun_az = -0.35 + 0.65 * t
            sun_el = 0.52 - 0.34 * t
            sdir = [math.sin(sun_az) * math.cos(sun_el), math.sin(sun_el), math.cos(sun_az) * math.cos(sun_el)]
            eng.update_lighting(light_scale=lantern_scale, sun_scale=sun_scale, sun_dir=sdir)
            eng.animate_scene(t * 4.0)

            cam_pos = [0.45 * math.sin(math.tau * t * 0.6), 2.15 + 0.15 * math.sin(math.tau * t), 9.2 - 11.5 * t]
            look = [0.0, 1.65, cam_pos[2] - 18.0]
            hdr_s, st = eng.render_frame(cam_pos, look, fov_deg=fov, seed=1000 + f, **cfg.as_kwargs())
            hdr_mc, mc_ms = eng.render_pure_mc(cam_pos, look, fov_deg=fov, spp=1, max_bounces=6, seed=2000 + f)
            ms_acc.append(float(st["total_ms"]))

            rgb_s = aces_tonemap(hdr_s, 1.0)
            rgb_mc = aces_tonemap(hdr_mc, 1.0)
            sx = int(w * (0.18 + 0.64 * (0.5 - 0.5 * math.cos(math.tau * t))))
            comp = rgb_s.copy()
            comp[:, :sx] = rgb_mc[:, :sx]
            fps = 1000.0 / max(float(st["total_ms"]), 0.1)
            frames.append(draw_hud(
                comp,
                f"InstancedColonnade1M | {eff_tris:,} eff tris / {emits} emits | 720p",
                f"SplitLobe {st['total_ms']:.1f}ms ({fps:.1f} FPS) vs PureMC1 {mc_ms:.1f}ms",
                split_x=sx,
                split_labels=("LEFT: Pure MC 1-spp (Unfiltered)", "RIGHT: SplitLobe WMMA + Alias ReSTIR + Dual SVGF"),
            ))
        print(f"  [01_colonnade_1m_tris] mean={np.mean(ms_acc):.2f}ms ({1000.0/np.mean(ms_acc):.1f} FPS)")
        return frames

    return encode_mp4_and_gif("01_colonnade_1m_tris_split_vs_puremc", w, h, 24, 640, 15, _gen)


def render_skinned_arena_lbs(eng: nlo_rs.RustAaaGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1280, 720, 120
    eng.set_preset("SkinnedArena", seed=11002, width=w, height=h)
    cfg = AaaRenderConfig(gi_mode=2, train_steps=3, profile_stages=False)
    p0, l0, fov = eng.default_camera()
    for i in range(10):
        eng.render_frame(p0, l0, fov_deg=fov, seed=20 + i, **cfg.as_kwargs())

    def _gen() -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        ms_acc: list[float] = []
        for f in range(n_frames):
            t = f / (n_frames - 1)
            sim_t = t * 5.0
            eng.animate_scene(sim_t)
            ang = -0.38 + 0.76 * t
            cam_pos = [5.1 * math.sin(ang), 1.95 + 0.25 * math.sin(math.tau * t), 5.1 * math.cos(ang)]
            look = [0.5 * math.sin(sim_t * 0.85), 1.15, 0.2 * math.sin(sim_t * 1.7)]
            hdr, st = eng.render_frame(cam_pos, look, fov_deg=fov, seed=3000 + f, **cfg.as_kwargs())
            ms_acc.append(float(st["total_ms"]))
            fps = 1000.0 / max(float(st["total_ms"]), 0.1)
            frames.append(draw_hud(
                aces_tonemap(hdr, 1.0),
                "SkinnedArena | 2-Bone LBS BLAS Refit + Dynamic Object Motion Vectors | 720p",
                f"SplitLobe WMMA {st['total_ms']:.1f}ms ({fps:.1f} FPS)",
            ))
        print(f"  [02_skinned_arena_lbs] mean={np.mean(ms_acc):.2f}ms ({1000.0/np.mean(ms_acc):.1f} FPS)")
        return frames

    return encode_mp4_and_gif("02_skinned_arena_lbs_hero_spotlight", w, h, 24, 640, 15, _gen)


def render_cyberhall_zero_vs_split(eng: nlo_rs.RustAaaGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1280, 720, 120
    # Use two workspaces sequentially per scene preset? Keep single engine: run ZeroInd pass then SplitLobe pass on identical path!
    cfg_z = AaaRenderConfig(gi_mode=0, train_steps=3, profile_stages=False)
    cfg_s = AaaRenderConfig(gi_mode=2, train_steps=3, profile_stages=False)
    cam_traj = []
    for f in range(n_frames):
        t = f / (n_frames - 1)
        pos = [0.55 * math.sin(math.tau * t), 1.42 + 0.12 * math.sin(math.tau * t * 2.0), 3.6 - 7.8 * t]
        look = [0.0, 1.15, pos[2] - 7.5]
        cam_traj.append((pos, look))

    def _run_pass(cfg: AaaRenderConfig, seed_base: int) -> tuple[list[np.ndarray], list[float]]:
        eng.set_preset("CyberHallPBR", seed=11003, width=w, height=h)
        p0, l0, fov = eng.default_camera()
        for i in range(10):
            eng.render_frame(p0, l0, fov_deg=fov, seed=seed_base + i, **cfg.as_kwargs())
        rgbs, mss = [], []
        for f, (cp, cl) in enumerate(cam_traj):
            eng.animate_scene(f * 0.05)
            hdr, st = eng.render_frame(cp, cl, fov_deg=fov, seed=seed_base + 100 + f, **cfg.as_kwargs())
            rgbs.append(aces_tonemap(hdr, 1.0))
            mss.append(float(st["total_ms"]))
        return rgbs, mss

    def _gen() -> list[np.ndarray]:
        z_rgbs, z_ms = _run_pass(cfg_z, 4000)
        s_rgbs, s_ms = _run_pass(cfg_s, 5000)
        frames: list[np.ndarray] = []
        for f in range(n_frames):
            t = f / (n_frames - 1)
            sx = int(w * (0.20 + 0.60 * (0.5 - 0.5 * math.cos(math.tau * t))))
            comp = s_rgbs[f].copy()
            comp[:, :sx] = z_rgbs[f][:, :sx]
            frames.append(draw_hud(
                comp,
                "CyberHallPBR | Normal-Mapped Carbon-Hex + Wet Obsidian Puddles + 360 Neons",
                f"ZeroInd {z_ms[f]:.1f}ms vs SplitLobe {s_ms[f]:.1f}ms ({1000.0/max(s_ms[f],0.1):.1f} FPS)",
                split_x=sx,
                split_labels=("LEFT: ZeroInd (0 Indirect Rays)", "RIGHT: SplitLobe (Half-Res Glossy + Dual SVGF)"),
            ))
        print(f"  [03_cyberhall_pbr] ZeroInd={np.mean(z_ms):.2f}ms | SplitLobe={np.mean(s_ms):.2f}ms ({1000.0/np.mean(s_ms):.1f} FPS)")
        return frames

    return encode_mp4_and_gif("03_cyberhall_pbr_zeroind_vs_splitlobe", w, h, 24, 640, 15, _gen)


def render_textured_villa_1080p(eng: nlo_rs.RustAaaGiEngine) -> tuple[Path, Path, list[np.ndarray]]:
    w, h, n_frames = 1920, 1080, 96
    eng.set_preset("TexturedVilla", seed=11000, width=w, height=h)
    cfg = AaaRenderConfig(gi_mode=2, train_steps=2, profile_stages=False)
    p0, l0, fov = eng.default_camera()
    for i in range(10):
        eng.render_frame(p0, l0, fov_deg=fov, seed=60 + i, **cfg.as_kwargs())

    def _gen() -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        ms_acc: list[float] = []
        for f in range(n_frames):
            t = f / (n_frames - 1)
            eng.animate_scene(t * 4.5)
            sun_az = -0.75 + 0.85 * t
            sun_el = 0.45 + 0.15 * math.sin(math.pi * t)
            eng.update_lighting(
                light_scale=0.8 + 0.5 * math.sin(math.pi * t),
                sun_scale=0.85 + 0.35 * math.cos(math.pi * t),
                sun_dir=[math.sin(sun_az) * math.cos(sun_el), math.sin(sun_el), math.cos(sun_az) * math.cos(sun_el)],
            )
            cam_pos = [-0.6 + 1.35 * t, 1.82 + 0.12 * math.sin(math.tau * t), 4.25 - 2.35 * t]
            look = [-0.15 + 0.35 * math.sin(math.pi * t), 1.22, -1.9]
            hdr, st = eng.render_frame(cam_pos, look, fov_deg=fov, seed=6000 + f, **cfg.as_kwargs())
            ms_acc.append(float(st["total_ms"]))
            fps = 1000.0 / max(float(st["total_ms"]), 0.1)
            frames.append(draw_hud(
                aces_tonemap(hdr, 1.0),
                "TexturedVilla | FULL 1080p PBR Marble/Brick/Brass Normal Maps + Moving Chandelier",
                f"SplitLobe 1080p {st['total_ms']:.1f}ms ({fps:.1f} FPS)",
            ))
        print(f"  [04_textured_villa_1080p] mean={np.mean(ms_acc):.2f}ms ({1000.0/np.mean(ms_acc):.1f} FPS)")
        return frames

    return encode_mp4_and_gif("04_textured_villa_1080p_pbr_flythrough", w, h, 24, 640, 15, _gen)


def save_contact_sheet(reels: list[tuple[str, list[np.ndarray]]]) -> Path:
    tw, th = 420, 236
    cols = 4
    rows = len(reels)
    sheet = Image.new("RGB", (tw * cols, th * rows + 30 * rows), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    for ri, (title, frs) in enumerate(reels):
        y0 = ri * (th + 30)
        draw.rectangle([0, y0, tw * cols, y0 + 30], fill=(24, 28, 36))
        draw.text((12, y0 + 7), title, fill=(145, 230, 255), font=FONT_SM)
        picks = [int((len(frs) - 1) * k / (cols - 1)) for k in range(cols)]
        for ci, idx in enumerate(picks):
            im = Image.fromarray(frs[idx]).resize((tw, th), Image.Resampling.LANCZOS)
            sheet.paste(im, (ci * tw, y0 + 30))
    out = OUT_DIR / "aaa_gameplay_contact_sheet.png"
    sheet.save(out)
    return out


def main() -> None:
    print("=== Rendering AAA PBR / 1M-Tri / Skinned LBS / 1080p Gameplay Videos & GIFs ===")
    eng = nlo_rs.RustAaaGiEngine(0)
    _, _, f1 = render_colonnade_1m_split(eng)
    _, _, f2 = render_skinned_arena_lbs(eng)
    _, _, f3 = render_cyberhall_zero_vs_split(eng)
    _, _, f4 = render_textured_villa_1080p(eng)
    sheet = save_contact_sheet([
        ("Reel 1: InstancedColonnade1M (1,012,680 eff tris, 1,536 emits) — PureMC 1-spp vs SplitLobe WMMA", f1),
        ("Reel 2: SkinnedArena (2-Bone LBS Hero + BLAS Refit + Dynamic Motion Vectors + Sweeping Spotlights)", f2),
        ("Reel 3: CyberHallPBR (Normal-Mapped Metal + Wet Obsidian Puddles) — ZeroInd vs SplitLobe", f3),
        ("Reel 4: TexturedVilla FULL 1920x1080 (PBR Marble/Brick/Brass Normal Maps + Dynamic Sun & Chandelier)", f4),
    ])
    print(f"Saved AAA gameplay reels & storyboard contact sheet -> {sheet}")


if __name__ == "__main__":
    main()
