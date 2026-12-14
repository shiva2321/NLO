"""Frozen test evaluation on TEST_SEEDS_MC = 8000..8024 (n=25) for exp_012_mc_nrc."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta
from nlo.mc import (
    TEST_SEEDS_MC,
    TRAIN_SEEDS_MC,
    VAL_SEEDS_MC,
    McCameraConfig,
    generate_mc_scene,
    hdr_to_srgb_uint8,
    preset_mc_scene,
)


def compute_metrics(pred_hdr: np.ndarray, ref_hdr: np.ndarray) -> dict[str, float]:
    diff = pred_hdr.astype(np.float64) - ref_hdr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    rmse = float(np.sqrt(mse))
    p_u8 = hdr_to_srgb_uint8(pred_hdr).astype(np.float64) / 255.0
    r_u8 = hdr_to_srgb_uint8(ref_hdr).astype(np.float64) / 255.0
    s_mse = float(np.mean((p_u8 - r_u8) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(s_mse, 1e-12)))

    k = 8
    h, w, _ = p_u8.shape
    h_c, w_c = (h // k) * k, (w // k) * k
    px = p_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    rx = r_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    c1, c2 = 0.01**2, 0.03**2
    vp = np.var(p_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3), axis=(1, 3))
    vr = np.var(r_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3), axis=(1, 3))
    cov = (
        (p_u8[:h_c, :w_c] - np.repeat(np.repeat(px, k, axis=0), k, axis=1))
        * (r_u8[:h_c, :w_c] - np.repeat(np.repeat(rx, k, axis=0), k, axis=1))
    ).reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    ssim_map = ((2.0 * px * rx + c1) * (2.0 * cov + c2)) / ((px**2 + rx**2 + c1) * (vp + vr + c2))
    return {"mse": mse, "rmse": rmse, "psnr": psnr, "ssim": float(np.mean(ssim_map))}


def summarize(vals: list[float]) -> dict[str, object]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci = float(1.96 * sd / np.sqrt(max(n, 1)))
    return {
        "mean": float(arr.mean()),
        "sd": sd,
        "ci95": ci,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n": int(n),
        "per_seed": [float(x) for x in arr],
    }


def summarize_method(records: list[dict[str, float]]) -> dict[str, object]:
    return {
        "mse": summarize([r["mse"] for r in records]),
        "rmse": summarize([r["rmse"] for r in records]),
        "psnr": summarize([r["psnr"] for r in records]),
        "ssim": summarize([r["ssim"] for r in records]),
        "ms": summarize([r["ms"] for r in records]),
    }


def calibrate_equal_time_spp(
    solver: nlo_rs.RustMcNrcSolver3D,
    cam: McCameraConfig,
    width: int,
    height: int,
    target_ms: float,
    seed_offset: int,
) -> tuple[int, np.ndarray, float]:
    best_spp = 1
    best_hdr, best_ms = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, width, height, 1, 12, seed_offset)
    if best_ms >= target_ms:
        return best_spp, best_hdr, best_ms
    guess = max(1, min(128, int(round(target_ms / max(0.1, best_ms)))))
    for cand in sorted({max(1, guess - 1), guess, min(128, guess + 1)}):
        hdr, ms = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, width, height, cand, 12, seed_offset + cand)
        if abs(ms - target_ms) < abs(best_ms - target_ms):
            best_spp, best_hdr, best_ms = cand, hdr, ms
    return best_spp, best_hdr, best_ms


def build_showcase_strip(solver: nlo_rs.RustMcNrcSolver3D, out_png: Path) -> None:
    sc = preset_mc_scene("Cornell Continuous + Fog")
    cam_fin = McCameraConfig(pos=(0.12, 0.01, -0.92), look_at=(0.0, -0.02, 0.25))
    solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)

    ref_hdr, _ = solver.render_pure_mc(cam_fin.pos, cam_fin.look_at, cam_fin.up, cam_fin.fov_deg, 512, 512, 1024, 12, 9999)
    p1_hdr, p1_ms = solver.render_pure_mc(cam_fin.pos, cam_fin.look_at, cam_fin.up, cam_fin.fov_deg, 512, 512, 1, 12, 777)

    # Stream 12-frame equal-time ~7.4 ms/f
    solver.reset(101, -4.0)
    frame_ms = 0.0
    for f in range(12):
        frac = f / 11.0
        cf = McCameraConfig(pos=(0.12 * frac, 0.01 * frac, -0.94 + 0.02 * frac), look_at=(0.0, -0.02, 0.25))
        tm = solver.step_online_n(4, cf.pos, cf.look_at, cf.up, cf.fov_deg, 1.0, 2048, 0.012, 0.0048, 1e-4, 0.92, 7000 + f * 17, False, True, True)
        onl_hdr, rm = solver.render_with_nrc(cf.pos, cf.look_at, cf.up, cf.fov_deg, 512, 512, 4, 0, 300 + f, False, True)
        frame_ms = tm + rm

    eq_spp, eq_hdr, eq_ms = calibrate_equal_time_spp(solver, cam_fin, 512, 512, frame_ms, 8800)
    m_p1 = compute_metrics(p1_hdr, ref_hdr)
    m_eq = compute_metrics(eq_hdr, ref_hdr)
    m_on = compute_metrics(onl_hdr, ref_hdr)

    tiles = [
        hdr_to_srgb_uint8(p1_hdr, 1.1),
        hdr_to_srgb_uint8(eq_hdr, 1.1),
        hdr_to_srgb_uint8(onl_hdr, 1.1),
        hdr_to_srgb_uint8(ref_hdr, 1.1),
    ]
    labels = [
        f"Pure MC 1spp ({p1_ms:.1f}ms) | MSE={m_p1['mse']:.4f}",
        f"Equal-Time MC {eq_spp}spp ({eq_ms:.1f}ms) | MSE={m_eq['mse']:.4f}",
        f"Online NRC {frame_ms:.1f}ms/f | MSE={m_on['mse']:.4f}",
        "Reference 1024spp Unbiased MC",
    ]
    canvas = Image.fromarray(np.concatenate(tiles, axis=1))
    draw = ImageDraw.Draw(canvas)
    for idx, lbl in enumerate(labels):
        x0 = idx * 512 + 10
        draw.rectangle([x0 - 4, 6, x0 + 360, 26], fill=(12, 14, 18))
        draw.text((x0, 9), lbl, fill=(245, 248, 250))
    canvas.save(out_png)


def main() -> None:
    tlog = json.loads((REPO_ROOT / "results" / "exp_012_mc_nrc" / "tuning_log.json").read_text(encoding="utf-8"))
    sel_cold = tlog["selected_cold"]
    sel_stream = tlog["selected_stream"]

    solver = nlo_rs.RustMcNrcSolver3D(2048, 512, 512, 42, 0)
    cam = McCameraConfig()
    cam_fin = McCameraConfig(pos=(0.14, 0.02, -0.92), look_at=(0.0, -0.02, 0.25))
    test_seeds = list(TEST_SEEDS_MC)

    # Static wrong-scene cache trained strictly on TRAIN_SEEDS_MC[0] (never seen test scenes)
    sc_train0 = generate_mc_scene(TRAIN_SEEDS_MC[0])
    solver.set_scene(sc_train0.walls, sc_train0.boxes, sc_train0.spheres, sc_train0.lights, sc_train0.medium)
    solver.reset(77, -4.0)
    solver.step_online_n(48, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, 0.015, 0.004, 1e-4, 0.94, 9000, False, True, True)
    # Also prepare a static-wrong-scene cache for indirect-b0 mode? Wait: run fresh wrong-scene right before static control eval!

    # Warmup
    sc0 = generate_mc_scene(test_seeds[0])
    solver.set_scene(sc0.walls, sc0.boxes, sc0.spheres, sc0.lights, sc0.medium)
    solver.step_online_n(4, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, 0.015, 0.004, 1e-4, 0.94, 1, False, True, True)

    # 1. Cold-Start 256x256 (selected_cold)
    cold256 = {k: [] for k in ("online_nrc", "mc_equal_time", "ctrl_untrained", "ctrl_blind_zero", "ctrl_static_wrong", "ablation_no_bootstrap")}
    for sd in test_seeds:
        sc = generate_mc_scene(sd)
        solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
        ref, _ = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, 1024, 12, 20000 + sd)

        # Online NRC
        solver.reset(101 + sd, -4.0)
        tr_ms = solver.step_online_n(
            sel_cold["n_steps"], cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0,
            2048, sel_cold["lr_start"], sel_cold["lr_end"], 1e-4, 0.94, 5000 + sd * 37,
            False, True, sel_cold["cache_ind"],
        )
        p_onl, ren_ms = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, sel_cold["spp"], sel_cold["short_b"], 2000 + sd, False, sel_cold["cache_ind"])
        tot_ms = tr_ms + ren_ms
        cold256["online_nrc"].append({**compute_metrics(p_onl, ref), "ms": tot_ms})

        # Equal-time MC
        _, eq_hdr, eq_ms = calibrate_equal_time_spp(solver, cam, 256, 256, tot_ms, 30000 + sd)
        cold256["mc_equal_time"].append({**compute_metrics(eq_hdr, ref), "ms": eq_ms})

        # Control: Untrained
        solver.reset(101 + sd, -4.0)
        p_unt, ms_u = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, sel_cold["spp"], sel_cold["short_b"], 2000 + sd, False, sel_cold["cache_ind"])
        cold256["ctrl_untrained"].append({**compute_metrics(p_unt, ref), "ms": ms_u})

        # Control: Blind zero
        solver.reset(101 + sd, -4.0)
        tr_b = solver.step_online_n(
            sel_cold["n_steps"], cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0,
            2048, sel_cold["lr_start"], sel_cold["lr_end"], 1e-4, 0.94, 5000 + sd * 37,
            True, True, sel_cold["cache_ind"],
        )
        p_bld, rm_b = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, sel_cold["spp"], sel_cold["short_b"], 2000 + sd, True, sel_cold["cache_ind"])
        cold256["ctrl_blind_zero"].append({**compute_metrics(p_bld, ref), "ms": tr_b + rm_b})

        # Control: Static wrong scene
        solver.set_scene(sc_train0.walls, sc_train0.boxes, sc_train0.spheres, sc_train0.lights, sc_train0.medium)
        solver.reset(101 + sd, -4.0)
        solver.step_online_n(
            sel_cold["n_steps"], cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0,
            2048, sel_cold["lr_start"], sel_cold["lr_end"], 1e-4, 0.94, 5000 + sd * 37,
            False, True, sel_cold["cache_ind"],
        )
        solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
        p_stc, rm_s = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, sel_cold["spp"], sel_cold["short_b"], 2000 + sd, False, sel_cold["cache_ind"])
        cold256["ctrl_static_wrong"].append({**compute_metrics(p_stc, ref), "ms": rm_s})

        # Ablation: no tail bootstrap
        solver.reset(101 + sd, -4.0)
        tr_nb = solver.step_online_n(
            sel_cold["n_steps"], cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0,
            2048, sel_cold["lr_start"], sel_cold["lr_end"], 1e-4, 0.94, 5000 + sd * 37,
            False, False, sel_cold["cache_ind"],
        )
        p_nb, rm_nb = solver.render_with_nrc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, sel_cold["spp"], sel_cold["short_b"], 2000 + sd, False, sel_cold["cache_ind"])
        cold256["ablation_no_bootstrap"].append({**compute_metrics(p_nb, ref), "ms": tr_nb + rm_nb})

    # 2. Interactive Streaming 512x512 (selected_stream, 12-frame orbit, n=25)
    stream512 = {k: [] for k in ("online_nrc", "mc_equal_time", "ctrl_untrained", "ctrl_blind_zero", "ctrl_static_wrong", "ablation_no_bootstrap")}
    for sd in test_seeds:
        sc = generate_mc_scene(sd)
        solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
        ref512, _ = solver.render_pure_mc(cam_fin.pos, cam_fin.look_at, cam_fin.up, cam_fin.fov_deg, 512, 512, 512, 12, 40000 + sd)

        # Online NRC streaming
        solver.reset(101 + sd, -4.0)
        f_ms = 0.0
        for f in range(12):
            frac = f / 11.0
            cf = McCameraConfig(pos=(0.14 * frac, 0.02 * frac, -0.94 + 0.02 * frac), look_at=(0.0, -0.02, 0.25))
            tm = solver.step_online_n(
                sel_stream["steps_per_frame"], cf.pos, cf.look_at, cf.up, cf.fov_deg, 1.0,
                2048, sel_stream["lr"], sel_stream["lr"] * 0.4, 1e-4, 0.92, 7000 + sd * 97 + f * 17,
                False, True, sel_stream["cache_ind"],
            )
            p_onl, rm = solver.render_with_nrc(cf.pos, cf.look_at, cf.up, cf.fov_deg, 512, 512, sel_stream["spp"], sel_stream["short_b"], 3000 + sd + f, False, sel_stream["cache_ind"])
            f_ms = tm + rm
        stream512["online_nrc"].append({**compute_metrics(p_onl, ref512), "ms": f_ms})

        # Equal-time MC per frame
        _, eq_hdr, eq_ms = calibrate_equal_time_spp(solver, cam_fin, 512, 512, f_ms, 50000 + sd)
        stream512["mc_equal_time"].append({**compute_metrics(eq_hdr, ref512), "ms": eq_ms})

        # Control: Untrained
        solver.reset(101 + sd, -4.0)
        p_unt, ms_u = solver.render_with_nrc(cam_fin.pos, cam_fin.look_at, cam_fin.up, cam_fin.fov_deg, 512, 512, sel_stream["spp"], sel_stream["short_b"], 3011 + sd, False, sel_stream["cache_ind"])
        stream512["ctrl_untrained"].append({**compute_metrics(p_unt, ref512), "ms": ms_u})

        # Control: Blind zero
        solver.reset(101 + sd, -4.0)
        fb_ms = 0.0
        for f in range(12):
            frac = f / 11.0
            cf = McCameraConfig(pos=(0.14 * frac, 0.02 * frac, -0.94 + 0.02 * frac), look_at=(0.0, -0.02, 0.25))
            tm = solver.step_online_n(
                sel_stream["steps_per_frame"], cf.pos, cf.look_at, cf.up, cf.fov_deg, 1.0,
                2048, sel_stream["lr"], sel_stream["lr"] * 0.4, 1e-4, 0.92, 7000 + sd * 97 + f * 17,
                True, True, sel_stream["cache_ind"],
            )
            p_bld, rm = solver.render_with_nrc(cf.pos, cf.look_at, cf.up, cf.fov_deg, 512, 512, sel_stream["spp"], sel_stream["short_b"], 3000 + sd + f, True, sel_stream["cache_ind"])
            fb_ms = tm + rm
        stream512["ctrl_blind_zero"].append({**compute_metrics(p_bld, ref512), "ms": fb_ms})

        # Control: Static wrong scene
        solver.set_scene(sc_train0.walls, sc_train0.boxes, sc_train0.spheres, sc_train0.lights, sc_train0.medium)
        solver.reset(101 + sd, -4.0)
        solver.step_online_n(48, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, sel_stream["lr"], sel_stream["lr"] * 0.4, 1e-4, 0.92, 7000 + sd * 97, False, True, sel_stream["cache_ind"])
        solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
        p_stc, ms_s = solver.render_with_nrc(cam_fin.pos, cam_fin.look_at, cam_fin.up, cam_fin.fov_deg, 512, 512, sel_stream["spp"], sel_stream["short_b"], 3011 + sd, False, sel_stream["cache_ind"])
        stream512["ctrl_static_wrong"].append({**compute_metrics(p_stc, ref512), "ms": ms_s})

        # Ablation: no tail bootstrap
        solver.reset(101 + sd, -4.0)
        fnb_ms = 0.0
        for f in range(12):
            frac = f / 11.0
            cf = McCameraConfig(pos=(0.14 * frac, 0.02 * frac, -0.94 + 0.02 * frac), look_at=(0.0, -0.02, 0.25))
            tm = solver.step_online_n(
                sel_stream["steps_per_frame"], cf.pos, cf.look_at, cf.up, cf.fov_deg, 1.0,
                2048, sel_stream["lr"], sel_stream["lr"] * 0.4, 1e-4, 0.92, 7000 + sd * 97 + f * 17,
                False, False, sel_stream["cache_ind"],
            )
            p_nb, rm = solver.render_with_nrc(cf.pos, cf.look_at, cf.up, cf.fov_deg, 512, 512, sel_stream["spp"], sel_stream["short_b"], 3000 + sd + f, False, sel_stream["cache_ind"])
            fnb_ms = tm + rm
        stream512["ablation_no_bootstrap"].append({**compute_metrics(p_nb, ref512), "ms": fnb_ms})

    out_dir = REPO_ROOT / "results" / "exp_012_mc_nrc"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_showcase_strip(solver, out_dir / "mc_vs_nrc_showcase.png")

    sum_cold = {k: summarize_method(v) for k, v in cold256.items()}
    sum_stream = {k: summarize_method(v) for k, v in stream512.items()}

    for label, sdict in [("cold_256", sum_cold), ("stream_512", sum_stream)]:
        print(f"\n=== {label} (n={len(test_seeds)}) ===")
        for mk, mv in sdict.items():
            print(
                f"  {mk:22s}: mse={mv['mse']['mean']:.5f}+/-{mv['mse']['ci95']:.5f} | psnr={mv['psnr']['mean']:.2f}+/-{mv['psnr']['ci95']:.2f}dB | ssim={mv['ssim']['mean']:.4f} | ms={mv['ms']['mean']:.2f}"
            )

    payload = {
        "selected_cold": sel_cold,
        "selected_stream": sel_stream,
        "cold_256": sum_cold,
        "stream_512": sum_stream,
        "_meta": build_meta(
            exp_id="exp_012_mc_nrc",
            seeds=test_seeds,
            config={"selected_cold": sel_cold, "selected_stream": sel_stream},
            command="python scripts/run_exp012_mc.py",
            tuning_seeds=list(VAL_SEEDS_MC),
            repo_root=REPO_ROOT,
        ),
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved {out_dir / 'results.json'} and {out_dir / 'mc_vs_nrc_showcase.png'}")


if __name__ == "__main__":
    main()
