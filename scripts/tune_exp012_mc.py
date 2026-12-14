"""Validation tuning on VAL_SEEDS_MC = 7500..7524 for exp_012_mc_nrc (disjoint from TEST_SEEDS_MC)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / ".integrity"))

import nlo_rs
from results_meta import build_meta
from nlo.mc import (
    VAL_SEEDS_MC,
    McCameraConfig,
    generate_mc_scene,
    hdr_to_srgb_uint8,
)


def compute_metrics(pred_hdr: np.ndarray, ref_hdr: np.ndarray) -> dict[str, float]:
    diff = pred_hdr.astype(np.float64) - ref_hdr.astype(np.float64)
    mse = float(np.mean(diff * diff))
    rmse = float(np.sqrt(mse))
    p_u8 = hdr_to_srgb_uint8(pred_hdr).astype(np.float64) / 255.0
    r_u8 = hdr_to_srgb_uint8(ref_hdr).astype(np.float64) / 255.0
    s_mse = float(np.mean((p_u8 - r_u8) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(s_mse, 1e-12)))

    # Box-filtered 8x8 SSIM on sRGB [0, 1]
    k = 8
    h, w, _ = p_u8.shape
    h_c, w_c = (h // k) * k, (w // k) * k
    px = p_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    rx = r_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    c1, c2 = 0.01**2, 0.03**2
    mu_p = p_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    mu_r = rx
    vp = np.var(p_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3), axis=(1, 3))
    vr = np.var(r_u8[:h_c, :w_c].reshape(h_c // k, k, w_c // k, k, 3), axis=(1, 3))
    cov = (
        (p_u8[:h_c, :w_c] - np.repeat(np.repeat(mu_p, k, axis=0), k, axis=1))
        * (r_u8[:h_c, :w_c] - np.repeat(np.repeat(mu_r, k, axis=0), k, axis=1))
    ).reshape(h_c // k, k, w_c // k, k, 3).mean(axis=(1, 3))
    ssim_map = ((2.0 * px * rx + c1) * (2.0 * cov + c2)) / ((px**2 + rx**2 + c1) * (vp + vr + c2))
    ssim = float(np.mean(ssim_map))
    return {"mse": mse, "rmse": rmse, "psnr": psnr, "ssim": ssim}


def calibrate_equal_time_spp(
    solver: nlo_rs.RustMcNrcSolver3D,
    cam: McCameraConfig,
    width: int,
    height: int,
    target_ms: float,
) -> tuple[int, np.ndarray, float]:
    best_spp = 1
    best_hdr, best_ms = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, width, height, 1, 12, 901)
    if best_ms >= target_ms:
        return best_spp, best_hdr, best_ms
    est_per_spp = max(0.1, best_ms)
    guess = max(1, min(128, int(round(target_ms / est_per_spp))))
    for cand in sorted({max(1, guess - 1), guess, min(128, guess + 1)}):
        hdr, ms = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, width, height, cand, 12, 900 + cand)
        if abs(ms - target_ms) < abs(best_ms - target_ms) or (best_ms < target_ms * 0.85 and ms <= target_ms * 1.15):
            best_spp, best_hdr, best_ms = cand, hdr, ms
    return best_spp, best_hdr, best_ms


def main() -> None:
    solver = nlo_rs.RustMcNrcSolver3D(2048, 512, 512, 42, 0)
    cam = McCameraConfig()
    val_seeds = list(VAL_SEEDS_MC)

    candidates_cold = [
        {"name": "ind_b0_s12_r2_lr015", "n_steps": 12, "spp": 2, "short_b": 0, "cache_ind": True,  "lr_start": 0.015, "lr_end": 0.004},
        {"name": "ind_b0_s16_r4_lr015", "n_steps": 16, "spp": 4, "short_b": 0, "cache_ind": True,  "lr_start": 0.015, "lr_end": 0.004},
        {"name": "ind_b0_s24_r4_lr012", "n_steps": 24, "spp": 4, "short_b": 0, "cache_ind": True,  "lr_start": 0.012, "lr_end": 0.003},
        {"name": "scat_b1_s16_r4_lr015", "n_steps": 16, "spp": 4, "short_b": 1, "cache_ind": False, "lr_start": 0.015, "lr_end": 0.004},
    ]

    # Pre-render 512 spp validation references at 256x256 (cold) and 512x512 (stream final pose)
    refs_256 = []
    for sd in val_seeds:
        sc = generate_mc_scene(sd)
        solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
        r_hdr, _ = solver.render_pure_mc(cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256, 512, 12, 10000 + sd)
        refs_256.append((sd, sc, r_hdr))

    # Warmup
    sc0 = refs_256[0][1]
    solver.set_scene(sc0.walls, sc0.boxes, sc0.spheres, sc0.lights, sc0.medium)
    solver.step_online_n(4, cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0, 2048, 0.015, 0.004, 1e-4, 0.94, 1, False, True, True)

    log_cold = []
    best_cold = None
    best_cold_ratio = 1e9

    for cfg in candidates_cold:
        nrc_mses, mc_mses, nrc_ms_list, mc_ms_list, nrc_psnrs, mc_psnrs = [], [], [], [], [], []
        for sd, sc, r_hdr in refs_256:
            solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
            solver.reset(101 + sd, -4.0)
            tr_ms = solver.step_online_n(
                cfg["n_steps"], cam.pos, cam.look_at, cam.up, cam.fov_deg, 1.0,
                2048, cfg["lr_start"], cfg["lr_end"], 1e-4, 0.94, 5000 + sd * 37,
                False, True, cfg["cache_ind"],
            )
            p_hdr, ren_ms = solver.render_with_nrc(
                cam.pos, cam.look_at, cam.up, cam.fov_deg, 256, 256,
                cfg["spp"], cfg["short_b"], 2000 + sd, False, cfg["cache_ind"],
            )
            tot_ms = tr_ms + ren_ms
            _, eq_hdr, eq_ms = calibrate_equal_time_spp(solver, cam, 256, 256, tot_ms)
            mn = compute_metrics(p_hdr, r_hdr)
            mm = compute_metrics(eq_hdr, r_hdr)
            nrc_mses.append(mn["mse"])
            mc_mses.append(mm["mse"])
            nrc_psnrs.append(mn["psnr"])
            mc_psnrs.append(mm["psnr"])
            nrc_ms_list.append(tot_ms)
            mc_ms_list.append(eq_ms)

        m_nrc = float(np.mean(nrc_mses))
        m_mc = float(np.mean(mc_mses))
        ratio = m_nrc / max(m_mc, 1e-12)
        entry = {
            **cfg,
            "val_nrc_mse": m_nrc,
            "val_mc_eq_mse": m_mc,
            "mse_ratio_nrc_over_mc": ratio,
            "val_nrc_psnr": float(np.mean(nrc_psnrs)),
            "val_mc_eq_psnr": float(np.mean(mc_psnrs)),
            "val_nrc_ms": float(np.mean(nrc_ms_list)),
            "val_mc_eq_ms": float(np.mean(mc_ms_list)),
        }
        log_cold.append(entry)
        print(
            f"[val cold256] {cfg['name']:22s} | nrc={m_nrc:.5f} ({entry['val_nrc_ms']:.1f}ms) vs eq_mc={m_mc:.5f} ({entry['val_mc_eq_ms']:.1f}ms) | r={ratio:.3f} | psnr={entry['val_nrc_psnr']:.2f}/{entry['val_mc_eq_psnr']:.2f}"
        )
        if ratio < best_cold_ratio:
            best_cold_ratio = ratio
            best_cold = entry

    # Streaming 512x512 (12-frame moving camera orbit, equal frame budget) on 5 val seeds (fast tune)
    stream_cands = [
        {"name": "str_b0_s4_r2",  "steps_per_frame": 4, "spp": 2, "short_b": 0, "cache_ind": True,  "lr": 0.012},
        {"name": "str_b0_s4_r4",  "steps_per_frame": 4, "spp": 4, "short_b": 0, "cache_ind": True,  "lr": 0.012},
        {"name": "str_b1_s4_r2",  "steps_per_frame": 4, "spp": 2, "short_b": 1, "cache_ind": False, "lr": 0.012},
    ]
    cam_fin = McCameraConfig(pos=(0.14, 0.02, -0.92), look_at=(0.0, -0.02, 0.25))
    refs_512 = []
    for sd in val_seeds[:8]:
        sc = generate_mc_scene(sd)
        solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
        r512, _ = solver.render_pure_mc(cam_fin.pos, cam_fin.look_at, cam_fin.up, cam_fin.fov_deg, 512, 512, 256, 12, 15000 + sd)
        refs_512.append((sd, sc, r512))

    log_stream = []
    best_stream = None
    best_str_ratio = 1e9
    for cfg in stream_cands:
        nrc_mses, mc_mses, nrc_ms_list, mc_ms_list = [], [], [], []
        for sd, sc, r512 in refs_512:
            solver.set_scene(sc.walls, sc.boxes, sc.spheres, sc.lights, sc.medium)
            solver.reset(101 + sd, -4.0)
            frame_ms = 0.0
            for f in range(12):
                frac = f / 11.0
                cf = McCameraConfig(pos=(0.14 * frac, 0.02 * frac, -0.94 + 0.02 * frac), look_at=(0.0, -0.02, 0.25))
                tm = solver.step_online_n(
                    cfg["steps_per_frame"], cf.pos, cf.look_at, cf.up, cf.fov_deg, 1.0,
                    2048, cfg["lr"], cfg["lr"] * 0.4, 1e-4, 0.92, 7000 + sd * 97 + f * 17,
                    False, True, cfg["cache_ind"],
                )
                p_hdr, rm = solver.render_with_nrc(
                    cf.pos, cf.look_at, cf.up, cf.fov_deg, 512, 512,
                    cfg["spp"], cfg["short_b"], 3000 + sd + f, False, cfg["cache_ind"],
                )
                frame_ms = tm + rm
            _, eq_hdr, eq_ms = calibrate_equal_time_spp(solver, cam_fin, 512, 512, frame_ms)
            nrc_mses.append(compute_metrics(p_hdr, r512)["mse"])
            mc_mses.append(compute_metrics(eq_hdr, r512)["mse"])
            nrc_ms_list.append(frame_ms)
            mc_ms_list.append(eq_ms)

        m_n = float(np.mean(nrc_mses))
        m_m = float(np.mean(mc_mses))
        rat = m_n / max(m_m, 1e-12)
        ent = {
            **cfg,
            "val_nrc_mse": m_n,
            "val_mc_eq_mse": m_m,
            "mse_ratio": rat,
            "val_frame_ms": float(np.mean(nrc_ms_list)),
            "val_mc_ms": float(np.mean(mc_ms_list)),
        }
        log_stream.append(ent)
        print(
            f"[val stream512] {cfg['name']:18s} | nrc={m_n:.5f} ({ent['val_frame_ms']:.1f}ms/f) vs eq_mc={m_m:.5f} ({ent['val_mc_ms']:.1f}ms/f) | r={rat:.3f}"
        )
        if rat < best_str_ratio:
            best_str_ratio = rat
            best_stream = ent

    out_dir = REPO_ROOT / "results" / "exp_012_mc_nrc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "candidates_cold_256": log_cold,
        "selected_cold": best_cold,
        "candidates_stream_512": log_stream,
        "selected_stream": best_stream,
        "_meta": build_meta(
            exp_id="exp_012_mc_nrc",
            seeds=val_seeds,
            config={"cold_candidates": len(candidates_cold), "stream_candidates": len(stream_cands)},
            command="python scripts/tune_exp012_mc.py",
            repo_root=REPO_ROOT,
        ),
    }
    with open(out_dir / "tuning_log.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_dir / 'tuning_log.json'} | cold={best_cold['name']} | stream={best_stream['name']}")


if __name__ == "__main__":
    main()
