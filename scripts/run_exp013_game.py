"""Frozen test evaluation on TEST_SEEDS_GAME = 9500..9523 (n=24) for exp_013_game_gi."""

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
from nlo.game_gi import (
    GAME_FAMILIES,
    TEST_SEEDS_GAME,
    VAL_SEEDS_GAME,
    GameRenderConfig,
    aces_tonemap,
    build_stress_obj_room,
    camera_sweep_frames,
    hdr_mse,
)


def compute_metrics(pred_hdr: np.ndarray, ref_hdr: np.ndarray) -> dict[str, float]:
    mse = hdr_mse(pred_hdr, ref_hdr)
    rmse = float(np.sqrt(mse))
    p_u8 = aces_tonemap(pred_hdr).astype(np.float64) / 255.0
    r_u8 = aces_tonemap(ref_hdr).astype(np.float64) / 255.0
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
    eng: nlo_rs.RustGameGiEngine,
    cam_pos: list[float],
    cam_look: list[float],
    fov_deg: float,
    width: int,
    height: int,
    target_ms: float,
    seed_offset: int,
) -> tuple[int, np.ndarray, float]:
    best_spp = 1
    best_hdr, best_ms = eng.render_pure_mc(
        cam_pos, cam_look, fov_deg=fov_deg, width=width, height=height, spp=1, max_bounces=10, seed=seed_offset
    )
    if best_ms >= target_ms:
        return best_spp, best_hdr, best_ms
    est_per_spp = max(0.25, best_ms)
    spp = max(1, int(round(target_ms / est_per_spp)))
    for _ in range(5):
        hdr, ms = eng.render_pure_mc(
            cam_pos, cam_look, fov_deg=fov_deg, width=width, height=height, spp=spp, max_bounces=10, seed=seed_offset
        )
        best_spp, best_hdr, best_ms = spp, hdr, ms
        if abs(ms - target_ms) / max(target_ms, 1.0) <= 0.15 or (ms >= target_ms and spp <= 2):
            break
        nxt = max(1, int(round(spp * target_ms / max(ms, 0.25))))
        if nxt == spp:
            break
        spp = nxt
    return best_spp, best_hdr, best_ms


def make_showcase_grid(panels: list[tuple[str, list[tuple[str, np.ndarray]]]], out_path: Path) -> None:
    """Save crisp visual comparison grid (rows = scene families + OBJ; cols = method)."""
    tile_w, tile_h = 400, 225
    pad = 8
    header_h = 26
    n_rows = len(panels)
    n_cols = len(panels[0][1])
    canvas_w = pad + n_cols * (tile_w + pad)
    canvas_h = pad + n_rows * (tile_h + header_h + pad)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    for r_idx, (row_title, cols) in enumerate(panels):
        y0 = pad + r_idx * (tile_h + header_h + pad)
        for c_idx, (col_label, hdr) in enumerate(cols):
            x0 = pad + c_idx * (tile_w + pad)
            label = f"{row_title} | {col_label}" if c_idx == 0 else col_label
            draw.text((x0 + 4, y0 + 5), label, fill=(228, 234, 244))
            img_u8 = aces_tonemap(hdr)
            tile = Image.fromarray(img_u8).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(tile, (x0, y0 + header_h))
    canvas.save(out_path)


def main() -> None:
    out_dir = REPO_ROOT / "results" / "exp_013_game_gi"
    tuning_path = out_dir / "tuning_log.json"
    with open(tuning_path, "r", encoding="utf-8") as f:
        tlog = json.load(f)
    sel = tlog["selected"]

    w, h = 960, 540
    eng = nlo_rs.RustGameGiEngine(max_train_rays=2048, max_width=1280, max_height=720, seed=42)

    method_specs = {
        "ZeroInd": GameRenderConfig(
            gi_mode=0, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False
        ),
        "Hyb1B": GameRenderConfig(
            gi_mode=1, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False
        ),
        "Abl_NoSVGF": GameRenderConfig(
            gi_mode=0, use_svgf=False, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False
        ),
        "Abl_NoReSTIR": GameRenderConfig(
            gi_mode=0, use_restir=False, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False
        ),
        "Abl_CoarseGrid_L2": GameRenderConfig(
            gi_mode=0, max_hash_levels=2, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False
        ),
        "Ctrl_BlindZero": GameRenderConfig(
            gi_mode=0, blind_zero=True, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False
        ),
        "Ctrl_NoNRC": GameRenderConfig(
            gi_mode=0, use_nrc=False, train_steps=0, profile_stages=False
        ),
        "Ctrl_Untrained": GameRenderConfig(
            gi_mode=0, train_steps=0, profile_stages=False
        ),
    }

    records: dict[str, list[dict[str, float]]] = {k: [] for k in list(method_specs.keys()) + ["EqualTime_PureMC", "PureMC_1spp"]}
    per_family: dict[str, dict[str, list[float]]] = {
        fam: {"ZeroInd": [], "Hyb1B": [], "EqualTime_PureMC": [], "Ctrl_BlindZero": [], "Ctrl_NoNRC": []}
        for fam in GAME_FAMILIES
    }
    eq_spps: list[int] = []
    showcase_rows: dict[str, list[tuple[str, np.ndarray]]] = {}

    for idx, sd in enumerate(TEST_SEEDS_GAME):
        fam = GAME_FAMILIES[idx % len(GAME_FAMILIES)]
        tris, emits = eng.set_preset(fam, seed=sd)
        pos, look, fov = eng.default_camera()
        dx = 0.16 if fam == "ArchVilla" else 0.12
        frames = camera_sweep_frames(tuple(pos), tuple(look), fov, n_frames=16, dx=dx, dz=0.08)
        f_pos, f_look, f_fov = frames[-1]

        ref_hdr, _ = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, width=w, height=h, spp=128, max_bounces=10, seed=98000 + sd)
        mc1_hdr, mc1_ms = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, width=w, height=h, spp=1, max_bounces=10, seed=77000 + sd)
        records["PureMC_1spp"].append({**compute_metrics(mc1_hdr, ref_hdr), "ms": mc1_ms})

        # Warm first method once to avoid one-time CUDA allocator jitter in frame timing
        last_imgs = {}
        zero_ms_seq = 12.0
        for mname, mcfg in method_specs.items():
            eng.reset_all(seed=101 + sd, out_bias=-4.0)
            kw = mcfg.as_kwargs()
            hdr = None
            ms_vals = []
            for fi, (fp, fl, ff) in enumerate(frames):
                hdr, st = eng.render_frame(fp, fl, fov_deg=ff, width=w, height=h, seed=5000 + sd * 37 + fi, **kw)
                ms_vals.append(float(st["total_ms"]))
            warm_ms = float(np.mean(ms_vals[4:]))
            met = compute_metrics(hdr, ref_hdr)
            records[mname].append({**met, "ms": warm_ms})
            if mname in per_family[fam]:
                per_family[fam][mname].append(met["mse"])
            if mname == "ZeroInd":
                zero_ms_seq = warm_ms
            if idx < len(GAME_FAMILIES) and mname in ("ZeroInd", "Hyb1B"):
                last_imgs[mname] = (hdr, warm_ms, met)

        spp_eq, eq_hdr, eq_ms = calibrate_equal_time_spp(eng, f_pos, f_look, f_fov, w, h, zero_ms_seq, seed_offset=88000 + sd)
        eq_spps.append(spp_eq)
        eq_met = compute_metrics(eq_hdr, ref_hdr)
        records["EqualTime_PureMC"].append({**eq_met, "ms": eq_ms})
        per_family[fam]["EqualTime_PureMC"].append(eq_met["mse"])

        if idx < len(GAME_FAMILIES):
            zh, zms, zm = last_imgs["ZeroInd"]
            hh, hms, hm = last_imgs["Hyb1B"]
            showcase_rows[fam] = [
                (f"EqMC {spp_eq}spp ({eq_ms:.1f}ms MSE={eq_met['mse']:.4f})", eq_hdr),
                (f"ZeroInd ({zms:.1f}ms MSE={zm['mse']:.4f})", zh),
                (f"Hyb1B ({hms:.1f}ms MSE={hm['mse']:.4f})", hh),
                ("Ref 128spp", ref_hdr),
            ]
        print(
            f"[test {idx+1:2d}/{len(TEST_SEEDS_GAME)} sd={sd} {fam:12s} {tris}t/{emits}e] "
            f"Zero={records['ZeroInd'][-1]['mse']:.5f}({zero_ms_seq:.1f}ms) Hyb1B={records['Hyb1B'][-1]['mse']:.5f} "
            f"Blind={records['Ctrl_BlindZero'][-1]['mse']:.5f} NoNRC={records['Ctrl_NoNRC'][-1]['mse']:.5f} "
            f"EqMC({spp_eq}spp)={eq_met['mse']:.5f}({eq_ms:.1f}ms)"
        )

    # Dynamic lighting adaptation test (ArchVilla n=6: shift emitters +0.4m & scale 1.7x; online vs StaticWrong)
    dyn_seeds = TEST_SEEDS_GAME[:6]
    dyn_online_mses, dyn_stale_mses = [], []
    for sd in dyn_seeds:
        eng.set_preset("ArchVilla", seed=sd)
        pos, look, fov = eng.default_camera()
        frames = camera_sweep_frames(tuple(pos), tuple(look), fov, n_frames=12, dx=0.14, dz=0.06)
        eng.reset_all(seed=101 + sd, out_bias=-4.0)
        kw_z = method_specs["ZeroInd"].as_kwargs()
        for fi, (fp, fl, ff) in enumerate(frames):
            eng.render_frame(fp, fl, fov_deg=ff, width=w, height=h, seed=300 + sd * 19 + fi, **kw_z)

        # Shift lights dynamically + boost emission
        eng.shift_lights(0.40, 0.0, 0.25, light_scale=1.7)
        f_pos, f_look, f_fov = frames[-1]
        dyn_ref, _ = eng.render_pure_mc(f_pos, f_look, fov_deg=f_fov, width=w, height=h, spp=128, max_bounces=10, seed=44000 + sd)

        # Stale control: train_steps=0 under new lighting with ReSTIR disabled/or NRC frozen? Wait: direct ReSTIR updates immediately,
        # stale indirect Hash-NRC still carries old 1x unshifted indirect; test train_steps=0 vs train_steps=4 over 8 frames!
        kw_stale = {**kw_z, "train_steps": 0}
        for fi in range(8):
            h_stale, _ = eng.render_frame(f_pos, f_look, fov_deg=f_fov, width=w, height=h, seed=9100 + fi, **kw_stale)
        dyn_stale_mses.append(hdr_mse(h_stale, dyn_ref))

        for fi in range(8):
            h_dyn, _ = eng.render_frame(f_pos, f_look, fov_deg=f_fov, width=w, height=h, seed=9200 + fi, **kw_z)
        dyn_online_mses.append(hdr_mse(h_dyn, dyn_ref))

    # 720p (1280x720) warmed async & profiled throughput check across families
    hd_bench = {}
    for fam in GAME_FAMILIES:
        eng.set_preset(fam, seed=TEST_SEEDS_GAME[0])
        pos, look, fov = eng.default_camera()
        eng.reset_all(seed=42, out_bias=-4.0)
        kw_async = GameRenderConfig(gi_mode=0, train_steps=sel["train_steps"], train_rays=sel["train_rays"], lr=sel["lr"], ema_decay=sel["ema_decay"], profile_stages=False).as_kwargs()
        kw_prof = {**kw_async, "profile_stages": True}
        kw_hyb720 = {**kw_async, "gi_mode": 1}
        eng.render_frame(pos, look, fov_deg=fov, width=1280, height=720, seed=1, **kw_async)
        async_ms, hyb_ms = [], []
        prof_sums = {"gbuf_ms": 0.0, "restir_ms": 0.0, "nrc_train_ms": 0.0, "nrc_eval_ms": 0.0, "svgf_ms": 0.0, "total_ms": 0.0}
        for j in range(12):
            _, st = eng.render_frame(pos, look, fov_deg=fov, width=1280, height=720, seed=10 + j, **kw_async)
            async_ms.append(float(st["total_ms"]))
        for j in range(8):
            _, st = eng.render_frame(pos, look, fov_deg=fov, width=1280, height=720, seed=30 + j, **kw_prof)
            for k in prof_sums:
                prof_sums[k] += float(st[k]) / 8.0
        for j in range(8):
            _, st = eng.render_frame(pos, look, fov_deg=fov, width=1280, height=720, seed=50 + j, **kw_hyb720)
            hyb_ms.append(float(st["total_ms"]))
        hd_bench[fam] = {
            "zero_async_ms": float(np.mean(async_ms)),
            "zero_async_fps": 1000.0 / max(float(np.mean(async_ms)), 0.1),
            "hyb1b_async_ms": float(np.mean(hyb_ms)),
            "profiled": prof_sums,
        }

    # Wavefront .obj stress test (>2,000 tris)
    obj_txt, mtl_txt = build_stress_obj_room(subdiv=16)
    obj_tris, obj_emits = eng.load_obj_str(obj_txt, mtl_txt)
    o_cam = ([0.0, 1.5, -2.5], [0.0, 1.25, 1.0], 65.0)
    obj_ref, _ = eng.render_pure_mc(o_cam[0], o_cam[1], fov_deg=o_cam[2], width=w, height=h, spp=128, max_bounces=10, seed=71000)
    eng.reset_all(seed=777, out_bias=-4.0)
    for fi in range(16):
        obj_zero, obj_st_z = eng.render_frame(o_cam[0], o_cam[1], fov_deg=o_cam[2], width=w, height=h, seed=72000 + fi, **method_specs["ZeroInd"].as_kwargs())
    eng.reset_all(seed=777, out_bias=-4.0)
    for fi in range(16):
        obj_hyb, obj_st_h = eng.render_frame(o_cam[0], o_cam[1], fov_deg=o_cam[2], width=w, height=h, seed=72000 + fi, **method_specs["Hyb1B"].as_kwargs())
    obj_eq_spp, obj_eq_hdr, obj_eq_ms = calibrate_equal_time_spp(eng, o_cam[0], o_cam[1], o_cam[2], w, h, float(obj_st_z["total_ms"]), 73000)
    obj_res = {
        "tris": obj_tris,
        "emissives": obj_emits,
        "zero_ind": {**compute_metrics(obj_zero, obj_ref), "ms": float(obj_st_z["total_ms"])},
        "hyb1b": {**compute_metrics(obj_hyb, obj_ref), "ms": float(obj_st_h["total_ms"])},
        "eq_mc": {**compute_metrics(obj_eq_hdr, obj_ref), "ms": float(obj_eq_ms), "spp": obj_eq_spp},
    }

    panels = [(fam, showcase_rows[fam]) for fam in GAME_FAMILIES] + [(
        f"OBJ ({obj_tris}t)",
        [
            (f"EqMC {obj_eq_spp}spp ({obj_eq_ms:.1f}ms MSE={obj_res['eq_mc']['mse']:.4f})", obj_eq_hdr),
            (f"ZeroInd ({obj_st_z['total_ms']:.1f}ms MSE={obj_res['zero_ind']['mse']:.4f})", obj_zero),
            (f"Hyb1B ({obj_st_h['total_ms']:.1f}ms MSE={obj_res['hyb1b']['mse']:.4f})", obj_hyb),
            ("Ref 128spp", obj_ref),
        ],
    )]
    showcase_path = out_dir / "game_gi_showcase.png"
    make_showcase_grid(panels, showcase_path)

    summary = {k: summarize_method(v) for k, v in records.items()}
    fam_summary = {
        fam: {m: summarize(vals) for m, vals in d.items()} for fam, d in per_family.items()
    }
    payload = {
        "resolution": f"{w}x{h}",
        "selected_tuning": sel,
        "methods": summary,
        "per_family_mse": fam_summary,
        "equal_time_spps": eq_spps,
        "dynamic_light_shift": {
            "n_scenes": len(dyn_seeds),
            "online_adapted_mse": summarize(dyn_online_mses),
            "ctrl_static_wrong_mse": summarize(dyn_stale_mses),
        },
        "throughput_720p": hd_bench,
        "obj_stress_test": obj_res,
        "showcase_png": str(showcase_path),
        "_meta": build_meta(
            exp_id="exp_013_game_gi",
            seeds=list(TEST_SEEDS_GAME),
            tuning_seeds=list(VAL_SEEDS_GAME),
            config={"resolution": f"{w}x{h}", **sel},
            command="python scripts/run_exp013_game.py",
            repo_root=REPO_ROOT,
        ),
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== exp_013_game_gi Summary (960x540, n=24) ===")
    for name, s in summary.items():
        print(
            f"{name:18s} | MSE={s['mse']['mean']:.5f}±{s['mse']['ci95']:.5f} | "
            f"SSIM={s['ssim']['mean']:.4f} | PSNR={s['psnr']['mean']:.2f}dB | {s['ms']['mean']:.2f}ms/f"
        )
    print("\n=== 720p (1280x720) Warmed Throughput ===")
    for fam, d in hd_bench.items():
        print(f"  {fam:14s}: ZeroInd={d['zero_async_ms']:.2f}ms ({d['zero_async_fps']:.1f} FPS) | Hyb1B={d['hyb1b_async_ms']:.2f}ms")
    print(f"\nDynamic Emitter Shift (n={len(dyn_seeds)}): Online={payload['dynamic_light_shift']['online_adapted_mse']['mean']:.5f} vs StaticWrong={payload['dynamic_light_shift']['ctrl_static_wrong_mse']['mean']:.5f}")
    print(f"OBJ Stress ({obj_tris} tris): ZeroInd={obj_res['zero_ind']['mse']:.5f} | Hyb1B={obj_res['hyb1b']['mse']:.5f} | EqMC={obj_res['eq_mc']['mse']:.5f}")


if __name__ == "__main__":
    main()
