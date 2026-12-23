"""Read-only diagnostic audit: exp_033a_oracle_decomp_audit (TEST_SEEDS_EXP25, n=40 @ 1280x720).

Zero changes to any production rendering kernel. Measures:
  1. Exact Oracle Component Swaps (dir_diff / ind_diff / all_spec / all_diff / emit_vol / combos).
  2. Component-level energy ratios (raw vs denoised vs 512-spp GT) and max_hdr.
  3. Primary-visibility AA ceiling (unjittered 1-spp G-buffer albedo & normal vs 512-spp jittered GT).
  4. Effective spatial tap count N_eff = (sum w)^2 / sum(w^2) of UnbiasedGeo_Fixed diffuse pass 0 (step=1).
  5. Full 6-field timing breakdown (gbuf_ms, restir_ms, nrc_train_ms, nrc_eval_ms, svgf_ms, total_ms).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / ".integrity"))
sys.path.insert(0, str(ROOT / "scripts"))

import nlo_rs
from results_meta import build_meta, write_results
from nlo.game_gi import (
    EXP25_FAMILIES,
    TEST_SEEDS_EXP25,
    AaaRenderConfig,
    camera_sweep_frames,
    hdr_mse,
    tm_mse,
    tm_ssim,
)
from run_exp028 import ANIM_FAMILIES, query_gpu_env, summarize, thermal_guard, tm_grad_l1

EXP_ID = "exp_033a_oracle_decomp_audit"
TIMING_KEYS = ("gbuf_ms", "restir_ms", "nrc_train_ms", "nrc_eval_ms", "svgf_ms", "total_ms")


def run_sweep_full_timing(
    eng: nlo_rs.RustAaaGiEngine,
    fam: str,
    seed: int,
    sweep,
    cfg: AaaRenderConfig,
    dt_step: float = 0.05,
):
    anim = fam in ANIM_FAMILIES
    agg: Dict[str, List[float]] = {k: [] for k in TIMING_KEYS}
    last_hdr = None
    for fi, (cp, cl, cf) in enumerate(sweep):
        if anim:
            eng.animate_scene(fi * dt_step)
        hdr, st = eng.render_frame(cp, cl, fov_deg=cf, seed=seed * 41 + fi, **cfg.as_kwargs())
        if fi >= 4:
            for k in TIMING_KEYS:
                agg[k].append(float(st.get(k, 0.0)))
        last_hdr = hdr
    return last_hdr, {k: float(np.mean(v)) for k, v in agg.items()}


def compute_neff_pass0_diffuse(pos_t: np.ndarray, norm_r: np.ndarray, mat_id: np.ndarray) -> Dict[str, float]:
    """Exact vectorized N_eff of kpcn_convex_spatial_kernel diffuse pass 0 (step=1, 3x3)."""
    H, W = mat_id.shape
    pt = pos_t.astype(np.float32)
    nr = norm_r[:, :, :3].astype(np.float32)
    valid_c = pt[:, :, 3] >= 0.0
    sigma_pd = np.maximum(0.045 * pt[:, :, 3], 0.018)
    w_sum = np.ones((H, W), dtype=np.float32)
    w2_sum = np.ones((H, W), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ys_c = slice(max(0, -dy), H - max(0, dy))
            xs_c = slice(max(0, -dx), W - max(0, dx))
            ys_q = slice(max(0, dy), H - max(0, -dy))
            xs_q = slice(max(0, dx), W - max(0, -dx))
            vc = valid_c[ys_c, xs_c]
            vq = valid_c[ys_q, xs_q]
            pt_c = pt[ys_c, xs_c, :3]
            pt_q = pt[ys_q, xs_q, :3]
            n_c = nr[ys_c, xs_c]
            n_q = nr[ys_q, xs_q]
            nd = np.maximum(np.sum(n_c * n_q, axis=-1), 0.0)
            dp = np.abs(np.sum((pt_q - pt_c) * n_c, axis=-1))
            sig = sigma_pd[ys_c, xs_c]
            ok = vc & vq & (nd >= 0.72) & (dp <= sig * 4.0)
            same_m = (mat_id[ys_q, xs_q] == mat_id[ys_c, xs_c])
            kd = (0.70 if dx != 0 else 1.0) * (0.70 if dy != 0 else 1.0)
            wg = np.where(ok, np.power(np.maximum(nd, 1e-6), 64.0) * np.exp(-dp / np.maximum(sig, 1e-6)) * np.where(same_m, 1.0, 0.35), 0.0)
            w = (0.5 * kd * wg).astype(np.float32)  # d_nbr_scale=0.5 in uniform_null=1
            w_sum[ys_c, xs_c] += w
            w2_sum[ys_c, xs_c] += w * w
    neff = (w_sum * w_sum) / np.maximum(w2_sum, 1e-8)
    vals = neff[valid_c]
    if vals.size == 0:
        return {"mean": 1.0, "p10": 1.0, "p50": 1.0, "p90": 1.0}
    return {
        "mean": float(np.mean(vals)),
        "p10": float(np.percentile(vals, 10)),
        "p50": float(np.percentile(vals, 50)),
        "p90": float(np.percentile(vals, 90)),
    }


def main() -> None:
    out_dir = ROOT / "results" / EXP_ID
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "PREREG.md").exists():
        raise FileNotFoundError("Missing PREREG.md")

    w, h, n_frames, ref_spp, ref_bounces = 1280, 720, 16, 512, 6
    t_start = time.perf_counter()
    gpu_env_start = query_gpu_env()
    print(f"Starting {EXP_ID} n={len(TEST_SEEDS_EXP25)}", flush=True)
    print(f"GPU start: {gpu_env_start}", flush=True)

    eng = nlo_rs.RustAaaGiEngine(0)
    cfgs = {
        "UnbiasedGeo_Fixed": AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True),
        "ReBLUR_Fixed_MIS": AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True),
        "NBSRF5_NoShadowHead_HWRT": AaaRenderConfig(gi_mode=10, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=0, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True),
        "MullerNRC_SVGF_HWRT": AaaRenderConfig(gi_mode=11, use_hwrt=True, use_nrc=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True),
    }

    timings: Dict[str, List[Dict[str, Any]]] = {k: [] for k in cfgs}
    oracle_records: List[Dict[str, Any]] = []
    max_pred_cons_err = 0.0
    max_gt_cons_err = 0.0

    for idx, seed in enumerate(TEST_SEEDS_EXP25):
        fam = EXP25_FAMILIES[idx % len(EXP25_FAMILIES)]
        anim = fam in ANIM_FAMILIES
        thermal_guard()
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sweep = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)

        if anim:
            eng.animate_scene((n_frames - 1) * 0.05)
        dec = eng.render_pure_mc_decomp(
            sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
            spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=330000 + seed,
        )
        gt_dd = dec["dir_diff"]
        gt_ds = dec["dir_spec"]
        gt_id = dec["ind_diff"]
        gt_is = dec["ind_spec"]
        gt_ev = dec["emit_vol"]
        gt_pa = dec["prim_alb"]
        gt_pn = dec["prim_norm"]
        ref_hdr = gt_dd + gt_ds + gt_id + gt_is + gt_ev

        # Spot-check exact RNG/math equivalence with render_pure_mc on first 3 scenes
        if idx < 3:
            ref_check, _ = eng.render_pure_mc(
                sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2],
                spp=ref_spp, max_bounces=ref_bounces, use_alias_table=True, seed=330000 + seed,
            )
            diff_gt = np.abs(ref_hdr - ref_check)
            gt_err = float(np.max(diff_gt))
            gt_mean = float(np.mean(diff_gt))
            gt_p999 = float(np.percentile(diff_gt, 99.9))
            max_gt_cons_err = max(max_gt_cons_err, gt_err)
            print(f"  [GT parity #{idx}] {fam} max_abs={gt_err:.2e} mean_abs={gt_mean:.2e} p999={gt_p999:.2e}", flush=True)
        if anim:
            eng.animate_scene(0.0)

        # Timing + split readback for UnbiasedGeo_Fixed first
        ug_split = None
        ug_hdr = None
        for mname, cfg in cfgs.items():
            eng.reset_cache(seed + 101)
            eng.reset_temporal()
            hdr, t_st = run_sweep_full_timing(eng, fam, seed, sweep, cfg)
            t_st_rec = {"fam": fam, "seed": int(seed), **t_st}
            timings[mname].append(t_st_rec)
            if mname == "UnbiasedGeo_Fixed":
                ug_hdr = hdr
                ug_split = eng.read_exp033a_pred_split()

        # Reconstruct UnbiasedGeo_Fixed components identically to kpcn_composite_kernel
        pos_t = ug_split["pos_t"]
        norm_r = ug_split["norm_r"]
        mat_id = ug_split["mat_id"]
        valid = (pos_t[:, :, 3:4] >= 0.0).astype(np.float32)
        da = ug_split["diff_alb"][:, :, :3]
        wd = ug_split["diff_alb"][:, :, 3:4]
        sa = ug_split["spec_alb"][:, :, :3]
        sf = ug_split["spec_alb"][:, :, 3:4]
        dk = np.maximum(da * wd, 0.03).astype(np.float32)
        sk = np.maximum(sa * sf, 0.03).astype(np.float32)

        di = ug_split["diff_denoised"][:, :, :3]
        dr = ug_split["dir_denoised"][:, :, :3]
        si = ug_split["spec_denoised"][:, :, :3]
        vol = ug_split["vol"][:, :, :3]
        em = ug_split["emit"][:, :, :3]

        pred_ind_diff = np.maximum(di, 0.0) * dk * valid
        pred_dir_diff = np.maximum(dr, 0.0) * dk * valid
        pred_all_spec = np.maximum(si, 0.0) * sk * valid
        pred_emit_vol = em + np.maximum(vol, 0.0) * valid
        pred_recomp = np.maximum(di + dr, 0.0) * dk * valid + pred_all_spec + pred_emit_vol
        pred_err = float(np.max(np.abs(pred_recomp - ug_hdr)))
        max_pred_cons_err = max(max_pred_cons_err, pred_err)

        # Raw pre-denoiser energy ratios
        raw_ind_diff = np.maximum(ug_split["diff_raw_clean"][:, :, :3], 0.0) * dk * valid
        raw_dir_diff = np.maximum(ug_split["dir_raw"][:, :, :3], 0.0) * dk * valid
        raw_all_spec = np.maximum(ug_split["spec_raw_clean"][:, :, :3], 0.0) * sk * valid

        gt_all_spec = gt_ds + gt_is
        gt_all_diff = gt_dd + gt_id

        swaps = {
            "Pred_All": ug_hdr,
            "Oracle_GT_DirDiff": gt_dd + pred_ind_diff + pred_all_spec + pred_emit_vol,
            "Oracle_GT_IndDiff": pred_dir_diff + gt_id + pred_all_spec + pred_emit_vol,
            "Oracle_GT_AllSpec": pred_dir_diff + pred_ind_diff + gt_all_spec + pred_emit_vol,
            "Oracle_GT_AllDiff": gt_all_diff + pred_all_spec + pred_emit_vol,
            "Oracle_GT_EmitVol": pred_dir_diff + pred_ind_diff + pred_all_spec + gt_ev,
            "Oracle_GT_DirDiff_And_Spec": gt_dd + pred_ind_diff + gt_all_spec + pred_emit_vol,
            "Oracle_GT_IndDiff_And_Spec": pred_dir_diff + gt_id + gt_all_spec + pred_emit_vol,
        }
        ref_mean = max(float(np.mean(ref_hdr)), 1e-6)
        swap_metrics = {}
        for sname, img in swaps.items():
            swap_metrics[sname] = {
                "tm_mse": tm_mse(img, ref_hdr),
                "hdr_mse": hdr_mse(img, ref_hdr),
                "tm_ssim": tm_ssim(img, ref_hdr),
                "grad_l1": tm_grad_l1(img, ref_hdr),
                "e_ratio": float(np.mean(img)) / ref_mean,
            }

        def er(a: np.ndarray, b: np.ndarray) -> float:
            mb = float(np.mean(b))
            return float(np.mean(a)) / mb if mb > 1e-6 else 1.0

        comp_stats = {
            "dir_diff_gt_share": float(np.mean(gt_dd)) / ref_mean,
            "ind_diff_gt_share": float(np.mean(gt_id)) / ref_mean,
            "all_spec_gt_share": float(np.mean(gt_all_spec)) / ref_mean,
            "emit_vol_gt_share": float(np.mean(gt_ev)) / ref_mean,
            "dir_diff_raw_e": er(raw_dir_diff, gt_dd),
            "dir_diff_den_e": er(pred_dir_diff, gt_dd),
            "ind_diff_raw_e": er(raw_ind_diff, gt_id),
            "ind_diff_den_e": er(pred_ind_diff, gt_id),
            "all_spec_raw_e": er(raw_all_spec, gt_all_spec),
            "all_spec_den_e": er(pred_all_spec, gt_all_spec),
            "emit_vol_e": er(pred_emit_vol, gt_ev),
            "dir_diff_hdr_mse": hdr_mse(pred_dir_diff, gt_dd),
            "ind_diff_hdr_mse": hdr_mse(pred_ind_diff, gt_id),
            "all_spec_hdr_mse": hdr_mse(pred_all_spec, gt_all_spec),
            "emit_vol_hdr_mse": hdr_mse(pred_emit_vol, gt_ev),
            "dir_diff_max": float(np.max(pred_dir_diff)),
            "ind_diff_max": float(np.max(pred_ind_diff)),
            "all_spec_max": float(np.max(pred_all_spec)),
            "gt_spec_max": float(np.max(gt_all_spec)),
            "diff_alb_neg_frac": float(np.mean(di < 0.0)),
        }

        pred_eff_alb = (da * (1.0 - sf) + sa * sf) * valid
        prim_alb_ssim = tm_ssim(pred_eff_alb, gt_pa)
        prim_norm_ssim = tm_ssim(np.clip(norm_r[:, :, :3] * 0.5 + 0.5, 0.0, 1.0) * valid, np.clip(gt_pn * 0.5 + 0.5, 0.0, 1.0))
        neff = compute_neff_pass0_diffuse(pos_t, norm_r, mat_id)

        oracle_records.append({
            "fam": fam, "seed": int(seed),
            "pred_cons_err": pred_err,
            "swaps": swap_metrics,
            "components": comp_stats,
            "prim_alb_ssim": prim_alb_ssim,
            "prim_norm_ssim": prim_norm_ssim,
            "neff_pass0_diff": neff,
        })

        pa = swap_metrics["Pred_All"]
        od = swap_metrics["Oracle_GT_DirDiff"]
        oi = swap_metrics["Oracle_GT_IndDiff"]
        os_ = swap_metrics["Oracle_GT_AllSpec"]
        ut = timings["UnbiasedGeo_Fixed"][-1]
        print(
            f"[{idx+1:2d}/{len(TEST_SEEDS_EXP25)}] {fam:20s} #{seed} | "
            f"Pred s={pa['tm_ssim']:.4f} | +GT_dir={od['tm_ssim']:.4f} +GT_id={oi['tm_ssim']:.4f} +GT_sp={os_['tm_ssim']:.4f} | "
            f"AA(a/n)={prim_alb_ssim:.3f}/{prim_norm_ssim:.3f} Neff={neff['mean']:.2f} | "
            f"ms(g={ut['gbuf_ms']:.1f},r={ut['restir_ms']:.1f},tr={ut['nrc_train_ms']:.1f},ev={ut['nrc_eval_ms']:.1f},dn={ut['svgf_ms']:.1f},tot={ut['total_ms']:.1f})",
            flush=True,
        )

    # Aggregate summaries
    fams = sorted({r["fam"] for r in oracle_records})
    overall_swaps = {}
    for sname in oracle_records[0]["swaps"]:
        overall_swaps[sname] = {
            mk: summarize([r["swaps"][sname][mk] for r in oracle_records])
            for mk in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio")
        }
    overall_timings = {}
    for mname, tlist in timings.items():
        overall_timings[mname] = {k: summarize([t[k] for t in tlist]) for k in TIMING_KEYS}
    per_family = {}
    for fam in fams:
        rs = [r for r in oracle_records if r["fam"] == fam]
        per_family[fam] = {
            "swaps": {
                sn: {mk: float(np.mean([r["swaps"][sn][mk] for r in rs])) for mk in ("tm_mse", "hdr_mse", "tm_ssim", "grad_l1", "e_ratio")}
                for sn in rs[0]["swaps"]
            },
            "components": {ck: float(np.mean([r["components"][ck] for r in rs])) for ck in rs[0]["components"]},
            "prim_alb_ssim": float(np.mean([r["prim_alb_ssim"] for r in rs])),
            "prim_norm_ssim": float(np.mean([r["prim_norm_ssim"] for r in rs])),
            "neff_mean": float(np.mean([r["neff_pass0_diff"]["mean"] for r in rs])),
            "neff_p10": float(np.mean([r["neff_pass0_diff"]["p10"] for r in rs])),
            "ug_timings": {k: float(np.mean([t[k] for t in timings["UnbiasedGeo_Fixed"] if t["fam"] == fam])) for k in TIMING_KEYS},
        }

    elapsed = time.perf_counter() - t_start
    gpu_env_end = query_gpu_env()
    payload = {
        "gpu_env_start": gpu_env_start,
        "gpu_env_end": gpu_env_end,
        "elapsed_s": elapsed,
        "max_pred_cons_err": max_pred_cons_err,
        "max_gt_cons_err": max_gt_cons_err,
        "overall_swaps": overall_swaps,
        "overall_timings": overall_timings,
        "per_family": per_family,
        "oracle_records": oracle_records,
        "timings": timings,
    }
    meta = build_meta(EXP_ID, list(TEST_SEEDS_EXP25), {"w": w, "h": h, "ref_spp": ref_spp}, "scripts/run_exp033a.py", repo_root=ROOT)
    write_results(out_dir / "results.json", payload, meta)

    print(f"\n=== DONE {EXP_ID} in {elapsed:.1f}s | max_pred_cons_err={max_pred_cons_err:.2e} | max_gt_cons_err={max_gt_cons_err:.2e} ===", flush=True)
    print("\n=== OVERALL TIMINGS (n=40 mean / median ms) ===")
    for mname in cfgs:
        t = overall_timings[mname]
        med_tot = float(np.median([x["total_ms"] for x in timings[mname]]))
        print(f"  {mname:26s} | gbuf={t['gbuf_ms']['mean']:4.2f} restir={t['restir_ms']['mean']:4.2f} train={t['nrc_train_ms']['mean']:4.2f} eval={t['nrc_eval_ms']['mean']:4.2f} dn={t['svgf_ms']['mean']:4.2f} | tot={t['total_ms']['mean']:5.2f} (med {med_tot:5.2f})")

    print("\n=== OVERALL ORACLE SWAPS (n=40 mean) ===")
    for sname, sm in overall_swaps.items():
        print(f"  {sname:28s} | tm={sm['tm_mse']['mean']:.5f} hdr={sm['hdr_mse']['mean']:.4f} ssim={sm['tm_ssim']['mean']:.4f} grad={sm['grad_l1']['mean']:.5f} e={sm['e_ratio']['mean']:.3f}")

    print("\n=== PER-FAMILY WEAKNESS BREAKDOWN ===")
    for fam in fams:
        pf = per_family[fam]
        sw = pf["swaps"]
        cp = pf["components"]
        print(
            f"  {fam:20s} | pred={sw['Pred_All']['tm_ssim']:.4f} "
            f"+GT_dd={sw['Oracle_GT_DirDiff']['tm_ssim']:.4f}(+{sw['Oracle_GT_DirDiff']['tm_ssim']-sw['Pred_All']['tm_ssim']:.4f}) "
            f"+GT_id={sw['Oracle_GT_IndDiff']['tm_ssim']:.4f}(+{sw['Oracle_GT_IndDiff']['tm_ssim']-sw['Pred_All']['tm_ssim']:.4f}) "
            f"+GT_sp={sw['Oracle_GT_AllSpec']['tm_ssim']:.4f}(+{sw['Oracle_GT_AllSpec']['tm_ssim']-sw['Pred_All']['tm_ssim']:.4f}) "
            f"| AA={pf['prim_alb_ssim']:.3f}/{pf['prim_norm_ssim']:.3f} Neff={pf['neff_mean']:.2f} "
            f"| e_raw/den dd={cp['dir_diff_raw_e']:.2f}/{cp['dir_diff_den_e']:.2f} id={cp['ind_diff_raw_e']:.2f}/{cp['ind_diff_den_e']:.2f} sp={cp['all_spec_raw_e']:.2f}/{cp['all_spec_den_e']:.2f}"
        )


if __name__ == "__main__":
    main()
