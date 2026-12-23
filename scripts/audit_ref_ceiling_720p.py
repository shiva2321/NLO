"""Step 0 reference sanity audit (1280x720):
1. Ref_512_A vs Ref_512_B independent-seed noise-floor ceiling across 5 key families
   (CrytekSponza #33000, BunnyTeapotGallery #33001, CyberHallPBR #33005, NordicFoundry #33008, CathedralVault #33009).
2. One 4,096-spp CrytekSponza #33000 reference + dark-arch ROI comparison (settles under-convergence vs hash-grid light leak!).
3. Saves results/exp_034_glossy_multibounce/step0_ref_audit.json + renders/CrytekSponza_512_vs_4096.png.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import nlo_rs
from nlo.game_gi import AaaRenderConfig, aces_tonemap, camera_sweep_frames, hdr_mse, tm_mse, tm_ssim
from run_exp028 import build_2x2_panel


def main() -> None:
    out_dir = ROOT / "results" / "exp_034_glossy_multibounce"
    (out_dir / "renders").mkdir(parents=True, exist_ok=True)
    w, h, n_frames = 1280, 720, 16
    eng = nlo_rs.RustAaaGiEngine(0)
    t0 = time.perf_counter()

    # 1. Ref_512_A vs Ref_512_B noise ceiling at full 1280x720
    ceiling = {}
    print("=== 1280x720 INDEPENDENT-SEED 512-spp SELF-NOISE CEILING ===", flush=True)
    ref_512_spz = None
    sw_spz = None
    for fam, seed in [
        ("CrytekSponza", 33000),
        ("BunnyTeapotGallery", 33001),
        ("CyberHallPBR", 33005),
        ("NordicFoundry", 33008),
        ("CathedralVault", 33009),
    ]:
        eng.set_preset(fam, seed=seed, width=w, height=h, use_vk_hw_rt=True)
        p0, l0, f0 = eng.default_camera()
        sw = camera_sweep_frames(p0, l0, f0, n_frames=n_frames, dx=0.14, dz=0.06)
        eng.animate_scene((n_frames - 1) * 0.05)
        ra, _ = eng.render_pure_mc(sw[-1][0], sw[-1][1], fov_deg=sw[-1][2], spp=512, max_bounces=6, use_alias_table=True, seed=330000 + seed)
        rb, _ = eng.render_pure_mc(sw[-1][0], sw[-1][1], fov_deg=sw[-1][2], spp=512, max_bounces=6, use_alias_table=True, seed=910000 + seed)
        eng.animate_scene(0.0)
        entry = {
            "seed": seed,
            "tm_mse_AB": tm_mse(ra, rb),
            "hdr_mse_AB": hdr_mse(ra, rb),
            "tm_ssim_AB": tm_ssim(ra, rb),
            "mean_A": float(np.mean(ra)),
            "mean_B": float(np.mean(rb)),
        }
        ceiling[fam] = entry
        print(f"  {fam:20s} #{seed} | SSIM(A,B)={entry['tm_ssim_AB']:.4f} tm_mse={entry['tm_mse_AB']:.5f} hdr={entry['hdr_mse_AB']:.4f}", flush=True)
        if fam == "CrytekSponza":
            ref_512_spz = ra
            sw_spz = sw

    # 2. One 4,096-spp CrytekSponza #33000 reference (2x 2048-spp averaged to avoid TDR/overflow!)
    print("\nRendering 4,096-spp CrytekSponza #33000...", flush=True)
    eng.set_preset("CrytekSponza", seed=33000, width=w, height=h, use_vk_hw_rt=True)
    eng.animate_scene((n_frames - 1) * 0.05)
    r1, ms1 = eng.render_pure_mc(sw_spz[-1][0], sw_spz[-1][1], fov_deg=sw_spz[-1][2], spp=2048, max_bounces=6, use_alias_table=True, seed=1100001)
    r2, ms2 = eng.render_pure_mc(sw_spz[-1][0], sw_spz[-1][1], fov_deg=sw_spz[-1][2], spp=2048, max_bounces=6, use_alias_table=True, seed=2200002)
    ref_4k = 0.5 * (r1 + r2)
    eng.animate_scene(0.0)
    print(f"  4,096-spp rendered in {(ms1+ms2)/1000:.1f}s | mean_512={float(np.mean(ref_512_spz)):.5f} mean_4k={float(np.mean(ref_4k)):.5f}", flush=True)

    # Compare UnbiasedGeo_Fixed (m19) vs 512-spp and vs 4,096-spp on CrytekSponza #33000
    cfg_mb3 = AaaRenderConfig(gi_mode=19, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False)
    cfg_m17 = AaaRenderConfig(gi_mode=17, use_hwrt=True, use_shadow_head=False, dual_lobe=True, unc_mode=1, tau_unc=0.0, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False)
    eng.reset_cache(33000 + 101); eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sw_spz):
        hdr_m19, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=33000 * 41 + fi, **cfg_mb3.as_kwargs())
    eng.reset_cache(33000 + 101); eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sw_spz):
        hdr_m17, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=33000 * 41 + fi, **cfg_m17.as_kwargs())

    # Dark arch underside ROI at 1280x720 (4x of 320x180 box y=12:32, x=10:45 -> y=48:128, x=40:180)
    # Plus upper-left deep shadow arch y=120:260, x=20:220 and blue curtain y=480:640, x=40:240
    rois = {
        "dark_arch_upper": (48, 128, 40, 180),
        "dark_arch_mid": (150, 260, 20, 200),
        "blue_curtain": (480, 640, 40, 240),
        "floor_center": (560, 680, 500, 780),
    }
    roi_stats = {}
    print("\n=== CRYTEK SPONZA #33000 DARK-ARCH AUDIT (512 vs 4,096 vs m19 vs m17) ===", flush=True)
    for rn, (y0, y1, x0, x1) in rois.items():
        d = {
            "ref_512": [float(v) for v in ref_512_spz[y0:y1, x0:x1].mean(axis=(0, 1))],
            "ref_4096": [float(v) for v in ref_4k[y0:y1, x0:x1].mean(axis=(0, 1))],
            "ref_512_zero_frac": float(np.mean(ref_512_spz[y0:y1, x0:x1].max(axis=-1) < 1e-4)),
            "ref_4096_zero_frac": float(np.mean(ref_4k[y0:y1, x0:x1].max(axis=-1) < 1e-4)),
            "m19": [float(v) for v in hdr_m19[y0:y1, x0:x1].mean(axis=(0, 1))],
            "m17": [float(v) for v in hdr_m17[y0:y1, x0:x1].mean(axis=(0, 1))],
        }
        roi_stats[rn] = d
        print(f"  {rn:16s} | 512={np.round(d['ref_512'],4)}(z={d['ref_512_zero_frac']:.2f}) | 4k={np.round(d['ref_4096'],4)}(z={d['ref_4096_zero_frac']:.2f}) | m19={np.round(d['m19'],4)} | m17={np.round(d['m17'],4)}", flush=True)

    spz_cmp = {
        "ref512_vs_4k": {"tm_mse": tm_mse(ref_512_spz, ref_4k), "tm_ssim": tm_ssim(ref_512_spz, ref_4k)},
        "m19_vs_512": {"tm_mse": tm_mse(hdr_m19, ref_512_spz), "tm_ssim": tm_ssim(hdr_m19, ref_512_spz), "e": float(np.mean(hdr_m19) / np.mean(ref_512_spz))},
        "m19_vs_4k": {"tm_mse": tm_mse(hdr_m19, ref_4k), "tm_ssim": tm_ssim(hdr_m19, ref_4k), "e": float(np.mean(hdr_m19) / np.mean(ref_4k))},
        "m17_vs_4k": {"tm_mse": tm_mse(hdr_m17, ref_4k), "tm_ssim": tm_ssim(hdr_m17, ref_4k), "e": float(np.mean(hdr_m17) / np.mean(ref_4k))},
    }
    print("\n=== CRYTEK SPONZA #33000 WHOLE-IMAGE ===", flush=True)
    for k, v in spz_cmp.items():
        print(f"  {k:16s}: {v}", flush=True)

    build_2x2_panel(
        "CrytekSponza_RefAudit", 33000,
        [
            ("512-spp MC Ref A", Image.fromarray(aces_tonemap(ref_512_spz)), f"vs4k SSIM={spz_cmp['ref512_vs_4k']['tm_ssim']:.4f}"),
            ("4,096-spp MC Ref (Clean)", Image.fromarray(aces_tonemap(ref_4k)), f"mean={float(np.mean(ref_4k)):.4f}"),
            ("UnbiasedGeo_Fixed (m19)", Image.fromarray(aces_tonemap(hdr_m19)), f"vs4k tm={spz_cmp['m19_vs_4k']['tm_mse']:.5f} s={spz_cmp['m19_vs_4k']['tm_ssim']:.4f}"),
            ("ReBLUR_Fixed MIS (m17)", Image.fromarray(aces_tonemap(hdr_m17)), f"vs4k tm={spz_cmp['m17_vs_4k']['tm_mse']:.5f} s={spz_cmp['m17_vs_4k']['tm_ssim']:.4f}"),
        ],
        out_dir / "renders" / "CrytekSponza_512_vs_4096.png",
        exp_label="exp_034_step0_ref_audit",
    )

    (out_dir / "step0_ref_audit.json").write_text(json.dumps({
        "elapsed_s": time.perf_counter() - t0,
        "self_noise_ceiling_720p": ceiling,
        "sponza_4k_comparison": spz_cmp,
        "sponza_dark_arch_rois": roi_stats,
    }, indent=2), encoding="utf-8")
    print(f"\nDone Step 0 in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
