"""End-to-end Python tests for AAA TLAS/BLAS + PBR + Skinned LBS + FP16 WMMA + SplitLobe + Vulkan HW RT."""

import numpy as np
import pytest

from nlo.game_gi import (
    AAA_FAMILIES,
    EXP15_FAMILIES,
    AaaRenderConfig,
    TEST_SEEDS_AAA,
    TEST_SEEDS_EXP15,
    VAL_SEEDS_AAA,
    VAL_SEEDS_EXP15,
    tm_mse,
    tm_ssim,
)

try:
    import nlo_rs
    HAS_AAA = hasattr(nlo_rs, "RustAaaGiEngine")
except ImportError:
    HAS_AAA = False


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_aaa_all_five_families_and_1m_instanced_tris() -> None:
    assert set(VAL_SEEDS_AAA).isdisjoint(set(TEST_SEEDS_AAA))
    assert len(VAL_SEEDS_AAA) >= 20 and len(TEST_SEEDS_AAA) >= 20

    eng = nlo_rs.RustAaaGiEngine(0)
    for fam in AAA_FAMILIES:
        eng.set_preset(fam, seed=10000, width=320, height=180)
        pos, look, fov = eng.default_camera()
        if fam == "InstancedColonnade1M":
            assert eng.effective_tri_count() >= 1_000_000
            assert eng.unique_tri_count() < 25_000
            assert eng.emissive_count() >= 1000
        if fam == "SkinnedArena":
            eng.animate_scene(0.45)
        cfg = AaaRenderConfig(gi_mode=2, train_steps=2, profile_stages=True)
        for f in range(4):
            hdr, stats = eng.render_frame(pos, look, fov_deg=fov, seed=100 + f, **cfg.as_kwargs())
        assert hdr.shape == (180, 320, 3)
        assert np.all(np.isfinite(hdr))
        assert float(np.mean(hdr)) > 0.03
        assert stats["total_ms"] > 0.0


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_aaa_split_lobe_wmma_and_vulkan_hw_rt() -> None:
    eng = nlo_rs.RustAaaGiEngine(0)
    # 1. TexturedVilla high-contrast crisp-shadow PBR check against converged 512-spp unbiased reference
    # (Updated threshold from 0.65 -> 0.52 when TexturedVilla upgraded to physical sun_cos_half=0.9985 & 0.58-0.64 albedos.)
    eng.set_preset("TexturedVilla", seed=10000, width=320, height=180)
    pv, lv, fv = eng.default_camera()
    ref_v, _ = eng.render_pure_mc(pv, lv, fov_deg=fv, spp=512, max_bounces=8, seed=777)
    cfg_v = AaaRenderConfig(gi_mode=2, train_steps=2, profile_stages=False)
    for f in range(16):
        hdr_v, _ = eng.render_frame(pv, lv, fov_deg=fv, seed=300 + f, **cfg_v.as_kwargs())
    assert tm_ssim(hdr_v, ref_v) > 0.52, f"TexturedVilla SSIM too low: {tm_ssim(hdr_v, ref_v):.4f}"

    # 2. CyberHallPBR: SplitLobe beats ZeroInd on glossy mirrors/puddles
    eng.set_preset("CyberHallPBR", seed=10003, width=320, height=180)
    pos, look, fov = eng.default_camera()
    ref_hdr, _ = eng.render_pure_mc(pos, look, fov_deg=fov, spp=128, max_bounces=6, seed=999)

    mses, ssims = {}, {}
    for mode in (0, 2):
        eng.reset_cache(42)
        cfg = AaaRenderConfig(gi_mode=mode, train_steps=2, profile_stages=False)
        for f in range(16):
            hdr, _ = eng.render_frame(pos, look, fov_deg=fov, seed=500 + f, **cfg.as_kwargs())
        mses[mode] = tm_mse(hdr, ref_hdr)
        ssims[mode] = tm_ssim(hdr, ref_hdr)
    assert mses[2] < mses[0], f"SplitLobe MSE ({mses[2]:.5f}) should beat ZeroInd ({mses[0]:.5f})"
    assert ssims[2] > ssims[0], f"SplitLobe SSIM ({ssims[2]:.4f}) should beat ZeroInd ({ssims[0]:.4f})"

    # 3. Native Vulkan HW RT + Zero-Copy External Memory verify
    hw = eng.bench_vk_hw_rt(iters=4)
    assert hw["primary_plus_shadow_gpu_ms"] > 0.0
    assert hw["hit_fraction"] > 0.5
    zc = eng.verify_vk_zero_copy()
    assert zc["max_channel_diff_u8"] <= 2
    assert zc["non_zero_pixels"] > 10_000


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nbsrf_sponza_bunny_and_unified_hwrt_in_python() -> None:
    assert set(VAL_SEEDS_EXP15).isdisjoint(set(TEST_SEEDS_EXP15))
    assert len(VAL_SEEDS_EXP15) >= 20 and len(TEST_SEEDS_EXP15) >= 20
    assert len(EXP15_FAMILIES) == 7

    eng = nlo_rs.RustAaaGiEngine(0)
    # 1. Official Crytek Sponza (262K+ tris) on Unified Zero-Copy Vulkan HW RT + N-BSRF Adaptive!
    eng.set_preset("CrytekSponza", seed=12000, width=320, height=180, use_vk_hw_rt=True)
    assert eng.effective_tri_count() >= 260_000
    p_sp, l_sp, f_sp = eng.default_camera()
    cfg_hw = AaaRenderConfig(gi_mode=4, tau_unc=0.55, use_hwrt=True, profile_stages=True)
    for f in range(8):
        hdr_sp, stats_sp = eng.render_frame(p_sp, l_sp, fov_deg=f_sp, seed=400 + f, **cfg_hw.as_kwargs())
    assert hdr_sp.shape == (180, 320, 3) and np.all(np.isfinite(hdr_sp))
    assert float(np.mean(hdr_sp)) > 0.05
    assert stats_sp["total_ms"] > 0.0

    # 2. Official Stanford Bunny + Utah Teapot Gallery: N-BSRF + Uncertainty Map + ReSTIR GI!
    eng.set_preset("BunnyTeapotGallery", seed=12001, width=320, height=180, use_vk_hw_rt=False)
    assert eng.effective_tri_count() >= 140_000
    pb, lb, fb = eng.default_camera()
    for gm in (3, 4):
        eng.reset_cache(42)
        cfg = AaaRenderConfig(gi_mode=gm, tau_unc=0.60, use_hwrt=False, profile_stages=False)
        for f in range(8):
            hdr_b, _ = eng.render_frame(pb, lb, fov_deg=fb, seed=500 + f, **cfg.as_kwargs())
        assert np.all(np.isfinite(hdr_b)) and float(np.mean(hdr_b)) > 0.04
    unc = eng.read_uncertainty_map()
    assert unc.shape == (180, 320, 4) and np.all(np.isfinite(unc))
    assert float(np.max(unc[..., 3])) > 0.05

    # 3. CV-NBSRF + Decoupled PCSS Shadows (gi_mode = 6) on Unified Zero-Copy Vulkan HW RT!
    eng.set_preset("CrytekSponza", seed=14000, width=320, height=180, use_vk_hw_rt=True)
    p6, l6, f6 = eng.default_camera()
    cfg6 = AaaRenderConfig(gi_mode=6, use_hwrt=True, profile_stages=True)
    for f in range(8):
        hdr6, st6 = eng.render_frame(p6, l6, fov_deg=f6, seed=700 + f, **cfg6.as_kwargs())
    assert np.all(np.isfinite(hdr6)) and float(np.mean(hdr6)) > 0.05
    assert st6["diffuse_rays_traced"] > 0 and st6["diffuse_rays_skipped"] > 0


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_general_purpose_ood_obj_and_env_sun() -> None:
    """Verify arbitrary out-of-distribution .obj/.mtl loading + dynamic sun/sky on Vulkan HW RT."""
    from nlo.game_gi import build_stress_obj_room

    eng = nlo_rs.RustAaaGiEngine(0)
    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_o, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=128, max_bounces=8, seed=888)

    eng.reset_cache(42)
    eng.reset_temporal()
    c6 = AaaRenderConfig(gi_mode=6, train_steps=2, use_hwrt=True, profile_stages=False)
    for f in range(16):
        h6, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **c6.as_kwargs())

    eng.reset_cache(42)
    eng.reset_temporal()
    cu = AaaRenderConfig(gi_mode=0, train_steps=0, use_nrc=True, use_hwrt=False, profile_stages=False)
    for f in range(16):
        hu, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **cu.as_kwargs())

    mse6 = tm_mse(h6, ref_o)
    ssim6 = tm_ssim(h6, ref_o)
    mseu = tm_mse(hu, ref_o)
    assert mse6 < 0.005 and ssim6 > 0.85, f"OOD OBJ CV-NBSRF degraded: mse={mse6:.5f}, ssim={ssim6:.4f}"
    assert mse6 < mseu, f"OOD OBJ CV-NBSRF ({mse6:.5f}) failed to beat Null_Untrained ({mseu:.5f})"
