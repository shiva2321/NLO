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


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nbsrf_v3_neural_first_and_shadow_ablation() -> None:
    """Verify N-BSRF 3.0 (gi_mode=7) SW/HWRT parity, Head 3 shadow skipping, and blind_zero/untrained controls."""
    from nlo.game_gi import TEST_SEEDS_EXP18, VAL_SEEDS_EXP18, build_stress_obj_room

    assert set(VAL_SEEDS_EXP18).isdisjoint(set(TEST_SEEDS_EXP18))

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=18000, width=320, height=180, use_vk_hw_rt=True)
    p7, l7, f7 = eng.default_camera()
    c7_hw = AaaRenderConfig(gi_mode=7, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_hw, st_hw = eng.render_frame(p7, l7, fov_deg=f7, seed=800 + f, **c7_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_skipped"] > 0, "Expected Head 3 MLP_shad to skip confident interior sun rays"
    assert st_hw["diffuse_rays_skipped"] > 0

    eng.set_preset("CrytekSponza", seed=18000, width=320, height=180, use_vk_hw_rt=False)
    c7_sw = AaaRenderConfig(gi_mode=7, use_hwrt=False, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_sw, st_sw = eng.render_frame(p7, l7, fov_deg=f7, seed=800 + f, **c7_sw.as_kwargs())
    assert tm_mse(hdr_hw, hdr_sw) < 0.002, "SW vs HWRT parity diverged on gi_mode=7"
    assert st_sw["shad_rays_skipped"] > 0

    # OOD arbitrary .obj/.mtl check on gi_mode=7 vs blind_zero control
    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_o, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=128, max_bounces=8, seed=888)

    eng.reset_cache(42)
    eng.reset_temporal()
    for f in range(16):
        h7, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **c7_hw.as_kwargs())

    eng.reset_cache(42)
    eng.reset_temporal()
    cbz = AaaRenderConfig(gi_mode=7, blind_zero=True, use_hwrt=True, profile_stages=False)
    for f in range(16):
        hbz, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **cbz.as_kwargs())

    mse7 = tm_mse(h7, ref_o)
    ssim7 = tm_ssim(h7, ref_o)
    msebz = tm_mse(hbz, ref_o)
    assert mse7 < 0.005 and ssim7 > 0.85, f"OOD OBJ N-BSRF 3.0 failed: mse={mse7:.5f}, ssim={ssim7:.4f}"
    assert mse7 < msebz, f"N-BSRF 3.0 ({mse7:.5f}) failed to beat blind_zero ({msebz:.5f})"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nbsrf_v35_hybrid_and_controls() -> None:
    """Verify N-BSRF 3.5 Hybrid (gi_mode=9) SW/HWRT parity, Head 3 shadow skipping, and blind_zero control."""
    from nlo.game_gi import TEST_SEEDS_EXP21, VAL_SEEDS_EXP21, build_stress_obj_room

    assert set(VAL_SEEDS_EXP21).isdisjoint(set(TEST_SEEDS_EXP21))

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=24000, width=320, height=180, use_vk_hw_rt=True)
    p9, l9, f9 = eng.default_camera()
    c9_hw = AaaRenderConfig(gi_mode=9, train_steps=4, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_hw, st_hw = eng.render_frame(p9, l9, fov_deg=f9, seed=900 + f, **c9_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_skipped"] > 0, "Expected Head 3 MLP_shad to skip interior sun rays in gi_mode=9"
    assert st_hw["diffuse_rays_skipped"] > 0

    eng.set_preset("CrytekSponza", seed=24000, width=320, height=180, use_vk_hw_rt=False)
    c9_sw = AaaRenderConfig(gi_mode=9, train_steps=4, use_hwrt=False, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_sw, st_sw = eng.render_frame(p9, l9, fov_deg=f9, seed=900 + f, **c9_sw.as_kwargs())
    assert tm_mse(hdr_hw, hdr_sw) < 0.002, "SW vs HWRT parity diverged on gi_mode=9"
    assert st_sw["shad_rays_skipped"] > 0

    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_o, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=128, max_bounces=8, seed=888)

    eng.reset_cache(42)
    eng.reset_temporal()
    for f in range(16):
        h9, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **c9_hw.as_kwargs())

    eng.reset_cache(42)
    eng.reset_temporal()
    cbz = AaaRenderConfig(gi_mode=9, train_steps=4, blind_zero=True, use_hwrt=True, profile_stages=False)
    for f in range(16):
        hbz, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **cbz.as_kwargs())

    mse9 = tm_mse(h9, ref_o)
    ssim9 = tm_ssim(h9, ref_o)
    msebz = tm_mse(hbz, ref_o)
    assert mse9 < 0.005 and ssim9 > 0.85, f"OOD OBJ N-BSRF 3.5 failed: mse={mse9:.5}, ssim={ssim9:.4f}"
    assert mse9 < msebz, f"N-BSRF 3.5 ({mse9:.5}) failed to beat blind_zero ({msebz:.5})"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nbsrf_v5_neural_first_and_guiding() -> None:
    """Verify N-BSRF 5.0 Neural-First (gi_mode=10) SW/HWRT parity, sun-gated Head 2, guiding ablation, and OOD OBJ+blind_zero."""
    from nlo.game_gi import TEST_SEEDS_EXP22, VAL_SEEDS_EXP22, build_stress_obj_room

    assert set(VAL_SEEDS_EXP22).isdisjoint(set(TEST_SEEDS_EXP22))

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=27000, width=320, height=180, use_vk_hw_rt=True)
    p5, l5, f5 = eng.default_camera()
    c5_hw = AaaRenderConfig(gi_mode=10, train_steps=4, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_hw, st_hw = eng.render_frame(p5, l5, fov_deg=f5, seed=1000 + f, **c5_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_skipped"] > 0, "Expected sun-gated Head 2 to skip interior sun rays in gi_mode=10"
    assert st_hw["diffuse_rays_skipped"] > 0

    eng.set_preset("CrytekSponza", seed=27000, width=320, height=180, use_vk_hw_rt=False)
    c5_sw = AaaRenderConfig(gi_mode=10, train_steps=4, use_hwrt=False, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_sw, st_sw = eng.render_frame(p5, l5, fov_deg=f5, seed=1000 + f, **c5_sw.as_kwargs())
    assert tm_mse(hdr_hw, hdr_sw) < 0.0025, "SW vs HWRT parity diverged on gi_mode=10"
    assert st_sw["shad_rays_skipped"] > 0

    # Guiding vs Ablation_NoGuide (unc_mode=5) finite & unbiased check on OOD OBJ
    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_o, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=128, max_bounces=8, seed=888)

    eng.reset_cache(42)
    eng.reset_temporal()
    for f in range(16):
        h5, _ = eng.render_frame(po, lo, fov_deg=fo, seed=1000 + f, **c5_hw.as_kwargs())

    eng.reset_cache(42)
    eng.reset_temporal()
    c5_ng = AaaRenderConfig(gi_mode=10, train_steps=4, unc_mode=5, use_hwrt=True, profile_stages=False)
    for f in range(16):
        h5_ng, _ = eng.render_frame(po, lo, fov_deg=fo, seed=1000 + f, **c5_ng.as_kwargs())

    eng.reset_cache(42)
    eng.reset_temporal()
    cbz = AaaRenderConfig(gi_mode=10, train_steps=4, blind_zero=True, use_hwrt=True, profile_stages=False)
    for f in range(16):
        hbz, _ = eng.render_frame(po, lo, fov_deg=fo, seed=1000 + f, **cbz.as_kwargs())

    mse5 = tm_mse(h5, ref_o)
    ssim5 = tm_ssim(h5, ref_o)
    mse_ng = tm_mse(h5_ng, ref_o)
    msebz = tm_mse(hbz, ref_o)
    assert np.all(np.isfinite(h5)) and np.all(np.isfinite(h5_ng))
    assert mse5 < 0.005 and ssim5 > 0.85, f"OOD OBJ N-BSRF 5.0 failed: mse={mse5:.5f}, ssim={ssim5:.4f}"
    assert mse_ng < 0.006
    assert mse5 < msebz, f"N-BSRF 5.0 ({mse5:.5f}) failed to beat blind_zero ({msebz:.5f})"
