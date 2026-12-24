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
    ref7, _ = eng.render_pure_mc(p7, l7, fov_deg=f7, spp=256, max_bounces=8, seed=777)
    c7_hw = AaaRenderConfig(gi_mode=7, train_steps=4, ema_decay=0.86, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for f in range(16):
        hdr_hw, st_hw = eng.render_frame(p7, l7, fov_deg=f7, seed=800 + f, **c7_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_skipped"] > 0, "Expected Head 3 MLP_shad to skip confident interior sun rays"
    assert st_hw["diffuse_rays_skipped"] > 0

    eng.reset_cache(18000)
    eng.reset_temporal()
    cbz7 = AaaRenderConfig(gi_mode=7, train_steps=4, ema_decay=0.86, blind_zero=True, use_hwrt=True, use_shadow_head=False, profile_stages=False)
    for f in range(16):
        hbz7, _ = eng.render_frame(p7, l7, fov_deg=f7, seed=800 + f, **cbz7.as_kwargs())
    assert tm_mse(hdr_hw, ref7) < tm_mse(hbz7, ref7), "N-BSRF 3.0 failed to beat blind_zero on CrytekSponza"

    eng.set_preset("CrytekSponza", seed=18000, width=320, height=180, use_vk_hw_rt=False)
    c7_sw = AaaRenderConfig(gi_mode=7, train_steps=4, ema_decay=0.86, use_hwrt=False, use_shadow_head=True, profile_stages=False)
    for f in range(16):
        hdr_sw, st_sw = eng.render_frame(p7, l7, fov_deg=f7, seed=800 + f, **c7_sw.as_kwargs())
    assert tm_mse(hdr_hw, hdr_sw) < 0.002, "SW vs HWRT parity diverged on gi_mode=7"
    assert st_sw["shad_rays_skipped"] > 0

    # OOD arbitrary .obj/.mtl check on gi_mode=7 (open sunlit room has ~2e-5 direct-dominated MSE)
    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_o, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=128, max_bounces=8, seed=888)

    eng.reset_cache(42)
    eng.reset_temporal()
    for f in range(16):
        h7, _ = eng.render_frame(po, lo, fov_deg=fo, seed=700 + f, **c7_hw.as_kwargs())

    mse7 = tm_mse(h7, ref_o)
    ssim7 = tm_ssim(h7, ref_o)
    assert mse7 < 0.005 and ssim7 > 0.85, f"OOD OBJ N-BSRF 3.0 failed: mse={mse7:.5f}, ssim={ssim7:.4f}"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nbsrf_v35_hybrid_and_controls() -> None:
    """Verify N-BSRF 3.5 Hybrid (gi_mode=9) SW/HWRT parity, Head 3 shadow skipping, and blind_zero control."""
    from nlo.game_gi import TEST_SEEDS_EXP21, VAL_SEEDS_EXP21, build_stress_obj_room

    assert set(VAL_SEEDS_EXP21).isdisjoint(set(TEST_SEEDS_EXP21))

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=24000, width=320, height=180, use_vk_hw_rt=True)
    p9, l9, f9 = eng.default_camera()
    ref9, _ = eng.render_pure_mc(p9, l9, fov_deg=f9, spp=128, max_bounces=8, seed=777)
    c9_hw = AaaRenderConfig(gi_mode=9, train_steps=4, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_hw, st_hw = eng.render_frame(p9, l9, fov_deg=f9, seed=900 + f, **c9_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_skipped"] > 0, "Expected Head 3 MLP_shad to skip interior sun rays in gi_mode=9"
    assert st_hw["diffuse_rays_skipped"] > 0

    eng.reset_cache(24000)
    eng.reset_temporal()
    cbz9 = AaaRenderConfig(gi_mode=9, train_steps=4, blind_zero=True, use_hwrt=True, use_shadow_head=False, profile_stages=False)
    for f in range(12):
        hbz9, _ = eng.render_frame(p9, l9, fov_deg=f9, seed=900 + f, **cbz9.as_kwargs())
    assert tm_mse(hdr_hw, ref9) < tm_mse(hbz9, ref9), "N-BSRF 3.5 failed to beat blind_zero on CrytekSponza"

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

    mse9 = tm_mse(h9, ref_o)
    ssim9 = tm_ssim(h9, ref_o)
    assert mse9 < 0.005 and ssim9 > 0.85, f"OOD OBJ N-BSRF 3.5 failed: mse={mse9:.5}, ssim={ssim9:.4f}"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nbsrf_v5_neural_first_and_guiding() -> None:
    """Verify N-BSRF 5.0 Neural-First (gi_mode=10) SW/HWRT parity, sun-gated Head 2, guiding ablation, and OOD OBJ+blind_zero."""
    from nlo.game_gi import TEST_SEEDS_EXP22, VAL_SEEDS_EXP22, build_stress_obj_room

    assert set(VAL_SEEDS_EXP22).isdisjoint(set(TEST_SEEDS_EXP22))

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=27000, width=320, height=180, use_vk_hw_rt=True)
    p5, l5, f5 = eng.default_camera()
    ref5, _ = eng.render_pure_mc(p5, l5, fov_deg=f5, spp=128, max_bounces=8, seed=777)
    c5_hw = AaaRenderConfig(gi_mode=10, train_steps=4, use_hwrt=True, use_shadow_head=True, profile_stages=False)
    for f in range(12):
        hdr_hw, st_hw = eng.render_frame(p5, l5, fov_deg=f5, seed=1000 + f, **c5_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_skipped"] > 0, "Expected sun-gated Head 2 to skip interior sun rays in gi_mode=10"
    assert st_hw["diffuse_rays_skipped"] > 0

    eng.reset_cache(27000)
    eng.reset_temporal()
    cbz5 = AaaRenderConfig(gi_mode=10, train_steps=4, blind_zero=True, use_hwrt=True, use_shadow_head=False, profile_stages=False)
    for f in range(12):
        hbz5, _ = eng.render_frame(p5, l5, fov_deg=f5, seed=1000 + f, **cbz5.as_kwargs())
    assert tm_mse(hdr_hw, ref5) < tm_mse(hbz5, ref5), "N-BSRF 5.0 failed to beat blind_zero on CrytekSponza"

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

    mse5 = tm_mse(h5, ref_o)
    ssim5 = tm_ssim(h5, ref_o)
    mse_ng = tm_mse(h5_ng, ref_o)
    assert np.all(np.isfinite(h5)) and np.all(np.isfinite(h5_ng))
    assert mse5 < 0.005 and ssim5 > 0.85, f"OOD OBJ N-BSRF 5.0 failed: mse={mse5:.5}, ssim={ssim5:.4f}"
    assert mse_ng < 0.006


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_muller_nrc_svgf_and_botanical_atrium() -> None:
    """Verify faithful Müller-2021 4x64 Area-Spread NRC (gi_mode=11) SW/HWRT parity, BotanicalAtrium scene, and controls."""
    from nlo.game_gi import EXP23_FAMILIES, TEST_SEEDS_EXP22, TEST_SEEDS_EXP23, VAL_SEEDS_EXP22

    assert "BotanicalAtrium" in EXP23_FAMILIES and len(EXP23_FAMILIES) == 8
    assert set(TEST_SEEDS_EXP23).isdisjoint(set(VAL_SEEDS_EXP22))
    assert set(TEST_SEEDS_EXP23).isdisjoint(set(TEST_SEEDS_EXP22))

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("BotanicalAtrium", seed=28000, width=320, height=180, use_vk_hw_rt=True)
    pm, lm, fm = eng.default_camera()
    cm_hw = AaaRenderConfig(gi_mode=11, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, use_hwrt=True, profile_stages=False)
    for f in range(14):
        hdr_hw, st_hw = eng.render_frame(pm, lm, fov_deg=fm, seed=1100 + f, **cm_hw.as_kwargs())
    assert np.all(np.isfinite(hdr_hw)) and float(np.mean(hdr_hw)) > 0.05
    assert st_hw["shad_rays_traced"] == 0  # Exact ReSTIR/Sun shadow without Head 2

    eng.set_preset("BotanicalAtrium", seed=28000, width=320, height=180, use_vk_hw_rt=False)
    cm_sw = AaaRenderConfig(gi_mode=11, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, use_hwrt=False, profile_stages=False)
    for f in range(14):
        hdr_sw, _ = eng.render_frame(pm, lm, fov_deg=fm, seed=1100 + f, **cm_sw.as_kwargs())
    assert tm_mse(hdr_hw, hdr_sw) < 0.0025, "SW vs HWRT parity diverged on gi_mode=11"

    eng.reset_cache(28000)
    eng.reset_temporal()
    eng.set_preset("BotanicalAtrium", seed=28000, width=640, height=360, use_vk_hw_rt=True)
    pm, lm, fm = eng.default_camera()
    ref_b, _ = eng.render_pure_mc(pm, lm, fov_deg=fm, spp=512, max_bounces=8, seed=999)

    for f in range(16):
        h11, _ = eng.render_frame(pm, lm, fov_deg=fm, seed=1100 + f, **cm_hw.as_kwargs())

    eng.reset_cache(28000)
    eng.reset_temporal()
    cbz = AaaRenderConfig(gi_mode=11, train_steps=4, blind_zero=True, use_hwrt=True, profile_stages=False)
    for f in range(16):
        hbz, _ = eng.render_frame(pm, lm, fov_deg=fm, seed=1100 + f, **cbz.as_kwargs())

    mse11 = tm_mse(h11, ref_b)
    ssim11 = tm_ssim(h11, ref_b)
    msebz = tm_mse(hbz, ref_b)
    assert np.all(np.isfinite(h11)) and np.all(np.isfinite(ref_b))
    assert mse11 < 0.006 and ssim11 > 0.62, f"BotanicalAtrium Muller NRC failed: mse={mse11:.5f}, ssim={ssim11:.4f}"
    assert mse11 < msebz, f"Muller NRC ({mse11:.5f}) failed to beat blind_zero ({msebz:.5f})"


def test_pure_neural_and_pytorch_cuda_unet_parity() -> None:
    """Verify strict PyTorch <-> CUDA OfflineGenUNet forward parity (< 2e-3) and Option 1 PureNeural_Online."""
    import torch
    from nlo.game_gi import EXP24_FAMILIES, VAL_SEEDS_EXP24, TEST_SEEDS_EXP24
    from nlo.neural_recon import OfflineGenUNet, UNET_TOTAL_PARAMS

    assert "NordicFoundry" in EXP24_FAMILIES and len(EXP24_FAMILIES) == 9
    assert set(TEST_SEEDS_EXP24).isdisjoint(set(VAL_SEEDS_EXP24))

    rng = np.random.default_rng(20261216)
    torch.manual_seed(20261216)
    net = OfflineGenUNet().eval()
    flat_w = net.export_flat_weights()
    assert flat_w.shape == (UNET_TOTAL_PARAMS,)

    x_np = rng.uniform(0.0, 1.5, size=(24, 180, 320)).astype(np.float32)
    with torch.no_grad():
        y_torch = net(torch.from_numpy(x_np[None])).squeeze(0).cpu().numpy()

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("NordicFoundry", seed=30000, width=320, height=180, use_vk_hw_rt=True)
    eng.set_offline_unet_weights(flat_w)
    y_cuda = eng.run_unet_forward(x_np)
    max_diff = float(np.max(np.abs(y_torch - y_cuda)))
    mean_diff = float(np.mean(np.abs(y_torch - y_cuda)))
    assert max_diff < 2e-3 and mean_diff < 2e-4, f"PyTorch vs CUDA UNet parity failed: max={max_diff:.6f}, mean={mean_diff:.6f}"

    # Verify Option 1 PureNeural_Online (gi_mode=12, zero SVGF/TAA/CV) on CrytekSponza beats controls
    eng.set_preset("CrytekSponza", seed=29000, width=320, height=180, use_vk_hw_rt=True)
    pm, lm, fm = eng.default_camera()
    ref, _ = eng.render_pure_mc(pm, lm, fov_deg=fm, spp=256, max_bounces=6, seed=888)

    c12 = AaaRenderConfig(gi_mode=12, use_restir=False, use_svgf=False, train_steps=2, train_rays=2048, lr=0.015, ema_decay=0.88, use_hwrt=True, profile_stages=False)
    for f in range(16):
        h12, st12 = eng.render_frame(pm, lm, fov_deg=fm, seed=1200 + f, **c12.as_kwargs())
    assert int(st12["diffuse_rays_traced"] + st12["glossy_rays_traced"]) <= (320 // 4) * (180 // 4)

    eng.reset_cache(29000)
    eng.reset_temporal()
    cu = AaaRenderConfig(gi_mode=12, use_restir=False, use_svgf=False, use_nrc=False, train_steps=0, use_hwrt=True, profile_stages=False)
    for f in range(16):
        h_untrained, _ = eng.render_frame(pm, lm, fov_deg=fm, seed=1200 + f, **cu.as_kwargs())

    eng.reset_cache(29000)
    eng.reset_temporal()
    cbz = AaaRenderConfig(gi_mode=12, use_restir=False, use_svgf=False, train_steps=2, blind_zero=True, use_hwrt=True, profile_stages=False)
    for f in range(16):
        h_bz, _ = eng.render_frame(pm, lm, fov_deg=fm, seed=1200 + f, **cbz.as_kwargs())

    m12, mu, mb = tm_mse(h12, ref), tm_mse(h_untrained, ref), tm_mse(h_bz, ref)
    assert np.all(np.isfinite(h12)) and m12 < mu and m12 < mb, f"PureNeural_Online failed controls: m12={m12:.5f}, mu={mu:.5f}, mb={mb:.5f}"

    # Verify capture_offline_unet_sample on disjoint SyntheticTrainRoom
    eng.set_preset("SyntheticTrainRoom", seed=70001, width=320, height=180, use_vk_hw_rt=True)
    ps, ls, fs = eng.default_camera()
    u_in, aux10, gt = eng.capture_offline_unet_sample(ps, ls, fov_deg=fs, gi_mode=13, seed=70001, spp=32)
    assert u_in.shape == (24, 180, 320) and aux10.shape == (10, 180, 320) and gt.shape == (180, 320, 3)
    assert np.all(np.isfinite(u_in)) and np.all(np.isfinite(gt))


def test_neural_pt_wmma_parity_and_controls() -> None:
    """Verify NeuralReconWMMA PyTorch <-> CUDA FP16 parity, gi_mode=15 ray/probe toggles, and CathedralVault."""
    import torch
    from nlo.game_gi import EXP25_FAMILIES, VAL_SEEDS_EXP25, TEST_SEEDS_EXP25, OFFLINE_VAL_SEEDS_EXP25
    from nlo.neural_recon_wmma import NeuralReconWMMA, NRW_TOTAL_PARAMS

    assert "CathedralVault" in EXP25_FAMILIES and len(EXP25_FAMILIES) == 10
    assert set(TEST_SEEDS_EXP25).isdisjoint(set(VAL_SEEDS_EXP25))
    assert len(VAL_SEEDS_EXP25) >= 20 and len(TEST_SEEDS_EXP25) >= 20 and len(OFFLINE_VAL_SEEDS_EXP25) >= 20

    rng = np.random.default_rng(20261217)
    torch.manual_seed(20261217)
    net = NeuralReconWMMA().eval()
    flat_w = net.export_flat_weights()
    assert flat_w.shape == (NRW_TOTAL_PARAMS,)

    w, h = 320, 192
    pix24 = rng.uniform(0.0, 1.2, size=(24, h, w)).astype(np.float32)
    h_prev = rng.uniform(-0.8, 0.8, size=(16, h // 2, w // 2)).astype(np.float32)
    with torch.no_grad():
        raw8_t, hcurr_t = net(torch.from_numpy(pix24[None]), torch.from_numpy(h_prev[None]))
        raw8_pt = raw8_t.squeeze(0).cpu().numpy()
        hcurr_pt = hcurr_t.squeeze(0).cpu().numpy()

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CathedralVault", seed=33000, width=w, height=h, use_vk_hw_rt=True)
    eng.set_wmma_unet_weights(flat_w)
    raw8_cu, hcurr_cu = eng.run_wmma_unet_forward(pix24, h_prev)
    max_r = float(np.max(np.abs(raw8_pt - raw8_cu)))
    mean_r = float(np.mean(np.abs(raw8_pt - raw8_cu)))
    max_h = float(np.max(np.abs(hcurr_pt - hcurr_cu)))
    assert max_r < 2e-2 and mean_r < 3e-3, f"WMMA raw8 parity failed: max={max_r:.6f}, mean={mean_r:.6f}"
    assert max_h < 2e-2, f"WMMA h_curr parity failed: max={max_h:.6f}"

    # Verify gi_mode=15 (NeuralPT_WMMA) speculative ray & NeuralField toggles
    eng.set_preset("CrytekSponza", seed=32000, width=w, height=h, use_vk_hw_rt=True)
    pm, lm, fm = eng.default_camera()
    c15_spec = AaaRenderConfig(
        gi_mode=15, use_restir=False, use_svgf=False, use_nrc=True, dual_lobe=True,
        train_steps=3, train_rays=2048, lr=0.008, ema_decay=0.985, use_hwrt=True, profile_stages=False,
    )
    h_spec, st_spec = eng.render_frame(pm, lm, fov_deg=fm, seed=1500, **c15_spec.as_kwargs())
    c15_nospec = AaaRenderConfig(
        gi_mode=15, use_restir=False, use_svgf=False, use_nrc=True, dual_lobe=False,
        train_steps=3, train_rays=2048, lr=0.008, ema_decay=0.985, use_hwrt=True, profile_stages=False,
    )
    h_nospec, st_nospec = eng.render_frame(pm, lm, fov_deg=fm, seed=1501, **c15_nospec.as_kwargs())
    assert int(st_spec["diffuse_rays_traced"]) > 0
    assert int(st_nospec["glossy_rays_traced"]) == 0
    assert np.all(np.isfinite(h_spec)) and np.all(np.isfinite(h_nospec))

    # Verify capture_wmma_unet_sample on SyntheticTrainWorld
    eng.set_preset("SyntheticTrainWorld", seed=75001, width=w, height=h, use_vk_hw_rt=True)
    ps, ls, fs = eng.default_camera()
    p24, aux16, widx, gt = eng.capture_wmma_unet_sample(ps, ls, fov_deg=fs, seed=75001, spp=32)
    assert p24.shape == (24, h, w) and aux16.shape == (16, h, w)
    assert widx.shape == (h // 2, w // 2) and gt.shape == (h, w, 3)
    assert np.all(np.isfinite(p24)) and np.all(np.isfinite(aux16)) and np.all(np.isfinite(gt))


def test_neural_pt_res_parity_and_controls() -> None:
    """Verify NeuralReconWMMA2 2-frame PyTorch <-> CUDA end-to-end HDR parity, CyberHallPBR chroma, and controls."""
    import torch
    from nlo.game_gi import aces_tonemap, camera_sweep_frames
    from nlo.neural_recon_wmma2 import NeuralReconWMMA2, NRW2_TOTAL_PARAMS, decode_wmma2_hdr

    torch.manual_seed(20261218)
    net = NeuralReconWMMA2().eval()
    flat_w = net.export_flat_weights()
    assert flat_w.shape == (NRW2_TOTAL_PARAMS,)

    w, h = 320, 192
    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("SyntheticTrainWorld", seed=75009, width=w, height=h, use_vk_hw_rt=True)
    eng.set_wmma2_unet_weights(flat_w)
    bp, bl, bf = eng.default_camera()
    sweep = camera_sweep_frames(bp, bl, bf, n_frames=2)

    c16 = AaaRenderConfig(
        gi_mode=16, use_restir=False, use_svgf=False, use_nrc=True, dual_lobe=True,
        train_steps=2, train_rays=2048, lr=0.014, ema_decay=0.97, use_hwrt=True, profile_stages=False,
    )
    eng.reset_temporal()
    eng.reset_cache(75009)
    cp0, cl0, cf0 = sweep[0]
    p24_0, aux39_0, wf0, swf0, wh2_0, _ = eng.capture_wmma2_unet_sample(
        cp0, cl0, fov_deg=cf0, gi_mode=16, train_steps=2, train_rays=2048, lr=0.014, ema_decay=0.97, seed=9001, spp=4
    )
    cp1, cl1, cf1 = sweep[1]
    p24_1, aux39_1, wf1, swf1, wh2_1, _ = eng.capture_wmma2_unet_sample(
        cp1, cl1, fov_deg=cf1, gi_mode=16, train_steps=2, train_rays=2048, lr=0.014, ema_decay=0.97, seed=9002, spp=4
    )
    assert p24_0.shape == (24, h, w) and aux39_0.shape == (39, h, w)
    assert wf0.shape == (h, w) and swf0.shape == (h, w) and wh2_0.shape == (h // 2, w // 2)

    # Re-run exact same 2-frame CUDA render to obtain CUDA HDR outputs bit-for-bit
    eng.reset_temporal()
    eng.reset_cache(75009)
    h0_cu, _ = eng.render_frame(cp0, cl0, fov_deg=cf0, seed=9001, **c16.as_kwargs())
    h1_cu, st1 = eng.render_frame(cp1, cl1, fov_deg=cf1, seed=9002, **c16.as_kwargs())

    with torch.no_grad():
        zeros_s = torch.zeros((1, 3, h, w), dtype=torch.float32)
        h_zero = torch.zeros((1, 16, h // 2, w // 2), dtype=torch.float32)
        head0, hcurr0 = net.forward_head48(torch.from_numpy(p24_0[None]), h_zero)
        hdr0_pt, state0 = decode_wmma2_hdr(
            head0, torch.from_numpy(aux39_0[None]),
            zeros_s, zeros_s, zeros_s, zeros_s,
            torch.from_numpy(wf0[None]).long().reshape(1, h * w),
            torch.from_numpy(swf0[None]).long().reshape(1, h * w),
        )
        # Warp hidden state cleanly for frame 1 using wh2_1
        wh2_t = torch.from_numpy(wh2_1[None]).long().reshape(1, (h // 2) * (w // 2))
        v_h2 = (wh2_t >= 0).reshape(1, 1, h // 2, w // 2)
        safe_h2 = torch.clamp(wh2_t, min=0).unsqueeze(1).expand(1, 16, (h // 2) * (w // 2))
        hprev1 = torch.where(v_h2, torch.gather(hcurr0.reshape(1, 16, -1), 2, safe_h2).reshape(1, 16, h // 2, w // 2), torch.zeros_like(hcurr0))

        # Check live pix24[15:18] reconstruction vs captured p24_1[15:18]
        wf1_t = torch.from_numpy(wf1[None]).long().reshape(1, h * w)
        v_wf1 = (wf1_t >= 0).reshape(1, 1, h, w)
        safe_wf1 = torch.clamp(wf1_t, min=0).unsqueeze(1).expand(1, 3, h * w)
        id_prev_w = torch.where(v_wf1, torch.gather(state0["ind_d"].reshape(1, 3, h * w), 2, safe_wf1).reshape(1, 3, h, w), zeros_s)
        p24_1_t = torch.from_numpy(p24_1[None]).clone()
        p24_1_t[:, 15:18] = torch.where(v_wf1, torch.log1p(id_prev_w.clamp(min=0.0)), torch.zeros_like(id_prev_w))

        head1, _ = net.forward_head48(p24_1_t, hprev1)
        hdr1_pt, _ = decode_wmma2_hdr(
            head1, torch.from_numpy(aux39_1[None]),
            state0["dir_d"], state0["dir_s"], state0["ind_d"], state0["spec"],
            wf1_t, torch.from_numpy(swf1[None]).long().reshape(1, h * w),
        )
        h0_pt_np = hdr0_pt.squeeze(0).permute(1, 2, 0).numpy()
        h1_pt_np = hdr1_pt.squeeze(0).permute(1, 2, 0).numpy()
    tm0_pt = h0_pt_np / (1.0 + np.maximum(h0_pt_np, 0.0))
    tm1_pt = h1_pt_np / (1.0 + np.maximum(h1_pt_np, 0.0))
    tm0_cu = h0_cu / (1.0 + np.maximum(h0_cu, 0.0))
    tm1_cu = h1_cu / (1.0 + np.maximum(h1_cu, 0.0))
    hdr_diff0 = float(np.mean(np.abs(h0_pt_np - h0_cu)))
    hdr_diff1 = float(np.mean(np.abs(h1_pt_np - h1_cu)))
    diff0 = float(np.mean(np.abs(tm0_pt - tm0_cu)))
    diff1 = float(np.mean(np.abs(tm1_pt - tm1_cu)))
    assert hdr_diff0 < 1e-4 and diff0 < 1e-4, f"Frame-0 end-to-end WMMA2 parity failed: hdr={hdr_diff0:.6f}, tm={diff0:.6f}"
    assert hdr_diff1 < 2e-4 and diff1 < 2e-4, f"Frame-1 end-to-end WMMA2 parity failed: hdr={hdr_diff1:.6f}, tm={diff1:.6f}"
    assert int(st1["diffuse_rays_traced"]) >= (w * h) // 10, "Expected >=1/9 diffuse probes"

    # Verify saturated neon chroma preservation on CyberHallPBR & Blind/NoSpec controls
    eng.set_preset("CyberHallPBR", seed=32005, width=w, height=h, use_vk_hw_rt=True)
    pc, lc, fc = eng.default_camera()
    hc, _ = eng.render_frame(pc, lc, fov_deg=fc, seed=1600, **c16.as_kwargs())
    chroma = float(np.mean(np.max(hc, axis=-1) - np.min(hc, axis=-1)))
    assert chroma > 0.12, f"Expected vibrant RGB neon chroma on CyberHallPBR, got {chroma:.4f}"
    c16_blind = AaaRenderConfig(
        gi_mode=16, use_restir=False, use_svgf=False, use_nrc=True, dual_lobe=True,
        blind_zero=True, train_steps=2, train_rays=2048, lr=0.014, ema_decay=0.97, use_hwrt=True, profile_stages=False,
    )
    hb, _ = eng.render_frame(pc, lc, fov_deg=fc, seed=1601, **c16_blind.as_kwargs())
    tc = np.maximum(hc, 0.0) / (1.0 + np.maximum(hc, 0.0))
    tb = np.maximum(hb, 0.0) / (1.0 + np.maximum(hb, 0.0))
    assert float(np.mean(np.abs(tc - tb))) > 0.10, "BlindZero failed to degrade output"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_zerodata_n2n_kpn_and_reblur_controls() -> None:
    """Verify ZeroData_N2N_KPN (gi_mode=17) SW/HWRT parity, CyberHallPBR chroma, active KPN data path, and null controls."""
    from nlo.game_gi import build_stress_obj_room, camera_sweep_frames

    w, h = 640, 360
    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=27000, width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    sweep = camera_sweep_frames(p0, l0, f0, n_frames=12, dx=0.10, dz=0.04)
    fp, fl, ff = sweep[-1]
    eng.animate_scene((len(sweep) - 1) * 0.05)
    ref, _ = eng.render_pure_mc(fp, fl, fov_deg=ff, spp=256, max_bounces=8, seed=777)
    eng.animate_scene(0.0)

    c17 = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.90, profile_stages=False,
    )
    eng.reset_cache(27000)
    eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sweep):
        eng.animate_scene(fi * 0.05)
        h_kpn, st_hw = eng.render_frame(cp, cl, fov_deg=cf, seed=1700 + fi, **c17.as_kwargs())
    assert np.all(np.isfinite(h_kpn)) and float(np.mean(h_kpn)) > 0.05 and float(np.max(h_kpn)) < 200.0
    assert st_hw["diffuse_rays_traced"] > 0

    # Ablation: ZeroData_ReBLUR_Fixed (unc_mode=1, ctrl=1.0 -> proves KPN weights modify the output!)
    c17_fix = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=1, tau_unc=0.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.90, profile_stages=False,
    )
    eng.reset_cache(27000)
    eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sweep):
        eng.animate_scene(fi * 0.05)
        h_fix, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=1700 + fi, **c17_fix.as_kwargs())
    assert np.all(np.isfinite(h_fix))
    kpn_delta = float(np.mean(np.abs(h_kpn - h_fix)))
    assert kpn_delta > 1e-4, f"Online KPN is disconnected from output (delta={kpn_delta:.6f})"

    # Null_Untrained_KPN (unc_mode=2 + randomized KPN outputs, 0 KPN training)
    c17_untr = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=2, tau_unc=0.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.90, profile_stages=False,
    )
    eng.reset_cache(27000)
    eng.reset_temporal()
    eng.randomize_kpn_weights(27999)
    for fi, (cp, cl, cf) in enumerate(sweep):
        eng.animate_scene(fi * 0.05)
        h_untr, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=1700 + fi, **c17_untr.as_kwargs())
    assert np.all(np.isfinite(h_untr))
    assert float(np.mean(np.abs(h_kpn - h_untr))) > 1e-4, "Untrained randomized KPN failed to differ from online-trained KPN"

    # Null_UniformKernel (unc_mode=3) & Null_BlindZero_KPN
    c17_uni = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=3, tau_unc=0.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.90, profile_stages=False,
    )
    eng.reset_cache(27000)
    eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sweep):
        eng.animate_scene(fi * 0.05)
        h_uni, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=1700 + fi, **c17_uni.as_kwargs())

    c17_bz = AaaRenderConfig(
        gi_mode=17, use_hwrt=True, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
        blind_zero=True, train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.90, profile_stages=False,
    )
    eng.reset_cache(27000)
    eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sweep):
        eng.animate_scene(fi * 0.05)
        h_bz, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=1700 + fi, **c17_bz.as_kwargs())

    assert tm_mse(h_kpn, ref) < tm_mse(h_uni, ref), "ZeroData_N2N_KPN failed to beat Null_UniformKernel in MSE"
    assert tm_ssim(h_kpn, ref) > tm_ssim(h_uni, ref), "ZeroData_N2N_KPN failed to beat Null_UniformKernel in SSIM"
    assert tm_mse(h_kpn, ref) < tm_mse(h_bz, ref), "ZeroData_N2N_KPN failed to beat Null_BlindZero_KPN"

    # SW vs HWRT parity
    eng.set_preset("CrytekSponza", seed=27000, width=w, height=h, use_vk_hw_rt=False)
    c17_sw = AaaRenderConfig(
        gi_mode=17, use_hwrt=False, use_shadow_head=False, unc_mode=0, tau_unc=0.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.90, profile_stages=False,
    )
    eng.reset_cache(27000)
    eng.reset_temporal()
    for fi, (cp, cl, cf) in enumerate(sweep):
        eng.animate_scene(fi * 0.05)
        h_sw, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=1700 + fi, **c17_sw.as_kwargs())
    assert tm_mse(h_kpn, h_sw) < 0.0025, f"SW vs HWRT parity diverged on gi_mode=17: {tm_mse(h_kpn, h_sw):.6f}"

    # CyberHallPBR neon chroma + OOD OBJ check
    eng.set_preset("CyberHallPBR", seed=32005, width=w, height=h, use_vk_hw_rt=True)
    pc, lc, fc = eng.default_camera()
    for fi in range(6):
        hc, _ = eng.render_frame(pc, lc, fov_deg=fc, seed=1750 + fi, **c17.as_kwargs())
    chroma = float(np.mean(np.max(hc, axis=-1) - np.min(hc, axis=-1)))
    assert np.all(np.isfinite(hc)) and chroma > 0.12, f"Expected vibrant RGB neon chroma on CyberHallPBR, got {chroma:.4f}"

    obj_txt, mtl_txt = build_stress_obj_room()
    eng.load_obj_str(obj_txt, mtl_txt, width=640, height=360, seed=42, use_vk_hw_rt=True)
    eng.set_env_sun([0.45, 0.72, 0.52], [280.0, 220.0, 150.0], 0.9985)
    po, lo, fo = eng.default_camera()
    ref_o, _ = eng.render_pure_mc(po, lo, fov_deg=fo, spp=128, max_bounces=8, seed=888)
    for fi in range(16):
        ho, _ = eng.render_frame(po, lo, fov_deg=fo, seed=1800 + fi, **c17.as_kwargs())
    assert np.all(np.isfinite(ho)) and tm_mse(ho, ref_o) < 0.005 and tm_ssim(ho, ref_o) > 0.85


def test_nbsrf6_sh2_cv_replay_and_ec_reblur() -> None:
    """Verify exp_028 N-BSRF 6.0 (gi_mode=18): Funk-Hecke SH2 integral, SW/HWRT parity, controls, and energy ratio."""
    from nlo.game_gi import camera_sweep_frames

    # 1. Independent MC verification of exact Funk-Hecke clamped-cosine weights for all 9 SH2 basis functions
    rng = np.random.default_rng(20261220)
    for n_raw in ([0.0, 1.0, 0.0], [0.35, 0.82, -0.45], [-0.7, 0.2, 0.68]):
        n = np.array(n_raw, dtype=np.float64)
        n /= np.linalg.norm(n)
        up = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t = np.cross(up, n); t /= np.linalg.norm(t)
        b = np.cross(n, t)
        u1 = rng.random(200_000)
        u2 = rng.random(200_000)
        r = np.sqrt(u1)
        z = np.sqrt(np.maximum(1.0 - u1, 0.0))
        phi = 2.0 * np.pi * u2
        w = (r * np.cos(phi))[:, None] * t + (r * np.sin(phi))[:, None] * b + z[:, None] * n
        x, y, zz = w[:, 0], w[:, 1], w[:, 2]
        basis = np.stack([np.ones_like(x), x, y, zz, x * y, y * zz, x * zz, x * x - y * y, 3.0 * zz * zz - 1.0], axis=1)
        mc_avg = basis.mean(axis=0)
        nx, ny, nz = n
        exact = np.array([
            1.0,
            (2.0 / 3.0) * nx, (2.0 / 3.0) * ny, (2.0 / 3.0) * nz,
            0.25 * (nx * ny), 0.25 * (ny * nz), 0.25 * (nx * nz),
            0.25 * (nx * nx - ny * ny), 0.25 * (3.0 * nz * nz - 1.0),
        ])
        max_err = float(np.max(np.abs(mc_avg - exact)))
        assert max_err < 5e-3, f"SH2 Funk-Hecke mismatch for n={n}: max_err={max_err:.5f}"

    # 2. Live CUDA/HWRT convergence, null controls, energy conservation, SW/HWRT parity & all ablation modes
    w, h = 640, 360
    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("CrytekSponza", seed=28000, width=w, height=h, use_vk_hw_rt=True)
    p0, l0, f0 = eng.default_camera()
    sweep = camera_sweep_frames(p0, l0, f0, n_frames=12, dx=0.14, dz=0.06)
    eng.animate_scene(11 * 0.05)
    ref, _ = eng.render_pure_mc(sweep[-1][0], sweep[-1][1], fov_deg=sweep[-1][2], spp=128, max_bounces=6, use_alias_table=True, seed=38000)
    eng.animate_scene(0.0)

    def run_mode(unc_mode: int, use_hwrt: bool = True, use_svgf: bool = True, blind_zero: bool = False, train_steps: int = 8) -> np.ndarray:
        cfg = AaaRenderConfig(
            gi_mode=18, use_hwrt=use_hwrt, use_shadow_head=False, use_svgf=use_svgf,
            unc_mode=unc_mode, blind_zero=blind_zero, train_steps=train_steps,
            train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        )
        eng.reset_cache(28000)
        eng.reset_temporal()
        for fi, (cp, cl, cf) in enumerate(sweep):
            eng.animate_scene(fi * 0.05)
            out, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=2800 + fi, **cfg.as_kwargs())
        return out

    h_sh2 = run_mode(0)
    h_sh0 = run_mode(1)
    h_sh1 = run_mode(2)
    h_nor = run_mode(3, train_steps=4)
    h_old = run_mode(4)
    h_raw = run_mode(5, use_svgf=False)
    h_unt = run_mode(6)
    h_bz  = run_mode(0, blind_zero=True)
    h_r0  = run_mode(7, use_svgf=False)

    for tag, arr in [
        ("sh2", h_sh2), ("sh0", h_sh0), ("sh1", h_sh1), ("norep", h_nor),
        ("old_rb", h_old), ("raw2", h_raw), ("raw0", h_r0), ("unt", h_unt), ("bz", h_bz),
    ]:
        assert np.all(np.isfinite(arr)), f"Non-finite output in gi_mode=18 {tag}"

    assert tm_mse(h_sh2, ref) < tm_mse(h_unt, ref), "NBSRF6_SH2_EC failed to beat Null_Untrained_V6"
    assert tm_mse(h_sh2, ref) < tm_mse(h_bz, ref), "NBSRF6_SH2_EC failed to beat Null_BlindZero_V6"
    assert float(h_sh2.mean()) >= float(h_old.mean()) * 0.99, (
        f"Energy-conserving ReBLUR ({h_sh2.mean():.4f}) lost mean luminance vs OldReBLUR ({h_old.mean():.4f})"
    )

    eng.set_preset("CrytekSponza", seed=28000, width=w, height=h, use_vk_hw_rt=False)
    h_sw = run_mode(0, use_hwrt=False)
    assert tm_mse(h_sh2, h_sw) < 0.0025, f"SW vs HWRT parity diverged on gi_mode=18: {tm_mse(h_sh2, h_sw):.6f}"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_kpcn_wmma_parity_and_controls() -> None:
    """Verify exp_031 KPCN-WMMA (gi_mode=19): PyTorch<->CUDA FP16 WMMA parity, exact convex preservation, SW/HWRT parity & controls."""
    import torch
    from nlo.game_gi import camera_sweep_frames
    from nlo.kpcn_wmma import KPCN_TOTAL_PARAMS, KpcnWmmaNet, kpcn_apply_differentiable

    # 1. Exact convex energy preservation (constant irradiance stays EXACTLY constant!)
    rng_t = torch.Generator().manual_seed(31)
    ctrl_rand = torch.randn(1, 28, 16, 16, generator=rng_t) * 2.0
    const_d = torch.full((1, 3, 16, 16), 0.73)
    const_s = torch.full((1, 3, 16, 16), 0.41)
    const_r = torch.full((1, 3, 16, 16), 1.25)
    pos_t = torch.zeros(1, 4, 16, 16)
    pos_t[:, 3] = 2.0
    norm_r = torch.zeros(1, 4, 16, 16)
    norm_r[:, 1] = 1.0
    norm_r[:, 3] = 0.35
    mat_id = torch.ones(1, 1, 16, 16)
    vd = torch.ones(1, 1, 16, 16)
    d_o, s_o, r_o, _, _, _ = kpcn_apply_differentiable(
        ctrl_rand, const_d, const_s, const_r, const_d, const_s, const_r, vd, vd, pos_t, norm_r, mat_id
    )
    assert float((d_o - const_d).abs().max()) < 1e-5
    assert float((s_o - const_s).abs().max()) < 1e-5
    assert float((r_o - const_r).abs().max()) < 1e-5

    # 2. Exact PyTorch <-> CUDA FP16 WMMA forward parity
    w, h = 128, 96
    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("BunnyTeapotGallery", seed=31000, width=w, height=h, use_vk_hw_rt=True)
    net = KpcnWmmaNet().eval()
    wts = net.export_flat_weights()
    assert wts.size == KPCN_TOTAL_PARAMS == 65648
    eng.set_kpcn_weights(wts)
    pix24 = torch.randn(1, 24, h, w, generator=rng_t) * 0.5
    h_prev = torch.randn(1, 16, h // 2, w // 2, generator=rng_t) * 0.3
    with torch.no_grad():
        c_pt, h_pt = net(pix24, h_prev)
    c_cu, h_cu = eng.run_kpcn_forward(pix24[0].numpy().copy(), h_prev[0].numpy().copy())
    c_err = float(np.max(np.abs(c_pt[0].numpy() - c_cu)))
    h_err = float(np.max(np.abs(h_pt[0].numpy() - h_cu)))
    assert c_err < 2e-2, f"KPCN CUDA vs PyTorch ctrl28 max error too high: {c_err:.5f}"
    assert h_err < 2e-2, f"KPCN CUDA vs PyTorch h_curr max error too high: {h_err:.5f}"

    # 3. Live HWRT vs SW parity + uniform/blind controls + finite bounded HDR
    w2, h2 = 320, 180
    eng.set_preset("CrytekSponza", seed=31001, width=w2, height=h2, use_vk_hw_rt=True)
    eng.set_kpcn_weights(wts)
    p0, l0, f0 = eng.default_camera()
    sweep = camera_sweep_frames(p0, l0, f0, n_frames=6, dx=0.10, dz=0.04)

    def run19(unc_mode: int = 0, use_hwrt: bool = True, blind_zero: bool = False) -> np.ndarray:
        cfg = AaaRenderConfig(
            gi_mode=19, use_hwrt=use_hwrt, use_shadow_head=False, dual_lobe=True,
            unc_mode=unc_mode, blind_zero=blind_zero, tau_unc=0.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=False,
        )
        eng.reset_cache(31001)
        eng.reset_temporal()
        for fi, (cp, cl, cf) in enumerate(sweep):
            eng.animate_scene(fi * 0.05)
            out, _ = eng.render_frame(cp, cl, fov_deg=cf, seed=3100 + fi, **cfg.as_kwargs())
        return out

    o_hw = run19(0, True, False)
    o_uni = run19(1, True, False)
    o_bz = run19(0, True, True)
    assert np.all(np.isfinite(o_hw)) and np.all(np.isfinite(o_uni)) and np.all(np.isfinite(o_bz))
    assert float(np.mean(o_hw)) > 0.05 and float(np.max(o_hw)) < 200.0
    assert float(np.mean(np.abs(o_hw - o_uni))) > 1e-4, "KPCN weights disconnected from output vs uniform null"
    assert float(np.mean(np.abs(o_hw - o_bz))) > 1e-4, "KPCN blind_zero failed to alter output"

    eng.set_preset("CrytekSponza", seed=31001, width=w2, height=h2, use_vk_hw_rt=False)
    eng.set_kpcn_weights(wts)
    o_sw = run19(0, False, False)
    assert tm_mse(o_hw, o_sw) < 0.004, f"KPCN SW vs HWRT parity diverged: {tm_mse(o_hw, o_sw):.6f}"


@pytest.mark.skipif(not HAS_AAA, reason="nlo_rs RustAaaGiEngine not installed")
def test_nedo_flux_invariants_and_parity() -> None:
    """Verify exp_037 NeDO flux solver Falsifier-5 invariants on exact sm_86 production CUDA kernels."""
    from nlo.game_gi import camera_sweep_frames

    eng = nlo_rs.RustAaaGiEngine(0)
    eng.set_preset("BunnyTeapotGallery", seed=37000, width=320, height=180, use_vk_hw_rt=True)

    # 1. Mathematical invariants across cap_mode in {0, 1}, node_mode in {0, 1, 2}, use_rbar in {False, True}
    for cap_mode, node_mode, use_rbar in [
        (0, 1, False),
        (1, 1, False),
        (0, 0, True),
        (1, 0, True),
        (0, 2, False),
        (1, 2, False),
    ]:
        inv = eng.nedo_audit_invariants(cap_mode=cap_mode, node_mode=node_mode, use_rbar=use_rbar, seed=37 + cap_mode * 7 + node_mode)
        assert inv["sym_err"] <= 1e-6, f"symmetry failed ({cap_mode},{node_mode},{use_rbar}): {inv}"
        assert inv["max_prin_viol"] <= 1e-5, f"max principle failed ({cap_mode},{node_mode},{use_rbar}): {inv}"
        assert inv["cons_err"] <= 1e-5, f"conservation failed ({cap_mode},{node_mode},{use_rbar}): {inv}"
        assert inv["init_parity_err"] <= 1e-6, f"init parity failed ({cap_mode},{node_mode},{use_rbar}): {inv}"
        assert inv["max_rel_fd"] <= 1e-2, f"FD gradient parity failed ({cap_mode},{node_mode},{use_rbar}): {inv}"

    # 2. Live render smoke & Phase 1 unc_mode=9 regression + HWRT/SW parity + timers
    p0, l0, f0 = eng.default_camera()
    sweep = camera_sweep_frames(p0, l0, f0, n_frames=6, dx=0.10, dz=0.04)

    def run_u(unc_mode: int, use_hwrt: bool = True, blind_zero: bool = False):
        cfg = AaaRenderConfig(
            gi_mode=19, use_hwrt=use_hwrt, use_shadow_head=False, dual_lobe=True,
            unc_mode=unc_mode, blind_zero=blind_zero, tau_unc=1.0,
            train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86, profile_stages=True,
        )
        eng.reset_cache(37000)
        eng.reset_temporal()
        eng.configure_nedo(node_mode=1, cap_mode=0, n_tiles=4, lr=0.01, eps=0.05, seed=37000)
        for fi, (cp, cl, cf) in enumerate(sweep):
            eng.animate_scene(fi * 0.05)
            out, st = eng.render_frame(cp, cl, fov_deg=cf, seed=3700 + fi, **cfg.as_kwargs())
        return out, st

    o9, st9 = run_u(9, True, False)
    o10, st10 = run_u(10, True, False)
    o11, _ = run_u(11, True, False)
    o12, _ = run_u(12, True, False)
    o_bz, _ = run_u(10, True, True)
    for tag, arr in [("u9", o9), ("u10", o10), ("u11", o11), ("u12", o12), ("bz", o_bz)]:
        assert np.all(np.isfinite(arr)) and float(np.mean(arr)) > 0.03, f"Bad output in {tag}: mean={np.mean(arr)}"
    assert st9["solver_ms"] > 0.0 and st10["solver_ms"] > 0.0 and st10["gpu_only_ms"] > 0.0
    assert float(np.mean(np.abs(o10 - o_bz))) > 1e-4, "NeDO blind_zero failed to alter output"





