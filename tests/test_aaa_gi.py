"""End-to-end Python tests for AAA TLAS/BLAS + PBR + Skinned LBS + FP16 WMMA + SplitLobe + Vulkan HW RT."""

import numpy as np
import pytest

from nlo.game_gi import AAA_FAMILIES, AaaRenderConfig, TEST_SEEDS_AAA, VAL_SEEDS_AAA, tm_mse, tm_ssim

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
    # 1. TexturedVilla high-SSIM PBR check
    eng.set_preset("TexturedVilla", seed=10000, width=320, height=180)
    pv, lv, fv = eng.default_camera()
    ref_v, _ = eng.render_pure_mc(pv, lv, fov_deg=fv, spp=128, max_bounces=6, seed=777)
    cfg_v = AaaRenderConfig(gi_mode=2, train_steps=2, profile_stages=False)
    for f in range(16):
        hdr_v, _ = eng.render_frame(pv, lv, fov_deg=fv, seed=300 + f, **cfg_v.as_kwargs())
    assert tm_ssim(hdr_v, ref_v) > 0.65, f"TexturedVilla SSIM too low: {tm_ssim(hdr_v, ref_v):.4f}"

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
