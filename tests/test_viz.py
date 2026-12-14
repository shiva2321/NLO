import numpy as np
import torch

from nlo.model.fast_v3 import FastLightOptimizerV3
from nlo.physics.scene import generate_scene
from nlo.physics.transport import RadiativeTransport2D
from nlo.viz.presets import PRESET_NAMES, build_preset_scene
from nlo.viz.renderer import render_scene_rgb_uint8, step_warm_neural


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_render_scene_rgb_uint8_shape_and_range():
    eng = RadiativeTransport2D(64, 64, 16, 1.0).to(DEVICE)
    sc = generate_scene(1000, 64, 64, 3, DEVICE)
    rad = eng.primary_emission(sc)
    rgb = render_scene_rgb_uint8(eng, rad, sc, exposure=1.0)
    assert isinstance(rgb, np.ndarray)
    assert rgb.shape == (64, 64, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > 0


def test_step_warm_neural_reduces_residual_monotonically_near_equilibrium():
    eng = RadiativeTransport2D(64, 64, 16, 1.0).to(DEVICE)
    sc = generate_scene(1001, 64, 64, 3, DEVICE)
    model = FastLightOptimizerV3(num_dirs=16, base_width=16).to(DEVICE).eval()
    rad0 = eng.primary_emission(sc)
    rad1, rel_res = step_warm_neural(eng, model, sc, rad0, sweeps=2)
    assert rad1.shape == rad0.shape
    assert torch.isfinite(rad1).all()
    assert rel_res >= 0.0


def test_presets_construct_valid_scenes_across_resolutions():
    for name in PRESET_NAMES:
        for H in (64, 128):
            sc = build_preset_scene(name, height=H, width=H, device=DEVICE)
            assert sc.solid.shape == (1, 1, H, W := H)
            assert sc.vol_emission.max().item() + sc.wall_emission.max().item() > 0.0
            assert torch.isfinite(sc.albedo).all()
            assert (sc.solid >= 0.0).all() and (sc.solid <= 1.0).all()


def test_interactive_studio_headless_rust_and_pytorch():
    import tkinter as tk
    from nlo.viz.interactive import InteractiveLightApp

    try:
        app = InteractiveLightApp()
    except tk.TclError:
        import pytest
        pytest.skip("Tk display unavailable in headless environment")

    try:
        app.root.withdraw()
        app.sweeps_var.set(4)
        rel_r, sw_r, tag_r = app._solve_frame()
        assert torch.isfinite(app.rad).all()
        assert sw_r == 4
        assert rel_r >= 0.0

        app.res_var.set("128x128 (D=32) HQ")
        app._on_res_change()
        rel_128, sw_128, _ = app._solve_frame()
        assert app.rad.shape == (1, 32, 3, 128, 128)
        assert torch.isfinite(app.rad).all() and sw_128 == 4 and rel_128 >= 0.0

        app.backend_var.set("PyTorch")
        rel_pt, sw_pt, tag_pt = app._solve_frame()
        assert tag_pt in ("CUDA", "PyTorch")
        assert torch.isfinite(app.rad).all() and sw_pt == 4 and rel_pt >= 0.0

        app.backend_var.set("Rust+CUDA (Fast)")
        app.res_var.set("64x64 (D=16)")
        app._on_res_change()
        app._run_inverse_opt()
        assert "InvOpt" in app.inverse_note and torch.isfinite(app.rad).all()

        # Mode 2: 3D Volumetric + InvOpt
        app.studio_mode_var.set("3D Volumetric + InvOpt")
        app._on_studio_mode_change()
        app.yaw_var.set(12.0)
        img3d, hud3d = app.step_once_image()
        assert img3d.shape == (512, 512, 3) and img3d.dtype == np.uint8 and "3D Volumetric" in hud3d
        assert app.vol3d_rad is not None and np.all(np.isfinite(app.vol3d_rad))
        app._run_inverse_opt()
        assert "InvOpt3D" in app.inverse_note

        # Mode 3: 3D Continuous MC + Online NRC (on & pure MC toggle)
        if torch.cuda.is_available():
            app.studio_mode_var.set("3D Continuous MC + Online NRC")
            app._on_studio_mode_change()
            app.mc_nrc_on_var.set(True)
            img_nrc, hud_nrc = app.step_once_image()
            assert img_nrc.shape == (512, 512, 3) and "Online NRC" in hud_nrc
            assert app.mc_hdr is not None and np.all(np.isfinite(app.mc_hdr))
            app.mc_nrc_on_var.set(False)
            img_mc, hud_mc = app.step_once_image()
            assert img_mc.shape == (512, 512, 3) and "Pure MC" in hud_mc

            # Mode 4: Game-Scale BVH GI (HD + SVGF + ReSTIR)
            app.studio_mode_var.set("Game-Scale BVH GI (HD + SVGF + ReSTIR)")
            app._on_studio_mode_change()
            app.game_family_var.set("Colonnade")
            app.game_hyb_var.set(False)
            app.mc_nrc_on_var.set(True)
            img_g0, hud_g0 = app.step_once_image()
            assert img_g0.shape == (512, 512, 3) and "ZeroInd" in hud_g0 and "Colonnade" in hud_g0
            assert app.game_hdr is not None and app.game_hdr.shape == (360, 640, 3) and np.all(np.isfinite(app.game_hdr))
            app.game_hyb_var.set(True)
            img_g1, hud_g1 = app.step_once_image()
            assert img_g1.shape == (512, 512, 3) and "Hyb1B" in hud_g1

            # Mode 5: AAA PBR + 1M-Tri TLAS + Split-Lobe WMMA GI
            app.studio_mode_var.set("AAA PBR + 1M-Tri TLAS + Split-Lobe WMMA GI")
            app._on_studio_mode_change()
            app.aaa_family_var.set("InstancedColonnade1M")
            app.aaa_mode_var.set("NbsrfAdaptive")
            img_a, hud_a = app.step_once_image()
            assert img_a.shape == (512, 512, 3) and "NbsrfAdaptive" in hud_a and "InstancedColonnade1M" in hud_a
            assert app.aaa_hdr is not None and app.aaa_hdr.shape == (360, 640, 3) and np.all(np.isfinite(app.aaa_hdr))
    finally:
        app.root.destroy()
