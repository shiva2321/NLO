"""Unit and smoke tests for game-scale BVH + Hash-NRC + ReSTIR DI + SVGF engine."""

import numpy as np
import pytest
import nlo_rs
from nlo.game_gi import (
    GAME_FAMILIES,
    GameRenderConfig,
    aces_tonemap,
    build_stress_obj_room,
    camera_sweep_frames,
    hdr_mse,
)


def _make_engine():
    try:
        return nlo_rs.RustGameGiEngine(max_train_rays=2048, max_width=960, max_height=540, seed=42)
    except Exception as exc:
        pytest.skip(f"CUDA Game GI unavailable: {exc}")


def test_presets_and_obj_mesh_load():
    eng = _make_engine()
    for fam in GAME_FAMILIES:
        tris, emits = eng.set_preset(fam, seed=9000)
        assert tris >= 1000, f"{fam} should have rich game triangle mesh, got {tris}"
        assert emits >= 0
        pos, look, fov = eng.default_camera()
        assert len(pos) == 3 and len(look) == 3 and 30.0 < fov < 110.0

    obj_txt, mtl_txt = build_stress_obj_room(subdiv=12)
    tris, emits = eng.load_obj_str(obj_txt, mtl_txt)
    assert tris > 2000 and emits >= 32
    pos, look, fov = eng.default_camera()
    hdr, stats = eng.render_frame([0.0, 1.5, -2.5], [0.0, 1.2, 1.0], width=320, height=180, gi_mode=0, train_steps=2, seed=7)
    assert hdr.shape == (180, 320, 3)
    assert np.all(np.isfinite(hdr)) and float(np.mean(hdr)) > 0.01
    assert stats["total_ms"] > 0.0
    rgb = aces_tonemap(hdr)
    assert rgb.dtype == np.uint8 and rgb.shape == (180, 320, 3)


def test_dynamic_lighting_and_controls_python_e2e():
    eng = _make_engine()
    eng.set_preset("ArchVilla", seed=9000)
    pos, look, fov = eng.default_camera()
    w, h = 480, 270
    frames = camera_sweep_frames(tuple(pos), tuple(look), fov, n_frames=12, dx=0.14, dz=0.06)
    ref_pos, ref_look, ref_fov = frames[-1]
    ref_hdr, _ = eng.render_pure_mc(ref_pos, ref_look, fov_deg=ref_fov, width=w, height=h, spp=96, max_bounces=10, seed=9100)
    mc1_hdr, _ = eng.render_pure_mc(ref_pos, ref_look, fov_deg=ref_fov, width=w, height=h, spp=1, max_bounces=10, seed=9101)

    def run_mode(**kw):
        eng.reset_all(seed=101, out_bias=-4.0)
        cfg = GameRenderConfig(**kw).as_kwargs()
        last = None
        for idx, (fp, fl, ff) in enumerate(frames):
            last, _ = eng.render_frame(fp, fl, fov_deg=ff, width=w, height=h, seed=5000 + idx, **cfg)
        return hdr_mse(last, ref_hdr), last

    mse_blind, _ = run_mode(gi_mode=0, train_steps=3, blind_zero=True)
    mse_nonrc, _ = run_mode(gi_mode=0, use_nrc=False, train_steps=0)
    mse_zero, hdr_zero = run_mode(gi_mode=0, train_steps=3)
    mse_mc1 = hdr_mse(mc1_hdr, ref_hdr)

    assert mse_zero < mse_blind, f"Hash-NRC {mse_zero:.5f} did not beat BlindZero {mse_blind:.5f}"
    assert mse_zero < mse_nonrc, f"Hash-NRC {mse_zero:.5f} did not beat NoNRC {mse_nonrc:.5f}"
    assert mse_zero < mse_mc1, f"Hash-NRC {mse_zero:.5f} did not beat PureMC1 {mse_mc1:.5f}"

    # Dynamic lighting change (material/env scale without BVH rebuild + emissive shift)
    eng.update_lighting(light_scale=1.8, sun_scale=1.0)
    hdr_bright = None
    for j in range(6):
        hdr_bright, _ = eng.render_frame(ref_pos, ref_look, fov_deg=ref_fov, width=w, height=h, gi_mode=0, train_steps=3, seed=6001 + j)
    assert float(np.mean(hdr_bright)) > float(np.mean(hdr_zero)) * 1.35
    eng.shift_lights(0.25, 0.0, 0.0, light_scale=1.0)
    hdr_shift, _ = eng.render_frame(ref_pos, ref_look, fov_deg=ref_fov, width=w, height=h, gi_mode=0, train_steps=4, seed=6002)
    assert np.all(np.isfinite(hdr_shift)) and hdr_shift.shape == (h, w, 3)
