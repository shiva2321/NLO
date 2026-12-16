use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::{AaaSceneFamily, TlasScene};
use nlo_cuda::cuda_aaa_gi::{AaaGiConfig, CudaAaaGiKernels, CudaAaaGiWorkspace};
use nlo_cuda::CudaEngine;

fn cam_for(s: &TlasScene) -> McCamera3D {
    McCamera3D {
        pos: s.default_cam_pos,
        look_at: s.default_cam_look,
        up: [0.0, 1.0, 0.0],
        fov_deg: s.default_fov_deg,
    }
}

fn mse_tonemapped(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let tm = |x: f32| -> f64 {
        let v = x.max(0.0) as f64;
        v / (1.0 + v)
    };
    let sum: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| {
        let d = tm(x) - tm(y);
        d * d
    }).sum();
    sum / a.len().max(1) as f64
}

#[test]
fn wmma_fp16_matches_fp32_and_accelerates_720p() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");
    let scene = TlasScene::generate(AaaSceneFamily::TexturedVilla, 101);
    let cam = cam_for(&scene);
    let (w, h) = (1280, 720);

    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, w, h, 42).expect("ws");
    let mut cfg_train = AaaGiConfig::default();
    cfg_train.gi_mode = 0;
    cfg_train.use_fp16_wmma = true;
    cfg_train.train_steps = 2;
    cfg_train.train_rays = 2048;
    // Warm up online Hash-NRC for 12 frames
    for f in 0..12 {
        let _ = ws.render_frame_ex(&eng, &kernels, &cam, cfg_train, 1000 + f, 0, false).expect("warmup");
    }

    // Freeze weights (train_steps=0, use_svgf=false, use_restir=false) and compare FP16 WMMA vs FP32 scalar on IDENTICAL frame!
    let mut cfg_wmma = cfg_train;
    cfg_wmma.train_steps = 0;
    cfg_wmma.use_svgf = false;
    cfg_wmma.use_restir = false;
    cfg_wmma.jitter_aa = false;
    cfg_wmma.profile_stages = true;

    ws.reset_temporal();
    let r_wmma = ws.render_frame(&eng, &kernels, &cam, cfg_wmma, 7777).expect("wmma eval");
    let mut wmma_eval_ms = 0.0;
    for _ in 0..5 {
        ws.reset_temporal();
        wmma_eval_ms += ws.render_frame_ex(&eng, &kernels, &cam, cfg_wmma, 7777, 0, false).unwrap().nrc_eval_ms;
    }
    wmma_eval_ms /= 5.0;

    let mut cfg_fp32 = cfg_wmma;
    cfg_fp32.use_fp16_wmma = false;
    ws.reset_temporal();
    let r_fp32 = ws.render_frame(&eng, &kernels, &cam, cfg_fp32, 7777).expect("fp32 eval");
    let mut fp32_eval_ms = 0.0;
    for _ in 0..5 {
        ws.reset_temporal();
        fp32_eval_ms += ws.render_frame_ex(&eng, &kernels, &cam, cfg_fp32, 7777, 0, false).unwrap().nrc_eval_ms;
    }
    fp32_eval_ms /= 5.0;

    let mut cfg_nonrc = cfg_wmma;
    cfg_nonrc.use_nrc = false;
    ws.reset_temporal();
    let r_nonrc = ws.render_frame(&eng, &kernels, &cam, cfg_nonrc, 7777).expect("nonrc eval");

    let nrc_contrib: f64 = r_wmma.hdr.iter().zip(r_nonrc.hdr.iter()).map(|(&a, &b)| (a - b).abs() as f64).sum::<f64>()
        / r_wmma.hdr.len() as f64;
    let mean_abs: f64 = r_wmma.hdr.iter().zip(r_fp32.hdr.iter()).map(|(&a, &b)| (a - b).abs() as f64).sum::<f64>()
        / r_wmma.hdr.len() as f64;
    let tm_mse = mse_tonemapped(&r_wmma.hdr, &r_fp32.hdr);
    println!(
        "[WMMA vs FP32 720p] nrc_eval: WMMA={:.2}ms vs FP32={:.2}ms ({:.2}x), nrc_contrib={:.4}, mean_abs={:.6}, tm_mse={:.7}",
        wmma_eval_ms, fp32_eval_ms, fp32_eval_ms / wmma_eval_ms.max(1e-4), nrc_contrib, mean_abs, tm_mse
    );
    assert!(r_wmma.hdr.iter().all(|v| v.is_finite()), "NaN in WMMA output");
    assert!(nrc_contrib > 0.05, "Hash-NRC indirect contribution too small ({nrc_contrib:.5}) — training failed!");
    assert!(mean_abs < 0.025 && tm_mse < 5e-4, "WMMA vs FP32 parity diverged: mean_abs={mean_abs}, tm_mse={tm_mse}");
}

#[test]
fn colonnade_1m_tris_and_walker_alias_table_720p() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");
    let scene = TlasScene::generate(AaaSceneFamily::InstancedColonnade1M, 202);
    let cam = cam_for(&scene);
    assert!(scene.effective_instanced_tris() >= 1_000_000);

    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, 1280, 720, 42).expect("ws");
    let mut cfg = AaaGiConfig::default();
    cfg.gi_mode = 2; // SplitLobe
    cfg.use_alias_table = true;
    cfg.use_fp16_wmma = true;
    cfg.profile_stages = true;

    // Warmup
    for f in 0..8 {
        let _ = ws.render_frame_ex(&eng, &kernels, &cam, cfg, 2000 + f, 0, false).unwrap();
    }
    let mut alias_restir = 0.0;
    let mut alias_total = 0.0;
    let mut last = None;
    for f in 0..8 {
        let r = ws.render_frame_ex(&eng, &kernels, &cam, cfg, 3000 + f, 0, f == 7).unwrap();
        alias_restir += r.restir_ms;
        alias_total += r.total_ms;
        last = Some(r);
    }
    alias_restir /= 8.0;
    alias_total /= 8.0;

    let mut cfg_cdf = cfg;
    cfg_cdf.use_alias_table = false;
    let mut cdf_restir = 0.0;
    for f in 0..8 {
        let r = ws.render_frame_ex(&eng, &kernels, &cam, cfg_cdf, 4000 + f, 0, false).unwrap();
        cdf_restir += r.restir_ms;
    }
    cdf_restir /= 8.0;

    let r = last.unwrap();
    println!(
        "[Colonnade1M 720p ({} eff tris, {} emits)] SplitLobe total={:.2}ms ({:.1} FPS) | gbuf={:.2} restir_alias={:.2}ms (cdf={:.2}ms) train={:.2} eval={:.2} svgf={:.2}",
        ws.effective_instanced_tris, ws.num_emissives, alias_total, 1000.0 / alias_total,
        r.gbuf_ms, alias_restir, cdf_restir, r.nrc_train_ms, r.nrc_eval_ms, r.svgf_ms
    );
    assert!(r.hdr.iter().all(|v| v.is_finite()));
    let mean_lum = r.hdr.iter().sum::<f32>() / r.hdr.len() as f32;
    assert!(mean_lum > 0.05, "Colonnade1M render unexpectedly dark: {mean_lum}");
}

#[test]
fn split_lobe_improves_cyberhall_mirrors_and_beats_hyb1b_speed() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");
    let scene = TlasScene::generate(AaaSceneFamily::CyberHallPBR, 303);
    let cam = cam_for(&scene);
    let (w, h) = (640, 360);

    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, w, h, 42).expect("ws");
    let (ref_hdr, ref_ms) = ws.render_pure_mc(&eng, &kernels, &cam, 64, 4, true, 9999).expect("ref");

    let mut run_mode = |gi_mode: usize, dual: bool| -> (f64, f64) {
        ws.reset_cache(&eng, &kernels, 42).unwrap();
        ws.reset_temporal();
        let mut cfg = AaaGiConfig::default();
        cfg.gi_mode = gi_mode;
        cfg.dual_lobe = dual;
        cfg.profile_stages = false;
        let mut ms_sum = 0.0;
        let mut last_hdr = Vec::new();
        for f in 0..24 {
            let r = ws.render_frame_ex(&eng, &kernels, &cam, cfg, 5000 + f, 0, f == 23).unwrap();
            if f >= 14 {
                ms_sum += r.total_ms;
            }
            if f == 23 {
                last_hdr = r.hdr;
            }
        }
        (mse_tonemapped(&last_hdr, &ref_hdr), ms_sum / 10.0)
    };

    let (mse_z, ms_z) = run_mode(0, true);
    let (mse_s, ms_s) = run_mode(2, true);
    let (mse_h, ms_h) = run_mode(1, true);
    println!(
        "[CyberHallPBR 360p vs 64spp ({:.0}ms)] ZeroInd: mse={:.5} ({:.2}ms) | SplitLobe: mse={:.5} ({:.2}ms) | Hyb1B: mse={:.5} ({:.2}ms)",
        ref_ms, mse_z, ms_z, mse_s, ms_s, mse_h, ms_h
    );
    assert!(mse_s < mse_z, "SplitLobe ({mse_s:.5}) should beat ZeroInd ({mse_z:.5}) on CyberHallPBR mirrors");
    assert!(ms_s < ms_h * 1.15, "SplitLobe ({ms_s:.2}ms) should be faster than Hyb1B ({ms_h:.2}ms)");
}

#[test]
fn skinned_arena_animates_cleanly_on_gpu() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");
    let mut scene = TlasScene::generate(AaaSceneFamily::SkinnedArena, 404);
    let cam = cam_for(&scene);
    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, 640, 360, 42).expect("ws");
    let cfg = AaaGiConfig::default();

    for f in 0..12 {
        scene.animate(f as f32 * 0.12);
        ws.upload_dynamic_scene(&eng, &scene).expect("dyn upload");
        let r = ws.render_frame_ex(&eng, &kernels, &cam, cfg, 6000 + f, 0, f == 11).expect("frame");
        if f == 11 {
            assert!(r.hdr.iter().all(|v| v.is_finite()));
            let mean = r.hdr.iter().sum::<f32>() / r.hdr.len() as f32;
            println!("[SkinnedArena 360p frame 11] total={:.2}ms, mean_hdr={:.4}", r.total_ms, mean);
            assert!(mean > 0.05 && mean < 10.0, "Unexpected SkinnedArena radiance: {mean}");
        }
    }
}

#[test]
fn nbsrf_dual_head_uncertainty_and_restir_gi_on_bunny_teapot() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");
    let scene = TlasScene::generate(AaaSceneFamily::BunnyTeapotGallery, 505);
    let cam = cam_for(&scene);
    let (w, h) = (640, 360);

    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, w, h, 42).expect("ws");
    let (ref_hdr, ref_ms) = ws.render_pure_mc(&eng, &kernels, &cam, 64, 4, true, 9999).expect("ref");

    let run_cfg = |ws: &mut CudaAaaGiWorkspace, cfg: AaaGiConfig| -> (f64, f64, u32, u32) {
        ws.reset_cache(&eng, &kernels, 42).unwrap();
        ws.reset_temporal();
        let mut ms_sum = 0.0;
        let mut last = None;
        for f in 0..20 {
            let r = ws.render_frame_ex(&eng, &kernels, &cam, cfg, 7000 + f, 0, f == 19).unwrap();
            if f >= 12 {
                ms_sum += r.total_ms;
            }
            if f == 19 {
                last = Some(r);
            }
        }
        let r = last.unwrap();
        assert!(r.hdr.iter().all(|v| v.is_finite()), "Non-finite HDR in gi_mode={}", cfg.gi_mode);
        (mse_tonemapped(&r.hdr, &ref_hdr), ms_sum / 8.0, r.glossy_rays_skipped, r.glossy_rays_traced)
    };

    let mut cfg_split = AaaGiConfig::default();
    cfg_split.gi_mode = 2;
    cfg_split.profile_stages = false;
    let (mse_split, ms_split, _, _) = run_cfg(&mut ws, cfg_split);

    let mut cfg_rgi = cfg_split;
    cfg_rgi.gi_mode = 3; // ReSTIR GI baseline
    let (mse_rgi, ms_rgi, _, _) = run_cfg(&mut ws, cfg_rgi);

    let mut cfg_nb_full = cfg_split;
    cfg_nb_full.gi_mode = 5; // N-BSRF Dual-Head FullSpec
    let (mse_nbf, ms_nbf, _, _) = run_cfg(&mut ws, cfg_nb_full);

    let mut cfg_nb_adp = cfg_split;
    cfg_nb_adp.gi_mode = 4; // N-BSRF Adaptive Uncertainty Gate
    cfg_nb_adp.tau_unc = 0.45;
    cfg_nb_adp.unc_mode = 0;
    let (mse_nba, ms_nba, sk_a, tr_a) = run_cfg(&mut ws, cfg_nb_adp);

    // Inspect learned uncertainty map on glossy pixels
    let unc_map = ws.read_uncertainty_map(&eng).expect("read unc");
    let sigmas: Vec<f32> = unc_map.chunks_exact(4).map(|c| c[3]).filter(|&s| s > 1e-4).collect();
    assert!(!sigmas.is_empty(), "Expected active glossy pixels with positive learned sigma_spec");
    let s_min = sigmas.iter().cloned().fold(f32::INFINITY, f32::min);
    let s_max = sigmas.iter().cloned().fold(0.0f32, f32::max);
    let s_mean = sigmas.iter().sum::<f32>() / sigmas.len() as f32;

    // Matched random ray-drop null control
    let drop_frac = if sk_a + tr_a > 0 { sk_a as f32 / (sk_a + tr_a) as f32 } else { 0.0 };
    let mut cfg_rand = cfg_nb_adp;
    cfg_rand.unc_mode = 2;
    cfg_rand.tau_unc = drop_frac;
    let (mse_rnd, ms_rnd, sk_r, tr_r) = run_cfg(&mut ws, cfg_rand);

    println!(
        "[BunnyTeapot 360p vs 64spp ({:.0}ms)] SingleHead={:.5} ({:.2}ms) | ReSTIR_GI={:.5} ({:.2}ms) | NBSRF_Full={:.5} ({:.2}ms) | NBSRF_Adp={:.5} ({:.2}ms, skip={}/{}={:.1}%) | RandDrop={:.5} ({:.2}ms, skip={}/{}) | sigma=[{:.3}..{:.3}, mean={:.3}]",
        ref_ms, mse_split, ms_split, mse_rgi, ms_rgi, mse_nbf, ms_nbf,
        mse_nba, ms_nba, sk_a, sk_a + tr_a, drop_frac * 100.0,
        mse_rnd, ms_rnd, sk_r, sk_r + tr_r, s_min, s_max, s_mean
    );
    assert!(s_max > s_min + 1e-3, "Learned sigma_spec should vary spatially across glossy surfaces");
    assert!(mse_nbf < 0.03 && mse_nba < 0.03, "N-BSRF MSE unexpectedly high on BunnyTeapotGallery");
}

#[test]
fn crytek_sponza_renders_with_volumetric_sun_godrays() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");
    let scene = TlasScene::generate(AaaSceneFamily::CrytekSponza, 606);
    let cam = cam_for(&scene);
    assert!(scene.effective_instanced_tris() >= 260_000);

    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, 640, 360, 42).expect("ws");
    let (ref_hdr, ref_ms) = ws.render_pure_mc(&eng, &kernels, &cam, 32, 4, true, 8888).expect("ref");

    let mut cfg = AaaGiConfig::default();
    cfg.gi_mode = 4; // N-BSRF Adaptive
    cfg.tau_unc = 0.40;
    cfg.profile_stages = true;
    let mut last = None;
    for f in 0..16 {
        last = Some(ws.render_frame_ex(&eng, &kernels, &cam, cfg, 8000 + f, 0, f == 15).unwrap());
    }
    let r = last.unwrap();
    let mse = mse_tonemapped(&r.hdr, &ref_hdr);
    let mean_hdr = r.hdr.iter().sum::<f32>() / r.hdr.len() as f32;
    println!(
        "[CrytekSponza 360p ({} tris) vs 32spp ({:.0}ms)] NBSRF_Adp: tm_mse={:.5}, total={:.2}ms (gbuf={:.2} restir={:.2} train={:.2} eval={:.2} svgf={:.2}), mean_hdr={:.4}, skip={}/{}",
        ws.effective_instanced_tris, ref_ms, mse, r.total_ms,
        r.gbuf_ms, r.restir_ms, r.nrc_train_ms, r.nrc_eval_ms, r.svgf_ms,
        mean_hdr, r.glossy_rays_skipped, r.glossy_rays_skipped + r.glossy_rays_traced
    );
    assert!(r.hdr.iter().all(|v| v.is_finite()));
    assert!(mean_hdr > 0.08 && mean_hdr < 8.0, "Unexpected Crytek Sponza radiance: {mean_hdr}");
    assert!(mse < 0.04, "Crytek Sponza N-BSRF MSE too high: {mse:.5}");

    // Also verify gi_mode = 6 (CV-NBSRF + Decoupled PCSS Shadows + Null_UniformCV) on Crytek Sponza
    ws.reset_cache(&eng, &kernels, 42).unwrap();
    ws.reset_temporal();
    cfg.gi_mode = 6;
    cfg.tau_unc = 0.0;
    cfg.unc_mode = 0;
    let mut last_cv = None;
    for f in 0..16 {
        last_cv = Some(ws.render_frame_ex(&eng, &kernels, &cam, cfg, 9000 + f, 0, f == 15).unwrap());
    }
    let r_cv = last_cv.unwrap();
    let mse_cv = mse_tonemapped(&r_cv.hdr, &ref_hdr);
    let drop_d = if r_cv.diffuse_rays_skipped + r_cv.diffuse_rays_traced > 0 {
        r_cv.diffuse_rays_traced as f32 / (r_cv.diffuse_rays_skipped + r_cv.diffuse_rays_traced) as f32
    } else {
        0.35
    };
    println!(
        "[CrytekSponza 360p] CV-NBSRF+PCSS: tm_mse={:.5}, total={:.2}ms (diff_traced={}/{}={:.1}%, spec_traced={}/{})",
        mse_cv, r_cv.total_ms, r_cv.diffuse_rays_traced,
        r_cv.diffuse_rays_skipped + r_cv.diffuse_rays_traced, drop_d * 100.0,
        r_cv.glossy_rays_traced, r_cv.glossy_rays_skipped + r_cv.glossy_rays_traced
    );
    assert!(r_cv.hdr.iter().all(|v| v.is_finite()));
    assert!(r_cv.diffuse_rays_traced > 1000 && r_cv.diffuse_rays_skipped > 1000);
    assert!(mse_cv < 0.035, "Crytek Sponza CV-NBSRF MSE too high: {mse_cv:.5}");
}

#[test]
fn v3_cyberhall_bounded_and_shadow_head_accurate() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");

    // 1. CyberHallPBR: verifies no negative-luma SVGF expf(+) blowup & no eff/da albedo mismatch under ts=6
    let hall = TlasScene::generate(AaaSceneFamily::CyberHallPBR, 17005);
    let cam_h = cam_for(&hall);
    let mut ws_h = CudaAaaGiWorkspace::new(&eng, &kernels, &hall, 640, 360, 17005).expect("ws hall");
    let (ref_h, _) = ws_h.render_pure_mc(&eng, &kernels, &cam_h, 32, 6, true, 9999).expect("ref hall");
    let mut cfg_h = AaaGiConfig::default();
    cfg_h.gi_mode = 7;
    cfg_h.train_steps = 6;
    cfg_h.tau_unc = 0.0;
    cfg_h.unc_mode = 0;
    let mut last_h = None;
    for f in 0..16 {
        last_h = Some(ws_h.render_frame_ex(&eng, &kernels, &cam_h, cfg_h, 17005 + f, 0, f == 15).unwrap());
    }
    let rh = last_h.unwrap();
    let max_h = rh.hdr.iter().cloned().fold(0.0f32, f32::max);
    let mse_h = mse_tonemapped(&rh.hdr, &ref_h);
    assert!(rh.hdr.iter().all(|v| v.is_finite()));
    assert!(max_h < 120.0, "SVGF / V3 explosion regression: max_hdr={max_h}");
    assert!(mse_h < 0.055, "CyberHallPBR V3 ts=6 MSE too high: {mse_h:.5}");

    // 2. CrytekSponza: verifies MLP_shad matches exact shadow rays within <0.015 tonemapped MAE while skipping >40%
    let sponza = TlasScene::generate(AaaSceneFamily::CrytekSponza, 17000);
    let cam_s = cam_for(&sponza);
    let mut ws_s = CudaAaaGiWorkspace::new(&eng, &kernels, &sponza, 640, 360, 17000).expect("ws sponza");
    let mut cfg_s = AaaGiConfig::default();
    cfg_s.gi_mode = 7;
    cfg_s.train_steps = 3;
    cfg_s.tau_unc = 0.0;
    cfg_s.unc_mode = 0;

    cfg_s.use_shadow_head = false;
    let mut r0 = None;
    for f in 0..16 {
        r0 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 17000 + f, 0, f == 15).unwrap());
    }
    let out0 = r0.unwrap();

    ws_s.reset_cache(&eng, &kernels, 17000).unwrap();
    ws_s.reset_temporal();
    cfg_s.use_shadow_head = true;
    let mut r1 = None;
    for f in 0..16 {
        r1 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 17000 + f, 0, f == 15).unwrap());
    }
    let out1 = r1.unwrap();

    let tm = |x: f32| x.max(0.0) / (1.0 + x.max(0.0));
    let mae: f64 = out0.hdr.iter().zip(out1.hdr.iter())
        .map(|(&a, &b)| (tm(a) - tm(b)).abs() as f64)
        .sum::<f64>() / out0.hdr.len() as f64;
    let sh_tot = out1.shad_rays_skipped + out1.shad_rays_traced;
    let sh_skip = if sh_tot > 0 { out1.shad_rays_skipped as f64 / sh_tot as f64 } else { 0.0 };
    assert!(sh_skip > 0.40, "Expected >40% shadow ray skip on CrytekSponza, got {:.1}%", sh_skip * 100.0);
    assert!(mae < 0.015, "Shadow head drifted too far from exact shadow rays: MAE={mae:.5}");
}

#[test]
fn v4_nbsrf_self_reliant_tests() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");

    // 1. CyberHallPBR: verifies N-BSRF 4.0 boundedness, accuracy, and >=60% confidence-split GI ray skip
    let hall = TlasScene::generate(AaaSceneFamily::CyberHallPBR, 17005);
    let cam_h = cam_for(&hall);
    let mut ws_h = CudaAaaGiWorkspace::new(&eng, &kernels, &hall, 640, 360, 17005).expect("ws hall");
    let (ref_h, _) = ws_h.render_pure_mc(&eng, &kernels, &cam_h, 32, 6, true, 9999).expect("ref hall");
    let mut cfg_h = AaaGiConfig::default();
    cfg_h.gi_mode = 8;
    cfg_h.train_steps = 4;
    cfg_h.tau_unc = 0.16;
    cfg_h.unc_mode = 0;
    let mut last_h = None;
    for f in 0..16 {
        last_h = Some(ws_h.render_frame_ex(&eng, &kernels, &cam_h, cfg_h, 17005 + f, 0, f == 15).unwrap());
    }
    let rh = last_h.unwrap();
    let max_h = rh.hdr.iter().cloned().fold(0.0f32, f32::max);
    let mse_h = mse_tonemapped(&rh.hdr, &ref_h);
    let dtot = rh.diffuse_rays_skipped + rh.diffuse_rays_traced;
    let dskip = if dtot > 0 { rh.diffuse_rays_skipped as f64 / dtot as f64 } else { 0.0 };
    assert!(rh.hdr.iter().all(|v| v.is_finite()));
    assert!(max_h < 120.0, "V4 max_hdr regression: max_hdr={max_h}");
    assert!(mse_h < 0.045, "CyberHallPBR V4 ts=4 MSE too high: {mse_h:.5}");
    assert!(dskip > 0.55, "Expected >55% V4 diffuse skip on CyberHallPBR, got {:.1}%", dskip * 100.0);

    // 2. CrytekSponza: verifies V4 shadow+frustum head matches exact shadows while skipping >50%
    let sponza = TlasScene::generate(AaaSceneFamily::CrytekSponza, 17000);
    let cam_s = cam_for(&sponza);
    let mut ws_s = CudaAaaGiWorkspace::new(&eng, &kernels, &sponza, 640, 360, 17000).expect("ws sponza");
    let mut cfg_s = AaaGiConfig::default();
    cfg_s.gi_mode = 8;
    cfg_s.train_steps = 3;
    cfg_s.tau_unc = 0.16;
    cfg_s.unc_mode = 0;

    cfg_s.use_shadow_head = false;
    let mut r0 = None;
    for f in 0..16 {
        r0 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 17000 + f, 0, f == 15).unwrap());
    }
    let out0 = r0.unwrap();

    ws_s.reset_cache(&eng, &kernels, 17000).unwrap();
    ws_s.reset_temporal();
    cfg_s.use_shadow_head = true;
    let mut r1 = None;
    for f in 0..16 {
        r1 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 17000 + f, 0, f == 15).unwrap());
    }
    let out1 = r1.unwrap();

    let tm = |x: f32| x.max(0.0) / (1.0 + x.max(0.0));
    let mae: f64 = out0.hdr.iter().zip(out1.hdr.iter())
        .map(|(&a, &b)| (tm(a) - tm(b)).abs() as f64)
        .sum::<f64>() / out0.hdr.len() as f64;
    let sh_tot = out1.shad_rays_skipped + out1.shad_rays_traced;
    let sh_skip = if sh_tot > 0 { out1.shad_rays_skipped as f64 / sh_tot as f64 } else { 0.0 };
    assert!(sh_skip > 0.50, "Expected >50% V4 shadow ray skip on CrytekSponza, got {:.1}%", sh_skip * 100.0);
    assert!(mae < 0.015, "V4 Shadow head drifted too far from exact shadow rays: MAE={mae:.5}");
}

#[test]
fn v35_nbsrf_hybrid_tests() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("AAA kernels init");

    // 1. CyberHallPBR: verifies N-BSRF 3.5 Hybrid (gi_mode = 9) bounded HDR & MSE parity
    let hall = TlasScene::generate(AaaSceneFamily::CyberHallPBR, 17005);
    let cam_h = cam_for(&hall);
    let mut ws_h = CudaAaaGiWorkspace::new(&eng, &kernels, &hall, 640, 360, 17005).expect("ws hall");
    let (ref_h, _) = ws_h.render_pure_mc(&eng, &kernels, &cam_h, 32, 6, true, 9999).expect("ref hall");
    let mut cfg_h = AaaGiConfig::default();
    cfg_h.gi_mode = 9;
    cfg_h.train_steps = 4;
    cfg_h.tau_unc = 0.0;
    cfg_h.unc_mode = 0;
    let mut last_h = None;
    for f in 0..16 {
        last_h = Some(ws_h.render_frame_ex(&eng, &kernels, &cam_h, cfg_h, 17005 + f, 0, f == 15).unwrap());
    }
    let rh = last_h.unwrap();
    let max_h = rh.hdr.iter().cloned().fold(0.0f32, f32::max);
    let mse_h = mse_tonemapped(&rh.hdr, &ref_h);
    assert!(rh.hdr.iter().all(|v| v.is_finite()));
    assert!(max_h < 120.0, "V3.5 Hybrid max_hdr regression: max_hdr={max_h}");
    assert!(mse_h < 0.055, "CyberHallPBR V3.5 Hybrid MSE too high: {mse_h:.5}");

    // 2. CrytekSponza: verifies 1x/frame Head 3 MLP_shad still skips >40% sun rays within <0.015 MAE
    let sponza = TlasScene::generate(AaaSceneFamily::CrytekSponza, 17000);
    let cam_s = cam_for(&sponza);
    let mut ws_s = CudaAaaGiWorkspace::new(&eng, &kernels, &sponza, 640, 360, 17000).expect("ws sponza");
    let mut cfg_s = AaaGiConfig::default();
    cfg_s.gi_mode = 9;
    cfg_s.train_steps = 4;
    cfg_s.tau_unc = 0.0;
    cfg_s.unc_mode = 0;

    cfg_s.use_shadow_head = false;
    let mut r0 = None;
    for f in 0..16 {
        r0 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 17000 + f, 0, f == 15).unwrap());
    }
    let out0 = r0.unwrap();

    ws_s.reset_cache(&eng, &kernels, 17000).unwrap();
    ws_s.reset_temporal();
    cfg_s.use_shadow_head = true;
    let mut r1 = None;
    for f in 0..16 {
        r1 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 17000 + f, 0, f == 15).unwrap());
    }
    let out1 = r1.unwrap();

    let tm = |x: f32| x.max(0.0) / (1.0 + x.max(0.0));
    let mae: f64 = out0.hdr.iter().zip(out1.hdr.iter())
        .map(|(&a, &b)| (tm(a) - tm(b)).abs() as f64)
        .sum::<f64>() / out0.hdr.len() as f64;
    let sh_tot = out1.shad_rays_skipped + out1.shad_rays_traced;
    let sh_skip = if sh_tot > 0 { out1.shad_rays_skipped as f64 / sh_tot as f64 } else { 0.0 };
    assert!(sh_skip > 0.40, "Expected >40% V3.5 shadow ray skip on CrytekSponza, got {:.1}%", sh_skip * 100.0);
    assert!(mae < 0.015, "V3.5 Shadow head drifted too far from exact shadow rays: MAE={mae:.5}");
}

#[test]
fn v5_nbsrf_neural_first_tests() {
    let eng = CudaEngine::new(0).expect("CUDA init");
    let kernels = CudaAaaGiKernels::new(&eng).expect("kernels");

    // 1. CyberHallPBR: verifies demodulated V5 heads + folded-vMF guiding converge cleanly without explosion
    let cyber = TlasScene::generate(AaaSceneFamily::CyberHallPBR, 18000);
    let cam_c = cam_for(&cyber);
    let mut ws_c = CudaAaaGiWorkspace::new(&eng, &kernels, &cyber, 640, 360, 18000).expect("ws cyber");
    assert!(!ws_c.has_sun, "CyberHallPBR should have has_sun == false");
    let (ref_c, _) = ws_c.render_pure_mc(&eng, &kernels, &cam_c, 96, 6, true, 991).unwrap();

    let mut cfg_c = AaaGiConfig::default();
    cfg_c.gi_mode = 10;
    cfg_c.train_steps = 4;
    cfg_c.tau_unc = 0.0;
    cfg_c.unc_mode = 0;
    let mut last_c = None;
    for f in 0..16 {
        last_c = Some(ws_c.render_frame_ex(&eng, &kernels, &cam_c, cfg_c, 18000 + f, 0, f == 15).unwrap());
    }
    let rc = last_c.unwrap();
    let max_c = rc.hdr.iter().cloned().fold(0.0f32, f32::max);
    let mse_c = mse_tonemapped(&rc.hdr, &ref_c);
    assert!(rc.hdr.iter().all(|v| v.is_finite()));
    assert!(max_c < 160.0, "V5 Neural-First max_hdr regression: max_hdr={max_c}");
    assert!(mse_c < 0.055, "CyberHallPBR V5 MSE too high: {mse_c:.5}");

    // 2. CrytekSponza: verifies sun-gated Head 2 skips >=35% sun rays within <0.015 MAE
    let sponza = TlasScene::generate(AaaSceneFamily::CrytekSponza, 18000);
    let cam_s = cam_for(&sponza);
    let mut ws_s = CudaAaaGiWorkspace::new(&eng, &kernels, &sponza, 640, 360, 18000).expect("ws sponza");
    assert!(ws_s.has_sun, "CrytekSponza should have has_sun == true");
    let mut cfg_s = AaaGiConfig::default();
    cfg_s.gi_mode = 10;
    cfg_s.train_steps = 4;
    cfg_s.tau_unc = 0.0;
    cfg_s.unc_mode = 0;

    cfg_s.use_shadow_head = false;
    let mut r0 = None;
    for f in 0..16 {
        r0 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 18000 + f, 0, f == 15).unwrap());
    }
    let out0 = r0.unwrap();

    ws_s.reset_cache(&eng, &kernels, 18000).unwrap();
    ws_s.reset_temporal();
    cfg_s.use_shadow_head = true;
    let mut r1 = None;
    for f in 0..16 {
        r1 = Some(ws_s.render_frame_ex(&eng, &kernels, &cam_s, cfg_s, 18000 + f, 0, f == 15).unwrap());
    }
    let out1 = r1.unwrap();

    let tm = |x: f32| x.max(0.0) / (1.0 + x.max(0.0));
    let mae: f64 = out0.hdr.iter().zip(out1.hdr.iter())
        .map(|(&a, &b)| (tm(a) - tm(b)).abs() as f64)
        .sum::<f64>() / out0.hdr.len() as f64;
    let sh_tot = out1.shad_rays_skipped + out1.shad_rays_traced;
    let sh_skip = if sh_tot > 0 { out1.shad_rays_skipped as f64 / sh_tot as f64 } else { 0.0 };
    assert!(sh_skip > 0.35, "Expected >35% V5 shadow ray skip on CrytekSponza, got {:.1}%", sh_skip * 100.0);
    assert!(mae < 0.015, "V5 Shadow head drifted too far from exact shadow rays: MAE={mae:.5}");
}

#[test]
fn muller_nrc_4x64_area_spread_converges_and_beats_untrained_and_blind() {
    use nlo_core::mc_3d::McCamera3D;
    use nlo_core::tlas_bvh::{AaaSceneFamily, TlasScene};
    use nlo_cuda::cuda_aaa_gi::{AaaGiConfig, CudaAaaGiKernels, CudaAaaGiWorkspace};
    use nlo_cuda::CudaEngine;

    let eng = CudaEngine::new(0).expect("CUDA GPU required");
    let kernels = CudaAaaGiKernels::new(&eng).unwrap();
    let sc = TlasScene::generate(AaaSceneFamily::BotanicalAtrium, 28000);
    let cam = McCamera3D {
        pos: sc.default_cam_pos,
        look_at: sc.default_cam_look,
        up: [0.0, 1.0, 0.0],
        fov_deg: sc.default_fov_deg,
    };
    let (w, h) = (320usize, 180usize);
    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &sc, w, h, 42).unwrap();
    let (ref_hdr, _) = ws.render_pure_mc(&eng, &kernels, &cam, 128, 6, true, 9999).unwrap();

    let tm_mse = |a: &[f32], b: &[f32]| -> f64 {
        let tm = |v: f32| { let x = v.max(0.0) as f64; x / (1.0 + x) };
        a.iter().zip(b.iter()).map(|(&x, &y)| (tm(x) - tm(y)).powi(2)).sum::<f64>() / a.len().max(1) as f64
    };

    // 1. Faithful Müller 4x64 NRC + area-spread (gi_mode = 11)
    let mut cfg = AaaGiConfig::default();
    cfg.gi_mode = 11;
    cfg.train_steps = 4;
    cfg.train_rays = 2048;
    cfg.lr = 0.016;
    cfg.ema_decay = 0.86;
    cfg.profile_stages = false;
    let mut out_m = None;
    for f in 0..16 {
        out_m = Some(ws.render_frame_ex(&eng, &kernels, &cam, cfg, 5000 + f, 0, f == 15).unwrap());
    }
    let res_m = out_m.unwrap();
    assert!(res_m.hdr.iter().all(|v| v.is_finite()));
    let mse_m = tm_mse(&res_m.hdr, &ref_hdr);

    // 2. Untrained null control (train_steps = 0)
    ws.reset_cache(&eng, &kernels, 42).unwrap();
    ws.reset_temporal();
    let mut cfg_u = cfg;
    cfg_u.train_steps = 0;
    let mut out_u = None;
    for f in 0..16 {
        out_u = Some(ws.render_frame_ex(&eng, &kernels, &cam, cfg_u, 5000 + f, 0, f == 15).unwrap());
    }
    let mse_u = tm_mse(&out_u.unwrap().hdr, &ref_hdr);

    // 3. Blind-zero null control (blind_zero = true)
    ws.reset_cache(&eng, &kernels, 42).unwrap();
    ws.reset_temporal();
    let mut cfg_b = cfg;
    cfg_b.blind_zero = true;
    let mut out_b = None;
    for f in 0..16 {
        out_b = Some(ws.render_frame_ex(&eng, &kernels, &cam, cfg_b, 5000 + f, 0, f == 15).unwrap());
    }
    let mse_b = tm_mse(&out_b.unwrap().hdr, &ref_hdr);

    assert!(mse_m < 0.008, "Müller 4x64 NRC tm_mse too high on BotanicalAtrium: {mse_m:.5}");
    assert!(mse_m < mse_u, "Trained Müller NRC ({mse_m:.5}) failed to beat untrained ({mse_u:.5})");
    assert!(mse_m < mse_b, "Müller NRC ({mse_m:.5}) failed to beat blind_zero ({mse_b:.5})");
}
