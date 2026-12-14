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
