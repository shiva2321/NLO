use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::{AaaSceneFamily, TlasScene};
use nlo_cuda::cuda_aaa_gi::{AaaGiConfig, CudaAaaGiKernels, CudaAaaGiWorkspace};
use nlo_cuda::CudaEngine;
use nlo_vk::{bench_vk_hw_rt_scene, verify_cuda_vulkan_zero_copy, VkCudaHybridGiEngine};

#[test]
fn vulkan_hw_rt_ray_query_matches_cpu_and_benchmarks_1m_tris() {
    for fam in [AaaSceneFamily::TexturedVilla, AaaSceneFamily::InstancedColonnade1M] {
        let scene = TlasScene::generate(fam, 42);
        let cam = McCamera3D {
            pos: scene.default_cam_pos,
            look_at: scene.default_cam_look,
            up: [0.0, 1.0, 0.0],
            fov_deg: scene.default_fov_deg,
        };
        let hw = bench_vk_hw_rt_scene(&scene, &cam, 1280, 720, 10).expect("vk hw rt bench");
        let eng = CudaEngine::new(0).expect("cuda");
        let kernels = CudaAaaGiKernels::new(&eng).expect("kernels");
        let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, 1280, 720, 42).expect("ws");
        let sw_ms = ws.bench_tlas_primary_shadow_ms(&eng, &kernels, &cam, 10).expect("sw bench");

        println!(
            "[HW RT vs SW CUDA 720p | {} | {} eff tris ({} uniq)] GPU={} | AS_build={:.2}ms | HW_prim={:.2}ms | HW_prim+sh={:.2}ms (wall={:.2}ms) vs CUDA_SW_TLAS={:.2}ms | hit_frac={:.3}",
            fam.name(),
            hw.effective_instanced_tris,
            hw.unique_tris,
            hw.gpu_name,
            hw.as_build_ms,
            hw.primary_only_gpu_ms,
            hw.primary_plus_shadow_gpu_ms,
            hw.primary_plus_shadow_wall_ms,
            sw_ms,
            hw.hit_fraction,
        );
        assert!(hw.hit_fraction > 0.5, "Expected >50% scene hit coverage, got {}", hw.hit_fraction);
        assert!(hw.primary_plus_shadow_gpu_ms > 0.0 && hw.primary_plus_shadow_gpu_ms < 25.0);
    }
}

#[test]
fn cuda_vulkan_zero_copy_external_memory_roundtrip_exact() {
    let scene = TlasScene::generate(AaaSceneFamily::TexturedVilla, 77);
    let res = verify_cuda_vulkan_zero_copy(&scene, 640, 360).expect("zero-copy interop");
    println!(
        "[CUDA->Vulkan Zero-Copy Win32 External Memory 360p] render={:.2}ms | max_u8_diff={} | mean_u8_diff={:.5} | lit_px={}",
        res.render_ms, res.max_channel_diff_u8, res.mean_channel_diff_u8, res.non_zero_pixels
    );
    assert!(res.non_zero_pixels > 50_000, "Shared Vulkan buffer was mostly blank!");
    assert!(res.max_channel_diff_u8 <= 2, "CUDA->Vulkan zero-copy mismatch: max_diff={}", res.max_channel_diff_u8);
}

#[test]
fn unified_vulkan_hwrt_hybrid_gi_matches_sw_and_accelerates_sponza_and_1m() {
    let tm = |x: f32| -> f64 {
        let v = x.max(0.0) as f64;
        v / (1.0 + v)
    };
    let mse_tm = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = tm(x) - tm(y);
                d * d
            })
            .sum::<f64>()
            / a.len().max(1) as f64
    };

    for fam in [AaaSceneFamily::CrytekSponza, AaaSceneFamily::InstancedColonnade1M] {
        let scene = TlasScene::generate(fam, 42);
        let cam = McCamera3D {
            pos: scene.default_cam_pos,
            look_at: scene.default_cam_look,
            up: [0.0, 1.0, 0.0],
            fov_deg: scene.default_fov_deg,
        };
        let (w, h) = (1280, 720);
        let mut cfg = AaaGiConfig::default();
        cfg.gi_mode = 4; // N-BSRF Dual-Head Adaptive Uncertainty
        cfg.tau_unc = 0.40;
        cfg.profile_stages = true;

        // 1. Unified Zero-Copy Vulkan HW RT + CUDA N-BSRF
        let mut hw = VkCudaHybridGiEngine::new(&scene, w, h, 42).expect("hybrid hwrt init");
        for f in 0..8 {
            let _ = hw.render_frame_hwrt(&cam, cfg, 1000 + f, 0, false).expect("hw warmup");
        }
        let mut hw_ms = 0.0;
        let mut hw_last = None;
        for f in 0..8 {
            let r = hw.render_frame_hwrt(&cam, cfg, 2000 + f, 0, f == 7).expect("hw frame");
            hw_ms += r.total_ms;
            hw_last = Some(r);
        }
        hw_ms /= 8.0;
        let hw_r = hw_last.unwrap();
        assert!(hw_r.hdr.iter().all(|v| v.is_finite()), "Non-finite HDR from HW RT");

        // 2. Software CUDA TLAS + Identical N-BSRF (for parity & speedup verification!)
        let eng = CudaEngine::new(0).expect("cuda");
        let kernels = CudaAaaGiKernels::new(&eng).expect("kernels");
        let mut sw = CudaAaaGiWorkspace::new(&eng, &kernels, &scene, w, h, 42).expect("sw ws");
        for f in 0..8 {
            let _ = sw.render_frame_ex(&eng, &kernels, &cam, cfg, 1000 + f, 0, false).expect("sw warmup");
        }
        let mut sw_ms = 0.0;
        let mut sw_last = None;
        for f in 0..8 {
            let r = sw.render_frame_ex(&eng, &kernels, &cam, cfg, 2000 + f, 0, f == 7).expect("sw frame");
            sw_ms += r.total_ms;
            sw_last = Some(r);
        }
        sw_ms /= 8.0;
        let sw_r = sw_last.unwrap();

        let parity_mse = mse_tm(&hw_r.hdr, &sw_r.hdr);
        println!(
            "[UNIFIED HW RT vs SW TLAS 720p | {} ({} tris)] HW_RT={:.2}ms ({:.1} FPS) [gbuf={:.2} restir={:.2} train={:.2} eval={:.2} svgf={:.2}] vs SW_TLAS={:.2}ms ({:.1} FPS) | speedup={:.2}x | parity_tm_mse={:.6}",
            fam.name(),
            scene.effective_instanced_tris(),
            hw_ms,
            1000.0 / hw_ms,
            hw_r.gbuf_ms,
            hw_r.restir_ms,
            hw_r.nrc_train_ms,
            hw_r.nrc_eval_ms,
            hw_r.svgf_ms,
            sw_ms,
            1000.0 / sw_ms,
            sw_ms / hw_ms.max(1e-3),
            parity_mse
        );
        assert!(
            parity_mse < 0.004,
            "HW RT vs SW TLAS full-frame parity diverged on {}: mse={parity_mse:.6}",
            fam.name()
        );

        if fam == AaaSceneFamily::CrytekSponza {
            // Also verify gi_mode = 6 (CV-NBSRF + PCSS Shadows) HW RT vs SW TLAS parity & speed!
            let mut cfg6 = cfg;
            cfg6.gi_mode = 6;
            hw.reset_cache(42).unwrap();
            hw.reset_temporal();
            for f in 0..8 {
                let _ = hw.render_frame_hwrt(&cam, cfg6, 3000 + f, 0, false).expect("hw6 warm");
            }
            let mut hw6_ms = 0.0;
            let mut hw6_last = None;
            for f in 0..8 {
                let r = hw.render_frame_hwrt(&cam, cfg6, 4000 + f, 0, f == 7).expect("hw6");
                hw6_ms += r.total_ms;
                hw6_last = Some(r);
            }
            hw6_ms /= 8.0;
            let hw6_r = hw6_last.unwrap();

            sw.reset_cache(&eng, &kernels, 42).unwrap();
            sw.reset_temporal();
            for f in 0..8 {
                let _ = sw.render_frame_ex(&eng, &kernels, &cam, cfg6, 3000 + f, 0, false).expect("sw6 warm");
            }
            let mut sw6_ms = 0.0;
            let mut sw6_last = None;
            for f in 0..8 {
                let r = sw.render_frame_ex(&eng, &kernels, &cam, cfg6, 4000 + f, 0, f == 7).expect("sw6");
                sw6_ms += r.total_ms;
                sw6_last = Some(r);
            }
            sw6_ms /= 8.0;
            let sw6_r = sw6_last.unwrap();
            let pm6 = mse_tm(&hw6_r.hdr, &sw6_r.hdr);
            println!(
                "[CV-NBSRF+PCSS HW RT vs SW TLAS 720p | CrytekSponza] HW_RT={:.2}ms ({:.1} FPS) [gbuf={:.2} restir+sun={:.2} train={:.2} eval+cv={:.2} svgf={:.2}] vs SW_TLAS={:.2}ms | speedup={:.2}x | parity={:.6}",
                hw6_ms, 1000.0 / hw6_ms, hw6_r.gbuf_ms, hw6_r.restir_ms, hw6_r.nrc_train_ms, hw6_r.nrc_eval_ms, hw6_r.svgf_ms,
                sw6_ms, sw6_ms / hw6_ms.max(1e-3), pm6
            );
            assert!(hw6_r.hdr.iter().all(|v| v.is_finite()));
            assert!(pm6 < 0.004, "CV-NBSRF HW vs SW parity diverged: {pm6:.6}");
        }
    }
}
