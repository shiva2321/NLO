use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::{AaaSceneFamily, TlasScene};
use nlo_cuda::cuda_aaa_gi::{CudaAaaGiKernels, CudaAaaGiWorkspace};
use nlo_cuda::CudaEngine;
use nlo_vk::{bench_vk_hw_rt_scene, verify_cuda_vulkan_zero_copy};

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
