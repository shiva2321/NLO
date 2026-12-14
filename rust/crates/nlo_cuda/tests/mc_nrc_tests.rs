use nlo_core::mc_3d::{render_mc_3d_cpu, McCamera3D, McScene3D};
use nlo_cuda::cuda_mc::{CudaMcNrcKernels, CudaMcScene, CudaNrcWorkspace};
use nlo_cuda::CudaEngine;

fn mse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let s: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
    s / (a.len() as f64)
}

#[test]
fn cuda_mc_furnace_and_cpu_parity() {
    let eng = CudaEngine::new(0).expect("CUDA device required");
    let k_mc = CudaMcNrcKernels::new(&eng).expect("MC kernels loaded");
    let cam = McCamera3D::default_cornell();

    // 1. Exact analytical White Furnace: a=0.6, Le=1.0 -> I* = 2.5
    let furn = McScene3D::furnace(0.6, 1.0);
    let cu_furn = CudaMcScene::upload(&eng, &furn).unwrap();
    let mut ws = CudaNrcWorkspace::new(&eng, 2048, 64, 64, 123).unwrap();
    let res_f = ws.render_pure_mc(&eng, &k_mc, &cu_furn, &cam, 32, 32, 128, 32, 777).unwrap();
    let mean_f: f32 = res_f.hdr.iter().sum::<f32>() / (res_f.hdr.len() as f32);
    assert!(
        (mean_f - 2.5).abs() < 0.05,
        "CUDA white furnace expected 2.5, got {mean_f}"
    );

    // 2. Cornell + Fog CPU vs CUDA unbiased mean parity
    let cornell = McScene3D::cornell_continuous(true);
    let cu_c = CudaMcScene::upload(&eng, &cornell).unwrap();
    let cu_img = ws.render_pure_mc(&eng, &k_mc, &cu_c, &cam, 32, 32, 256, 8, 999).unwrap();
    let cpu_img = render_mc_3d_cpu(&cornell, &cam, 32, 32, 128, 8, 999);
    let rel_diff = {
        let num = mse(&cu_img.hdr, &cpu_img.hdr).sqrt();
        let norm: f64 = (cu_img.hdr.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / cu_img.hdr.len() as f64).sqrt();
        num / norm.max(1e-6)
    };
    assert!(
        rel_diff < 0.08,
        "CUDA vs CPU continuous MC Cornell+Fog mismatch: rel_diff={rel_diff}"
    );
}

#[test]
fn cuda_online_nrc_learns_without_precomputed_data_and_clears_controls() {
    let eng = CudaEngine::new(0).expect("CUDA device required");
    let k_mc = CudaMcNrcKernels::new(&eng).expect("MC kernels loaded");
    let cam = McCamera3D::default_cornell();
    let (w, h) = (64usize, 64usize);
    let mut ws = CudaNrcWorkspace::new(&eng, 2048, w, h, 42).unwrap();
    for use_fog in [false, true] {
        let mut cornell = McScene3D::cornell_continuous(use_fog);
        for w_m in &mut cornell.walls {
            for c in 0..3 {
                w_m.albedo[c] = (w_m.albedo[c] * 1.15).min(0.95);
            }
        }
        let cu_sc = CudaMcScene::upload(&eng, &cornell).unwrap();
        let ref_img = ws.render_pure_mc(&eng, &k_mc, &cu_sc, &cam, w, h, 512, 12, 2026).unwrap();
        let direct_64 = ws.render_pure_mc(&eng, &k_mc, &cu_sc, &cam, w, h, 64, 1, 333).unwrap();
        let indirect_gt: Vec<f32> = ref_img.hdr.iter().zip(direct_64.hdr.iter()).map(|(&r, &d)| (r - d).max(0.0)).collect();

        ws.reset(&eng, 101, -2.0).unwrap();
        for s in 0..64u64 {
            ws.step_online(&eng, &k_mc, &cu_sc, &cam, 1.0, 2048, 0.015, 1e-4, 0.94, 5000 + s, true, true, true).unwrap();
        }
        let blind = ws.render_with_nrc(&eng, &k_mc, &cu_sc, &cam, w, h, 64, 0, 333, true, true).unwrap();
        let ind_blind: Vec<f32> = blind.hdr.iter().zip(direct_64.hdr.iter()).map(|(&r, &d)| r - d).collect();

        ws.reset(&eng, 101, -2.0).unwrap();
        for s in 0..64u64 {
            ws.step_online(&eng, &k_mc, &cu_sc, &cam, 1.0, 2048, 0.015, 1e-4, 0.94, 5000 + s, false, true, true).unwrap();
        }
        let onl_untr_tmp = {
            let mut ws2 = CudaNrcWorkspace::new(&eng, 2048, w, h, 101).unwrap();
            ws2.render_with_nrc(&eng, &k_mc, &cu_sc, &cam, w, h, 64, 0, 333, false, true).unwrap()
        };
        let ind_untr: Vec<f32> = onl_untr_tmp.hdr.iter().zip(direct_64.hdr.iter()).map(|(&r, &d)| r - d).collect();
        let onl = ws.render_with_nrc(&eng, &k_mc, &cu_sc, &cam, w, h, 64, 0, 333, false, true).unwrap();
        let ind_onl: Vec<f32> = onl.hdr.iter().zip(direct_64.hdr.iter()).map(|(&r, &d)| r - d).collect();

        // Check diffuse-only walls border vs full image
        let (mut so, mut sb, mut su, mut sz, mut cnt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
        for py in 0..h {
            for px in 0..w {
                if (18..54).contains(&py) && (16..50).contains(&px) { continue; }
                for c in 0..3 {
                    let i = (py * w + px) * 3 + c;
                    so += ((ind_onl[i] - indirect_gt[i]) as f64).powi(2);
                    sb += ((ind_blind[i] - indirect_gt[i]) as f64).powi(2);
                    su += ((ind_untr[i] - indirect_gt[i]) as f64).powi(2);
                    sz += (indirect_gt[i] as f64).powi(2);
                    cnt += 1;
                }
            }
        }
        let m_onl = so / cnt as f64;
        let m_bld = sb / cnt as f64;
        let m_unt = su / cnt as f64;
        let m_zer = sz / cnt as f64;
        eprintln!("[fog={use_fog} | border diffuse ind_mse] onl={m_onl:.6}, blind={m_bld:.6}, untr={m_unt:.6}, zero={m_zer:.6}");
        assert!(m_onl < m_bld * 0.88 && m_onl < m_unt * 0.72);
    }

    // 512x512 HD fused timing benchmark
    let cornell = McScene3D::cornell_continuous(true);
    let cu_sc = CudaMcScene::upload(&eng, &cornell).unwrap();
    let mut ws_hd = CudaNrcWorkspace::new(&eng, 2048, 512, 512, 42).unwrap();
    let _ = ws_hd.step_online(&eng, &k_mc, &cu_sc, &cam, 1.0, 2048, 0.015, 1e-4, 0.94, 5000, false, true, true).unwrap();
    let t_tr = std::time::Instant::now();
    for s in 0..16u64 {
        ws_hd.step_online(&eng, &k_mc, &cu_sc, &cam, 1.0, 2048, 0.015, 1e-4, 0.94, 5001 + s, false, true, true).unwrap();
    }
    eng.sync().unwrap();
    let tr16 = t_tr.elapsed().as_secs_f64() * 1000.0;
    let r_pure_8 = ws_hd.render_pure_mc(&eng, &k_mc, &cu_sc, &cam, 512, 512, 8, 12, 333).unwrap();
    let r_nrc_1 = ws_hd.render_with_nrc(&eng, &k_mc, &cu_sc, &cam, 512, 512, 1, 0, 333, false, true).unwrap();
    let r_nrc_2 = ws_hd.render_with_nrc(&eng, &k_mc, &cu_sc, &cam, 512, 512, 2, 0, 333, false, true).unwrap();
    let r_nrc_b1 = ws_hd.render_with_nrc(&eng, &k_mc, &cu_sc, &cam, 512, 512, 1, 1, 333, false, false).unwrap();
    eprintln!(
        "512x512 FUSED SoA+SMEM: 16 online train steps={tr16:.2}ms | Pure 8spp={:.2}ms | NRC b=0 1spp={:.2}ms | 2spp={:.2}ms | NRC b=1 1spp={:.2}ms",
        r_pure_8.elapsed_ms, r_nrc_1.elapsed_ms, r_nrc_2.elapsed_ms, r_nrc_b1.elapsed_ms
    );
}

#[test]
fn cuda_nrc_synthetic_3d_spatial_fit_verifies_backprop() {
    let eng = CudaEngine::new(0).expect("CUDA device required");
    let k_mc = CudaMcNrcKernels::new(&eng).expect("MC kernels loaded");
    let n = 1024usize;
    let mut ws = CudaNrcWorkspace::new(&eng, 2048, 64, 64, 42).unwrap();
    let mut geom = vec![0.0f32; n * 16];
    let mut target = vec![0.0f32; n * 3];
    for i in 0..n {
        let px = ((i as f32 * 0.6180339).fract()) * 2.0 - 1.0;
        let py = ((i as f32 * 0.3819660).fract()) * 2.0 - 1.0;
        let pz = ((i as f32 * 0.7548777).fract()) * 2.0 - 1.0;
        geom[i * 16 + 0] = px;
        geom[i * 16 + 1] = py;
        geom[i * 16 + 2] = pz;
        geom[i * 16 + 6] = 0.0;
        geom[i * 16 + 7] = 1.0;
        geom[i * 16 + 9] = 0.8;
        geom[i * 16 + 10] = 0.8;
        geom[i * 16 + 11] = 0.8;
        geom[i * 16 + 12] = 0.9;
        geom[i * 16 + 15] = 1.0;
        // Strongly varying 3D signal (left bright red, right dark blue)
        target[i * 3 + 0] = 0.8 * (0.1 + 0.8 * (0.5 - 0.5 * px));
        target[i * 3 + 1] = 0.8 * (0.2 + 0.5 * (0.5 + 0.5 * py));
        target[i * 3 + 2] = 0.8 * (0.1 + 0.8 * (0.5 + 0.5 * px));
    }
    let mut mse_last = 1.0;
    for st in 0..80 {
        let pred = ws.step_supervised_batch(&eng, &k_mc, &geom, &target, 0.015, 0.9, false).unwrap();
        if st == 0 || st == 15 || st == 79 {
            mse_last = mse(&pred, &target);
            eprintln!("Synthetic 3D fit step={st:2}: mse={mse_last:.6}");
        }
    }
    assert!(mse_last < 1e-3, "Backprop failed to fit synthetic 3D field: mse={mse_last}");
}
