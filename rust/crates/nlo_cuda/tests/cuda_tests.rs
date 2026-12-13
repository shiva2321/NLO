use nlo_core::nlom::{UfnoWeights, NUM_HARMONICS};
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::{solve_fgmres_cpu, vec_norm};
use nlo_core::transport_cpu::CpuTransport;
use nlo_core::ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
use nlo_cuda::{
    CudaEngine, CudaKrylovWorkspace, CudaSceneCache, CudaUfnoCache, CudaUfnoWeights, CudaUfnoWorkspace,
};

fn det_weights(bw: usize, modes: usize) -> UfnoWeights {
    let w0 = bw;
    let w1 = bw + 4;
    let w2 = bw + 8;
    let make_vec = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        let mut s = (seed as u64).wrapping_add(0x9E3779B97F4A7C15);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                let u = ((s & 0xFFFF) as f32) / 32768.0 - 1.0;
                u * scale
            })
            .collect()
    };
    UfnoWeights {
        base_width: bw,
        modes,
        w0,
        w1,
        w2,
        opt_e0_w: make_vec(w0 * 4 * 9, 1, 0.12),
        opt_e0_b: make_vec(w0, 2, 0.05),
        opt_e1_w: make_vec(w1 * w0 * 9, 3, 0.1),
        opt_e1_b: make_vec(w1, 4, 0.05),
        opt_e2_w: make_vec(w2 * w1 * 9, 5, 0.08),
        opt_e2_b: make_vec(w2, 6, 0.05),
        opt_gdir_w: make_vec(w0, 7, 0.1),
        opt_gdir_b: 0.0,
        e0_w: make_vec(w0 * (NUM_HARMONICS + 4) * 9, 8, 0.08),
        e1_w: make_vec(w1 * w0 * 9, 9, 0.08),
        e2_w: make_vec(w2 * w1 * 9, 10, 0.08),
        fno_w: make_vec(2 * modes * modes * w2 * w2 * 2, 11, 0.04),
        w_e2_w: make_vec(w2 * w2, 12, 0.08),
        d1_w: make_vec(w1 * (w2 + w1) * 9, 13, 0.07),
        d0_w: make_vec(w0 * (w1 + w0) * 9, 14, 0.07),
        harm_out_w: make_vec(NUM_HARMONICS * w0, 15, 0.08),
        sc0_w: make_vec(16 * (w2 + w0), 16, 0.08),
        sc0_b: make_vec(16, 17, 0.05),
        sc2_w: make_vec(16, 18, 0.08),
        sc2_b: 0.0,
    }
}

#[test]
fn test_cuda_ufno_forward_matches_cpu_64_and_128_and_aniso() {
    let eng = CudaEngine::new(0).expect("CUDA device 0 required");
    let wts = det_weights(14, 5);
    let cu_wts = CudaUfnoWeights::upload(&eng, &wts).unwrap();

    for (h, w, d, preset) in [
        (64usize, 64usize, 16usize, "Cornell Box + Fog"),
        (128usize, 128usize, 32usize, "God-Rays Slit Chamber (g=0.65)"),
    ] {
        let sc = SceneFields::preset(preset, h, w).unwrap();
        let cpu_t = CpuTransport::new(h, w, d, 1.0);
        let cpu_cache = CpuUfnoCache::prepare(&cpu_t, &sc, &wts);
        let mut cpu_ws = CpuUfnoWorkspace::new(h, w, d, &wts);

        let cu_sc = CudaSceneCache::upload(&eng, &sc, d, 1.0, 0.0).unwrap();
        let cu_cache = CudaUfnoCache::prepare(&eng, &cu_sc, &cu_wts).unwrap();
        let mut cu_ws = CudaUfnoWorkspace::new(&eng, h, w, sc.channels, &cu_wts).unwrap();

        let n = d * sc.channels * h * w;
        let v_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin() - 0.2 * ((i as f32) * 0.03).cos()).collect();
        let mut cpu_out = vec![0.0f32; n];
        ufno_forward_cpu(&wts, &v_host, &cpu_cache, &mut cpu_ws, &mut cpu_out);

        let v_dev = eng.stream.clone_htod(&v_host).unwrap();
        let mut z_dev = eng.stream.alloc_zeros::<f32>(n).unwrap();
        cu_ws.forward_view(&eng, &cu_sc, &cu_cache, &cu_wts, v_dev.slice(..), z_dev.slice_mut(..), false).unwrap();
        eng.sync().unwrap();
        let cu_out = eng.stream.clone_dtoh(&z_dev).unwrap();

        let diff_sq: f64 = cpu_out.iter().zip(cu_out.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let ref_sq: f64 = cpu_out.iter().map(|&a| (a as f64).powi(2)).sum();
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt();
        assert!(rel < 2e-4, "CUDA vs CPU U-FNO mismatch at {h}x{w} D={d}: rel={rel}");
    }
}

#[test]
fn test_cuda_solvers_analytical_furnace_and_cpu_parity() {
    let eng = CudaEngine::new(0).unwrap();
    let (h, w, d) = (32, 32, 16);
    let mut sc = SceneFields::blank_room(h, w, 3);
    sc.albedo.fill(1.0);
    sc.sigma_a.fill(0.5);
    sc.sigma_s.fill(0.4);
    sc.vol_emission.fill(1.0);

    let cu_sc = CudaSceneCache::upload(&eng, &sc, d, 1.0, 0.0).unwrap();
    let mut kw = CudaKrylovWorkspace::new(&eng, d, 3, h, w, 30).unwrap();

    let wts = det_weights(12, 4);
    let cu_wts = CudaUfnoWeights::upload(&eng, &wts).unwrap();
    let cu_uc = CudaUfnoCache::prepare(&eng, &cu_sc, &cu_wts).unwrap();
    let mut u_ws = CudaUfnoWorkspace::new(&eng, h, w, 3, &cu_wts).unwrap();

    let r_fg = kw.solve_fgmres(&eng, &cu_sc, Some((&cu_wts, &cu_uc, &mut u_ws)), 40, Some(1e-5), false).unwrap();
    let r_gm = kw.solve_fgmres(&eng, &cu_sc, None, 40, Some(1e-5), false).unwrap();
    let r_bi = kw.solve_bicgstab(&eng, &cu_sc, 40, Some(1e-5)).unwrap();
    let r_aa = kw.solve_anderson(&eng, &cu_sc, 5, 40, Some(1e-5)).unwrap();
    let r_si = kw.solve_source_iter(&eng, &cu_sc, 60, Some(1e-5)).unwrap();

    for (name, res) in [("FGMRES", &r_fg), ("GMRES", &r_gm), ("BiCGSTAB", &r_bi), ("Anderson", &r_aa), ("SI", &r_si)] {
        assert!(res.rel_residual < 1e-4, "{name} rel_res={}", res.rel_residual);
        let mid = res.radiance[16 * 32 + 16];
        assert!((mid - 2.0).abs() < 1e-3, "{name} equilibrium={mid}");
    }

    // Check CPU vs CUDA GMRES radiance parity on heterogeneous Cornell+Fog
    let sc_c = SceneFields::preset("Cornell Box + Fog", 64, 64).unwrap();
    let cu_sc_c = CudaSceneCache::upload(&eng, &sc_c, 16, 1.0, 0.0).unwrap();
    let mut kw64 = CudaKrylovWorkspace::new(&eng, 16, 3, 64, 64, 30).unwrap();
    let cu_res = kw64.solve_fgmres(&eng, &cu_sc_c, None, 30, Some(1e-5), false).unwrap();

    let cpu_eng = CpuTransport::new(64, 64, 16, 1.0);
    let cpu_res = solve_fgmres_cpu(&cpu_eng, &sc_c, None, 30, Some(1e-5), 30);

    let diff: Vec<f32> = cu_res.radiance.iter().zip(cpu_res.radiance.iter()).map(|(a, b)| a - b).collect();
    let rel_sol = vec_norm(&diff) / (vec_norm(&cpu_res.radiance) + 1e-8);
    assert!(rel_sol < 2e-4, "CUDA vs CPU GMRES solution mismatch: rel={rel_sol}");
}
