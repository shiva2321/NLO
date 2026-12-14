use nlo_core::nlom::{UfnoWeights, NUM_HARMONICS};
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::{solve_fgmres_cpu, vec_norm};
use nlo_core::transport_cpu::CpuTransport;
use nlo_core::ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
use nlo_cuda::{
    optimize_lamp_powers_cuda, CudaEngine, CudaInverseWorkspace, CudaKrylovWorkspace, CudaSceneCache,
    CudaUfnoCache, CudaUfnoWeights, CudaUfnoWorkspace,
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

#[test]
fn test_cuda_warm_start_and_inverse_lamps() {
    let eng = CudaEngine::new(0).unwrap();
    let (h, w, d) = (24, 24, 16);
    let mut base = SceneFields::blank_room(h, w, 3);
    base.add_fog_blob(0.5, 0.5, 0.25, 0.15, 0.85);
    let hw = h * w;

    // 1) Temporal warm-start reduces sweeps on a small emitter perturbation
    let sc1 = SceneFields::preset("Cornell Box + Fog", 64, 64).unwrap();
    let mut sc2 = sc1.clone();
    sc2.vol_emission[32 * 64 + 32] += 1.0;
    let cu_sc1 = CudaSceneCache::upload(&eng, &sc1, 16, 1.0, 0.0).unwrap();
    let cu_sc2 = CudaSceneCache::upload(&eng, &sc2, 16, 1.0, 0.0).unwrap();
    let mut kw64 = CudaKrylovWorkspace::new(&eng, 16, 3, 64, 64, 30).unwrap();
    let r1 = kw64.solve_bicgstab(&eng, &cu_sc1, 40, Some(1e-4)).unwrap();
    let r2_cold = kw64.solve_bicgstab(&eng, &cu_sc2, 40, Some(1e-4)).unwrap();
    let r2_warm = kw64.solve_bicgstab_ext(&eng, &cu_sc2, None, 40, Some(1e-4), Some(&r1.radiance), None).unwrap();
    assert!(r2_warm.rel_residual < 2e-4);
    assert!(r2_warm.sweeps <= r2_cold.sweeps, "warm={} cold={}", r2_warm.sweeps, r2_cold.sweeps);

    // 2) GPU inverse adjoint matches finite diff (<3%) and recovers hidden lamp RGB (<5%)
    let mut lamp_masks = vec![0.0f32; 2 * hw];
    for y in 4..7 {
        for x in 4..7 {
            lamp_masks[y * w + x] = 1.0;
        }
    }
    for y in 17..20 {
        for x in 17..20 {
            lamp_masks[hw + y * w + x] = 1.0;
        }
    }
    let true_p = [3.8f32, 1.1, 0.5, 0.6, 2.4, 4.2];
    let mut sc_true = base.clone();
    for m in 0..2 {
        for c in 0..3 {
            for p in 0..hw {
                sc_true.vol_emission[c * hw + p] += lamp_masks[m * hw + p] * true_p[m * 3 + c];
            }
        }
    }
    let cpu_eng = CpuTransport::new(h, w, d, 1.0);
    let ref_sol = solve_fgmres_cpu(&cpu_eng, &sc_true, None, 60, Some(1e-6), 30);
    let target_phi = cpu_eng.fluence(&ref_sol.radiance, 3);
    let target_mask: Vec<f32> = base.solid.iter().map(|&s| 1.0 - s).collect();

    let mut cu_base = CudaSceneCache::upload(&eng, &base, d, 1.0, 0.0).unwrap();
    let mut kw24 = CudaKrylovWorkspace::new(&eng, d, 3, h, w, 30).unwrap();
    let mut inv_ws = CudaInverseWorkspace::new(&eng, &cu_base, &lamp_masks, 2, &target_phi, &target_mask).unwrap();
    let p_test = [1.5f32; 6];
    let (_, an_g, _) = inv_ws
        .eval_loss_and_grad(&eng, &mut cu_base, &mut kw24, None, &p_test, 16, 1e-6, None)
        .unwrap();
    let eps = 1e-2f32;
    let mut fd_g = [0.0f32; 6];
    for i in 0..6 {
        let mut pp = p_test; pp[i] += eps;
        let mut pm = p_test; pm[i] -= eps;
        let (lp, _, _) = inv_ws.eval_loss_and_grad(&eng, &mut cu_base, &mut kw24, None, &pp, 16, 1e-6, None).unwrap();
        let (lm, _, _) = inv_ws.eval_loss_and_grad(&eng, &mut cu_base, &mut kw24, None, &pm, 16, 1e-6, None).unwrap();
        fd_g[i] = (lp - lm) / (2.0 * eps);
    }
    let diff_n = an_g.iter().zip(fd_g.iter()).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt();
    let fd_n = fd_g.iter().map(|b| b * b).sum::<f32>().sqrt();
    assert!(diff_n / (fd_n + 1e-8) < 0.04, "CUDA rel grad err={}", diff_n / fd_n);

    let res = optimize_lamp_powers_cuda(
        &eng, &base, d, &lamp_masks, 2, &p_test, &target_phi, &target_mask, 40, 0.28, 16, None,
    ).unwrap();
    assert!(res.loss_history.last().unwrap() < &(0.01 * res.loss_history[0]));
    for (&pred, &truth) in res.powers.iter().zip(true_p.iter()) {
        assert!((pred - truth).abs() / truth < 0.05, "pred={pred}, truth={truth}");
    }
}

#[test]
fn test_cuda_3d_ufno_and_solvers_parity_and_furnace() {
    use nlo_core::nlom3::{Ufno3dWeights, NUM_SH_BASIS};
    use nlo_core::transport_3d::{CpuTransport3D, SceneFields3D};
    use nlo_core::ufno_3d_cpu::{
        solve_fgmres_3d_cpu, ufno3d_forward_cpu, CpuUfno3dCache, CpuUfno3dWorkspace,
    };
    use nlo_cuda::cuda_3d::{
        Cuda3dKernels, CudaKrylov3dWorkspace, CudaScene3dCache, CudaUfno3dCache, CudaUfno3dWeights,
        CudaUfno3dWorkspace,
    };

    let eng = CudaEngine::new(0).expect("CUDA device 0 required");
    let k3d = Cuda3dKernels::new(&eng).expect("3D CUDA CUBIN load failed");

    let (bw, modes) = (8usize, 3usize);
    let (w0, w1, w2) = (bw, bw + 4, bw + 8);
    let make_vec = |n: usize, seed: usize, scale: f32| -> Vec<f32> {
        let mut s = (seed as u64).wrapping_add(0x9E3779B97F4A7C15);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s & 0xFFFF) as f32) / 32768.0 - 1.0) * scale
            })
            .collect()
    };
    let wts = Ufno3dWeights {
        base_width: bw,
        modes,
        w0,
        w1,
        w2,
        opt_e0_w: make_vec(w0 * 4 * 27, 201, 0.08),
        opt_e0_b: make_vec(w0, 202, 0.04),
        opt_e1_w: make_vec(w1 * w0 * 27, 203, 0.06),
        opt_e1_b: make_vec(w1, 204, 0.04),
        opt_e2_w: make_vec(w2 * w1 * 27, 205, 0.05),
        opt_e2_b: make_vec(w2, 206, 0.04),
        opt_gdir_w: make_vec(w0, 207, 0.08),
        opt_gdir_b: 0.0,
        e0_w: make_vec(w0 * (NUM_SH_BASIS + 5) * 27, 208, 0.05),
        e1_w: make_vec(w1 * w0 * 27, 209, 0.05),
        e2_w: make_vec(w2 * w1 * 27, 210, 0.04),
        fno_w: make_vec(4 * modes * modes * modes * w2 * w2 * 2, 211, 0.03),
        w_e2_w: make_vec(w2 * w2, 212, 0.05),
        d1_w: make_vec(w1 * (w2 + w1) * 27, 213, 0.04),
        d0_w: make_vec(w0 * (w1 + w0) * 27, 214, 0.04),
        harm_out_w: make_vec(NUM_SH_BASIS * w0, 215, 0.06),
        sc0_w: make_vec(16 * (w2 + w0), 216, 0.05),
        sc0_b: make_vec(16, 217, 0.04),
        sc2_w: make_vec(16, 218, 0.05),
        sc2_b: 0.0,
    };
    let cu_wts = CudaUfno3dWeights::upload(&eng, &wts).unwrap();

    // 1. Check U-FNO 3D CUDA vs CPU parity on both pow2 (32^3 -> 8^3 SMEM FFT) and non-pow2 (24^3 -> 6^3 DFT) + phase_g != 0
    for (dz, h, w, d, g) in [(32usize, 32usize, 32usize, 24usize, 0.55f32), (24, 24, 24, 18, 0.0)] {
        let mut sc = SceneFields3D::preset_cornell_3d(dz, h, w);
        sc.phase_g = g;
        let cpu_t = CpuTransport3D::new(dz, h, w, d, 1.0);
        let cpu_cache = CpuUfno3dCache::prepare(&cpu_t, &sc, &wts);
        let mut cpu_ws = CpuUfno3dWorkspace::new(dz, h, w, d, &wts);

        let cu_sc = CudaScene3dCache::upload(&eng, &k3d, &sc, d, 1.0, 0.0).unwrap();
        let cu_cache = CudaUfno3dCache::prepare(&eng, &k3d, &cu_sc, &cu_wts).unwrap();
        let mut cu_ws = CudaUfno3dWorkspace::new(&eng, dz, h, w, sc.channels, &cu_wts).unwrap();

        let n = d * sc.channels * dz * h * w;
        let v_host: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin() - 0.3 * ((i as f32) * 0.05).cos()).collect();
        let mut cpu_out = vec![0.0f32; n];
        ufno3d_forward_cpu(&wts, &v_host, &cpu_cache, &mut cpu_ws, &mut cpu_out);

        let v_dev = eng.stream.clone_htod(&v_host).unwrap();
        let mut z_dev = eng.stream.alloc_zeros::<f32>(n).unwrap();
        cu_ws.forward_view(&eng, &k3d, &cu_sc, &cu_cache, &cu_wts, v_dev.slice(..), z_dev.slice_mut(..), false).unwrap();
        eng.sync().unwrap();
        let cu_out = eng.stream.clone_dtoh(&z_dev).unwrap();

        let diff_sq: f64 = cpu_out.iter().zip(cu_out.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
        let ref_sq: f64 = cpu_out.iter().map(|&a| (a as f64).powi(2)).sum();
        let rel = (diff_sq / (ref_sq + 1e-12)).sqrt();
        assert!(rel < 2e-4, "3D CUDA vs CPU U-FNO mismatch at {dz}x{h}x{w} g={g}: rel={rel}");
    }

    // 2. 3D White Furnace I* = 2.0 on CUDA + CPU GMRES radiance parity
    let (dz, h, w, d) = (16usize, 16usize, 16usize, 18usize);
    let mut sc_f = SceneFields3D::blank_room(dz, h, w, 1);
    sc_f.albedo.fill(1.0);
    sc_f.sigma_a.fill(0.5);
    sc_f.sigma_s.fill(0.4);
    sc_f.vol_emission.fill(1.0);

    let cu_sc_f = CudaScene3dCache::upload(&eng, &k3d, &sc_f, d, 1.0, 0.0).unwrap();
    let cu_uc_f = CudaUfno3dCache::prepare(&eng, &k3d, &cu_sc_f, &cu_wts).unwrap();
    let mut cu_ws_f = CudaUfno3dWorkspace::new(&eng, dz, h, w, 1, &cu_wts).unwrap();
    let mut kw3 = CudaKrylov3dWorkspace::new(&eng, d, 1, dz, h, w, 24).unwrap();

    let r_fg = kw3.solve_fgmres_ext(&eng, &k3d, &cu_sc_f, Some((&cu_wts, &cu_uc_f, &mut cu_ws_f)), None, 40, Some(1e-5), None).unwrap();
    let r_gm = kw3.solve_fgmres_ext(&eng, &k3d, &cu_sc_f, None, None, 40, Some(1e-5), None).unwrap();
    let r_bi = kw3.solve_bicgstab_ext(&eng, &k3d, &cu_sc_f, None, 40, Some(1e-5), None).unwrap();
    let r_si = kw3.solve_source_iter(&eng, &k3d, &cu_sc_f, 60, Some(1e-5)).unwrap();
    let mid_idx = 8 * 16 * 16 + 8 * 16 + 8;
    for (name, res) in [("3D-CU-FGMRES", &r_fg), ("3D-CU-GMRES", &r_gm), ("3D-CU-BiCG", &r_bi), ("3D-CU-SI", &r_si)] {
        assert!(res.rel_residual < 1e-4, "{name} rel={}", res.rel_residual);
        assert!((res.radiance[mid_idx] - 2.0).abs() < 1e-3, "{name} eq={}", res.radiance[mid_idx]);
    }

    // Check CPU vs CUDA 3D Cornell Box radiance parity
    let sc_c = SceneFields3D::preset_cornell_3d(16, 16, 16);
    let cu_sc_c = CudaScene3dCache::upload(&eng, &k3d, &sc_c, d, 1.0, 0.0).unwrap();
    let mut kw_c = CudaKrylov3dWorkspace::new(&eng, d, 3, 16, 16, 16, 24).unwrap();
    let cu_c_res = kw_c.solve_fgmres_ext(&eng, &k3d, &cu_sc_c, None, None, 30, Some(1e-5), None).unwrap();
    let cpu_c = CpuTransport3D::new(16, 16, 16, d, 1.0);
    let cpu_c_res = solve_fgmres_3d_cpu(&cpu_c, &sc_c, None, 30, Some(1e-5), 24);
    let diff: Vec<f32> = cu_c_res.radiance.iter().zip(cpu_c_res.radiance.iter()).map(|(a, b)| a - b).collect();
    let rel_sol = vec_norm(&diff) / (vec_norm(&cpu_c_res.radiance) + 1e-8);
    assert!(rel_sol < 2e-4, "CUDA vs CPU 3D GMRES parity fail: rel={rel_sol}");
}
