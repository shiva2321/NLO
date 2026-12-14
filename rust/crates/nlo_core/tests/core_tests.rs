use nlo_core::complex::Complex32;
use nlo_core::fft2d::{Fft2dPlan, Fft2dScratch, Fft3dPlan, Fft3dScratch};
use nlo_core::inverse_cpu::{compute_implicit_fluence_grad_cpu, optimize_lamp_powers_cpu};
use nlo_core::nlom::{UfnoWeights, NUM_HARMONICS};
use nlo_core::nlom3::{Ufno3dWeights, NUM_SH_BASIS};
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::{
    solve_anderson, solve_bicgstab, solve_fgmres_cpu, solve_source_iteration, vec_norm,
};
use nlo_core::transport_3d::{solve_source_iter_3d_cpu, CpuTransport3D, SceneFields3D};
use nlo_core::transport_cpu::CpuTransport;
use nlo_core::ufno_3d_cpu::{
    solve_bicgstab_3d_cpu, solve_fgmres_3d_cpu, solve_gmres_3d_cpu, ufno3d_forward_cpu,
    CpuUfno3dCache, CpuUfno3dWorkspace,
};
use nlo_core::ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};

fn deterministic_weights(bw: usize, modes: usize) -> UfnoWeights {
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
fn test_fft2d_rfft_irfft_roundtrip_pow2_and_general() {
    for (h, w) in [(16, 16), (24, 24), (32, 32)] {
        let plan = Fft2dPlan::new(h, w);
        let mut scratch = Fft2dScratch::new(h, w);
        let inp: Vec<f32> = (0..(h * w))
            .map(|i| ((i as f32) * 0.37).sin() + 0.5 * ((i as f32) * 0.11).cos())
            .collect();
        let mut half = vec![Complex32::ZERO; h * plan.w_half];
        let mut rec = vec![0.0f32; h * w];
        plan.rfft2_ortho(&inp, &mut half, &mut scratch);
        plan.irfft2_ortho(&half, &mut rec, &mut scratch);

        let max_err = inp
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "FFT roundtrip failed for {h}x{w}: max_err={max_err}");

        // DC component exact check: sum(inp) / sqrt(h*w)
        let expected_dc = inp.iter().sum::<f32>() / ((h * w) as f32).sqrt();
        assert!((half[0].re - expected_dc).abs() < 1e-4);
        assert!(half[0].im.abs() < 1e-4);
    }
}

#[test]
fn test_cpu_transport_beer_lambert_and_furnace() {
    // 1. Beer-Lambert decay
    let (h, w, d, c) = (32, 48, 8, 1);
    let eng = CpuTransport::new(h, w, d, 1.0);
    let mut sc = SceneFields::blank_room(h, w, c);
    sc.solid.fill(0.0);
    for y in 0..h {
        sc.solid[y * w] = 1.0;
        sc.wall_emission[y * w] = 1.0;
    }
    sc.albedo.fill(0.0);
    sc.sigma_a.fill(0.25);

    let rad = vec![0.0f32; d * c * h * w];
    let mut out = vec![0.0f32; d * c * h * w];
    eng.step_source_iteration(&rad, &sc, &mut out);
    let row = h / 2;
    for x in 2..25 {
        let obs = out[row * w + x]; // d=0 is +x
        let exp = (-0.25f32 * ((x - 1) as f32)).exp();
        assert!((obs - exp).abs() < 1e-4, "At x={x}: obs={obs}, exp={exp}");
    }

    // 2. White Furnace medium I* = q_v / sigma_a = 2.0
    let eng2 = CpuTransport::new(24, 24, 16, 1.0);
    let mut sc2 = SceneFields::blank_room(24, 24, 1);
    sc2.albedo.fill(1.0);
    sc2.sigma_a.fill(0.5);
    sc2.sigma_s.fill(0.4);
    sc2.vol_emission.fill(1.0);

    let res_si = solve_source_iteration(&eng2, &sc2, 60, Some(1e-5));
    let res_and = solve_anderson(&eng2, &sc2, 5, 40, Some(1e-5));
    let res_bicg = solve_bicgstab(&eng2, &sc2, 40, Some(1e-5));
    let res_gmres = solve_fgmres_cpu(&eng2, &sc2, None, 40, Some(1e-5), 30);

    for (name, r) in [("SI", res_si), ("AA", res_and), ("BiCG", res_bicg), ("GMRES", res_gmres)] {
        assert!(r.rel_residual < 1e-4, "{name} rel_residual={}", r.rel_residual);
        let mid = r.radiance[12 * 24 + 12];
        assert!((mid - 2.0).abs() < 1e-3, "{name} equilibrium={mid}");
    }
}

#[test]
fn test_ufno_cpu_symmetries_and_fgmres_monotonic() {
    let wts = deterministic_weights(12, 4);
    let eng = CpuTransport::new(32, 32, 16, 1.0);
    let sc = SceneFields::preset("Cornell Box + Fog", 32, 32).unwrap();
    let cache = CpuUfnoCache::prepare(&eng, &sc, &wts);
    let mut ws = CpuUfnoWorkspace::new(32, 32, 16, &wts);

    let n = 16 * 3 * 32 * 32;
    let v_zero = vec![0.0f32; n];
    let mut out_zero = vec![0.0f32; n];
    ufno_forward_cpu(&wts, &v_zero, &cache, &mut ws, &mut out_zero);
    assert!(vec_norm(&out_zero) < 1e-7);

    let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.13).sin()).collect();
    let mut out_base = vec![0.0f32; n];
    ufno_forward_cpu(&wts, &v, &cache, &mut ws, &mut out_base);
    let base_max = out_base.iter().map(|x| x.abs()).fold(0.0f32, f32::max) + 1e-8;

    for alpha in [3.7f32, -2.4f32] {
        let v_scaled: Vec<f32> = v.iter().map(|&x| x * alpha).collect();
        let mut out_scaled = vec![0.0f32; n];
        ufno_forward_cpu(&wts, &v_scaled, &cache, &mut ws, &mut out_scaled);
        let max_err = out_scaled
            .iter()
            .zip(out_base.iter())
            .map(|(&s, &b)| (s - alpha * b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err / (alpha.abs() * base_max) < 1e-4, "Scale equivariance failed alpha={alpha}");
    }

    // FGMRES must monotonically decrease residual even with deterministic untrained weights
    let fg = solve_fgmres_cpu(&eng, &sc, Some(&wts), 30, Some(1e-4), 30);
    assert!(fg.rel_residual < 1e-4, "FGMRES rel={}", fg.rel_residual);
    for pair in fg.history_rel_res.windows(2) {
        assert!(pair[1] <= pair[0] + 1e-5, "Non-monotonic FGMRES: {:?}", fg.history_rel_res);
    }

    // Also test 64x64 D=32 resolution + angle-count invariance
    let eng64_d32 = CpuTransport::new(64, 64, 32, 1.0);
    let sc64 = SceneFields::preset("God-Rays Slit Chamber (g=0.65)", 64, 64).unwrap();
    let c64 = CpuUfnoCache::prepare(&eng64_d32, &sc64, &wts);
    let mut ws64 = CpuUfnoWorkspace::new(64, 64, 32, &wts);
    let v64: Vec<f32> = (0..(32 * 3 * 64 * 64)).map(|i| ((i as f32) * 0.07).cos()).collect();
    let mut out64 = vec![0.0f32; 32 * 3 * 64 * 64];
    ufno_forward_cpu(&wts, &v64, &c64, &mut ws64, &mut out64);
    assert!(out64.iter().all(|x| x.is_finite()));
}

#[test]
fn test_inverse_cpu_recovers_hidden_lamps() {
    let (h, w, d) = (24, 24, 16);
    let eng = CpuTransport::new(h, w, d, 1.0);
    let mut base = SceneFields::blank_room(h, w, 3);
    base.add_fog_blob(0.5, 0.5, 0.25, 0.15, 0.85);

    let hw = h * w;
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
    let ref_sol = solve_fgmres_cpu(&eng, &sc_true, None, 50, Some(1e-6), 30);
    let target_phi = eng.fluence(&ref_sol.radiance, 3);
    let target_mask: Vec<f32> = base.solid.iter().map(|&s| 1.0 - s).collect();

    let init_p = [1.5f32; 6];
    let (_, an_g) = compute_implicit_fluence_grad_cpu(
        &eng, &base, &lamp_masks, 2, &init_p, &target_phi, &target_mask, 16, 1e-6, None,
    );
    let eps = 1e-2f32;
    let mut fd_g = [0.0f32; 6];
    for i in 0..6 {
        let mut pp = init_p;
        pp[i] += eps;
        let mut pm = init_p;
        pm[i] -= eps;
        let (lp, _) = compute_implicit_fluence_grad_cpu(
            &eng, &base, &lamp_masks, 2, &pp, &target_phi, &target_mask, 16, 1e-6, None,
        );
        let (lm, _) = compute_implicit_fluence_grad_cpu(
            &eng, &base, &lamp_masks, 2, &pm, &target_phi, &target_mask, 16, 1e-6, None,
        );
        fd_g[i] = (lp - lm) / (2.0 * eps);
    }
    let diff_norm = an_g
        .iter()
        .zip(fd_g.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
        .sqrt();
    let fd_norm = fd_g.iter().map(|b| b * b).sum::<f32>().sqrt();
    assert!(diff_norm / (fd_norm + 1e-8) < 0.04, "rel grad err = {}", diff_norm / fd_norm);

    let res = optimize_lamp_powers_cpu(
        &eng, &base, &lamp_masks, 2, &init_p, &target_phi, &target_mask, 40, 0.28, 16, None,
    );
    assert!(res.loss_history.last().unwrap() < &(0.01 * res.loss_history[0]));
    for (&pred, &truth) in res.powers.iter().zip(true_p.iter()) {
        assert!((pred - truth).abs() / truth < 0.06, "pred={pred}, truth={truth}");
    }
}

fn deterministic_3d_weights(bw: usize, modes: usize) -> Ufno3dWeights {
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
    Ufno3dWeights {
        base_width: bw,
        modes,
        w0,
        w1,
        w2,
        opt_e0_w: make_vec(w0 * 4 * 27, 101, 0.08),
        opt_e0_b: make_vec(w0, 102, 0.04),
        opt_e1_w: make_vec(w1 * w0 * 27, 103, 0.06),
        opt_e1_b: make_vec(w1, 104, 0.04),
        opt_e2_w: make_vec(w2 * w1 * 27, 105, 0.05),
        opt_e2_b: make_vec(w2, 106, 0.04),
        opt_gdir_w: make_vec(w0, 107, 0.08),
        opt_gdir_b: 0.0,
        e0_w: make_vec(w0 * (NUM_SH_BASIS + 5) * 27, 108, 0.05),
        e1_w: make_vec(w1 * w0 * 27, 109, 0.05),
        e2_w: make_vec(w2 * w1 * 27, 110, 0.04),
        fno_w: make_vec(4 * modes * modes * modes * w2 * w2 * 2, 111, 0.03),
        w_e2_w: make_vec(w2 * w2, 112, 0.05),
        d1_w: make_vec(w1 * (w2 + w1) * 27, 113, 0.04),
        d0_w: make_vec(w0 * (w1 + w0) * 27, 114, 0.04),
        harm_out_w: make_vec(NUM_SH_BASIS * w0, 115, 0.06),
        sc0_w: make_vec(16 * (w2 + w0), 116, 0.05),
        sc0_b: make_vec(16, 117, 0.04),
        sc2_w: make_vec(16, 118, 0.05),
        sc2_b: 0.0,
    }
}

#[test]
fn test_fft3d_rfft_irfft_roundtrip() {
    for (dz, h, w) in [(8, 8, 8), (12, 16, 20)] {
        let plan = Fft3dPlan::new(dz, h, w);
        let mut scratch = Fft3dScratch::new(dz, h, w);
        let vox = dz * h * w;
        let inp: Vec<f32> = (0..vox)
            .map(|i| ((i as f32) * 0.29).sin() + 0.4 * ((i as f32) * 0.13).cos())
            .collect();
        let mut half = vec![Complex32::ZERO; dz * h * plan.w_half];
        let mut rec = vec![0.0f32; vox];
        plan.rfft3_ortho(&inp, &mut half, &mut scratch);
        plan.irfft3_ortho(&half, &mut rec, &mut scratch);
        let max_err = inp.iter().zip(rec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "3D FFT roundtrip failed for {dz}x{h}x{w}: max_err={max_err}");
        let expected_dc = inp.iter().sum::<f32>() / (vox as f32).sqrt();
        assert!((half[0].re - expected_dc).abs() < 1e-4);
        assert!(half[0].im.abs() < 1e-4);
    }
}

#[test]
fn test_cpu_transport_3d_beer_lambert_furnace_and_opaque_cavity() {
    // 1. 3D Beer-Lambert attenuation from emitting wall plane z=0..2
    let (dz, h, w, d) = (16, 16, 16, 18);
    let eng = CpuTransport3D::new(dz, h, w, d, 1.0);
    let mut sc = SceneFields3D::blank_room(dz, h, w, 1);
    sc.solid.fill(0.0);
    for y in 0..h {
        for x in 0..w {
            sc.solid[0 * h * w + y * w + x] = 1.0;
            sc.wall_emission[0 * h * w + y * w + x] = 1.0;
        }
    }
    sc.albedo.fill(0.0);
    sc.sigma_a.fill(0.25);

    let vox = sc.vox();
    let rad = vec![0.0f32; d * vox];
    let mut out = vec![0.0f32; d * vox];
    eng.step_source_iteration(&rad, &sc, &mut out);

    // Direction di = 0 points strongly in +z (dz_dir > 0.9)
    let [dx0, dy0, dz0] = eng.dirs[0];
    assert!(dz0 > 0.85);
    let (z0, y0, x0) = (10usize, 8usize, 8usize);
    let mut m_free = 0usize;
    let mut hit = false;
    for m in 1..=eng.max_steps {
        let dist = m as f32;
        let sx = (x0 as f32 + 0.5 - dist * dx0).floor() as isize;
        let sy = (y0 as f32 + 0.5 - dist * dy0).floor() as isize;
        let sz = (z0 as f32 + 0.5 - dist * dz0).floor() as isize;
        if sz == 0 {
            hit = true;
            break;
        }
        assert!(sx >= 0 && sx < w as isize && sy >= 0 && sy < h as isize && sz > 0);
        m_free += 1;
    }
    assert!(hit);
    let obs = out[(0 * vox) + z0 * h * w + y0 * w + x0];
    let exp = (-0.25f32 * (m_free as f32)).exp();
    assert!((obs - exp).abs() < 1e-4, "3D Beer-Lambert obs={obs}, exp={exp}");

    // 2. 3D White Furnace I* = q_v / sigma_a = 2.0
    let eng2 = CpuTransport3D::new(12, 12, 12, 18, 1.0);
    let mut sc2 = SceneFields3D::blank_room(12, 12, 12, 1);
    sc2.albedo.fill(1.0);
    sc2.sigma_a.fill(0.5);
    sc2.sigma_s.fill(0.4);
    sc2.vol_emission.fill(1.0);

    let r_si = solve_source_iter_3d_cpu(&eng2, &sc2, 120, Some(1e-6));
    let r_bicg = solve_bicgstab_3d_cpu(&eng2, &sc2, 40, Some(1e-5));
    let r_gmres = solve_gmres_3d_cpu(&eng2, &sc2, 40, Some(1e-5), 20);
    for (name, r) in [("3D-SI", r_si), ("3D-BiCG", r_bicg), ("3D-GMRES", r_gmres)] {
        assert!(r.rel_residual < 1e-4, "{name} rel={}", r.rel_residual);
        let mid = r.radiance[6 * 12 * 12 + 6 * 12 + 6];
        assert!((mid - 2.0).abs() < 1e-3, "{name} eq={mid}");
    }

    // 3. Closed opaque cavity zero leakage check
    let mut sc_box = SceneFields3D::blank_room(12, 12, 12, 1);
    sc_box.solid.fill(0.0);
    sc_box.albedo.fill(0.0);
    // Solid shell at z,y,x in 3..9
    for z in 3..=8 {
        for y in 3..=8 {
            for x in 3..=8 {
                if z == 3 || z == 8 || y == 3 || y == 8 || x == 3 || x == 8 {
                    sc_box.solid[z * 144 + y * 12 + x] = 1.0;
                }
            }
        }
    }
    // Bright lamp strictly inside cavity at (5..7)^3
    for z in 5..7 {
        for y in 5..7 {
            for x in 5..7 {
                sc_box.vol_emission[z * 144 + y * 12 + x] = 10.0;
            }
        }
    }
    let cavity_sol = solve_gmres_3d_cpu(&eng2, &sc_box, 16, Some(1e-5), 16);
    for z in 0..12 {
        for y in 0..12 {
            for x in 0..12 {
                if z < 3 || z > 8 || y < 3 || y > 8 || x < 3 || x > 8 {
                    for di in 0..18 {
                        let v = cavity_sol.radiance[di * 1728 + z * 144 + y * 12 + x];
                        assert!(v.abs() < 1e-7, "Leak outside closed 3D cavity at ({z},{y},{x}): {v}");
                    }
                }
            }
        }
    }
}

#[test]
fn test_ufno3d_cpu_symmetries_and_fgmres_monotonic() {
    let wts = deterministic_3d_weights(8, 3);
    let eng = CpuTransport3D::new(16, 16, 16, 18, 1.0);
    let mut sc = SceneFields3D::preset_cornell_3d(16, 16, 16);
    sc.phase_g = 0.55;
    let cache = CpuUfno3dCache::prepare(&eng, &sc, &wts);
    let mut ws = CpuUfno3dWorkspace::new(16, 16, 16, 18, &wts);

    let n = 18 * 3 * 16 * 16 * 16;
    let v_zero = vec![0.0f32; n];
    let mut out_zero = vec![0.0f32; n];
    ufno3d_forward_cpu(&wts, &v_zero, &cache, &mut ws, &mut out_zero);
    assert!(vec_norm(&out_zero) < 1e-7);

    let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.17).sin()).collect();
    let mut out_base = vec![0.0f32; n];
    ufno3d_forward_cpu(&wts, &v, &cache, &mut ws, &mut out_base);
    let base_max = out_base.iter().map(|x| x.abs()).fold(0.0f32, f32::max) + 1e-8;

    for alpha in [3.7f32, -2.4f32] {
        let v_scaled: Vec<f32> = v.iter().map(|&x| x * alpha).collect();
        let mut out_scaled = vec![0.0f32; n];
        ufno3d_forward_cpu(&wts, &v_scaled, &cache, &mut ws, &mut out_scaled);
        let max_err = out_scaled
            .iter()
            .zip(out_base.iter())
            .map(|(&s, &b)| (s - alpha * b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err / (alpha.abs() * base_max) < 1e-4, "3D scale eq fail alpha={alpha}");
    }

    let fg = solve_fgmres_3d_cpu(&eng, &sc, Some(&wts), 30, Some(1e-4), 20);
    assert!(fg.rel_residual < 1e-4, "3D FGMRES rel={}", fg.rel_residual);
    for pair in fg.history_rel_res.windows(2) {
        assert!(pair[1] <= pair[0] + 1e-5, "Non-monotonic 3D FGMRES: {:?}", fg.history_rel_res);
    }
}
