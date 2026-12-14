use nlo_core::inverse_3d::compute_implicit_fluence_grad_3d_cpu;
use nlo_core::transport_3d::{CpuTransport3D, SceneFields3D};
use nlo_core::ufno_3d_cpu::solve_fgmres_3d_cpu;
use nlo_cuda::cuda_3d::Cuda3dKernels;
use nlo_cuda::cuda_inv3d::{
    compute_implicit_fluence_grad_3d_cuda, optimize_lamp_powers_3d_cuda, CudaInv3dKernels,
};
use nlo_cuda::CudaEngine;

fn build_3d_inv_test_setup(grid: usize, dirs: usize) -> (SceneFields3D, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut base = SceneFields3D::preset_cornell_3d(grid, grid, grid);
    base.wall_emission.fill(0.0);
    base.vol_emission.fill(0.0);
    let vox = base.vox();
    let hw = grid * grid;

    // Two spatial lamps inside the 3D Cornell enclosure: exposed inner ceiling (y=1) + floating volumetric strip
    let mut lamp_masks = vec![0.0f32; 2 * vox];
    for z in (grid / 3)..(2 * grid / 3) {
        for x in (grid / 4)..(grid / 2) {
            lamp_masks[z * hw + 1 * grid + x] = 1.0; // exposed inner ceiling left
        }
        for y in (grid / 3)..(grid / 2) {
            for x in (grid / 2)..(3 * grid / 4) {
                if base.solid[z * hw + y * grid + x] < 0.5 {
                    lamp_masks[vox + z * hw + y * grid + x] = 1.0; // volumetric emitter right-upper
                }
            }
        }
    }

    let true_powers = vec![3.2f32, 1.4, 0.9, 1.1, 2.8, 0.6];
    let mut target_sc = base.clone();
    for m in 0..2 {
        for c in 0..3 {
            let pw = true_powers[m * 3 + c];
            for p in 0..vox {
                let e = lamp_masks[m * vox + p] * pw;
                let sol = target_sc.solid[p];
                target_sc.wall_emission[c * vox + p] += e * sol;
                target_sc.vol_emission[c * vox + p] += e * (1.0 - sol);
            }
        }
    }
    let eng_cpu = CpuTransport3D::new(grid, grid, grid, dirs, 1.0);
    let target_sol = solve_fgmres_3d_cpu(&eng_cpu, &target_sc, None, 60, Some(1e-6), 24);
    let target_phi = eng_cpu.fluence(&target_sol.radiance, 3);
    let target_mask: Vec<f32> = base.solid.iter().map(|&s| if s < 0.5 { 1.0 } else { 0.0 }).collect();
    (base, lamp_masks, true_powers, target_phi, target_mask)
}

#[test]
fn test_3d_adjoint_grad_and_cuda_parity() {
    let eng = match CudaEngine::new(0) {
        Ok(e) => e,
        Err(_) => return,
    };
    let k3d = Cuda3dKernels::new(&eng).unwrap();
    let kinv = CudaInv3dKernels::new(&eng).unwrap();

    let (grid, dirs) = (12, 18);
    let (base, lamp_masks, _tp, target_phi, target_mask) = build_3d_inv_test_setup(grid, dirs);
    let test_p = vec![1.5f32, 0.8, 1.2, 0.6, 1.9, 0.4];

    let eng_cpu = CpuTransport3D::new(grid, grid, grid, dirs, 1.0);
    let (loss_cpu, grad_cpu) = compute_implicit_fluence_grad_3d_cpu(
        &eng_cpu, &base, &lamp_masks, 2, &test_p, &target_phi, &target_mask, 14, 1e-6, None,
    );
    let (loss_cu, grad_cu) = compute_implicit_fluence_grad_3d_cuda(
        &eng, &k3d, &kinv, &base, dirs, &lamp_masks, 2, &test_p, &target_phi, &target_mask, 14, 1e-6,
    )
    .unwrap();

    assert!((loss_cpu - loss_cu).abs() < 1e-4, "loss mismatch: cpu={loss_cpu} cu={loss_cu}");

    // Finite-diff ground truth on CPU solve
    let eps = 2e-2f32;
    let vox = base.vox();
    let denom = target_mask.iter().sum::<f32>().max(1.0) * 3.0;
    let eval_loss = |pv: &[f32]| -> f32 {
        let mut sc = base.clone();
        for m in 0..2 {
            for c in 0..3 {
                for p in 0..vox {
                    let e = lamp_masks[m * vox + p] * pv[m * 3 + c];
                    let sol = sc.solid[p];
                    sc.wall_emission[c * vox + p] += e * sol;
                    sc.vol_emission[c * vox + p] += e * (1.0 - sol);
                }
            }
        }
        let s = solve_fgmres_3d_cpu(&eng_cpu, &sc, None, 60, Some(1e-6), 24);
        let phi = eng_cpu.fluence(&s.radiance, 3);
        let sq: f32 = (0..3 * vox)
            .map(|i| {
                let d = (phi[i] - target_phi[i]) * target_mask[i % vox];
                d * d
            })
            .sum();
        sq / denom
    };

    for i in 0..test_p.len() {
        let mut p_hi = test_p.clone();
        let mut p_lo = test_p.clone();
        p_hi[i] += eps;
        p_lo[i] -= eps;
        let fd = (eval_loss(&p_hi) - eval_loss(&p_lo)) / (2.0 * eps);
        assert!(fd.abs() > 1e-4, "param {i} must have nontrivial gradient: fd={fd:.6}");
        let rel_cu = (grad_cu[i] - fd).abs() / fd.abs().max(1e-4);
        let rel_cp = (grad_cpu[i] - fd).abs() / fd.abs().max(1e-4);
        assert!(rel_cu < 0.035 && rel_cp < 0.035, "param {i}: fd={fd:.6}, cpu={:.6}, cu={:.6}", grad_cpu[i], grad_cu[i]);
    }
}

#[test]
fn test_3d_cuda_lamp_power_recovery() {
    let eng = match CudaEngine::new(0) {
        Ok(e) => e,
        Err(_) => return,
    };
    let k3d = Cuda3dKernels::new(&eng).unwrap();
    let kinv = CudaInv3dKernels::new(&eng).unwrap();

    let (grid, dirs) = (16, 18);
    let (base, lamp_masks, true_p, target_phi, target_mask) = build_3d_inv_test_setup(grid, dirs);
    let init_p = vec![0.4f32; 6];

    let res = optimize_lamp_powers_3d_cuda(
        &eng, &k3d, &kinv, &base, dirs, &lamp_masks, 2, &init_p, &target_phi, &target_mask, 35, 1.0, 12, None,
    )
    .unwrap();

    let l0 = res.loss_history[0];
    let l1 = *res.loss_history.last().unwrap();
    assert!(l1 < l0 * 1e-3, "3D CUDA inverse did not converge: {l0:.4e} -> {l1:.4e}");
    for i in 0..6 {
        let rel = (res.powers[i] - true_p[i]).abs() / true_p[i];
        assert!(rel < 0.04, "lamp param {i} mismatch: got {:.4} vs true {:.4}", res.powers[i], true_p[i]);
    }
}
