//! Exact 3D adjoint-equilibrium differentiable inverse lighting optimizer on CPU.

use crate::inverse_cpu::ProjectedLbfgs;
use crate::nlom3::Ufno3dWeights;
use crate::transport_3d::{CpuTransport3D, SceneFields3D};
use crate::ufno_3d_cpu::solve_fgmres_3d_cpu;
use std::time::Instant;

pub struct Inverse3dOptResult {
    pub powers: Vec<f32>, // (M * C)
    pub scene: SceneFields3D,
    pub radiance: Vec<f32>,
    pub loss_history: Vec<f32>,
    pub elapsed_ms: f64,
}

fn compose_lamps_3d(
    base: &SceneFields3D,
    lamp_masks: &[f32],
    num_lamps: usize,
    powers: &[f32],
) -> SceneFields3D {
    let vox = base.vox();
    let c_n = base.channels;
    let mut sc = base.clone();
    for m in 0..num_lamps {
        let mask = &lamp_masks[m * vox..(m + 1) * vox];
        for c in 0..c_n {
            let pwr = powers[m * c_n + c].max(0.0);
            for p in 0..vox {
                let e = mask[p] * pwr;
                let sol = base.solid[p];
                sc.wall_emission[c * vox + p] += e * sol;
                sc.vol_emission[c * vox + p] += e * (1.0 - sol);
            }
        }
    }
    sc
}

/// Compute 3D equilibrium loss and implicit fixed-point Neumann-adjoint gradient wrt lamp powers.
pub fn compute_implicit_fluence_grad_3d_cpu(
    engine: &CpuTransport3D,
    base_scene: &SceneFields3D,
    lamp_masks: &[f32],
    num_lamps: usize,
    powers: &[f32],
    target_fluence: &[f32],
    target_mask: &[f32],
    neumann_steps: usize,
    solve_tol: f32,
    weights: Option<&Ufno3dWeights>,
) -> (f32, Vec<f32>) {
    let vox = base_scene.vox();
    let c_n = base_scene.channels;
    let d = engine.num_dirs;
    let mask_sum = target_mask.iter().sum::<f32>().max(1.0);
    let denom = mask_sum * (c_n as f32);

    let sc = compose_lamps_3d(base_scene, lamp_masks, num_lamps, powers);
    let fwd = solve_fgmres_3d_cpu(engine, &sc, weights, 60, Some(solve_tol), 30);
    let phi = engine.fluence(&fwd.radiance, c_n);

    let mut loss = 0.0f32;
    for c in 0..c_n {
        for p in 0..vox {
            let idx = c * vox + p;
            let diff = (phi[idx] - target_fluence[idx]) * target_mask[p];
            loss += diff * diff;
        }
    }
    loss /= denom;

    let d_src = if base_scene.phase_g.abs() < 1e-6 { 1 } else { d };
    let mut g_rad = vec![0.0f32; d * c_n * vox];
    let mut g_wall = vec![0.0f32; c_n * vox];
    let mut g_vol = vec![0.0f32; d_src * c_n * vox];
    let mut grad_emit = vec![0.0f32; c_n * vox];

    let exposed = engine.exposed_mask(&base_scene.solid);
    let w_dir = 1.0 / (d as f32);
    let mut exposed_hn = vec![0.0f32; vox];
    for p in 0..vox {
        let mut s = 0.0f32;
        for di in 0..d {
            s += w_dir * exposed[di * vox + p];
        }
        exposed_hn[p] = s.max(1e-6);
    }
    let p_mat = engine.phase_matrix(base_scene.phase_g);

    let d_scale = 2.0 / ((d as f32) * denom);
    for di in 0..d {
        for c in 0..c_n {
            for p in 0..vox {
                let idx = c * vox + p;
                g_rad[(di * c_n + c) * vox + p] =
                    d_scale * (phi[idx] - target_fluence[idx]) * target_mask[p];
            }
        }
    }

    grad_emit.fill(0.0);
    for _ in 0..neumann_steps {
        engine.transport_sweep_adjoint(&g_rad, &sc, &mut g_wall, &mut g_vol);
        for c in 0..c_n {
            for p in 0..vox {
                let idx = c * vox + p;
                let sol = sc.solid[p];
                let gv_sum = if d_src == 1 {
                    g_vol[idx]
                } else {
                    (0..d).map(|di| g_vol[(di * c_n + c) * vox + p]).sum::<f32>()
                };
                grad_emit[idx] += sol * g_wall[idx] + (1.0 - sol) * gv_sum;
            }
        }

        g_rad.fill(0.0);
        for di in 0..d {
            for c in 0..c_n {
                for p in 0..vox {
                    let idx = c * vox + p;
                    let sol = sc.solid[p];
                    let we = w_dir * exposed[di * vox + p] / exposed_hn[p];
                    let w_part = sol * sc.albedo[idx] * we * g_wall[idx];
                    let v_part = if d_src == 1 {
                        (1.0 - sol) * sc.sigma_s[idx] * w_dir * g_vol[idx]
                    } else {
                        let mut s = 0.0f32;
                        for dj in 0..d {
                            s += p_mat[dj * d + di] * g_vol[(dj * c_n + c) * vox + p];
                        }
                        (1.0 - sol) * sc.sigma_s[idx] * w_dir * s
                    };
                    g_rad[(di * c_n + c) * vox + p] = w_part + v_part;
                }
            }
        }
    }

    let mut grad_p = vec![0.0f32; powers.len()];
    for m in 0..num_lamps {
        let mask = &lamp_masks[m * vox..(m + 1) * vox];
        for c in 0..c_n {
            let mut acc = 0.0f32;
            for p in 0..vox {
                acc += grad_emit[c * vox + p] * mask[p];
            }
            grad_p[m * c_n + c] = acc;
        }
    }
    (loss, grad_p)
}

/// 3D implicit fixed-point Neumann-adjoint optimization via Projected L-BFGS (`p >= 0`).
pub fn optimize_lamp_powers_3d_cpu(
    engine: &CpuTransport3D,
    base_scene: &SceneFields3D,
    lamp_masks: &[f32], // (M * Z * Y * X)
    num_lamps: usize,
    init_powers: &[f32],    // (M * C)
    target_fluence: &[f32], // (C * Z * Y * X)
    target_mask: &[f32],    // (Z * Y * X)
    steps: usize,
    lr: f32,
    neumann_steps: usize,
    weights: Option<&Ufno3dWeights>,
) -> Inverse3dOptResult {
    let t0 = Instant::now();
    let mut powers: Vec<f32> = init_powers.iter().map(|&p| p.max(0.0)).collect();
    let mut loss_hist = Vec::with_capacity(steps);
    let mut opt = ProjectedLbfgs::new(8, lr);

    for step in 0..steps {
        let solve_tol = if step < 6 { 1e-4 } else { 1e-5 };
        let (loss, grad_p) = compute_implicit_fluence_grad_3d_cpu(
            engine,
            base_scene,
            lamp_masks,
            num_lamps,
            &powers,
            target_fluence,
            target_mask,
            neumann_steps,
            solve_tol,
            weights,
        );
        loss_hist.push(loss);
        opt.step(&mut powers, grad_p);
    }

    let final_scene = compose_lamps_3d(base_scene, lamp_masks, num_lamps, &powers);
    let final_sol = solve_fgmres_3d_cpu(engine, &final_scene, weights, 60, Some(1e-5), 30);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Inverse3dOptResult {
        powers,
        scene: final_scene,
        radiance: final_sol.radiance,
        loss_history: loss_hist,
        elapsed_ms,
    }
}
