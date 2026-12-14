//! Exact adjoint-equilibrium differentiable inverse lighting optimizer on CPU.

use crate::nlom::UfnoWeights;
use crate::scene::SceneFields;
use crate::solvers_cpu::solve_fgmres_cpu;
use crate::transport_cpu::CpuTransport;
use std::time::Instant;

pub struct InverseOptResult {
    pub powers: Vec<f32>, // (M * C)
    pub scene: SceneFields,
    pub radiance: Vec<f32>,
    pub loss_history: Vec<f32>,
    pub elapsed_ms: f64,
}

fn compose_lamps(base: &SceneFields, lamp_masks: &[f32], num_lamps: usize, powers: &[f32]) -> SceneFields {
    let hw = base.height * base.width;
    let c_n = base.channels;
    let mut sc = base.clone();
    for m in 0..num_lamps {
        let mask = &lamp_masks[m * hw..(m + 1) * hw];
        for c in 0..c_n {
            let pwr = powers[m * c_n + c].max(0.0);
            for p in 0..hw {
                let e = mask[p] * pwr;
                let sol = base.solid[p];
                sc.wall_emission[c * hw + p] += e * sol;
                sc.vol_emission[c * hw + p] += e * (1.0 - sol);
            }
        }
    }
    sc
}

/// Compute equilibrium loss and implicit fixed-point Neumann-adjoint gradient wrt lamp powers.
pub fn compute_implicit_fluence_grad_cpu(
    engine: &CpuTransport,
    base_scene: &SceneFields,
    lamp_masks: &[f32],
    num_lamps: usize,
    powers: &[f32],
    target_fluence: &[f32],
    target_mask: &[f32],
    neumann_steps: usize,
    solve_tol: f32,
    weights: Option<&UfnoWeights>,
) -> (f32, Vec<f32>) {
    let hw = base_scene.height * base_scene.width;
    let c_n = base_scene.channels;
    let d = engine.num_dirs;
    let mask_sum = target_mask.iter().sum::<f32>().max(1.0);
    let denom = mask_sum * (c_n as f32);

    let sc = compose_lamps(base_scene, lamp_masks, num_lamps, powers);
    let fwd = solve_fgmres_cpu(engine, &sc, weights, 60, Some(solve_tol), 30);
    let phi = engine.fluence(&fwd.radiance, c_n);

    let mut loss = 0.0f32;
    for c in 0..c_n {
        for p in 0..hw {
            let idx = c * hw + p;
            let diff = (phi[idx] - target_fluence[idx]) * target_mask[p];
            loss += diff * diff;
        }
    }
    loss /= denom;

    let d_src = if base_scene.phase_g.abs() < 1e-6 { 1 } else { d };
    let mut g_rad = vec![0.0f32; d * c_n * hw];
    let mut g_wall = vec![0.0f32; c_n * hw];
    let mut g_vol = vec![0.0f32; d_src * c_n * hw];
    let mut grad_emit = vec![0.0f32; c_n * hw];

    let exposed = engine.exposed_mask(&base_scene.solid);
    let w_dir = 1.0 / (d as f32);
    let mut exposed_hn = vec![0.0f32; hw];
    for p in 0..hw {
        let mut s = 0.0f32;
        for di in 0..d {
            s += w_dir * exposed[di * hw + p];
        }
        exposed_hn[p] = s.max(1e-6);
    }
    let p_mat = engine.phase_matrix(base_scene.phase_g);

    let d_scale = 2.0 / ((d as f32) * denom);
    for di in 0..d {
        for c in 0..c_n {
            for p in 0..hw {
                let idx = c * hw + p;
                g_rad[(di * c_n + c) * hw + p] = d_scale * (phi[idx] - target_fluence[idx]) * target_mask[p];
            }
        }
    }

    grad_emit.fill(0.0);
    for _ in 0..neumann_steps {
        engine.transport_sweep_adjoint(&g_rad, &sc, &mut g_wall, &mut g_vol);
        for c in 0..c_n {
            for p in 0..hw {
                let idx = c * hw + p;
                let sol = sc.solid[p];
                let gv_sum = if d_src == 1 {
                    g_vol[idx]
                } else {
                    (0..d).map(|di| g_vol[(di * c_n + c) * hw + p]).sum::<f32>()
                };
                grad_emit[idx] += sol * g_wall[idx] + (1.0 - sol) * gv_sum;
            }
        }

        g_rad.fill(0.0);
        for di in 0..d {
            for c in 0..c_n {
                for p in 0..hw {
                    let idx = c * hw + p;
                    let sol = sc.solid[p];
                    let we = w_dir * exposed[di * hw + p] / exposed_hn[p];
                    let w_part = sol * sc.albedo[idx] * we * g_wall[idx];
                    let v_part = if d_src == 1 {
                        (1.0 - sol) * sc.sigma_s[idx] * w_dir * g_vol[idx]
                    } else {
                        let mut s = 0.0f32;
                        for dj in 0..d {
                            s += p_mat[dj * d + di] * g_vol[(dj * c_n + c) * hw + p];
                        }
                        (1.0 - sol) * sc.sigma_s[idx] * w_dir * s
                    };
                    g_rad[(di * c_n + c) * hw + p] = w_part + v_part;
                }
            }
        }
    }

    let mut grad_p = vec![0.0f32; powers.len()];
    for m in 0..num_lamps {
        let mask = &lamp_masks[m * hw..(m + 1) * hw];
        for c in 0..c_n {
            let mut acc = 0.0f32;
            for p in 0..hw {
                acc += grad_emit[c * hw + p] * mask[p];
            }
            grad_p[m * c_n + c] = acc;
        }
    }
    (loss, grad_p)
}

/// Reusable non-negative (`p >= 0`) Limited-Memory BFGS optimizer shared by CPU and CUDA inverse solvers.
pub struct ProjectedLbfgs {
    m_hist: usize,
    lr: f32,
    s_hist: Vec<Vec<f32>>,
    y_hist: Vec<Vec<f32>>,
    rho_hist: Vec<f32>,
    prev_powers: Option<Vec<f32>>,
    prev_grad: Option<Vec<f32>>,
}

impl ProjectedLbfgs {
    pub fn new(m_hist: usize, lr: f32) -> Self {
        Self {
            m_hist: m_hist.max(1),
            lr,
            s_hist: Vec::with_capacity(m_hist.max(1)),
            y_hist: Vec::with_capacity(m_hist.max(1)),
            rho_hist: Vec::with_capacity(m_hist.max(1)),
            prev_powers: None,
            prev_grad: None,
        }
    }

    pub fn step(&mut self, powers: &mut [f32], grad_p: Vec<f32>) {
        let n = powers.len();
        if let (Some(pp), Some(pg)) = (&self.prev_powers, &self.prev_grad) {
            let s: Vec<f32> = powers.iter().zip(pp.iter()).map(|(&a, &b)| a - b).collect();
            let y: Vec<f32> = grad_p.iter().zip(pg.iter()).map(|(&a, &b)| a - b).collect();
            let sy: f32 = s.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
            let ss: f32 = s.iter().map(|&a| a * a).sum();
            let yy: f32 = y.iter().map(|&a| a * a).sum();
            if sy > 1e-8 * (ss * yy).sqrt() && sy > 1e-12 {
                if self.s_hist.len() == self.m_hist {
                    self.s_hist.remove(0);
                    self.y_hist.remove(0);
                    self.rho_hist.remove(0);
                }
                self.s_hist.push(s);
                self.y_hist.push(y);
                self.rho_hist.push(1.0 / sy);
            }
        }

        let pg_proj: Vec<f32> = (0..n)
            .map(|i| if powers[i] <= 1e-12 && grad_p[i] > 0.0 { 0.0 } else { grad_p[i] })
            .collect();

        let k = self.s_hist.len();
        let dir: Vec<f32> = if k == 0 {
            let gnorm = pg_proj.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
            let step0 = (self.lr * 2.0) / gnorm.max(1.0);
            pg_proj.iter().map(|&g| -step0 * g).collect()
        } else {
            let mut q = pg_proj.clone();
            let mut alphas = vec![0.0f32; k];
            for idx in (0..k).rev() {
                let a = self.rho_hist[idx]
                    * self.s_hist[idx].iter().zip(q.iter()).map(|(&s, &qv)| s * qv).sum::<f32>();
                alphas[idx] = a;
                for j in 0..n {
                    q[j] -= a * self.y_hist[idx][j];
                }
            }
            let sy_last: f32 = self.s_hist[k - 1]
                .iter()
                .zip(self.y_hist[k - 1].iter())
                .map(|(&s, &y)| s * y)
                .sum();
            let yy_last: f32 = self.y_hist[k - 1].iter().map(|&y| y * y).sum::<f32>().max(1e-12);
            let h0 = (sy_last / yy_last).clamp(1e-3, 50.0);
            let mut r: Vec<f32> = q.into_iter().map(|v| h0 * v).collect();
            for idx in 0..k {
                let b = self.rho_hist[idx]
                    * self.y_hist[idx].iter().zip(r.iter()).map(|(&y, &rv)| y * rv).sum::<f32>();
                let diff = alphas[idx] - b;
                for j in 0..n {
                    r[j] += diff * self.s_hist[idx][j];
                }
            }
            let mut d_vec: Vec<f32> = r
                .into_iter()
                .enumerate()
                .map(|(i, v)| if powers[i] <= 1e-12 && grad_p[i] > 0.0 { 0.0 } else { -v })
                .collect();
            let dg: f32 = d_vec.iter().zip(pg_proj.iter()).map(|(&d, &g)| d * g).sum();
            if dg >= 0.0 {
                let gnorm = pg_proj.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-8);
                let step0 = self.lr / gnorm.max(1.0);
                for i in 0..n {
                    d_vec[i] = -step0 * pg_proj[i];
                }
            }
            d_vec
        };

        let max_step = dir.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if max_step > 1.5 { 1.5 / max_step } else { 1.0 };

        self.prev_powers = Some(powers.to_vec());
        self.prev_grad = Some(grad_p);
        for i in 0..n {
            powers[i] = (powers[i] + scale * dir[i]).max(0.0);
        }
    }
}

/// Implicit fixed-point Neumann-adjoint optimization via Projected L-BFGS (`p >= 0`).
pub fn optimize_lamp_powers_cpu(
    engine: &CpuTransport,
    base_scene: &SceneFields,
    lamp_masks: &[f32], // (M * H * W)
    num_lamps: usize,
    init_powers: &[f32], // (M * C)
    target_fluence: &[f32], // (C * H * W)
    target_mask: &[f32],    // (H * W)
    steps: usize,
    lr: f32,
    neumann_steps: usize,
    weights: Option<&UfnoWeights>,
) -> InverseOptResult {
    let t0 = Instant::now();
    let mut powers: Vec<f32> = init_powers.iter().map(|&p| p.max(0.0)).collect();
    let mut loss_hist = Vec::with_capacity(steps);
    let mut opt = ProjectedLbfgs::new(8, lr);

    for step in 0..steps {
        let solve_tol = if step < 6 { 1e-4 } else { 1e-5 };
        let (loss, grad_p) = compute_implicit_fluence_grad_cpu(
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

    let final_scene = compose_lamps(base_scene, lamp_masks, num_lamps, &powers);
    let final_sol = solve_fgmres_cpu(engine, &final_scene, weights, 60, Some(1e-5), 30);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    InverseOptResult {
        powers,
        scene: final_scene,
        radiance: final_sol.radiance,
        loss_history: loss_hist,
        elapsed_ms,
    }
}
