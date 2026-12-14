//! Native CUDA 3D Adjoint-Equilibrium Differentiable Inverse Lighting Solver.

use crate::cuda_3d::{
    Cuda3dKernels, CudaKrylov3dWorkspace, CudaScene3dCache, CudaUfno3dCache, CudaUfno3dWeights,
    CudaUfno3dWorkspace,
};
use crate::{clone_dtod, div_ceil, CudaEngine};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use nlo_core::inverse_cpu::ProjectedLbfgs;
use nlo_core::transport_3d::SceneFields3D;
use std::time::Instant;

const INVERSE_3D_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/inverse_3d.cubin"));

pub struct CudaInv3dKernels {
    pub fn_ray_bwd_3d: CudaFunction,
    pub fn_adj_k_prop_3d: CudaFunction,
    pub fn_compose_lamps_3d: CudaFunction,
    pub fn_fluence_loss_seed_3d: CudaFunction,
    pub fn_accum_lamp_grad_3d: CudaFunction,
    _mod_inv3d: std::sync::Arc<CudaModule>,
}

impl CudaInv3dKernels {
    /// Load precompiled `inverse_3d.cubin` kernels onto the active CUDA context.
    pub fn new(eng: &CudaEngine) -> Result<Self, DriverError> {
        let mod_inv3d = eng.ctx.load_module(Ptx::from_binary(INVERSE_3D_CUBIN.to_vec()))?;
        Ok(Self {
            fn_ray_bwd_3d: mod_inv3d.load_function("ray_sweep_3d_bwd_kernel")?,
            fn_adj_k_prop_3d: mod_inv3d.load_function("adjoint_k_prop_3d_kernel")?,
            fn_compose_lamps_3d: mod_inv3d.load_function("compose_lamps_3d_kernel")?,
            fn_fluence_loss_seed_3d: mod_inv3d.load_function("fluence_loss_seed_3d_kernel")?,
            fn_accum_lamp_grad_3d: mod_inv3d.load_function("accum_lamp_grad_3d_kernel")?,
            _mod_inv3d: mod_inv3d,
        })
    }
}

pub struct CudaInverse3dResult {
    pub powers: Vec<f32>,
    pub radiance: Vec<f32>,
    pub loss_history: Vec<f32>,
    pub elapsed_ms: f64,
}

pub struct CudaInverse3dWorkspace {
    num_lamps: usize,
    denom: f32,
    base_wall: CudaSlice<f32>,
    base_vol: CudaSlice<f32>,
    lamp_masks: CudaSlice<f32>,
    powers_dev: CudaSlice<f32>,
    target_phi: CudaSlice<f32>,
    target_mask: CudaSlice<f32>,
    g_rad_cur: CudaSlice<f32>,
    g_rad_next: CudaSlice<f32>,
    g_wall: CudaSlice<f32>,
    g_vol: CudaSlice<f32>,
    grad_emit: CudaSlice<f32>,
    loss_dev: CudaSlice<f64>,
    grad_p_dev: CudaSlice<f64>,
}

impl CudaInverse3dWorkspace {
    /// Allocate 3D CUDA adjoint workspace aligned with `sc`.
    pub fn new(
        eng: &CudaEngine,
        sc: &CudaScene3dCache,
        lamp_masks: &[f32],
        num_lamps: usize,
        target_phi: &[f32],
        target_mask: &[f32],
    ) -> Result<Self, DriverError> {
        let vox = sc.depth * sc.height * sc.width;
        let cvox = sc.channels * vox;
        let mask_sum = target_mask.iter().sum::<f32>().max(1.0);
        let denom = mask_sum * (sc.channels as f32);
        let s = &eng.stream;
        Ok(Self {
            num_lamps,
            denom,
            base_wall: clone_dtod(s, &sc.wall_emit)?,
            base_vol: clone_dtod(s, &sc.vol_emit)?,
            lamp_masks: s.clone_htod(lamp_masks)?,
            powers_dev: s.alloc_zeros::<f32>(num_lamps * sc.channels)?,
            target_phi: s.clone_htod(target_phi)?,
            target_mask: s.clone_htod(target_mask)?,
            g_rad_cur: s.alloc_zeros::<f32>(sc.num_dirs * cvox)?,
            g_rad_next: s.alloc_zeros::<f32>(sc.num_dirs * cvox)?,
            g_wall: s.alloc_zeros::<f32>(cvox)?,
            g_vol: s.alloc_zeros::<f32>(sc.d_src * cvox)?,
            grad_emit: s.alloc_zeros::<f32>(cvox)?,
            loss_dev: s.alloc_zeros::<f64>(1)?,
            grad_p_dev: s.alloc_zeros::<f64>(num_lamps * sc.channels)?,
        })
    }

    fn compose_into(
        &mut self,
        eng: &CudaEngine,
        kinv: &CudaInv3dKernels,
        sc: &mut CudaScene3dCache,
        powers: &[f32],
    ) -> Result<(), DriverError> {
        let vox = sc.depth * sc.height * sc.width;
        let voxi = vox as i32;
        let ci = sc.channels as i32;
        let mi = self.num_lamps as i32;
        eng.stream.memcpy_htod(powers, &mut self.powers_dev)?;
        unsafe {
            eng.stream
                .launch_builder(&kinv.fn_compose_lamps_3d)
                .arg(&self.base_wall)
                .arg(&self.base_vol)
                .arg(&sc.solid)
                .arg(&self.lamp_masks)
                .arg(&self.powers_dev)
                .arg(&mut sc.wall_emit)
                .arg(&mut sc.vol_emit)
                .arg(&mi)
                .arg(&ci)
                .arg(&voxi)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256), sc.channels as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Evaluate 3D equilibrium forward solve + Neumann implicit-function adjoint gradient wrt lamp powers.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_loss_and_grad(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        kinv: &CudaInv3dKernels,
        sc: &mut CudaScene3dCache,
        kw: &mut CudaKrylov3dWorkspace,
        mut precond: Option<(&CudaUfno3dWeights, &CudaUfno3dCache, &mut CudaUfno3dWorkspace)>,
        powers: &[f32],
        neumann_steps: usize,
        solve_tol: f32,
        warm_rad: Option<&[f32]>,
    ) -> Result<(f32, Vec<f32>, Vec<f32>), DriverError> {
        self.compose_into(eng, kinv, sc, powers)?;

        let fwd = match precond.take() {
            Some(p) => kw.solve_fgmres_ext(eng, k3d, sc, Some(p), None, 60, Some(solve_tol), warm_rad)?,
            None => kw.solve_fgmres_ext(eng, k3d, sc, None, None, 60, Some(solve_tol), warm_rad)?,
        };

        let vox = sc.depth * sc.height * sc.width;
        let (z_i, h_i, w_i, voxi) = (sc.depth as i32, sc.height as i32, sc.width as i32, vox as i32);
        let (c_i, d_i, ds_i, m_i) = (
            sc.channels as i32,
            sc.num_dirs as i32,
            sc.d_src as i32,
            self.num_lamps as i32,
        );
        let max_si = sc.max_steps as i32;

        eng.stream.memset_zeros(&mut self.loss_dev)?;
        unsafe {
            eng.stream
                .launch_builder(&kinv.fn_fluence_loss_seed_3d)
                .arg(&kw.x_dev)
                .arg(&self.target_phi)
                .arg(&self.target_mask)
                .arg(&mut self.g_rad_cur)
                .arg(&mut self.loss_dev)
                .arg(&d_i)
                .arg(&c_i)
                .arg(&voxi)
                .arg(&self.denom)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256), sc.channels as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        eng.stream.memset_zeros(&mut self.grad_emit)?;
        for _ in 0..neumann_steps {
            eng.stream.memset_zeros(&mut self.g_wall)?;
            eng.stream.memset_zeros(&mut self.g_vol)?;
            unsafe {
                eng.stream
                    .launch_builder(&kinv.fn_ray_bwd_3d)
                    .arg(&self.g_rad_cur)
                    .arg(&sc.solid)
                    .arg(&sc.trans_cell)
                    .arg(&sc.beta_cell)
                    .arg(&sc.dirs)
                    .arg(&mut self.g_wall)
                    .arg(&mut self.g_vol)
                    .arg(&d_i)
                    .arg(&ds_i)
                    .arg(&c_i)
                    .arg(&z_i)
                    .arg(&h_i)
                    .arg(&w_i)
                    .arg(&sc.step_size)
                    .arg(&max_si)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(vox, 256), sc.num_dirs as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;

                eng.stream
                    .launch_builder(&kinv.fn_adj_k_prop_3d)
                    .arg(&sc.solid)
                    .arg(&sc.albedo)
                    .arg(&sc.sig_s_open)
                    .arg(&sc.exposed_dvox)
                    .arg(&sc.hn_inv_vox)
                    .arg(&sc.phase_mat)
                    .arg(&self.g_wall)
                    .arg(&self.g_vol)
                    .arg(&mut self.grad_emit)
                    .arg(&mut self.g_rad_next)
                    .arg(&d_i)
                    .arg(&ds_i)
                    .arg(&c_i)
                    .arg(&voxi)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(vox, 256), (sc.num_dirs * sc.channels) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            std::mem::swap(&mut self.g_rad_cur, &mut self.g_rad_next);
        }

        eng.stream.memset_zeros(&mut self.grad_p_dev)?;
        unsafe {
            eng.stream
                .launch_builder(&kinv.fn_accum_lamp_grad_3d)
                .arg(&self.grad_emit)
                .arg(&self.lamp_masks)
                .arg(&mut self.grad_p_dev)
                .arg(&m_i)
                .arg(&c_i)
                .arg(&voxi)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256).min(256), (self.num_lamps * sc.channels) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        let loss_host = eng.stream.clone_dtoh(&self.loss_dev)?;
        let gp_host = eng.stream.clone_dtoh(&self.grad_p_dev)?;
        let grad_f32: Vec<f32> = gp_host.into_iter().map(|v| v as f32).collect();
        Ok(((loss_host[0] as f32) / self.denom, grad_f32, fwd.radiance))
    }
}

/// Convenience helper for testing the CUDA 3D implicit adjoint gradient at fixed powers.
#[allow(clippy::too_many_arguments)]
pub fn compute_implicit_fluence_grad_3d_cuda(
    eng: &CudaEngine,
    k3d: &Cuda3dKernels,
    kinv: &CudaInv3dKernels,
    base_scene: &SceneFields3D,
    num_dirs: usize,
    lamp_masks: &[f32],
    num_lamps: usize,
    powers: &[f32],
    target_fluence: &[f32],
    target_mask: &[f32],
    neumann_steps: usize,
    solve_tol: f32,
) -> Result<(f32, Vec<f32>), DriverError> {
    let mut sc = CudaScene3dCache::upload(eng, k3d, base_scene, num_dirs, 1.0, 0.0)?;
    let mut kw = CudaKrylov3dWorkspace::new(eng, num_dirs, base_scene.channels, base_scene.depth, base_scene.height, base_scene.width, 24)?;
    let mut inv_ws = CudaInverse3dWorkspace::new(eng, &sc, lamp_masks, num_lamps, target_fluence, target_mask)?;
    let (loss, grad, _) = inv_ws.eval_loss_and_grad(eng, k3d, kinv, &mut sc, &mut kw, None, powers, neumann_steps, solve_tol, None)?;
    Ok((loss, grad))
}

/// 3D CUDA implicit fixed-point Neumann-adjoint optimization via Projected L-BFGS (`p >= 0`).
#[allow(clippy::too_many_arguments)]
pub fn optimize_lamp_powers_3d_cuda(
    eng: &CudaEngine,
    k3d: &Cuda3dKernels,
    kinv: &CudaInv3dKernels,
    base_scene: &SceneFields3D,
    num_dirs: usize,
    lamp_masks: &[f32],
    num_lamps: usize,
    init_powers: &[f32],
    target_fluence: &[f32],
    target_mask: &[f32],
    steps: usize,
    lr: f32,
    neumann_steps: usize,
    mut precond: Option<(&CudaUfno3dWeights, &mut CudaUfno3dWorkspace)>,
) -> Result<CudaInverse3dResult, DriverError> {
    let t0 = Instant::now();
    let mut sc = CudaScene3dCache::upload(eng, k3d, base_scene, num_dirs, 1.0, 0.0)?;
    let mut kw = CudaKrylov3dWorkspace::new(eng, num_dirs, base_scene.channels, base_scene.depth, base_scene.height, base_scene.width, 24)?;
    let ucache = match precond {
        Some((cw, _)) => Some(CudaUfno3dCache::prepare(eng, k3d, &sc, cw)?),
        None => None,
    };
    let mut inv_ws = CudaInverse3dWorkspace::new(eng, &sc, lamp_masks, num_lamps, target_fluence, target_mask)?;

    let mut powers: Vec<f32> = init_powers.iter().map(|&p| p.max(0.0)).collect();
    let mut loss_hist = Vec::with_capacity(steps);
    let mut opt = ProjectedLbfgs::new(8, lr);
    let mut prev_rad: Option<Vec<f32>> = None;

    for step in 0..steps {
        let solve_tol = if step < 6 { 1e-4 } else { 1e-5 };
        let p_arg = match (&mut precond, &ucache) {
            (Some((cw, uws)), Some(uc)) => Some((*cw, uc, &mut **uws)),
            _ => None,
        };
        let (loss, grad_p, rad) = inv_ws.eval_loss_and_grad(
            eng, k3d, kinv, &mut sc, &mut kw, p_arg, &powers, neumann_steps, solve_tol, prev_rad.as_deref(),
        )?;
        loss_hist.push(loss);
        prev_rad = Some(rad);
        opt.step(&mut powers, grad_p);
    }

    inv_ws.compose_into(eng, kinv, &mut sc, &powers)?;
    let p_final = match (&mut precond, &ucache) {
        (Some((cw, uws)), Some(uc)) => Some((*cw, uc, &mut **uws)),
        _ => None,
    };
    let final_sol = kw.solve_fgmres_ext(eng, k3d, &sc, p_final, None, 60, Some(1e-5), prev_rad.as_deref())?;
    eng.sync()?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(CudaInverse3dResult {
        powers,
        radiance: final_sol.radiance,
        loss_history: loss_hist,
        elapsed_ms,
    })
}
