//! Native CUDA 3D Discrete-Ordinates Radiative Transfer + 3D Spherical-Harmonic U-FNO Solver.

use crate::{div_ceil, CudaEngine, SolveResult};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaView, CudaViewMut, DriverError, LaunchConfig,
    PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use nlo_core::nlom3::{sh_basis_3d, Ufno3dWeights, NUM_SH_BASIS};
use nlo_core::transport_3d::{fibonacci_sphere_dirs, hg_phase_matrix_3d, SceneFields3D};
use std::sync::Arc;
use std::time::Instant;

const RAY_SWEEP_3D_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ray_sweep_3d.cubin"));
const UFNO_3D_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ufno_3d.cubin"));

pub struct Cuda3dKernels {
    _mod_ray3: Arc<CudaModule>,
    _mod_ufno3: Arc<CudaModule>,
    pub(crate) fn_precompute_3d: CudaFunction,
    pub(crate) fn_k_iso_3d: CudaFunction,
    pub(crate) fn_k_aniso_3d: CudaFunction,
    pub(crate) fn_ray_unified_3d: CudaFunction,
    pub(crate) fn_harm_proj_norm_3d: CudaFunction,
    pub(crate) fn_conv3x3x3_fused: CudaFunction,
    pub(crate) fn_opt_pool_gdir_3d: CudaFunction,
    pub(crate) fn_rfft3_extract: CudaFunction,
    pub(crate) fn_spectral_matmul_3d: CudaFunction,
    pub(crate) fn_irfft3_res_odd: CudaFunction,
    pub(crate) fn_harm_out_energy_3d: CudaFunction,
    pub(crate) fn_out_dir_add_3d: CudaFunction,
}

impl Cuda3dKernels {
    pub fn new(eng: &CudaEngine) -> Result<Self, DriverError> {
        let mod_ray3 = eng.ctx.load_module(Ptx::from_binary(RAY_SWEEP_3D_CUBIN.to_vec()))?;
        let mod_ufno3 = eng.ctx.load_module(Ptx::from_binary(UFNO_3D_CUBIN.to_vec()))?;
        Ok(Self {
            fn_precompute_3d: mod_ray3.load_function("precompute_scene_3d_k_kernel")?,
            fn_k_iso_3d: mod_ray3.load_function("compute_k_sources_3d_iso_kernel")?,
            fn_k_aniso_3d: mod_ray3.load_function("compute_k_sources_3d_aniso_kernel")?,
            fn_ray_unified_3d: mod_ray3.load_function("ray_sweep_3d_unified_kernel")?,
            fn_harm_proj_norm_3d: mod_ufno3.load_function("harm_proj_norm_3d_kernel")?,
            fn_conv3x3x3_fused: mod_ufno3.load_function("conv3x3x3_fused_kernel")?,
            fn_opt_pool_gdir_3d: mod_ufno3.load_function("opt_pool_and_gdir_3d_kernel")?,
            fn_rfft3_extract: mod_ufno3.load_function("rfft3_extract_modes_kernel")?,
            fn_spectral_matmul_3d: mod_ufno3.load_function("spectral_mode_3d_matmul_kernel")?,
            fn_irfft3_res_odd: mod_ufno3.load_function("irfft3_from_modes_res_odd_kernel")?,
            fn_harm_out_energy_3d: mod_ufno3.load_function("harm_out_and_u_energy_3d_kernel")?,
            fn_out_dir_add_3d: mod_ufno3.load_function("out_dir_scale_add_3d_kernel")?,
            _mod_ray3: mod_ray3,
            _mod_ufno3: mod_ufno3,
        })
    }
}

pub struct CudaScene3dCache {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub num_dirs: usize,
    pub d_src: usize,
    pub step_size: f32,
    pub max_steps: usize,
    pub phase_g: f32,

    pub solid: CudaSlice<f32>,
    pub albedo: CudaSlice<f32>,
    pub wall_emit: CudaSlice<f32>,
    pub vol_emit: CudaSlice<f32>,
    pub trans_cell: CudaSlice<f32>,
    pub beta_cell: CudaSlice<f32>,
    pub sig_s_open: CudaSlice<f32>,
    pub opt4_bc: CudaSlice<f32>,
    pub exposed_dvox: CudaSlice<f32>,
    pub hn_inv_vox: CudaSlice<f32>,
    pub hemi_norm_w: CudaSlice<f32>,
    pub dirs: CudaSlice<f32>,
    pub phase_mat: CudaSlice<f32>,
    pub basis: CudaSlice<f32>,
}

impl CudaScene3dCache {
    pub fn upload(
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        scene: &SceneFields3D,
        num_dirs: usize,
        step_size: f32,
        theta_offset: f32,
    ) -> Result<Self, DriverError> {
        let (dz, h, w, c) = (scene.depth, scene.height, scene.width, scene.channels);
        let vox = dz * h * w;
        let cvox = c * vox;
        let max_steps = (((dz * dz + h * h + w * w) as f32).sqrt() / step_size).ceil() as usize + 1;
        let dirs_vec = fibonacci_sphere_dirs(num_dirs, theta_offset);
        let mut dirs_flat = Vec::with_capacity(num_dirs * 3);
        for d in &dirs_vec {
            dirs_flat.extend_from_slice(d);
        }
        let basis_host = sh_basis_3d(&dirs_vec);
        let iso = scene.phase_g.abs() < 1e-6;
        let d_src = if iso { 1 } else { num_dirs };
        let phase_host = if iso {
            vec![1.0f32]
        } else {
            hg_phase_matrix_3d(&dirs_vec, scene.phase_g)
        };

        let s = &eng.stream;
        let solid = s.clone_htod(&scene.solid)?;
        let albedo = s.clone_htod(&scene.albedo)?;
        let wall_emit = s.clone_htod(&scene.wall_emission)?;
        let vol_emit = s.clone_htod(&scene.vol_emission)?;
        let dirs = s.clone_htod(&dirs_flat)?;
        let phase_mat = s.clone_htod(&phase_host)?;
        let basis = s.clone_htod(&basis_host)?;

        let mut trans_cell = s.alloc_zeros::<f32>(cvox)?;
        let mut beta_cell = s.alloc_zeros::<f32>(cvox)?;
        let mut sig_s_open = s.alloc_zeros::<f32>(cvox)?;
        let mut opt4_bc = s.alloc_zeros::<f32>(4 * cvox)?;
        let mut exposed_dvox = s.alloc_zeros::<f32>(num_dirs * vox)?;
        let mut hn_inv_vox = s.alloc_zeros::<f32>(vox)?;
        let mut hemi_norm_w = s.alloc_zeros::<f32>(c * num_dirs * vox)?;

        let (ci, di, zi, hi, wi) = (c as i32, num_dirs as i32, dz as i32, h as i32, w as i32);
        unsafe {
            s.launch_builder(&k3d.fn_precompute_3d)
                .arg(&solid)
                .arg(&albedo)
                .arg(&s.clone_htod(&scene.sigma_a)?)
                .arg(&s.clone_htod(&scene.sigma_s)?)
                .arg(&dirs)
                .arg(&mut trans_cell)
                .arg(&mut beta_cell)
                .arg(&mut sig_s_open)
                .arg(&mut opt4_bc)
                .arg(&mut exposed_dvox)
                .arg(&mut hn_inv_vox)
                .arg(&mut hemi_norm_w)
                .arg(&ci)
                .arg(&di)
                .arg(&zi)
                .arg(&hi)
                .arg(&wi)
                .arg(&step_size)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        Ok(Self {
            depth: dz,
            height: h,
            width: w,
            channels: c,
            num_dirs,
            d_src,
            step_size,
            max_steps,
            phase_g: scene.phase_g,
            solid,
            albedo,
            wall_emit,
            vol_emit,
            trans_cell,
            beta_cell,
            sig_s_open,
            opt4_bc,
            exposed_dvox,
            hn_inv_vox,
            hemi_norm_w,
            dirs,
            phase_mat,
            basis,
        })
    }
}

pub struct CudaUfno3dWeights {
    pub w0: usize,
    pub w1: usize,
    pub w2: usize,
    pub modes: usize,
    pub opt_e0_w: CudaSlice<f32>,
    pub opt_e0_b: CudaSlice<f32>,
    pub opt_e1_w: CudaSlice<f32>,
    pub opt_e1_b: CudaSlice<f32>,
    pub opt_e2_w: CudaSlice<f32>,
    pub opt_e2_b: CudaSlice<f32>,
    pub opt_gdir_w: CudaSlice<f32>,
    pub opt_gdir_b: f32,
    pub e0_w: CudaSlice<f32>,
    pub e1_w: CudaSlice<f32>,
    pub e2_w: CudaSlice<f32>,
    pub fno_w: CudaSlice<f32>,
    pub w_e2_w: CudaSlice<f32>,
    pub d1_w: CudaSlice<f32>,
    pub d0_w: CudaSlice<f32>,
    pub harm_out_w: CudaSlice<f32>,
    pub sc0_w: CudaSlice<f32>,
    pub sc0_b: CudaSlice<f32>,
    pub sc2_w: CudaSlice<f32>,
    pub sc2_b: f32,
}

impl CudaUfno3dWeights {
    pub fn upload(eng: &CudaEngine, w: &Ufno3dWeights) -> Result<Self, DriverError> {
        let s = &eng.stream;
        Ok(Self {
            w0: w.w0,
            w1: w.w1,
            w2: w.w2,
            modes: w.modes,
            opt_e0_w: s.clone_htod(&w.opt_e0_w)?,
            opt_e0_b: s.clone_htod(&w.opt_e0_b)?,
            opt_e1_w: s.clone_htod(&w.opt_e1_w)?,
            opt_e1_b: s.clone_htod(&w.opt_e1_b)?,
            opt_e2_w: s.clone_htod(&w.opt_e2_w)?,
            opt_e2_b: s.clone_htod(&w.opt_e2_b)?,
            opt_gdir_w: s.clone_htod(&w.opt_gdir_w)?,
            opt_gdir_b: w.opt_gdir_b,
            e0_w: s.clone_htod(&w.e0_w)?,
            e1_w: s.clone_htod(&w.e1_w)?,
            e2_w: s.clone_htod(&w.e2_w)?,
            fno_w: s.clone_htod(&w.fno_w)?,
            w_e2_w: s.clone_htod(&w.w_e2_w)?,
            d1_w: s.clone_htod(&w.d1_w)?,
            d0_w: s.clone_htod(&w.d0_w)?,
            harm_out_w: s.clone_htod(&w.harm_out_w)?,
            sc0_w: s.clone_htod(&w.sc0_w)?,
            sc0_b: s.clone_htod(&w.sc0_b)?,
            sc2_w: s.clone_htod(&w.sc2_w)?,
            sc2_b: w.sc2_b,
        })
    }
}

pub struct CudaUfno3dCache {
    o0: CudaSlice<f32>,
    o1: CudaSlice<f32>,
    o2: CudaSlice<f32>,
    pub g0: CudaSlice<f32>,
    pub g1: CudaSlice<f32>,
    pub g2: CudaSlice<f32>,
    pub g_dir: CudaSlice<f32>,
    pub opt_pool: CudaSlice<f32>,
}

impl CudaUfno3dCache {
    pub fn new(
        eng: &CudaEngine,
        dz: usize,
        h: usize,
        wd: usize,
        c: usize,
        w: &CudaUfno3dWeights,
    ) -> Result<Self, DriverError> {
        let (dz1, h1, w_1) = (dz / 2, h / 2, wd / 2);
        let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);
        let (vox, vox1, vox2) = (dz * h * wd, dz1 * h1 * w_1, dz2 * h2 * w_2);
        Ok(Self {
            o0: eng.stream.alloc_zeros::<f32>(c * w0 * vox)?,
            o1: eng.stream.alloc_zeros::<f32>(c * w1 * vox1)?,
            o2: eng.stream.alloc_zeros::<f32>(c * w2 * vox2)?,
            g0: eng.stream.alloc_zeros::<f32>(c * w0 * vox)?,
            g1: eng.stream.alloc_zeros::<f32>(c * w1 * vox1)?,
            g2: eng.stream.alloc_zeros::<f32>(c * w2 * vox2)?,
            g_dir: eng.stream.alloc_zeros::<f32>(c * vox)?,
            opt_pool: eng.stream.alloc_zeros::<f32>(c * w2)?,
        })
    }

    pub fn prepare(
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        w: &CudaUfno3dWeights,
    ) -> Result<Self, DriverError> {
        let mut cache = Self::new(eng, sc.depth, sc.height, sc.width, sc.channels, w)?;
        cache.prepare_into(eng, k3d, sc, w)?;
        Ok(cache)
    }

    pub fn prepare_into(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        w: &CudaUfno3dWeights,
    ) -> Result<(), DriverError> {
        let (dz, h, wd, c) = (sc.depth, sc.height, sc.width, sc.channels);
        let (dz1, h1, w_1) = (dz / 2, h / 2, wd / 2);
        let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);
        let (vox, vox2) = (dz * h * wd, dz2 * h2 * w_2);

        #[allow(clippy::too_many_arguments)]
        let launch_conv = |inp: &CudaSlice<f32>,
                           weight: &CudaSlice<f32>,
                           bias: &CudaSlice<f32>,
                           out: &mut CudaSlice<f32>,
                           g_out: &mut CudaSlice<f32>,
                           ca: usize,
                           oc: usize,
                           za: usize,
                           ha: usize,
                           wa: usize,
                           zo: usize,
                           ho: usize,
                           wo: usize,
                           mode_in: i32|
         -> Result<(), DriverError> {
            let oc_grp = ((oc + 7) / 8) * c;
            let nty = div_ceil(ho, 8);
            let ntz = div_ceil(zo, 2);
            let cfg = LaunchConfig {
                grid_dim: (div_ceil(wo, 16), nty * ntz, oc_grp as u32),
                block_dim: (16, 8, 2),
                shared_mem_bytes: 0,
            };
            let (cb, cai, cbi, oci) = (c as i32, ca as i32, 0i32, oc as i32);
            let (zai, hai, wai) = (za as i32, ha as i32, wa as i32);
            let (zoi, hoi, woi) = (zo as i32, ho as i32, wo as i32);
            let (act_silu, has_b, has_g, w_out, w_gate) = (1i32, 1i32, 0i32, 1i32, 1i32);
            unsafe {
                eng.stream
                    .launch_builder(&k3d.fn_conv3x3x3_fused)
                    .arg(inp)
                    .arg(&eng.dummy_f32)
                    .arg(weight)
                    .arg(bias)
                    .arg(&eng.dummy_f32)
                    .arg(out)
                    .arg(g_out)
                    .arg(&cb)
                    .arg(&cai)
                    .arg(&cbi)
                    .arg(&oci)
                    .arg(&zai)
                    .arg(&hai)
                    .arg(&wai)
                    .arg(&zoi)
                    .arg(&hoi)
                    .arg(&woi)
                    .arg(&mode_in)
                    .arg(&act_silu)
                    .arg(&has_b)
                    .arg(&has_g)
                    .arg(&w_out)
                    .arg(&w_gate)
                    .launch(cfg)?;
            }
            Ok(())
        };

        launch_conv(&sc.opt4_bc, &w.opt_e0_w, &w.opt_e0_b, &mut self.o0, &mut self.g0, 4, w0, dz, h, wd, dz, h, wd, 0)?;
        launch_conv(&self.o0, &w.opt_e1_w, &w.opt_e1_b, &mut self.o1, &mut self.g1, w0, w1, dz, h, wd, dz1, h1, w_1, 1)?;
        launch_conv(&self.o1, &w.opt_e2_w, &w.opt_e2_b, &mut self.o2, &mut self.g2, w1, w2, dz1, h1, w_1, dz2, h2, w_2, 1)?;

        let elems = vox.max(w2);
        let (ci, w0i, w2i, voxi, vox2i) = (c as i32, w0 as i32, w2 as i32, vox as i32, vox2 as i32);
        unsafe {
            eng.stream
                .launch_builder(&k3d.fn_opt_pool_gdir_3d)
                .arg(&self.o0)
                .arg(&self.o2)
                .arg(&w.opt_gdir_w)
                .arg(&w.opt_gdir_b)
                .arg(&mut self.g_dir)
                .arg(&mut self.opt_pool)
                .arg(&ci)
                .arg(&w0i)
                .arg(&w2i)
                .arg(&voxi)
                .arg(&vox2i)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(elems, 256), c as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

pub struct CudaUfno3dWorkspace {
    rms_sq: CudaSlice<f64>,
    u_energy: CudaSlice<f64>,
    x_in: CudaSlice<f32>,
    e0: CudaSlice<f32>,
    e1: CudaSlice<f32>,
    e2: CudaSlice<f32>,
    modes_in: CudaSlice<f32>,
    modes_out: CudaSlice<f32>,
    b2: CudaSlice<f32>,
    d1: CudaSlice<f32>,
    u: CudaSlice<f32>,
    out_harm: CudaSlice<f32>,
    scale_tot: CudaSlice<f32>,
    scale_mult: CudaSlice<f32>,
    dummy_gate_out: CudaSlice<f32>,
}

impl CudaUfno3dWorkspace {
    pub fn new(
        eng: &CudaEngine,
        dz: usize,
        h: usize,
        wd: usize,
        c: usize,
        w: &CudaUfno3dWeights,
    ) -> Result<Self, DriverError> {
        let (dz1, h1, w_1) = (dz / 2, h / 2, wd / 2);
        let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);
        let (vox, vox1, vox2) = (dz * h * wd, dz1 * h1 * w_1, dz2 * h2 * w_2);
        let m1 = w.modes.min(dz2 / 2).max(1);
        let m2 = w.modes.min(h2 / 2).max(1);
        let m3 = w.modes.min(w_2 / 2 + 1).max(1);
        let n_modes = 4 * m1 * m2 * m3;
        let s = &eng.stream;
        Ok(Self {
            rms_sq: s.alloc_zeros::<f64>(c)?,
            u_energy: s.alloc_zeros::<f64>(c * w0)?,
            x_in: s.alloc_zeros::<f32>(c * (NUM_SH_BASIS + 5) * vox)?,
            e0: s.alloc_zeros::<f32>(c * w0 * vox)?,
            e1: s.alloc_zeros::<f32>(c * w1 * vox1)?,
            e2: s.alloc_zeros::<f32>(c * w2 * vox2)?,
            modes_in: s.alloc_zeros::<f32>(c * n_modes * w2 * 2)?,
            modes_out: s.alloc_zeros::<f32>(c * n_modes * w2 * 2)?,
            b2: s.alloc_zeros::<f32>(c * w2 * vox2)?,
            d1: s.alloc_zeros::<f32>(c * w1 * vox1)?,
            u: s.alloc_zeros::<f32>(c * w0 * vox)?,
            out_harm: s.alloc_zeros::<f32>(c * NUM_SH_BASIS * vox)?,
            scale_tot: s.alloc_zeros::<f32>(c)?,
            scale_mult: s.alloc_zeros::<f32>(c)?,
            dummy_gate_out: s.alloc_zeros::<f32>(4)?,
        })
    }

    pub fn forward_view(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        cache: &CudaUfno3dCache,
        w: &CudaUfno3dWeights,
        v_in: CudaView<f32>,
        mut z_out: CudaViewMut<f32>,
        add_v: bool,
    ) -> Result<(), DriverError> {
        let (dz, h, wd, c, d) = (sc.depth, sc.height, sc.width, sc.channels, sc.num_dirs);
        let (dz1, h1, w_1) = (dz / 2, h / 2, wd / 2);
        let (dz2, h2, w_2) = (dz1 / 2, h1 / 2, w_1 / 2);
        let vox = dz * h * wd;
        let vox2 = dz2 * h2 * w_2;
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);
        let m1 = w.modes.min(dz2 / 2).max(1);
        let m2 = w.modes.min(h2 / 2).max(1);
        let m3 = w.modes.min(w_2 / 2 + 1).max(1);
        let n_modes = 4 * m1 * m2 * m3;

        let (ci, di, voxi) = (c as i32, d as i32, vox as i32);
        let (dz2i, h2i, w2i) = (dz2 as i32, h2 as i32, w_2 as i32);
        let (w0w_i, w2w_i) = (w0 as i32, w2 as i32);
        let (morig_i, m1i, m2i, m3i) = (w.modes as i32, m1 as i32, m2 as i32, m3 as i32);
        let add_v_i = if add_v { 1i32 } else { 0i32 };

        eng.stream.memset_zeros(&mut self.rms_sq)?;
        eng.stream.memset_zeros(&mut self.u_energy)?;

        let blocks_rms = div_ceil(d * vox, 256).min(512);
        let dgo = &mut self.dummy_gate_out;
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_chan_rms_sq)
                .arg(&v_in)
                .arg(&mut self.rms_sq)
                .arg(&di)
                .arg(&ci)
                .arg(&voxi)
                .launch(LaunchConfig {
                    grid_dim: (blocks_rms, c as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&k3d.fn_harm_proj_norm_3d)
                .arg(&v_in)
                .arg(&self.rms_sq)
                .arg(&sc.basis)
                .arg(&sc.hemi_norm_w)
                .arg(&sc.sig_s_open)
                .arg(&mut self.x_in)
                .arg(&di)
                .arg(&ci)
                .arg(&voxi)
                .arg(&sc.phase_g)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256), c as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;

            #[allow(clippy::too_many_arguments)]
            let mut launch_conv_dyn = |inp_a: &CudaSlice<f32>,
                                       inp_b: &CudaSlice<f32>,
                                       wt: &CudaSlice<f32>,
                                       gate_in: &CudaSlice<f32>,
                                       out: &mut CudaSlice<f32>,
                                       ca: usize,
                                       cb_b: usize,
                                       oc: usize,
                                       za: usize,
                                       ha: usize,
                                       wa: usize,
                                       zo: usize,
                                       ho: usize,
                                       wo: usize,
                                       mode_in: i32,
                                       has_gate: i32|
             -> Result<(), DriverError> {
                let oc_grp = ((oc + 7) / 8) * c;
                let (cbi_a, cbi_b, oci) = (ca as i32, cb_b as i32, oc as i32);
                let (zai, hai, wai) = (za as i32, ha as i32, wa as i32);
                let (zoi, hoi, woi) = (zo as i32, ho as i32, wo as i32);
                let (act_odd, no_b, wr_out, no_gate) = (2i32, 0i32, 1i32, 0i32);
                eng.stream
                    .launch_builder(&k3d.fn_conv3x3x3_fused)
                    .arg(inp_a)
                    .arg(inp_b)
                    .arg(wt)
                    .arg(&eng.dummy_f32)
                    .arg(gate_in)
                    .arg(out)
                    .arg(&mut *dgo)
                    .arg(&ci)
                    .arg(&cbi_a)
                    .arg(&cbi_b)
                    .arg(&oci)
                    .arg(&zai)
                    .arg(&hai)
                    .arg(&wai)
                    .arg(&zoi)
                    .arg(&hoi)
                    .arg(&woi)
                    .arg(&mode_in)
                    .arg(&act_odd)
                    .arg(&no_b)
                    .arg(&has_gate)
                    .arg(&wr_out)
                    .arg(&no_gate)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(wo, 16), div_ceil(ho, 8) * div_ceil(zo, 2), oc_grp as u32),
                        block_dim: (16, 8, 2),
                        shared_mem_bytes: 0,
                    })?;
                Ok(())
            };

            launch_conv_dyn(&self.x_in, &eng.dummy_f32, &w.e0_w, &cache.g0, &mut self.e0, NUM_SH_BASIS + 5, 0, w0, dz, h, wd, dz, h, wd, 0, 1)?;
            launch_conv_dyn(&self.e0, &eng.dummy_f32, &w.e1_w, &cache.g1, &mut self.e1, w0, 0, w1, dz, h, wd, dz1, h1, w_1, 1, 1)?;
            launch_conv_dyn(&self.e1, &eng.dummy_f32, &w.e2_w, &cache.g2, &mut self.e2, w1, 0, w2, dz1, h1, w_1, dz2, h2, w_2, 1, 1)?;

            let pow2 = dz2.is_power_of_two() && h2.is_power_of_two() && w_2.is_power_of_two() && vox2 <= 4096;
            let smem_fft = if pow2 { (vox2 * 8) as u32 } else { 0 };
            eng.stream
                .launch_builder(&k3d.fn_rfft3_extract)
                .arg(&self.e2)
                .arg(&mut self.modes_in)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&dz2i)
                .arg(&h2i)
                .arg(&w2i)
                .arg(&m1i)
                .arg(&m2i)
                .arg(&m3i)
                .launch(LaunchConfig {
                    grid_dim: ((c * w2) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem_fft,
                })?;

            eng.stream
                .launch_builder(&k3d.fn_spectral_matmul_3d)
                .arg(&self.modes_in)
                .arg(&w.fno_w)
                .arg(&mut self.modes_out)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&morig_i)
                .arg(&m1i)
                .arg(&m2i)
                .arg(&m3i)
                .launch(LaunchConfig {
                    grid_dim: (n_modes as u32, c as u32, 1),
                    block_dim: (w2 as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&k3d.fn_irfft3_res_odd)
                .arg(&self.modes_out)
                .arg(&self.e2)
                .arg(&w.w_e2_w)
                .arg(&mut self.b2)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&dz2i)
                .arg(&h2i)
                .arg(&w2i)
                .arg(&m1i)
                .arg(&m2i)
                .arg(&m3i)
                .launch(LaunchConfig {
                    grid_dim: ((c * w2) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem_fft,
                })?;

            launch_conv_dyn(&self.b2, &self.e1, &w.d1_w, &eng.dummy_f32, &mut self.d1, w2, w1, w1, dz2, h2, w_2, dz1, h1, w_1, 2, 0)?;
            launch_conv_dyn(&self.d1, &self.e0, &w.d0_w, &eng.dummy_f32, &mut self.u, w1, w0, w0, dz1, h1, w_1, dz, h, wd, 2, 0)?;

            eng.stream
                .launch_builder(&k3d.fn_harm_out_energy_3d)
                .arg(&self.u)
                .arg(&w.harm_out_w)
                .arg(&mut self.out_harm)
                .arg(&mut self.u_energy)
                .arg(&ci)
                .arg(&w0w_i)
                .arg(&voxi)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256), c as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&eng.fn_scale_mlp)
                .arg(&cache.opt_pool)
                .arg(&self.u_energy)
                .arg(&self.rms_sq)
                .arg(&w.sc0_w)
                .arg(&w.sc0_b)
                .arg(&w.sc2_w)
                .arg(&w.sc2_b)
                .arg(&mut self.scale_tot)
                .arg(&mut self.scale_mult)
                .arg(&ci)
                .arg(&di)
                .arg(&w0w_i)
                .arg(&w2w_i)
                .arg(&voxi)
                .launch(LaunchConfig {
                    grid_dim: (c as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&k3d.fn_out_dir_add_3d)
                .arg(&v_in)
                .arg(&self.out_harm)
                .arg(&sc.basis)
                .arg(&cache.g_dir)
                .arg(&self.scale_tot)
                .arg(&self.scale_mult)
                .arg(&mut z_out)
                .arg(&di)
                .arg(&ci)
                .arg(&voxi)
                .arg(&add_v_i)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 256), c as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

struct Krylov3dTmp {
    n: usize,
    wall_tmp: CudaSlice<f32>,
    vol_tmp: CudaSlice<f32>,
    norm_dev: CudaSlice<f64>,
}

impl Krylov3dTmp {
    fn sweep_step(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        rad_in: CudaView<f32>,
        mut out_dst: CudaViewMut<f32>,
        emit_scale: f32,
        mode: i32,
    ) -> Result<(), DriverError> {
        let vox = sc.depth * sc.height * sc.width;
        let (voxi, ci, di, dsi) = (vox as i32, sc.channels as i32, sc.num_dirs as i32, sc.d_src as i32);
        let (dzi, hi, wi, msi) = (sc.depth as i32, sc.height as i32, sc.width as i32, sc.max_steps as i32);
        if sc.d_src == 1 {
            unsafe {
                eng.stream
                    .launch_builder(&k3d.fn_k_iso_3d)
                    .arg(&rad_in)
                    .arg(&sc.solid)
                    .arg(&sc.albedo)
                    .arg(&sc.wall_emit)
                    .arg(&sc.vol_emit)
                    .arg(&sc.sig_s_open)
                    .arg(&sc.beta_cell)
                    .arg(&sc.exposed_dvox)
                    .arg(&sc.hn_inv_vox)
                    .arg(&mut self.wall_tmp)
                    .arg(&mut self.vol_tmp)
                    .arg(&ci)
                    .arg(&di)
                    .arg(&voxi)
                    .arg(&emit_scale)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(vox, 256), sc.channels as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            unsafe {
                eng.stream
                    .launch_builder(&k3d.fn_k_aniso_3d)
                    .arg(&rad_in)
                    .arg(&sc.solid)
                    .arg(&sc.albedo)
                    .arg(&sc.wall_emit)
                    .arg(&sc.vol_emit)
                    .arg(&sc.sig_s_open)
                    .arg(&sc.beta_cell)
                    .arg(&sc.exposed_dvox)
                    .arg(&sc.hn_inv_vox)
                    .arg(&sc.phase_mat)
                    .arg(&mut self.wall_tmp)
                    .arg(&mut self.vol_tmp)
                    .arg(&ci)
                    .arg(&di)
                    .arg(&voxi)
                    .arg(&emit_scale)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(vox, 256), (sc.num_dirs * sc.channels) as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        unsafe {
            eng.stream
                .launch_builder(&k3d.fn_ray_unified_3d)
                .arg(&sc.solid)
                .arg(&sc.trans_cell)
                .arg(&self.wall_tmp)
                .arg(&self.vol_tmp)
                .arg(&sc.dirs)
                .arg(&rad_in)
                .arg(&mut out_dst)
                .arg(&di)
                .arg(&dsi)
                .arg(&ci)
                .arg(&dzi)
                .arg(&hi)
                .arg(&wi)
                .arg(&sc.step_size)
                .arg(&msi)
                .arg(&mode)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(vox, 128), sc.num_dirs as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn norm_f64(&mut self, eng: &CudaEngine, buf: CudaView<f32>) -> Result<f64, DriverError> {
        eng.stream.memset_zeros(&mut self.norm_dev)?;
        let ni = self.n as i32;
        let blocks = div_ceil((self.n + 3) / 4, 256).min(1024);
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_norm_sq)
                .arg(&buf)
                .arg(&mut self.norm_dev)
                .arg(&ni)
                .launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let host = eng.stream.clone_dtoh(&self.norm_dev)?;
        Ok(host[0].sqrt())
    }

    fn dot_f64(&mut self, eng: &CudaEngine, a: &CudaSlice<f32>, b: &CudaSlice<f32>) -> Result<f64, DriverError> {
        eng.stream.memset_zeros(&mut self.norm_dev)?;
        let ni = self.n as i32;
        let blocks = div_ceil((self.n + 3) / 4, 256).min(1024);
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_dot_pair)
                .arg(a)
                .arg(b)
                .arg(&mut self.norm_dev)
                .arg(&ni)
                .launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let host = eng.stream.clone_dtoh(&self.norm_dev)?;
        Ok(host[0])
    }
}

fn scale_copy_3d(eng: &CudaEngine, n: usize, src: CudaView<f32>, mut dst: CudaViewMut<f32>, scale: f32) -> Result<(), DriverError> {
    let ni = n as i32;
    let blocks = div_ceil((n + 3) / 4, 256).min(1024);
    unsafe {
        eng.stream
            .launch_builder(&eng.fn_scale_copy)
            .arg(&src)
            .arg(&mut dst)
            .arg(&scale)
            .arg(&ni)
            .launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

fn axpby_3d(eng: &CudaEngine, n: usize, mut y: CudaViewMut<f32>, a: f32, x: CudaView<f32>, b: f32) -> Result<(), DriverError> {
    let ni = n as i32;
    let blocks = div_ceil((n + 3) / 4, 256).min(1024);
    unsafe {
        eng.stream
            .launch_builder(&eng.fn_axpby)
            .arg(&mut y)
            .arg(&a)
            .arg(&x)
            .arg(&b)
            .arg(&ni)
            .launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

pub struct CudaKrylov3dWorkspace {
    pub n: usize,
    pub restart: usize,
    tmp: Krylov3dTmp,
    b_dev: CudaSlice<f32>,
    pub x_dev: CudaSlice<f32>,
    r_dev: CudaSlice<f32>,
    tk_dev: CudaSlice<f32>,
    w_dev: CudaSlice<f32>,
    r_hat_dev: CudaSlice<f32>,
    p_dev: CudaSlice<f32>,
    s_dev: CudaSlice<f32>,
    v_bicg_dev: CudaSlice<f32>,
    t_bicg_dev: CudaSlice<f32>,
    v_flat: CudaSlice<f32>,
    z_flat: CudaSlice<f32>,
    h_dev: CudaSlice<f64>,
    y_dev: CudaSlice<f32>,
}

impl CudaKrylov3dWorkspace {
    pub fn new(
        eng: &CudaEngine,
        d: usize,
        c: usize,
        dz: usize,
        h: usize,
        w: usize,
        restart: usize,
    ) -> Result<Self, DriverError> {
        let vox = dz * h * w;
        let cvox = c * vox;
        let n = d * cvox;
        let s = &eng.stream;
        Ok(Self {
            n,
            restart,
            tmp: Krylov3dTmp {
                n,
                wall_tmp: s.alloc_zeros::<f32>(cvox)?,
                vol_tmp: s.alloc_zeros::<f32>(d * cvox)?,
                norm_dev: s.alloc_zeros::<f64>(1)?,
            },
            b_dev: s.alloc_zeros::<f32>(n)?,
            x_dev: s.alloc_zeros::<f32>(n)?,
            r_dev: s.alloc_zeros::<f32>(n)?,
            tk_dev: s.alloc_zeros::<f32>(n)?,
            w_dev: s.alloc_zeros::<f32>(n)?,
            r_hat_dev: s.alloc_zeros::<f32>(n)?,
            p_dev: s.alloc_zeros::<f32>(n)?,
            s_dev: s.alloc_zeros::<f32>(n)?,
            v_bicg_dev: s.alloc_zeros::<f32>(n)?,
            t_bicg_dev: s.alloc_zeros::<f32>(n)?,
            v_flat: s.alloc_zeros::<f32>((restart + 1) * n)?,
            z_flat: s.alloc_zeros::<f32>(restart * n)?,
            h_dev: s.alloc_zeros::<f64>(restart + 2)?,
            y_dev: s.alloc_zeros::<f32>(restart)?,
        })
    }

    pub fn profile_ops_3d(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        precond: Option<(&CudaUfno3dWeights, &CudaUfno3dCache, &mut CudaUfno3dWorkspace)>,
        iters: usize,
    ) -> Result<(f64, Option<f64>), DriverError> {
        self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 0)?;
        eng.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 0.0, 1)?;
        }
        eng.sync()?;
        let sweep_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let ufno_ms = if let Some((cw, uc, uws)) = precond {
            uws.forward_view(eng, k3d, sc, uc, cw, self.tk_dev.slice(..), self.r_dev.slice_mut(..), false)?;
            eng.sync()?;
            let t1 = Instant::now();
            for _ in 0..iters {
                uws.forward_view(eng, k3d, sc, uc, cw, self.tk_dev.slice(..), self.r_dev.slice_mut(..), false)?;
            }
            eng.sync()?;
            Some(t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64))
        } else {
            None
        };
        Ok((sweep_ms, ufno_ms))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_fgmres_ext(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        mut precond: Option<(&CudaUfno3dWeights, &CudaUfno3dCache, &mut CudaUfno3dWorkspace)>,
        precond_steps: Option<usize>,
        max_sweeps: usize,
        tol: Option<f32>,
        init_rad: Option<&[f32]>,
    ) -> Result<SolveResult, DriverError> {
        let t0 = Instant::now();
        let ni = self.n as i32;
        let blocks = div_ceil((self.n + 3) / 4, 256).min(1024);
        let m_cap = self.restart;

        eng.stream.memset_zeros(&mut self.x_dev)?;
        self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.b_dev.slice_mut(..), 1.0, 0)?;
        let mut sweeps = 1usize;
        let qn = self.tmp.norm_f64(eng, self.b_dev.slice(..))? as f32 + 1e-8;

        if let Some(r0) = init_rad {
            eng.stream.memcpy_htod(r0, &mut self.x_dev)?;
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
            axpby_3d(eng, self.n, self.r_dev.slice_mut(..), -1.0, self.tk_dev.slice(..), 1.0)?;
        } else {
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
        }

        let mut history = Vec::new();
        let max_p = precond_steps.unwrap_or(usize::MAX);
        let mut p_calls = 0usize;

        while sweeps < max_sweeps {
            let beta = self.tmp.norm_f64(eng, self.r_dev.slice(..))?;
            let rel0 = (beta as f32) / qn;
            if rel0 < tol.unwrap_or(0.0) {
                if history.is_empty() {
                    history.push(rel0);
                }
                break;
            }
            let inv_b = 1.0 / ((beta as f32) + 1e-30);
            scale_copy_3d(eng, self.n, self.r_dev.slice(..), self.v_flat.slice_mut(0..self.n), inv_b)?;

            let mut r_tri = vec![vec![0.0f64; m_cap]; m_cap];
            let mut cs = vec![0.0f64; m_cap];
            let mut sn = vec![0.0f64; m_cap];
            let mut g_rhs = vec![0.0f64; m_cap + 1];
            g_rhs[0] = beta;

            let mut m_done = 0usize;
            let mut converged = false;

            for j in 0..m_cap {
                if sweeps >= max_sweeps {
                    break;
                }
                let vj_off = j * self.n;
                let zj_off = j * self.n;
                if p_calls < max_p {
                    if let Some((cw, uc, ref mut uws)) = precond {
                        uws.forward_view(
                            eng,
                            k3d,
                            sc,
                            uc,
                            cw,
                            self.v_flat.slice(vj_off..vj_off + self.n),
                            self.z_flat.slice_mut(zj_off..zj_off + self.n),
                            true,
                        )?;
                        p_calls += 1;
                    } else {
                        eng.stream.memcpy_dtod(
                            &self.v_flat.slice(vj_off..vj_off + self.n),
                            &mut self.z_flat.slice_mut(zj_off..zj_off + self.n),
                        )?;
                    }
                } else {
                    eng.stream.memcpy_dtod(
                        &self.v_flat.slice(vj_off..vj_off + self.n),
                        &mut self.z_flat.slice_mut(zj_off..zj_off + self.n),
                    )?;
                }

                self.tmp.sweep_step(
                    eng,
                    k3d,
                    sc,
                    self.z_flat.slice(zj_off..zj_off + self.n),
                    self.w_dev.slice_mut(..),
                    0.0,
                    1,
                )?;
                sweeps += 1;

                let k_vecs = (j + 1) as i32;
                let norm_slot = (j + 1) as i32;
                let k_chunks = div_ceil(j + 1, 8);
                eng.stream.memset_zeros(&mut self.h_dev)?;
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_multi_dot)
                        .arg(&self.v_flat)
                        .arg(&self.w_dev)
                        .arg(&mut self.h_dev)
                        .arg(&k_vecs)
                        .arg(&norm_slot)
                        .arg(&ni)
                        .launch(LaunchConfig {
                            grid_dim: (blocks, k_chunks, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                let h_host = eng.stream.clone_dtoh(&self.h_dev)?;
                let w_pre = h_host[j + 1].max(0.0).sqrt();
                let mut col = vec![0.0f64; j + 2];
                for i in 0..=j {
                    col[i] = h_host[i];
                }

                eng.stream.memset_zeros(&mut self.h_dev.slice_mut((j + 1)..(j + 2)))?;
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_sub_multi_norm)
                        .arg(&self.v_flat)
                        .arg(&mut self.h_dev)
                        .arg(&mut self.w_dev)
                        .arg(&k_vecs)
                        .arg(&norm_slot)
                        .arg(&ni)
                        .launch(LaunchConfig {
                            grid_dim: (blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                let h_after = eng.stream.clone_dtoh(&self.h_dev)?;
                let mut h_next = h_after[j + 1].max(0.0).sqrt();

                if h_next < 0.7 * w_pre && h_next > 1e-30 {
                    eng.stream.memset_zeros(&mut self.h_dev)?;
                    unsafe {
                        eng.stream
                            .launch_builder(&eng.fn_multi_dot)
                            .arg(&self.v_flat)
                            .arg(&self.w_dev)
                            .arg(&mut self.h_dev)
                            .arg(&k_vecs)
                            .arg(&norm_slot)
                            .arg(&ni)
                            .launch(LaunchConfig {
                                grid_dim: (blocks, k_chunks, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    let corr = eng.stream.clone_dtoh(&self.h_dev)?;
                    for i in 0..=j {
                        col[i] += corr[i];
                    }
                    eng.stream.memset_zeros(&mut self.h_dev.slice_mut((j + 1)..(j + 2)))?;
                    unsafe {
                        eng.stream
                            .launch_builder(&eng.fn_sub_multi_norm)
                            .arg(&self.v_flat)
                            .arg(&mut self.h_dev)
                            .arg(&mut self.w_dev)
                            .arg(&k_vecs)
                            .arg(&norm_slot)
                            .arg(&ni)
                            .launch(LaunchConfig {
                                grid_dim: (blocks, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    let h_corr = eng.stream.clone_dtoh(&self.h_dev)?;
                    h_next = h_corr[j + 1].max(0.0).sqrt();
                }

                col[j + 1] = h_next;
                if h_next > 1e-12 {
                    let inv_h = 1.0 / (h_next as f32);
                    let vnext_off = (j + 1) * self.n;
                    scale_copy_3d(
                        eng,
                        self.n,
                        self.w_dev.slice(..),
                        self.v_flat.slice_mut(vnext_off..vnext_off + self.n),
                        inv_h,
                    )?;
                }

                for i in 0..j {
                    let tmp = cs[i] * col[i] + sn[i] * col[i + 1];
                    col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1];
                    col[i] = tmp;
                }
                let denom = col[j].hypot(col[j + 1]);
                let (cs_j, sn_j) = if denom < 1e-30 { (1.0, 0.0) } else { (col[j] / denom, col[j + 1] / denom) };
                cs[j] = cs_j;
                sn[j] = sn_j;
                col[j] = cs_j * col[j] + sn_j * col[j + 1];
                for i in 0..=j {
                    r_tri[i][j] = col[i];
                }
                g_rhs[j + 1] = -sn_j * g_rhs[j];
                g_rhs[j] *= cs_j;
                m_done = j + 1;

                let res_est = (g_rhs[j + 1].abs() as f32) / qn;
                history.push(res_est);
                if let Some(t_val) = tol {
                    if res_est < t_val {
                        converged = true;
                        break;
                    }
                }
                if h_next <= 1e-12 {
                    converged = true;
                    break;
                }
            }

            if m_done == 0 {
                break;
            }
            let mut y = vec![0.0f64; m_done];
            for i in (0..m_done).rev() {
                let mut s = g_rhs[i];
                for k in (i + 1)..m_done {
                    s -= r_tri[i][k] * y[k];
                }
                let diag = if r_tri[i][i].abs() < 1e-30 { 1e-30 } else { r_tri[i][i] };
                y[i] = s / diag;
            }
            let y_f32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
            eng.stream.memcpy_htod(&y_f32, &mut self.y_dev.slice_mut(0..m_done))?;

            let m_i = m_done as i32;
            let clamp_fin = if converged || sweeps >= max_sweeps { 1i32 } else { 0i32 };
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_linear_comb_add)
                    .arg(&self.z_flat)
                    .arg(&self.y_dev)
                    .arg(&mut self.x_dev)
                    .arg(&m_i)
                    .arg(&ni)
                    .arg(&clamp_fin)
                    .launch(LaunchConfig {
                        grid_dim: (blocks, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            if converged || sweeps >= max_sweeps {
                break;
            }
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
            axpby_3d(eng, self.n, self.r_dev.slice_mut(..), -1.0, self.tk_dev.slice(..), 1.0)?;
        }

        self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 2)?;
        let fin_norm = self.tmp.norm_f64(eng, self.tk_dev.slice(..))? as f32;
        eng.sync()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rad = eng.stream.clone_dtoh(&self.x_dev)?;
        Ok(SolveResult {
            radiance: rad,
            sweeps,
            rel_residual: fin_norm / qn,
            elapsed_ms,
            history_rel_res: history,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_bicgstab_ext(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        one_shot_precond: Option<(&CudaUfno3dWeights, &CudaUfno3dCache, &mut CudaUfno3dWorkspace)>,
        max_sweeps: usize,
        tol: Option<f32>,
        init_rad: Option<&[f32]>,
    ) -> Result<SolveResult, DriverError> {
        let t0 = Instant::now();
        eng.stream.memset_zeros(&mut self.x_dev)?;
        self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.b_dev.slice_mut(..), 1.0, 0)?;
        let mut sweeps = 1usize;
        let qn = self.tmp.norm_f64(eng, self.b_dev.slice(..))? as f32 + 1e-8;

        if sweeps >= max_sweeps && init_rad.is_none() && one_shot_precond.is_none() {
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.x_dev)?;
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 2)?;
            let fin_rel = (self.tmp.norm_f64(eng, self.tk_dev.slice(..))? as f32) / qn;
            eng.sync()?;
            return Ok(SolveResult {
                radiance: eng.stream.clone_dtoh(&self.x_dev)?,
                sweeps,
                rel_residual: fin_rel,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                history_rel_res: vec![fin_rel],
            });
        }

        if let Some(r0) = init_rad {
            eng.stream.memcpy_htod(r0, &mut self.x_dev)?;
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
            sweeps += 1;
        } else if let Some((cw, uc, uws)) = one_shot_precond {
            uws.forward_view(eng, k3d, sc, uc, cw, self.b_dev.slice(..), self.x_dev.slice_mut(..), true)?;
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
            sweeps += 1;
        } else {
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.x_dev)?;
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
            axpby_3d(eng, self.n, self.r_dev.slice_mut(..), -1.0, self.tk_dev.slice(..), 1.0)?;
        }
        eng.stream.memcpy_dtod(&self.r_dev, &mut self.r_hat_dev)?;
        eng.stream.memset_zeros(&mut self.p_dev)?;
        eng.stream.memset_zeros(&mut self.v_bicg_dev)?;

        let mut rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? as f32) / qn;
        let mut rel_hist = vec![rel];
        let mut rho_prev = 1.0f64;
        let mut alpha = 1.0f64;
        let mut omega = 1.0f64;
        let mut first = true;

        while !(tol.map_or(false, |t| rel < t)) && sweeps + 1 <= max_sweeps {
            let rho = self.tmp.dot_f64(eng, &self.r_hat_dev, &self.r_dev)?;
            if rho.abs() < 1e-30 {
                break;
            }
            if first {
                eng.stream.memcpy_dtod(&self.r_dev, &mut self.p_dev)?;
                first = false;
            } else {
                let beta = ((rho / rho_prev) * (alpha / omega)) as f32;
                let om = omega as f32;
                axpby_3d(eng, self.n, self.p_dev.slice_mut(..), -om, self.v_bicg_dev.slice(..), 1.0)?;
                axpby_3d(eng, self.n, self.p_dev.slice_mut(..), 1.0, self.r_dev.slice(..), beta)?;
            }

            self.tmp.sweep_step(eng, k3d, sc, self.p_dev.slice(..), self.v_bicg_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            let denom = self.tmp.dot_f64(eng, &self.r_hat_dev, &self.v_bicg_dev)?;
            if denom.abs() < 1e-30 {
                break;
            }
            alpha = rho / denom;
            let al = alpha as f32;
            eng.stream.memcpy_dtod(&self.r_dev, &mut self.s_dev)?;
            axpby_3d(eng, self.n, self.s_dev.slice_mut(..), -al, self.v_bicg_dev.slice(..), 1.0)?;
            let rel_s = (self.tmp.norm_f64(eng, self.s_dev.slice(..))? as f32) / qn;
            if tol.map_or(false, |t| rel_s < t) || sweeps + 1 > max_sweeps {
                axpby_3d(eng, self.n, self.x_dev.slice_mut(..), al, self.p_dev.slice(..), 1.0)?;
                rel_hist.push(rel_s);
                break;
            }

            self.tmp.sweep_step(eng, k3d, sc, self.s_dev.slice(..), self.t_bicg_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            let tt = self.tmp.dot_f64(eng, &self.t_bicg_dev, &self.t_bicg_dev)?;
            if tt < 1e-30 {
                axpby_3d(eng, self.n, self.x_dev.slice_mut(..), al, self.p_dev.slice(..), 1.0)?;
                break;
            }
            omega = self.tmp.dot_f64(eng, &self.t_bicg_dev, &self.s_dev)? / tt;
            let om = omega as f32;
            axpby_3d(eng, self.n, self.x_dev.slice_mut(..), al, self.p_dev.slice(..), 1.0)?;
            axpby_3d(eng, self.n, self.x_dev.slice_mut(..), om, self.s_dev.slice(..), 1.0)?;
            eng.stream.memcpy_dtod(&self.s_dev, &mut self.r_dev)?;
            axpby_3d(eng, self.n, self.r_dev.slice_mut(..), -om, self.t_bicg_dev.slice(..), 1.0)?;
            rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? as f32) / qn;
            rel_hist.push(rel);
            if omega.abs() < 1e-30 {
                break;
            }
            rho_prev = rho;
        }

        self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 2)?;
        let fin_rel = (self.tmp.norm_f64(eng, self.tk_dev.slice(..))? as f32) / qn;
        eng.sync()?;
        let mut rad = eng.stream.clone_dtoh(&self.x_dev)?;
        for v in &mut rad {
            *v = v.max(0.0);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(SolveResult {
            radiance: rad,
            sweeps,
            rel_residual: fin_rel,
            elapsed_ms,
            history_rel_res: rel_hist,
        })
    }

    pub fn solve_source_iter(
        &mut self,
        eng: &CudaEngine,
        k3d: &Cuda3dKernels,
        sc: &CudaScene3dCache,
        max_sweeps: usize,
        tol: Option<f32>,
    ) -> Result<SolveResult, DriverError> {
        let t0 = Instant::now();
        eng.stream.memset_zeros(&mut self.x_dev)?;
        let mut sweeps = 0usize;
        let mut qn = 0.0f32;
        let mut history = Vec::new();
        for k in 0..max_sweeps {
            self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 0)?;
            sweeps += 1;
            if k == 0 {
                qn = (self.tmp.norm_f64(eng, self.tk_dev.slice(..))? as f32) + 1e-8;
            }
            eng.stream.memcpy_dtod(&self.tk_dev, &mut self.r_dev)?;
            axpby_3d(eng, self.n, self.r_dev.slice_mut(..), -1.0, self.x_dev.slice(..), 1.0)?;
            let rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? as f32) / qn;
            history.push(rel);
            eng.stream.memcpy_dtod(&self.tk_dev, &mut self.x_dev)?;
            if tol.map_or(false, |t| rel < t) {
                break;
            }
        }
        self.tmp.sweep_step(eng, k3d, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 2)?;
        let fin_rel = (self.tmp.norm_f64(eng, self.tk_dev.slice(..))? as f32) / qn.max(1e-8);
        eng.sync()?;
        Ok(SolveResult {
            radiance: eng.stream.clone_dtoh(&self.x_dev)?,
            sweeps,
            rel_residual: fin_rel,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            history_rel_res: history,
        })
    }
}
