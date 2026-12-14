//! System & kernel-level Rust CUDA driver backend using cudarc + precompiled PTX kernels.

pub mod cuda_3d;
pub mod cuda_aaa_gi;
pub mod cuda_game_gi;
pub mod cuda_inv3d;
pub mod cuda_mc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut, DriverError,
    LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use nlo_core::inverse_cpu::ProjectedLbfgs;
use nlo_core::nlom::{UfnoWeights, NUM_HARMONICS};
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::SolveResult;
use nlo_core::transport_cpu::CpuTransport;
use std::sync::Arc;
use std::time::Instant;

const RAY_SWEEP_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ray_sweep.cubin"));
const KRYLOV_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/krylov.cubin"));
const UFNO_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ufno.cubin"));

#[inline]
fn div_ceil(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

fn clone_dtod(stream: &Arc<CudaStream>, src: &CudaSlice<f32>) -> Result<CudaSlice<f32>, DriverError> {
    let mut dst = stream.alloc_zeros::<f32>(src.len())?;
    stream.memcpy_dtod(src, &mut dst)?;
    Ok(dst)
}

fn solve_linear_f64(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let m = b.len();
    for i in 0..m {
        let mut piv = i;
        let mut best = a[i][i].abs();
        for r in (i + 1)..m {
            if a[r][i].abs() > best {
                best = a[r][i].abs();
                piv = r;
            }
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = if a[i][i].abs() < 1e-18 { 1e-18 } else { a[i][i] };
        for r in (i + 1)..m {
            let f = a[r][i] / diag;
            for c in i..m {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut s = b[i];
        for c in (i + 1)..m {
            s -= a[i][c] * x[c];
        }
        let diag = if a[i][i].abs() < 1e-18 { 1e-18 } else { a[i][i] };
        x[i] = s / diag;
    }
    x
}

pub struct CudaEngine {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    _mod_ray: Arc<CudaModule>,
    _mod_kry: Arc<CudaModule>,
    _mod_ufno: Arc<CudaModule>,

    fn_precompute_scene: CudaFunction,
    fn_k_iso: CudaFunction,
    fn_k_aniso: CudaFunction,
    fn_ray_unified: CudaFunction,
    fn_ray_bwd: CudaFunction,
    fn_adj_k_prop: CudaFunction,
    fn_compose_lamps: CudaFunction,
    fn_fluence_loss_seed: CudaFunction,
    fn_accum_lamp_grad: CudaFunction,

    fn_norm_sq: CudaFunction,
    fn_dot_pair: CudaFunction,
    fn_scale_copy: CudaFunction,
    fn_axpby: CudaFunction,
    fn_multi_dot: CudaFunction,
    fn_sub_multi_norm: CudaFunction,
    fn_linear_comb_add: CudaFunction,
    _fn_fluence: CudaFunction,

    fn_chan_rms_sq: CudaFunction,
    fn_harm_proj_norm: CudaFunction,
    fn_conv3x3_fused: CudaFunction,
    fn_opt_pool_gdir: CudaFunction,
    fn_rfft2_extract: CudaFunction,
    fn_spectral_matmul: CudaFunction,
    fn_irfft2_res_odd: CudaFunction,
    fn_harm_out_energy: CudaFunction,
    fn_scale_mlp: CudaFunction,
    fn_out_dir_add: CudaFunction,

    pub dummy_f32: CudaSlice<f32>,
}

impl CudaEngine {
    pub fn new(device_ordinal: usize) -> Result<Self, DriverError> {
        let ctx = CudaContext::new(device_ordinal)?;
        let stream = ctx.default_stream();
        let mod_ray = ctx.load_module(Ptx::from_binary(RAY_SWEEP_CUBIN.to_vec()))?;
        let mod_kry = ctx.load_module(Ptx::from_binary(KRYLOV_CUBIN.to_vec()))?;
        let mod_ufno = ctx.load_module(Ptx::from_binary(UFNO_CUBIN.to_vec()))?;
        let dummy_f32 = stream.alloc_zeros::<f32>(4)?;

        Ok(Self {
            fn_precompute_scene: mod_ray.load_function("precompute_scene_k_kernel")?,
            fn_k_iso: mod_ray.load_function("compute_k_sources_iso_kernel")?,
            fn_k_aniso: mod_ray.load_function("compute_k_sources_aniso_kernel")?,
            fn_ray_unified: mod_ray.load_function("ray_sweep_unified_kernel")?,
            fn_ray_bwd: mod_ray.load_function("ray_sweep_bwd_kernel")?,
            fn_adj_k_prop: mod_ray.load_function("adjoint_k_prop_kernel")?,
            fn_compose_lamps: mod_ray.load_function("compose_lamps_kernel")?,
            fn_fluence_loss_seed: mod_ray.load_function("fluence_loss_seed_kernel")?,
            fn_accum_lamp_grad: mod_ray.load_function("accum_lamp_grad_kernel")?,

            fn_norm_sq: mod_kry.load_function("norm_sq_kernel")?,
            fn_dot_pair: mod_kry.load_function("dot_pair_kernel")?,
            fn_scale_copy: mod_kry.load_function("scale_copy_kernel")?,
            fn_axpby: mod_kry.load_function("axpby_kernel")?,
            fn_multi_dot: mod_kry.load_function("multi_dot_kernel")?,
            fn_sub_multi_norm: mod_kry.load_function("sub_multi_and_norm_kernel")?,
            fn_linear_comb_add: mod_kry.load_function("linear_comb_add_kernel")?,
            _fn_fluence: mod_kry.load_function("fluence_kernel")?,

            fn_chan_rms_sq: mod_ufno.load_function("channel_rms_sq_kernel")?,
            fn_harm_proj_norm: mod_ufno.load_function("harm_proj_norm_kernel")?,
            fn_conv3x3_fused: mod_ufno.load_function("conv3x3_fused_kernel")?,
            fn_opt_pool_gdir: mod_ufno.load_function("opt_pool_and_gdir_kernel")?,
            fn_rfft2_extract: mod_ufno.load_function("rfft2_extract_modes_kernel")?,
            fn_spectral_matmul: mod_ufno.load_function("spectral_mode_matmul_kernel")?,
            fn_irfft2_res_odd: mod_ufno.load_function("irfft2_from_modes_res_odd_kernel")?,
            fn_harm_out_energy: mod_ufno.load_function("harm_out_and_u_energy_kernel")?,
            fn_scale_mlp: mod_ufno.load_function("scale_mlp_kernel")?,
            fn_out_dir_add: mod_ufno.load_function("out_dir_scale_add_kernel")?,

            ctx,
            stream,
            _mod_ray: mod_ray,
            _mod_kry: mod_kry,
            _mod_ufno: mod_ufno,
            dummy_f32,
        })
    }

    pub fn sync(&self) -> Result<(), DriverError> {
        self.stream.synchronize()
    }
}

pub struct CudaSceneCache {
    pub height: usize,
    pub width: usize,
    pub channels: usize,
    pub num_dirs: usize,
    pub step_size: f32,
    pub max_steps: usize,
    pub phase_g: f32,
    pub d_src: usize,

    pub solid: CudaSlice<f32>,
    pub albedo: CudaSlice<f32>,
    pub wall_emit: CudaSlice<f32>,
    pub vol_emit: CudaSlice<f32>,
    pub dirs: CudaSlice<f32>,
    pub phase_mat: CudaSlice<f32>,

    pub trans_cell: CudaSlice<f32>,
    pub beta_cell: CudaSlice<f32>,
    pub sig_s_open: CudaSlice<f32>,
    pub opt4_bc: CudaSlice<f32>,
    pub exposed_dhw: CudaSlice<f32>,
    pub hn_inv_hw: CudaSlice<f32>,
    pub hemi_norm_w: CudaSlice<f32>,
    pub basis: CudaSlice<f32>,
}

impl CudaSceneCache {
    pub fn upload(
        eng: &CudaEngine,
        scene: &SceneFields,
        num_dirs: usize,
        step_size: f32,
        theta_offset: f32,
    ) -> Result<Self, DriverError> {
        let h = scene.height;
        let w = scene.width;
        let c = scene.channels;
        let hw = h * w;
        let chw = c * hw;
        let max_steps = ((h as f32).hypot(w as f32) / step_size).ceil() as usize + 1;
        let d_src = if scene.phase_g.abs() < 1e-6 { 1 } else { num_dirs };

        let mut cpu_eng = CpuTransport::new(h, w, num_dirs, step_size);
        if theta_offset.abs() > 0.0 {
            cpu_eng.set_angle_offset(theta_offset);
        }
        let dirs_flat: Vec<f32> = cpu_eng.dirs.iter().flat_map(|x| x.iter().copied()).collect();
        let phase_flat = if d_src > 1 { cpu_eng.phase_matrix(scene.phase_g) } else { vec![1.0f32; 4] };

        let mut basis_cpu = vec![0.0f32; NUM_HARMONICS * num_dirs];
        for (di, &a) in cpu_eng.angles.iter().enumerate() {
            basis_cpu[di] = 1.0;
            for m in 1..=7 {
                let (sa, ca) = ((m as f32) * a).sin_cos();
                basis_cpu[(2 * m - 1) * num_dirs + di] = ca;
                basis_cpu[(2 * m) * num_dirs + di] = sa;
            }
        }

        let solid = eng.stream.clone_htod(&scene.solid)?;
        let albedo = eng.stream.clone_htod(&scene.albedo)?;
        let wall_emit = eng.stream.clone_htod(&scene.wall_emission)?;
        let vol_emit = eng.stream.clone_htod(&scene.vol_emission)?;
        let sigma_a = eng.stream.clone_htod(&scene.sigma_a)?;
        let sigma_s = eng.stream.clone_htod(&scene.sigma_s)?;
        let dirs = eng.stream.clone_htod(&dirs_flat)?;
        let phase_mat = eng.stream.clone_htod(&phase_flat)?;
        let basis = eng.stream.clone_htod(&basis_cpu)?;

        let mut trans_cell = eng.stream.alloc_zeros::<f32>(chw)?;
        let mut beta_cell = eng.stream.alloc_zeros::<f32>(chw)?;
        let mut sig_s_open = eng.stream.alloc_zeros::<f32>(chw)?;
        let mut opt4_bc = eng.stream.alloc_zeros::<f32>(c * 4 * hw)?;
        let mut exposed_dhw = eng.stream.alloc_zeros::<f32>(num_dirs * hw)?;
        let mut hn_inv_hw = eng.stream.alloc_zeros::<f32>(hw)?;
        let mut hemi_norm_w = eng.stream.alloc_zeros::<f32>(c * num_dirs * hw)?;

        let cfg = LaunchConfig {
            grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        let (ci, di, hi, wi) = (c as i32, num_dirs as i32, h as i32, w as i32);
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_precompute_scene)
                .arg(&solid)
                .arg(&albedo)
                .arg(&sigma_a)
                .arg(&sigma_s)
                .arg(&dirs)
                .arg(&mut trans_cell)
                .arg(&mut beta_cell)
                .arg(&mut sig_s_open)
                .arg(&mut opt4_bc)
                .arg(&mut exposed_dhw)
                .arg(&mut hn_inv_hw)
                .arg(&mut hemi_norm_w)
                .arg(&ci)
                .arg(&di)
                .arg(&hi)
                .arg(&wi)
                .arg(&step_size)
                .launch(cfg)?;
        }

        Ok(Self {
            height: h,
            width: w,
            channels: c,
            num_dirs,
            step_size,
            max_steps,
            phase_g: scene.phase_g,
            d_src,
            solid,
            albedo,
            wall_emit,
            vol_emit,
            dirs,
            phase_mat,
            trans_cell,
            beta_cell,
            sig_s_open,
            opt4_bc,
            exposed_dhw,
            hn_inv_hw,
            hemi_norm_w,
            basis,
        })
    }
}

pub struct CudaUfnoWeights {
    pub base_width: usize,
    pub modes: usize,
    pub w0: usize,
    pub w1: usize,
    pub w2: usize,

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

impl CudaUfnoWeights {
    pub fn upload(eng: &CudaEngine, w: &UfnoWeights) -> Result<Self, DriverError> {
        let s = &eng.stream;
        Ok(Self {
            base_width: w.base_width,
            modes: w.modes,
            w0: w.w0,
            w1: w.w1,
            w2: w.w2,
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

pub struct CudaUfnoCache {
    pub g0: CudaSlice<f32>,
    pub g1: CudaSlice<f32>,
    pub g2: CudaSlice<f32>,
    pub g_dir: CudaSlice<f32>,
    pub opt_pool: CudaSlice<f32>,
}

impl CudaUfnoCache {
    pub fn prepare(eng: &CudaEngine, sc: &CudaSceneCache, w: &CudaUfnoWeights) -> Result<Self, DriverError> {
        let (h, wd, c) = (sc.height, sc.width, sc.channels);
        let (h1, w_1) = (h / 2, wd / 2);
        let (h2, w_2) = (h1 / 2, w_1 / 2);
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);

        let mut o0 = eng.stream.alloc_zeros::<f32>(c * w0 * h * wd)?;
        let mut o1 = eng.stream.alloc_zeros::<f32>(c * w1 * h1 * w_1)?;
        let mut o2 = eng.stream.alloc_zeros::<f32>(c * w2 * h2 * w_2)?;

        let mut g0 = eng.stream.alloc_zeros::<f32>(c * w0 * h * wd)?;
        let mut g1 = eng.stream.alloc_zeros::<f32>(c * w1 * h1 * w_1)?;
        let mut g2 = eng.stream.alloc_zeros::<f32>(c * w2 * h2 * w_2)?;
        let mut g_dir = eng.stream.alloc_zeros::<f32>(c * h * wd)?;
        let mut opt_pool = eng.stream.alloc_zeros::<f32>(c * w2)?;

        let launch_conv = |inp: &CudaSlice<f32>,
                           weight: &CudaSlice<f32>,
                           bias: &CudaSlice<f32>,
                           out: &mut CudaSlice<f32>,
                           g_out: &mut CudaSlice<f32>,
                           ca: usize,
                           oc: usize,
                           ha: usize,
                           wa: usize,
                           ho: usize,
                           wo: usize,
                           mode_in: i32|
         -> Result<(), DriverError> {
            let oc_grp = ((oc + 7) / 8) * c;
            let cfg = LaunchConfig {
                grid_dim: (div_ceil(wo, 16), div_ceil(ho, 16), oc_grp as u32),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let (cb, cai, cbi, oci) = (c as i32, ca as i32, 0i32, oc as i32);
            let (hai, wai, hoi, woi) = (ha as i32, wa as i32, ho as i32, wo as i32);
            let (act_silu, has_b, has_g, w_out, w_gate) = (1i32, 1i32, 0i32, 1i32, 1i32);
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_conv3x3_fused)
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
                    .arg(&hai)
                    .arg(&wai)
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

        launch_conv(&sc.opt4_bc, &w.opt_e0_w, &w.opt_e0_b, &mut o0, &mut g0, 4, w0, h, wd, h, wd, 0)?;
        launch_conv(&o0, &w.opt_e1_w, &w.opt_e1_b, &mut o1, &mut g1, w0, w1, h, wd, h1, w_1, 1)?;
        launch_conv(&o1, &w.opt_e2_w, &w.opt_e2_b, &mut o2, &mut g2, w1, w2, h1, w_1, h2, w_2, 1)?;

        let hw = h * wd;
        let hw2 = h2 * w_2;
        let elems = hw.max(w2);
        let (ci, w0i, w2i, hwi, hw2i) = (c as i32, w0 as i32, w2 as i32, hw as i32, hw2 as i32);
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_opt_pool_gdir)
                .arg(&o0)
                .arg(&o2)
                .arg(&w.opt_gdir_w)
                .arg(&w.opt_gdir_b)
                .arg(&mut g_dir)
                .arg(&mut opt_pool)
                .arg(&ci)
                .arg(&w0i)
                .arg(&w2i)
                .arg(&hwi)
                .arg(&hw2i)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(elems, 256), c as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(Self { g0, g1, g2, g_dir, opt_pool })
    }
}

pub struct CudaUfnoWorkspace {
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

impl CudaUfnoWorkspace {
    pub fn new(eng: &CudaEngine, h: usize, wd: usize, c: usize, w: &CudaUfnoWeights) -> Result<Self, DriverError> {
        let (h1, w_1) = (h / 2, wd / 2);
        let (h2, w_2) = (h1 / 2, w_1 / 2);
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);
        let m1 = w.modes.min(h2 / 2).max(1);
        let m2 = w.modes.min(w_2 / 2 + 1).max(1);
        let n_modes = 2 * m1 * m2;

        let s = &eng.stream;
        Ok(Self {
            rms_sq: s.alloc_zeros::<f64>(c)?,
            u_energy: s.alloc_zeros::<f64>(c * w0)?,
            x_in: s.alloc_zeros::<f32>(c * (NUM_HARMONICS + 4) * h * wd)?,
            e0: s.alloc_zeros::<f32>(c * w0 * h * wd)?,
            e1: s.alloc_zeros::<f32>(c * w1 * h1 * w_1)?,
            e2: s.alloc_zeros::<f32>(c * w2 * h2 * w_2)?,
            modes_in: s.alloc_zeros::<f32>(c * n_modes * w2 * 2)?,
            modes_out: s.alloc_zeros::<f32>(c * n_modes * w2 * 2)?,
            b2: s.alloc_zeros::<f32>(c * w2 * h2 * w_2)?,
            d1: s.alloc_zeros::<f32>(c * w1 * h1 * w_1)?,
            u: s.alloc_zeros::<f32>(c * w0 * h * wd)?,
            out_harm: s.alloc_zeros::<f32>(c * NUM_HARMONICS * h * wd)?,
            scale_tot: s.alloc_zeros::<f32>(c)?,
            scale_mult: s.alloc_zeros::<f32>(c)?,
            dummy_gate_out: s.alloc_zeros::<f32>(4)?,
        })
    }

    pub fn forward_view(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        cache: &CudaUfnoCache,
        w: &CudaUfnoWeights,
        v_in: CudaView<f32>,
        mut z_out: CudaViewMut<f32>,
        add_v: bool,
    ) -> Result<(), DriverError> {
        let (h, wd, c, d) = (sc.height, sc.width, sc.channels, sc.num_dirs);
        let hw = h * wd;
        let (h1, w_1) = (h / 2, wd / 2);
        let (h2, w_2) = (h1 / 2, w_1 / 2);
        let (w0, w1, w2) = (w.w0, w.w1, w.w2);
        let m1 = w.modes.min(h2 / 2).max(1);
        let m2 = w.modes.min(w_2 / 2 + 1).max(1);

        eng.stream.memset_zeros(&mut self.rms_sq)?;
        eng.stream.memset_zeros(&mut self.u_energy)?;

        let (di, ci, hi, wi, hwi) = (d as i32, c as i32, h as i32, wd as i32, hw as i32);
        let blocks_rms = div_ceil(d * hw, 256).min(128);
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_chan_rms_sq)
                .arg(&v_in)
                .arg(&mut self.rms_sq)
                .arg(&di)
                .arg(&ci)
                .arg(&hwi)
                .launch(LaunchConfig { grid_dim: (blocks_rms, c as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&eng.fn_harm_proj_norm)
                .arg(&v_in)
                .arg(&self.rms_sq)
                .arg(&sc.basis)
                .arg(&sc.hemi_norm_w)
                .arg(&sc.sig_s_open)
                .arg(&mut self.x_in)
                .arg(&di)
                .arg(&ci)
                .arg(&hi)
                .arg(&wi)
                .arg(&sc.phase_g)
                .launch(LaunchConfig { grid_dim: (div_ceil(wd, 16), div_ceil(h, 16), c as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
        }

        let (zero, one, two) = (0i32, 1i32, 2i32);
        let (h1i, w1i, h2i, w2i) = (h1 as i32, w_1 as i32, h2 as i32, w_2 as i32);
        let (w0i, w1w_i, w2w_i) = (w0 as i32, w1 as i32, w2 as i32);
        let in_ch_e0 = (NUM_HARMONICS + 4) as i32;

        unsafe {
            eng.stream
                .launch_builder(&eng.fn_conv3x3_fused)
                .arg(&self.x_in)
                .arg(&eng.dummy_f32)
                .arg(&w.e0_w)
                .arg(&eng.dummy_f32)
                .arg(&cache.g0)
                .arg(&mut self.e0)
                .arg(&mut self.dummy_gate_out)
                .arg(&ci)
                .arg(&in_ch_e0)
                .arg(&zero)
                .arg(&w0i)
                .arg(&hi)
                .arg(&wi)
                .arg(&hi)
                .arg(&wi)
                .arg(&zero)
                .arg(&two)
                .arg(&zero)
                .arg(&one)
                .arg(&one)
                .arg(&zero)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(wd, 16), div_ceil(h, 16), (((w0 + 7) / 8) * c) as u32),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&eng.fn_conv3x3_fused)
                .arg(&self.e0)
                .arg(&eng.dummy_f32)
                .arg(&w.e1_w)
                .arg(&eng.dummy_f32)
                .arg(&cache.g1)
                .arg(&mut self.e1)
                .arg(&mut self.dummy_gate_out)
                .arg(&ci)
                .arg(&w0i)
                .arg(&zero)
                .arg(&w1w_i)
                .arg(&hi)
                .arg(&wi)
                .arg(&h1i)
                .arg(&w1i)
                .arg(&one)
                .arg(&two)
                .arg(&zero)
                .arg(&one)
                .arg(&one)
                .arg(&zero)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(w_1, 16), div_ceil(h1, 16), (((w1 + 7) / 8) * c) as u32),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&eng.fn_conv3x3_fused)
                .arg(&self.e1)
                .arg(&eng.dummy_f32)
                .arg(&w.e2_w)
                .arg(&eng.dummy_f32)
                .arg(&cache.g2)
                .arg(&mut self.e2)
                .arg(&mut self.dummy_gate_out)
                .arg(&ci)
                .arg(&w1w_i)
                .arg(&zero)
                .arg(&w2w_i)
                .arg(&h1i)
                .arg(&w1i)
                .arg(&h2i)
                .arg(&w2i)
                .arg(&one)
                .arg(&two)
                .arg(&zero)
                .arg(&one)
                .arg(&one)
                .arg(&zero)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(w_2, 16), div_ceil(h2, 16), (((w2 + 7) / 8) * c) as u32),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        let (m1i, m2i, mo_i) = (m1 as i32, m2 as i32, w.modes as i32);
        let n_modes = 2 * m1 * m2;
        let fft_threads = (h2 * w_2).min(256).max(32) as u32;
        let fft_smem = if h2.is_power_of_two() && w_2.is_power_of_two() && h2 <= 64 && w_2 <= 64 {
            (h2 * w_2 * 8) as u32
        } else {
            0
        };
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_rfft2_extract)
                .arg(&self.e2)
                .arg(&mut self.modes_in)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&h2i)
                .arg(&w2i)
                .arg(&m1i)
                .arg(&m2i)
                .launch(LaunchConfig {
                    grid_dim: ((c * w2) as u32, 1, 1),
                    block_dim: (fft_threads, 1, 1),
                    shared_mem_bytes: fft_smem,
                })?;

            eng.stream
                .launch_builder(&eng.fn_spectral_matmul)
                .arg(&self.modes_in)
                .arg(&w.fno_w)
                .arg(&mut self.modes_out)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&mo_i)
                .arg(&m1i)
                .arg(&m2i)
                .launch(LaunchConfig { grid_dim: (n_modes as u32, c as u32, 1), block_dim: (w2 as u32, 1, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&eng.fn_irfft2_res_odd)
                .arg(&self.modes_out)
                .arg(&self.e2)
                .arg(&w.w_e2_w)
                .arg(&mut self.b2)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&h2i)
                .arg(&w2i)
                .arg(&m1i)
                .arg(&m2i)
                .launch(LaunchConfig {
                    grid_dim: ((c * w2) as u32, 1, 1),
                    block_dim: (fft_threads, 1, 1),
                    shared_mem_bytes: fft_smem,
                })?;
        }

        unsafe {
            eng.stream
                .launch_builder(&eng.fn_conv3x3_fused)
                .arg(&self.b2)
                .arg(&self.e1)
                .arg(&w.d1_w)
                .arg(&eng.dummy_f32)
                .arg(&eng.dummy_f32)
                .arg(&mut self.d1)
                .arg(&mut self.dummy_gate_out)
                .arg(&ci)
                .arg(&w2w_i)
                .arg(&w1w_i)
                .arg(&w1w_i)
                .arg(&h2i)
                .arg(&w2i)
                .arg(&h1i)
                .arg(&w1i)
                .arg(&two)
                .arg(&two)
                .arg(&zero)
                .arg(&zero)
                .arg(&one)
                .arg(&zero)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(w_1, 16), div_ceil(h1, 16), (((w1 + 7) / 8) * c) as u32),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                })?;

            eng.stream
                .launch_builder(&eng.fn_conv3x3_fused)
                .arg(&self.d1)
                .arg(&self.e0)
                .arg(&w.d0_w)
                .arg(&eng.dummy_f32)
                .arg(&eng.dummy_f32)
                .arg(&mut self.u)
                .arg(&mut self.dummy_gate_out)
                .arg(&ci)
                .arg(&w1w_i)
                .arg(&w0i)
                .arg(&w0i)
                .arg(&h1i)
                .arg(&w1i)
                .arg(&hi)
                .arg(&wi)
                .arg(&two)
                .arg(&two)
                .arg(&zero)
                .arg(&zero)
                .arg(&one)
                .arg(&zero)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(wd, 16), div_ceil(h, 16), (((w0 + 7) / 8) * c) as u32),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        let add_v_i = if add_v { 1i32 } else { 0i32 };
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_harm_out_energy)
                .arg(&self.u)
                .arg(&w.harm_out_w)
                .arg(&mut self.out_harm)
                .arg(&mut self.u_energy)
                .arg(&ci)
                .arg(&w0i)
                .arg(&hi)
                .arg(&wi)
                .launch(LaunchConfig { grid_dim: (div_ceil(wd, 16), div_ceil(h, 16), c as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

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
                .arg(&w0i)
                .arg(&w2w_i)
                .arg(&hwi)
                .launch(LaunchConfig { grid_dim: (c as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&eng.fn_out_dir_add)
                .arg(&v_in)
                .arg(&self.out_harm)
                .arg(&sc.basis)
                .arg(&cache.g_dir)
                .arg(&self.scale_tot)
                .arg(&self.scale_mult)
                .arg(&mut z_out)
                .arg(&di)
                .arg(&ci)
                .arg(&hi)
                .arg(&wi)
                .arg(&add_v_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(wd, 16), div_ceil(h, 16), c as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
        }
        Ok(())
    }
}

struct KrylovTmp {
    n: usize,
    wall_tmp: CudaSlice<f32>,
    vol_tmp: CudaSlice<f32>,
    h_dev: CudaSlice<f64>,
    norm_dev: CudaSlice<f64>,
}

impl KrylovTmp {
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
                .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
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
                .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }
        let host = eng.stream.clone_dtoh(&self.norm_dev)?;
        Ok(host[0])
    }

    fn sweep_step(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        rad_in: CudaView<f32>,
        mut out_dst: CudaViewMut<f32>,
        emit_scale: f32,
        mode: i32,
    ) -> Result<(), DriverError> {
        let (h, w, c, d, ds) = (sc.height as i32, sc.width as i32, sc.channels as i32, sc.num_dirs as i32, sc.d_src as i32);
        if sc.d_src == 1 {
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_k_iso)
                    .arg(&rad_in)
                    .arg(&sc.solid)
                    .arg(&sc.albedo)
                    .arg(&sc.wall_emit)
                    .arg(&sc.vol_emit)
                    .arg(&sc.sig_s_open)
                    .arg(&sc.beta_cell)
                    .arg(&sc.exposed_dhw)
                    .arg(&sc.hn_inv_hw)
                    .arg(&mut self.wall_tmp)
                    .arg(&mut self.vol_tmp)
                    .arg(&c)
                    .arg(&d)
                    .arg(&h)
                    .arg(&w)
                    .arg(&emit_scale)
                    .launch(LaunchConfig { grid_dim: (div_ceil(sc.width, 16), div_ceil(sc.height, 16), sc.channels as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            }
        } else {
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_k_aniso)
                    .arg(&rad_in)
                    .arg(&sc.solid)
                    .arg(&sc.albedo)
                    .arg(&sc.wall_emit)
                    .arg(&sc.vol_emit)
                    .arg(&sc.sig_s_open)
                    .arg(&sc.beta_cell)
                    .arg(&sc.exposed_dhw)
                    .arg(&sc.hn_inv_hw)
                    .arg(&sc.phase_mat)
                    .arg(&mut self.wall_tmp)
                    .arg(&mut self.vol_tmp)
                    .arg(&c)
                    .arg(&d)
                    .arg(&h)
                    .arg(&w)
                    .arg(&emit_scale)
                    .launch(LaunchConfig { grid_dim: (div_ceil(sc.width, 16), div_ceil(sc.height, 16), (sc.num_dirs * sc.channels) as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            }
        }
        let max_si = sc.max_steps as i32;
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_ray_unified)
                .arg(&sc.solid)
                .arg(&sc.trans_cell)
                .arg(&self.wall_tmp)
                .arg(&self.vol_tmp)
                .arg(&sc.dirs)
                .arg(&rad_in)
                .arg(&mut out_dst)
                .arg(&d)
                .arg(&ds)
                .arg(&c)
                .arg(&h)
                .arg(&w)
                .arg(&sc.step_size)
                .arg(&max_si)
                .arg(&mode)
                .launch(LaunchConfig { grid_dim: (div_ceil(sc.width, 16), div_ceil(sc.height, 16), sc.num_dirs as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
        }
        Ok(())
    }
}

pub struct CudaKrylovWorkspace {
    n: usize,
    restart: usize,
    tmp: KrylovTmp,
    b_dev: CudaSlice<f32>,
    x_dev: CudaSlice<f32>,
    r_dev: CudaSlice<f32>,
    w_dev: CudaSlice<f32>,
    tk_dev: CudaSlice<f32>,
    v_flat: CudaSlice<f32>,
    z_flat: CudaSlice<f32>,
    y_dev: CudaSlice<f32>,
    p_dev: CudaSlice<f32>,
    v_bicg_dev: CudaSlice<f32>,
    s_dev: CudaSlice<f32>,
    rhat_dev: CudaSlice<f32>,
}

impl CudaKrylovWorkspace {
    pub fn new(eng: &CudaEngine, d: usize, c: usize, h: usize, w: usize, restart: usize) -> Result<Self, DriverError> {
        let hw = h * w;
        let chw = c * hw;
        let n = d * chw;
        let s = &eng.stream;
        Ok(Self {
            n,
            restart,
            tmp: KrylovTmp {
                n,
                wall_tmp: s.alloc_zeros::<f32>(chw)?,
                vol_tmp: s.alloc_zeros::<f32>(d * chw)?,
                h_dev: s.alloc_zeros::<f64>(restart + 2)?,
                norm_dev: s.alloc_zeros::<f64>(2)?,
            },
            b_dev: s.alloc_zeros::<f32>(n)?,
            x_dev: s.alloc_zeros::<f32>(n)?,
            r_dev: s.alloc_zeros::<f32>(n)?,
            w_dev: s.alloc_zeros::<f32>(n)?,
            tk_dev: s.alloc_zeros::<f32>(n)?,
            v_flat: s.alloc_zeros::<f32>((restart + 1) * n)?,
            z_flat: s.alloc_zeros::<f32>(restart * n)?,
            y_dev: s.alloc_zeros::<f32>(restart)?,
            p_dev: s.alloc_zeros::<f32>(n)?,
            v_bicg_dev: s.alloc_zeros::<f32>(n)?,
            s_dev: s.alloc_zeros::<f32>(n)?,
            rhat_dev: s.alloc_zeros::<f32>(n)?,
        })
    }

    pub fn compute_rel_residual(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        q_norm: f64,
    ) -> Result<f32, DriverError> {
        self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.tk_dev.slice_mut(..), 1.0, 2)?;
        let n_res = self.tmp.norm_f64(eng, self.tk_dev.slice(..))?;
        Ok((n_res / q_norm) as f32)
    }

    pub fn benchmark_ops(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        weights: &CudaUfnoWeights,
        ucache: &CudaUfnoCache,
        uws: &mut CudaUfnoWorkspace,
        iters: usize,
    ) -> Result<(f64, f64), DriverError> {
        let warmup = 5usize;
        for _ in 0..warmup {
            uws.forward_view(eng, sc, ucache, weights, self.x_dev.slice(..), self.w_dev.slice_mut(..), false)?;
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.w_dev.slice_mut(..), 0.0, 1)?;
        }
        eng.sync()?;
        let tu = Instant::now();
        for _ in 0..iters {
            uws.forward_view(eng, sc, ucache, weights, self.x_dev.slice(..), self.w_dev.slice_mut(..), false)?;
        }
        eng.sync()?;
        let ufno_ms = (tu.elapsed().as_secs_f64() * 1000.0) / (iters.max(1) as f64);

        let ts = Instant::now();
        for _ in 0..iters {
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.w_dev.slice_mut(..), 0.0, 1)?;
        }
        eng.sync()?;
        let sweep_ms = (ts.elapsed().as_secs_f64() * 1000.0) / (iters.max(1) as f64);
        Ok((ufno_ms, sweep_ms))
    }

    pub fn solve_fgmres(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        precond: Option<(&CudaUfnoWeights, &CudaUfnoCache, &mut CudaUfnoWorkspace)>,
        max_sweeps: usize,
        tol: Option<f32>,
        blind: bool,
    ) -> Result<SolveResult, DriverError> {
        self.solve_fgmres_ext(eng, sc, precond, max_sweeps, tol, blind, None, false, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_fgmres_ext(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        mut precond: Option<(&CudaUfnoWeights, &CudaUfnoCache, &mut CudaUfnoWorkspace)>,
        max_sweeps: usize,
        tol: Option<f32>,
        blind: bool,
        init_rad: Option<&[f32]>,
        one_shot_precond: bool,
        precond_steps: Option<usize>,
        q_norm_override: Option<f64>,
    ) -> Result<SolveResult, DriverError> {
        let n = self.n;
        let _ni = n as i32;
        let _restart = self.restart;
        let blocks = div_ceil((n + 3) / 4, 256).min(1024);

        eng.sync()?;
        let t0 = Instant::now();

        let mut sweeps = 0usize;
        let q_norm: f64;
        if let Some(x0) = init_rad {
            if let Some(qn) = q_norm_override {
                q_norm = qn;
            } else if tol.is_some() {
                eng.stream.memset_zeros(&mut self.tk_dev)?;
                self.tmp.sweep_step(eng, sc, self.tk_dev.slice(..), self.b_dev.slice_mut(..), 1.0, 0)?;
                sweeps += 1;
                q_norm = self.tmp.norm_f64(eng, self.b_dev.slice(..))? + 1e-8;
            } else {
                q_norm = 0.0; // resolved cleanly after first r_0 sweep below
            }
            eng.stream.memcpy_htod(x0, &mut self.x_dev)?;
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
            sweeps += 1;
            let qn_final = if q_norm > 0.0 {
                q_norm
            } else {
                self.tmp.norm_f64(eng, self.r_dev.slice(..))? + 1e-8
            };
            return self.finish_fgmres_loop(eng, sc, precond, max_sweeps, tol, blind, precond_steps, sweeps, qn_final, t0, blocks);
        }

        eng.stream.memset_zeros(&mut self.x_dev)?;
        self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.b_dev.slice_mut(..), 1.0, 0)?;
        sweeps += 1;
        q_norm = match q_norm_override {
            Some(v) => v,
            None => self.tmp.norm_f64(eng, self.b_dev.slice(..))? + 1e-8,
        };

        if max_sweeps <= 1 {
            eng.sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.x_dev)?;
            let final_rel = self.compute_rel_residual(eng, sc, q_norm)?;
            let rad = eng.stream.clone_dtoh(&self.x_dev)?;
            return Ok(SolveResult { radiance: rad, sweeps, rel_residual: final_rel, elapsed_ms: ms, history_rel_res: vec![final_rel] });
        }

        if one_shot_precond && !blind {
            if let Some((wts, cache, ref mut ufno_ws)) = precond {
                ufno_ws.forward_view(eng, sc, cache, wts, self.b_dev.slice(..), self.x_dev.slice_mut(..), true)?;
                self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
                sweeps += 1;
                precond = None;
            } else {
                eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
            }
        } else {
            eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
        }
        self.finish_fgmres_loop(eng, sc, precond, max_sweeps, tol, blind, precond_steps, sweeps, q_norm, t0, blocks)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_fgmres_loop(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        mut precond: Option<(&CudaUfnoWeights, &CudaUfnoCache, &mut CudaUfnoWorkspace)>,
        max_sweeps: usize,
        tol: Option<f32>,
        blind: bool,
        precond_steps: Option<usize>,
        mut sweeps: usize,
        q_norm: f64,
        t0: Instant,
        blocks: u32,
    ) -> Result<SolveResult, DriverError> {
        let n = self.n;
        let ni = n as i32;
        let restart = self.restart;
        let mut history = Vec::new();

        while sweeps < max_sweeps {
            let beta = self.tmp.norm_f64(eng, self.r_dev.slice(..))?;
            if (beta / q_norm) < (tol.unwrap_or(0.0) as f64) {
                break;
            }
            let inv_b = 1.0f32 / ((beta as f32) + 1e-30);
            unsafe {
                let mut v0 = self.v_flat.slice_mut(0..n);
                eng.stream
                    .launch_builder(&eng.fn_scale_copy)
                    .arg(&self.r_dev)
                    .arg(&mut v0)
                    .arg(&inv_b)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }

            let mut r_tri = vec![vec![0.0f64; restart]; restart];
            let mut cs = vec![0.0f64; restart];
            let mut sn = vec![0.0f64; restart];
            let mut g_rhs = vec![0.0f64; restart + 1];
            g_rhs[0] = beta;

            let mut m_done = 0usize;
            let mut converged = false;

            for j in 0..restart {
                if sweeps >= max_sweeps {
                    break;
                }
                if j < precond_steps.unwrap_or(usize::MAX) {
                    if let Some((wts, cache, ref mut ufno_ws)) = precond {
                        if blind {
                            eng.stream.memset_zeros(&mut self.tk_dev)?;
                            ufno_ws.forward_view(eng, sc, cache, wts, self.tk_dev.slice(..), self.z_flat.slice_mut(j * n..(j + 1) * n), false)?;
                            eng.stream.memcpy_dtod(&self.v_flat.slice(j * n..(j + 1) * n), &mut self.z_flat.slice_mut(j * n..(j + 1) * n))?;
                        } else {
                            ufno_ws.forward_view(eng, sc, cache, wts, self.v_flat.slice(j * n..(j + 1) * n), self.z_flat.slice_mut(j * n..(j + 1) * n), true)?;
                        }
                    } else {
                        eng.stream.memcpy_dtod(&self.v_flat.slice(j * n..(j + 1) * n), &mut self.z_flat.slice_mut(j * n..(j + 1) * n))?;
                    }
                } else {
                    eng.stream.memcpy_dtod(&self.v_flat.slice(j * n..(j + 1) * n), &mut self.z_flat.slice_mut(j * n..(j + 1) * n))?;
                }

                self.tmp.sweep_step(eng, sc, self.z_flat.slice(j * n..(j + 1) * n), self.w_dev.slice_mut(..), 0.0, 1)?;
                sweeps += 1;

                let k_vecs = (j + 1) as i32;
                let k_chunks = div_ceil(j + 1, 8);
                let w_norm_slot = restart as i32;
                let norm_slot = (restart + 1) as i32;

                eng.stream.memset_zeros(&mut self.tmp.h_dev)?;
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_multi_dot)
                        .arg(&self.v_flat)
                        .arg(&self.w_dev)
                        .arg(&mut self.tmp.h_dev)
                        .arg(&k_vecs)
                        .arg(&w_norm_slot)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, k_chunks, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

                    eng.stream
                        .launch_builder(&eng.fn_sub_multi_norm)
                        .arg(&self.v_flat)
                        .arg(&mut self.tmp.h_dev)
                        .arg(&mut self.w_dev)
                        .arg(&k_vecs)
                        .arg(&norm_slot)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }

                let mut h_host = eng.stream.clone_dtoh(&self.tmp.h_dev)?;
                let w_pre_sq = h_host[restart].max(0.0);
                let mut norm_sq = h_host[restart + 1].max(0.0);

                if norm_sq < 0.49 * w_pre_sq && norm_sq > 1e-30 {
                    eng.stream.memset_zeros(&mut self.tmp.h_dev)?;
                    unsafe {
                        eng.stream
                            .launch_builder(&eng.fn_multi_dot)
                            .arg(&self.v_flat)
                            .arg(&self.w_dev)
                            .arg(&mut self.tmp.h_dev)
                            .arg(&k_vecs)
                            .arg(&w_norm_slot)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, k_chunks, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                        eng.stream
                            .launch_builder(&eng.fn_sub_multi_norm)
                            .arg(&self.v_flat)
                            .arg(&mut self.tmp.h_dev)
                            .arg(&mut self.w_dev)
                            .arg(&k_vecs)
                            .arg(&norm_slot)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    }
                    let hc2 = eng.stream.clone_dtoh(&self.tmp.h_dev)?;
                    for i in 0..=j {
                        h_host[i] += hc2[i];
                    }
                    norm_sq = hc2[restart + 1].max(0.0);
                }
                let h_next = norm_sq.sqrt();

                if h_next > 1e-12 {
                    let inv_h = 1.0f32 / (h_next as f32);
                    unsafe {
                        let mut vj1 = self.v_flat.slice_mut((j + 1) * n..(j + 2) * n);
                        eng.stream
                            .launch_builder(&eng.fn_scale_copy)
                            .arg(&self.w_dev)
                            .arg(&mut vj1)
                            .arg(&inv_h)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    }
                }

                let mut col = vec![0.0f64; j + 2];
                for i in 0..=j {
                    col[i] = h_host[i];
                }
                col[j + 1] = h_next;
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

                let res_est = (g_rhs[j + 1].abs() / q_norm) as f32;
                history.push(res_est);
                if tol.map_or(false, |t_val| res_est < t_val) || h_next <= 1e-12 {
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

            let clamp_flag = if converged || sweeps >= max_sweeps { 1i32 } else { 0i32 };
            let md_i = m_done as i32;
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_linear_comb_add)
                    .arg(&self.z_flat)
                    .arg(&self.y_dev)
                    .arg(&mut self.x_dev)
                    .arg(&md_i)
                    .arg(&ni)
                    .arg(&clamp_flag)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            if clamp_flag == 1 {
                break;
            }
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
            sweeps += 1;
        }

        eng.sync()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let final_rel = self.compute_rel_residual(eng, sc, q_norm)?;
        let rad_host = eng.stream.clone_dtoh(&self.x_dev)?;
        Ok(SolveResult { radiance: rad_host, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: history })
    }

    pub fn solve_source_iter(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        max_sweeps: usize,
        tol: Option<f32>,
    ) -> Result<SolveResult, DriverError> {
        let n = self.n;
        let ni = n as i32;
        let blocks = div_ceil((n + 3) / 4, 256).min(1024);

        eng.sync()?;
        let t0 = Instant::now();
        eng.stream.memset_zeros(&mut self.x_dev)?;
        let mut q_norm: Option<f64> = None;
        let mut history = Vec::new();
        let mut sweeps = 0usize;

        for _ in 0..max_sweeps {
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.w_dev.slice_mut(..), 1.0, 0)?;
            sweeps += 1;
            let qn = match q_norm {
                Some(q) => q,
                None => {
                    let q = self.tmp.norm_f64(eng, self.w_dev.slice(..))? + 1e-8;
                    q_norm = Some(q);
                    q
                }
            };
            eng.stream.memcpy_dtod(&self.w_dev, &mut self.r_dev)?;
            let (neg_one, one) = (-1.0f32, 1.0f32);
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_axpby)
                    .arg(&mut self.r_dev)
                    .arg(&neg_one)
                    .arg(&self.x_dev)
                    .arg(&one)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            let rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? / qn) as f32;
            history.push(rel);
            eng.stream.memcpy_dtod(&self.w_dev, &mut self.x_dev)?;
            if tol.map_or(false, |t_val| rel < t_val) {
                break;
            }
        }
        eng.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let qn = q_norm.unwrap_or(1.0);
        let final_rel = self.compute_rel_residual(eng, sc, qn)?;
        let rad_host = eng.stream.clone_dtoh(&self.x_dev)?;
        Ok(SolveResult { radiance: rad_host, sweeps, rel_residual: final_rel, elapsed_ms: ms, history_rel_res: history })
    }

    pub fn solve_bicgstab(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        max_sweeps: usize,
        tol: Option<f32>,
    ) -> Result<SolveResult, DriverError> {
        self.solve_bicgstab_ext(eng, sc, None, max_sweeps, tol, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_bicgstab_ext(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        one_shot_precond: Option<(&CudaUfnoWeights, &CudaUfnoCache, &mut CudaUfnoWorkspace)>,
        max_sweeps: usize,
        tol: Option<f32>,
        init_rad: Option<&[f32]>,
        q_norm_override: Option<f64>,
    ) -> Result<SolveResult, DriverError> {
        let n = self.n;
        let ni = n as i32;
        let blocks = div_ceil((n + 3) / 4, 256).min(1024);

        eng.sync()?;
        let t0 = Instant::now();
        let mut sweeps = 0usize;
        let qn: f64;

        if let Some(x0) = init_rad {
            let qn_pre = if let Some(qv) = q_norm_override {
                Some(qv)
            } else if tol.is_some() {
                eng.stream.memset_zeros(&mut self.tk_dev)?;
                self.tmp.sweep_step(eng, sc, self.tk_dev.slice(..), self.b_dev.slice_mut(..), 1.0, 0)?;
                sweeps += 1;
                Some(self.tmp.norm_f64(eng, self.b_dev.slice(..))? + 1e-8)
            } else {
                None
            };
            eng.stream.memcpy_htod(x0, &mut self.x_dev)?;
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
            sweeps += 1;
            qn = match qn_pre {
                Some(v) => v,
                None => self.tmp.norm_f64(eng, self.r_dev.slice(..))? + 1e-8,
            };
        } else {
            eng.stream.memset_zeros(&mut self.x_dev)?;
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.b_dev.slice_mut(..), 1.0, 0)?;
            sweeps += 1;
            qn = match q_norm_override {
                Some(v) => v,
                None => self.tmp.norm_f64(eng, self.b_dev.slice(..))? + 1e-8,
            };
            if max_sweeps <= 1 {
                eng.stream.memcpy_dtod(&self.b_dev, &mut self.x_dev)?;
                eng.sync()?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let final_rel = self.compute_rel_residual(eng, sc, qn)?;
                let rad_host = eng.stream.clone_dtoh(&self.x_dev)?;
                return Ok(SolveResult { radiance: rad_host, sweeps, rel_residual: final_rel, elapsed_ms: ms, history_rel_res: vec![1.0] });
            }
            if let Some((wts, cache, ufno_ws)) = one_shot_precond {
                ufno_ws.forward_view(eng, sc, cache, wts, self.b_dev.slice(..), self.x_dev.slice_mut(..), true)?;
                self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.r_dev.slice_mut(..), 1.0, 2)?;
                sweeps += 1;
            } else {
                eng.stream.memcpy_dtod(&self.b_dev, &mut self.x_dev)?;
                self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.w_dev.slice_mut(..), 0.0, 1)?;
                sweeps += 1;
                eng.stream.memcpy_dtod(&self.b_dev, &mut self.r_dev)?;
                let (one, neg_one) = (1.0f32, -1.0f32);
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_axpby)
                        .arg(&mut self.r_dev)
                        .arg(&neg_one)
                        .arg(&self.w_dev)
                        .arg(&one)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
            }
        }
        let (one, _neg_one) = (1.0f32, -1.0f32);
        eng.stream.memcpy_dtod(&self.r_dev, &mut self.rhat_dev)?;
        let mut rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? / qn) as f32;
        let mut hist = vec![rel];
        if tol.map_or(false, |t_val| rel < t_val) {
            eng.sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let final_rel = self.compute_rel_residual(eng, sc, qn)?;
            let rad_host = eng.stream.clone_dtoh(&self.x_dev)?;
            return Ok(SolveResult { radiance: rad_host, sweeps, rel_residual: final_rel, elapsed_ms: ms, history_rel_res: hist });
        }

        eng.stream.memset_zeros(&mut self.v_bicg_dev)?;
        eng.stream.memset_zeros(&mut self.p_dev)?;
        let mut rho_prev = 1.0f64;
        let mut alpha = 1.0f64;
        let mut omega = 1.0f64;
        let mut p_init = false;

        while sweeps + 1 <= max_sweeps {
            let rho = self.tmp.dot_f64(eng, &self.rhat_dev, &self.r_dev)?;
            if rho.abs() < 1e-30 {
                break;
            }
            if !p_init {
                eng.stream.memcpy_dtod(&self.r_dev, &mut self.p_dev)?;
                p_init = true;
            } else {
                let beta = ((rho / rho_prev) * (alpha / omega)) as f32;
                let minus_beta_omega = -(beta * (omega as f32));
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_axpby)
                        .arg(&mut self.p_dev)
                        .arg(&one)
                        .arg(&self.r_dev)
                        .arg(&beta)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    eng.stream
                        .launch_builder(&eng.fn_axpby)
                        .arg(&mut self.p_dev)
                        .arg(&minus_beta_omega)
                        .arg(&self.v_bicg_dev)
                        .arg(&one)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
            }

            self.tmp.sweep_step(eng, sc, self.p_dev.slice(..), self.v_bicg_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            let denom = self.tmp.dot_f64(eng, &self.rhat_dev, &self.v_bicg_dev)?;
            if denom.abs() < 1e-30 {
                break;
            }
            alpha = rho / denom;
            let al = alpha as f32;
            let neg_al = -al;
            eng.stream.memcpy_dtod(&self.r_dev, &mut self.s_dev)?;
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_axpby)
                    .arg(&mut self.s_dev)
                    .arg(&neg_al)
                    .arg(&self.v_bicg_dev)
                    .arg(&one)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            let rel_s = (self.tmp.norm_f64(eng, self.s_dev.slice(..))? / qn) as f32;
            if tol.map_or(false, |t_val| rel_s < t_val) || sweeps + 1 > max_sweeps {
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_axpby)
                        .arg(&mut self.x_dev)
                        .arg(&al)
                        .arg(&self.p_dev)
                        .arg(&one)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                hist.push(rel_s);
                break;
            }

            self.tmp.sweep_step(eng, sc, self.s_dev.slice(..), self.tk_dev.slice_mut(..), 0.0, 1)?;
            sweeps += 1;
            let tt = self.tmp.dot_f64(eng, &self.tk_dev, &self.tk_dev)?;
            if tt < 1e-30 {
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_axpby)
                        .arg(&mut self.x_dev)
                        .arg(&al)
                        .arg(&self.p_dev)
                        .arg(&one)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                break;
            }
            omega = self.tmp.dot_f64(eng, &self.tk_dev, &self.s_dev)? / tt;
            let om = omega as f32;
            let neg_om = -om;
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_axpby)
                    .arg(&mut self.x_dev)
                    .arg(&al)
                    .arg(&self.p_dev)
                    .arg(&one)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                eng.stream
                    .launch_builder(&eng.fn_axpby)
                    .arg(&mut self.x_dev)
                    .arg(&om)
                    .arg(&self.s_dev)
                    .arg(&one)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                eng.stream.memcpy_dtod(&self.s_dev, &mut self.r_dev)?;
                eng.stream
                    .launch_builder(&eng.fn_axpby)
                    .arg(&mut self.r_dev)
                    .arg(&neg_om)
                    .arg(&self.tk_dev)
                    .arg(&one)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? / qn) as f32;
            hist.push(rel);
            if tol.map_or(false, |t_val| rel < t_val) || omega.abs() < 1e-30 {
                break;
            }
            rho_prev = rho;
        }
        eng.sync()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let final_rel = self.compute_rel_residual(eng, sc, qn)?;
        let mut rad_host = eng.stream.clone_dtoh(&self.x_dev)?;
        for v in &mut rad_host {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        Ok(SolveResult { radiance: rad_host, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: hist })
    }

    pub fn solve_anderson(
        &mut self,
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        history_m: usize,
        max_sweeps: usize,
        tol: Option<f32>,
    ) -> Result<SolveResult, DriverError> {
        let n = self.n;
        let ni = n as i32;
        let m_cap = history_m.min(self.restart);
        let blocks = div_ceil((n + 3) / 4, 256).min(1024);

        eng.sync()?;
        let t0 = Instant::now();
        eng.stream.memset_zeros(&mut self.x_dev)?;
        let mut q_norm: Option<f64> = None;
        let mut history_res = Vec::new();
        let mut sweeps = 0usize;
        let mut x_hist: Vec<CudaSlice<f32>> = Vec::with_capacity(m_cap);
        let mut f_hist: Vec<CudaSlice<f32>> = Vec::with_capacity(m_cap);

        for _ in 0..max_sweeps {
            self.tmp.sweep_step(eng, sc, self.x_dev.slice(..), self.w_dev.slice_mut(..), 1.0, 0)?;
            sweeps += 1;
            let qn = match q_norm {
                Some(q) => q,
                None => {
                    let q = self.tmp.norm_f64(eng, self.w_dev.slice(..))? + 1e-8;
                    q_norm = Some(q);
                    q
                }
            };
            eng.stream.memcpy_dtod(&self.w_dev, &mut self.r_dev)?;
            let (neg_one, one) = (-1.0f32, 1.0f32);
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_axpby)
                    .arg(&mut self.r_dev)
                    .arg(&neg_one)
                    .arg(&self.x_dev)
                    .arg(&one)
                    .arg(&ni)
                    .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            let rel = (self.tmp.norm_f64(eng, self.r_dev.slice(..))? / qn) as f32;
            history_res.push(rel);
            if tol.map_or(false, |t_val| rel < t_val) {
                eng.stream.memcpy_dtod(&self.w_dev, &mut self.x_dev)?;
                break;
            }
            x_hist.push(clone_dtod(&eng.stream, &self.x_dev)?);
            f_hist.push(clone_dtod(&eng.stream, &self.r_dev)?);
            if x_hist.len() > m_cap {
                x_hist.remove(0);
                f_hist.remove(0);
            }
            let k_len = x_hist.len();
            if k_len == 1 {
                eng.stream.memcpy_dtod(&self.w_dev, &mut self.x_dev)?;
            } else {
                let m_c = k_len - 1;
                for i in 0..m_c {
                    eng.stream.memcpy_dtod(&f_hist[i + 1], &mut self.v_flat.slice_mut(i * n..(i + 1) * n))?;
                    let mut v_i = self.v_flat.slice_mut(i * n..(i + 1) * n);
                    unsafe {
                        eng.stream
                            .launch_builder(&eng.fn_axpby)
                            .arg(&mut v_i)
                            .arg(&neg_one)
                            .arg(&f_hist[i])
                            .arg(&one)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    }
                    eng.stream.memcpy_dtod(&x_hist[i + 1], &mut self.z_flat.slice_mut(i * n..(i + 1) * n))?;
                    let mut z_i = self.z_flat.slice_mut(i * n..(i + 1) * n);
                    unsafe {
                        eng.stream
                            .launch_builder(&eng.fn_axpby)
                            .arg(&mut z_i)
                            .arg(&neg_one)
                            .arg(&x_hist[i])
                            .arg(&one)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                        eng.stream
                            .launch_builder(&eng.fn_axpby)
                            .arg(&mut z_i)
                            .arg(&one)
                            .arg(&self.v_flat.slice(i * n..(i + 1) * n))
                            .arg(&one)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    }
                }
                let mc_i = m_c as i32;
                let mc_chunks = div_ceil(m_c, 8);
                let and_slot = self.restart as i32;
                eng.stream.memset_zeros(&mut self.tmp.h_dev)?;
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_multi_dot)
                        .arg(&self.v_flat)
                        .arg(&f_hist[k_len - 1])
                        .arg(&mut self.tmp.h_dev)
                        .arg(&mc_i)
                        .arg(&and_slot)
                        .arg(&ni)
                        .launch(LaunchConfig { grid_dim: (blocks, mc_chunks, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                let rhs_host = eng.stream.clone_dtoh(&self.tmp.h_dev)?;
                let mut gram = vec![vec![0.0f64; m_c]; m_c];
                for j in 0..m_c {
                    eng.stream.memset_zeros(&mut self.tmp.h_dev)?;
                    unsafe {
                        eng.stream
                            .launch_builder(&eng.fn_multi_dot)
                            .arg(&self.v_flat)
                            .arg(&self.v_flat.slice(j * n..(j + 1) * n))
                            .arg(&mut self.tmp.h_dev)
                            .arg(&mc_i)
                            .arg(&and_slot)
                            .arg(&ni)
                            .launch(LaunchConfig { grid_dim: (blocks, mc_chunks, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    }
                    let col = eng.stream.clone_dtoh(&self.tmp.h_dev)?;
                    for i in 0..m_c {
                        gram[i][j] = col[i] + if i == j { 1e-6 } else { 0.0 };
                    }
                }
                let gamma = solve_linear_f64(gram, rhs_host[..m_c].to_vec());
                let neg_gamma: Vec<f32> = gamma.iter().map(|&g| -(g as f32)).collect();
                eng.stream.memcpy_dtod(&self.w_dev, &mut self.x_dev)?;
                eng.stream.memcpy_htod(&neg_gamma, &mut self.y_dev.slice_mut(0..m_c))?;
                let one_i = 1i32;
                unsafe {
                    eng.stream
                        .launch_builder(&eng.fn_linear_comb_add)
                        .arg(&self.z_flat)
                        .arg(&self.y_dev)
                        .arg(&mut self.x_dev)
                        .arg(&mc_i)
                        .arg(&ni)
                        .arg(&one_i)
                        .launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
            }
        }
        eng.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let qn = q_norm.unwrap_or(1.0);
        let final_rel = self.compute_rel_residual(eng, sc, qn)?;
        let rad_host = eng.stream.clone_dtoh(&self.x_dev)?;
        Ok(SolveResult { radiance: rad_host, sweeps, rel_residual: final_rel, elapsed_ms: ms, history_rel_res: history_res })
    }
}

pub struct CudaInverseResult {
    pub powers: Vec<f32>,
    pub radiance: Vec<f32>,
    pub loss_history: Vec<f32>,
    pub elapsed_ms: f64,
}

pub struct CudaInverseWorkspace {
    num_lamps: usize,
    base_wall: CudaSlice<f32>,
    base_vol: CudaSlice<f32>,
    lamp_masks: CudaSlice<f32>,
    powers_dev: CudaSlice<f32>,
    target_phi: CudaSlice<f32>,
    target_mask: CudaSlice<f32>,
    denom: f32,

    g_rad_cur: CudaSlice<f32>,
    g_rad_next: CudaSlice<f32>,
    g_wall: CudaSlice<f32>,
    g_vol: CudaSlice<f32>,
    grad_emit: CudaSlice<f32>,
    loss_dev: CudaSlice<f64>,
    grad_p_dev: CudaSlice<f64>,
}

impl CudaInverseWorkspace {
    pub fn new(
        eng: &CudaEngine,
        sc: &CudaSceneCache,
        lamp_masks: &[f32],
        num_lamps: usize,
        target_phi: &[f32],
        target_mask: &[f32],
    ) -> Result<Self, DriverError> {
        let hw = sc.height * sc.width;
        let chw = sc.channels * hw;
        let n = sc.num_dirs * chw;
        let mask_sum = target_mask.iter().sum::<f32>().max(1.0);
        let denom = mask_sum * (sc.channels as f32);
        let s = &eng.stream;
        Ok(Self {
            num_lamps,
            base_wall: clone_dtod(s, &sc.wall_emit)?,
            base_vol: clone_dtod(s, &sc.vol_emit)?,
            lamp_masks: s.clone_htod(lamp_masks)?,
            powers_dev: s.alloc_zeros::<f32>(num_lamps * sc.channels)?,
            target_phi: s.clone_htod(target_phi)?,
            target_mask: s.clone_htod(target_mask)?,
            denom,
            g_rad_cur: s.alloc_zeros::<f32>(n)?,
            g_rad_next: s.alloc_zeros::<f32>(n)?,
            g_wall: s.alloc_zeros::<f32>(chw)?,
            g_vol: s.alloc_zeros::<f32>(sc.d_src * chw)?,
            grad_emit: s.alloc_zeros::<f32>(chw)?,
            loss_dev: s.alloc_zeros::<f64>(1)?,
            grad_p_dev: s.alloc_zeros::<f64>(num_lamps * sc.channels)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_loss_and_grad(
        &mut self,
        eng: &CudaEngine,
        sc: &mut CudaSceneCache,
        kw: &mut CudaKrylovWorkspace,
        mut precond: Option<(&CudaUfnoWeights, &CudaUfnoCache, &mut CudaUfnoWorkspace)>,
        powers: &[f32],
        neumann_steps: usize,
        solve_tol: f32,
        warm_rad: Option<&[f32]>,
    ) -> Result<(f32, Vec<f32>, Vec<f32>), DriverError> {
        let hw = sc.height * sc.width;
        let (h, w, c, d, ds, m_l) = (
            sc.height as i32,
            sc.width as i32,
            sc.channels as i32,
            sc.num_dirs as i32,
            sc.d_src as i32,
            self.num_lamps as i32,
        );
        let hwi = hw as i32;

        eng.stream.memcpy_htod(powers, &mut self.powers_dev)?;
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_compose_lamps)
                .arg(&self.base_wall)
                .arg(&self.base_vol)
                .arg(&sc.solid)
                .arg(&self.lamp_masks)
                .arg(&self.powers_dev)
                .arg(&mut sc.wall_emit)
                .arg(&mut sc.vol_emit)
                .arg(&m_l)
                .arg(&c)
                .arg(&hwi)
                .launch(LaunchConfig { grid_dim: (div_ceil(hw, 256), c as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }

        let fwd = match precond.take() {
            Some(p) => kw.solve_fgmres_ext(eng, sc, Some(p), 60, Some(solve_tol), false, warm_rad, false, None, None)?,
            None => kw.solve_fgmres_ext(eng, sc, None, 60, Some(solve_tol), false, warm_rad, false, None, None)?,
        };

        eng.stream.memset_zeros(&mut self.loss_dev)?;
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_fluence_loss_seed)
                .arg(&kw.x_dev)
                .arg(&self.target_phi)
                .arg(&self.target_mask)
                .arg(&mut self.g_rad_cur)
                .arg(&mut self.loss_dev)
                .arg(&d)
                .arg(&c)
                .arg(&hwi)
                .arg(&self.denom)
                .launch(LaunchConfig { grid_dim: (div_ceil(hw, 256), c as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }

        eng.stream.memset_zeros(&mut self.grad_emit)?;
        let phase_ptr = &sc.phase_mat;
        let max_si = sc.max_steps as i32;
        for _ in 0..neumann_steps {
            eng.stream.memset_zeros(&mut self.g_wall)?;
            eng.stream.memset_zeros(&mut self.g_vol)?;
            unsafe {
                eng.stream
                    .launch_builder(&eng.fn_ray_bwd)
                    .arg(&self.g_rad_cur)
                    .arg(&sc.solid)
                    .arg(&sc.trans_cell)
                    .arg(&sc.beta_cell)
                    .arg(&sc.dirs)
                    .arg(&mut self.g_wall)
                    .arg(&mut self.g_vol)
                    .arg(&d)
                    .arg(&ds)
                    .arg(&c)
                    .arg(&h)
                    .arg(&w)
                    .arg(&sc.step_size)
                    .arg(&max_si)
                    .launch(LaunchConfig { grid_dim: (div_ceil(sc.width, 16), div_ceil(sc.height, 16), d as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

                eng.stream
                    .launch_builder(&eng.fn_adj_k_prop)
                    .arg(&sc.solid)
                    .arg(&sc.albedo)
                    .arg(&sc.sig_s_open)
                    .arg(&sc.exposed_dhw)
                    .arg(&sc.hn_inv_hw)
                    .arg(phase_ptr)
                    .arg(&self.g_wall)
                    .arg(&self.g_vol)
                    .arg(&mut self.grad_emit)
                    .arg(&mut self.g_rad_next)
                    .arg(&d)
                    .arg(&ds)
                    .arg(&c)
                    .arg(&h)
                    .arg(&w)
                    .launch(LaunchConfig { grid_dim: (div_ceil(sc.width, 16), div_ceil(sc.height, 16), (d * c) as u32), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            }
            std::mem::swap(&mut self.g_rad_cur, &mut self.g_rad_next);
        }

        eng.stream.memset_zeros(&mut self.grad_p_dev)?;
        unsafe {
            eng.stream
                .launch_builder(&eng.fn_accum_lamp_grad)
                .arg(&self.grad_emit)
                .arg(&self.lamp_masks)
                .arg(&mut self.grad_p_dev)
                .arg(&m_l)
                .arg(&c)
                .arg(&hwi)
                .launch(LaunchConfig { grid_dim: (div_ceil(hw, 256).min(256), (m_l * c) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }

        let loss_host = eng.stream.clone_dtoh(&self.loss_dev)?;
        let gp_host = eng.stream.clone_dtoh(&self.grad_p_dev)?;
        let grad_f32: Vec<f32> = gp_host.into_iter().map(|v| v as f32).collect();
        Ok(((loss_host[0] as f32) / self.denom, grad_f32, fwd.radiance))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn optimize_lamp_powers_cuda(
    eng: &CudaEngine,
    base_scene: &SceneFields,
    num_dirs: usize,
    lamp_masks: &[f32],
    num_lamps: usize,
    init_powers: &[f32],
    target_fluence: &[f32],
    target_mask: &[f32],
    steps: usize,
    lr: f32,
    neumann_steps: usize,
    mut precond: Option<(&CudaUfnoWeights, &mut CudaUfnoWorkspace)>,
) -> Result<CudaInverseResult, DriverError> {
    let t0 = Instant::now();
    let mut sc = CudaSceneCache::upload(eng, base_scene, num_dirs, 1.0, 0.0)?;
    let mut kw = CudaKrylovWorkspace::new(eng, num_dirs, base_scene.channels, base_scene.height, base_scene.width, 30)?;
    let ucache = match precond {
        Some((cw, _)) => Some(CudaUfnoCache::prepare(eng, &sc, cw)?),
        None => None,
    };
    let mut inv_ws = CudaInverseWorkspace::new(eng, &sc, lamp_masks, num_lamps, target_fluence, target_mask)?;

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
            eng, &mut sc, &mut kw, p_arg, &powers, neumann_steps, solve_tol, prev_rad.as_deref(),
        )?;
        loss_hist.push(loss);
        prev_rad = Some(rad);
        opt.step(&mut powers, grad_p);
    }

    let hw = sc.height * sc.width;
    let hwi = hw as i32;
    let c_i = sc.channels as i32;
    let m_i = num_lamps as i32;
    eng.stream.memcpy_htod(&powers, &mut inv_ws.powers_dev)?;
    unsafe {
        eng.stream
            .launch_builder(&eng.fn_compose_lamps)
            .arg(&inv_ws.base_wall)
            .arg(&inv_ws.base_vol)
            .arg(&sc.solid)
            .arg(&inv_ws.lamp_masks)
            .arg(&inv_ws.powers_dev)
            .arg(&mut sc.wall_emit)
            .arg(&mut sc.vol_emit)
            .arg(&m_i)
            .arg(&c_i)
            .arg(&hwi)
            .launch(LaunchConfig { grid_dim: (div_ceil(hw, 256), sc.channels as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
    }
    let p_final = match (&mut precond, &ucache) {
        (Some((cw, uws)), Some(uc)) => Some((*cw, uc, &mut **uws)),
        _ => None,
    };
    let final_sol = kw.solve_fgmres_ext(eng, &sc, p_final, 60, Some(1e-5), false, prev_rad.as_deref(), false, None, None)?;
    eng.sync()?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(CudaInverseResult {
        powers,
        radiance: final_sol.radiance,
        loss_history: loss_hist,
        elapsed_ms,
    })
}
