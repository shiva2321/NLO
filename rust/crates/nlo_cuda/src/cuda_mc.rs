//! Native CUDA Continuous 3D Monte Carlo Path Tracer + Online Self-Consistent Neural Radiance Cache.

use crate::{div_ceil, CudaEngine};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use nlo_core::mc_3d::{McCamera3D, McRenderResult, McScene3D};
use std::sync::Arc;
use std::time::Instant;

const MC_PT_3D_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mc_pt_3d.cubin"));
const NRC_3D_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nrc_3d.cubin"));

pub const QUERY_STRIDE: usize = 16;
pub const MAX_TRAIN_DEPTH: usize = 3;
pub const GRID_PARAMS: usize = 6 * 6 * 6 * 4 + 12 * 12 * 12 * 4 + 24 * 24 * 24 * 4; // 63072
pub const IN_DIM: usize = 48;
pub const H_DIM: usize = 32;
pub const OUT_DIM: usize = 3;
pub const OFF_W0: usize = 0;
pub const OFF_B0: usize = H_DIM * IN_DIM; // 1536
pub const OFF_W1: usize = OFF_B0 + H_DIM; // 1568
pub const OFF_B1: usize = OFF_W1 + H_DIM * H_DIM; // 2592
pub const OFF_W2: usize = OFF_B1 + H_DIM; // 2624
pub const OFF_B2: usize = OFF_W2 + H_DIM * H_DIM; // 3648
pub const OFF_W3: usize = OFF_B2 + H_DIM; // 3680
pub const OFF_B3: usize = OFF_W3 + OUT_DIM * H_DIM; // 3776
pub const MLP_PARAMS: usize = OFF_B3 + OUT_DIM; // 3779
pub const TOTAL_NRC_PARAMS: usize = GRID_PARAMS + MLP_PARAMS; // 66851

pub struct CudaMcNrcKernels {
    _mod_mc: Arc<CudaModule>,
    _mod_nrc: Arc<CudaModule>,
    fn_mc_pure: CudaFunction,
    fn_mc_short_trace: CudaFunction,
    fn_mc_collect_train: CudaFunction,
    fn_nrc_enc_fixed: CudaFunction,
    fn_nrc_lin_fwd_fixed: CudaFunction,
    fn_nrc_eval_splat_soa: CudaFunction,
    fn_nrc_backup: CudaFunction,
    fn_nrc_encode: CudaFunction,
    pub fn_nrc_lin_fwd: CudaFunction,
    pub fn_nrc_loss_bwd: CudaFunction,
    pub fn_nrc_lin_bwd_act: CudaFunction,
    pub fn_nrc_lin_bwd_w: CudaFunction,
    fn_nrc_grid_bwd: CudaFunction,
    pub fn_nrc_adamw_ema: CudaFunction,
}

impl CudaMcNrcKernels {
    pub fn new(eng: &CudaEngine) -> Result<Self, DriverError> {
        let mod_mc = eng.ctx.load_module(Ptx::from_binary(MC_PT_3D_CUBIN.to_vec()))?;
        let mod_nrc = eng.ctx.load_module(Ptx::from_binary(NRC_3D_CUBIN.to_vec()))?;
        Ok(Self {
            fn_mc_pure: mod_mc.load_function("mc_pure_render_kernel")?,
            fn_mc_short_trace: mod_mc.load_function("mc_nrc_short_trace_kernel")?,
            fn_mc_collect_train: mod_mc.load_function("mc_collect_train_paths_kernel")?,
            fn_nrc_enc_fixed: mod_nrc.load_function("nrc_encode_fixed_kernel")?,
            fn_nrc_lin_fwd_fixed: mod_nrc.load_function("nrc_linear_fwd_fixed_kernel")?,
            fn_nrc_eval_splat_soa: mod_nrc.load_function("nrc_eval_and_splat_soa_kernel")?,
            fn_nrc_backup: mod_nrc.load_function("nrc_backup_targets_kernel")?,
            fn_nrc_encode: mod_nrc.load_function("nrc_encode_batch_kernel")?,
            fn_nrc_lin_fwd: mod_nrc.load_function("nrc_linear_fwd_kernel")?,
            fn_nrc_loss_bwd: mod_nrc.load_function("nrc_rel_l2_loss_bwd_kernel")?,
            fn_nrc_lin_bwd_act: mod_nrc.load_function("nrc_linear_bwd_act_kernel")?,
            fn_nrc_lin_bwd_w: mod_nrc.load_function("nrc_linear_bwd_w_kernel")?,
            fn_nrc_grid_bwd: mod_nrc.load_function("nrc_grid_bwd_kernel")?,
            fn_nrc_adamw_ema: mod_nrc.load_function("nrc_adamw_ema_step_kernel")?,
            _mod_mc: mod_mc,
            _mod_nrc: mod_nrc,
        })
    }
}

pub struct CudaMcScene {
    pub walls: CudaSlice<f32>,
    pub boxes: CudaSlice<f32>,
    pub num_boxes: i32,
    pub spheres: CudaSlice<f32>,
    pub num_spheres: i32,
    pub lights: CudaSlice<f32>,
    pub num_lights: i32,
    pub med: CudaSlice<f32>,
}

fn push_mat(buf: &mut Vec<f32>, m: &nlo_core::mc_3d::McMaterial) {
    buf.extend_from_slice(&m.albedo);
    buf.extend_from_slice(&m.spec_albedo);
    buf.push(m.roughness);
    buf.push(m.spec_frac);
    buf.extend_from_slice(&m.emission);
}

impl CudaMcScene {
    pub fn upload(eng: &CudaEngine, sc: &McScene3D) -> Result<Self, DriverError> {
        let mut w_flat = Vec::with_capacity(6 * 11);
        for w in &sc.walls {
            push_mat(&mut w_flat, w);
        }
        let mut b_flat = Vec::with_capacity(sc.boxes.len().max(1) * 19);
        for b in &sc.boxes {
            b_flat.extend_from_slice(&b.center);
            b_flat.extend_from_slice(&b.half);
            b_flat.push(b.cos_yaw);
            b_flat.push(b.sin_yaw);
            push_mat(&mut b_flat, &b.mat);
        }
        if b_flat.is_empty() {
            b_flat.resize(19, 0.0);
        }
        let mut s_flat = Vec::with_capacity(sc.spheres.len().max(1) * 15);
        for sp in &sc.spheres {
            s_flat.extend_from_slice(&sp.center);
            s_flat.push(sp.radius);
            push_mat(&mut s_flat, &sp.mat);
        }
        if s_flat.is_empty() {
            s_flat.resize(15, 0.0);
        }
        let mut l_flat = Vec::with_capacity(sc.lights.len().max(1) * 16);
        for lt in &sc.lights {
            l_flat.extend_from_slice(&lt.corner);
            l_flat.extend_from_slice(&lt.u);
            l_flat.extend_from_slice(&lt.v);
            l_flat.extend_from_slice(&lt.normal);
            l_flat.push(lt.area);
            l_flat.extend_from_slice(&lt.emission);
        }
        if l_flat.is_empty() {
            l_flat.resize(16, 0.0);
        }
        let m = &sc.medium;
        let med_flat = vec![
            if m.enabled { 1.0 } else { 0.0 },
            m.min_pt[0],
            m.min_pt[1],
            m.min_pt[2],
            m.max_pt[0],
            m.max_pt[1],
            m.max_pt[2],
            m.sigma_s[0],
            m.sigma_s[1],
            m.sigma_s[2],
            m.sigma_t,
            m.phase_g,
        ];
        Ok(Self {
            walls: eng.stream.clone_htod(&w_flat)?,
            boxes: eng.stream.clone_htod(&b_flat)?,
            num_boxes: sc.boxes.len() as i32,
            spheres: eng.stream.clone_htod(&s_flat)?,
            num_spheres: sc.spheres.len() as i32,
            lights: eng.stream.clone_htod(&l_flat)?,
            num_lights: sc.lights.len() as i32,
            med: eng.stream.clone_htod(&med_flat)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_raw(
        eng: &CudaEngine,
        walls: &[f32],
        boxes: &[f32],
        num_boxes: usize,
        spheres: &[f32],
        num_spheres: usize,
        lights: &[f32],
        num_lights: usize,
        med: &[f32],
    ) -> Result<Self, DriverError> {
        let b_sl = if boxes.is_empty() { &[0.0f32; 19][..] } else { boxes };
        let s_sl = if spheres.is_empty() { &[0.0f32; 15][..] } else { spheres };
        let l_sl = if lights.is_empty() { &[0.0f32; 16][..] } else { lights };
        Ok(Self {
            walls: eng.stream.clone_htod(walls)?,
            boxes: eng.stream.clone_htod(b_sl)?,
            num_boxes: num_boxes as i32,
            spheres: eng.stream.clone_htod(s_sl)?,
            num_spheres: num_spheres as i32,
            lights: eng.stream.clone_htod(l_sl)?,
            num_lights: num_lights as i32,
            med: eng.stream.clone_htod(med)?,
        })
    }
}

struct HostRng(u64);

impl HostRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15))
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 18) ^ self.0) >> 27) as u32
    }

    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        lo + (hi - lo) * u
    }
}

pub struct CudaNrcWorkspace {
    pub step: usize,
    max_rays: usize,
    max_pix: usize,

    pub params: CudaSlice<f32>,
    pub params_ema: CudaSlice<f32>,
    grads: CudaSlice<f32>,
    m_buf: CudaSlice<f32>,
    v_buf: CudaSlice<f32>,

    step_geom: CudaSlice<f32>,
    step_direct_w: CudaSlice<f32>,
    tail_geom: CudaSlice<f32>,
    train_geom: CudaSlice<f32>,
    train_target: CudaSlice<f32>,
    train_count: CudaSlice<i32>,

    act0: CudaSlice<f32>,
    act1: CudaSlice<f32>,
    act2: CudaSlice<f32>,
    act3: CudaSlice<f32>,
    raw3: CudaSlice<f32>,
    d_raw3: CudaSlice<f32>,
    d_act3: CudaSlice<f32>,
    d_act2: CudaSlice<f32>,
    d_act1: CudaSlice<f32>,
    d_act0: CudaSlice<f32>,

    q_geom: CudaSlice<f32>,
    q_thru: CudaSlice<f32>,
    eval_buf_a: CudaSlice<f32>,
    eval_buf_b: CudaSlice<f32>,
    eval_raw3: CudaSlice<f32>,
    hdr_dev: CudaSlice<f32>,
}

impl CudaNrcWorkspace {
    pub fn new(eng: &CudaEngine, max_train_rays: usize, max_width: usize, max_height: usize, seed: u64) -> Result<Self, DriverError> {
        let max_rows = max_train_rays * MAX_TRAIN_DEPTH;
        let max_pix = max_width * max_height;
        let eval_chunk = 32768usize.max(max_train_rays);
        let s = &eng.stream;
        let mut ws = Self {
            step: 0,
            max_rays: max_train_rays,
            max_pix,
            params: s.alloc_zeros::<f32>(TOTAL_NRC_PARAMS)?,
            params_ema: s.alloc_zeros::<f32>(TOTAL_NRC_PARAMS)?,
            grads: s.alloc_zeros::<f32>(TOTAL_NRC_PARAMS)?,
            m_buf: s.alloc_zeros::<f32>(TOTAL_NRC_PARAMS)?,
            v_buf: s.alloc_zeros::<f32>(TOTAL_NRC_PARAMS)?,
            step_geom: s.alloc_zeros::<f32>(max_rows * QUERY_STRIDE)?,
            step_direct_w: s.alloc_zeros::<f32>(max_rows * 6)?,
            tail_geom: s.alloc_zeros::<f32>(max_train_rays * QUERY_STRIDE)?,
            train_geom: s.alloc_zeros::<f32>(max_rows * QUERY_STRIDE)?,
            train_target: s.alloc_zeros::<f32>(max_rows * 3)?,
            train_count: s.alloc_zeros::<i32>(1)?,
            act0: s.alloc_zeros::<f32>(max_rows * IN_DIM)?,
            act1: s.alloc_zeros::<f32>(max_rows * H_DIM)?,
            act2: s.alloc_zeros::<f32>(max_rows * H_DIM)?,
            act3: s.alloc_zeros::<f32>(max_rows * H_DIM)?,
            raw3: s.alloc_zeros::<f32>(max_rows * OUT_DIM)?,
            d_raw3: s.alloc_zeros::<f32>(max_rows * OUT_DIM)?,
            d_act3: s.alloc_zeros::<f32>(max_rows * H_DIM)?,
            d_act2: s.alloc_zeros::<f32>(max_rows * H_DIM)?,
            d_act1: s.alloc_zeros::<f32>(max_rows * H_DIM)?,
            d_act0: s.alloc_zeros::<f32>(max_rows * IN_DIM)?,
            q_geom: s.alloc_zeros::<f32>(max_pix * QUERY_STRIDE)?,
            q_thru: s.alloc_zeros::<f32>(max_pix * 3)?,
            eval_buf_a: s.alloc_zeros::<f32>(eval_chunk * H_DIM.max(IN_DIM))?,
            eval_buf_b: s.alloc_zeros::<f32>(eval_chunk * H_DIM.max(IN_DIM))?,
            eval_raw3: s.alloc_zeros::<f32>(eval_chunk * OUT_DIM)?,
            hdr_dev: s.alloc_zeros::<f32>(max_pix * 3)?,
        };
        ws.reset(eng, seed, -2.0)?;
        Ok(ws)
    }

    pub fn reset(&mut self, eng: &CudaEngine, seed: u64, out_bias: f32) -> Result<(), DriverError> {
        let mut rng = HostRng::new(seed);
        let mut init = vec![0.0f32; TOTAL_NRC_PARAMS];
        for i in 0..GRID_PARAMS {
            init[i] = rng.uniform(-1e-3, 1e-3);
        }
        let mlp = &mut init[GRID_PARAMS..];
        let s0 = (6.0f32 / (IN_DIM + H_DIM) as f32).sqrt();
        for v in &mut mlp[OFF_W0..OFF_B0] {
            *v = rng.uniform(-s0, s0);
        }
        let s1 = (6.0f32 / (H_DIM + H_DIM) as f32).sqrt();
        for v in &mut mlp[OFF_W1..OFF_B1] {
            *v = rng.uniform(-s1, s1);
        }
        for v in &mut mlp[OFF_W2..OFF_B2] {
            *v = rng.uniform(-s1, s1);
        }
        let s3 = (6.0f32 / (H_DIM + OUT_DIM) as f32).sqrt() * 0.25;
        for v in &mut mlp[OFF_W3..OFF_B3] {
            *v = rng.uniform(-s3, s3);
        }
        for v in &mut mlp[OFF_B3..MLP_PARAMS] {
            *v = out_bias;
        }
        eng.stream.memcpy_htod(&init, &mut self.params)?;
        eng.stream.memcpy_htod(&init, &mut self.params_ema)?;
        eng.stream.memset_zeros(&mut self.grads)?;
        eng.stream.memset_zeros(&mut self.m_buf)?;
        eng.stream.memset_zeros(&mut self.v_buf)?;
        self.step = 0;
        Ok(())
    }

    fn launch_ema_eval(
        eng: &CudaEngine,
        k_mc: &CudaMcNrcKernels,
        params_ema: &CudaSlice<f32>,
        geom_view: cudarc::driver::CudaView<'_, f32>,
        n: usize,
        blind_zero: i32,
        buf_a: &mut CudaSlice<f32>,
        buf_b: &mut CudaSlice<f32>,
        raw3: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let n_i = n as i32;
        let in_i = IN_DIM as i32;
        let h_i = H_DIM as i32;
        let o_i = OUT_DIM as i32;
        let one_i = 1i32;
        let zero_i = 0i32;
        let y_tiles = div_ceil(n, 16);

        let mlp_e = params_ema.slice(GRID_PARAMS..TOTAL_NRC_PARAMS);
        let w0 = mlp_e.slice(OFF_W0..OFF_B0);
        let b0 = mlp_e.slice(OFF_B0..OFF_W1);
        let w1 = mlp_e.slice(OFF_W1..OFF_B1);
        let b1 = mlp_e.slice(OFF_B1..OFF_W2);
        let w2 = mlp_e.slice(OFF_W2..OFF_B2);
        let b2 = mlp_e.slice(OFF_B2..OFF_W3);
        let w3 = mlp_e.slice(OFF_W3..OFF_B3);
        let b3 = mlp_e.slice(OFF_B3..MLP_PARAMS);

        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_nrc_enc_fixed)
                .arg(&geom_view).arg(params_ema).arg(&mut *buf_a).arg(&n_i).arg(&blind_zero)
                .launch(LaunchConfig { grid_dim: (div_ceil(n, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd_fixed)
                .arg(&*buf_a).arg(&w0).arg(&b0).arg(&mut *buf_b)
                .arg(&n_i).arg(&in_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd_fixed)
                .arg(&*buf_b).arg(&w1).arg(&b1).arg(&mut *buf_a)
                .arg(&n_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd_fixed)
                .arg(&*buf_a).arg(&w2).arg(&b2).arg(&mut *buf_b)
                .arg(&n_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd_fixed)
                .arg(&*buf_b).arg(&w3).arg(&b3).arg(raw3)
                .arg(&n_i).arg(&h_i).arg(&o_i).arg(&zero_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(OUT_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_online(
        &mut self,
        eng: &CudaEngine,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaMcScene,
        cam: &McCamera3D,
        aspect: f32,
        num_train_rays: usize,
        lr: f32,
        wd: f32,
        ema_max: f32,
        seed: u64,
        blind_zero: bool,
        use_tail_bootstrap: bool,
        cache_indirect: bool,
    ) -> Result<(), DriverError> {
        let nr = num_train_rays.min(self.max_rays);
        let nr_i = nr as i32;
        let max_rows_i = (nr * MAX_TRAIN_DEPTH) as i32;
        let (fwd, rgt, up) = cam.basis(aspect);
        let bz_i = if blind_zero { 1i32 } else { 0i32 };
        let tail_i = if use_tail_bootstrap { 1i32 } else { 0i32 };
        let ind_i = if cache_indirect { 1i32 } else { 0i32 };

        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_mc_collect_train)
                .arg(&sc.walls)
                .arg(&sc.boxes)
                .arg(&sc.num_boxes)
                .arg(&sc.spheres)
                .arg(&sc.num_spheres)
                .arg(&sc.lights)
                .arg(&sc.num_lights)
                .arg(&sc.med)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&fwd[0]).arg(&fwd[1]).arg(&fwd[2])
                .arg(&rgt[0]).arg(&rgt[1]).arg(&rgt[2])
                .arg(&up[0]).arg(&up[1]).arg(&up[2])
                .arg(&mut self.step_geom)
                .arg(&mut self.step_direct_w)
                .arg(&mut self.tail_geom)
                .arg(&nr_i)
                .arg(&ind_i)
                .arg(&seed)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(nr, 128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        if use_tail_bootstrap {
            Self::launch_ema_eval(
                eng,
                k_mc,
                &self.params_ema,
                self.tail_geom.slice(0..nr * QUERY_STRIDE),
                nr,
                bz_i,
                &mut self.eval_buf_a,
                &mut self.eval_buf_b,
                &mut self.eval_raw3,
            )?;
        }

        unsafe {
            eng.stream.memset_zeros(&mut self.train_count)?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_backup)
                .arg(&self.step_geom)
                .arg(&self.step_direct_w)
                .arg(&self.tail_geom)
                .arg(&self.eval_raw3)
                .arg(&mut self.train_geom)
                .arg(&mut self.train_target)
                .arg(&mut self.train_count)
                .arg(&nr_i)
                .arg(&max_rows_i)
                .arg(&tail_i)
                .arg(&bz_i)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(nr, 128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;

            let rows_upper = max_rows_i as usize;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_encode)
                .arg(&self.train_geom)
                .arg(&self.params)
                .arg(&mut self.act0)
                .arg(&self.train_count)
                .arg(&max_rows_i)
                .arg(&bz_i)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(rows_upper, 128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        let in_i = IN_DIM as i32;
        let h_i = H_DIM as i32;
        let o_i = OUT_DIM as i32;
        let one_i = 1i32;
        let zero_i = 0i32;
        let rows_upper = max_rows_i as usize;
        let y_tiles = div_ceil(rows_upper, 16);

        let mlp_p = self.params.slice(GRID_PARAMS..TOTAL_NRC_PARAMS);
        let w0 = mlp_p.slice(OFF_W0..OFF_B0);
        let b0 = mlp_p.slice(OFF_B0..OFF_W1);
        let w1 = mlp_p.slice(OFF_W1..OFF_B1);
        let b1 = mlp_p.slice(OFF_B1..OFF_W2);
        let w2 = mlp_p.slice(OFF_W2..OFF_B2);
        let b2 = mlp_p.slice(OFF_B2..OFF_W3);
        let w3 = mlp_p.slice(OFF_W3..OFF_B3);
        let b3 = mlp_p.slice(OFF_B3..MLP_PARAMS);

        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act0).arg(&w0).arg(&b0).arg(&mut self.act1)
                .arg(&self.train_count).arg(&max_rows_i).arg(&in_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act1).arg(&w1).arg(&b1).arg(&mut self.act2)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act2).arg(&w2).arg(&b2).arg(&mut self.act3)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act3).arg(&w3).arg(&b3).arg(&mut self.raw3)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&o_i).arg(&zero_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(OUT_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&k_mc.fn_nrc_loss_bwd)
                .arg(&self.raw3).arg(&self.train_geom).arg(&self.train_target).arg(&mut self.d_raw3)
                .arg(&self.train_count).arg(&max_rows_i).arg(&bz_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(rows_upper, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }

        let splits = 8u32;
        let (mut g_grid, mut g_mlp) = self.grads.split_at_mut(GRID_PARAMS);
        let (mut gw0, mut rest1) = g_mlp.split_at_mut(OFF_B0);
        let (mut gb0, mut rest2) = rest1.split_at_mut(H_DIM);
        let (mut gw1, mut rest3) = rest2.split_at_mut(H_DIM * H_DIM);
        let (mut gb1, mut rest4) = rest3.split_at_mut(H_DIM);
        let (mut gw2, mut rest5) = rest4.split_at_mut(H_DIM * H_DIM);
        let (mut gb2, mut rest6) = rest5.split_at_mut(H_DIM);
        let (mut gw3, mut gb3) = rest6.split_at_mut(OUT_DIM * H_DIM);

        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_raw3).arg(&self.act3).arg(&mut gw3).arg(&mut gb3)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&o_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(OUT_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_raw3).arg(&w3).arg(&self.act3).arg(&mut self.d_act3)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&o_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_act3).arg(&self.act2).arg(&mut gw2).arg(&mut gb2)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_act3).arg(&w2).arg(&self.act2).arg(&mut self.d_act2)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_act2).arg(&self.act1).arg(&mut gw1).arg(&mut gb1)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_act2).arg(&w1).arg(&self.act1).arg(&mut self.d_act1)
                .arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_act1).arg(&self.act0).arg(&mut gw0).arg(&mut gb0)
                .arg(&self.train_count).arg(&max_rows_i).arg(&in_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(IN_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream
                .launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_act1).arg(&w0).arg(&self.act0).arg(&mut self.d_act0)
                .arg(&self.train_count).arg(&max_rows_i).arg(&in_i).arg(&h_i).arg(&zero_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(IN_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;

            eng.stream
                .launch_builder(&k_mc.fn_nrc_grid_bwd)
                .arg(&self.train_geom).arg(&self.d_act0).arg(&mut g_grid)
                .arg(&self.train_count).arg(&max_rows_i).arg(&bz_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(rows_upper, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }

        let t_step = (self.step + 1) as f32;
        let b1 = 0.9f32;
        let b2 = 0.99f32;
        let bc1_inv = 1.0f32 / (1.0 - b1.powf(t_step)).max(1e-6);
        let bc2_inv = 1.0f32 / (1.0 - b2.powf(t_step)).max(1e-6);
        let ema_eff = ema_max.min((self.step as f32) / (self.step as f32 + 2.0));
        let tot_i = TOTAL_NRC_PARAMS as i32;
        let gr_i = GRID_PARAMS as i32;

        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_nrc_adamw_ema)
                .arg(&mut self.params)
                .arg(&mut self.params_ema)
                .arg(&mut self.grads)
                .arg(&mut self.m_buf)
                .arg(&mut self.v_buf)
                .arg(&tot_i)
                .arg(&gr_i)
                .arg(&lr)
                .arg(&wd)
                .arg(&b1)
                .arg(&b2)
                .arg(&bc1_inv)
                .arg(&bc2_inv)
                .arg(&ema_eff)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(TOTAL_NRC_PARAMS, 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.step += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_online_n(
        &mut self,
        eng: &CudaEngine,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaMcScene,
        cam: &McCamera3D,
        aspect: f32,
        n_steps: usize,
        num_train_rays: usize,
        lr_start: f32,
        lr_end: f32,
        wd: f32,
        ema_max: f32,
        seed_base: u64,
        blind_zero: bool,
        use_tail_bootstrap: bool,
        cache_indirect: bool,
    ) -> Result<f64, DriverError> {
        eng.sync()?;
        let t0 = Instant::now();
        let n_den = (n_steps.saturating_sub(1)).max(1) as f32;
        for k in 0..n_steps {
            let frac = (k as f32) / n_den;
            let lr_k = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + (std::f32::consts::PI * frac).cos());
            self.step_online(
                eng,
                k_mc,
                sc,
                cam,
                aspect,
                num_train_rays,
                lr_k,
                wd,
                ema_max,
                seed_base + (k as u64) * 131071,
                blind_zero,
                use_tail_bootstrap,
                cache_indirect,
            )?;
        }
        eng.sync()?;
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn debug_last_train_stats(&self, eng: &CudaEngine) -> Result<(usize, f64, f64, f64), DriverError> {
        let n_rows = eng.stream.clone_dtoh(&self.train_count)?[0] as usize;
        let n_v = n_rows.min(self.max_rays * MAX_TRAIN_DEPTH).max(1);
        let r3 = eng.stream.clone_dtoh(&self.raw3.slice(0..n_v * 3))?;
        let tg = eng.stream.clone_dtoh(&self.train_target.slice(0..n_v * 3))?;
        let gm = eng.stream.clone_dtoh(&self.train_geom.slice(0..n_v * QUERY_STRIDE))?;
        let mut s_t = 0.0f64;
        let mut s_p = 0.0f64;
        let mut s_mse = 0.0f64;
        let mut max_p = 0.0f32;
        let mut max_t = 0.0f32;
        for i in 0..n_v {
            for c in 0..3 {
                let z = r3[i * 3 + c];
                let sp = if z > 16.0 { z } else if z < -16.0 { z.exp() } else { z.exp().ln_1p() };
                let p = sp * gm[i * QUERY_STRIDE + 9 + c];
                let t = tg[i * 3 + c];
                if p > max_p { max_p = p; }
                if t > max_t { max_t = t; }
                s_p += p as f64;
                s_t += t as f64;
                s_mse += ((p - t) as f64).powi(2);
            }
        }
        let d = (n_v * 3) as f64;
        let _ = (max_p, max_t);
        Ok((n_rows, s_t / d, s_p / d, s_mse / d))
    }

    pub fn debug_max_tp(&self, eng: &CudaEngine) -> Result<(f32, f32), DriverError> {
        let n_rows = eng.stream.clone_dtoh(&self.train_count)?[0] as usize;
        let n_v = n_rows.min(self.max_rays * MAX_TRAIN_DEPTH).max(1);
        let r3 = eng.stream.clone_dtoh(&self.raw3.slice(0..n_v * 3))?;
        let tg = eng.stream.clone_dtoh(&self.train_target.slice(0..n_v * 3))?;
        let gm = eng.stream.clone_dtoh(&self.train_geom.slice(0..n_v * QUERY_STRIDE))?;
        let (mut mp, mut mt) = (0.0f32, 0.0f32);
        for i in 0..n_v {
            for c in 0..3 {
                let z = r3[i * 3 + c];
                let sp = if z > 16.0 { z } else if z < -16.0 { z.exp() } else { z.exp().ln_1p() };
                let p = sp * gm[i * QUERY_STRIDE + 9 + c];
                let t = tg[i * 3 + c];
                if p > mp { mp = p; }
                if t > mt { mt = t; }
            }
        }
        Ok((mt, mp))
    }

    /// Debug/verification helper: run one forward+backward+AdamW+EMA step on caller-supplied `(geom[N,16], target[N,3])`.
    pub fn step_supervised_batch(
        &mut self,
        eng: &CudaEngine,
        k_mc: &CudaMcNrcKernels,
        geom_host: &[f32],
        target_host: &[f32],
        lr: f32,
        ema_max: f32,
        blind_zero: bool,
    ) -> Result<Vec<f32>, DriverError> {
        let n = target_host.len() / 3;
        assert!(n <= self.max_rays * MAX_TRAIN_DEPTH);
        eng.stream.memcpy_htod(geom_host, &mut self.train_geom.slice_mut(0..n * QUERY_STRIDE))?;
        eng.stream.memcpy_htod(target_host, &mut self.train_target.slice_mut(0..n * 3))?;
        eng.stream.memcpy_htod(&[n as i32], &mut self.train_count)?;

        let n_i = n as i32;
        let bz_i = if blind_zero { 1i32 } else { 0i32 };
        let in_i = IN_DIM as i32;
        let h_i = H_DIM as i32;
        let o_i = OUT_DIM as i32;
        let one_i = 1i32;
        let zero_i = 0i32;
        let y_tiles = div_ceil(n, 16);

        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_nrc_encode)
                .arg(&self.train_geom).arg(&self.params).arg(&mut self.act0).arg(&self.train_count).arg(&n_i).arg(&bz_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(n, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }

        let mlp_p = self.params.slice(GRID_PARAMS..TOTAL_NRC_PARAMS);
        let w0 = mlp_p.slice(OFF_W0..OFF_B0);
        let b0 = mlp_p.slice(OFF_B0..OFF_W1);
        let w1 = mlp_p.slice(OFF_W1..OFF_B1);
        let b1 = mlp_p.slice(OFF_B1..OFF_W2);
        let w2 = mlp_p.slice(OFF_W2..OFF_B2);
        let b2 = mlp_p.slice(OFF_B2..OFF_W3);
        let w3 = mlp_p.slice(OFF_W3..OFF_B3);
        let b3 = mlp_p.slice(OFF_B3..MLP_PARAMS);

        unsafe {
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act0).arg(&w0).arg(&b0).arg(&mut self.act1).arg(&self.train_count).arg(&n_i).arg(&in_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act1).arg(&w1).arg(&b1).arg(&mut self.act2).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act2).arg(&w2).arg(&b2).arg(&mut self.act3).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                .arg(&self.act3).arg(&w3).arg(&b3).arg(&mut self.raw3).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&o_i).arg(&zero_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(OUT_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_loss_bwd)
                .arg(&self.raw3).arg(&self.train_geom).arg(&self.train_target).arg(&mut self.d_raw3).arg(&self.train_count).arg(&n_i).arg(&bz_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(n, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }

        let splits = 8u32;
        let (mut g_grid, mut g_mlp) = self.grads.split_at_mut(GRID_PARAMS);
        let (mut gw0, mut rest1) = g_mlp.split_at_mut(OFF_B0);
        let (mut gb0, mut rest2) = rest1.split_at_mut(H_DIM);
        let (mut gw1, mut rest3) = rest2.split_at_mut(H_DIM * H_DIM);
        let (mut gb1, mut rest4) = rest3.split_at_mut(H_DIM);
        let (mut gw2, mut rest5) = rest4.split_at_mut(H_DIM * H_DIM);
        let (mut gb2, mut rest6) = rest5.split_at_mut(H_DIM);
        let (mut gw3, mut gb3) = rest6.split_at_mut(OUT_DIM * H_DIM);

        unsafe {
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_raw3).arg(&self.act3).arg(&mut gw3).arg(&mut gb3).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&o_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(OUT_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_raw3).arg(&w3).arg(&self.act3).arg(&mut self.d_act3).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&o_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_act3).arg(&self.act2).arg(&mut gw2).arg(&mut gb2).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_act3).arg(&w2).arg(&self.act2).arg(&mut self.d_act2).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_act2).arg(&self.act1).arg(&mut gw1).arg(&mut gb1).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_act2).arg(&w1).arg(&self.act1).arg(&mut self.d_act1).arg(&self.train_count).arg(&n_i).arg(&h_i).arg(&h_i).arg(&one_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                .arg(&self.d_act1).arg(&self.act0).arg(&mut gw0).arg(&mut gb0).arg(&self.train_count).arg(&n_i).arg(&in_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(IN_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                .arg(&self.d_act1).arg(&w0).arg(&self.act0).arg(&mut self.d_act0).arg(&self.train_count).arg(&n_i).arg(&in_i).arg(&h_i).arg(&zero_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(IN_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
            eng.stream.launch_builder(&k_mc.fn_nrc_grid_bwd)
                .arg(&self.train_geom).arg(&self.d_act0).arg(&mut g_grid).arg(&self.train_count).arg(&n_i).arg(&bz_i)
                .launch(LaunchConfig { grid_dim: (div_ceil(n, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }

        let t_step = (self.step + 1) as f32;
        let b1 = 0.9f32;
        let b2 = 0.99f32;
        let bc1_inv = 1.0f32 / (1.0 - b1.powf(t_step)).max(1e-6);
        let bc2_inv = 1.0f32 / (1.0 - b2.powf(t_step)).max(1e-6);
        let ema_eff = ema_max.min((self.step as f32) / (self.step as f32 + 2.0));
        let tot_i = TOTAL_NRC_PARAMS as i32;
        let gr_i = GRID_PARAMS as i32;
        let wd = 1e-4f32;
        unsafe {
            eng.stream.launch_builder(&k_mc.fn_nrc_adamw_ema)
                .arg(&mut self.params).arg(&mut self.params_ema).arg(&mut self.grads)
                .arg(&mut self.m_buf).arg(&mut self.v_buf).arg(&tot_i).arg(&gr_i)
                .arg(&lr).arg(&wd).arg(&b1).arg(&b2).arg(&bc1_inv).arg(&bc2_inv).arg(&ema_eff)
                .launch(LaunchConfig { grid_dim: (div_ceil(TOTAL_NRC_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }
        self.step += 1;

        Self::launch_ema_eval(
            eng, k_mc, &self.params_ema, self.train_geom.slice(0..n * QUERY_STRIDE),
            n, bz_i, &mut self.eval_buf_a, &mut self.eval_buf_b, &mut self.eval_raw3,
        )?;
        eng.sync()?;
        let r3 = eng.stream.clone_dtoh(&self.eval_raw3.slice(0..n * 3))?;
        let mut pred = Vec::with_capacity(n * 3);
        for i in 0..n {
            for c in 0..3 {
                let z = r3[i * 3 + c];
                let sp = if z > 16.0 { z } else if z < -16.0 { z.exp() } else { z.exp().ln_1p() };
                pred.push(sp * geom_host[i * QUERY_STRIDE + 9 + c]);
            }
        }
        Ok(pred)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_pure_mc(
        &mut self,
        eng: &CudaEngine,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaMcScene,
        cam: &McCamera3D,
        width: usize,
        height: usize,
        spp: usize,
        max_bounces: usize,
        seed: u64,
    ) -> Result<McRenderResult, DriverError> {
        let total_pix = width * height;
        assert!(total_pix <= self.max_pix);
        let (fwd, rgt, up) = cam.basis((width as f32) / (height.max(1) as f32));
        let (w_i, h_i, spp_i, mb_i) = (width as i32, height as i32, spp.max(1) as i32, max_bounces as i32);

        eng.sync()?;
        let t0 = Instant::now();
        unsafe {
            eng.stream
                .launch_builder(&k_mc.fn_mc_pure)
                .arg(&sc.walls)
                .arg(&sc.boxes)
                .arg(&sc.num_boxes)
                .arg(&sc.spheres)
                .arg(&sc.num_spheres)
                .arg(&sc.lights)
                .arg(&sc.num_lights)
                .arg(&sc.med)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&fwd[0]).arg(&fwd[1]).arg(&fwd[2])
                .arg(&rgt[0]).arg(&rgt[1]).arg(&rgt[2])
                .arg(&up[0]).arg(&up[1]).arg(&up[2])
                .arg(&mut self.hdr_dev)
                .arg(&w_i).arg(&h_i).arg(&spp_i).arg(&mb_i).arg(&seed)
                .launch(LaunchConfig {
                    grid_dim: (div_ceil(total_pix, 128), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        eng.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let host = eng.stream.clone_dtoh(&self.hdr_dev.slice(0..total_pix * 3))?;
        Ok(McRenderResult { hdr: host, width, height, elapsed_ms: ms })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_with_nrc(
        &mut self,
        eng: &CudaEngine,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaMcScene,
        cam: &McCamera3D,
        width: usize,
        height: usize,
        spp: usize,
        max_short_bounces: usize,
        seed: u64,
        blind_zero: bool,
        cache_indirect: bool,
    ) -> Result<McRenderResult, DriverError> {
        let total_pix = width * height;
        assert!(total_pix <= self.max_pix);
        let (fwd, rgt, up) = cam.basis((width as f32) / (height.max(1) as f32));
        let spp_n = spp.max(1);
        let (w_i, h_i, spp_i, msb_i) = (width as i32, height as i32, spp_n as i32, max_short_bounces as i32);
        let bz_i = if blind_zero { 1i32 } else { 0i32 };
        let ind_i = if cache_indirect { 1i32 } else { 0i32 };

        let tot_i = total_pix as i32;
        eng.sync()?;
        let t0 = Instant::now();
        for pass in 0..spp_n {
            let pass_i = pass as i32;
            unsafe {
                eng.stream
                    .launch_builder(&k_mc.fn_mc_short_trace)
                    .arg(&sc.walls)
                    .arg(&sc.boxes)
                    .arg(&sc.num_boxes)
                    .arg(&sc.spheres)
                    .arg(&sc.num_spheres)
                    .arg(&sc.lights)
                    .arg(&sc.num_lights)
                    .arg(&sc.med)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&fwd[0]).arg(&fwd[1]).arg(&fwd[2])
                    .arg(&rgt[0]).arg(&rgt[1]).arg(&rgt[2])
                    .arg(&up[0]).arg(&up[1]).arg(&up[2])
                    .arg(&mut self.hdr_dev)
                    .arg(&mut self.q_geom)
                    .arg(&mut self.q_thru)
                    .arg(&w_i).arg(&h_i).arg(&pass_i).arg(&spp_i).arg(&msb_i).arg(&ind_i).arg(&seed)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(total_pix, 128), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;

                eng.stream
                    .launch_builder(&k_mc.fn_nrc_eval_splat_soa)
                    .arg(&self.q_geom)
                    .arg(&self.q_thru)
                    .arg(&self.params_ema)
                    .arg(&mut self.hdr_dev)
                    .arg(&tot_i)
                    .arg(&bz_i)
                    .launch(LaunchConfig {
                        grid_dim: (div_ceil(total_pix, 128), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        eng.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let host = eng.stream.clone_dtoh(&self.hdr_dev.slice(0..total_pix * 3))?;
        Ok(McRenderResult { hdr: host, width, height, elapsed_ms: ms })
    }
}
