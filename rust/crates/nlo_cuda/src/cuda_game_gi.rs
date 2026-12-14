//! Production Game-Scale Real-Time Hybrid GI Engine on Native Rust + CUDA `sm_86`.
//! Combines SAH BVH2 ray traversal, Spatiotemporal ReSTIR DI, Multi-Res Hash-Grid Online NRC,
//! and Albedo-Demodulated Edge-Stopping SVGF Denoising (zero offline training data required).

use crate::cuda_mc::CudaMcNrcKernels;
use crate::{div_ceil, CudaEngine};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use nlo_core::bvh_mesh::{EnvSkyFog, GameMeshScene, PackedBvhGpu};
use nlo_core::mc_3d::McCamera3D;
use std::sync::Arc;
use std::time::Instant;

const BVH_TRACE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bvh_trace.cubin"));
const HASH_NRC_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nrc.cubin"));
const SVGF_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/svgf.cubin"));

const QUERY_STRIDE: usize = 16;
const MAX_TRAIN_DEPTH: usize = 3;
const HASH_LEVELS: usize = 5;
const HASH_SIZE: usize = 32768;
const F_DIM: usize = 2;
pub const HASH_GRID_PARAMS: usize = HASH_LEVELS * HASH_SIZE * F_DIM; // 327680
const IN_DIM: usize = 32;
const H_DIM: usize = 32;
const OUT_DIM: usize = 3;
const OFF_W0: usize = 0;
const OFF_B0: usize = H_DIM * IN_DIM;
const OFF_W1: usize = OFF_B0 + H_DIM;
const OFF_B1: usize = OFF_W1 + H_DIM * H_DIM;
const OFF_W2: usize = OFF_B1 + H_DIM;
const OFF_B2: usize = OFF_W2 + H_DIM * H_DIM;
const OFF_W3: usize = OFF_B2 + H_DIM;
const OFF_B3: usize = OFF_W3 + OUT_DIM * H_DIM;
pub const HASH_MLP_PARAMS: usize = OFF_B3 + OUT_DIM; // 3267
pub const TOTAL_HASH_NRC_PARAMS: usize = HASH_GRID_PARAMS + HASH_MLP_PARAMS; // 330947

#[derive(Clone, Copy, Debug)]
pub struct GameGiConfig {
    /// `0`: Zero per-pixel indirect rays (only G-Buf + 1 ReSTIR shadow + Hash-NRC + SVGF); `1`: +1 indirect ray/px.
    pub gi_mode: usize,
    pub use_restir: bool,
    /// `1`: Spatiotemporal ReSTIR DI, `2`: Temporal-only ReSTIR, `3`: Spatial-only ReSTIR, `4`: Per-pixel RIS M=4 only.
    pub restir_mode: usize,
    pub use_svgf: bool,
    pub use_nrc: bool,
    pub train_steps: usize,
    pub train_rays: usize,
    pub lr: f32,
    pub ema_decay: f32,
    pub max_hash_levels: usize,
    pub blind_zero: bool,
    pub jitter_aa: bool,
    pub profile_stages: bool,
}

impl Default for GameGiConfig {
    fn default() -> Self {
        Self {
            gi_mode: 0,
            use_restir: true,
            restir_mode: 1,
            use_svgf: true,
            use_nrc: true,
            train_steps: 2,
            train_rays: 2048,
            lr: 0.015,
            ema_decay: 0.90,
            max_hash_levels: HASH_LEVELS,
            blind_zero: false,
            jitter_aa: true,
            profile_stages: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GameFrameResult {
    pub hdr: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub gbuf_ms: f64,
    pub restir_ms: f64,
    pub nrc_train_ms: f64,
    pub nrc_eval_ms: f64,
    pub svgf_ms: f64,
    pub total_ms: f64,
}

pub struct CudaGameGiKernels {
    _mod_bvh: Arc<CudaModule>,
    _mod_hash: Arc<CudaModule>,
    _mod_svgf: Arc<CudaModule>,
    fn_gbuffer: CudaFunction,
    fn_restir_init: CudaFunction,
    fn_restir_spatial: CudaFunction,
    fn_gi_query: CudaFunction,
    fn_collect_train: CudaFunction,
    fn_pure_mc: CudaFunction,
    fn_hash_eval_soa: CudaFunction,
    fn_hash_eval_tail: CudaFunction,
    fn_hash_backup: CudaFunction,
    fn_hash_encode_batch: CudaFunction,
    fn_hash_grid_bwd: CudaFunction,
    fn_hash_adamw_ema: CudaFunction,
    fn_svgf_temporal: CudaFunction,
    fn_svgf_variance: CudaFunction,
    fn_svgf_atrous: CudaFunction,
    fn_svgf_remod: CudaFunction,
}

impl CudaGameGiKernels {
    pub fn new(eng: &CudaEngine) -> Result<Self, DriverError> {
        let mod_bvh = eng.ctx.load_module(Ptx::from_binary(BVH_TRACE_CUBIN.to_vec()))?;
        let mod_hash = eng.ctx.load_module(Ptx::from_binary(HASH_NRC_CUBIN.to_vec()))?;
        let mod_svgf = eng.ctx.load_module(Ptx::from_binary(SVGF_CUBIN.to_vec()))?;
        Ok(Self {
            fn_gbuffer: mod_bvh.load_function("bvh_gbuffer_kernel")?,
            fn_restir_init: mod_bvh.load_function("restir_di_initial_kernel")?,
            fn_restir_spatial: mod_bvh.load_function("restir_di_spatial_kernel")?,
            fn_gi_query: mod_bvh.load_function("bvh_gi_query_kernel")?,
            fn_collect_train: mod_bvh.load_function("bvh_collect_train_paths_kernel")?,
            fn_pure_mc: mod_bvh.load_function("bvh_pure_mc_kernel")?,
            fn_hash_eval_soa: mod_hash.load_function("hash_nrc_eval_irrad_soa_kernel")?,
            fn_hash_eval_tail: mod_hash.load_function("hash_nrc_eval_tail_kernel")?,
            fn_hash_backup: mod_hash.load_function("hash_nrc_backup_targets_kernel")?,
            fn_hash_encode_batch: mod_hash.load_function("hash_nrc_encode_batch_kernel")?,
            fn_hash_grid_bwd: mod_hash.load_function("hash_nrc_grid_bwd_kernel")?,
            fn_hash_adamw_ema: mod_hash.load_function("hash_nrc_adamw_ema_step_kernel")?,
            fn_svgf_temporal: mod_svgf.load_function("svgf_temporal_kernel")?,
            fn_svgf_variance: mod_svgf.load_function("svgf_variance_kernel")?,
            fn_svgf_atrous: mod_svgf.load_function("svgf_atrous_kernel")?,
            fn_svgf_remod: mod_svgf.load_function("svgf_remod_hdr_kernel")?,
            _mod_bvh: mod_bvh,
            _mod_hash: mod_hash,
            _mod_svgf: mod_svgf,
        })
    }
}

pub struct CudaBvhScene {
    pub num_nodes: usize,
    pub num_tris: usize,
    pub num_emissives: i32,
    pub world_bmin: [f32; 3],
    pub world_bmax: [f32; 3],
    bvh_nodes: CudaSlice<f32>,
    tri_isect: CudaSlice<f32>,
    tri_shade: CudaSlice<f32>,
    mats: CudaSlice<f32>,
    emissives: CudaSlice<f32>,
    env: CudaSlice<f32>,
    world_box: CudaSlice<f32>, // bmin(3), inv_span(3)
}

fn pack_env_array(env: &EnvSkyFog) -> [f32; 20] {
    [
        env.sun_dir[0], env.sun_dir[1], env.sun_dir[2], env.sun_cos_half,
        env.sun_rad[0], env.sun_rad[1], env.sun_rad[2], env.fog_sigma_t,
        env.sky_horizon[0], env.sky_horizon[1], env.sky_horizon[2], env.fog_g,
        env.sky_zenith[0], env.sky_zenith[1], env.sky_zenith[2], 0.0,
        env.fog_sigma_s[0], env.fog_sigma_s[1], env.fog_sigma_s[2], 1.0,
    ]
}

impl CudaBvhScene {
    pub fn upload(eng: &CudaEngine, packed: &PackedBvhGpu, env: &EnvSkyFog) -> Result<Self, DriverError> {
        let s = &eng.stream;
        let inv_span = [
            1.0 / (packed.world_bmax[0] - packed.world_bmin[0]).max(1e-4),
            1.0 / (packed.world_bmax[1] - packed.world_bmin[1]).max(1e-4),
            1.0 / (packed.world_bmax[2] - packed.world_bmin[2]).max(1e-4),
        ];
        let wbox = [
            packed.world_bmin[0], packed.world_bmin[1], packed.world_bmin[2],
            inv_span[0], inv_span[1], inv_span[2],
        ];
        Ok(Self {
            num_nodes: packed.num_nodes,
            num_tris: packed.num_tris,
            num_emissives: packed.num_emissives as i32,
            world_bmin: packed.world_bmin,
            world_bmax: packed.world_bmax,
            bvh_nodes: s.clone_htod(&packed.bvh_nodes_f32)?,
            tri_isect: s.clone_htod(&packed.tri_isect_f32)?,
            tri_shade: s.clone_htod(&packed.tri_shade_f32)?,
            mats: s.clone_htod(&packed.materials_f32)?,
            emissives: s.clone_htod(&packed.emissives_f32)?,
            env: s.clone_htod(&pack_env_array(env))?,
            world_box: s.clone_htod(&wbox)?,
        })
    }

    pub fn update_materials_and_env(&mut self, eng: &CudaEngine, packed: &PackedBvhGpu, env: &EnvSkyFog) -> Result<(), DriverError> {
        if self.mats.len() != packed.materials_f32.len() {
            self.mats = eng.stream.clone_htod(&packed.materials_f32)?;
        } else {
            eng.stream.memcpy_htod(&packed.materials_f32, &mut self.mats)?;
        }
        if self.emissives.len() != packed.emissives_f32.len() {
            self.emissives = eng.stream.clone_htod(&packed.emissives_f32)?;
        } else {
            eng.stream.memcpy_htod(&packed.emissives_f32, &mut self.emissives)?;
        }
        eng.stream.memcpy_htod(&pack_env_array(env), &mut self.env)?;
        self.num_emissives = packed.num_emissives as i32;
        Ok(())
    }

    pub fn from_scene(eng: &CudaEngine, sc: &GameMeshScene) -> Result<(Self, PackedBvhGpu), DriverError> {
        let packed = sc.build_bvh();
        let cu = Self::upload(eng, &packed, &sc.env)?;
        Ok((cu, packed))
    }
}

struct HostRng(u64);
impl HostRng {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15)) }
    fn u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 18) ^ self.0) >> 27) as u32
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.u32() as f32) / (u32::MAX as f32))
    }
}

fn halton_val(mut i: usize, base: usize) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    while i > 0 {
        f /= base as f32;
        r += f * ((i % base) as f32);
        i /= base;
    }
    r - 0.5
}

fn cam_unit_basis(cam: &McCamera3D, aspect: f32) -> ([f32; 3], [f32; 3], [f32; 3], f32, f32) {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let norm = |v: [f32; 3]| {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-8);
        [v[0] / l, v[1] / l, v[2] / l]
    };
    let fwd = norm(sub(cam.look_at, cam.pos));
    let rgt = norm(cross(cam.up, fwd));
    let up = norm(cross(fwd, rgt));
    let half_h = (0.5 * cam.fov_deg.to_radians()).tan().max(1e-4);
    let half_w = (half_h * aspect).max(1e-4);
    (fwd, rgt, up, 1.0 / half_w, 1.0 / half_h)
}

pub struct CudaGameGiWorkspace {
    pub step: usize,
    pub frame_idx: usize,
    max_rays: usize,
    max_pix: usize,
    has_prev: bool,
    prev_cam_state: ([f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32, f32, f32),
    prev_dims: (usize, usize),

    // Multi-res Hash-NRC params & AdamW/EMA state
    params: CudaSlice<f32>,
    params_ema: CudaSlice<f32>,
    grads: CudaSlice<f32>,
    m_buf: CudaSlice<f32>,
    v_buf: CudaSlice<f32>,

    // Online suffix training buffers
    step_geom: CudaSlice<f32>,
    step_direct_w: CudaSlice<f32>,
    tail_geom: CudaSlice<f32>,
    tail_raw3: CudaSlice<f32>,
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

    // Screen-space G-Buffer, Motion, ReSTIR DI, Query, & SVGF buffers (max_pix floats/float4s)
    q_geom: CudaSlice<f32>,
    q_thru: CudaSlice<f32>,
    g_pos_t: CudaSlice<f32>,       // float4 * max_pix
    g_pos_t_prev: CudaSlice<f32>,
    g_norm_r: CudaSlice<f32>,      // float4 * max_pix
    g_norm_r_prev: CudaSlice<f32>,
    g_alb_sf: CudaSlice<f32>,      // float4 * max_pix
    g_emit: CudaSlice<f32>,        // float4 * max_pix
    g_mat_id: CudaSlice<u32>,
    g_mat_id_prev: CudaSlice<u32>,
    g_motion: CudaSlice<f32>,      // float2 * max_pix
    res_a_mid: CudaSlice<f32>,     // float4 * max_pix
    res_b_mid: CudaSlice<f32>,
    res_a_cur: CudaSlice<f32>,
    res_b_cur: CudaSlice<f32>,
    res_a_prev: CudaSlice<f32>,
    res_b_prev: CudaSlice<f32>,
    irrad_raw: CudaSlice<f32>,     // float4 * max_pix
    irrad_accum: CudaSlice<f32>,
    irrad_prev: CudaSlice<f32>,
    moments_accum: CudaSlice<f32>, // float2 * max_pix
    moments_prev: CudaSlice<f32>,
    hist_len: CudaSlice<f32>,
    hist_prev: CudaSlice<f32>,
    filt_a: CudaSlice<f32>,        // float4 * max_pix
    filt_b: CudaSlice<f32>,
    hdr_dev: CudaSlice<f32>,       // 3 * max_pix
}

impl CudaGameGiWorkspace {
    pub fn new(eng: &CudaEngine, max_train_rays: usize, max_width: usize, max_height: usize, seed: u64) -> Result<Self, DriverError> {
        let max_rows = max_train_rays * MAX_TRAIN_DEPTH;
        let max_pix = max_width * max_height;
        let s = &eng.stream;
        let mut ws = Self {
            step: 0,
            frame_idx: 0,
            max_rays: max_train_rays,
            max_pix,
            has_prev: false,
            prev_cam_state: ([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 1.0, 1.0, 0.0, 0.0),
            prev_dims: (0, 0),
            params: s.alloc_zeros::<f32>(TOTAL_HASH_NRC_PARAMS)?,
            params_ema: s.alloc_zeros::<f32>(TOTAL_HASH_NRC_PARAMS)?,
            grads: s.alloc_zeros::<f32>(TOTAL_HASH_NRC_PARAMS)?,
            m_buf: s.alloc_zeros::<f32>(TOTAL_HASH_NRC_PARAMS)?,
            v_buf: s.alloc_zeros::<f32>(TOTAL_HASH_NRC_PARAMS)?,
            step_geom: s.alloc_zeros::<f32>(max_rows * QUERY_STRIDE)?,
            step_direct_w: s.alloc_zeros::<f32>(max_rows * 6)?,
            tail_geom: s.alloc_zeros::<f32>(max_train_rays * QUERY_STRIDE)?,
            tail_raw3: s.alloc_zeros::<f32>(max_train_rays * OUT_DIM)?,
            train_geom: s.alloc_zeros::<f32>(max_rows * QUERY_STRIDE)?,
            train_target: s.alloc_zeros::<f32>(max_rows * OUT_DIM)?,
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
            g_pos_t: s.alloc_zeros::<f32>(max_pix * 4)?,
            g_pos_t_prev: s.alloc_zeros::<f32>(max_pix * 4)?,
            g_norm_r: s.alloc_zeros::<f32>(max_pix * 4)?,
            g_norm_r_prev: s.alloc_zeros::<f32>(max_pix * 4)?,
            g_alb_sf: s.alloc_zeros::<f32>(max_pix * 4)?,
            g_emit: s.alloc_zeros::<f32>(max_pix * 4)?,
            g_mat_id: s.alloc_zeros::<u32>(max_pix)?,
            g_mat_id_prev: s.alloc_zeros::<u32>(max_pix)?,
            g_motion: s.alloc_zeros::<f32>(max_pix * 2)?,
            res_a_mid: s.alloc_zeros::<f32>(max_pix * 4)?,
            res_b_mid: s.alloc_zeros::<f32>(max_pix * 4)?,
            res_a_cur: s.alloc_zeros::<f32>(max_pix * 4)?,
            res_b_cur: s.alloc_zeros::<f32>(max_pix * 4)?,
            res_a_prev: s.alloc_zeros::<f32>(max_pix * 4)?,
            res_b_prev: s.alloc_zeros::<f32>(max_pix * 4)?,
            irrad_raw: s.alloc_zeros::<f32>(max_pix * 4)?,
            irrad_accum: s.alloc_zeros::<f32>(max_pix * 4)?,
            irrad_prev: s.alloc_zeros::<f32>(max_pix * 4)?,
            moments_accum: s.alloc_zeros::<f32>(max_pix * 2)?,
            moments_prev: s.alloc_zeros::<f32>(max_pix * 2)?,
            hist_len: s.alloc_zeros::<f32>(max_pix)?,
            hist_prev: s.alloc_zeros::<f32>(max_pix)?,
            filt_a: s.alloc_zeros::<f32>(max_pix * 4)?,
            filt_b: s.alloc_zeros::<f32>(max_pix * 4)?,
            hdr_dev: s.alloc_zeros::<f32>(max_pix * 3)?,
        };
        ws.reset_all(eng, seed, -2.5)?;
        Ok(ws)
    }

    pub fn reset_history(&mut self) {
        self.has_prev = false;
        self.frame_idx = 0;
    }

    pub fn reset_all(&mut self, eng: &CudaEngine, seed: u64, out_bias: f32) -> Result<(), DriverError> {
        let mut rng = HostRng::new(seed);
        let mut p_init = vec![0.0f32; TOTAL_HASH_NRC_PARAMS];
        for v in p_init.iter_mut().take(HASH_GRID_PARAMS) {
            *v = rng.uniform(-1e-4, 1e-4);
        }
        let mut init_lin = |off_w: usize, off_b: usize, k_in: usize, k_out: usize, is_out: bool| {
            let lim = (if is_out { 0.05 } else { 1.0 }) * (6.0f32 / (k_in as f32)).sqrt();
            for v in p_init[off_w..off_w + k_in * k_out].iter_mut() {
                *v = rng.uniform(-lim, lim);
            }
            let b_val = if is_out { out_bias } else { 0.0 };
            for b in p_init[off_b..off_b + k_out].iter_mut() {
                *b = b_val;
            }
        };
        init_lin(HASH_GRID_PARAMS + OFF_W0, HASH_GRID_PARAMS + OFF_B0, IN_DIM, H_DIM, false);
        init_lin(HASH_GRID_PARAMS + OFF_W1, HASH_GRID_PARAMS + OFF_B1, H_DIM, H_DIM, false);
        init_lin(HASH_GRID_PARAMS + OFF_W2, HASH_GRID_PARAMS + OFF_B2, H_DIM, H_DIM, false);
        init_lin(HASH_GRID_PARAMS + OFF_W3, HASH_GRID_PARAMS + OFF_B3, H_DIM, OUT_DIM, true);

        eng.stream.memcpy_htod(&p_init, &mut self.params)?;
        eng.stream.memcpy_htod(&p_init, &mut self.params_ema)?;
        eng.stream.memset_zeros(&mut self.grads)?;
        eng.stream.memset_zeros(&mut self.m_buf)?;
        eng.stream.memset_zeros(&mut self.v_buf)?;
        self.step = 0;
        self.reset_history();
        Ok(())
    }

    pub fn step_online_train(
        &mut self,
        eng: &CudaEngine,
        k_gi: &CudaGameGiKernels,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaBvhScene,
        cam: &McCamera3D,
        aspect: f32,
        n_steps: usize,
        num_rays: usize,
        lr: f32,
        ema_max: f32,
        seed_base: u64,
        blind_zero: bool,
        max_hash_levels: usize,
    ) -> Result<f64, DriverError> {
        self.step_online_train_opt(eng, k_gi, k_mc, sc, cam, aspect, n_steps, num_rays, lr, ema_max, seed_base, blind_zero, max_hash_levels, true)
    }

    pub fn step_online_train_opt(
        &mut self,
        eng: &CudaEngine,
        k_gi: &CudaGameGiKernels,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaBvhScene,
        cam: &McCamera3D,
        aspect: f32,
        n_steps: usize,
        num_rays: usize,
        lr: f32,
        ema_max: f32,
        seed_base: u64,
        blind_zero: bool,
        max_hash_levels: usize,
        do_sync: bool,
    ) -> Result<f64, DriverError> {
        if n_steps == 0 {
            return Ok(0.0);
        }
        let nr = num_rays.min(self.max_rays);
        let nr_i = nr as i32;
        let max_rows = nr * MAX_TRAIN_DEPTH;
        let max_rows_i = max_rows as i32;
        let bz_i = if blind_zero { 1i32 } else { 0i32 };
        let ml_i = max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let tail_one_i = 1i32;
        let (fwd, rgt, up) = cam.basis(aspect);

        if do_sync {
            eng.sync()?;
        }
        let t0 = Instant::now();
        for st in 0..n_steps {
            let sd = seed_base + (st as u64) * 131071;
            unsafe {
                eng.stream
                    .launch_builder(&k_gi.fn_collect_train)
                    .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.tri_shade).arg(&sc.mats)
                    .arg(&sc.emissives).arg(&sc.num_emissives).arg(&sc.env)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&fwd[0]).arg(&fwd[1]).arg(&fwd[2])
                    .arg(&rgt[0]).arg(&rgt[1]).arg(&rgt[2])
                    .arg(&up[0]).arg(&up[1]).arg(&up[2])
                    .arg(&mut self.step_geom).arg(&mut self.step_direct_w).arg(&mut self.tail_geom)
                    .arg(&nr_i).arg(&sd)
                    .launch(LaunchConfig { grid_dim: (div_ceil(nr, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;

                eng.stream
                    .launch_builder(&k_gi.fn_hash_eval_tail)
                    .arg(&self.tail_geom).arg(&self.params_ema).arg(&sc.world_box)
                    .arg(&mut self.tail_raw3).arg(&nr_i).arg(&bz_i).arg(&ml_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(nr, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;

                eng.stream.memset_zeros(&mut self.train_count)?;
                eng.stream
                    .launch_builder(&k_gi.fn_hash_backup)
                    .arg(&self.step_geom).arg(&self.step_direct_w).arg(&self.tail_geom).arg(&self.tail_raw3)
                    .arg(&mut self.train_geom).arg(&mut self.train_target).arg(&mut self.train_count)
                    .arg(&nr_i).arg(&max_rows_i).arg(&tail_one_i).arg(&bz_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(nr, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;

                eng.stream
                    .launch_builder(&k_gi.fn_hash_encode_batch)
                    .arg(&self.train_geom).arg(&self.params).arg(&sc.world_box).arg(&mut self.act0)
                    .arg(&self.train_count).arg(&max_rows_i).arg(&bz_i).arg(&ml_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(max_rows, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
            }

            let in_i = IN_DIM as i32;
            let h_i = H_DIM as i32;
            let o_i = OUT_DIM as i32;
            let one_i = 1i32;
            let zero_i = 0i32;
            let y_tiles = div_ceil(max_rows, 16);

            let mlp_p = self.params.slice(HASH_GRID_PARAMS..TOTAL_HASH_NRC_PARAMS);
            let w0 = mlp_p.slice(OFF_W0..OFF_B0);
            let b0 = mlp_p.slice(OFF_B0..OFF_W1);
            let w1 = mlp_p.slice(OFF_W1..OFF_B1);
            let b1 = mlp_p.slice(OFF_B1..OFF_W2);
            let w2 = mlp_p.slice(OFF_W2..OFF_B2);
            let b2 = mlp_p.slice(OFF_B2..OFF_W3);
            let w3 = mlp_p.slice(OFF_W3..OFF_B3);
            let b3 = mlp_p.slice(OFF_B3..HASH_MLP_PARAMS);

            unsafe {
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                    .arg(&self.act0).arg(&w0).arg(&b0).arg(&mut self.act1).arg(&self.train_count).arg(&max_rows_i).arg(&in_i).arg(&h_i).arg(&one_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                    .arg(&self.act1).arg(&w1).arg(&b1).arg(&mut self.act2).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                    .arg(&self.act2).arg(&w2).arg(&b2).arg(&mut self.act3).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_fwd)
                    .arg(&self.act3).arg(&w3).arg(&b3).arg(&mut self.raw3).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&o_i).arg(&zero_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(OUT_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_loss_bwd)
                    .arg(&self.raw3).arg(&self.train_geom).arg(&self.train_target).arg(&mut self.d_raw3).arg(&self.train_count).arg(&max_rows_i).arg(&bz_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(max_rows, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
            }

            let splits = 8u32;
            let (mut g_grid, mut g_mlp) = self.grads.split_at_mut(HASH_GRID_PARAMS);
            let (mut gw0, mut rest1) = g_mlp.split_at_mut(OFF_B0);
            let (mut gb0, mut rest2) = rest1.split_at_mut(H_DIM);
            let (mut gw1, mut rest3) = rest2.split_at_mut(H_DIM * H_DIM);
            let (mut gb1, mut rest4) = rest3.split_at_mut(H_DIM);
            let (mut gw2, mut rest5) = rest4.split_at_mut(H_DIM * H_DIM);
            let (mut gb2, mut rest6) = rest5.split_at_mut(H_DIM);
            let (mut gw3, mut gb3) = rest6.split_at_mut(OUT_DIM * H_DIM);

            unsafe {
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                    .arg(&self.d_raw3).arg(&self.act3).arg(&mut gw3).arg(&mut gb3).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&o_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(OUT_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                    .arg(&self.d_raw3).arg(&w3).arg(&self.act3).arg(&mut self.d_act3).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&o_i).arg(&one_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                    .arg(&self.d_act3).arg(&self.act2).arg(&mut gw2).arg(&mut gb2).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                    .arg(&self.d_act3).arg(&w2).arg(&self.act2).arg(&mut self.d_act2).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                    .arg(&self.d_act2).arg(&self.act1).arg(&mut gw1).arg(&mut gb1).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                    .arg(&self.d_act2).arg(&w1).arg(&self.act1).arg(&mut self.d_act1).arg(&self.train_count).arg(&max_rows_i).arg(&h_i).arg(&h_i).arg(&one_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(H_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_w)
                    .arg(&self.d_act1).arg(&self.act0).arg(&mut gw0).arg(&mut gb0).arg(&self.train_count).arg(&max_rows_i).arg(&in_i).arg(&h_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(IN_DIM, 16), div_ceil(H_DIM, 16), splits), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_mc.fn_nrc_lin_bwd_act)
                    .arg(&self.d_act1).arg(&w0).arg(&self.act0).arg(&mut self.d_act0).arg(&self.train_count).arg(&max_rows_i).arg(&in_i).arg(&h_i).arg(&zero_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(IN_DIM, 16), y_tiles, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 })?;
                eng.stream.launch_builder(&k_gi.fn_hash_grid_bwd)
                    .arg(&self.train_geom).arg(&sc.world_box).arg(&self.d_act0).arg(&mut g_grid)
                    .arg(&self.train_count).arg(&max_rows_i).arg(&bz_i).arg(&ml_i)
                    .launch(LaunchConfig { grid_dim: (div_ceil(max_rows, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
            }

            let t_step = (self.step + 1) as f32;
            let (b1, b2, wd_mlp, wd_grid) = (0.9f32, 0.99f32, 1e-4f32, 2e-4f32);
            let bc1_inv = 1.0f32 / (1.0 - b1.powf(t_step)).max(1e-6);
            let bc2_inv = 1.0f32 / (1.0 - b2.powf(t_step)).max(1e-6);
            let ema_eff = ema_max.min((self.step as f32) / (self.step as f32 + 5.0));
            let tot_i = TOTAL_HASH_NRC_PARAMS as i32;
            let gr_i = HASH_GRID_PARAMS as i32;
            unsafe {
                eng.stream.launch_builder(&k_gi.fn_hash_adamw_ema)
                    .arg(&mut self.params).arg(&mut self.params_ema).arg(&mut self.grads)
                    .arg(&mut self.m_buf).arg(&mut self.v_buf).arg(&tot_i).arg(&gr_i)
                    .arg(&lr).arg(&wd_mlp).arg(&wd_grid).arg(&b1).arg(&b2).arg(&bc1_inv).arg(&bc2_inv).arg(&ema_eff)
                    .launch(LaunchConfig { grid_dim: (div_ceil(TOTAL_HASH_NRC_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            self.step += 1;
        }
        if do_sync {
            eng.sync()?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    pub fn render_frame(
        &mut self,
        eng: &CudaEngine,
        k_gi: &CudaGameGiKernels,
        k_mc: &CudaMcNrcKernels,
        sc: &CudaBvhScene,
        cam: &McCamera3D,
        width: usize,
        height: usize,
        cfg: &GameGiConfig,
        seed: u64,
    ) -> Result<GameFrameResult, DriverError> {
        let total = width * height;
        assert!(total <= self.max_pix);
        let aspect = (width as f32) / (height.max(1) as f32);
        let (fwd, rgt, up) = cam.basis(aspect);
        let (fwd_u, rgt_u, up_u, ihw, ihh) = cam_unit_basis(cam, aspect);

        let (jx, jy) = if cfg.jitter_aa {
            (halton_val(self.frame_idx + 1, 2), halton_val(self.frame_idx + 1, 3))
        } else {
            (0.0, 0.0)
        };
        let has_prev_i = if self.has_prev && self.prev_dims == (width, height) { 1i32 } else { 0i32 };
        let (pcam, pf_u, pr_u, pu_u, pihw, pihh, pjx, pjy) = if has_prev_i != 0 {
            self.prev_cam_state
        } else {
            (cam.pos, fwd_u, rgt_u, up_u, ihw, ihh, jx, jy)
        };
        let (w_i, h_i) = (width as i32, height as i32);
        let blk = (div_ceil(total, 128), 1, 1);
        let blk_256 = (div_ceil(total, 256), 1, 1);

        let t_total = Instant::now();
        if cfg.profile_stages {
            eng.sync()?;
        }

        // Stage 1: G-Buffer + Motion Vectors
        let t0 = Instant::now();
        unsafe {
            eng.stream.launch_builder(&k_gi.fn_gbuffer)
                .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.tri_shade).arg(&sc.mats).arg(&sc.env)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&fwd[0]).arg(&fwd[1]).arg(&fwd[2])
                .arg(&rgt[0]).arg(&rgt[1]).arg(&rgt[2])
                .arg(&up[0]).arg(&up[1]).arg(&up[2])
                .arg(&pcam[0]).arg(&pcam[1]).arg(&pcam[2])
                .arg(&pf_u[0]).arg(&pf_u[1]).arg(&pf_u[2])
                .arg(&pr_u[0]).arg(&pr_u[1]).arg(&pr_u[2])
                .arg(&pu_u[0]).arg(&pu_u[1]).arg(&pu_u[2])
                .arg(&pihw).arg(&pihh).arg(&jx).arg(&jy).arg(&pjx).arg(&pjy)
                .arg(&mut self.g_pos_t).arg(&mut self.g_norm_r).arg(&mut self.g_alb_sf)
                .arg(&mut self.g_emit).arg(&mut self.g_mat_id).arg(&mut self.g_motion)
                .arg(&w_i).arg(&h_i)
                .launch(LaunchConfig { grid_dim: blk, block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }
        if cfg.profile_stages {
            eng.sync()?;
        }
        let gbuf_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Stage 2: ReSTIR DI (or uniform 1-sample CDF NEE ablation)
        let t1 = Instant::now();
        let use_res_i = if cfg.use_restir { cfg.restir_mode.clamp(1, 4) as i32 } else { 0i32 };
        let sd1 = seed + (self.frame_idx as u64) * 31337;
        let sd2 = seed + (self.frame_idx as u64) * 65537 + 13;
        unsafe {
            eng.stream.launch_builder(&k_gi.fn_restir_init)
                .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.mats)
                .arg(&sc.emissives).arg(&sc.num_emissives).arg(&sc.env)
                .arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_alb_sf).arg(&self.g_mat_id).arg(&self.g_motion)
                .arg(&self.g_pos_t_prev).arg(&self.g_norm_r_prev).arg(&self.g_mat_id_prev)
                .arg(&self.res_a_prev).arg(&self.res_b_prev)
                .arg(&mut self.res_a_mid).arg(&mut self.res_b_mid)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&has_prev_i).arg(&use_res_i).arg(&sd1)
                .launch(LaunchConfig { grid_dim: blk, block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;

            eng.stream.launch_builder(&k_gi.fn_restir_spatial)
                .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.mats)
                .arg(&sc.emissives).arg(&sc.num_emissives).arg(&sc.env)
                .arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_alb_sf).arg(&self.g_mat_id)
                .arg(&self.res_a_mid).arg(&self.res_b_mid)
                .arg(&mut self.res_a_cur).arg(&mut self.res_b_cur)
                .arg(&mut self.irrad_raw)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&use_res_i).arg(&sd2)
                .launch(LaunchConfig { grid_dim: blk, block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }
        if cfg.profile_stages {
            eng.sync()?;
        }
        let restir_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // Stage 3: Online Hash-NRC Updates (when use_nrc enabled)
        let nrc_train_ms = if cfg.use_nrc && cfg.train_steps > 0 {
            self.step_online_train_opt(
                eng, k_gi, k_mc, sc, cam, aspect, cfg.train_steps, cfg.train_rays,
                cfg.lr, cfg.ema_decay, seed + (self.frame_idx as u64) * 99991, cfg.blind_zero, cfg.max_hash_levels,
                cfg.profile_stages,
            )?
        } else {
            0.0
        };

        // Stage 4 & Stage 5:
        // - For gi_mode == 0 (Zero-Indirect): SVGF denoises stochastic Direct ReSTIR first (no temporal lag on online Hash-NRC warmup),
        //   then Hash-NRC adds smooth deterministic indirect GI cleanly into denoised filt_b!
        // - For gi_mode == 1 (1-Bounce Hybrid): 1-bounce MC indirect + Hash-NRC tail goes BEFORE SVGF so SVGF denoises indirect noise!
        let gi_i = cfg.gi_mode as i32;
        let tot_i = total as i32;
        let bz_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let ml_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let sd3 = seed + (self.frame_idx as u64) * 19937 + 7;

        let (nrc_eval_ms, svgf_ms) = if cfg.gi_mode == 0 && cfg.use_svgf {
            let t4 = Instant::now();
            unsafe {
                eng.stream.launch_builder(&k_gi.fn_svgf_temporal)
                    .arg(&self.irrad_raw).arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id).arg(&self.g_motion)
                    .arg(&self.irrad_prev).arg(&self.moments_prev).arg(&self.hist_prev)
                    .arg(&self.g_pos_t_prev).arg(&self.g_norm_r_prev).arg(&self.g_mat_id_prev)
                    .arg(&mut self.irrad_accum).arg(&mut self.moments_accum).arg(&mut self.hist_len)
                    .arg(&w_i).arg(&h_i).arg(&has_prev_i)
                    .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

                eng.stream.launch_builder(&k_gi.fn_svgf_variance)
                    .arg(&self.irrad_accum).arg(&self.moments_accum).arg(&self.hist_len)
                    .arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id)
                    .arg(&mut self.filt_a).arg(&w_i).arg(&h_i)
                    .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

                for (p_idx, step_sz) in [1i32, 2, 4].into_iter().enumerate() {
                    if p_idx % 2 == 0 {
                        eng.stream.launch_builder(&k_gi.fn_svgf_atrous)
                            .arg(&self.filt_a).arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id)
                            .arg(&mut self.filt_b).arg(&w_i).arg(&h_i).arg(&step_sz)
                            .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    } else {
                        eng.stream.launch_builder(&k_gi.fn_svgf_atrous)
                            .arg(&self.filt_b).arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id)
                            .arg(&mut self.filt_a).arg(&w_i).arg(&h_i).arg(&step_sz)
                            .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                    }
                }
            }
            if cfg.profile_stages { eng.sync()?; }
            let s_ms = t4.elapsed().as_secs_f64() * 1000.0;

            let t3 = Instant::now();
            unsafe {
                eng.stream.launch_builder(&k_gi.fn_gi_query)
                    .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.tri_shade).arg(&sc.mats)
                    .arg(&sc.emissives).arg(&sc.num_emissives).arg(&sc.env)
                    .arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_alb_sf).arg(&self.g_mat_id)
                    .arg(&mut self.filt_b).arg(&mut self.q_geom).arg(&mut self.q_thru)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&gi_i).arg(&sd3)
                    .launch(LaunchConfig { grid_dim: blk, block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;

                if cfg.use_nrc {
                    eng.stream.launch_builder(&k_gi.fn_hash_eval_soa)
                        .arg(&self.q_geom).arg(&self.q_thru).arg(&self.params_ema).arg(&sc.world_box)
                        .arg(&mut self.filt_b).arg(&tot_i).arg(&bz_i).arg(&ml_i)
                        .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
                eng.stream.launch_builder(&k_gi.fn_svgf_remod)
                    .arg(&self.filt_b).arg(&self.g_pos_t).arg(&self.g_alb_sf).arg(&self.g_emit)
                    .arg(&mut self.hdr_dev).arg(&w_i).arg(&h_i)
                    .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
            eng.sync()?;
            (t3.elapsed().as_secs_f64() * 1000.0, s_ms)
        } else {
            let t3 = Instant::now();
            unsafe {
                eng.stream.launch_builder(&k_gi.fn_gi_query)
                    .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.tri_shade).arg(&sc.mats)
                    .arg(&sc.emissives).arg(&sc.num_emissives).arg(&sc.env)
                    .arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_alb_sf).arg(&self.g_mat_id)
                    .arg(&mut self.irrad_raw).arg(&mut self.q_geom).arg(&mut self.q_thru)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&gi_i).arg(&sd3)
                    .launch(LaunchConfig { grid_dim: blk, block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;

                if cfg.use_nrc {
                    eng.stream.launch_builder(&k_gi.fn_hash_eval_soa)
                        .arg(&self.q_geom).arg(&self.q_thru).arg(&self.params_ema).arg(&sc.world_box)
                        .arg(&mut self.irrad_raw).arg(&tot_i).arg(&bz_i).arg(&ml_i)
                        .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
            }
            if cfg.profile_stages { eng.sync()?; }
            let e_ms = t3.elapsed().as_secs_f64() * 1000.0;

            let t4 = Instant::now();
            unsafe {
                if cfg.use_svgf {
                    eng.stream.launch_builder(&k_gi.fn_svgf_temporal)
                        .arg(&self.irrad_raw).arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id).arg(&self.g_motion)
                        .arg(&self.irrad_prev).arg(&self.moments_prev).arg(&self.hist_prev)
                        .arg(&self.g_pos_t_prev).arg(&self.g_norm_r_prev).arg(&self.g_mat_id_prev)
                        .arg(&mut self.irrad_accum).arg(&mut self.moments_accum).arg(&mut self.hist_len)
                        .arg(&w_i).arg(&h_i).arg(&has_prev_i)
                        .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

                    eng.stream.launch_builder(&k_gi.fn_svgf_variance)
                        .arg(&self.irrad_accum).arg(&self.moments_accum).arg(&self.hist_len)
                        .arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id)
                        .arg(&mut self.filt_a).arg(&w_i).arg(&h_i)
                        .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;

                    for (p_idx, step_sz) in [1i32, 2, 4].into_iter().enumerate() {
                        if p_idx % 2 == 0 {
                            eng.stream.launch_builder(&k_gi.fn_svgf_atrous)
                                .arg(&self.filt_a).arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id)
                                .arg(&mut self.filt_b).arg(&w_i).arg(&h_i).arg(&step_sz)
                                .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                        } else {
                            eng.stream.launch_builder(&k_gi.fn_svgf_atrous)
                                .arg(&self.filt_b).arg(&self.g_pos_t).arg(&self.g_norm_r).arg(&self.g_mat_id)
                                .arg(&mut self.filt_a).arg(&w_i).arg(&h_i).arg(&step_sz)
                                .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                        }
                    }
                    eng.stream.launch_builder(&k_gi.fn_svgf_remod)
                        .arg(&self.filt_b).arg(&self.g_pos_t).arg(&self.g_alb_sf).arg(&self.g_emit)
                        .arg(&mut self.hdr_dev).arg(&w_i).arg(&h_i)
                        .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                } else {
                    eng.stream.launch_builder(&k_gi.fn_svgf_remod)
                        .arg(&self.irrad_raw).arg(&self.g_pos_t).arg(&self.g_alb_sf).arg(&self.g_emit)
                        .arg(&mut self.hdr_dev).arg(&w_i).arg(&h_i)
                        .launch(LaunchConfig { grid_dim: blk_256, block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
                }
            }
            eng.sync()?;
            (e_ms, t4.elapsed().as_secs_f64() * 1000.0)
        };
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        // Swap ping-pong temporal buffers (zero-copy!)
        std::mem::swap(&mut self.g_pos_t, &mut self.g_pos_t_prev);
        std::mem::swap(&mut self.g_norm_r, &mut self.g_norm_r_prev);
        std::mem::swap(&mut self.g_mat_id, &mut self.g_mat_id_prev);
        std::mem::swap(&mut self.res_a_cur, &mut self.res_a_prev);
        std::mem::swap(&mut self.res_b_cur, &mut self.res_b_prev);
        std::mem::swap(&mut self.irrad_accum, &mut self.irrad_prev);
        std::mem::swap(&mut self.moments_accum, &mut self.moments_prev);
        std::mem::swap(&mut self.hist_len, &mut self.hist_prev);
        self.prev_cam_state = (cam.pos, fwd_u, rgt_u, up_u, ihw, ihh, jx, jy);
        self.prev_dims = (width, height);
        self.has_prev = true;
        self.frame_idx += 1;

        let hdr = eng.stream.clone_dtoh(&self.hdr_dev.slice(0..total * 3))?;
        Ok(GameFrameResult { hdr, width, height, gbuf_ms, restir_ms, nrc_train_ms, nrc_eval_ms, svgf_ms, total_ms })
    }

    pub fn render_pure_mc(
        &mut self,
        eng: &CudaEngine,
        k_gi: &CudaGameGiKernels,
        sc: &CudaBvhScene,
        cam: &McCamera3D,
        width: usize,
        height: usize,
        spp: usize,
        max_bounces: usize,
        seed: u64,
    ) -> Result<(Vec<f32>, f64), DriverError> {
        let total = width * height;
        assert!(total <= self.max_pix);
        let aspect = (width as f32) / (height.max(1) as f32);
        let (fwd, rgt, up) = cam.basis(aspect);
        let (w_i, h_i, s_i, mb_i) = (width as i32, height as i32, spp.max(1) as i32, max_bounces as i32);

        eng.sync()?;
        let t0 = Instant::now();
        unsafe {
            eng.stream.launch_builder(&k_gi.fn_pure_mc)
                .arg(&sc.bvh_nodes).arg(&sc.tri_isect).arg(&sc.tri_shade).arg(&sc.mats)
                .arg(&sc.emissives).arg(&sc.num_emissives).arg(&sc.env)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&fwd[0]).arg(&fwd[1]).arg(&fwd[2])
                .arg(&rgt[0]).arg(&rgt[1]).arg(&rgt[2])
                .arg(&up[0]).arg(&up[1]).arg(&up[2])
                .arg(&mut self.hdr_dev).arg(&w_i).arg(&h_i).arg(&s_i).arg(&mb_i).arg(&seed)
                .launch(LaunchConfig { grid_dim: (div_ceil(total, 128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 })?;
        }
        eng.sync()?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let hdr = eng.stream.clone_dtoh(&self.hdr_dev.slice(0..total * 3))?;
        Ok((hdr, ms))
    }
}
