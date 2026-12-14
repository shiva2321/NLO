//! AAA Real-Time Neural Global Illumination Engine on Native Rust + CUDA `sm_86`.
//!
//! Combines:
//! - Two-Level TLAS/BLAS Instancing (`1M+` effective instanced triangles) + 2-Bone LBS BLAS Refit
//! - Bilinear GPU PBR Texture & Tangent-Space Normal-Map Atlas (`albedo, roughness, normal, metallic`)
//! - Exact Dynamic Object + Camera Motion Vectors (`prev_obj_to_world * local_hit`)
//! - `O(1)` Walker's Alias Table Spatiotemporal ReSTIR DI (with `O(log N)` CDF ablation toggle)
//! - Hardware `sm_86` FP16 Tensor-Core WMMA (`16x16x16`) Fused Hash-NRC (with FP32 scalar ablation toggle)
//! - Split-Lobe Half-Res Checkerboard Glossy GI (`gi_mode = 2`) + Dual Diffuse/Roughness-Adaptive Specular SVGF
//! - Optional Zero-Copy GPU RGBA8 Output Pointer for Vulkan `VK_KHR_external_memory_win32` Swapchain Viewer!

use crate::{div_ceil, CudaEngine};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use nlo_core::bvh_mesh::EnvSkyFog;
use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::{PackedTlasGpu, TlasScene};
use std::sync::Arc;
use std::time::Instant;

const TLAS_TRACE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tlas_trace.cubin"));
const HASH_NRC_WMMA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nrc_wmma.cubin"));
const HASH_NBSRF_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nbsrf.cubin"));
const SVGF_DUAL_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/svgf_dual.cubin"));

const QUERY_STRIDE: usize = 16;
const MAX_TRAIN_DEPTH: usize = 3;
const HASH_LEVELS: usize = 5;
const HASH_SIZE: usize = 32768;
const F_DIM: usize = 2;
pub const AAA_HASH_GRID_PARAMS: usize = HASH_LEVELS * HASH_SIZE * F_DIM; // 327680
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
pub const AAA_MLP_PARAMS: usize = OFF_B3 + OUT_DIM; // 3267
pub const AAA_TOTAL_PARAMS: usize = AAA_HASH_GRID_PARAMS + AAA_MLP_PARAMS; // 330947
const MLP_F16_WEIGHTS: usize = 3 * 1024; // 3072 halfs (u16)

// Dual-Head N-BSRF-V layout (shared 5-level hash grid + Head 1 Diff+Unc [3300] + Head 2 Spec+Unc [3300])
const NBSRF_DIFF_MLP_PARAMS: usize = 3300;
const NBSRF_SPEC_BASE: usize = AAA_HASH_GRID_PARAMS + NBSRF_DIFF_MLP_PARAMS; // 330980
const NBSRF_SPEC_MLP_PARAMS: usize = 3300;
const OFF_S_B3: usize = 3296;
pub const NBSRF_TOTAL_PARAMS: usize = NBSRF_SPEC_BASE + NBSRF_SPEC_MLP_PARAMS; // 334280
const NBSRF_F16_WEIGHTS: usize = 6 * 1024; // 6144 halfs

#[derive(Clone, Copy, Debug)]
pub struct AaaGiConfig {
    /// `0`: ZeroInd, `1`: Hyb1B, `2`: SplitLobe, `3`: ReSTIR GI, `4`: NbsrfAdaptive, `5`: NbsrfFullSpec, `6`: CV-NBSRF + PCSS Shadows.
    pub gi_mode: usize,
    pub use_restir: bool,
    pub restir_mode: usize,
    /// `true`: `O(1)` Walker's Alias Table; `false`: `O(log N)` CDF binary search (for ablation).
    pub use_alias_table: bool,
    /// `true`: Hardware `sm_86` FP16 Tensor-Core WMMA (`16x16x16`); `false`: FP32 scalar inference (for parity & speedup ablation).
    pub use_fp16_wmma: bool,
    /// `true`: Separate Diffuse + Roughness-Adaptive Specular SVGF; `false`: single combined SVGF (for ablation).
    pub dual_lobe: bool,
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
    pub exposure: f32,
    /// Uncertainty threshold for N-BSRF adaptive specular ray allocation (`gi_mode == 4`), or random drop probability when `unc_mode == 2`.
    pub tau_unc: f32,
    /// `0`: learned aleatoric uncertainty gate (`sigma_spec < tau_unc`); `2`: random ray-dropping null control at probability `tau_unc`.
    pub unc_mode: usize,
}

impl Default for AaaGiConfig {
    fn default() -> Self {
        Self {
            gi_mode: 2, // SplitLobe default (4 = NbsrfAdaptive)
            use_restir: true,
            restir_mode: 1,
            use_alias_table: true,
            use_fp16_wmma: true,
            dual_lobe: true,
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
            exposure: 1.0,
            tau_unc: 0.35,
            unc_mode: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AaaFrameResult {
    pub hdr: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub gbuf_ms: f64,
    pub restir_ms: f64,
    pub nrc_train_ms: f64,
    pub nrc_eval_ms: f64,
    pub svgf_ms: f64,
    pub total_ms: f64,
    pub glossy_rays_skipped: u32,
    pub glossy_rays_traced: u32,
    pub diffuse_rays_skipped: u32,
    pub diffuse_rays_traced: u32,
}

pub struct CudaAaaGiKernels {
    _mod_tlas: Arc<CudaModule>,
    _mod_wmma: Arc<CudaModule>,
    _mod_nbsrf: Arc<CudaModule>,
    _mod_svgf: Arc<CudaModule>,
    fn_gbuffer: CudaFunction,
    fn_restir_init: CudaFunction,
    fn_restir_spatial: CudaFunction,
    fn_gi_query: CudaFunction,
    fn_collect_train: CudaFunction,
    fn_pure_mc: CudaFunction,
    fn_restir_gi_init: CudaFunction,
    fn_restir_gi_spatial: CudaFunction,
    // Wavefront Vulkan HW RT bridge kernels
    fn_hwrt_shade_gbuf: CudaFunction,
    fn_hwrt_restir_init_emit: CudaFunction,
    fn_hwrt_restir_init_finish: CudaFunction,
    fn_hwrt_restir_spatial_emit: CudaFunction,
    fn_hwrt_restir_spatial_finish: CudaFunction,
    fn_hwrt_gi_emit_spec: CudaFunction,
    fn_hwrt_gi_finish_spec: CudaFunction,
    // EXP_016: Dedicated Sun Blocker Shadow + Control-Variate CV-NBSRF
    fn_sun_shadow_sw: CudaFunction,
    fn_sun_shadow_emit: CudaFunction,
    fn_sun_shadow_finish: CudaFunction,
    fn_trace_batch_sw: CudaFunction,
    fn_cv_emit_rays: CudaFunction,
    fn_cv_shade_hits: CudaFunction,
    // Single-Head NRC (WMMA + FP32)
    fn_sync_f16: CudaFunction,
    fn_eval_wmma: CudaFunction,
    fn_eval_fp32: CudaFunction,
    fn_eval_tail_wmma: CudaFunction,
    fn_backup_targets: CudaFunction,
    fn_train_fused_wmma: CudaFunction,
    fn_adamw_ema: CudaFunction,
    // Dual-Head N-BSRF (WMMA train + FP32 register inference + Uncertainty Pre-Pass)
    fn_nb_sync_f16: CudaFunction,
    fn_nb_pre_spec_unc: CudaFunction,
    fn_nb_pre_dual_unc: CudaFunction,
    fn_nb_eval_diff: CudaFunction,
    fn_nb_eval_bounce: CudaFunction,
    fn_nb_eval_cv_bounce: CudaFunction,
    fn_nb_eval_tail: CudaFunction,
    fn_nb_train_head_wmma: CudaFunction,
    fn_nb_adamw_ema: CudaFunction,
    // Dual SVGF + PCSS Direct Shadow + Vol Smooth
    fn_spec_cb_recon: CudaFunction,
    fn_dual_temporal: CudaFunction,
    fn_dual_variance: CudaFunction,
    fn_diff_atrous: CudaFunction,
    fn_spec_atrous: CudaFunction,
    fn_direct_shadow_atrous: CudaFunction,
    fn_vol_smooth: CudaFunction,
    fn_dual_composite: CudaFunction,
}

impl CudaAaaGiKernels {
    pub fn new(eng: &CudaEngine) -> Result<Self, DriverError> {
        let mod_tlas = eng.ctx.load_module(Ptx::from_binary(TLAS_TRACE_CUBIN.to_vec()))?;
        let mod_wmma = eng.ctx.load_module(Ptx::from_binary(HASH_NRC_WMMA_CUBIN.to_vec()))?;
        let mod_nbsrf = eng.ctx.load_module(Ptx::from_binary(HASH_NBSRF_CUBIN.to_vec()))?;
        let mod_svgf = eng.ctx.load_module(Ptx::from_binary(SVGF_DUAL_CUBIN.to_vec()))?;
        Ok(Self {
            fn_gbuffer: mod_tlas.load_function("tlas_gbuffer_kernel")?,
            fn_restir_init: mod_tlas.load_function("tlas_restir_initial_kernel")?,
            fn_restir_spatial: mod_tlas.load_function("tlas_restir_spatial_kernel")?,
            fn_gi_query: mod_tlas.load_function("tlas_gi_query_kernel")?,
            fn_collect_train: mod_tlas.load_function("tlas_collect_train_paths_kernel")?,
            fn_pure_mc: mod_tlas.load_function("tlas_pure_mc_kernel")?,
            fn_restir_gi_init: mod_tlas.load_function("tlas_restir_gi_initial_kernel")?,
            fn_restir_gi_spatial: mod_tlas.load_function("tlas_restir_gi_spatial_kernel")?,
            fn_hwrt_shade_gbuf: mod_tlas.load_function("tlas_shade_gbuffer_from_hwrt_kernel")?,
            fn_hwrt_restir_init_emit: mod_tlas.load_function("tlas_restir_initial_emit_rays_kernel")?,
            fn_hwrt_restir_init_finish: mod_tlas.load_function("tlas_restir_initial_finish_kernel")?,
            fn_hwrt_restir_spatial_emit: mod_tlas.load_function("tlas_restir_spatial_emit_rays_kernel")?,
            fn_hwrt_restir_spatial_finish: mod_tlas.load_function("tlas_restir_spatial_finish_kernel")?,
            fn_hwrt_gi_emit_spec: mod_tlas.load_function("tlas_gi_emit_spec_rays_kernel")?,
            fn_hwrt_gi_finish_spec: mod_tlas.load_function("tlas_gi_finish_spec_rays_kernel")?,
            fn_sun_shadow_sw: mod_tlas.load_function("tlas_sun_shadow_sw_kernel")?,
            fn_sun_shadow_emit: mod_tlas.load_function("tlas_sun_shadow_emit_rays_kernel")?,
            fn_sun_shadow_finish: mod_tlas.load_function("tlas_sun_shadow_finish_kernel")?,
            fn_trace_batch_sw: mod_tlas.load_function("tlas_trace_batch_sw_kernel")?,
            fn_cv_emit_rays: mod_tlas.load_function("tlas_cv_emit_rays_kernel")?,
            fn_cv_shade_hits: mod_tlas.load_function("tlas_cv_shade_hits_kernel")?,
            fn_sync_f16: mod_wmma.load_function("hash_nrc_sync_fp16_weights_kernel")?,
            fn_eval_wmma: mod_wmma.load_function("hash_nrc_eval_wmma_kernel")?,
            fn_eval_fp32: mod_wmma.load_function("hash_nrc_eval_fp32_kernel")?,
            fn_eval_tail_wmma: mod_wmma.load_function("hash_nrc_eval_tail_wmma_kernel")?,
            fn_backup_targets: mod_wmma.load_function("hash_nrc_backup_targets_kernel")?,
            fn_train_fused_wmma: mod_wmma.load_function("hash_nrc_train_fused_wmma_kernel")?,
            fn_adamw_ema: mod_wmma.load_function("hash_nrc_adamw_ema_step_kernel")?,
            fn_nb_sync_f16: mod_nbsrf.load_function("hash_nbsrf_sync_fp16_kernel")?,
            fn_nb_pre_spec_unc: mod_nbsrf.load_function("hash_nbsrf_pre_spec_unc_kernel")?,
            fn_nb_pre_dual_unc: mod_nbsrf.load_function("hash_nbsrf_pre_dual_unc_kernel")?,
            fn_nb_eval_diff: mod_nbsrf.load_function("hash_nbsrf_eval_diff_kernel")?,
            fn_nb_eval_bounce: mod_nbsrf.load_function("hash_nbsrf_eval_bounce_kernel")?,
            fn_nb_eval_cv_bounce: mod_nbsrf.load_function("hash_nbsrf_eval_cv_bounce_kernel")?,
            fn_nb_eval_tail: mod_nbsrf.load_function("hash_nbsrf_eval_tail_kernel")?,
            fn_nb_train_head_wmma: mod_nbsrf.load_function("hash_nbsrf_train_head_wmma_kernel")?,
            fn_nb_adamw_ema: mod_nbsrf.load_function("hash_nbsrf_adamw_ema_step_kernel")?,
            fn_spec_cb_recon: mod_svgf.load_function("svgf_spec_cb_reconstruct_kernel")?,
            fn_dual_temporal: mod_svgf.load_function("svgf_dual_temporal_kernel")?,
            fn_dual_variance: mod_svgf.load_function("svgf_dual_variance_kernel")?,
            fn_diff_atrous: mod_svgf.load_function("svgf_diff_atrous_kernel")?,
            fn_spec_atrous: mod_svgf.load_function("svgf_spec_atrous_kernel")?,
            fn_direct_shadow_atrous: mod_svgf.load_function("svgf_direct_shadow_atrous_kernel")?,
            fn_vol_smooth: mod_svgf.load_function("svgf_vol_smooth_kernel")?,
            fn_dual_composite: mod_svgf.load_function("svgf_dual_composite_kernel")?,
            _mod_tlas: mod_tlas,
            _mod_wmma: mod_wmma,
            _mod_nbsrf: mod_nbsrf,
            _mod_svgf: mod_svgf,
        })
    }
}

fn pack_env_aaa(e: &EnvSkyFog) -> [f32; 18] {
    [
        e.sun_dir[0],
        e.sun_dir[1],
        e.sun_dir[2],
        e.sun_cos_half,
        e.sun_rad[0],
        e.sun_rad[1],
        e.sun_rad[2],
        e.fog_sigma_t,
        e.sky_horizon[0],
        e.sky_horizon[1],
        e.sky_horizon[2],
        e.sky_zenith[0],
        e.sky_zenith[1],
        e.sky_zenith[2],
        e.fog_g,
        e.fog_sigma_s[0],
        e.fog_sigma_s[1],
        e.fog_sigma_s[2],
    ]
}

fn halton(mut idx: usize, base: usize) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let bf = base as f32;
    while idx > 0 {
        f /= bf;
        r += f * (idx % base) as f32;
        idx /= base;
    }
    r
}

fn init_hash_nrc_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; AAA_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0x9E3779B97F4A7C15);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..AAA_HASH_GRID_PARAMS {
        p[i] = next_u() * 2e-3;
    }
    let scale_h = (2.0f32 / H_DIM as f32).sqrt();
    for i in 0..(H_DIM * IN_DIM) {
        p[AAA_HASH_GRID_PARAMS + OFF_W0 + i] = next_u() * 2.0 * scale_h * 0.7;
    }
    for i in 0..(H_DIM * H_DIM) {
        p[AAA_HASH_GRID_PARAMS + OFF_W1 + i] = next_u() * 2.0 * scale_h * 0.7;
        p[AAA_HASH_GRID_PARAMS + OFF_W2 + i] = next_u() * 2.0 * scale_h * 0.7;
    }
    for i in 0..(OUT_DIM * H_DIM) {
        p[AAA_HASH_GRID_PARAMS + OFF_W3 + i] = next_u() * 0.15;
    }
    for c in 0..OUT_DIM {
        p[AAA_HASH_GRID_PARAMS + OFF_B3 + c] = -2.5;
    }
    p
}

fn init_nbsrf_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; NBSRF_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0xD6E8FEB86659FD93);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..AAA_HASH_GRID_PARAMS {
        p[i] = next_u() * 2e-3;
    }
    let scale_h = (2.0f32 / H_DIM as f32).sqrt();
    // Head 1 (Diffuse + Aleatoric Diffuse Uncertainty, OUT=4)
    for i in 0..(H_DIM * IN_DIM) {
        p[AAA_HASH_GRID_PARAMS + OFF_W0 + i] = next_u() * 2.0 * scale_h * 0.7;
    }
    for i in 0..(H_DIM * H_DIM) {
        p[AAA_HASH_GRID_PARAMS + OFF_W1 + i] = next_u() * 2.0 * scale_h * 0.7;
        p[AAA_HASH_GRID_PARAMS + OFF_W2 + i] = next_u() * 2.0 * scale_h * 0.7;
    }
    for i in 0..(4 * H_DIM) {
        p[AAA_HASH_GRID_PARAMS + OFF_W3 + i] = next_u() * 0.15;
    }
    for c in 0..3 {
        p[AAA_HASH_GRID_PARAMS + OFF_S_B3 + c] = -2.5;
    }
    p[AAA_HASH_GRID_PARAMS + OFF_S_B3 + 3] = -0.3;
    // Head 2 (Specular + Uncertainty, OUT=4)
    for i in 0..(H_DIM * IN_DIM) {
        p[NBSRF_SPEC_BASE + OFF_W0 + i] = next_u() * 2.0 * scale_h * 0.7;
    }
    for i in 0..(H_DIM * H_DIM) {
        p[NBSRF_SPEC_BASE + OFF_W1 + i] = next_u() * 2.0 * scale_h * 0.7;
        p[NBSRF_SPEC_BASE + OFF_W2 + i] = next_u() * 2.0 * scale_h * 0.7;
    }
    for i in 0..(4 * H_DIM) {
        p[NBSRF_SPEC_BASE + OFF_W3 + i] = next_u() * 0.15;
    }
    for c in 0..3 {
        p[NBSRF_SPEC_BASE + OFF_S_B3 + c] = -2.5;
    }
    // Initialize sigma_spec bias slightly positive (softplus(-0.3) ≈ 0.55) so cold-start traces rays until confident!
    p[NBSRF_SPEC_BASE + OFF_S_B3 + 3] = -0.3;
    p
}

#[inline]
fn cam_basis(cam: &McCamera3D, w: usize, h: usize) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3], f32, f32) {
    let fx = cam.look_at[0] - cam.pos[0];
    let fy = cam.look_at[1] - cam.pos[1];
    let fz = cam.look_at[2] - cam.pos[2];
    let fl = (fx * fx + fy * fy + fz * fz).sqrt().max(1e-6);
    let fu = [fx / fl, fy / fl, fz / fl];
    let up = [0.0f32, 1.0, 0.0];
    let rx = fu[1] * up[2] - fu[2] * up[1];
    let ry = fu[2] * up[0] - fu[0] * up[2];
    let rz = fu[0] * up[1] - fu[1] * up[0];
    let rl = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
    let ru = [rx / rl, ry / rl, rz / rl];
    let uu = [
        ru[1] * fu[2] - ru[2] * fu[1],
        ru[2] * fu[0] - ru[0] * fu[2],
        ru[0] * fu[1] - ru[1] * fu[0],
    ];
    let half_h = (cam.fov_deg.to_radians() * 0.5).tan();
    let half_w = half_h * (w as f32 / h as f32);
    let r_scaled = [ru[0] * half_w, ru[1] * half_w, ru[2] * half_w];
    let u_scaled = [uu[0] * half_h, uu[1] * half_h, uu[2] * half_h];
    (fu, r_scaled, u_scaled, fu, ru, uu, 1.0 / half_w, 1.0 / half_h)
}

pub struct CudaAaaGiWorkspace {
    pub width: usize,
    pub height: usize,
    pub num_emissives: usize,
    pub num_textures: usize,
    pub effective_instanced_tris: usize,
    pub unique_blas_tris: usize,
    pub frame_idx: usize,
    pub adam_step: usize,

    // TLAS / BLAS / PBR Texture Atlas
    d_tlas_nodes: CudaSlice<f32>,
    d_tlas_instances: CudaSlice<f32>,
    d_blas_nodes: CudaSlice<f32>,
    d_blas_tri_isect: CudaSlice<f32>,
    d_blas_tri_shade: CudaSlice<f32>,
    d_mats: CudaSlice<f32>,
    d_emissives: CudaSlice<f32>,
    d_emissive_alias: CudaSlice<f32>,
    d_atlas_ar: CudaSlice<u32>,
    d_atlas_nm: CudaSlice<u32>,
    d_env: CudaSlice<f32>,
    d_world_box: CudaSlice<f32>,

    // Double-buffered G-Buffer + Dynamic Motion Vectors
    d_g_pos_t: [CudaSlice<f32>; 2],
    d_g_norm_r: [CudaSlice<f32>; 2],
    d_g_diff_alb: CudaSlice<f32>,
    d_g_spec_alb: CudaSlice<f32>,
    d_g_emit: CudaSlice<f32>,
    d_g_mat_id: [CudaSlice<u32>; 2],
    d_g_motion: CudaSlice<f32>,

    // ReSTIR DI reservoirs
    d_res_a: [CudaSlice<f32>; 2],
    d_res_b: [CudaSlice<f32>; 2],
    d_res_a_mid: CudaSlice<f32>,
    d_res_b_mid: CudaSlice<f32>,

    // Spatiotemporal ReSTIR GI baseline reservoirs (gi_mode == 3)
    d_gi_a: [CudaSlice<f32>; 2],
    d_gi_b: [CudaSlice<f32>; 2],
    d_gi_c: [CudaSlice<f32>; 2],
    d_gi_a_mid: CudaSlice<f32>,
    d_gi_b_mid: CudaSlice<f32>,
    d_gi_c_mid: CudaSlice<f32>,

    // Split Diffuse + Specular Irradiance & Dual SVGF History
    d_diff_raw: CudaSlice<f32>,
    d_spec_raw: CudaSlice<f32>,
    d_spec_filled: CudaSlice<f32>,
    d_diff_hist_ir: [CudaSlice<f32>; 2],
    d_diff_mom: [CudaSlice<f32>; 2],
    d_diff_hlen: [CudaSlice<f32>; 2],
    d_spec_hist_ir: [CudaSlice<f32>; 2],
    d_spec_mom: [CudaSlice<f32>; 2],
    d_spec_hlen: [CudaSlice<f32>; 2],
    d_ping: CudaSlice<f32>,
    d_pong: CudaSlice<f32>,
    d_sping: CudaSlice<f32>,
    d_spong: CudaSlice<f32>,
    d_out_rgb: CudaSlice<f32>,

    // Hash-NRC / N-BSRF Query SoA (full-res diff + compact half-res spec)
    d_q_diff_geom: CudaSlice<f32>,
    d_q_diff_thru: CudaSlice<f32>,
    d_q_spec_geom: CudaSlice<f32>,
    d_q_spec_thru: CudaSlice<f32>,
    d_q_spec_pix_map: CudaSlice<i32>,
    d_spec_ray_w_pdf: CudaSlice<f32>, // Wavefront HW RT glossy bounce weights
    pub half_total: usize,

    // Single-Head Hash-NRC Online Training & FP16 WMMA Weight Buffers
    max_train_rays: usize,
    max_train_rows: usize,
    d_params: CudaSlice<f32>,
    d_params_ema: CudaSlice<f32>,
    d_mlp_f16_t: CudaSlice<u16>,
    d_mlp_f16_nt: CudaSlice<u16>,
    d_mlp_ema_f16_t: CudaSlice<u16>,
    d_mlp_ema_f16_nt: CudaSlice<u16>,
    d_m: CudaSlice<f32>,
    d_v: CudaSlice<f32>,
    d_grads: CudaSlice<f32>,
    d_loss_acc: CudaSlice<f32>,

    // Dual-Head N-BSRF Online Training, FP16 WMMA Weight Buffers, & Specular Uncertainty Gate
    pub nb_adam_step: usize,
    d_nb_params: CudaSlice<f32>,
    d_nb_params_ema: CudaSlice<f32>,
    d_nb_f16_t: CudaSlice<u16>,
    d_nb_f16_nt: CudaSlice<u16>,
    d_nb_m: CudaSlice<f32>,
    d_nb_v: CudaSlice<f32>,
    d_nb_grads: CudaSlice<f32>,
    d_nbsrf_diff_pred_unc: CudaSlice<f32>, // total * 4: (L_diff.r, g, b, sigma_diff)
    d_nbsrf_spec_pred_unc: CudaSlice<f32>, // total * 4: (L_spec.r, g, b, sigma_spec)
    d_adaptive_stats: CudaSlice<u32>,      // [0]=skipped_spec, [1]=traced_spec, [2]=skipped_diff, [3]=traced_diff

    // EXP_016: Dedicated Sun Blocker + PCSS Direct Filter + CV-NBSRF Queues
    d_sun_vis: CudaSlice<f32>,
    d_direct_diff: CudaSlice<f32>,
    d_direct_ping: CudaSlice<f32>,
    d_direct_pong: CudaSlice<f32>,
    d_vol_shaft: CudaSlice<f32>,
    d_vol_smooth: CudaSlice<f32>,
    max_cv_rays: usize,
    d_cv_meta_w_p: CudaSlice<f32>,
    d_cv_lhat_pdf: CudaSlice<f32>,
    d_cv_pix_kind: CudaSlice<i32>,
    d_cv_count: CudaSlice<i32>,
    d_q_cv_geom: CudaSlice<f32>,
    d_q_cv_thru: CudaSlice<f32>,
    d_sw_ray_in: CudaSlice<f32>,
    d_sw_hit_out: CudaSlice<f32>,

    d_step_geom: CudaSlice<f32>,
    d_step_dw: CudaSlice<f32>,
    d_tail_geom: CudaSlice<f32>,
    d_tail_raw3: CudaSlice<f32>,
    d_tr_geom: CudaSlice<f32>,
    d_tr_tgt: CudaSlice<f32>,
    d_tr_count: CudaSlice<i32>,

    prev_cam: Option<McCamera3D>,
    prev_jitter: (f32, f32),
}

impl CudaAaaGiWorkspace {
    pub fn new(
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        scene: &TlasScene,
        width: usize,
        height: usize,
        seed: u64,
    ) -> Result<Self, DriverError> {
        let packed = scene.pack_gpu();
        let st = &eng.stream;
        let total = width * height;
        let half_w = (width + 1) / 2;
        let half_total = height * half_w;

        let upload_nonempty = |v: &[f32]| -> Result<CudaSlice<f32>, DriverError> {
            if v.is_empty() {
                st.alloc_zeros::<f32>(16)
            } else {
                st.clone_htod(v)
            }
        };

        let mut world_box = [0.0f32; 6];
        for k in 0..3 {
            let lo = packed.world_bmin[k] - 0.05;
            let hi = packed.world_bmax[k] + 0.05;
            world_box[k] = lo;
            world_box[k + 3] = 1.0 / (hi - lo).max(1e-3);
        }

        let init_p = init_hash_nrc_params(seed);
        let d_params = st.clone_htod(&init_p)?;
        let d_params_ema = st.clone_htod(&init_p)?;
        let mut d_mlp_f16_t = st.alloc_zeros::<u16>(MLP_F16_WEIGHTS)?;
        let mut d_mlp_f16_nt = st.alloc_zeros::<u16>(MLP_F16_WEIGHTS)?;
        let mut d_mlp_ema_f16_t = st.alloc_zeros::<u16>(MLP_F16_WEIGHTS)?;
        let mut d_mlp_ema_f16_nt = st.alloc_zeros::<u16>(MLP_F16_WEIGHTS)?;

        let init_nb = init_nbsrf_params(seed);
        let d_nb_params = st.clone_htod(&init_nb)?;
        let d_nb_params_ema = st.clone_htod(&init_nb)?;
        let mut d_nb_f16_t = st.alloc_zeros::<u16>(NBSRF_F16_WEIGHTS)?;
        let mut d_nb_f16_nt = st.alloc_zeros::<u16>(NBSRF_F16_WEIGHTS)?;

        // Sync initial FP16 transposed weights for WMMA immediately
        let cfg_f16 = LaunchConfig {
            grid_dim: (div_ceil(MLP_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_nb_f16 = LaunchConfig {
            grid_dim: (div_ceil(NBSRF_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_sync_f16);
            b.arg(&d_params).arg(&mut d_mlp_f16_t).arg(&mut d_mlp_f16_nt);
            b.launch(cfg_f16)?;
            let mut b2 = st.launch_builder(&kernels.fn_sync_f16);
            b2.arg(&d_params_ema).arg(&mut d_mlp_ema_f16_t).arg(&mut d_mlp_ema_f16_nt);
            b2.launch(cfg_f16)?;
            let mut b3 = st.launch_builder(&kernels.fn_nb_sync_f16);
            b3.arg(&d_nb_params).arg(&mut d_nb_f16_t).arg(&mut d_nb_f16_nt);
            b3.launch(cfg_nb_f16)?;
        }

        let max_train_rays = 4096usize;
        let max_train_rows = max_train_rays * MAX_TRAIN_DEPTH;

        Ok(Self {
            width,
            height,
            num_emissives: packed.num_emissives,
            num_textures: scene.atlas.num_textures,
            effective_instanced_tris: packed.effective_instanced_tris,
            unique_blas_tris: packed.num_blas_tris,
            frame_idx: 0,
            adam_step: 0,

            d_tlas_nodes: upload_nonempty(&packed.tlas_nodes_f32)?,
            d_tlas_instances: upload_nonempty(&packed.tlas_instances_f32)?,
            d_blas_nodes: upload_nonempty(&packed.blas_nodes_f32)?,
            d_blas_tri_isect: upload_nonempty(&packed.blas_tri_isect_f32)?,
            d_blas_tri_shade: upload_nonempty(&packed.blas_tri_shade_f32)?,
            d_mats: upload_nonempty(&packed.materials_f32)?,
            d_emissives: upload_nonempty(&packed.emissives_f32)?,
            d_emissive_alias: upload_nonempty(&packed.emissive_alias_f32)?,
            d_atlas_ar: st.clone_htod(&scene.atlas.albedo_rough_rgba8)?,
            d_atlas_nm: st.clone_htod(&scene.atlas.normal_metal_rgba8)?,
            d_env: st.clone_htod(&pack_env_aaa(&scene.env))?,
            d_world_box: st.clone_htod(&world_box)?,

            d_g_pos_t: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_g_norm_r: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_g_diff_alb: st.alloc_zeros::<f32>(total * 4)?,
            d_g_spec_alb: st.alloc_zeros::<f32>(total * 4)?,
            d_g_emit: st.alloc_zeros::<f32>(total * 4)?,
            d_g_mat_id: [st.alloc_zeros::<u32>(total)?, st.alloc_zeros::<u32>(total)?],
            d_g_motion: st.alloc_zeros::<f32>(total * 2)?,

            d_res_a: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_res_b: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_res_a_mid: st.alloc_zeros::<f32>(total * 4)?,
            d_res_b_mid: st.alloc_zeros::<f32>(total * 4)?,

            d_gi_a: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_gi_b: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_gi_c: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_gi_a_mid: st.alloc_zeros::<f32>(total * 4)?,
            d_gi_b_mid: st.alloc_zeros::<f32>(total * 4)?,
            d_gi_c_mid: st.alloc_zeros::<f32>(total * 4)?,

            d_diff_raw: st.alloc_zeros::<f32>(total * 4)?,
            d_spec_raw: st.alloc_zeros::<f32>(total * 4)?,
            d_spec_filled: st.alloc_zeros::<f32>(total * 4)?,
            d_diff_hist_ir: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_diff_mom: [st.alloc_zeros::<f32>(total * 2)?, st.alloc_zeros::<f32>(total * 2)?],
            d_diff_hlen: [st.alloc_zeros::<f32>(total)?, st.alloc_zeros::<f32>(total)?],
            d_spec_hist_ir: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_spec_mom: [st.alloc_zeros::<f32>(total * 2)?, st.alloc_zeros::<f32>(total * 2)?],
            d_spec_hlen: [st.alloc_zeros::<f32>(total)?, st.alloc_zeros::<f32>(total)?],
            d_ping: st.alloc_zeros::<f32>(total * 4)?,
            d_pong: st.alloc_zeros::<f32>(total * 4)?,
            d_sping: st.alloc_zeros::<f32>(total * 4)?,
            d_spong: st.alloc_zeros::<f32>(total * 4)?,
            d_out_rgb: st.alloc_zeros::<f32>(total * 3)?,

            d_q_diff_geom: st.alloc_zeros::<f32>(total * QUERY_STRIDE)?,
            d_q_diff_thru: st.alloc_zeros::<f32>(total * 3)?,
            d_q_spec_geom: st.alloc_zeros::<f32>(half_total * QUERY_STRIDE)?,
            d_q_spec_thru: st.alloc_zeros::<f32>(half_total * 3)?,
            d_q_spec_pix_map: st.alloc_zeros::<i32>(half_total)?,
            d_spec_ray_w_pdf: st.alloc_zeros::<f32>(half_total * 4)?,
            half_total,

            max_train_rays,
            max_train_rows,
            d_params,
            d_params_ema,
            d_mlp_f16_t,
            d_mlp_f16_nt,
            d_mlp_ema_f16_t,
            d_mlp_ema_f16_nt,
            d_m: st.alloc_zeros::<f32>(AAA_TOTAL_PARAMS)?,
            d_v: st.alloc_zeros::<f32>(AAA_TOTAL_PARAMS)?,
            d_grads: st.alloc_zeros::<f32>(AAA_TOTAL_PARAMS)?,
            d_loss_acc: st.alloc_zeros::<f32>(1)?,

            nb_adam_step: 0,
            d_nb_params,
            d_nb_params_ema,
            d_nb_f16_t,
            d_nb_f16_nt,
            d_nb_m: st.alloc_zeros::<f32>(NBSRF_TOTAL_PARAMS)?,
            d_nb_v: st.alloc_zeros::<f32>(NBSRF_TOTAL_PARAMS)?,
            d_nb_grads: st.alloc_zeros::<f32>(NBSRF_TOTAL_PARAMS)?,
            d_nbsrf_diff_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_nbsrf_spec_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_adaptive_stats: st.alloc_zeros::<u32>(4)?,

            d_sun_vis: st.alloc_zeros::<f32>(total * 4)?,
            d_direct_diff: st.alloc_zeros::<f32>(total * 4)?,
            d_direct_ping: st.alloc_zeros::<f32>(total * 4)?,
            d_direct_pong: st.alloc_zeros::<f32>(total * 4)?,
            d_vol_shaft: st.alloc_zeros::<f32>(total * 4)?,
            d_vol_smooth: st.alloc_zeros::<f32>(total * 4)?,
            max_cv_rays: total * 2,
            d_cv_meta_w_p: st.alloc_zeros::<f32>(total * 2 * 4)?,
            d_cv_lhat_pdf: st.alloc_zeros::<f32>(total * 2 * 4)?,
            d_cv_pix_kind: st.alloc_zeros::<i32>(total * 2)?,
            d_cv_count: st.alloc_zeros::<i32>(1)?,
            d_q_cv_geom: st.alloc_zeros::<f32>(total * 2 * QUERY_STRIDE)?,
            d_q_cv_thru: st.alloc_zeros::<f32>(total * 2 * 3)?,
            d_sw_ray_in: st.alloc_zeros::<f32>(total * 2 * 8)?,
            d_sw_hit_out: st.alloc_zeros::<f32>(total * 2 * 8)?,

            d_step_geom: st.alloc_zeros::<f32>(max_train_rays * MAX_TRAIN_DEPTH * QUERY_STRIDE)?,
            d_step_dw: st.alloc_zeros::<f32>(max_train_rays * MAX_TRAIN_DEPTH * 6)?,
            d_tail_geom: st.alloc_zeros::<f32>(max_train_rays * QUERY_STRIDE)?,
            d_tail_raw3: st.alloc_zeros::<f32>(max_train_rays * 3)?,
            d_tr_geom: st.alloc_zeros::<f32>(max_train_rows * QUERY_STRIDE)?,
            d_tr_tgt: st.alloc_zeros::<f32>(max_train_rows * 3)?,
            d_tr_count: st.alloc_zeros::<i32>(1)?,

            prev_cam: None,
            prev_jitter: (0.0, 0.0),
        })
    }

    /// Re-upload updated TLAS, skinned BLAS vertices/AABBs, materials, env, and Walker alias table (fast per-frame dynamic update!).
    pub fn upload_dynamic_scene(&mut self, eng: &CudaEngine, scene: &TlasScene) -> Result<(), DriverError> {
        let packed: PackedTlasGpu = scene.pack_gpu();
        let st = &eng.stream;
        let up = |dst: &mut CudaSlice<f32>, src: &[f32]| -> Result<(), DriverError> {
            if src.is_empty() {
                return Ok(());
            }
            if dst.len() == src.len() {
                st.memcpy_htod(src, dst)
            } else {
                *dst = st.clone_htod(src)?;
                Ok(())
            }
        };
        up(&mut self.d_tlas_nodes, &packed.tlas_nodes_f32)?;
        up(&mut self.d_tlas_instances, &packed.tlas_instances_f32)?;
        up(&mut self.d_blas_nodes, &packed.blas_nodes_f32)?;
        up(&mut self.d_blas_tri_isect, &packed.blas_tri_isect_f32)?;
        up(&mut self.d_blas_tri_shade, &packed.blas_tri_shade_f32)?;
        up(&mut self.d_mats, &packed.materials_f32)?;
        up(&mut self.d_emissives, &packed.emissives_f32)?;
        up(&mut self.d_emissive_alias, &packed.emissive_alias_f32)?;
        self.num_emissives = packed.num_emissives;
        self.effective_instanced_tris = packed.effective_instanced_tris;
        let env_arr = pack_env_aaa(&scene.env);
        st.memcpy_htod(&env_arr, &mut self.d_env)?;
        Ok(())
    }

    pub fn update_env(&mut self, eng: &CudaEngine, env: &EnvSkyFog) -> Result<(), DriverError> {
        let env_arr = pack_env_aaa(env);
        eng.stream.memcpy_htod(&env_arr, &mut self.d_env)
    }

    pub fn reset_temporal(&mut self) {
        self.prev_cam = None;
        self.frame_idx = 0;
    }

    pub fn reset_cache(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, seed: u64) -> Result<(), DriverError> {
        let init_p = init_hash_nrc_params(seed);
        let init_nb = init_nbsrf_params(seed);
        let st = &eng.stream;
        st.memcpy_htod(&init_p, &mut self.d_params)?;
        st.memcpy_htod(&init_p, &mut self.d_params_ema)?;
        st.memset_zeros(&mut self.d_m)?;
        st.memset_zeros(&mut self.d_v)?;
        self.adam_step = 0;

        st.memcpy_htod(&init_nb, &mut self.d_nb_params)?;
        st.memcpy_htod(&init_nb, &mut self.d_nb_params_ema)?;
        st.memset_zeros(&mut self.d_nb_m)?;
        st.memset_zeros(&mut self.d_nb_v)?;
        self.nb_adam_step = 0;

        let cfg_f16 = LaunchConfig {
            grid_dim: (div_ceil(MLP_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_nb_f16 = LaunchConfig {
            grid_dim: (div_ceil(NBSRF_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_sync_f16);
            b.arg(&self.d_params).arg(&mut self.d_mlp_f16_t).arg(&mut self.d_mlp_f16_nt);
            b.launch(cfg_f16)?;
            let mut b2 = st.launch_builder(&kernels.fn_sync_f16);
            b2.arg(&self.d_params_ema).arg(&mut self.d_mlp_ema_f16_t).arg(&mut self.d_mlp_ema_f16_nt);
            b2.launch(cfg_f16)?;
            let mut b3 = st.launch_builder(&kernels.fn_nb_sync_f16);
            b3.arg(&self.d_nb_params).arg(&mut self.d_nb_f16_t).arg(&mut self.d_nb_f16_nt);
            b3.launch(cfg_nb_f16)?;
        }
        Ok(())
    }

    /// Read back the latest per-pixel N-BSRF Head 2 prediction & aleatoric uncertainty `(L_spec.r, g, b, sigma_spec)` (`W * H * 4` floats).
    pub fn read_uncertainty_map(&self, eng: &CudaEngine) -> Result<Vec<f32>, DriverError> {
        eng.stream.clone_dtoh(&self.d_nbsrf_spec_pred_unc)
    }

    /// Internal shared online training stage (supports BOTH Single-Head NRC and Dual-Head N-BSRF!).
    pub fn run_online_training(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
    ) -> Result<(), DriverError> {
        if !cfg.use_nrc || cfg.train_steps == 0 || cfg.gi_mode == 3 {
            return Ok(());
        }
        let st = &eng.stream;
        let (f_v, r_v, u_v, _, _, _, _, _) = cam_basis(cam, self.width, self.height);
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let ntex_i = self.num_textures as i32;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;

        let m_rays = cfg.train_rays.min(self.max_train_rays);
        let m_rays_i = m_rays as i32;
        let max_rows_i = self.max_train_rows as i32;
        let cfg_rays = LaunchConfig {
            grid_dim: (div_ceil(m_rays, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_train_wmma = LaunchConfig {
            grid_dim: (div_ceil(m_rays * MAX_TRAIN_DEPTH, 64), 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };

        for step in 0..cfg.train_steps {
            let s_tr = seed
                ^ ((self.frame_idx as u64).wrapping_mul(0xD1B54A32D192ED03))
                ^ ((step as u64).wrapping_mul(0x94D049BB133111EB));
            let cur_step = if use_nbsrf { self.nb_adam_step } else { self.adam_step };
            let use_tail_i = if cur_step >= 4 { 1i32 } else { 0i32 };

            st.memset_zeros(&mut self.d_tr_count)?;
            st.memset_zeros(&mut self.d_loss_acc)?;

            unsafe {
                // Collect 3-bounce PBR training paths (with spec_frac in slot 13!)
                let mut bc = st.launch_builder(&kernels.fn_collect_train);
                bc.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&f_v[0]).arg(&f_v[1]).arg(&f_v[2])
                    .arg(&r_v[0]).arg(&r_v[1]).arg(&r_v[2])
                    .arg(&u_v[0]).arg(&u_v[1]).arg(&u_v[2])
                    .arg(&mut self.d_step_geom)
                    .arg(&mut self.d_step_dw)
                    .arg(&mut self.d_tail_geom)
                    .arg(&m_rays_i).arg(&s_tr);
                bc.launch(cfg_rays)?;

                if use_nbsrf {
                    st.memset_zeros(&mut self.d_nb_grads)?;
                    if use_tail_i != 0 {
                        let mut bt = st.launch_builder(&kernels.fn_nb_eval_tail);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_i);
                        bt.launch(cfg_rays)?;
                    }
                    let mut bb = st.launch_builder(&kernels.fn_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_step_dw)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_tr_tgt)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i).arg(&blind_i);
                    bb.launch(cfg_rays)?;

                    // Train Head 1 (Diffuse) + Head 2 (Specular + Aleatoric Uncertainty) via Fused sm_86 WMMA!
                    for head_id in [0i32, 1i32] {
                        let mut bf = st.launch_builder(&kernels.fn_nb_train_head_wmma);
                        bf.arg(&self.d_tr_geom)
                            .arg(&self.d_tr_tgt)
                            .arg(&self.d_tr_count)
                            .arg(&self.d_nb_params)
                            .arg(&self.d_nb_f16_t)
                            .arg(&self.d_nb_f16_nt)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_nb_grads)
                            .arg(&mut self.d_loss_acc)
                            .arg(&head_id)
                            .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_i);
                        bf.launch(cfg_train_wmma)?;
                    }

                    self.nb_adam_step += 1;
                    let step_i = self.nb_adam_step as i32;
                    let lr_grid = cfg.lr * 1.4f32;
                    let lr_mlp = cfg.lr;
                    let cfg_nb_adam = LaunchConfig {
                        grid_dim: (div_ceil(NBSRF_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_nb_adamw_ema);
                    ba.arg(&mut self.d_nb_params)
                        .arg(&mut self.d_nb_params_ema)
                        .arg(&mut self.d_nb_m)
                        .arg(&mut self.d_nb_v)
                        .arg(&self.d_nb_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                    ba.launch(cfg_nb_adam)?;

                    let cfg_nb_f16 = LaunchConfig {
                        grid_dim: (div_ceil(NBSRF_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bs = st.launch_builder(&kernels.fn_nb_sync_f16);
                    bs.arg(&self.d_nb_params).arg(&mut self.d_nb_f16_t).arg(&mut self.d_nb_f16_nt);
                    bs.launch(cfg_nb_f16)?;
                } else {
                    st.memset_zeros(&mut self.d_grads)?;
                    if use_tail_i != 0 {
                        let mut bt = st.launch_builder(&kernels.fn_eval_tail_wmma);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_mlp_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_i);
                        bt.launch(cfg_rays)?;
                    }
                    let mut bb = st.launch_builder(&kernels.fn_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_step_dw)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_tr_tgt)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i).arg(&blind_i);
                    bb.launch(cfg_rays)?;

                    let mut bf = st.launch_builder(&kernels.fn_train_fused_wmma);
                    bf.arg(&self.d_tr_geom)
                        .arg(&self.d_tr_tgt)
                        .arg(&self.d_tr_count)
                        .arg(&self.d_params)
                        .arg(&self.d_mlp_f16_t)
                        .arg(&self.d_mlp_f16_nt)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_grads)
                        .arg(&mut self.d_loss_acc)
                        .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_i);
                    bf.launch(cfg_train_wmma)?;

                    self.adam_step += 1;
                    let t_f = self.adam_step as f32;
                    let bc1 = 1.0f32 - 0.9f32.powf(t_f);
                    let bc2 = 1.0f32 - 0.99f32.powf(t_f);
                    let lr_grid = cfg.lr * 1.4f32;
                    let lr_mlp = cfg.lr;
                    let wd_grid = 2e-4f32;
                    let wd_mlp = 1e-4f32;
                    let n_p_i = AAA_TOTAL_PARAMS as i32;
                    let cfg_adam = LaunchConfig {
                        grid_dim: (div_ceil(AAA_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_adamw_ema);
                    ba.arg(&mut self.d_params)
                        .arg(&mut self.d_params_ema)
                        .arg(&mut self.d_m)
                        .arg(&mut self.d_v)
                        .arg(&self.d_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&wd_grid).arg(&wd_mlp)
                        .arg(&cfg.ema_decay).arg(&bc1).arg(&bc2).arg(&n_p_i);
                    ba.launch(cfg_adam)?;

                    let cfg_f16 = LaunchConfig {
                        grid_dim: (div_ceil(MLP_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bs1 = st.launch_builder(&kernels.fn_sync_f16);
                    bs1.arg(&self.d_params).arg(&mut self.d_mlp_f16_t).arg(&mut self.d_mlp_f16_nt);
                    bs1.launch(cfg_f16)?;
                    let mut bs2 = st.launch_builder(&kernels.fn_sync_f16);
                    bs2.arg(&self.d_params_ema).arg(&mut self.d_mlp_ema_f16_t).arg(&mut self.d_mlp_ema_f16_nt);
                    bs2.launch(cfg_f16)?;
                }
            }
        }
        Ok(())
    }

    /// Execute one real-time frame on GPU. If `ext_rgba8_dev_ptr != 0`, writes ACES sRGB RGBA8 directly
    /// into that external CUDA/Vulkan shared VRAM address (zero host-RAM copy!).
    /// If `readback_hdr == true`, copies linear HDR RGB back to host in `AaaFrameResult.hdr`.
    pub fn render_frame_ex(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        ext_rgba8_dev_ptr: u64,
        readback_hdr: bool,
    ) -> Result<AaaFrameResult, DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let total = w * h;
        let cur = self.frame_idx & 1;
        let prv = 1 - cur;
        let has_prev = if self.prev_cam.is_some() { 1i32 } else { 0i32 };
        let pcam = self.prev_cam.unwrap_or(*cam);
        let jx = if cfg.jitter_aa { halton(self.frame_idx + 1, 2) - 0.5 } else { 0.0 };
        let jy = if cfg.jitter_aa { halton(self.frame_idx + 1, 3) - 0.5 } else { 0.0 };
        let (pjx, pjy) = self.prev_jitter;

        let (f_v, r_v, u_v, _, _, _, _, _) = cam_basis(cam, w, h);
        let (_, _, _, pfu, pru, puu, pinv_w, pinv_h) = cam_basis(&pcam, w, h);

        let block_256 = 256u32;
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (block_256, 1, 1),
            shared_mem_bytes: 0,
        };
        let grid_wmma_full = LaunchConfig {
            grid_dim: (div_ceil(total, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let grid_wmma_half = LaunchConfig {
            grid_dim: (div_ceil(self.half_total, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        let prof = cfg.profile_stages;
        let t_total_start = Instant::now();

        // 1. G-Buffer (TLAS/BLAS + PBR Texture Atlas + Exact Dynamic Motion Vectors)
        let t0 = Instant::now();
        {
            let w_i = w as i32;
            let h_i = h as i32;
            let ntex_i = self.num_textures as i32;
            unsafe {
                let mut b = st.launch_builder(&kernels.fn_gbuffer);
                b.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_env)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&f_v[0]).arg(&f_v[1]).arg(&f_v[2])
                    .arg(&r_v[0]).arg(&r_v[1]).arg(&r_v[2])
                    .arg(&u_v[0]).arg(&u_v[1]).arg(&u_v[2])
                    .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                    .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                    .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                    .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                    .arg(&pinv_w).arg(&pinv_h)
                    .arg(&jx).arg(&jy).arg(&pjx).arg(&pjy)
                    .arg(&mut self.d_g_pos_t[cur])
                    .arg(&mut self.d_g_norm_r[cur])
                    .arg(&mut self.d_g_diff_alb)
                    .arg(&mut self.d_g_spec_alb)
                    .arg(&mut self.d_g_emit)
                    .arg(&mut self.d_g_mat_id[cur])
                    .arg(&mut self.d_g_motion)
                    .arg(&w_i).arg(&h_i);
                b.launch(grid_pix)?;
            }
        }
        if prof { st.synchronize()?; }
        let gbuf_ms = if prof { t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 2. O(1) Walker Alias Table ReSTIR DI (Split Diff/Spec Direct Output)
        let t1 = Instant::now();
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let use_restir_i = if cfg.use_restir { cfg.restir_mode as i32 } else { 0i32 };
        let dual_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
        let gi_mode_i = cfg.gi_mode as i32;
        let w_i = w as i32;
        let h_i = h as i32;
        let separate_sun_i = if cfg.gi_mode == 6 { 1i32 } else { 0i32 };
        let null_ptr: u64 = 0;
        {
            let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
            let s2 = s1.wrapping_add(0xBF58476D1CE4E5B9);
            unsafe {
                if cfg.gi_mode == 6 {
                    let mut bs = st.launch_builder(&kernels.fn_sun_shadow_sw);
                    bs.arg(&self.d_tlas_nodes)
                        .arg(&self.d_tlas_instances)
                        .arg(&self.d_blas_nodes)
                        .arg(&self.d_blas_tri_isect)
                        .arg(&self.d_blas_tri_shade)
                        .arg(&self.d_env)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&mut self.d_sun_vis)
                        .arg(&w_i).arg(&h_i).arg(&s1);
                    bs.launch(grid_pix)?;
                }

                let mut b = st.launch_builder(&kernels.fn_restir_init);
                b.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_res_a[prv])
                    .arg(&self.d_res_b[prv])
                    .arg(&mut self.d_res_a_mid)
                    .arg(&mut self.d_res_b_mid)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&use_restir_i).arg(&separate_sun_i).arg(&s1);
                b.launch(grid_pix)?;

                let mut b2 = st.launch_builder(&kernels.fn_restir_spatial);
                b2.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_emissives).arg(&nem_i)
                    .arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_res_a_mid)
                    .arg(&self.d_res_b_mid)
                    .arg(&mut self.d_res_a[cur])
                    .arg(&mut self.d_res_b[cur])
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw);
                if cfg.gi_mode == 6 {
                    b2.arg(&self.d_sun_vis).arg(&mut self.d_direct_diff).arg(&mut self.d_vol_shaft);
                } else {
                    b2.arg(&null_ptr).arg(&null_ptr).arg(&null_ptr);
                }
                b2.arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&use_restir_i).arg(&dual_i).arg(&gi_mode_i).arg(&s2);
                b2.launch(grid_pix)?;
            }
        }
        if prof { st.synchronize()?; }
        let restir_ms = if prof { t1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 3. Online Self-Supervised Suffix Training via Fused sm_86 FP16 WMMA Tensor-Core Kernel!
        let t2 = Instant::now();
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let ntex_i = self.num_textures as i32;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;
        self.run_online_training(eng, kernels, cam, cfg, seed)?;
        if prof { st.synchronize()?; }
        let nrc_train_ms = if prof { t2.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 4. GI Stage (ZeroInd / Hyb1B / SplitLobe / ReSTIR GI / N-BSRF Adaptive / N-BSRF FullSpec / CV-NBSRF)
        let t3 = Instant::now();
        let parity_i = (self.frame_idx & 1) as i32;
        let s_gi = seed ^ ((self.frame_idx as u64).wrapping_mul(0x632BE59BD9B4E019));
        let total_i = total as i32;
        let half_i = self.half_total as i32;

        if cfg.gi_mode == 4 || cfg.gi_mode == 6 {
            st.memset_zeros(&mut self.d_adaptive_stats)?;
        }

        unsafe {
            if cfg.gi_mode == 6 {
                // CV-NBSRF (Stochastic Unbiased Control-Variate Diffuse + Specular GI on Dual-Head N-BSRF-V)
                st.memset_zeros(&mut self.d_cv_count)?;
                let mut bpre = st.launch_builder(&kernels.fn_nb_pre_dual_unc);
                bpre.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_nb_params_ema)
                    .arg(&self.d_world_box)
                    .arg(&mut self.d_nbsrf_diff_pred_unc)
                    .arg(&mut self.d_nbsrf_spec_pred_unc)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_i);
                bpre.launch(grid_pix)?;

                let max_cv_i = self.max_cv_rays as i32;
                let unc_mode_i = cfg.unc_mode as i32;
                let mut bem = st.launch_builder(&kernels.fn_cv_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_nbsrf_diff_pred_unc)
                    .arg(&self.d_nbsrf_spec_pred_unc)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_sw_ray_in)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&s_gi);
                bem.launch(grid_pix)?;

                let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if cv_n > 0 {
                    let grid_cv = LaunchConfig {
                        grid_dim: (div_ceil(cv_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bt = st.launch_builder(&kernels.fn_trace_batch_sw);
                    bt.arg(&self.d_tlas_nodes)
                        .arg(&self.d_tlas_instances)
                        .arg(&self.d_blas_nodes)
                        .arg(&self.d_blas_tri_isect)
                        .arg(&self.d_blas_tri_shade)
                        .arg(&self.d_sw_ray_in)
                        .arg(&mut self.d_sw_hit_out)
                        .arg(&self.d_cv_count)
                        .arg(&max_cv_i);
                    bt.launch(grid_cv)?;

                    let mut bsh = st.launch_builder(&kernels.fn_cv_shade_hits);
                    bsh.arg(&self.d_sw_ray_in)
                        .arg(&self.d_sw_hit_out)
                        .arg(&self.d_cv_meta_w_p)
                        .arg(&self.d_cv_lhat_pdf)
                        .arg(&self.d_cv_pix_kind)
                        .arg(&self.d_cv_count)
                        .arg(&self.d_tlas_nodes)
                        .arg(&self.d_tlas_instances)
                        .arg(&self.d_blas_nodes)
                        .arg(&self.d_blas_tri_isect)
                        .arg(&self.d_blas_tri_shade)
                        .arg(&self.d_mats)
                        .arg(&self.d_atlas_ar)
                        .arg(&self.d_atlas_nm)
                        .arg(&ntex_i)
                        .arg(&self.d_emissives)
                        .arg(&self.d_emissive_alias)
                        .arg(&nem_i).arg(&use_alias_i)
                        .arg(&self.d_env)
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let mut bev = st.launch_builder(&kernels.fn_nb_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_i);
                        bev.launch(grid_cv)?;
                    }
                }
            } else if cfg.gi_mode == 3 {
                // Spatiotemporal ReSTIR GI baseline (Ouyang et al. 2021 style)
                let s_gi2 = s_gi.wrapping_add(0x9E3779B97F4A7C15);
                let mut bgi1 = st.launch_builder(&kernels.fn_restir_gi_init);
                bgi1.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_gi_a[prv])
                    .arg(&self.d_gi_b[prv])
                    .arg(&self.d_gi_c[prv])
                    .arg(&mut self.d_gi_a_mid)
                    .arg(&mut self.d_gi_b_mid)
                    .arg(&mut self.d_gi_c_mid)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&s_gi);
                bgi1.launch(grid_pix)?;

                let mut bgi2 = st.launch_builder(&kernels.fn_restir_gi_spatial);
                bgi2.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_gi_a_mid)
                    .arg(&self.d_gi_b_mid)
                    .arg(&self.d_gi_c_mid)
                    .arg(&mut self.d_gi_a[cur])
                    .arg(&mut self.d_gi_b[cur])
                    .arg(&mut self.d_gi_c[cur])
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&s_gi2);
                bgi2.launch(grid_pix)?;
            } else {
                // Pre-pass Head 2 Specular + Aleatoric Uncertainty on glossy pixels (for N-BSRF gi_mode 4/5!)
                if use_nbsrf && cfg.use_nrc {
                    let mut bp = st.launch_builder(&kernels.fn_nb_pre_spec_unc);
                    bp.arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_spec_alb)
                        .arg(&self.d_nb_params_ema)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_nbsrf_spec_pred_unc)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_i);
                    bp.launch(grid_pix)?;
                }

                let unc_mode_i = cfg.unc_mode as i32;
                let mut bq = st.launch_builder(&kernels.fn_gi_query);
                bq.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_q_diff_geom)
                    .arg(&mut self.d_q_diff_thru)
                    .arg(&mut self.d_q_spec_geom)
                    .arg(&mut self.d_q_spec_thru)
                    .arg(&mut self.d_q_spec_pix_map);
                if use_nbsrf && cfg.use_nrc {
                    bq.arg(&self.d_nbsrf_spec_pred_unc).arg(&mut self.d_adaptive_stats);
                } else {
                    bq.arg(&null_ptr).arg(&null_ptr);
                }
                bq.arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&gi_mode_i).arg(&dual_i).arg(&parity_i).arg(&s_gi);
                bq.launch(grid_pix)?;

                // Evaluate Specular half-res multi-bounce tail NOW (before Dual SVGF)
                if cfg.use_nrc && (cfg.gi_mode == 2 || cfg.gi_mode == 4 || cfg.gi_mode == 5) {
                    if use_nbsrf {
                        let mut be = st.launch_builder(&kernels.fn_nb_eval_bounce);
                        be.arg(&self.d_q_spec_geom)
                            .arg(&self.d_q_spec_thru)
                            .arg(&self.d_q_spec_pix_map)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_spec_raw)
                            .arg(&half_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(LaunchConfig {
                            grid_dim: (div_ceil(self.half_total, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    } else if cfg.use_fp16_wmma {
                        let mut be = st.launch_builder(&kernels.fn_eval_wmma);
                        be.arg(&self.d_q_spec_geom)
                            .arg(&self.d_q_spec_thru)
                            .arg(&self.d_q_spec_pix_map)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_mlp_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_spec_raw)
                            .arg(&half_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_wmma_half)?;
                    } else {
                        let mut be = st.launch_builder(&kernels.fn_eval_fp32);
                        be.arg(&self.d_q_spec_geom)
                            .arg(&self.d_q_spec_thru)
                            .arg(&self.d_q_spec_pix_map)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_spec_raw)
                            .arg(&half_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(LaunchConfig {
                            grid_dim: (div_ceil(self.half_total, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    }
                }

                // Evaluate Diffuse neural query before SVGF if Hyb1B or !use_svgf
                let eval_diff_before_svgf = cfg.gi_mode == 1 || !cfg.use_svgf;
                if cfg.use_nrc && eval_diff_before_svgf {
                    if use_nbsrf {
                        let mut be = st.launch_builder(&kernels.fn_nb_eval_diff);
                        be.arg(&self.d_q_diff_geom)
                            .arg(&self.d_q_diff_thru)
                            .arg(&null_ptr)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&total_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_pix)?;
                    } else if cfg.use_fp16_wmma {
                        let mut be = st.launch_builder(&kernels.fn_eval_wmma);
                        be.arg(&self.d_q_diff_geom)
                            .arg(&self.d_q_diff_thru)
                            .arg(&null_ptr)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_mlp_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&total_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_wmma_full)?;
                    } else {
                        let mut be = st.launch_builder(&kernels.fn_eval_fp32);
                        be.arg(&self.d_q_diff_geom)
                            .arg(&self.d_q_diff_thru)
                            .arg(&null_ptr)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&total_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_pix)?;
                    }
                }
            }
        }
        if prof { st.synchronize()?; }
        let mut nrc_eval_ms = if prof { t3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 5. Dual Diffuse + Roughness-Adaptive Specular SVGF + Post-SVGF Diffuse Eval + Composite
        let (svgf_ms, extra_nrc_ms) = self.run_svgf_and_composite(
            eng,
            kernels,
            cfg,
            cur,
            prv,
            has_prev,
            ext_rgba8_dev_ptr,
        )?;
        nrc_eval_ms += extra_nrc_ms;

        let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
        self.prev_cam = Some(*cam);
        self.prev_jitter = (jx, jy);
        self.frame_idx += 1;

        let (glossy_rays_skipped, glossy_rays_traced, diffuse_rays_skipped, diffuse_rays_traced) =
            if cfg.gi_mode == 4 || cfg.gi_mode == 6 {
                let st_v = st.clone_dtoh(&self.d_adaptive_stats)?;
                (st_v[0], st_v[1], st_v[2], st_v[3])
            } else {
                (0, 0, 0, 0)
            };

        let hdr = if readback_hdr {
            st.clone_dtoh(&self.d_out_rgb)?
        } else {
            Vec::new()
        };

        Ok(AaaFrameResult {
            hdr,
            width: w,
            height: h,
            gbuf_ms,
            restir_ms,
            nrc_train_ms,
            nrc_eval_ms,
            svgf_ms: if prof { (total_ms - gbuf_ms - restir_ms - nrc_train_ms - nrc_eval_ms).max(0.0) } else { svgf_ms },
            total_ms,
            glossy_rays_skipped,
            glossy_rays_traced,
            diffuse_rays_skipped,
            diffuse_rays_traced,
        })
    }

    /// Shared Stage 5 (Checkerboard Recon + Dual SVGF + Smooth Diffuse Neural Eval + Composite) used by both SW TLAS and Unified Vulkan HW RT!
    fn run_svgf_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cfg: AaaGiConfig,
        cur: usize,
        prv: usize,
        has_prev: i32,
        ext_rgba8_dev_ptr: u64,
    ) -> Result<(f64, f64), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let total_i = total as i32;
        let dual_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;
        let null_ptr: u64 = 0;
        let prof = cfg.profile_stages;

        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let grid_wmma_full = LaunchConfig {
            grid_dim: (div_ceil(total, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        let t4 = Instant::now();
        let mut extra_nrc_ms = 0.0f64;
        let eval_diff_after_svgf =
            cfg.use_nrc && cfg.use_svgf && cfg.gi_mode != 1 && cfg.gi_mode != 3 && cfg.gi_mode != 6;
        let need_cb_recon = cfg.dual_lobe && (cfg.gi_mode == 2 || cfg.gi_mode == 4 || cfg.gi_mode == 5);

        unsafe {
            if cfg.use_svgf {
                if need_cb_recon {
                    let mut bcb = st.launch_builder(&kernels.fn_spec_cb_recon);
                    bcb.arg(&self.d_spec_raw)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&self.d_g_motion)
                        .arg(&self.d_spec_hist_ir[prv])
                        .arg(&self.d_g_pos_t[prv])
                        .arg(&self.d_g_norm_r[prv])
                        .arg(&self.d_g_mat_id[prv])
                        .arg(&mut self.d_spec_filled)
                        .arg(&w_i).arg(&h_i).arg(&has_prev);
                    bcb.launch(grid_pix)?;
                } else {
                    st.memcpy_dtod(&self.d_spec_raw, &mut self.d_spec_filled)?;
                }

                fn split_pair<T>(pair: &mut [T; 2], cur: usize) -> (&T, &mut T) {
                    let (a, b) = pair.split_at_mut(1);
                    if cur == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
                }
                let (dh_prv, dh_cur) = split_pair(&mut self.d_diff_hist_ir, cur);
                let (dm_prv, dm_cur) = split_pair(&mut self.d_diff_mom, cur);
                let (dl_prv, dl_cur) = split_pair(&mut self.d_diff_hlen, cur);
                let (sh_prv, sh_cur) = split_pair(&mut self.d_spec_hist_ir, cur);
                let (sm_prv, sm_cur) = split_pair(&mut self.d_spec_mom, cur);
                let (sl_prv, sl_cur) = split_pair(&mut self.d_spec_hlen, cur);
                let mut bt = st.launch_builder(&kernels.fn_dual_temporal);
                bt.arg(&self.d_diff_raw)
                    .arg(&self.d_spec_filled)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(dh_prv).arg(dm_prv).arg(dl_prv)
                    .arg(sh_prv).arg(sm_prv).arg(sl_prv)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(dh_cur).arg(dm_cur).arg(dl_cur)
                    .arg(sh_cur).arg(sm_cur).arg(sl_cur)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&dual_i);
                bt.launch(grid_pix)?;

                let mut bv = st.launch_builder(&kernels.fn_dual_variance);
                bv.arg(&self.d_diff_hist_ir[cur])
                    .arg(&self.d_diff_mom[cur])
                    .arg(&self.d_diff_hlen[cur])
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&mut self.d_ping)
                    .arg(&w_i).arg(&h_i);
                bv.launch(grid_pix)?;

                for (pass, step) in [(0, 1i32), (1, 2i32), (2, 4i32)] {
                    let mut ba = st.launch_builder(&kernels.fn_diff_atrous);
                    if pass % 2 == 0 {
                        ba.arg(&self.d_ping)
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&mut self.d_pong)
                            .arg(&w_i).arg(&h_i).arg(&step);
                    } else {
                        ba.arg(&self.d_pong)
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&mut self.d_ping)
                            .arg(&w_i).arg(&h_i).arg(&step);
                    }
                    ba.launch(grid_pix)?;
                }

                if cfg.dual_lobe {
                    let mut bvs = st.launch_builder(&kernels.fn_dual_variance);
                    bvs.arg(&self.d_spec_hist_ir[cur])
                        .arg(&self.d_spec_mom[cur])
                        .arg(&self.d_spec_hlen[cur])
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&mut self.d_sping)
                        .arg(&w_i).arg(&h_i);
                    bvs.launch(grid_pix)?;

                    let step1 = 1i32;
                    let step2 = 2i32;
                    let mut bs1 = st.launch_builder(&kernels.fn_spec_atrous);
                    bs1.arg(&self.d_sping)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&mut self.d_spong)
                        .arg(&w_i).arg(&h_i).arg(&step1);
                    bs1.launch(grid_pix)?;

                    let mut bs2 = st.launch_builder(&kernels.fn_spec_atrous);
                    bs2.arg(&self.d_spong)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&mut self.d_sping)
                        .arg(&w_i).arg(&h_i).arg(&step2);
                    bs2.launch(grid_pix)?;
                }

                if eval_diff_after_svgf {
                    if prof { st.synchronize()?; }
                    let t_nrc2 = Instant::now();
                    if use_nbsrf {
                        let mut be = st.launch_builder(&kernels.fn_nb_eval_diff);
                        be.arg(&self.d_q_diff_geom)
                            .arg(&self.d_q_diff_thru)
                            .arg(&null_ptr)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_pong)
                            .arg(&total_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_pix)?;
                    } else if cfg.use_fp16_wmma {
                        let mut be = st.launch_builder(&kernels.fn_eval_wmma);
                        be.arg(&self.d_q_diff_geom)
                            .arg(&self.d_q_diff_thru)
                            .arg(&null_ptr)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_mlp_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_pong)
                            .arg(&total_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_wmma_full)?;
                    } else {
                        let mut be = st.launch_builder(&kernels.fn_eval_fp32);
                        be.arg(&self.d_q_diff_geom)
                            .arg(&self.d_q_diff_thru)
                            .arg(&null_ptr)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_pong)
                            .arg(&total_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_pix)?;
                    }
                    if prof {
                        st.synchronize()?;
                        extra_nrc_ms = t_nrc2.elapsed().as_secs_f64() * 1000.0;
                    }
                }

                if cfg.gi_mode == 6 {
                    // PCSS Blocker-Penumbra Tight 2-pass filter on direct shadows + clean depth-aware volumetric filter
                    let step1 = 1i32;
                    let step2 = 2i32;
                    let mut bd1 = st.launch_builder(&kernels.fn_direct_shadow_atrous);
                    bd1.arg(&self.d_direct_diff)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&mut self.d_direct_ping)
                        .arg(&w_i).arg(&h_i).arg(&step1);
                    bd1.launch(grid_pix)?;
                    let mut bd2 = st.launch_builder(&kernels.fn_direct_shadow_atrous);
                    bd2.arg(&self.d_direct_ping)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&mut self.d_direct_pong)
                        .arg(&w_i).arg(&h_i).arg(&step2);
                    bd2.launch(grid_pix)?;

                    let mut bv_vol = st.launch_builder(&kernels.fn_vol_smooth);
                    bv_vol.arg(&self.d_vol_shaft)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&mut self.d_vol_smooth)
                        .arg(&w_i).arg(&h_i).arg(&step2);
                    bv_vol.launch(grid_pix)?;
                }

                let mut bcomp = st.launch_builder(&kernels.fn_dual_composite);
                bcomp.arg(&self.d_pong)
                    .arg(&self.d_sping)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_env)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&cfg.exposure);
                if cfg.gi_mode == 6 {
                    bcomp.arg(&self.d_direct_pong).arg(&self.d_vol_smooth);
                } else {
                    bcomp.arg(&null_ptr).arg(&null_ptr);
                }
                bcomp.launch(grid_pix)?;
            } else {
                let mut bcomp = st.launch_builder(&kernels.fn_dual_composite);
                bcomp.arg(&self.d_diff_raw)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_env)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&cfg.exposure);
                if cfg.gi_mode == 6 {
                    bcomp.arg(&self.d_direct_diff).arg(&self.d_vol_shaft);
                } else {
                    bcomp.arg(&null_ptr).arg(&null_ptr);
                }
                bcomp.launch(grid_pix)?;
            }
        }
        st.synchronize()?;
        let svgf_raw_ms = if prof { t4.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        Ok(((svgf_raw_ms - extra_nrc_ms).max(0.0), extra_nrc_ms))
    }

    // =========================================================================
    // Unified Zero-Copy Vulkan HW RT (`VK_KHR_ray_query`) Wavefront Stage API
    // =========================================================================

    /// Compute the exact Halton jitter used for the current frame so Vulkan HW RT primary rays match CUDA G-Buffer!
    pub fn current_frame_jitter(&self, cfg: AaaGiConfig) -> (f32, f32) {
        if cfg.jitter_aa {
            (halton(self.frame_idx + 1, 2) - 0.5, halton(self.frame_idx + 1, 3) - 0.5)
        } else {
            (0.0, 0.0)
        }
    }

    /// Stage 1 (HW RT): Shade G-Buffer from Vulkan HW RT primary hits (`shared_hit_out_ptr`).
    pub fn hwrt_shade_gbuffer(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        shared_hit_out_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let total = w * h;
        let cur = self.frame_idx & 1;
        let pcam = self.prev_cam.unwrap_or(*cam);
        let (jx, jy) = self.current_frame_jitter(cfg);
        let (pjx, pjy) = self.prev_jitter;
        let (f_v, r_v, u_v, _, _, _, _, _) = cam_basis(cam, w, h);
        let (_, _, _, pfu, pru, puu, pinv_w, pinv_h) = cam_basis(&pcam, w, h);
        let w_i = w as i32;
        let h_i = h as i32;
        let ntex_i = self.num_textures as i32;
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_hwrt_shade_gbuf);
            b.arg(&shared_hit_out_ptr)
                .arg(&self.d_tlas_instances)
                .arg(&self.d_blas_tri_isect)
                .arg(&self.d_blas_tri_shade)
                .arg(&self.d_mats)
                .arg(&self.d_atlas_ar)
                .arg(&self.d_atlas_nm)
                .arg(&ntex_i)
                .arg(&self.d_env)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&f_v[0]).arg(&f_v[1]).arg(&f_v[2])
                .arg(&r_v[0]).arg(&r_v[1]).arg(&r_v[2])
                .arg(&u_v[0]).arg(&u_v[1]).arg(&u_v[2])
                .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                .arg(&pinv_w).arg(&pinv_h)
                .arg(&jx).arg(&jy).arg(&pjx).arg(&pjy)
                .arg(&mut self.d_g_pos_t[cur])
                .arg(&mut self.d_g_norm_r[cur])
                .arg(&mut self.d_g_diff_alb)
                .arg(&mut self.d_g_spec_alb)
                .arg(&mut self.d_g_emit)
                .arg(&mut self.d_g_mat_id[cur])
                .arg(&mut self.d_g_motion)
                .arg(&w_i).arg(&h_i);
            b.launch(grid_pix)?;
        }
        Ok(())
    }

    /// Stage 2A (HW RT): ReSTIR DI Initial RIS -> emit `W*H` shadow rays into `shared_ray_in_ptr`.
    pub fn hwrt_restir_init_emit(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        shared_ray_in_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let use_restir_i = if cfg.use_restir { cfg.restir_mode as i32 } else { 0i32 };
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let separate_sun_i = if cfg.gi_mode == 6 { 1i32 } else { 0i32 };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_hwrt_restir_init_emit);
            b.arg(&self.d_emissives)
                .arg(&self.d_emissive_alias)
                .arg(&nem_i).arg(&use_alias_i)
                .arg(&self.d_env)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&mut self.d_res_a_mid)
                .arg(&mut self.d_res_b_mid)
                .arg(&shared_ray_in_ptr)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&use_restir_i).arg(&separate_sun_i).arg(&s1);
            b.launch(grid_pix)?;
        }
        st.synchronize()
    }

    /// Stage 2S-A (HW RT): Emit dedicated jittered sun soft-shadow rays (`mode = 1` ClosestHit gives blocker distance!).
    pub fn hwrt_sun_shadow_emit(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        seed: u64,
        shared_ray_in_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_sun_shadow_emit);
            b.arg(&self.d_env)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&mut self.d_sun_vis)
                .arg(&shared_ray_in_ptr)
                .arg(&w_i).arg(&h_i).arg(&s1);
            b.launch(grid_pix)?;
        }
        st.synchronize()
    }

    /// Stage 2S-B (HW RT): Consume sun blocker hits from `shared_hit_out_ptr` -> `d_sun_vis`.
    pub fn hwrt_sun_shadow_finish(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_sun_shadow_finish);
            b.arg(&shared_ray_in_ptr)
                .arg(&shared_hit_out_ptr)
                .arg(&mut self.d_sun_vis)
                .arg(&w_i).arg(&h_i);
            b.launch(grid_pix)?;
        }
        st.synchronize()
    }

    /// Stage 2B (HW RT): Consume HW RT shadow hits + temporal reuse + emit spatial + god-ray shadow rays (`3*W*H`)!
    pub fn hwrt_restir_spatial_emit(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        shared_hit_out_ptr: u64,
        shared_ray_in_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let prv = 1 - cur;
        let has_prev = if self.prev_cam.is_some() { 1i32 } else { 0i32 };
        let nem_i = self.num_emissives as i32;
        let use_restir_i = if cfg.use_restir { cfg.restir_mode as i32 } else { 0i32 };
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let s2 = s1.wrapping_add(0xBF58476D1CE4E5B9);
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bf = st.launch_builder(&kernels.fn_hwrt_restir_init_finish);
            bf.arg(&shared_hit_out_ptr)
                .arg(&self.d_emissives).arg(&nem_i)
                .arg(&self.d_env)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_mat_id[cur])
                .arg(&self.d_g_motion)
                .arg(&self.d_g_pos_t[prv])
                .arg(&self.d_g_norm_r[prv])
                .arg(&self.d_g_mat_id[prv])
                .arg(&self.d_res_a[prv])
                .arg(&self.d_res_b[prv])
                .arg(&mut self.d_res_a_mid)
                .arg(&mut self.d_res_b_mid)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&use_restir_i).arg(&s1);
            bf.launch(grid_pix)?;

            let mut be = st.launch_builder(&kernels.fn_hwrt_restir_spatial_emit);
            be.arg(&self.d_emissives).arg(&nem_i)
                .arg(&self.d_env)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_mat_id[cur])
                .arg(&self.d_res_a_mid)
                .arg(&self.d_res_b_mid)
                .arg(&mut self.d_res_a[cur])
                .arg(&mut self.d_res_b[cur])
                .arg(&shared_ray_in_ptr)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&use_restir_i).arg(&s2);
            be.launch(grid_pix)?;
        }
        st.synchronize()
    }

    /// Stage 2C + 3 + 4A (HW RT): Finish Spatial ReSTIR + God-Rays -> Online Neural Training -> Pre-Pass -> Emit GI Bounce Rays!
    /// Returns `(train_ms, ray_count_for_hwrt_dispatch)`.
    pub fn hwrt_spatial_finish_train_and_emit_spec(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        shared_hit_out_ptr: u64,
        shared_ray_in_ptr: u64,
    ) -> Result<(f64, u32), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let nem_i = self.num_emissives as i32;
        let dual_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
        let gi_mode_i = cfg.gi_mode as i32;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;
        let parity_i = (self.frame_idx & 1) as i32;
        let s_gi = seed ^ ((self.frame_idx as u64).wrapping_mul(0x632BE59BD9B4E019));
        let unc_mode_i = cfg.unc_mode as i32;
        let null_ptr: u64 = 0;

        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        unsafe {
            let mut bf = st.launch_builder(&kernels.fn_hwrt_restir_spatial_finish);
            bf.arg(&shared_hit_out_ptr)
                .arg(&self.d_emissives).arg(&nem_i)
                .arg(&self.d_env)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&mut self.d_res_a[cur])
                .arg(&mut self.d_res_b[cur])
                .arg(&mut self.d_diff_raw)
                .arg(&mut self.d_spec_raw);
            if cfg.gi_mode == 6 {
                bf.arg(&self.d_sun_vis).arg(&mut self.d_direct_diff).arg(&mut self.d_vol_shaft);
            } else {
                bf.arg(&null_ptr).arg(&null_ptr).arg(&null_ptr);
            }
            bf.arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&gi_mode_i);
            bf.launch(grid_pix)?;
        }

        let t_tr = Instant::now();
        self.run_online_training(eng, kernels, cam, cfg, seed)?;
        if cfg.profile_stages { st.synchronize()?; }
        let train_ms = if cfg.profile_stages { t_tr.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        if cfg.gi_mode == 4 || cfg.gi_mode == 6 {
            st.memset_zeros(&mut self.d_adaptive_stats)?;
        }

        let mut dispatch_rays = 0u32;
        unsafe {
            if cfg.gi_mode == 6 {
                st.memset_zeros(&mut self.d_cv_count)?;
                let mut bp = st.launch_builder(&kernels.fn_nb_pre_dual_unc);
                bp.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_nb_params_ema)
                    .arg(&self.d_world_box)
                    .arg(&mut self.d_nbsrf_diff_pred_unc)
                    .arg(&mut self.d_nbsrf_spec_pred_unc)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_i);
                bp.launch(grid_pix)?;

                let max_cv_i = self.max_cv_rays as i32;
                let mut bem = st.launch_builder(&kernels.fn_cv_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_nbsrf_diff_pred_unc)
                    .arg(&self.d_nbsrf_spec_pred_unc)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&s_gi);
                bem.launch(grid_pix)?;
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
            } else {
                if use_nbsrf && cfg.use_nrc {
                    let mut bp = st.launch_builder(&kernels.fn_nb_pre_spec_unc);
                    bp.arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_spec_alb)
                        .arg(&self.d_nb_params_ema)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_nbsrf_spec_pred_unc)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_i);
                    bp.launch(grid_pix)?;
                }

                let mut be = st.launch_builder(&kernels.fn_hwrt_gi_emit_spec);
                be.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_q_diff_geom)
                    .arg(&mut self.d_q_diff_thru)
                    .arg(&mut self.d_q_spec_geom)
                    .arg(&mut self.d_q_spec_pix_map)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_spec_ray_w_pdf);
                if use_nbsrf && cfg.use_nrc {
                    be.arg(&self.d_nbsrf_spec_pred_unc).arg(&mut self.d_adaptive_stats);
                } else {
                    be.arg(&null_ptr).arg(&null_ptr);
                }
                be.arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&gi_mode_i).arg(&dual_i).arg(&parity_i).arg(&s_gi);
                be.launch(grid_pix)?;
                if cfg.gi_mode == 2 || cfg.gi_mode == 4 || cfg.gi_mode == 5 {
                    dispatch_rays = self.half_total as u32;
                }
            }
        }
        st.synchronize()?;
        Ok((train_ms, dispatch_rays))
    }

    /// Stage 4B + 5 (HW RT): Consume HW RT GI Hits -> Dual-Head N-BSRF Bounce Eval -> PCSS Direct + Dual SVGF -> Composite!
    pub fn hwrt_finish_spec_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
        ext_rgba8_dev_ptr: u64,
        readback_hdr: bool,
    ) -> Result<(Vec<f32>, f64, f64, u32, u32, u32, u32), DriverError> {
        let st = &eng.stream;
        let cur = self.frame_idx & 1;
        let prv = 1 - cur;
        let has_prev = if self.prev_cam.is_some() { 1i32 } else { 0i32 };
        let (jx, jy) = self.current_frame_jitter(cfg);
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let ntex_i = self.num_textures as i32;
        let half_i = self.half_total as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;
        let s_gi = seed ^ ((self.frame_idx as u64).wrapping_mul(0x632BE59BD9B4E019));

        let grid_half = LaunchConfig {
            grid_dim: (div_ceil(self.half_total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let grid_wmma_half = LaunchConfig {
            grid_dim: (div_ceil(self.half_total, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };

        let t_ev = Instant::now();
        unsafe {
            if cfg.gi_mode == 6 {
                let max_cv_i = self.max_cv_rays as i32;
                let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if cv_n > 0 {
                    let grid_cv = LaunchConfig {
                        grid_dim: (div_ceil(cv_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bsh = st.launch_builder(&kernels.fn_cv_shade_hits);
                    bsh.arg(&shared_ray_in_ptr)
                        .arg(&shared_hit_out_ptr)
                        .arg(&self.d_cv_meta_w_p)
                        .arg(&self.d_cv_lhat_pdf)
                        .arg(&self.d_cv_pix_kind)
                        .arg(&self.d_cv_count)
                        .arg(&self.d_tlas_nodes)
                        .arg(&self.d_tlas_instances)
                        .arg(&self.d_blas_nodes)
                        .arg(&self.d_blas_tri_isect)
                        .arg(&self.d_blas_tri_shade)
                        .arg(&self.d_mats)
                        .arg(&self.d_atlas_ar)
                        .arg(&self.d_atlas_nm)
                        .arg(&ntex_i)
                        .arg(&self.d_emissives)
                        .arg(&self.d_emissive_alias)
                        .arg(&nem_i).arg(&use_alias_i)
                        .arg(&self.d_env)
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let mut bev = st.launch_builder(&kernels.fn_nb_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_i);
                        bev.launch(grid_cv)?;
                    }
                }
            } else if cfg.gi_mode == 2 || cfg.gi_mode == 4 || cfg.gi_mode == 5 {
                let mut bf = st.launch_builder(&kernels.fn_hwrt_gi_finish_spec);
                bf.arg(&shared_ray_in_ptr)
                    .arg(&shared_hit_out_ptr)
                    .arg(&self.d_spec_ray_w_pdf)
                    .arg(&self.d_q_spec_pix_map)
                    .arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_spec_alb)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_q_spec_geom)
                    .arg(&mut self.d_q_spec_thru)
                    .arg(&half_i).arg(&s_gi);
                bf.launch(grid_half)?;

                if cfg.use_nrc {
                    if use_nbsrf {
                        let mut be = st.launch_builder(&kernels.fn_nb_eval_bounce);
                        be.arg(&self.d_q_spec_geom)
                            .arg(&self.d_q_spec_thru)
                            .arg(&self.d_q_spec_pix_map)
                            .arg(&self.d_nb_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_spec_raw)
                            .arg(&half_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_half)?;
                    } else if cfg.use_fp16_wmma {
                        let mut be = st.launch_builder(&kernels.fn_eval_wmma);
                        be.arg(&self.d_q_spec_geom)
                            .arg(&self.d_q_spec_thru)
                            .arg(&self.d_q_spec_pix_map)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_mlp_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_spec_raw)
                            .arg(&half_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_wmma_half)?;
                    } else {
                        let mut be = st.launch_builder(&kernels.fn_eval_fp32);
                        be.arg(&self.d_q_spec_geom)
                            .arg(&self.d_q_spec_thru)
                            .arg(&self.d_q_spec_pix_map)
                            .arg(&self.d_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_spec_raw)
                            .arg(&half_i).arg(&blind_i).arg(&max_lvls_i);
                        be.launch(grid_half)?;
                    }
                }
            }
        }
        if cfg.profile_stages { st.synchronize()?; }
        let mut eval_ms = if cfg.profile_stages { t_ev.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        let (svgf_ms, extra_nrc_ms) = self.run_svgf_and_composite(
            eng,
            kernels,
            cfg,
            cur,
            prv,
            has_prev,
            ext_rgba8_dev_ptr,
        )?;
        eval_ms += extra_nrc_ms;

        self.prev_cam = Some(*cam);
        self.prev_jitter = (jx, jy);
        self.frame_idx += 1;

        let (skipped, traced, diff_sk, diff_tr) = if cfg.gi_mode == 4 || cfg.gi_mode == 6 {
            let v = st.clone_dtoh(&self.d_adaptive_stats)?;
            (v[0], v[1], v[2], v[3])
        } else {
            (0, 0, 0, 0)
        };
        let hdr = if readback_hdr {
            st.clone_dtoh(&self.d_out_rgb)?
        } else {
            Vec::new()
        };
        Ok((hdr, eval_ms, svgf_ms, skipped, traced, diff_sk, diff_tr))
    }

    pub fn render_frame(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
    ) -> Result<AaaFrameResult, DriverError> {
        self.render_frame_ex(eng, kernels, cam, cfg, seed, 0, true)
    }

    /// Unbiased Multi-Bounce Pure MC Path Tracer (used for 512-spp ground-truth references and equal-time Pure MC baselines).
    pub fn render_pure_mc(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        spp: usize,
        max_bounces: usize,
        use_alias_table: bool,
        seed: u64,
    ) -> Result<(Vec<f32>, f64), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let total = w * h;
        let (f_v, r_v, u_v, _, _, _, _, _) = cam_basis(cam, w, h);
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ntex_i = self.num_textures as i32;
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if use_alias_table { 1i32 } else { 0i32 };
        let w_i = w as i32;
        let h_i = h as i32;
        let mb_i = max_bounces as i32;

        // Batch in small chunks per kernel launch so Windows WDDM TDR (<2s) never triggers on 512-spp 720p Crytek Sponza!
        let chunk = if total >= 400_000 { 4usize } else { 16usize };
        let t0 = Instant::now();
        if spp <= chunk {
            let spp_i = spp as i32;
            let acc_i = 0i32;
            unsafe {
                let mut b = st.launch_builder(&kernels.fn_pure_mc);
                b.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&f_v[0]).arg(&f_v[1]).arg(&f_v[2])
                    .arg(&r_v[0]).arg(&r_v[1]).arg(&r_v[2])
                    .arg(&u_v[0]).arg(&u_v[1]).arg(&u_v[2])
                    .arg(&mut self.d_out_rgb)
                    .arg(&w_i).arg(&h_i).arg(&spp_i).arg(&mb_i).arg(&acc_i).arg(&seed);
                b.launch(grid_pix)?;
            }
            st.synchronize()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let hdr = st.clone_dtoh(&self.d_out_rgb)?;
            return Ok((hdr, ms));
        }

        st.memset_zeros(&mut self.d_out_rgb)?;
        let mut done = 0usize;
        let mut batch_idx = 0u64;
        while done < spp {
            let cur_s = (spp - done).min(chunk);
            let spp_i = cur_s as i32;
            let acc_i = 1i32;
            let bseed = seed ^ batch_idx.wrapping_mul(0x9E3779B97F4A7C15);
            unsafe {
                let mut b = st.launch_builder(&kernels.fn_pure_mc);
                b.arg(&self.d_tlas_nodes)
                    .arg(&self.d_tlas_instances)
                    .arg(&self.d_blas_nodes)
                    .arg(&self.d_blas_tri_isect)
                    .arg(&self.d_blas_tri_shade)
                    .arg(&self.d_mats)
                    .arg(&self.d_atlas_ar)
                    .arg(&self.d_atlas_nm)
                    .arg(&ntex_i)
                    .arg(&self.d_emissives)
                    .arg(&self.d_emissive_alias)
                    .arg(&nem_i).arg(&use_alias_i)
                    .arg(&self.d_env)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&f_v[0]).arg(&f_v[1]).arg(&f_v[2])
                    .arg(&r_v[0]).arg(&r_v[1]).arg(&r_v[2])
                    .arg(&u_v[0]).arg(&u_v[1]).arg(&u_v[2])
                    .arg(&mut self.d_out_rgb)
                    .arg(&w_i).arg(&h_i).arg(&spp_i).arg(&mb_i).arg(&acc_i).arg(&bseed);
                b.launch(grid_pix)?;
            }
            st.synchronize()?;
            done += cur_s;
            batch_idx += 1;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut hdr = st.clone_dtoh(&self.d_out_rgb)?;
        let inv = 1.0f32 / spp as f32;
        for v in &mut hdr {
            *v *= inv;
        }
        Ok((hdr, ms))
    }

    /// Pure TLAS G-Buffer + 1 shadow ray benchmark (for head-to-head comparison vs Vulkan `VK_KHR_ray_query` HW RT!).
    pub fn bench_tlas_primary_shadow_ms(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        iters: usize,
    ) -> Result<f64, DriverError> {
        let mut cfg = AaaGiConfig::default();
        cfg.use_nrc = false;
        cfg.use_svgf = false;
        cfg.use_restir = false; // 1 shadow ray per pixel
        cfg.gi_mode = 0;
        cfg.profile_stages = true;
        // Warmup
        let _ = self.render_frame_ex(eng, kernels, cam, cfg, 100, 0, false)?;
        let mut sum = 0.0f64;
        for i in 0..iters {
            let r = self.render_frame_ex(eng, kernels, cam, cfg, 200 + i as u64, 0, false)?;
            sum += r.gbuf_ms + r.restir_ms;
        }
        Ok(sum / iters.max(1) as f64)
    }
}
