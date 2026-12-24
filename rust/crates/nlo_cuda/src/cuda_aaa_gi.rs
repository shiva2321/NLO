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
use cudarc::driver::{result as cu_result, CudaFunction, CudaGraph, CudaModule, CudaSlice, DevicePtr, DriverError, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use nlo_core::bvh_mesh::EnvSkyFog;
use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::{PackedTlasGpu, TlasScene};
use std::sync::Arc;
use std::time::Instant;

const TLAS_TRACE_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tlas_trace.cubin"));
const HASH_NRC_WMMA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nrc_wmma.cubin"));
const HASH_NBSRF_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nbsrf.cubin"));
const HASH_NBSRF_V3_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nbsrf_v3.cubin"));
const HASH_NBSRF_V4_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nbsrf_v4.cubin"));
const HASH_NBSRF_V5_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nbsrf_v5.cubin"));
const HASH_NBSRF_V6_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nbsrf_v6.cubin"));
const HASH_NRC_MULLER_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nrc_muller.cubin"));
const HASH_NEURAL_FIELD_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_neural_field.cubin"));
const NEURAL_RECON_UNET_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/neural_recon_unet.cubin"));
const NEURAL_RECON_WMMA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/neural_recon_wmma.cubin"));
const SVGF_DUAL_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/svgf_dual.cubin"));
const ONLINE_KPN_REBLUR_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/online_kpn_reblur.cubin"));
const KPCN_WMMA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kpcn_wmma.cubin"));
const NEDO_FLUX_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/nedo_flux.cubin"));
const HASH_NVC_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_nvc.cubin"));

const NVC_POS_TOTAL: usize = 4 * 16384 * 2;
const NVC_DIR_TOTAL: usize = 2 * 8192 * 2;
const NVC_MLP_BASE: usize = NVC_POS_TOTAL + NVC_DIR_TOTAL; // 163840
const NVC_TOTAL_PARAMS: usize = NVC_MLP_BASE + 289;        // 164129
const NVC_EMA_TOTAL: usize = 2 * 8192;                     // 16384 float2 entries
const NVC_TRAIN_CAP: usize = 16384;

fn init_nvc_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; NVC_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0xD1B54A32D192ED03);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..NVC_MLP_BASE {
        p[i] = next_u() * 0.04;
    }
    let scale = (2.0f32 / 16.0f32).sqrt();
    for i in 0..256 {
        p[NVC_MLP_BASE + i] = next_u() * 2.0 * scale;
    }
    // b0 = 0, W1 small, b1 = 0 => cold-start V_hat ≈ 0.50 => p_keep ≈ 1.0!
    for i in 0..16 {
        p[NVC_MLP_BASE + 272 + i] = next_u() * 0.10;
    }
    p
}

pub const NEDO_MAX_PARAMS: usize = 2251;
pub const NEDO_MAX_TILES: usize = 8;
pub const NEDO_TILE_W: usize = 32;
pub const NEDO_TILE_HALO: usize = 12;
pub const NEDO_PAD_W: usize = NEDO_TILE_W + 2 * NEDO_TILE_HALO; // 56
pub const NEDO_PAD_AREA: usize = NEDO_PAD_W * NEDO_PAD_W; // 3136
pub const NEDO_INT_AREA: usize = NEDO_TILE_W * NEDO_TILE_W; // 1024

#[derive(Clone, Copy, Debug)]
pub struct NedoConfig {
    pub node_mode: i32,
    pub cap_mode: i32,
    pub lobe_mode: i32,
    pub cap_d: i32,
    pub cap_s: i32,
    pub train_every: usize,
    pub n_tiles: usize,
    pub lr: f32,
    pub eps: f32,
    pub wd_edge: f32,
    pub max_grad_norm: f32,
}

impl Default for NedoConfig {
    fn default() -> Self {
        Self {
            node_mode: 1,
            cap_mode: 0,
            lobe_mode: 0,
            cap_d: 0,
            cap_s: 0,
            train_every: 1,
            n_tiles: 4,
            lr: 0.01,
            eps: 0.05,
            wd_edge: 1e-4,
            max_grad_norm: 5.0,
        }
    }
}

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

// N-BSRF 3.0 layout (32K*4 L2-resident Spatial Grid + 16K*2 Shad Grid + 3 48-wide heads)
const V3_SHAD_PROBES: usize = 4096;
const V3_GRID_END: usize = (5 * 32768 * 4) + (4 * 16384 * 2); // 786432
const V3_H_DIM: usize = 48;
const V3_OFF_W0: usize = 0;
const V3_OFF_W1: usize = 2352;
const V3_OFF_W2: usize = 4704;
const V3_OFF_B2: usize = 4896;
const V3_MLP_PARAMS: usize = 4900;
const V3_HEAD_DIFF_BASE: usize = V3_GRID_END;
const V3_HEAD_SPEC_BASE: usize = V3_HEAD_DIFF_BASE + V3_MLP_PARAMS;
const V3_HEAD_SHAD_BASE: usize = V3_HEAD_SPEC_BASE + V3_MLP_PARAMS;
pub const V3_TOTAL_PARAMS: usize = V3_HEAD_SHAD_BASE + V3_MLP_PARAMS; // 801132
const V3_F16_WEIGHTS: usize = 3 * 2 * (V3_H_DIM * V3_H_DIM); // 13824 halfs

// N-BSRF 4.0 layout (32K*4 Cone-Prefiltered Spatial Grid + 16K*2 Shad Grid + 16K*2 Near-Field Frustum Grid + 3x 48->48->48->8 heads)
const V4_SHAD_PROBES: usize = 4096;
const V4_GRID_END: usize = (5 * 32768 * 4) + (4 * 16384 * 2) + (16384 * 2); // 819200
const V4_H_DIM: usize = 48;
const V4_OUT_DIM: usize = 8;
const V4_OFF_W0: usize = 0;
const V4_OFF_W1: usize = 2352;
const V4_OFF_W2: usize = 4704;
const V4_OFF_B2: usize = 5088;
const V4_MLP_PARAMS: usize = 5096;
const V4_HEAD_DIFF_BASE: usize = V4_GRID_END;
const V4_HEAD_SPEC_BASE: usize = V4_HEAD_DIFF_BASE + V4_MLP_PARAMS;
const V4_HEAD_SHAD_BASE: usize = V4_HEAD_SPEC_BASE + V4_MLP_PARAMS;
pub const V4_TOTAL_PARAMS: usize = V4_HEAD_SHAD_BASE + V4_MLP_PARAMS; // 834488
const V4_F16_WEIGHTS: usize = 3 * 2 * (V4_H_DIM * V4_H_DIM); // 13824 halfs

// N-BSRF 5.0 Neural-First layout (32K*4 L2 Spatial Grid + 16K*2 Shad Grid + 3x 48-wide heads + Folded-vMF Guide Probe)
const V5_SHAD_PROBES: usize = 4096;
const V5_GRID_END: usize = (5 * 32768 * 4) + (4 * 16384 * 2); // 786432
const V5_H_DIM: usize = 48;
const V5_OFF_W0: usize = 0;
const V5_OFF_W1: usize = 2352;
const V5_OFF_W2: usize = 4704;
const V5_OFF_B2: usize = 4896;
const V5_MLP_PARAMS: usize = 4900;
const V5_HEAD_DIFF_BASE: usize = V5_GRID_END;
const V5_HEAD_SPEC_BASE: usize = V5_HEAD_DIFF_BASE + V5_MLP_PARAMS;
const V5_HEAD_SHAD_BASE: usize = V5_HEAD_SPEC_BASE + V5_MLP_PARAMS;
const V5_GUIDE_BASE: usize = V5_HEAD_SHAD_BASE + V5_MLP_PARAMS; // 801132
const V5_GUIDE_W2_OFF: usize = 0;
const V5_GUIDE_B2_OFF: usize = 192;
pub const V5_TOTAL_PARAMS: usize = V5_GUIDE_BASE + 196; // 801328
const V5_F16_WEIGHTS: usize = 3 * 2 * (V5_H_DIM * V5_H_DIM); // 13824

// N-BSRF 6.0 (exp_028): Balanced Prime Hash + SH2 Directional CV + Live HWRT Replay
const V6_SH_BASE: usize = V5_TOTAL_PARAMS; // 801328
const V6_SH_PARAMS: usize = (27 * V5_H_DIM) + 27; // 1323
pub const V6_TOTAL_PARAMS: usize = V6_SH_BASE + V6_SH_PARAMS; // 802651
const V6_SH_PACKED_U32: usize = 14;
const V6_REPLAY_CAP: usize = 32768;
const V6_HARVEST_MAX: usize = 4096;

// Faithful Müller et al. (2021) 4x64 Area-Spread NRC layout (gi_mode = 11)
const MULLER_GRID_PARAMS: usize = HASH_LEVELS * HASH_SIZE * F_DIM; // 327680
const MULLER_H_DIM: usize = 64;
const MULLER_MLP_PARAMS: usize = 4 * (MULLER_H_DIM * MULLER_H_DIM + MULLER_H_DIM) + 3 * MULLER_H_DIM + 3; // 16835
pub const MULLER_TOTAL_PARAMS: usize = MULLER_GRID_PARAMS + MULLER_MLP_PARAMS; // 344515
const MULLER_F16_WEIGHTS: usize = 4 * MULLER_H_DIM * MULLER_H_DIM; // 16384 halfs

// Pure Neural Engine (exp_024: NeuralField64+ + OnlineNeuralRecon + OfflineGen_UNet, gi_mode = 12..14)
pub const NF_TOTAL_PARAMS: usize = (5 * 32768 * 4) + 4 * (64 * 64 + 64) + 6 * 64 + 6; // 672390
const NF_F16_WEIGHTS: usize = 4 * 64 * 64; // 16384 halfs

// Zero-Data Online Nonlinear Noise2Noise KPN + ReBLUR (exp_027: gi_mode = 17)
const KPN_HASH_BUCKETS: usize = 2048;
const KPN_HASH_LEVELS: usize = 2;
const KPN_HASH_DIM: usize = 4;
const KPN_HASH_PARAMS: usize = KPN_HASH_BUCKETS * KPN_HASH_LEVELS * KPN_HASH_DIM; // 16384
const KPN_IN_DIM: usize = 20;
const KPN_H_DIM: usize = 32;
const KPN_OUT_DIM: usize = 8;
const KPN_W2_OFF: usize = KPN_HASH_PARAMS + (KPN_H_DIM * KPN_IN_DIM + KPN_H_DIM) + (KPN_H_DIM * KPN_H_DIM + KPN_H_DIM); // 18112
pub const KPN_TOTAL_PARAMS: usize = KPN_W2_OFF + KPN_OUT_DIM * KPN_H_DIM + KPN_OUT_DIM; // 18376
const KPN_SPLIT_COUNT: usize = 512;
pub const OR_TOTAL_PARAMS: usize = 16 * 24 + 24 + 24 * 12 + 12; // 708
pub const UNET_TOTAL_PARAMS: usize = 74204;
pub const UNET_IN_CH: usize = 24;
pub const UNET_OUT_CH: usize = 12;
// NeuralPT_WMMA (exp_025: gi_mode = 15) & NeuralPT_Res (exp_026: gi_mode = 16)
pub const NRW_TOTAL_PARAMS: usize = 61728;
pub const NRW_PW_WT_F16: usize = 56832;
pub const NRW_IN_CH: usize = 24;
pub const NRW_H_CH: usize = 16;
pub const NRW_OUT_CH: usize = 8;
pub const NRW2_AUX_CH: usize = 39;
const NRW_PW_LAYERS: [(usize, usize, i32, i32); 12] = [
    (0, 0, 112, 48),
    (5904, 5376, 48, 48),
    (8256, 7680, 48, 64),
    (12032, 10752, 64, 64),
    (16192, 14848, 64, 96),
    (23392, 20992, 96, 96),
    (33664, 30208, 96, 64),
    (39872, 36352, 128, 64),
    (48768, 44544, 64, 48),
    (51888, 47616, 96, 48),
    (57024, 52224, 48, 48),
    (59376, 54528, 48, 48),
];
// KPCN-WMMA (exp_031: gi_mode = 19) — convex spatiotemporal kernel-predicting Tensor-Core U-Net
pub const KPCN_TOTAL_PARAMS: usize = 65648;
pub const KPCN_PW_WT_F16: usize = 60672;
pub const KPCN_IN_CH: usize = 24;
pub const KPCN_H_CH: usize = 16;
pub const KPCN_OUT_CH: usize = 28;
pub const KPCN_HEAD_CH: usize = 128;
const KPCN_PW_LAYERS: [(usize, usize, i32, i32); 12] = [
    (0, 0, 112, 48),
    (5904, 5376, 48, 48),
    (8256, 7680, 48, 64),
    (12032, 10752, 64, 64),
    (16192, 14848, 64, 96),
    (23392, 20992, 96, 96),
    (33664, 30208, 96, 64),
    (39872, 36352, 128, 64),
    (48768, 44544, 64, 48),
    (51888, 47616, 96, 48),
    (57024, 52224, 48, 48),
    (59376, 54528, 48, 128),
];

#[derive(Clone, Copy, Debug)]
pub struct AaaGiConfig {
    /// `0`: ZeroInd, `1`: Hyb1B, `2`: SplitLobe, `3`: ReSTIR GI, `4`: NbsrfAdaptive, `5`: NbsrfFullSpec, `6`: CV-NBSRF + PCSS Shadows, `7`: N-BSRF 3.0 Neural-First, `8`: N-BSRF 4.0 Self-Reliant, `9`: N-BSRF 3.5 Hybrid, `10`: N-BSRF 5.0 Neural-First.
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
    /// Enable Head 3 (`MLP_shad`) neural sun visibility + 0.90m Contact AO in `gi_mode == 7` (ablation toggle).
    pub use_shadow_head: bool,
    /// `exp_040`/`exp_040b` speed opts bitmask:
    /// `1`=skip Stage 2S when `!has_sun`, `2`=fused SMEM `reproject_blend_nosplit`, `4`=lean `restir_spatial_emit` + drop syncs,
    /// `8`=lean `eval_cv_bounce_fast` + CUDA-event `svgf_ms`, `16`=WMMA `eval_tail_fast`, `32`=lean `eval_primary_fast`, `64`=checkerboard `eval_primary`.
    pub fast_opts: u32,
    /// Online training amortization cadence (`1` = every frame, `2` = every 2nd frame after warmup `frame_idx < 2`).
    pub train_every: usize,
    /// Warmup frames using full `train_steps` before switching to `steady_steps` (`0` = disabled).
    pub warmup_frames: usize,
    /// Steady-state online training steps after `warmup_frames` (`0` = keep `train_steps`).
    pub steady_steps: usize,
    /// Optional max hash levels for bounce-CV `eval_cv` queries (`0` = use `max_hash_levels`).
    pub cv_max_levels: usize,
    /// `exp_042` Path B Online Neural Visibility Cache mode (`0`=off, `1`=CompactRS, `2`=NVC_RS, `3`=NVC_Both, `4`=UniformSkip, `5`=Untrained, `6`=HashOnly).
    pub nvc_mode: usize,
    /// Constant ray keep rate for `Null_NVC_UniformSkip` (`nvc_mode == 4`).
    pub nvc_p_uni: f32,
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
            use_shadow_head: false,
            fast_opts: 0,
            train_every: 1,
            warmup_frames: 0,
            steady_steps: 0,
            cv_max_levels: 0,
            nvc_mode: 0,
            nvc_p_uni: 0.5,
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
    pub gpu_only_ms: f64,
    pub solver_ms: f64,
    pub taa_ms: f64,
    pub nedo_did_train: bool,
    pub glossy_rays_skipped: u32,
    pub glossy_rays_traced: u32,
    pub diffuse_rays_skipped: u32,
    pub diffuse_rays_traced: u32,
    pub shad_rays_skipped: u32,
    pub shad_rays_traced: u32,
    pub nvc_rs_traced: u32,
    pub nvc_rs_active: u32,
    pub nvc_sh_traced: u32,
    pub nvc_sh_active: u32,
}

pub struct CudaAaaGiKernels {
    _mod_tlas: Arc<CudaModule>,
    _mod_wmma: Arc<CudaModule>,
    _mod_nbsrf: Arc<CudaModule>,
    _mod_v3: Arc<CudaModule>,
    _mod_v4: Arc<CudaModule>,
    _mod_v5: Arc<CudaModule>,
    _mod_muller: Arc<CudaModule>,
    _mod_nf: Arc<CudaModule>,
    _mod_unet: Arc<CudaModule>,
    _mod_svgf: Arc<CudaModule>,
    _mod_kpn: Arc<CudaModule>,
    _mod_kpcn: Arc<CudaModule>,
    _mod_nedo: Arc<CudaModule>,
    fn_gbuffer: CudaFunction,
    fn_restir_init: CudaFunction,
    fn_restir_spatial: CudaFunction,
    fn_gi_query: CudaFunction,
    fn_collect_train: CudaFunction,
    fn_pure_mc: CudaFunction,
    fn_pure_mc_decomp: CudaFunction,
    fn_restir_gi_init: CudaFunction,
    fn_restir_gi_spatial: CudaFunction,
    // Wavefront Vulkan HW RT bridge kernels
    fn_hwrt_shade_gbuf: CudaFunction,
    fn_hwrt_restir_init_emit: CudaFunction,
    fn_hwrt_restir_init_finish: CudaFunction,
    fn_hwrt_restir_spatial_emit: CudaFunction,
    fn_hwrt_restir_spatial_emit_fast: CudaFunction,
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
    // EXP_018: N-BSRF 3.0 Neural-First (Triple-Head 64-wide WMMA + Neural Sun/AO + Parallax Spec)
    fn_collect_shadow_ao_v3: CudaFunction,
    fn_v3_sun_sw: CudaFunction,
    fn_v3_sun_emit: CudaFunction,
    fn_v3_gi_emit_rays: CudaFunction,
    fn_v3_gi_shade_hits: CudaFunction,
    fn_v3_sync_f16: CudaFunction,
    fn_v3_eval_primary: CudaFunction,
    fn_v3_eval_tail: CudaFunction,
    fn_v3_eval_cv_bounce: CudaFunction,
    fn_v3_train_head_wmma: CudaFunction,
    fn_v3_adamw_ema: CudaFunction,
    // EXP_020: N-BSRF 4.0 Self-Reliant Neural Engine (Demodulated NIRC + Cone Spec + d_hit Mirror Warp + Frustum Shadow + Fused SVGF)
    fn_collect_train_v4: CudaFunction,
    fn_collect_shadow_ao_v4: CudaFunction,
    fn_v4_sun_sw: CudaFunction,
    fn_v4_sun_emit: CudaFunction,
    fn_v4_gi_emit_rays: CudaFunction,
    fn_v4_sync_f16: CudaFunction,
    fn_v4_eval_primary: CudaFunction,
    fn_v4_eval_tail: CudaFunction,
    fn_v4_backup_targets: CudaFunction,
    fn_v4_eval_cv_bounce: CudaFunction,
    fn_v4_train_head_wmma: CudaFunction,
    fn_v4_adamw_ema: CudaFunction,
    fn_v4_fused_recon: CudaFunction,
    fn_v4_direct_recon: CudaFunction,
    // EXP_022: N-BSRF 5.0 Neural-First (Demodulated 48-wide WMMA + Online Folded-vMF Guiding + Sun-Gated Head 2 + Mirror-into-Mirror)
    fn_collect_train_v5: CudaFunction,
    fn_collect_train_v5_bd: CudaFunction,
    fn_psr_emit: CudaFunction,
    fn_psr_shade: CudaFunction,
    fn_set_ggx_alpha_min: CudaFunction,
    fn_v5_gi_emit_rays: CudaFunction,
    fn_v5_gi_shade_hits: CudaFunction,
    fn_copy_ray_pair: CudaFunction,
    fn_v5_mb3_shade_b1: CudaFunction,
    fn_v5_mb3_shade_bnext: CudaFunction,
    fn_v5_mb3_accum_shadow: CudaFunction,
    fn_v5_mb3_finalize_cv: CudaFunction,
    fn_v5_sync_f16: CudaFunction,
    fn_v5_eval_primary: CudaFunction,
    fn_v5_eval_primary_fast: CudaFunction,
    fn_v5_eval_primary_checker: CudaFunction,
    fn_v5_eval_tail: CudaFunction,
    fn_v5_eval_tail_fast: CudaFunction,
    fn_v5_backup_targets: CudaFunction,
    fn_v5_eval_cv_bounce: CudaFunction,
    fn_v5_eval_cv_bounce_fast: CudaFunction,
    fn_v5_train_head_wmma: CudaFunction,
    fn_v5_adamw_ema: CudaFunction,
    // EXP_028: N-BSRF 6.0 (SH2-CV + Live HWRT Harvest Replay + Energy-Conserving ReBLUR, gi_mode = 18)
    fn_v6_gi_emit_rays: CudaFunction,
    fn_v6_gi_shade_hits: CudaFunction,
    fn_v6_sync_f16: CudaFunction,
    fn_v6_eval_primary: CudaFunction,
    fn_v6_eval_tail: CudaFunction,
    fn_v6_backup_targets: CudaFunction,
    fn_v6_finalize_harvest: CudaFunction,
    fn_v6_push_replay: CudaFunction,
    fn_v6_sample_replay: CudaFunction,
    fn_v6_eval_cv_bounce: CudaFunction,
    fn_v6_train_head_wmma: CudaFunction,
    fn_v6_adamw_ema: CudaFunction,
    // Müller et al. (2021) 4x64 Area-Spread NRC Baseline (gi_mode = 11)
    fn_collect_train_muller: CudaFunction,
    fn_muller_gi_emit_b1: CudaFunction,
    fn_muller_gi_finish_b1: CudaFunction,
    fn_muller_sync_f16: CudaFunction,
    fn_muller_eval_wmma: CudaFunction,
    fn_muller_eval_tail: CudaFunction,
    fn_muller_backup_targets: CudaFunction,
    fn_muller_train_wmma: CudaFunction,
    fn_muller_adamw_ema: CudaFunction,
    // Pure Neural Engine (exp_024: gi_mode = 12, 13, 14)
    fn_nf_collect_train: CudaFunction,
    fn_sparse_probe_emit: CudaFunction,
    fn_sparse_probe_finish: CudaFunction,
    fn_npt_emit_hybrid: CudaFunction,
    fn_npt_finish_hybrid: CudaFunction,
    fn_nf_init_params: CudaFunction,
    fn_nf_sync_f16: CudaFunction,
    fn_nf_eval_primary: CudaFunction,
    fn_nf_eval_tail: CudaFunction,
    fn_nf_backup_targets: CudaFunction,
    fn_nf_train_step: CudaFunction,
    fn_nf_adamw_ema: CudaFunction,
    fn_nf_merge_probes: CudaFunction,
    fn_orecon_init: CudaFunction,
    fn_orecon_train_probes: CudaFunction,
    fn_orecon_adamw: CudaFunction,
    fn_orecon_infer_composite: CudaFunction,
    fn_unet_init_rand: CudaFunction,
    fn_unet_pack_input: CudaFunction,
    fn_unet_conv1x1: CudaFunction,
    fn_unet_conv3x3: CudaFunction,
    fn_unet_avgpool: CudaFunction,
    fn_unet_upconcat_1x1: CudaFunction,
    fn_unet_decode_composite: CudaFunction,
    fn_unet_pack_aux10: CudaFunction,
    // NeuralPT_WMMA (exp_025: gi_mode = 15)
    fn_nrw_transpose_pw_to_f16: CudaFunction,
    fn_nrw_init_rand: CudaFunction,
    fn_nrw_pack_unshuffle_nhwc: CudaFunction,
    fn_nrw_pack_nchw_to_nhwc: CudaFunction,
    fn_nrw_pw_wmma_nhwc: CudaFunction,
    fn_nrw_dw3x3_nhwc: CudaFunction,
    fn_nrw_avgpool2x2_nhwc: CudaFunction,
    fn_nrw_up2x_concat_nhwc: CudaFunction,
    fn_nrw_unpack_head_to_nchw: CudaFunction,
    fn_nrw_decode_composite: CudaFunction,
    fn_nrw_pack_capture_nchw: CudaFunction,
    // NeuralPT_Res (exp_026: gi_mode = 16)
    fn_nrw2_pregather_full: CudaFunction,
    fn_nrw2_pack_unshuffle_nhwc: CudaFunction,
    fn_nrw2_decode_composite: CudaFunction,
    fn_nrw2_capture_pack: CudaFunction,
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
    // Dual SVGF + Temporal Sun/Direct Shadow Filter + PCSS Direct Shadow + Vol Smooth
    fn_spec_cb_recon: CudaFunction,
    fn_dual_temporal: CudaFunction,
    fn_dual_variance: CudaFunction,
    fn_diff_atrous: CudaFunction,
    fn_spec_atrous: CudaFunction,
    fn_sun_vis_temporal: CudaFunction,
    fn_direct_temporal: CudaFunction,
    fn_direct_shadow_atrous: CudaFunction,
    fn_vol_smooth: CudaFunction,
    fn_dual_composite: CudaFunction,
    fn_taa_resolve: CudaFunction,
    fn_kpcn_taa_unbiased: CudaFunction,
    // Zero-Data Online Nonlinear-N2N KPN + NRD ReBLUR (exp_027: gi_mode = 17)
    fn_tlas_kpn_collect: CudaFunction,
    fn_kpn_predict: CudaFunction,
    fn_kpn_temporal: CudaFunction,
    fn_kpn_spatial: CudaFunction,
    fn_kpn_direct: CudaFunction,
    fn_kpn_train_grads: CudaFunction,
    fn_kpn_adamw_ema: CudaFunction,
    // Pre-trained Convex Spatiotemporal KPCN-WMMA (exp_031: gi_mode = 19)
    fn_kpcn_init_rand: CudaFunction,
    fn_kpcn_reproject: CudaFunction,
    fn_kpcn_reproject_blend_nosplit: CudaFunction,
    fn_kpcn_pack_nhwc: CudaFunction,
    fn_kpcn_blend: CudaFunction,
    fn_kpcn_spatial: CudaFunction,
    fn_kpcn_composite: CudaFunction,
    fn_kpcn_p0_tiled: CudaFunction,
    fn_kpcn_p1_packed: CudaFunction,
    fn_kpcn_p2_composite: CudaFunction,
    // exp_039a: Lean pure-SMEM symmetric conservative specular kernels (dz == 0)
    fn_sym_spec_p0_fixed8: CudaFunction,
    fn_sym_spec_p0_lazy: CudaFunction,
    fn_sym_spec_p1_fixed8: CudaFunction,
    fn_sym_spec_p1_lazy: CudaFunction,
    fn_sym_spec_p2_fixed8: CudaFunction,
    fn_sym_spec_p2_lazy: CudaFunction,
    fn_sym_spec_audit_edges: CudaFunction,
    // exp_037: NeDO Symmetric Bounded-Conductance Residual Flux Solver (unc_mode = 10..12)
    fn_nedo_init_params: CudaFunction,
    fn_nedo_extract_r0_var: CudaFunction,
    fn_nedo_node_embed: CudaFunction,
    fn_nedo_edges_k0_smem: CudaFunction,
    fn_nedo_edges_k: CudaFunction,
    fn_nedo_sum_s_k: CudaFunction,
    fn_nedo_flux_k: CudaFunction,
    fn_nedo_flux_k2_comp: CudaFunction,
    // exp_042 Path B: Online Neural Visibility Cache (NVC)
    _mod_nvc: Arc<CudaModule>,
    fn_hwrt_restir_spatial_emit_nvc: CudaFunction,
    fn_hwrt_restir_spatial_finish_nvc: CudaFunction,
    fn_v5_mb3_filter_sh_nvc: CudaFunction,
    fn_v5_mb3_accum_shadow_nvc: CudaFunction,
    fn_nvc_train_bce: CudaFunction,
    fn_nvc_adamw_step: CudaFunction,
    fn_nvc_ema_decay: CudaFunction,
    fn_nvc_ema_update: CudaFunction,
    fn_nedo_tr_scatter: CudaFunction,
    fn_nedo_tr_load: CudaFunction,
    fn_nedo_tr_fwd_node: CudaFunction,
    fn_nedo_tr_fwd_edges: CudaFunction,
    fn_nedo_tr_sum_s: CudaFunction,
    fn_nedo_tr_fwd_flux: CudaFunction,
    fn_nedo_tr_loss_grad: CudaFunction,
    fn_nedo_tr_bwd_flux: CudaFunction,
    fn_nedo_tr_bwd_symnorm: CudaFunction,
    fn_nedo_tr_bwd_edges: CudaFunction,
    fn_nedo_tr_bwd_rbar: CudaFunction,
    fn_nedo_tr_bwd_node: CudaFunction,
    fn_nedo_adam: CudaFunction,
    fn_nedo_sync_f16: CudaFunction,
    fn_nedo_wmma_prep_k0: CudaFunction,
    fn_nedo_h8_embed: CudaFunction,
    fn_nedo_fast_fused_k0_h16: CudaFunction,
    fn_nedo_fast_fused_k0_h8: CudaFunction,
    fn_nedo_fast_fused_k0_frz: CudaFunction,
    fn_nedo_fast_fused_k: CudaFunction,
    fn_nedo_fast_sum_s: CudaFunction,
    fn_nedo_fast_bwd_node: CudaFunction,
    fn_nedo38_edges_k0_audit: CudaFunction,
    fn_nedo38_flux_k_audit: CudaFunction,
    fn_nedo38_tr_scatter: CudaFunction,
    fn_nedo38_tr_fwd_edges: CudaFunction,
    fn_nedo38_tr_sum_s: CudaFunction,
    fn_nedo38_tr_fwd_flux: CudaFunction,
    fn_nedo38_tr_loss_grad: CudaFunction,
    fn_nedo38_tr_bwd_flux: CudaFunction,
    fn_nedo38_tr_bwd_symnorm: CudaFunction,
    fn_nedo38_tr_bwd_edges: CudaFunction,
    fn_nedo38_fused_k0_h8: CudaFunction,
    fn_nedo38_fused_k0_frz: CudaFunction,
    fn_nedo38_fused_k: CudaFunction,
    fn_nedo38_sum_s: CudaFunction,
    fn_nedo38_prep_r0_only: CudaFunction,
    fn_nedo38_prep_and_h8: CudaFunction,
}

impl CudaAaaGiKernels {
    pub fn new(eng: &CudaEngine) -> Result<Self, DriverError> {
        let mod_tlas = eng.ctx.load_module(Ptx::from_binary(TLAS_TRACE_CUBIN.to_vec()))?;
        let mod_wmma = eng.ctx.load_module(Ptx::from_binary(HASH_NRC_WMMA_CUBIN.to_vec()))?;
        let mod_nbsrf = eng.ctx.load_module(Ptx::from_binary(HASH_NBSRF_CUBIN.to_vec()))?;
        let mod_v3 = eng.ctx.load_module(Ptx::from_binary(HASH_NBSRF_V3_CUBIN.to_vec()))?;
        let mod_v4 = eng.ctx.load_module(Ptx::from_binary(HASH_NBSRF_V4_CUBIN.to_vec()))?;
        let mod_v5 = eng.ctx.load_module(Ptx::from_binary(HASH_NBSRF_V5_CUBIN.to_vec()))?;
        let mod_v6 = eng.ctx.load_module(Ptx::from_binary(HASH_NBSRF_V6_CUBIN.to_vec()))?;
        let mod_muller = eng.ctx.load_module(Ptx::from_binary(HASH_NRC_MULLER_CUBIN.to_vec()))?;
        let mod_nf = eng.ctx.load_module(Ptx::from_binary(HASH_NEURAL_FIELD_CUBIN.to_vec()))?;
        let mod_unet = eng.ctx.load_module(Ptx::from_binary(NEURAL_RECON_UNET_CUBIN.to_vec()))?;
        let mod_nrw = eng.ctx.load_module(Ptx::from_binary(NEURAL_RECON_WMMA_CUBIN.to_vec()))?;
        let mod_svgf = eng.ctx.load_module(Ptx::from_binary(SVGF_DUAL_CUBIN.to_vec()))?;
        let mod_kpn = eng.ctx.load_module(Ptx::from_binary(ONLINE_KPN_REBLUR_CUBIN.to_vec()))?;
        let mod_kpcn = eng.ctx.load_module(Ptx::from_binary(KPCN_WMMA_CUBIN.to_vec()))?;
        let mod_nedo = eng.ctx.load_module(Ptx::from_binary(NEDO_FLUX_CUBIN.to_vec()))?;
        let mod_nvc = eng.ctx.load_module(Ptx::from_binary(HASH_NVC_CUBIN.to_vec()))?;
        Ok(Self {
            fn_gbuffer: mod_tlas.load_function("tlas_gbuffer_kernel")?,
            fn_restir_init: mod_tlas.load_function("tlas_restir_initial_kernel")?,
            fn_restir_spatial: mod_tlas.load_function("tlas_restir_spatial_kernel")?,
            fn_gi_query: mod_tlas.load_function("tlas_gi_query_kernel")?,
            fn_collect_train: mod_tlas.load_function("tlas_collect_train_paths_kernel")?,
            fn_pure_mc: mod_tlas.load_function("tlas_pure_mc_kernel")?,
            fn_pure_mc_decomp: mod_tlas.load_function("tlas_pure_mc_decomp_kernel")?,
            fn_restir_gi_init: mod_tlas.load_function("tlas_restir_gi_initial_kernel")?,
            fn_restir_gi_spatial: mod_tlas.load_function("tlas_restir_gi_spatial_kernel")?,
            fn_hwrt_shade_gbuf: mod_tlas.load_function("tlas_shade_gbuffer_from_hwrt_kernel")?,
            fn_hwrt_restir_init_emit: mod_tlas.load_function("tlas_restir_initial_emit_rays_kernel")?,
            fn_hwrt_restir_init_finish: mod_tlas.load_function("tlas_restir_initial_finish_kernel")?,
            fn_hwrt_restir_spatial_emit: mod_tlas.load_function("tlas_restir_spatial_emit_rays_kernel")?,
            fn_hwrt_restir_spatial_emit_fast: mod_tlas.load_function("tlas_restir_spatial_emit_rays_fast_kernel")?,
            fn_hwrt_restir_spatial_finish: mod_tlas.load_function("tlas_restir_spatial_finish_kernel")?,
            fn_hwrt_gi_emit_spec: mod_tlas.load_function("tlas_gi_emit_spec_rays_kernel")?,
            fn_hwrt_gi_finish_spec: mod_tlas.load_function("tlas_gi_finish_spec_rays_kernel")?,
            fn_sun_shadow_sw: mod_tlas.load_function("tlas_sun_shadow_sw_kernel")?,
            fn_sun_shadow_emit: mod_tlas.load_function("tlas_sun_shadow_emit_rays_kernel")?,
            fn_sun_shadow_finish: mod_tlas.load_function("tlas_sun_shadow_finish_kernel")?,
            fn_trace_batch_sw: mod_tlas.load_function("tlas_trace_batch_sw_kernel")?,
            fn_cv_emit_rays: mod_tlas.load_function("tlas_cv_emit_rays_kernel")?,
            fn_cv_shade_hits: mod_tlas.load_function("tlas_cv_shade_hits_kernel")?,
            fn_collect_shadow_ao_v3: mod_tlas.load_function("tlas_collect_shadow_ao_v3_kernel")?,
            fn_v3_sun_sw: mod_tlas.load_function("tlas_v3_sun_sw_kernel")?,
            fn_v3_sun_emit: mod_tlas.load_function("tlas_v3_sun_emit_kernel")?,
            fn_v3_gi_emit_rays: mod_tlas.load_function("tlas_v3_gi_emit_rays_kernel")?,
            fn_v3_gi_shade_hits: mod_tlas.load_function("tlas_v3_gi_shade_hits_kernel")?,
            fn_v3_sync_f16: mod_v3.load_function("hash_nbsrf_v3_sync_fp16_kernel")?,
            fn_v3_eval_primary: mod_v3.load_function("hash_nbsrf_v3_eval_primary_kernel")?,
            fn_v3_eval_tail: mod_v3.load_function("hash_nbsrf_v3_eval_tail_kernel")?,
            fn_v3_eval_cv_bounce: mod_v3.load_function("hash_nbsrf_v3_eval_cv_bounce_kernel")?,
            fn_v3_train_head_wmma: mod_v3.load_function("hash_nbsrf_v3_train_head_wmma_kernel")?,
            fn_v3_adamw_ema: mod_v3.load_function("hash_nbsrf_v3_adamw_ema_step_kernel")?,
            fn_collect_train_v4: mod_tlas.load_function("tlas_collect_v4_train_kernel")?,
            fn_collect_shadow_ao_v4: mod_tlas.load_function("tlas_collect_shadow_ao_v4_kernel")?,
            fn_v4_sun_sw: mod_tlas.load_function("tlas_v4_sun_sw_kernel")?,
            fn_v4_sun_emit: mod_tlas.load_function("tlas_v4_sun_emit_kernel")?,
            fn_v4_gi_emit_rays: mod_tlas.load_function("tlas_v4_gi_emit_rays_kernel")?,
            fn_v4_sync_f16: mod_v4.load_function("hash_nbsrf_v4_sync_fp16_kernel")?,
            fn_v4_eval_primary: mod_v4.load_function("hash_nbsrf_v4_eval_primary_kernel")?,
            fn_v4_eval_tail: mod_v4.load_function("hash_nbsrf_v4_eval_tail_kernel")?,
            fn_v4_backup_targets: mod_v4.load_function("hash_nbsrf_v4_backup_targets_kernel")?,
            fn_v4_eval_cv_bounce: mod_v4.load_function("hash_nbsrf_v4_eval_cv_bounce_kernel")?,
            fn_v4_train_head_wmma: mod_v4.load_function("hash_nbsrf_v4_train_head_wmma_kernel")?,
            fn_v4_adamw_ema: mod_v4.load_function("hash_nbsrf_v4_adamw_ema_step_kernel")?,
            fn_v4_fused_recon: mod_svgf.load_function("svgf_v4_fused_recon_kernel")?,
            fn_v4_direct_recon: mod_svgf.load_function("svgf_v4_direct_recon_kernel")?,
            fn_collect_train_v5: mod_tlas.load_function("tlas_collect_v5_train_kernel")?,
            fn_collect_train_v5_bd: mod_tlas.load_function("tlas_collect_v5_train_bd_kernel")?,
            fn_psr_emit: mod_tlas.load_function("tlas_psr_emit_kernel")?,
            fn_psr_shade: mod_tlas.load_function("tlas_psr_shade_kernel")?,
            fn_set_ggx_alpha_min: mod_tlas.load_function("tlas_set_ggx_alpha_min_kernel")?,
            fn_v5_gi_emit_rays: mod_tlas.load_function("tlas_v5_gi_emit_rays_kernel")?,
            fn_v5_gi_shade_hits: mod_tlas.load_function("tlas_v5_gi_shade_hits_kernel")?,
            fn_copy_ray_pair: mod_tlas.load_function("tlas_copy_ray_pair_kernel")?,
            fn_v5_mb3_shade_b1: mod_tlas.load_function("tlas_v5_mb3_shade_b1_kernel")?,
            fn_v5_mb3_shade_bnext: mod_tlas.load_function("tlas_v5_mb3_shade_bnext_kernel")?,
            fn_v5_mb3_accum_shadow: mod_tlas.load_function("tlas_v5_mb3_accum_shadow_kernel")?,
            fn_v5_mb3_finalize_cv: mod_tlas.load_function("tlas_v5_mb3_finalize_cv_kernel")?,
            fn_v5_sync_f16: mod_v5.load_function("hash_nbsrf_v5_sync_fp16_kernel")?,
            fn_v5_eval_primary: mod_v5.load_function("hash_nbsrf_v5_eval_primary_kernel")?,
            fn_v5_eval_primary_fast: {
                let f = mod_v5.load_function("hash_nbsrf_v5_eval_primary_fast_kernel")?;
                let _ = f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    50,
                );
                f
            },
            fn_v5_eval_primary_checker: {
                let f = mod_v5.load_function("hash_nbsrf_v5_eval_primary_checker_kernel")?;
                let _ = f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    50,
                );
                f
            },
            fn_v5_eval_tail: mod_v5.load_function("hash_nbsrf_v5_eval_tail_kernel")?,
            fn_v5_eval_tail_fast: {
                let f = mod_v5.load_function("hash_nbsrf_v5_eval_tail_fast_kernel")?;
                let _ = f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    50,
                );
                f
            },
            fn_v5_backup_targets: mod_v5.load_function("hash_nbsrf_v5_backup_targets_kernel")?,
            fn_v5_eval_cv_bounce: mod_v5.load_function("hash_nbsrf_v5_eval_cv_bounce_kernel")?,
            fn_v5_eval_cv_bounce_fast: {
                let f = mod_v5.load_function("hash_nbsrf_v5_eval_cv_bounce_fast_kernel")?;
                let _ = f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    50,
                );
                f
            },
            fn_v5_train_head_wmma: mod_v5.load_function("hash_nbsrf_v5_train_head_wmma_kernel")?,
            fn_v5_adamw_ema: mod_v5.load_function("hash_nbsrf_v5_adamw_ema_step_kernel")?,
            fn_v6_gi_emit_rays: mod_tlas.load_function("tlas_v6_gi_emit_rays_kernel")?,
            fn_v6_gi_shade_hits: mod_tlas.load_function("tlas_v6_gi_shade_hits_kernel")?,
            fn_v6_sync_f16: mod_v6.load_function("hash_nbsrf_v6_sync_fp16_kernel")?,
            fn_v6_eval_primary: mod_v6.load_function("hash_nbsrf_v6_eval_primary_kernel")?,
            fn_v6_eval_tail: mod_v6.load_function("hash_nbsrf_v6_eval_tail_kernel")?,
            fn_v6_backup_targets: mod_v6.load_function("hash_nbsrf_v6_backup_targets_kernel")?,
            fn_v6_finalize_harvest: mod_v6.load_function("hash_nbsrf_v6_finalize_harvest_kernel")?,
            fn_v6_push_replay: mod_v6.load_function("hash_nbsrf_v6_push_replay_kernel")?,
            fn_v6_sample_replay: mod_v6.load_function("hash_nbsrf_v6_sample_replay_kernel")?,
            fn_v6_eval_cv_bounce: mod_v6.load_function("hash_nbsrf_v6_eval_cv_bounce_kernel")?,
            fn_v6_train_head_wmma: mod_v6.load_function("hash_nbsrf_v6_train_head_wmma_kernel")?,
            fn_v6_adamw_ema: mod_v6.load_function("hash_nbsrf_v6_adamw_ema_step_kernel")?,
            fn_collect_train_muller: mod_tlas.load_function("tlas_collect_muller_train_kernel")?,
            fn_muller_gi_emit_b1: mod_tlas.load_function("tlas_muller_gi_emit_b1_kernel")?,
            fn_muller_gi_finish_b1: mod_tlas.load_function("tlas_muller_gi_finish_b1_kernel")?,
            fn_muller_sync_f16: mod_muller.load_function("hash_muller_sync_fp16_kernel")?,
            fn_muller_eval_wmma: mod_muller.load_function("hash_muller_eval_wmma_kernel")?,
            fn_muller_eval_tail: mod_muller.load_function("hash_muller_eval_tail_kernel")?,
            fn_muller_backup_targets: mod_muller.load_function("hash_muller_backup_targets_kernel")?,
            fn_muller_train_wmma: mod_muller.load_function("hash_muller_train_wmma_kernel")?,
            fn_muller_adamw_ema: mod_muller.load_function("hash_muller_adamw_ema_step_kernel")?,
            fn_nf_collect_train: mod_tlas.load_function("tlas_nf_collect_train_kernel")?,
            fn_sparse_probe_emit: mod_tlas.load_function("tlas_sparse_probe_emit_kernel")?,
            fn_sparse_probe_finish: mod_tlas.load_function("tlas_sparse_probe_finish_kernel")?,
            fn_npt_emit_hybrid: mod_tlas.load_function("tlas_npt_emit_hybrid_kernel")?,
            fn_npt_finish_hybrid: mod_tlas.load_function("tlas_npt_finish_hybrid_kernel")?,
            fn_nf_init_params: mod_nf.load_function("nf_init_params_kernel")?,
            fn_nf_sync_f16: mod_nf.load_function("nf_sync_fp16_kernel")?,
            fn_nf_eval_primary: mod_nf.load_function("nf_eval_primary_gbuf_kernel")?,
            fn_nf_eval_tail: mod_nf.load_function("nf_eval_tail_kernel")?,
            fn_nf_backup_targets: mod_nf.load_function("nf_backup_targets_kernel")?,
            fn_nf_train_step: mod_nf.load_function("nf_train_step_kernel")?,
            fn_nf_adamw_ema: mod_nf.load_function("nf_adamw_ema_step_kernel")?,
            fn_nf_merge_probes: mod_nf.load_function("nf_merge_probes_kernel")?,
            fn_orecon_init: mod_nf.load_function("orecon_init_params_kernel")?,
            fn_orecon_train_probes: mod_nf.load_function("orecon_train_probes_kernel")?,
            fn_orecon_adamw: mod_nf.load_function("orecon_adamw_step_kernel")?,
            fn_orecon_infer_composite: mod_nf.load_function("orecon_infer_composite_kernel")?,
            fn_unet_init_rand: mod_unet.load_function("unet_init_random_weights_kernel")?,
            fn_unet_pack_input: mod_unet.load_function("unet_pack_input_kernel")?,
            fn_unet_conv1x1: mod_unet.load_function("unet_conv1x1_nchw_kernel")?,
            fn_unet_conv3x3: mod_unet.load_function("unet_conv3x3_nchw_kernel")?,
            fn_unet_avgpool: mod_unet.load_function("unet_avgpool2x2_nchw_kernel")?,
            fn_unet_upconcat_1x1: mod_unet.load_function("unet_upconcat_conv1x1_relu_kernel")?,
            fn_unet_decode_composite: mod_unet.load_function("unet_decode_composite_kernel")?,
            fn_unet_pack_aux10: mod_unet.load_function("unet_pack_aux_meta_kernel")?,
            fn_nrw_transpose_pw_to_f16: mod_nrw.load_function("nrw_transpose_pw_to_f16_kernel")?,
            fn_nrw_init_rand: mod_nrw.load_function("nrw_init_random_weights_kernel")?,
            fn_nrw_pack_unshuffle_nhwc: mod_nrw.load_function("nrw_pack_unshuffle_nhwc_kernel")?,
            fn_nrw_pack_nchw_to_nhwc: mod_nrw.load_function("nrw_pack_nchw_to_nhwc_kernel")?,
            fn_nrw_pw_wmma_nhwc: mod_nrw.load_function("nrw_pw_wmma_nhwc_kernel")?,
            fn_nrw_dw3x3_nhwc: mod_nrw.load_function("nrw_dw3x3_nhwc_kernel")?,
            fn_nrw_avgpool2x2_nhwc: mod_nrw.load_function("nrw_avgpool2x2_nhwc_kernel")?,
            fn_nrw_up2x_concat_nhwc: mod_nrw.load_function("nrw_up2x_concat_nhwc_kernel")?,
            fn_nrw_unpack_head_to_nchw: mod_nrw.load_function("nrw_unpack_head_to_nchw_kernel")?,
            fn_nrw_decode_composite: mod_nrw.load_function("nrw_decode_composite_kernel")?,
            fn_nrw_pack_capture_nchw: mod_nrw.load_function("nrw_pack_capture_nchw_kernel")?,
            fn_nrw2_pregather_full: mod_nrw.load_function("nrw2_pregather_full_kernel")?,
            fn_nrw2_pack_unshuffle_nhwc: mod_nrw.load_function("nrw2_pack_unshuffle_nhwc_kernel")?,
            fn_nrw2_decode_composite: mod_nrw.load_function("nrw2_decode_composite_kernel")?,
            fn_nrw2_capture_pack: mod_nrw.load_function("nrw2_capture_pack_kernel")?,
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
            fn_sun_vis_temporal: mod_svgf.load_function("svgf_sun_vis_temporal_kernel")?,
            fn_direct_temporal: mod_svgf.load_function("svgf_direct_temporal_kernel")?,
            fn_direct_shadow_atrous: mod_svgf.load_function("svgf_direct_shadow_atrous_kernel")?,
            fn_vol_smooth: mod_svgf.load_function("svgf_vol_smooth_kernel")?,
            fn_dual_composite: mod_svgf.load_function("svgf_dual_composite_kernel")?,
            fn_taa_resolve: mod_svgf.load_function("svgf_taa_resolve_kernel")?,
            fn_kpcn_taa_unbiased: mod_svgf.load_function("kpcn_taa_unbiased_kernel")?,
            fn_tlas_kpn_collect: mod_tlas.load_function("tlas_kpn_n2n_collect_targets_kernel")?,
            fn_kpn_predict: mod_kpn.load_function("kpn_predict_controls_kernel")?,
            fn_kpn_temporal: mod_kpn.load_function("kpn_reblur_temporal_kernel")?,
            fn_kpn_spatial: mod_kpn.load_function("kpn_reblur_spatial_kernel")?,
            fn_kpn_direct: mod_kpn.load_function("kpn_reblur_direct_kernel")?,
            fn_kpn_train_grads: mod_kpn.load_function("kpn_n2n_train_grads_kernel")?,
            fn_kpn_adamw_ema: mod_kpn.load_function("kpn_adamw_ema_kernel")?,
            fn_kpcn_init_rand: mod_kpcn.load_function("kpcn_init_random_weights_kernel")?,
            fn_kpcn_reproject: mod_kpcn.load_function("kpcn_temporal_reproject_kernel")?,
            fn_kpcn_reproject_blend_nosplit: mod_kpcn.load_function("kpcn_reproject_blend_nosplit_kernel")?,
            fn_kpcn_pack_nhwc: mod_kpcn.load_function("kpcn_pack_unshuffle_nhwc_kernel")?,
            fn_kpcn_blend: mod_kpcn.load_function("kpcn_update_state_and_blend_kernel")?,
            fn_kpcn_spatial: mod_kpcn.load_function("kpcn_convex_spatial_kernel")?,
            fn_kpcn_composite: mod_kpcn.load_function("kpcn_composite_kernel")?,
            fn_kpcn_p0_tiled: mod_kpcn.load_function("kpcn_spatial_p0_tiled_kernel")?,
            fn_kpcn_p1_packed: mod_kpcn.load_function("kpcn_spatial_p1_packed_kernel")?,
            fn_kpcn_p2_composite: mod_kpcn.load_function("kpcn_spatial_p2_composite_kernel")?,
            fn_sym_spec_p0_fixed8: mod_kpcn.load_function("kpcn_sym_spec_p0_fixed8_kernel")?,
            fn_sym_spec_p0_lazy: mod_kpcn.load_function("kpcn_sym_spec_p0_lazy_kernel")?,
            fn_sym_spec_p1_fixed8: mod_kpcn.load_function("kpcn_sym_spec_p1_fixed8_kernel")?,
            fn_sym_spec_p1_lazy: mod_kpcn.load_function("kpcn_sym_spec_p1_lazy_kernel")?,
            fn_sym_spec_p2_fixed8: mod_kpcn.load_function("kpcn_sym_spec_p2_comp_fixed8_kernel")?,
            fn_sym_spec_p2_lazy: mod_kpcn.load_function("kpcn_sym_spec_p2_comp_lazy_kernel")?,
            fn_sym_spec_audit_edges: mod_kpcn.load_function("kpcn_sym_spec_audit_edges_kernel")?,
            fn_nedo_init_params: mod_nedo.load_function("nedo_init_params_kernel")?,
            fn_nedo_extract_r0_var: mod_nedo.load_function("nedo_extract_r0_and_var_kernel")?,
            fn_nedo_node_embed: mod_nedo.load_function("nedo_node_embed_kernel")?,
            fn_nedo_edges_k0_smem: mod_nedo.load_function("nedo_edges_k0_smem_kernel")?,
            fn_nedo_edges_k: mod_nedo.load_function("nedo_edges_k_kernel")?,
            fn_nedo_sum_s_k: mod_nedo.load_function("nedo_sum_s_k_kernel")?,
            fn_nedo_flux_k: mod_nedo.load_function("nedo_flux_k_kernel")?,
            fn_nedo_flux_k2_comp: mod_nedo.load_function("nedo_flux_k2_composite_kernel")?,
            fn_hwrt_restir_spatial_emit_nvc: mod_tlas.load_function("tlas_restir_spatial_emit_rays_nvc_kernel")?,
            fn_hwrt_restir_spatial_finish_nvc: mod_tlas.load_function("tlas_restir_spatial_finish_nvc_kernel")?,
            fn_v5_mb3_filter_sh_nvc: mod_tlas.load_function("tlas_v5_mb3_filter_sh_nvc_kernel")?,
            fn_v5_mb3_accum_shadow_nvc: mod_tlas.load_function("tlas_v5_mb3_accum_shadow_nvc_kernel")?,
            fn_nvc_train_bce: mod_nvc.load_function("nvc_train_bce_kernel")?,
            fn_nvc_adamw_step: mod_nvc.load_function("nvc_adamw_step_kernel")?,
            fn_nvc_ema_decay: mod_nvc.load_function("nvc_ema_decay_kernel")?,
            fn_nvc_ema_update: mod_nvc.load_function("nvc_ema_update_kernel")?,
            _mod_nvc: mod_nvc,
            fn_nedo_tr_scatter: mod_nedo.load_function("nedo_train_scatter_targets_kernel")?,
            fn_nedo_tr_load: mod_nedo.load_function("nedo_train_load_prev_tiles_kernel")?,
            fn_nedo_tr_fwd_node: mod_nedo.load_function("nedo_train_fwd_node_kernel")?,
            fn_nedo_tr_fwd_edges: mod_nedo.load_function("nedo_train_fwd_edges_kernel")?,
            fn_nedo_tr_sum_s: mod_nedo.load_function("nedo_train_sum_s_kernel")?,
            fn_nedo_tr_fwd_flux: mod_nedo.load_function("nedo_train_fwd_flux_kernel")?,
            fn_nedo_tr_loss_grad: mod_nedo.load_function("nedo_train_loss_grad_kernel")?,
            fn_nedo_tr_bwd_flux: mod_nedo.load_function("nedo_train_bwd_flux_kernel")?,
            fn_nedo_tr_bwd_symnorm: mod_nedo.load_function("nedo_train_bwd_symnorm_s_kernel")?,
            fn_nedo_tr_bwd_edges: mod_nedo.load_function("nedo_train_bwd_edges_kernel")?,
            fn_nedo_tr_bwd_rbar: mod_nedo.load_function("nedo_train_bwd_rbar_to_r_kernel")?,
            fn_nedo_tr_bwd_node: mod_nedo.load_function("nedo_train_bwd_node_kernel")?,
            fn_nedo_adam: mod_nedo.load_function("nedo_adam_step_kernel")?,
            fn_nedo_sync_f16: mod_nedo.load_function("nedo_sync_wmma_f16_kernel")?,
            fn_nedo_wmma_prep_k0: mod_nedo.load_function("nedo_wmma_prep_k0_kernel")?,
            fn_nedo_h8_embed: mod_nedo.load_function("nedo_fast_h8_embed_kernel")?,
            fn_nedo_fast_fused_k0_h16: mod_nedo.load_function("nedo_fast_fused_k0_h16_kernel")?,
            fn_nedo_fast_fused_k0_h8: mod_nedo.load_function("nedo_fast_fused_k0_h8_kernel")?,
            fn_nedo_fast_fused_k0_frz: mod_nedo.load_function("nedo_fast_fused_k0_frozen_kernel")?,
            fn_nedo_fast_fused_k: mod_nedo.load_function("nedo_fast_fused_k_kernel")?,
            fn_nedo_fast_sum_s: mod_nedo.load_function("nedo_fast_sum_s_kernel")?,
            fn_nedo_fast_bwd_node: mod_nedo.load_function("nedo_fast_bwd_node_kernel")?,
            fn_nedo38_edges_k0_audit: mod_nedo.load_function("nedo38_edges_k0_audit_kernel")?,
            fn_nedo38_flux_k_audit: mod_nedo.load_function("nedo38_flux_k_audit_kernel")?,
            fn_nedo38_tr_scatter: mod_nedo.load_function("nedo38_train_scatter_targets_kernel")?,
            fn_nedo38_tr_fwd_edges: mod_nedo.load_function("nedo38_train_fwd_edges_kernel")?,
            fn_nedo38_tr_sum_s: mod_nedo.load_function("nedo38_train_sum_s_kernel")?,
            fn_nedo38_tr_fwd_flux: mod_nedo.load_function("nedo38_train_fwd_flux_kernel")?,
            fn_nedo38_tr_loss_grad: mod_nedo.load_function("nedo38_train_loss_grad_kernel")?,
            fn_nedo38_tr_bwd_flux: mod_nedo.load_function("nedo38_train_bwd_flux_kernel")?,
            fn_nedo38_tr_bwd_symnorm: mod_nedo.load_function("nedo38_train_bwd_symnorm_s_kernel")?,
            fn_nedo38_tr_bwd_edges: mod_nedo.load_function("nedo38_train_bwd_edges_kernel")?,
            fn_nedo38_fused_k0_h8: mod_nedo.load_function("nedo38_fused_k0_h8_kernel")?,
            fn_nedo38_fused_k0_frz: mod_nedo.load_function("nedo38_fused_k0_frozen_kernel")?,
            fn_nedo38_fused_k: mod_nedo.load_function("nedo38_fused_k_kernel")?,
            fn_nedo38_sum_s: mod_nedo.load_function("nedo38_sum_s_kernel")?,
            fn_nedo38_prep_r0_only: mod_nedo.load_function("nedo38_prep_r0_only_kernel")?,
            fn_nedo38_prep_and_h8: mod_nedo.load_function("nedo38_prep_and_h8_embed_kernel")?,
            _mod_tlas: mod_tlas,
            _mod_wmma: mod_wmma,
            _mod_nbsrf: mod_nbsrf,
            _mod_v3: mod_v3,
            _mod_v4: mod_v4,
            _mod_v5: mod_v5,
            _mod_muller: mod_muller,
            _mod_nf: mod_nf,
            _mod_unet: mod_unet,
            _mod_svgf: mod_svgf,
            _mod_kpn: mod_kpn,
            _mod_kpcn: mod_kpcn,
            _mod_nedo: mod_nedo,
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

fn init_nbsrf_v3_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; V3_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0x94D049BB133111EB);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..V3_GRID_END {
        p[i] = next_u() * 2e-3;
    }
    let scale_h = (2.0f32 / V3_H_DIM as f32).sqrt();
    for (head_id, base) in [V3_HEAD_DIFF_BASE, V3_HEAD_SPEC_BASE, V3_HEAD_SHAD_BASE].into_iter().enumerate() {
        for i in 0..(V3_H_DIM * V3_H_DIM) {
            p[base + V3_OFF_W0 + i] = next_u() * 2.0 * scale_h * 0.7;
            p[base + V3_OFF_W1 + i] = next_u() * 2.0 * scale_h * 0.7;
        }
        for i in 0..(4 * V3_H_DIM) {
            p[base + V3_OFF_W2 + i] = next_u() * 0.15;
        }
        if head_id == 2 {
            // Head 2 (Shadow+AO): sigmoid(0)=0.5 vis/ao, softplus(0)=0.69 sigma_shad -> traces edges safely on cold start!
            for c in 0..4 {
                p[base + V3_OFF_B2 + c] = 0.0;
            }
        } else {
            for c in 0..3 {
                p[base + V3_OFF_B2 + c] = -2.5;
            }
            p[base + V3_OFF_B2 + 3] = -0.3;
        }
    }
    p
}

fn init_nbsrf_v4_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; V4_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0xD6E8FEB86659FD93);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..V4_GRID_END {
        p[i] = next_u() * 2e-3;
    }
    let scale_h = (2.0f32 / V4_H_DIM as f32).sqrt();
    for (head_id, base) in [V4_HEAD_DIFF_BASE, V4_HEAD_SPEC_BASE, V4_HEAD_SHAD_BASE].into_iter().enumerate() {
        for i in 0..(V4_H_DIM * V4_H_DIM) {
            p[base + V4_OFF_W0 + i] = next_u() * 2.0 * scale_h * 0.7;
            p[base + V4_OFF_W1 + i] = next_u() * 2.0 * scale_h * 0.7;
        }
        for i in 0..(V4_OUT_DIM * V4_H_DIM) {
            p[base + V4_OFF_W2 + i] = next_u() * 0.14;
        }
        if head_id == 2 {
            for c in 0..V4_OUT_DIM {
                p[base + V4_OFF_B2 + c] = 0.0;
            }
        } else if head_id == 0 {
            for c in 0..3 {
                p[base + V4_OFF_B2 + c] = -2.5;
                p[base + V4_OFF_B2 + 4 + c] = -2.5;
            }
            p[base + V4_OFF_B2 + 3] = -0.3;
        } else {
            for c in 0..3 {
                p[base + V4_OFF_B2 + c] = -2.5;
            }
            p[base + V4_OFF_B2 + 3] = -0.3;
            p[base + V4_OFF_B2 + 4] = 0.0;
            p[base + V4_OFF_B2 + 5] = -0.3;
        }
    }
    p
}

fn init_nbsrf_v5_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; V5_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0x5A8279996ED9EBA1);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..V5_GRID_END {
        p[i] = next_u() * 2e-3;
    }
    let scale_h = (2.0f32 / V5_H_DIM as f32).sqrt();
    for (head_id, base) in [V5_HEAD_DIFF_BASE, V5_HEAD_SPEC_BASE, V5_HEAD_SHAD_BASE].into_iter().enumerate() {
        for i in 0..(V5_H_DIM * V5_H_DIM) {
            p[base + V5_OFF_W0 + i] = next_u() * 2.0 * scale_h * 0.7;
            p[base + V5_OFF_W1 + i] = next_u() * 2.0 * scale_h * 0.7;
        }
        for i in 0..(4 * V5_H_DIM) {
            p[base + V5_OFF_W2 + i] = next_u() * 0.15;
        }
        if head_id == 2 {
            for c in 0..4 {
                p[base + V5_OFF_B2 + c] = 0.0;
            }
        } else {
            for c in 0..3 {
                p[base + V5_OFF_B2 + c] = -2.5;
            }
            p[base + V5_OFF_B2 + 3] = -0.3;
        }
    }
    // Path Guiding linear head over Head 0 s_a2: zero direction, low initial confidence sigmoid(-1.5) ~= 0.18
    for i in 0..(4 * V5_H_DIM) {
        p[V5_GUIDE_BASE + V5_GUIDE_W2_OFF + i] = next_u() * 0.05;
    }
    for c in 0..3 {
        p[V5_GUIDE_BASE + V5_GUIDE_B2_OFF + c] = 0.0;
    }
    p[V5_GUIDE_BASE + V5_GUIDE_B2_OFF + 3] = -1.5;
    p
}

fn init_nbsrf_v6_params(seed: u64) -> Vec<f32> {
    let mut p = init_nbsrf_v5_params(seed);
    p.resize(V6_TOTAL_PARAMS, 0.0);
    // SH2 residual head initialized strictly to 0.0 so frame 0 equals isotropic base cleanly (convex linear regression).
    p
}

fn init_muller_params(seed: u64) -> Vec<f32> {
    let mut p = vec![0.0f32; MULLER_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0x4D55_4C4C_6364_6539);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    for i in 0..MULLER_GRID_PARAMS {
        p[i] = next_u() * 2e-3;
    }
    let scale_h = (2.0f32 / MULLER_H_DIM as f32).sqrt();
    let mlp_off = MULLER_GRID_PARAMS;
    let layer_stride = MULLER_H_DIM * MULLER_H_DIM + MULLER_H_DIM;
    for l in 0..4 {
        let lo = mlp_off + l * layer_stride;
        for i in 0..(MULLER_H_DIM * MULLER_H_DIM) {
            p[lo + i] = next_u() * 2.0 * scale_h;
        }
    }
    let w4_off = mlp_off + 4 * layer_stride;
    for i in 0..(3 * MULLER_H_DIM) {
        p[w4_off + i] = next_u() * 0.15;
    }
    let b4_off = w4_off + 3 * MULLER_H_DIM;
    for c in 0..3 {
        p[b4_off + c] = -2.2;
    }
    p
}

fn init_kpn_params(seed: u64, rand_out: bool) -> Vec<f32> {
    let mut p = vec![0.0f32; KPN_TOTAL_PARAMS];
    let mut st = seed.wrapping_add(0x4B50_4E31_6364_6539);
    let mut next_u = || -> f32 {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((st >> 32) as u32 & 0x00FFFFFF) as f32 / 16777216.0 - 0.5
    };
    if rand_out {
        for i in 0..KPN_HASH_PARAMS {
            p[i] = next_u() * 0.25;
        }
    } else {
        for i in 0..KPN_HASH_PARAMS {
            p[i] = next_u() * 0.04;
        }
    }
    let w0_off = KPN_HASH_PARAMS;
    for i in 0..(KPN_H_DIM * KPN_IN_DIM) {
        p[w0_off + i] = next_u() * 0.20;
    }
    let w1_off = w0_off + KPN_H_DIM * KPN_IN_DIM + KPN_H_DIM;
    for i in 0..(KPN_H_DIM * KPN_H_DIM) {
        p[w1_off + i] = next_u() * 0.20;
    }
    if rand_out {
        for i in KPN_W2_OFF..KPN_TOTAL_PARAMS {
            p[i] = next_u() * 0.65;
        }
    } else {
        // Tiny nonzero W2 lets gradients reach W1/W0/Hash from frame 0 while starting near identity ctrl=1.0
        for i in KPN_W2_OFF..(KPN_W2_OFF + KPN_OUT_DIM * KPN_H_DIM) {
            p[i] = next_u() * 0.05;
        }
    }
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
    pub has_sun: bool,
    cur_ggx_alpha_min: f32,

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

    // N-BSRF 3.0 Neural-First (3 decoupled grids + 64-wide WMMA heads + Shadow/AO probes + mirror spec_hit_t)
    pub v3_adam_step: usize,
    d_v3_params: CudaSlice<f32>,
    d_v3_params_ema: CudaSlice<f32>,
    d_v3_f16_t: CudaSlice<u16>,
    d_v3_f16_nt: CudaSlice<u16>,
    d_v3_ema_f16_t: CudaSlice<u16>,
    d_v3_ema_f16_nt: CudaSlice<u16>,
    d_v3_m: CudaSlice<f32>,
    d_v3_v: CudaSlice<f32>,
    d_v3_grads: CudaSlice<f32>,
    d_v3_diff_pred_unc: CudaSlice<f32>,
    d_v3_spec_pred_unc: CudaSlice<f32>,
    d_v3_shad_pred_unc: CudaSlice<f32>,
    d_v3_shad_geom: CudaSlice<f32>,
    d_v3_shad_tgt: CudaSlice<f32>,
    d_v3_shad_count: CudaSlice<i32>,
    d_shad_stats: CudaSlice<u32>,
    d_spec_hit_t: CudaSlice<f32>,

    // N-BSRF 4.0 Self-Reliant Neural Engine (Demodulated NIRC + Cone Spec + d_hit Mirror Warp + Frustum Shadow)
    pub v4_adam_step: usize,
    d_v4_params: CudaSlice<f32>,
    d_v4_params_ema: CudaSlice<f32>,
    d_v4_f16_t: CudaSlice<u16>,
    d_v4_f16_nt: CudaSlice<u16>,
    d_v4_ema_f16_t: CudaSlice<u16>,
    d_v4_ema_f16_nt: CudaSlice<u16>,
    d_v4_m: CudaSlice<f32>,
    d_v4_v: CudaSlice<f32>,
    d_v4_grads: CudaSlice<f32>,
    d_v4_diff_pred_unc: CudaSlice<f32>,
    d_v4_spec_pred_unc: CudaSlice<f32>,
    d_v4_shad_pred_unc: CudaSlice<f32>,
    d_v4_area_shad_unc: CudaSlice<f32>,
    d_v4_dhit_pred: CudaSlice<f32>,
    d_v4_cam_frustum: CudaSlice<f32>,
    d_v4_step_aux: CudaSlice<f32>,
    d_v4_tr_aux: CudaSlice<f32>,
    d_v4_shad_geom: CudaSlice<f32>,
    d_v4_shad_tgt: CudaSlice<f32>,
    d_v4_shad_count: CudaSlice<i32>,

    // N-BSRF 5.0 Neural-First (Demodulated grids/MLPs + Folded-vMF Guide + Sun-gated Head 2)
    pub v5_adam_step: usize,
    d_v5_params: CudaSlice<f32>,
    d_v5_params_ema: CudaSlice<f32>,
    d_v5_f16_t: CudaSlice<u16>,
    d_v5_f16_nt: CudaSlice<u16>,
    d_v5_ema_f16_t: CudaSlice<u16>,
    d_v5_ema_f16_nt: CudaSlice<u16>,
    d_v5_m: CudaSlice<f32>,
    d_v5_v: CudaSlice<f32>,
    d_v5_grads: CudaSlice<f32>,
    d_v5_diff_pred_unc: CudaSlice<f32>,
    d_v5_spec_pred_unc: CudaSlice<f32>,
    d_v5_shad_pred_unc: CudaSlice<f32>,
    d_v5_guide_pred: CudaSlice<f32>,
    d_v5_tail_aux: CudaSlice<f32>,

    // N-BSRF 6.0 (exp_028: SH2-CV + Live HWRT Replay + Energy-Conserving ReBLUR, gi_mode = 18)
    pub v6_adam_step: usize,
    d_v6_params: CudaSlice<f32>,
    d_v6_params_ema: CudaSlice<f32>,
    d_v6_f16_t: CudaSlice<u16>,
    d_v6_f16_nt: CudaSlice<u16>,
    d_v6_ema_f16_t: CudaSlice<u16>,
    d_v6_ema_f16_nt: CudaSlice<u16>,
    d_v6_m: CudaSlice<f32>,
    d_v6_v: CudaSlice<f32>,
    d_v6_grads: CudaSlice<f32>,
    d_v6_diff_base: CudaSlice<f32>,
    d_v6_sh_h2: CudaSlice<u32>,
    d_v6_replay_geom: CudaSlice<f32>,
    d_v6_replay_tgt: CudaSlice<f32>,
    d_v6_replay_aux: CudaSlice<f32>,
    d_v6_replay_cursor: CudaSlice<i32>,
    d_v6_hv_prim_geom: CudaSlice<f32>,
    d_v6_hv_hit_geom: CudaSlice<f32>,
    d_v6_hv_hit_aux: CudaSlice<f32>,
    d_v6_hv_l1_wf: CudaSlice<f32>,
    d_v6_hv_prim_aux: CudaSlice<f32>,
    d_v6_hv_count: CudaSlice<i32>,

    // Faithful Müller et al. (2021) 4x64 Area-Spread NRC Baseline (gi_mode = 11)
    pub muller_adam_step: usize,
    d_muller_params: CudaSlice<f32>,
    d_muller_params_ema: CudaSlice<f32>,
    d_muller_f16_t: CudaSlice<u16>,
    d_muller_f16_nt: CudaSlice<u16>,
    d_muller_ema_f16_t: CudaSlice<u16>,
    d_muller_ema_f16_nt: CudaSlice<u16>,
    d_muller_m: CudaSlice<f32>,
    d_muller_v: CudaSlice<f32>,
    d_muller_grads: CudaSlice<f32>,
    d_muller_q_count: CudaSlice<i32>,
    d_muller_q_pix_kind: CudaSlice<i32>,

    // Pure Neural Engine (exp_024: NeuralField64+ + OnlineNeuralRecon + 1/16 Sparse Probes + OfflineGen_UNet)
    pub nf_adam_step: usize,
    d_nf_params: CudaSlice<f32>,
    d_nf_params_ema: CudaSlice<f32>,
    d_nf_f16_t: CudaSlice<u16>,
    d_nf_f16_nt: CudaSlice<u16>,
    d_nf_ema_f16_t: CudaSlice<u16>,
    d_nf_ema_f16_nt: CudaSlice<u16>,
    d_nf_m: CudaSlice<f32>,
    d_nf_v: CudaSlice<f32>,
    d_nf_grads: CudaSlice<f32>,
    d_nf_step_info12: CudaSlice<f32>,
    d_nf_tail_spec_k: CudaSlice<f32>,
    d_nf_tr_tgt8: CudaSlice<f32>,
    d_nf_diff_irrad: CudaSlice<f32>,
    d_nf_spec_irrad: CudaSlice<f32>,
    pub or_adam_step: usize,
    d_or_params: CudaSlice<f32>,
    d_or_m: CudaSlice<f32>,
    d_or_v: CudaSlice<f32>,
    d_or_grads: CudaSlice<f32>,
    d_probe_diff: CudaSlice<f32>,
    d_probe_spec: CudaSlice<f32>,
    d_probe_mask: CudaSlice<f32>,
    d_recon_diff_hist: [CudaSlice<f32>; 2],
    d_recon_spec_hist: [CudaSlice<f32>; 2],
    d_unet_weights: CudaSlice<f32>,
    d_unet_in: CudaSlice<f32>,
    d_unet_skip0: CudaSlice<f32>,
    d_unet_tmp0: CudaSlice<f32>,
    d_unet_pool0: CudaSlice<f32>,
    d_unet_skip1: CudaSlice<f32>,
    d_unet_tmp1: CudaSlice<f32>,
    d_unet_pool1: CudaSlice<f32>,
    d_unet_bot0: CudaSlice<f32>,
    d_unet_bot1: CudaSlice<f32>,
    d_unet_out12: CudaSlice<f32>,
    d_unet_aux10: CudaSlice<f32>,

    // NeuralPT_WMMA (exp_025: gi_mode = 15)
    nrw_graph: Option<CudaGraph>,
    d_nrw_weights: CudaSlice<f32>,
    d_nrw_pw_wt_f16: CudaSlice<u16>,
    d_nrw_h_hist: [CudaSlice<u16>; 2],
    d_nrw_in0: CudaSlice<u16>,
    d_nrw_s0: CudaSlice<u16>,
    d_nrw_t0a: CudaSlice<u16>,
    d_nrw_t0b: CudaSlice<u16>,
    d_nrw_up0: CudaSlice<u16>,
    d_nrw_p0: CudaSlice<u16>,
    d_nrw_s1: CudaSlice<u16>,
    d_nrw_t1: CudaSlice<u16>,
    d_nrw_t1b: CudaSlice<u16>,
    d_nrw_up1: CudaSlice<u16>,
    d_nrw_p1: CudaSlice<u16>,
    d_nrw_b0: CudaSlice<u16>,
    d_nrw_b1: CudaSlice<u16>,
    d_nrw_b2: CudaSlice<u16>,
    d_nrw_pix24_tmp: CudaSlice<f32>,
    d_nrw_h16_prev_tmp: CudaSlice<f32>,
    d_nrw_raw8_tmp: CudaSlice<f32>,
    d_nrw_h16_curr_tmp: CudaSlice<f32>,
    d_nrw_aux16: CudaSlice<f32>,
    d_nrw_warp_idx: CudaSlice<i32>,

    // NeuralPT_Res (exp_026: gi_mode = 16)
    nrw2_graph: Option<CudaGraph>,
    d_nrw2_weights: CudaSlice<f32>,
    d_nrw2_pw_wt_f16: CudaSlice<u16>,
    d_nrw2_h_hist: [CudaSlice<u16>; 2],
    d_nrw2_dir_d_hist: [CudaSlice<f32>; 2],
    d_nrw2_dir_s_hist: [CudaSlice<f32>; 2],
    d_nrw2_ind_d_hist: [CudaSlice<f32>; 2],
    d_nrw2_spec_hist: [CudaSlice<f32>; 2],
    d_nrw2_probe_gth: CudaSlice<f32>,
    d_nrw2_dd_filt: CudaSlice<f32>,
    d_nrw2_ds_filt: CudaSlice<f32>,
    d_nrw2_spec_cb: CudaSlice<f32>,
    d_nrw2_w_up: CudaSlice<f32>,
    d_nrw2_warp_full: CudaSlice<i32>,
    d_nrw2_spec_warp_full: CudaSlice<i32>,
    d_nrw2_aux39: CudaSlice<f32>,

    // Zero-Data Online Nonlinear-N2N KPN + NRD ReBLUR (exp_027: gi_mode = 17)
    pub kpn_adam_step: usize,
    d_kpn_params: CudaSlice<f32>,
    d_kpn_params_ema: CudaSlice<f32>,
    d_kpn_m: CudaSlice<f32>,
    d_kpn_v: CudaSlice<f32>,
    d_kpn_grads: CudaSlice<f32>,
    d_kpn_ctrl0: CudaSlice<f32>,
    d_kpn_ctrl1: CudaSlice<f32>,
    d_kpn_split_pix: CudaSlice<i32>,
    d_kpn_split_diff: CudaSlice<f32>,
    d_kpn_split_spec: CudaSlice<f32>,
    // Pre-trained Convex KPCN-WMMA buffers (exp_031: gi_mode = 19)
    kpcn_graph: Option<CudaGraph>,
    d_kpcn_weights: CudaSlice<f32>,
    d_kpcn_pw_wt_f16: CudaSlice<u16>,
    d_kpcn_head: CudaSlice<u16>,
    d_kpcn_h_nhwc: [CudaSlice<u16>; 2],
    d_kpcn_diff_cur: CudaSlice<f32>,
    d_kpcn_spec_cur: CudaSlice<f32>,
    d_kpcn_diff_prev_w: CudaSlice<f32>,
    d_kpcn_spec_prev_w: CudaSlice<f32>,
    d_kpcn_dir_prev_w: CudaSlice<f32>,
    d_kpcn_diff_hist: [CudaSlice<f32>; 2],
    d_kpcn_spec_hist: [CudaSlice<f32>; 2],
    d_kpcn_dir_hist: [CudaSlice<f32>; 2],
    d_kpcn_meta_prev_w: CudaSlice<f32>,
    d_kpcn_meta_hist: [CudaSlice<f32>; 2],
    d_kpcn_chat_d: CudaSlice<f32>,
    d_kpcn_chat_s: CudaSlice<f32>,
    d_kpcn_pack_gb: CudaSlice<u32>,
    d_kpcn_d_f16: [CudaSlice<u16>; 2],
    d_kpcn_s_f16: [CudaSlice<u16>; 2],
    d_kpcn_r_f16: [CudaSlice<u16>; 2],
    d_kpcn_warp_d: CudaSlice<i32>,
    d_kpcn_warp_s: CudaSlice<i32>,
    // exp_037: NeDO Symmetric Bounded-Conductance Solver buffers (zero offline data)
    nedo_cfg: NedoConfig,
    nedo_adam_step: i32,
    pub last_solver_ms: f64,
    pub last_taa_ms: f64,
    pub last_nedo_did_train: bool,
    pub last_gpu_end: Option<Instant>,
    pub last_nedo_loss: f32,
    d_nedo_params: CudaSlice<f32>,
    d_nedo_m: CudaSlice<f32>,
    d_nedo_v: CudaSlice<f32>,
    d_nedo_g_params: CudaSlice<f32>,
    d_nedo_loss_acc: CudaSlice<f32>,
    d_nedo_pack_gb_prev: CudaSlice<u32>,
    d_nedo_chat_d_prev: CudaSlice<f32>,
    d_nedo_chat_s_prev: CudaSlice<f32>,
    d_nedo_var_hist: [CudaSlice<u16>; 2],
    d_nedo_r_d: [CudaSlice<f32>; 2],
    d_nedo_r_s: [CudaSlice<f32>; 2],
    d_nedo_r_r: [CudaSlice<f32>; 2],
    d_nedo_c_d: CudaSlice<f32>,
    d_nedo_c_s: CudaSlice<f32>,
    d_nedo_c_r: CudaSlice<f32>,
    d_nedo_s_d: CudaSlice<f32>,
    d_nedo_s_s: CudaSlice<f32>,
    d_nedo_s_r: CudaSlice<f32>,
    // exp_042 Path B: Online Neural Visibility Cache (NVC)
    d_nvc_params: CudaSlice<f32>,
    d_nvc_grads: CudaSlice<f32>,
    d_nvc_m: CudaSlice<f32>,
    d_nvc_v: CudaSlice<f32>,
    d_nvc_ema: CudaSlice<f32>,       // float2 stored as 2*f32
    d_nvc_rs_meta: CudaSlice<f32>,   // float4 * total
    d_nvc_sh_meta: CudaSlice<f32>,   // float2 * (total * 3)
    d_nvc_sh_rgb_cv: CudaSlice<f32>, // float4 * (total * 3)
    d_nvc_train_rec: CudaSlice<f32>, // 2 * float4 * NVC_TRAIN_CAP
    d_nvc_counts: CudaSlice<i32>,    // 6 ints
    nvc_adam_step: usize,
    pub last_nvc_rs_traced: u32,
    pub last_nvc_rs_active: u32,
    pub last_nvc_sh_traced: u32,
    pub last_nvc_sh_active: u32,
    d_nedo_h: CudaSlice<u16>,
    d_nedo_w_f16: CudaSlice<u16>,
    d_nedo_rh_d: [CudaSlice<u16>; 2],
    d_nedo_rh_s: [CudaSlice<u16>; 2],
    d_nedo_rh_r: [CudaSlice<u16>; 2],
    d_nedo_sh_d: CudaSlice<u16>,
    d_nedo_sh_s: CudaSlice<u16>,
    d_nedo_sh_r: CudaSlice<u16>,
    // NeDO online training tile scratch (MAX_TILES=8, 32x32 + 12 halo = 56x56)
    d_nt_tile_xy: CudaSlice<i32>,
    d_nt_tgt_d: CudaSlice<f32>,
    d_nt_tgt_s: CudaSlice<f32>,
    d_nt_tgt_r: CudaSlice<f32>,
    d_nt_cg_d: CudaSlice<f32>,
    d_nt_cg_s: CudaSlice<f32>,
    d_nt_gb: CudaSlice<u32>,
    d_nt_meta: CudaSlice<f32>,
    d_nt_var: CudaSlice<u16>,
    d_nt_rd: [CudaSlice<f32>; 4],
    d_nt_rs: [CudaSlice<f32>; 4],
    d_nt_rr: [CudaSlice<f32>; 2],
    d_nt_grd: [CudaSlice<f32>; 4],
    d_nt_grs: [CudaSlice<f32>; 4],
    d_nt_grr: [CudaSlice<f32>; 2],
    d_nt_x: [CudaSlice<f32>; 3],
    d_nt_z0: [CudaSlice<f32>; 3],
    d_nt_a0: [CudaSlice<f32>; 3],
    d_nt_z1: [CudaSlice<f32>; 3],
    d_nt_a1: [CudaSlice<f32>; 3],
    d_nt_h: [CudaSlice<f32>; 3],
    d_nt_gh: [CudaSlice<f32>; 3],
    d_nt_cd_raw: [CudaSlice<f32>; 3],
    d_nt_cs_raw: [CudaSlice<f32>; 3],
    d_nt_cr_raw: CudaSlice<f32>,
    d_nt_dz_d: [CudaSlice<f32>; 3],
    d_nt_dz_s: [CudaSlice<f32>; 3],
    d_nt_dz_r: CudaSlice<f32>,
    d_nt_sd: [CudaSlice<f32>; 3],
    d_nt_ss: [CudaSlice<f32>; 3],
    d_nt_sr: CudaSlice<f32>,
    d_nt_gcd: CudaSlice<f32>,
    d_nt_gcs: CudaSlice<f32>,
    d_nt_gcr: CudaSlice<f32>,
    d_nt_gsd: CudaSlice<f32>,
    d_nt_gss: CudaSlice<f32>,
    d_nt_gsr: CudaSlice<f32>,

    // EXP_016/017: Dedicated Sun Blocker + Temporal Sun/Direct History + PCSS Direct Filter + CV-NBSRF Queues
    d_sun_vis: CudaSlice<f32>,
    d_sun_hist: [CudaSlice<f32>; 2],
    d_sun_filtered: CudaSlice<f32>,
    d_direct_diff: CudaSlice<f32>,
    d_direct_hist: [CudaSlice<f32>; 2],
    d_direct_mom: [CudaSlice<f32>; 2],
    d_direct_hlen: [CudaSlice<f32>; 2],
    d_direct_ping: CudaSlice<f32>,
    d_direct_pong: CudaSlice<f32>,
    d_vol_shaft: CudaSlice<f32>,
    d_vol_smooth: CudaSlice<f32>,
    d_taa_raw: CudaSlice<f32>,
    d_taa_hist: [CudaSlice<f32>; 2],
    max_cv_rays: usize,
    d_cv_meta_w_p: CudaSlice<f32>,
    d_cv_lhat_pdf: CudaSlice<f32>,
    d_cv_pix_kind: CudaSlice<i32>,
    d_cv_count: CudaSlice<i32>,
    d_q_cv_geom: CudaSlice<f32>,
    d_q_cv_thru: CudaSlice<f32>,
    // exp_036: Pure-HWRT Wavefront MB3 queues
    d_mb3_l_known: CudaSlice<f32>,
    d_mb3_b_ray: CudaSlice<f32>,
    d_mb3_b_w_pdf: [CudaSlice<f32>; 2],
    d_mb3_b_cv_flags: [CudaSlice<u32>; 2],
    d_mb3_sh_ray: CudaSlice<f32>,
    d_mb3_sh_rgb_cv: CudaSlice<f32>,
    d_mb3_counts: CudaSlice<i32>,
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
    cur_cam_pos: [f32; 3],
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

        let init_v3 = init_nbsrf_v3_params(seed);
        let d_v3_params = st.clone_htod(&init_v3)?;
        let d_v3_params_ema = st.clone_htod(&init_v3)?;
        let mut d_v3_f16_t = st.alloc_zeros::<u16>(V3_F16_WEIGHTS)?;
        let mut d_v3_f16_nt = st.alloc_zeros::<u16>(V3_F16_WEIGHTS)?;
        let mut d_v3_ema_f16_t = st.alloc_zeros::<u16>(V3_F16_WEIGHTS)?;
        let mut d_v3_ema_f16_nt = st.alloc_zeros::<u16>(V3_F16_WEIGHTS)?;

        let init_v4 = init_nbsrf_v4_params(seed);
        let d_v4_params = st.clone_htod(&init_v4)?;
        let d_v4_params_ema = st.clone_htod(&init_v4)?;
        let mut d_v4_f16_t = st.alloc_zeros::<u16>(V4_F16_WEIGHTS)?;
        let mut d_v4_f16_nt = st.alloc_zeros::<u16>(V4_F16_WEIGHTS)?;
        let mut d_v4_ema_f16_t = st.alloc_zeros::<u16>(V4_F16_WEIGHTS)?;
        let mut d_v4_ema_f16_nt = st.alloc_zeros::<u16>(V4_F16_WEIGHTS)?;

        let init_v5 = init_nbsrf_v5_params(seed);
        let d_v5_params = st.clone_htod(&init_v5)?;
        let d_v5_params_ema = st.clone_htod(&init_v5)?;
        let mut d_v5_f16_t = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;
        let mut d_v5_f16_nt = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;
        let mut d_v5_ema_f16_t = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;
        let mut d_v5_ema_f16_nt = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;

        let init_v6 = init_nbsrf_v6_params(seed);
        let d_v6_params = st.clone_htod(&init_v6)?;
        let d_v6_params_ema = st.clone_htod(&init_v6)?;
        let mut d_v6_f16_t = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;
        let mut d_v6_f16_nt = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;
        let mut d_v6_ema_f16_t = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;
        let mut d_v6_ema_f16_nt = st.alloc_zeros::<u16>(V5_F16_WEIGHTS)?;

        let init_muller = init_muller_params(seed);
        let d_muller_params = st.clone_htod(&init_muller)?;
        let d_muller_params_ema = st.clone_htod(&init_muller)?;
        let mut d_muller_f16_t = st.alloc_zeros::<u16>(MULLER_F16_WEIGHTS)?;
        let mut d_muller_f16_nt = st.alloc_zeros::<u16>(MULLER_F16_WEIGHTS)?;
        let mut d_muller_ema_f16_t = st.alloc_zeros::<u16>(MULLER_F16_WEIGHTS)?;
        let mut d_muller_ema_f16_nt = st.alloc_zeros::<u16>(MULLER_F16_WEIGHTS)?;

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
        let cfg_v3_f16 = LaunchConfig {
            grid_dim: (div_ceil(V3_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_v4_f16 = LaunchConfig {
            grid_dim: (div_ceil(V4_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_v5_f16 = LaunchConfig {
            grid_dim: (div_ceil(V5_F16_WEIGHTS, 256), 1, 1),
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
            let mut b4 = st.launch_builder(&kernels.fn_v3_sync_f16);
            b4.arg(&d_v3_params).arg(&mut d_v3_f16_t).arg(&mut d_v3_f16_nt);
            b4.launch(cfg_v3_f16)?;
            let mut b5 = st.launch_builder(&kernels.fn_v3_sync_f16);
            b5.arg(&d_v3_params_ema).arg(&mut d_v3_ema_f16_t).arg(&mut d_v3_ema_f16_nt);
            b5.launch(cfg_v3_f16)?;
            let mut b6 = st.launch_builder(&kernels.fn_v4_sync_f16);
            b6.arg(&d_v4_params).arg(&mut d_v4_f16_t).arg(&mut d_v4_f16_nt);
            b6.launch(cfg_v4_f16)?;
            let mut b7 = st.launch_builder(&kernels.fn_v4_sync_f16);
            b7.arg(&d_v4_params_ema).arg(&mut d_v4_ema_f16_t).arg(&mut d_v4_ema_f16_nt);
            b7.launch(cfg_v4_f16)?;
            let mut b8 = st.launch_builder(&kernels.fn_v5_sync_f16);
            b8.arg(&d_v5_params).arg(&mut d_v5_f16_t).arg(&mut d_v5_f16_nt);
            b8.launch(cfg_v5_f16)?;
            let mut b9 = st.launch_builder(&kernels.fn_v5_sync_f16);
            b9.arg(&d_v5_params_ema).arg(&mut d_v5_ema_f16_t).arg(&mut d_v5_ema_f16_nt);
            b9.launch(cfg_v5_f16)?;
            let mut b6a = st.launch_builder(&kernels.fn_v6_sync_f16);
            b6a.arg(&d_v6_params).arg(&mut d_v6_f16_t).arg(&mut d_v6_f16_nt);
            b6a.launch(cfg_v5_f16)?;
            let mut b6b = st.launch_builder(&kernels.fn_v6_sync_f16);
            b6b.arg(&d_v6_params_ema).arg(&mut d_v6_ema_f16_t).arg(&mut d_v6_ema_f16_nt);
            b6b.launch(cfg_v5_f16)?;
            let cfg_muller_f16 = LaunchConfig {
                grid_dim: (div_ceil(MULLER_F16_WEIGHTS, 256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut bm1 = st.launch_builder(&kernels.fn_muller_sync_f16);
            bm1.arg(&d_muller_params).arg(&mut d_muller_f16_t).arg(&mut d_muller_f16_nt);
            bm1.launch(cfg_muller_f16)?;
            let mut bm2 = st.launch_builder(&kernels.fn_muller_sync_f16);
            bm2.arg(&d_muller_params_ema).arg(&mut d_muller_ema_f16_t).arg(&mut d_muller_ema_f16_nt);
            bm2.launch(cfg_muller_f16)?;
        }

        let max_train_rays = 4096usize;
        let max_train_rows = max_train_rays * MAX_TRAIN_DEPTH;
        let has_sun = (scene.env.sun_rad[0] + scene.env.sun_rad[1] + scene.env.sun_rad[2]) > 1e-4;

        let mut d_nf_params = st.alloc_zeros::<f32>(NF_TOTAL_PARAMS)?;
        let mut d_nf_params_ema = st.alloc_zeros::<f32>(NF_TOTAL_PARAMS)?;
        let mut d_nf_f16_t = st.alloc_zeros::<u16>(NF_F16_WEIGHTS)?;
        let mut d_nf_f16_nt = st.alloc_zeros::<u16>(NF_F16_WEIGHTS)?;
        let mut d_nf_ema_f16_t = st.alloc_zeros::<u16>(NF_F16_WEIGHTS)?;
        let mut d_nf_ema_f16_nt = st.alloc_zeros::<u16>(NF_F16_WEIGHTS)?;
        let mut d_or_params = st.alloc_zeros::<f32>(OR_TOTAL_PARAMS)?;
        let mut d_unet_weights = st.alloc_zeros::<f32>(UNET_TOTAL_PARAMS)?;
        let mut d_nrw_weights = st.alloc_zeros::<f32>(NRW_TOTAL_PARAMS)?;
        let mut d_nrw_pw_wt_f16 = st.alloc_zeros::<u16>(NRW_PW_WT_F16)?;
        let mut d_nrw2_weights = st.alloc_zeros::<f32>(NRW_TOTAL_PARAMS)?;
        let mut d_nrw2_pw_wt_f16 = st.alloc_zeros::<u16>(NRW_PW_WT_F16)?;
        let mut d_kpcn_weights = st.alloc_zeros::<f32>(KPCN_TOTAL_PARAMS)?;
        let mut d_kpcn_pw_wt_f16 = st.alloc_zeros::<u16>(KPCN_PW_WT_F16)?;
        let init_kpn = init_kpn_params(seed, false);
        let d_kpn_params = st.clone_htod(&init_kpn)?;
        let d_kpn_params_ema = st.clone_htod(&init_kpn)?;
        unsafe {
            let cfg_nf_init = LaunchConfig { grid_dim: (div_ceil(NF_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bi = st.launch_builder(&kernels.fn_nf_init_params);
            bi.arg(&mut d_nf_params).arg(&mut d_nf_params_ema).arg(&seed);
            bi.launch(cfg_nf_init)?;
            let cfg_nf_f16 = LaunchConfig { grid_dim: (div_ceil(NF_F16_WEIGHTS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bs1 = st.launch_builder(&kernels.fn_nf_sync_f16);
            bs1.arg(&d_nf_params).arg(&mut d_nf_f16_t).arg(&mut d_nf_f16_nt);
            bs1.launch(cfg_nf_f16)?;
            let mut bs2 = st.launch_builder(&kernels.fn_nf_sync_f16);
            bs2.arg(&d_nf_params_ema).arg(&mut d_nf_ema_f16_t).arg(&mut d_nf_ema_f16_nt);
            bs2.launch(cfg_nf_f16)?;
            let cfg_or_init = LaunchConfig { grid_dim: (div_ceil(OR_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bo = st.launch_builder(&kernels.fn_orecon_init);
            bo.arg(&mut d_or_params).arg(&seed);
            bo.launch(cfg_or_init)?;
            let cfg_un_init = LaunchConfig { grid_dim: (div_ceil(UNET_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bu = st.launch_builder(&kernels.fn_unet_init_rand);
            bu.arg(&mut d_unet_weights).arg(&seed);
            bu.launch(cfg_un_init)?;
            let cfg_nrw_init = LaunchConfig { grid_dim: (div_ceil(NRW_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bnrw = st.launch_builder(&kernels.fn_nrw_init_rand);
            bnrw.arg(&mut d_nrw_weights).arg(&seed);
            bnrw.launch(cfg_nrw_init)?;
            for &(w_off, wt_off, ci, co) in &NRW_PW_LAYERS {
                let nw = (ci as usize) * (co as usize);
                let wv = d_nrw_weights.slice(w_off..w_off + nw);
                let mut wtv = d_nrw_pw_wt_f16.slice_mut(wt_off..wt_off + nw);
                let cfg_t = LaunchConfig { grid_dim: (div_ceil(nw, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bt = st.launch_builder(&kernels.fn_nrw_transpose_pw_to_f16);
                bt.arg(&wv).arg(&mut wtv).arg(&ci).arg(&co);
                bt.launch(cfg_t)?;
            }
            let mut bnrw2 = st.launch_builder(&kernels.fn_nrw_init_rand);
            let s2 = seed ^ 0xA5A5_2626_u64;
            bnrw2.arg(&mut d_nrw2_weights).arg(&s2);
            bnrw2.launch(cfg_nrw_init)?;
            for &(w_off, wt_off, ci, co) in &NRW_PW_LAYERS {
                let nw = (ci as usize) * (co as usize);
                let wv = d_nrw2_weights.slice(w_off..w_off + nw);
                let mut wtv = d_nrw2_pw_wt_f16.slice_mut(wt_off..wt_off + nw);
                let cfg_t = LaunchConfig { grid_dim: (div_ceil(nw, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bt = st.launch_builder(&kernels.fn_nrw_transpose_pw_to_f16);
                bt.arg(&wv).arg(&mut wtv).arg(&ci).arg(&co);
                bt.launch(cfg_t)?;
            }
            let cfg_kpcn_init = LaunchConfig { grid_dim: (div_ceil(KPCN_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bkpcn = st.launch_builder(&kernels.fn_kpcn_init_rand);
            let s_kpcn = seed ^ 0xC0DE_0031_u64;
            bkpcn.arg(&mut d_kpcn_weights).arg(&s_kpcn);
            bkpcn.launch(cfg_kpcn_init)?;
            for &(w_off, wt_off, ci, co) in &KPCN_PW_LAYERS {
                let nw = (ci as usize) * (co as usize);
                let wv = d_kpcn_weights.slice(w_off..w_off + nw);
                let mut wtv = d_kpcn_pw_wt_f16.slice_mut(wt_off..wt_off + nw);
                let cfg_t = LaunchConfig { grid_dim: (div_ceil(nw, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bt = st.launch_builder(&kernels.fn_nrw_transpose_pw_to_f16);
                bt.arg(&wv).arg(&mut wtv).arg(&ci).arg(&co);
                bt.launch(cfg_t)?;
            }
        }
        let w1 = (width / 2).max(1);
        let h1 = (height / 2).max(1);
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let w4 = (w2 / 2).max(1);
        let h4 = (h2 / 2).max(1);
        let total1 = w1 * h1;
        let total2 = w2 * h2;
        let total4 = w4 * h4;

        Ok(Self {
            width,
            height,
            num_emissives: packed.num_emissives,
            num_textures: scene.atlas.num_textures,
            effective_instanced_tris: packed.effective_instanced_tris,
            unique_blas_tris: packed.num_blas_tris,
            frame_idx: 0,
            adam_step: 0,
            has_sun,
            cur_ggx_alpha_min: -1.0,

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

            v3_adam_step: 0,
            d_v3_params,
            d_v3_params_ema,
            d_v3_f16_t,
            d_v3_f16_nt,
            d_v3_ema_f16_t,
            d_v3_ema_f16_nt,
            d_v3_m: st.alloc_zeros::<f32>(V3_TOTAL_PARAMS)?,
            d_v3_v: st.alloc_zeros::<f32>(V3_TOTAL_PARAMS)?,
            d_v3_grads: st.alloc_zeros::<f32>(V3_TOTAL_PARAMS)?,
            d_v3_diff_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v3_spec_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v3_shad_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v3_shad_geom: st.alloc_zeros::<f32>(V3_SHAD_PROBES * QUERY_STRIDE)?,
            d_v3_shad_tgt: st.alloc_zeros::<f32>(V3_SHAD_PROBES * 3)?,
            d_v3_shad_count: st.alloc_zeros::<i32>(1)?,
            d_shad_stats: st.alloc_zeros::<u32>(2)?,
            d_spec_hit_t: st.alloc_zeros::<f32>(total)?,

            v4_adam_step: 0,
            d_v4_params,
            d_v4_params_ema,
            d_v4_f16_t,
            d_v4_f16_nt,
            d_v4_ema_f16_t,
            d_v4_ema_f16_nt,
            d_v4_m: st.alloc_zeros::<f32>(V4_TOTAL_PARAMS)?,
            d_v4_v: st.alloc_zeros::<f32>(V4_TOTAL_PARAMS)?,
            d_v4_grads: st.alloc_zeros::<f32>(V4_TOTAL_PARAMS)?,
            d_v4_diff_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v4_spec_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v4_shad_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v4_area_shad_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v4_dhit_pred: st.alloc_zeros::<f32>(total)?,
            d_v4_cam_frustum: st.alloc_zeros::<f32>(12)?,
            d_v4_step_aux: st.alloc_zeros::<f32>(max_train_rows * 4)?,
            d_v4_tr_aux: st.alloc_zeros::<f32>(max_train_rows * 4)?,
            d_v4_shad_geom: st.alloc_zeros::<f32>(V4_SHAD_PROBES * QUERY_STRIDE)?,
            d_v4_shad_tgt: st.alloc_zeros::<f32>(V4_SHAD_PROBES * 4)?,
            d_v4_shad_count: st.alloc_zeros::<i32>(1)?,

            v5_adam_step: 0,
            d_v5_params,
            d_v5_params_ema,
            d_v5_f16_t,
            d_v5_f16_nt,
            d_v5_ema_f16_t,
            d_v5_ema_f16_nt,
            d_v5_m: st.alloc_zeros::<f32>(V5_TOTAL_PARAMS)?,
            d_v5_v: st.alloc_zeros::<f32>(V5_TOTAL_PARAMS)?,
            d_v5_grads: st.alloc_zeros::<f32>(V5_TOTAL_PARAMS)?,
            d_v5_diff_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v5_spec_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v5_shad_pred_unc: st.alloc_zeros::<f32>(total * 4)?,
            d_v5_guide_pred: st.alloc_zeros::<f32>(total * 4)?,
            d_v5_tail_aux: st.alloc_zeros::<f32>(max_train_rays * 2)?,

            v6_adam_step: 0,
            d_v6_params,
            d_v6_params_ema,
            d_v6_f16_t,
            d_v6_f16_nt,
            d_v6_ema_f16_t,
            d_v6_ema_f16_nt,
            d_v6_m: st.alloc_zeros::<f32>(V6_TOTAL_PARAMS)?,
            d_v6_v: st.alloc_zeros::<f32>(V6_TOTAL_PARAMS)?,
            d_v6_grads: st.alloc_zeros::<f32>(V6_TOTAL_PARAMS)?,
            d_v6_diff_base: st.alloc_zeros::<f32>(total * 4)?,
            d_v6_sh_h2: st.alloc_zeros::<u32>(total * V6_SH_PACKED_U32)?,
            d_v6_replay_geom: st.alloc_zeros::<f32>(V6_REPLAY_CAP * QUERY_STRIDE)?,
            d_v6_replay_tgt: st.alloc_zeros::<f32>(V6_REPLAY_CAP * 3)?,
            d_v6_replay_aux: st.alloc_zeros::<f32>(V6_REPLAY_CAP * 4)?,
            d_v6_replay_cursor: st.alloc_zeros::<i32>(1)?,
            d_v6_hv_prim_geom: st.alloc_zeros::<f32>(V6_HARVEST_MAX * QUERY_STRIDE)?,
            d_v6_hv_hit_geom: st.alloc_zeros::<f32>(V6_HARVEST_MAX * QUERY_STRIDE)?,
            d_v6_hv_hit_aux: st.alloc_zeros::<f32>(V6_HARVEST_MAX * 2)?,
            d_v6_hv_l1_wf: st.alloc_zeros::<f32>(V6_HARVEST_MAX * 4)?,
            d_v6_hv_prim_aux: st.alloc_zeros::<f32>(V6_HARVEST_MAX * 4)?,
            d_v6_hv_count: st.alloc_zeros::<i32>(1)?,

            muller_adam_step: 0,
            d_muller_params,
            d_muller_params_ema,
            d_muller_f16_t,
            d_muller_f16_nt,
            d_muller_ema_f16_t,
            d_muller_ema_f16_nt,
            d_muller_m: st.alloc_zeros::<f32>(MULLER_TOTAL_PARAMS)?,
            d_muller_v: st.alloc_zeros::<f32>(MULLER_TOTAL_PARAMS)?,
            d_muller_grads: st.alloc_zeros::<f32>(MULLER_TOTAL_PARAMS)?,
            d_muller_q_count: st.alloc_zeros::<i32>(1)?,
            d_muller_q_pix_kind: st.alloc_zeros::<i32>(total * 2)?,

            nf_adam_step: 0,
            d_nf_params,
            d_nf_params_ema,
            d_nf_f16_t,
            d_nf_f16_nt,
            d_nf_ema_f16_t,
            d_nf_ema_f16_nt,
            d_nf_m: st.alloc_zeros::<f32>(NF_TOTAL_PARAMS)?,
            d_nf_v: st.alloc_zeros::<f32>(NF_TOTAL_PARAMS)?,
            d_nf_grads: st.alloc_zeros::<f32>(NF_TOTAL_PARAMS)?,
            d_nf_step_info12: st.alloc_zeros::<f32>(max_train_rays * MAX_TRAIN_DEPTH * 16)?,
            d_nf_tail_spec_k: st.alloc_zeros::<f32>(max_train_rays * 3)?,
            d_nf_tr_tgt8: st.alloc_zeros::<f32>(max_train_rows * 8)?,
            d_nf_diff_irrad: st.alloc_zeros::<f32>(total * 4)?,
            d_nf_spec_irrad: st.alloc_zeros::<f32>(total * 4)?,
            or_adam_step: 0,
            d_or_params,
            d_or_m: st.alloc_zeros::<f32>(OR_TOTAL_PARAMS)?,
            d_or_v: st.alloc_zeros::<f32>(OR_TOTAL_PARAMS)?,
            d_or_grads: st.alloc_zeros::<f32>(OR_TOTAL_PARAMS)?,
            d_probe_diff: st.alloc_zeros::<f32>(total * 4)?,
            d_probe_spec: st.alloc_zeros::<f32>(total * 4)?,
            d_probe_mask: st.alloc_zeros::<f32>(total)?,
            d_recon_diff_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_recon_spec_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_unet_weights,
            d_unet_in: st.alloc_zeros::<f32>(UNET_IN_CH * total)?,
            d_unet_skip0: st.alloc_zeros::<f32>(12 * total)?,
            d_unet_tmp0: st.alloc_zeros::<f32>(16 * total)?,
            d_unet_pool0: st.alloc_zeros::<f32>(12 * total1)?,
            d_unet_skip1: st.alloc_zeros::<f32>(32 * total1)?,
            d_unet_tmp1: st.alloc_zeros::<f32>(32 * total1)?,
            d_unet_pool1: st.alloc_zeros::<f32>(32 * total2)?,
            d_unet_bot0: st.alloc_zeros::<f32>(48 * total2)?,
            d_unet_bot1: st.alloc_zeros::<f32>(48 * total2)?,
            d_unet_out12: st.alloc_zeros::<f32>(UNET_OUT_CH * total)?,
            d_unet_aux10: st.alloc_zeros::<f32>(10 * total)?,

            nrw_graph: None,
            d_nrw_weights,
            d_nrw_pw_wt_f16,
            d_nrw_h_hist: [st.alloc_zeros::<u16>(total1 * NRW_H_CH)?, st.alloc_zeros::<u16>(total1 * NRW_H_CH)?],
            d_nrw_in0: st.alloc_zeros::<u16>(total1 * 112)?,
            d_nrw_s0: st.alloc_zeros::<u16>(total1 * 48)?,
            d_nrw_t0a: st.alloc_zeros::<u16>(total1 * 48)?,
            d_nrw_t0b: st.alloc_zeros::<u16>(total1 * 48)?,
            d_nrw_up0: st.alloc_zeros::<u16>(total1 * 96)?,
            d_nrw_p0: st.alloc_zeros::<u16>(total2 * 48)?,
            d_nrw_s1: st.alloc_zeros::<u16>(total2 * 64)?,
            d_nrw_t1: st.alloc_zeros::<u16>(total2 * 64)?,
            d_nrw_t1b: st.alloc_zeros::<u16>(total2 * 64)?,
            d_nrw_up1: st.alloc_zeros::<u16>(total2 * 128)?,
            d_nrw_p1: st.alloc_zeros::<u16>(total4 * 64)?,
            d_nrw_b0: st.alloc_zeros::<u16>(total4 * 96)?,
            d_nrw_b1: st.alloc_zeros::<u16>(total4 * 96)?,
            d_nrw_b2: st.alloc_zeros::<u16>(total4 * 96)?,
            d_nrw_pix24_tmp: st.alloc_zeros::<f32>(NRW_IN_CH * total)?,
            d_nrw_h16_prev_tmp: st.alloc_zeros::<f32>(NRW_H_CH * total1)?,
            d_nrw_raw8_tmp: st.alloc_zeros::<f32>(NRW_OUT_CH * total)?,
            d_nrw_h16_curr_tmp: st.alloc_zeros::<f32>(NRW_H_CH * total1)?,
            d_nrw_aux16: st.alloc_zeros::<f32>(16 * total)?,
            d_nrw_warp_idx: st.alloc_zeros::<i32>(total1)?,

            nrw2_graph: None,
            d_nrw2_weights,
            d_nrw2_pw_wt_f16,
            d_nrw2_h_hist: [st.alloc_zeros::<u16>(total1 * NRW_H_CH)?, st.alloc_zeros::<u16>(total1 * NRW_H_CH)?],
            d_nrw2_dir_d_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nrw2_dir_s_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nrw2_ind_d_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nrw2_spec_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nrw2_probe_gth: st.alloc_zeros::<f32>(total * 4)?,
            d_nrw2_dd_filt: st.alloc_zeros::<f32>(total * 4)?,
            d_nrw2_ds_filt: st.alloc_zeros::<f32>(total * 4)?,
            d_nrw2_spec_cb: st.alloc_zeros::<f32>(total * 4)?,
            d_nrw2_w_up: st.alloc_zeros::<f32>(total * 4)?,
            d_nrw2_warp_full: st.alloc_zeros::<i32>(total)?,
            d_nrw2_spec_warp_full: st.alloc_zeros::<i32>(total)?,
            d_nrw2_aux39: st.alloc_zeros::<f32>(NRW2_AUX_CH * total)?,

            kpn_adam_step: 0,
            d_kpn_params,
            d_kpn_params_ema,
            d_kpn_m: st.alloc_zeros::<f32>(KPN_TOTAL_PARAMS)?,
            d_kpn_v: st.alloc_zeros::<f32>(KPN_TOTAL_PARAMS)?,
            d_kpn_grads: st.alloc_zeros::<f32>(KPN_TOTAL_PARAMS)?,
            d_kpn_ctrl0: st.alloc_zeros::<f32>(total * 4)?,
            d_kpn_ctrl1: st.alloc_zeros::<f32>(total * 4)?,
            d_kpn_split_pix: st.alloc_zeros::<i32>(KPN_SPLIT_COUNT)?,
            d_kpn_split_diff: st.alloc_zeros::<f32>(KPN_SPLIT_COUNT * 4)?,
            d_kpn_split_spec: st.alloc_zeros::<f32>(KPN_SPLIT_COUNT * 4)?,
            kpcn_graph: None,
            d_kpcn_weights,
            d_kpcn_pw_wt_f16,
            d_kpcn_head: st.alloc_zeros::<u16>(total1.max(1) * KPCN_HEAD_CH)?,
            d_kpcn_h_nhwc: [st.alloc_zeros::<u16>(total1.max(1) * KPCN_H_CH)?, st.alloc_zeros::<u16>(total1.max(1) * KPCN_H_CH)?],
            d_kpcn_diff_cur: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_spec_cur: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_diff_prev_w: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_spec_prev_w: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_dir_prev_w: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_diff_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_kpcn_spec_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_kpcn_dir_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_kpcn_meta_prev_w: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_meta_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_kpcn_chat_d: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_chat_s: st.alloc_zeros::<f32>(total * 4)?,
            d_kpcn_pack_gb: st.alloc_zeros::<u32>(total * 4)?,
            d_kpcn_d_f16: [st.alloc_zeros::<u16>(total * 4)?, st.alloc_zeros::<u16>(total * 4)?],
            d_kpcn_s_f16: [st.alloc_zeros::<u16>(total * 4)?, st.alloc_zeros::<u16>(total * 4)?],
            d_kpcn_r_f16: [st.alloc_zeros::<u16>(total * 4)?, st.alloc_zeros::<u16>(total * 4)?],
            d_kpcn_warp_d: st.alloc_zeros::<i32>(total)?,
            d_kpcn_warp_s: st.alloc_zeros::<i32>(total)?,
            nedo_cfg: NedoConfig::default(),
            nedo_adam_step: 0,
            last_solver_ms: 0.0,
            last_taa_ms: 0.0,
            last_nedo_did_train: false,
            last_gpu_end: None,
            last_nedo_loss: 0.0,
            d_nedo_params: st.alloc_zeros::<f32>(NEDO_MAX_PARAMS)?,
            d_nedo_m: st.alloc_zeros::<f32>(NEDO_MAX_PARAMS)?,
            d_nedo_v: st.alloc_zeros::<f32>(NEDO_MAX_PARAMS)?,
            d_nedo_g_params: st.alloc_zeros::<f32>(NEDO_MAX_PARAMS)?,
            d_nedo_loss_acc: st.alloc_zeros::<f32>(2)?,
            d_nedo_pack_gb_prev: st.alloc_zeros::<u32>(total * 4)?,
            d_nedo_chat_d_prev: st.alloc_zeros::<f32>(total * 4)?,
            d_nedo_chat_s_prev: st.alloc_zeros::<f32>(total * 4)?,
            d_nedo_var_hist: [st.alloc_zeros::<u16>(total * 2)?, st.alloc_zeros::<u16>(total * 2)?],
            d_nedo_r_d: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nedo_r_s: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nedo_r_r: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_nedo_c_d: st.alloc_zeros::<f32>(total * 4)?,
            d_nedo_c_s: st.alloc_zeros::<f32>(total * 4)?,
            d_nedo_c_r: st.alloc_zeros::<f32>(total * 4)?,
            d_nedo_s_d: st.alloc_zeros::<f32>(total)?,
            d_nedo_s_s: st.alloc_zeros::<f32>(total)?,
            d_nedo_s_r: st.alloc_zeros::<f32>(total)?,
            d_nvc_params: st.clone_htod(&init_nvc_params(seed))?,
            d_nvc_grads: st.alloc_zeros::<f32>(NVC_TOTAL_PARAMS)?,
            d_nvc_m: st.alloc_zeros::<f32>(NVC_TOTAL_PARAMS)?,
            d_nvc_v: st.alloc_zeros::<f32>(NVC_TOTAL_PARAMS)?,
            d_nvc_ema: st.alloc_zeros::<f32>(NVC_EMA_TOTAL * 2)?,
            d_nvc_rs_meta: st.alloc_zeros::<f32>(total * 4)?,
            d_nvc_sh_meta: st.alloc_zeros::<f32>(total * 3 * 2)?,
            d_nvc_sh_rgb_cv: st.alloc_zeros::<f32>(total * 3 * 4)?,
            d_nvc_train_rec: st.alloc_zeros::<f32>(NVC_TRAIN_CAP * 8)?,
            d_nvc_counts: st.alloc_zeros::<i32>(6)?,
            nvc_adam_step: 0,
            last_nvc_rs_traced: 0,
            last_nvc_rs_active: 0,
            last_nvc_sh_traced: 0,
            last_nvc_sh_active: 0,
            d_nedo_h: st.alloc_zeros::<u16>(total * 16)?,
            d_nedo_w_f16: st.alloc_zeros::<u16>(2048)?,
            d_nedo_rh_d: [st.alloc_zeros::<u16>(total * 4)?, st.alloc_zeros::<u16>(total * 4)?],
            d_nedo_rh_s: [st.alloc_zeros::<u16>(total * 4)?, st.alloc_zeros::<u16>(total * 4)?],
            d_nedo_rh_r: [st.alloc_zeros::<u16>(total * 4)?, st.alloc_zeros::<u16>(total * 4)?],
            d_nedo_sh_d: st.alloc_zeros::<u16>(total)?,
            d_nedo_sh_s: st.alloc_zeros::<u16>(total)?,
            d_nedo_sh_r: st.alloc_zeros::<u16>(total)?,
            d_nt_tile_xy: st.alloc_zeros::<i32>(NEDO_MAX_TILES * 2)?,
            d_nt_tgt_d: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_INT_AREA * 4)?,
            d_nt_tgt_s: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_INT_AREA * 4)?,
            d_nt_tgt_r: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_INT_AREA * 4)?,
            d_nt_cg_d: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_INT_AREA)?,
            d_nt_cg_s: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_INT_AREA)?,
            d_nt_gb: st.alloc_zeros::<u32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_meta: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_var: st.alloc_zeros::<u16>(NEDO_MAX_TILES * NEDO_PAD_AREA * 2)?,
            d_nt_rd: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_rs: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_rr: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_grd: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_grs: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_grr: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_x: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
            ],
            d_nt_z0: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
            ],
            d_nt_a0: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
            ],
            d_nt_z1: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
            ],
            d_nt_a1: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 32)?,
            ],
            d_nt_h: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
            ],
            d_nt_gh: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 16)?,
            ],
            d_nt_cd_raw: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_cs_raw: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_cr_raw: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_dz_d: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_dz_s: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            ],
            d_nt_dz_r: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_sd: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
            ],
            d_nt_ss: [
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
                st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
            ],
            d_nt_sr: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
            d_nt_gcd: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_gcs: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_gcr: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA * 4)?,
            d_nt_gsd: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
            d_nt_gss: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,
            d_nt_gsr: st.alloc_zeros::<f32>(NEDO_MAX_TILES * NEDO_PAD_AREA)?,

            d_sun_vis: st.alloc_zeros::<f32>(total * 4)?,
            d_sun_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_sun_filtered: st.alloc_zeros::<f32>(total * 4)?,
            d_direct_diff: st.alloc_zeros::<f32>(total * 4)?,
            d_direct_hist: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_direct_mom: [st.alloc_zeros::<f32>(total * 2)?, st.alloc_zeros::<f32>(total * 2)?],
            d_direct_hlen: [st.alloc_zeros::<f32>(total)?, st.alloc_zeros::<f32>(total)?],
            d_direct_ping: st.alloc_zeros::<f32>(total * 4)?,
            d_direct_pong: st.alloc_zeros::<f32>(total * 4)?,
            d_vol_shaft: st.alloc_zeros::<f32>(total * 4)?,
            d_vol_smooth: st.alloc_zeros::<f32>(total * 4)?,
            d_taa_raw: st.alloc_zeros::<f32>(total * 3)?,
            d_taa_hist: [st.alloc_zeros::<f32>(total * 3)?, st.alloc_zeros::<f32>(total * 3)?],
            max_cv_rays: total * 2,
            d_cv_meta_w_p: st.alloc_zeros::<f32>(total * 2 * 4)?,
            d_cv_lhat_pdf: st.alloc_zeros::<f32>(total * 2 * 4)?,
            d_cv_pix_kind: st.alloc_zeros::<i32>(total * 2)?,
            d_cv_count: st.alloc_zeros::<i32>(1)?,
            d_q_cv_geom: st.alloc_zeros::<f32>(total * 2 * QUERY_STRIDE)?,
            d_q_cv_thru: st.alloc_zeros::<f32>(total * 2 * 5)?,
            d_mb3_l_known: st.alloc_zeros::<f32>(total * 2 * 4)?,
            d_mb3_b_ray: st.alloc_zeros::<f32>(total * 8)?,
            d_mb3_b_w_pdf: [st.alloc_zeros::<f32>(total * 4)?, st.alloc_zeros::<f32>(total * 4)?],
            d_mb3_b_cv_flags: [st.alloc_zeros::<u32>(total)?, st.alloc_zeros::<u32>(total)?],
            d_mb3_sh_ray: st.alloc_zeros::<f32>(total * 3 * 8)?,
            d_mb3_sh_rgb_cv: st.alloc_zeros::<f32>(total * 3 * 4)?,
            d_mb3_counts: st.alloc_zeros::<i32>(4)?,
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
            cur_cam_pos: [0.0, 0.0, 0.0],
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
        self.has_sun = (scene.env.sun_rad[0] + scene.env.sun_rad[1] + scene.env.sun_rad[2]) > 1e-4;
        st.memcpy_htod(&env_arr, &mut self.d_env)?;
        Ok(())
    }

    pub fn update_env(&mut self, eng: &CudaEngine, env: &EnvSkyFog) -> Result<(), DriverError> {
        let env_arr = pack_env_aaa(env);
        self.has_sun = (env.sun_rad[0] + env.sun_rad[1] + env.sun_rad[2]) > 1e-4;
        eng.stream.memcpy_htod(&env_arr, &mut self.d_env)
    }

    pub fn reset_temporal(&mut self) {
        self.prev_cam = None;
        self.frame_idx = 0;
    }

    pub fn reset_cache(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, seed: u64) -> Result<(), DriverError> {
        let init_p = init_hash_nrc_params(seed);
        let init_nb = init_nbsrf_params(seed);
        let init_v3 = init_nbsrf_v3_params(seed);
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

        st.memcpy_htod(&init_v3, &mut self.d_v3_params)?;
        st.memcpy_htod(&init_v3, &mut self.d_v3_params_ema)?;
        st.memset_zeros(&mut self.d_v3_m)?;
        st.memset_zeros(&mut self.d_v3_v)?;
        self.v3_adam_step = 0;

        let init_v4 = init_nbsrf_v4_params(seed);
        st.memcpy_htod(&init_v4, &mut self.d_v4_params)?;
        st.memcpy_htod(&init_v4, &mut self.d_v4_params_ema)?;
        st.memset_zeros(&mut self.d_v4_m)?;
        st.memset_zeros(&mut self.d_v4_v)?;
        self.v4_adam_step = 0;

        let init_v5 = init_nbsrf_v5_params(seed);
        st.memcpy_htod(&init_v5, &mut self.d_v5_params)?;
        st.memcpy_htod(&init_v5, &mut self.d_v5_params_ema)?;
        st.memset_zeros(&mut self.d_v5_m)?;
        st.memset_zeros(&mut self.d_v5_v)?;
        self.v5_adam_step = 0;

        let init_v6 = init_nbsrf_v6_params(seed);
        st.memcpy_htod(&init_v6, &mut self.d_v6_params)?;
        st.memcpy_htod(&init_v6, &mut self.d_v6_params_ema)?;
        st.memset_zeros(&mut self.d_v6_m)?;
        st.memset_zeros(&mut self.d_v6_v)?;
        st.memset_zeros(&mut self.d_v6_replay_cursor)?;
        st.memset_zeros(&mut self.d_v6_hv_count)?;
        st.memset_zeros(&mut self.d_v6_sh_h2)?;
        self.v6_adam_step = 0;

        let init_muller = init_muller_params(seed);
        st.memcpy_htod(&init_muller, &mut self.d_muller_params)?;
        st.memcpy_htod(&init_muller, &mut self.d_muller_params_ema)?;
        st.memset_zeros(&mut self.d_muller_m)?;
        st.memset_zeros(&mut self.d_muller_v)?;
        self.muller_adam_step = 0;

        let init_nvc = init_nvc_params(seed);
        st.memcpy_htod(&init_nvc, &mut self.d_nvc_params)?;
        st.memset_zeros(&mut self.d_nvc_grads)?;
        st.memset_zeros(&mut self.d_nvc_m)?;
        st.memset_zeros(&mut self.d_nvc_v)?;
        st.memset_zeros(&mut self.d_nvc_ema)?;
        st.memset_zeros(&mut self.d_nvc_counts)?;
        self.nvc_adam_step = 0;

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
        let cfg_v3_f16 = LaunchConfig {
            grid_dim: (div_ceil(V3_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_v4_f16 = LaunchConfig {
            grid_dim: (div_ceil(V4_F16_WEIGHTS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_v5_f16 = LaunchConfig {
            grid_dim: (div_ceil(V5_F16_WEIGHTS, 256), 1, 1),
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
            let mut b4 = st.launch_builder(&kernels.fn_v3_sync_f16);
            b4.arg(&self.d_v3_params).arg(&mut self.d_v3_f16_t).arg(&mut self.d_v3_f16_nt);
            b4.launch(cfg_v3_f16)?;
            let mut b5 = st.launch_builder(&kernels.fn_v3_sync_f16);
            b5.arg(&self.d_v3_params_ema).arg(&mut self.d_v3_ema_f16_t).arg(&mut self.d_v3_ema_f16_nt);
            b5.launch(cfg_v3_f16)?;
            let mut b6 = st.launch_builder(&kernels.fn_v4_sync_f16);
            b6.arg(&self.d_v4_params).arg(&mut self.d_v4_f16_t).arg(&mut self.d_v4_f16_nt);
            b6.launch(cfg_v4_f16)?;
            let mut b7 = st.launch_builder(&kernels.fn_v4_sync_f16);
            b7.arg(&self.d_v4_params_ema).arg(&mut self.d_v4_ema_f16_t).arg(&mut self.d_v4_ema_f16_nt);
            b7.launch(cfg_v4_f16)?;
            let mut b8 = st.launch_builder(&kernels.fn_v5_sync_f16);
            b8.arg(&self.d_v5_params).arg(&mut self.d_v5_f16_t).arg(&mut self.d_v5_f16_nt);
            b8.launch(cfg_v5_f16)?;
            let mut b9 = st.launch_builder(&kernels.fn_v5_sync_f16);
            b9.arg(&self.d_v5_params_ema).arg(&mut self.d_v5_ema_f16_t).arg(&mut self.d_v5_ema_f16_nt);
            b9.launch(cfg_v5_f16)?;
            let mut b6a = st.launch_builder(&kernels.fn_v6_sync_f16);
            b6a.arg(&self.d_v6_params).arg(&mut self.d_v6_f16_t).arg(&mut self.d_v6_f16_nt);
            b6a.launch(cfg_v5_f16)?;
            let mut b6b = st.launch_builder(&kernels.fn_v6_sync_f16);
            b6b.arg(&self.d_v6_params_ema).arg(&mut self.d_v6_ema_f16_t).arg(&mut self.d_v6_ema_f16_nt);
            b6b.launch(cfg_v5_f16)?;
            let cfg_muller_f16 = LaunchConfig {
                grid_dim: (div_ceil(MULLER_F16_WEIGHTS, 256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut bm1 = st.launch_builder(&kernels.fn_muller_sync_f16);
            bm1.arg(&self.d_muller_params).arg(&mut self.d_muller_f16_t).arg(&mut self.d_muller_f16_nt);
            bm1.launch(cfg_muller_f16)?;
            let mut bm2 = st.launch_builder(&kernels.fn_muller_sync_f16);
            bm2.arg(&self.d_muller_params_ema).arg(&mut self.d_muller_ema_f16_t).arg(&mut self.d_muller_ema_f16_nt);
            bm2.launch(cfg_muller_f16)?;

            let cfg_nf_init = LaunchConfig { grid_dim: (div_ceil(NF_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bi = st.launch_builder(&kernels.fn_nf_init_params);
            bi.arg(&mut self.d_nf_params).arg(&mut self.d_nf_params_ema).arg(&seed);
            bi.launch(cfg_nf_init)?;
            st.memset_zeros(&mut self.d_nf_m)?;
            st.memset_zeros(&mut self.d_nf_v)?;
            self.nf_adam_step = 0;
            let cfg_nf_f16 = LaunchConfig { grid_dim: (div_ceil(NF_F16_WEIGHTS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bs1 = st.launch_builder(&kernels.fn_nf_sync_f16);
            bs1.arg(&self.d_nf_params).arg(&mut self.d_nf_f16_t).arg(&mut self.d_nf_f16_nt);
            bs1.launch(cfg_nf_f16)?;
            let mut bs2 = st.launch_builder(&kernels.fn_nf_sync_f16);
            bs2.arg(&self.d_nf_params_ema).arg(&mut self.d_nf_ema_f16_t).arg(&mut self.d_nf_ema_f16_nt);
            bs2.launch(cfg_nf_f16)?;

            let cfg_or_init = LaunchConfig { grid_dim: (div_ceil(OR_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bo = st.launch_builder(&kernels.fn_orecon_init);
            bo.arg(&mut self.d_or_params).arg(&seed);
            bo.launch(cfg_or_init)?;
            st.memset_zeros(&mut self.d_or_m)?;
            st.memset_zeros(&mut self.d_or_v)?;
            self.or_adam_step = 0;
            st.memset_zeros(&mut self.d_recon_diff_hist[0])?;
            st.memset_zeros(&mut self.d_recon_diff_hist[1])?;
            st.memset_zeros(&mut self.d_recon_spec_hist[0])?;
            st.memset_zeros(&mut self.d_recon_spec_hist[1])?;

            let init_kpn = init_kpn_params(seed, false);
            st.memcpy_htod(&init_kpn, &mut self.d_kpn_params)?;
            st.memcpy_htod(&init_kpn, &mut self.d_kpn_params_ema)?;
            st.memset_zeros(&mut self.d_kpn_m)?;
            st.memset_zeros(&mut self.d_kpn_v)?;
            self.kpn_adam_step = 0;

            let cfg_nedo_init = LaunchConfig { grid_dim: (div_ceil(NEDO_MAX_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bn = st.launch_builder(&kernels.fn_nedo_init_params);
            bn.arg(&mut self.d_nedo_params).arg(&seed).arg(&self.nedo_cfg.node_mode);
            bn.launch(cfg_nedo_init)?;
            let mut bsf = st.launch_builder(&kernels.fn_nedo_sync_f16);
            bsf.arg(&self.d_nedo_params).arg(&mut self.d_nedo_w_f16);
            bsf.launch(LaunchConfig { grid_dim: (div_ceil(2048, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            st.memset_zeros(&mut self.d_nedo_m)?;
            st.memset_zeros(&mut self.d_nedo_v)?;
            st.memset_zeros(&mut self.d_nedo_var_hist[0])?;
            st.memset_zeros(&mut self.d_nedo_var_hist[1])?;
            self.nedo_adam_step = 0;
            self.last_solver_ms = 0.0;
            self.last_taa_ms = 0.0;
            self.last_nedo_did_train = false;
            self.last_gpu_end = None;
            self.last_nedo_loss = 0.0;
        }
        Ok(())
    }

    pub fn configure_nedo(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, cfg: NedoConfig, seed: u64) -> Result<(), DriverError> {
        self.nedo_cfg = NedoConfig {
            node_mode: cfg.node_mode.clamp(0, 2),
            cap_mode: cfg.cap_mode.clamp(0, 2),
            lobe_mode: cfg.lobe_mode.clamp(0, 1),
            cap_d: cfg.cap_d.clamp(0, 2),
            cap_s: cfg.cap_s.clamp(0, 2),
            train_every: cfg.train_every.max(1),
            n_tiles: cfg.n_tiles.clamp(1, NEDO_MAX_TILES),
            lr: cfg.lr,
            eps: cfg.eps.max(1e-4),
            wd_edge: cfg.wd_edge.max(0.0),
            max_grad_norm: cfg.max_grad_norm.max(0.1),
        };
        let st = &eng.stream;
        unsafe {
            let cfg_nedo_init = LaunchConfig { grid_dim: (div_ceil(NEDO_MAX_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut bn = st.launch_builder(&kernels.fn_nedo_init_params);
            bn.arg(&mut self.d_nedo_params).arg(&seed).arg(&self.nedo_cfg.node_mode);
            bn.launch(cfg_nedo_init)?;
            let mut bsf = st.launch_builder(&kernels.fn_nedo_sync_f16);
            bsf.arg(&self.d_nedo_params).arg(&mut self.d_nedo_w_f16);
            bsf.launch(LaunchConfig { grid_dim: (div_ceil(2048, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }
        st.memset_zeros(&mut self.d_nedo_m)?;
        st.memset_zeros(&mut self.d_nedo_v)?;
        st.memset_zeros(&mut self.d_nedo_var_hist[0])?;
        st.memset_zeros(&mut self.d_nedo_var_hist[1])?;
        self.nedo_adam_step = 0;
        Ok(())
    }

    pub fn randomize_kpn_weights(&mut self, eng: &CudaEngine, seed: u64) -> Result<(), DriverError> {
        let init_r = init_kpn_params(seed, true);
        eng.stream.memcpy_htod(&init_r, &mut self.d_kpn_params)?;
        eng.stream.memcpy_htod(&init_r, &mut self.d_kpn_params_ema)?;
        eng.stream.memset_zeros(&mut self.d_kpn_m)?;
        eng.stream.memset_zeros(&mut self.d_kpn_v)?;
        self.kpn_adam_step = 0;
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
        if !cfg.use_nrc || cfg.train_steps == 0 || cfg.gi_mode == 3 || cfg.gi_mode == 13 {
            return Ok(());
        }
        let st = &eng.stream;
        let (f_v, r_v, u_v, _, _, _, _, _) = cam_basis(cam, self.width, self.height);
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let max_lvls_v3_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let ntex_i = self.num_textures as i32;
        let use_nf = cfg.gi_mode == 12 || cfg.gi_mode == 14 || cfg.gi_mode == 15 || cfg.gi_mode == 16;
        let use_v6 = cfg.gi_mode == 18;
        let use_v5 = cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 19;
        let use_muller = cfg.gi_mode == 11;
        let use_v4 = cfg.gi_mode == 8;
        let use_v3 = cfg.gi_mode == 7 || cfg.gi_mode == 9;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;
        let null_ptr: u64 = 0;

        if use_v4 {
            let frustum = [
                cam.pos[0], cam.pos[1], cam.pos[2],
                f_v[0], f_v[1], f_v[2],
                r_v[0], r_v[1], r_v[2],
                u_v[0], u_v[1], u_v[2],
            ];
            st.memcpy_htod(&frustum, &mut self.d_v4_cam_frustum)?;
        }

        let m_rays = cfg.train_rays.min(self.max_train_rays);
        let m_rays_i = m_rays as i32;
        let max_rows_i = self.max_train_rows as i32;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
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
        let cfg_train_v3_wmma = LaunchConfig {
            grid_dim: (div_ceil(m_rays * MAX_TRAIN_DEPTH, 32), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_shad_probes = LaunchConfig {
            grid_dim: (div_ceil(V3_SHAD_PROBES, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_shad_wmma = LaunchConfig {
            grid_dim: (div_ceil(V3_SHAD_PROBES, 32), 1, 1),
            block_dim: (32, 1, 1),
            shared_mem_bytes: 0,
        };

        // N-BSRF 6.0 (gi_mode == 18): Anchored SW grounding + Live HWRT Ring Replay + Convex SH2 Head
        // unc_mode: 0=Full SH2+Replay+EC, 1=SH0+Replay+EC, 2=SH1+Replay+EC, 3=SH2+NoReplay+EC,
        //           4=SH2+Replay+OldReBLUR, 5=SH2+RawCV, 6=Null_Untrained_V6, 7=SH0+RawCV
        if use_v6 {
            if cfg.unc_mode == 6 || cfg.train_steps == 0 {
                return Ok(());
            }
            let sh_order_i: i32 = match cfg.unc_mode {
                1 | 7 => 0,
                2 => 1,
                _ => 2,
            };
            let do_replay = cfg.unc_mode != 3;
            let loss_eps: f32 = if cfg.tau_unc > 0.0 && cfg.tau_unc < 0.20 { cfg.tau_unc } else { 0.04 };
            let replay_cap_i = V6_REPLAY_CAP as i32;
            let cfg_v6_adam = LaunchConfig {
                grid_dim: (div_ceil(V6_TOTAL_PARAMS, 256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let cfg_v6_f16 = LaunchConfig {
                grid_dim: (div_ceil(V5_F16_WEIGHTS, 256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };

            if do_replay {
                let s_anc = seed ^ ((self.frame_idx as u64).wrapping_mul(0xD1B54A32D192ED03));
                let use_tail_i = if self.v6_adam_step >= 2 { 1i32 } else { 0i32 };
                st.memset_zeros(&mut self.d_tr_count)?;
                unsafe {
                    let mut bc = st.launch_builder(&kernels.fn_collect_train_v5);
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
                        .arg(&mut self.d_v4_step_aux)
                        .arg(&mut self.d_tail_geom)
                        .arg(&mut self.d_v5_tail_aux)
                        .arg(&m_rays_i).arg(&s_anc);
                    bc.launch(cfg_rays)?;

                    if use_tail_i != 0 {
                        let mut bt = st.launch_builder(&kernels.fn_v6_eval_tail);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_v5_tail_aux)
                            .arg(&self.d_v6_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bt.launch(cfg_rays)?;
                    }
                    let mut bb = st.launch_builder(&kernels.fn_v6_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_step_dw)
                        .arg(&self.d_v4_step_aux)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_tr_tgt)
                        .arg(&mut self.d_v4_tr_aux)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i);
                    bb.launch(cfg_rays)?;

                    let cfg_push = LaunchConfig {
                        grid_dim: (div_ceil(max_rows_i as usize, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bp = st.launch_builder(&kernels.fn_v6_push_replay);
                    bp.arg(&self.d_tr_geom)
                        .arg(&self.d_tr_tgt)
                        .arg(&self.d_v4_tr_aux)
                        .arg(&self.d_tr_count)
                        .arg(&mut self.d_v6_replay_geom)
                        .arg(&mut self.d_v6_replay_tgt)
                        .arg(&mut self.d_v6_replay_aux)
                        .arg(&mut self.d_v6_replay_cursor)
                        .arg(&max_rows_i).arg(&replay_cap_i);
                    bp.launch(cfg_push)?;
                }

                let batch_sz = m_rays.min(max_rows_i as usize);
                let batch_sz_i = batch_sz as i32;
                let cfg_sample = LaunchConfig {
                    grid_dim: (div_ceil(batch_sz, 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let cfg_train_v6 = LaunchConfig {
                    grid_dim: (div_ceil(batch_sz, 32), 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                };
                for step in 0..cfg.train_steps {
                    let s_smp = seed
                        ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15))
                        ^ ((step as u64).wrapping_mul(0x94D049BB133111EB));
                    st.memset_zeros(&mut self.d_v6_grads)?;
                    st.memset_zeros(&mut self.d_loss_acc)?;
                    unsafe {
                        let mut bsmp = st.launch_builder(&kernels.fn_v6_sample_replay);
                        bsmp.arg(&self.d_v6_replay_geom)
                            .arg(&self.d_v6_replay_tgt)
                            .arg(&self.d_v6_replay_aux)
                            .arg(&self.d_v6_replay_cursor)
                            .arg(&mut self.d_tr_geom)
                            .arg(&mut self.d_tr_tgt)
                            .arg(&mut self.d_v4_tr_aux)
                            .arg(&mut self.d_tr_count)
                            .arg(&batch_sz_i).arg(&replay_cap_i).arg(&s_smp);
                        bsmp.launch(cfg_sample)?;

                        for head_id in [0i32, 1i32] {
                            let sh_arg = if head_id == 0 { sh_order_i } else { 0i32 };
                            let mut bf = st.launch_builder(&kernels.fn_v6_train_head_wmma);
                            bf.arg(&self.d_tr_geom)
                                .arg(&self.d_tr_tgt)
                                .arg(&self.d_v4_tr_aux)
                                .arg(&self.d_tr_count)
                                .arg(&self.d_v6_params)
                                .arg(&self.d_v6_f16_t)
                                .arg(&self.d_v6_f16_nt)
                                .arg(&self.d_world_box)
                                .arg(&self.d_env)
                                .arg(&mut self.d_v6_grads)
                                .arg(&mut self.d_loss_acc)
                                .arg(&head_id)
                                .arg(&batch_sz_i).arg(&blind_i).arg(&max_lvls_v3_i).arg(&sh_arg).arg(&loss_eps);
                            bf.launch(cfg_train_v6)?;
                        }

                        self.v6_adam_step += 1;
                        let step_i = self.v6_adam_step as i32;
                        let lr_grid = cfg.lr * 1.35f32;
                        let lr_mlp = cfg.lr * 0.85f32;
                        let mut ba = st.launch_builder(&kernels.fn_v6_adamw_ema);
                        ba.arg(&mut self.d_v6_params)
                            .arg(&mut self.d_v6_params_ema)
                            .arg(&mut self.d_v6_m)
                            .arg(&mut self.d_v6_v)
                            .arg(&self.d_v6_grads)
                            .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                        ba.launch(cfg_v6_adam)?;

                        let mut bs1 = st.launch_builder(&kernels.fn_v6_sync_f16);
                        bs1.arg(&self.d_v6_params).arg(&mut self.d_v6_f16_t).arg(&mut self.d_v6_f16_nt);
                        bs1.launch(cfg_v6_f16)?;
                        if step + 1 == cfg.train_steps {
                            let mut bs2 = st.launch_builder(&kernels.fn_v6_sync_f16);
                            bs2.arg(&self.d_v6_params_ema).arg(&mut self.d_v6_ema_f16_t).arg(&mut self.d_v6_ema_f16_nt);
                            bs2.launch(cfg_v6_f16)?;
                        }
                    }
                }
            } else {
                for step in 0..cfg.train_steps {
                    let s_tr = seed
                        ^ ((self.frame_idx as u64).wrapping_mul(0xD1B54A32D192ED03))
                        ^ ((step as u64).wrapping_mul(0x94D049BB133111EB));
                    let use_tail_i = if self.v6_adam_step >= 2 { 1i32 } else { 0i32 };
                    st.memset_zeros(&mut self.d_tr_count)?;
                    st.memset_zeros(&mut self.d_loss_acc)?;
                    st.memset_zeros(&mut self.d_v6_grads)?;
                    unsafe {
                        let mut bc = st.launch_builder(&kernels.fn_collect_train_v5);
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
                            .arg(&mut self.d_v4_step_aux)
                            .arg(&mut self.d_tail_geom)
                            .arg(&mut self.d_v5_tail_aux)
                            .arg(&m_rays_i).arg(&s_tr);
                        bc.launch(cfg_rays)?;

                        if use_tail_i != 0 {
                            let mut bt = st.launch_builder(&kernels.fn_v6_eval_tail);
                            bt.arg(&self.d_tail_geom)
                                .arg(&self.d_v5_tail_aux)
                                .arg(&self.d_v6_params_ema)
                                .arg(&self.d_world_box)
                                .arg(&mut self.d_tail_raw3)
                                .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_v3_i);
                            bt.launch(cfg_rays)?;
                        }
                        let mut bb = st.launch_builder(&kernels.fn_v6_backup_targets);
                        bb.arg(&self.d_step_geom)
                            .arg(&self.d_step_dw)
                            .arg(&self.d_v4_step_aux)
                            .arg(&self.d_tail_geom)
                            .arg(&self.d_tail_raw3)
                            .arg(&mut self.d_tr_geom)
                            .arg(&mut self.d_tr_tgt)
                            .arg(&mut self.d_v4_tr_aux)
                            .arg(&mut self.d_tr_count)
                            .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i);
                        bb.launch(cfg_rays)?;

                        for head_id in [0i32, 1i32] {
                            let sh_arg = if head_id == 0 { sh_order_i } else { 0i32 };
                            let mut bf = st.launch_builder(&kernels.fn_v6_train_head_wmma);
                            bf.arg(&self.d_tr_geom)
                                .arg(&self.d_tr_tgt)
                                .arg(&self.d_v4_tr_aux)
                                .arg(&self.d_tr_count)
                                .arg(&self.d_v6_params)
                                .arg(&self.d_v6_f16_t)
                                .arg(&self.d_v6_f16_nt)
                                .arg(&self.d_world_box)
                                .arg(&self.d_env)
                                .arg(&mut self.d_v6_grads)
                                .arg(&mut self.d_loss_acc)
                                .arg(&head_id)
                                .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_v3_i).arg(&sh_arg).arg(&loss_eps);
                            bf.launch(cfg_train_v3_wmma)?;
                        }

                        self.v6_adam_step += 1;
                        let step_i = self.v6_adam_step as i32;
                        let lr_grid = cfg.lr * 1.35f32;
                        let lr_mlp = cfg.lr * 0.85f32;
                        let mut ba = st.launch_builder(&kernels.fn_v6_adamw_ema);
                        ba.arg(&mut self.d_v6_params)
                            .arg(&mut self.d_v6_params_ema)
                            .arg(&mut self.d_v6_m)
                            .arg(&mut self.d_v6_v)
                            .arg(&self.d_v6_grads)
                            .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                        ba.launch(cfg_v6_adam)?;

                        let mut bs1 = st.launch_builder(&kernels.fn_v6_sync_f16);
                        bs1.arg(&self.d_v6_params).arg(&mut self.d_v6_f16_t).arg(&mut self.d_v6_f16_nt);
                        bs1.launch(cfg_v6_f16)?;
                        let mut bs2 = st.launch_builder(&kernels.fn_v6_sync_f16);
                        bs2.arg(&self.d_v6_params_ema).arg(&mut self.d_v6_ema_f16_t).arg(&mut self.d_v6_ema_f16_nt);
                        bs2.launch(cfg_v6_f16)?;
                    }
                }
            }
            return Ok(());
        }

        let eff_steps = if use_v5 && cfg.warmup_frames > 0 && cfg.steady_steps > 0 && self.frame_idx >= cfg.warmup_frames {
            cfg.steady_steps
        } else {
            cfg.train_steps
        };
        for step in 0..eff_steps {
            let s_tr = seed
                ^ ((self.frame_idx as u64).wrapping_mul(0xD1B54A32D192ED03))
                ^ ((step as u64).wrapping_mul(0x94D049BB133111EB));
            let cur_step = if use_nf {
                self.nf_adam_step
            } else if use_v5 {
                self.v5_adam_step
            } else if use_muller {
                self.muller_adam_step
            } else if use_v4 {
                self.v4_adam_step
            } else if use_v3 {
                self.v3_adam_step
            } else if use_nbsrf {
                self.nb_adam_step
            } else {
                self.adam_step
            };
            let use_tail_i = if use_nf || use_v4 || use_v5 || use_muller {
                if cur_step >= 2 { 1i32 } else { 0i32 }
            } else if cur_step >= 4 {
                1i32
            } else {
                0i32
            };

            st.memset_zeros(&mut self.d_tr_count)?;
            st.memset_zeros(&mut self.d_loss_acc)?;

            unsafe {
                if use_nf {
                    let mut bc = st.launch_builder(&kernels.fn_nf_collect_train);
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
                        .arg(&mut self.d_nf_step_info12)
                        .arg(&mut self.d_tail_geom)
                        .arg(&mut self.d_nf_tail_spec_k)
                        .arg(&m_rays_i).arg(&s_tr);
                    bc.launch(cfg_rays)?;

                    st.memset_zeros(&mut self.d_nf_grads)?;
                    if use_tail_i != 0 {
                        let cfg_nf_tail = LaunchConfig {
                            grid_dim: (div_ceil(m_rays, 128), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bt = st.launch_builder(&kernels.fn_nf_eval_tail);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_nf_tail_spec_k)
                            .arg(&self.d_nf_params_ema)
                            .arg(&self.d_nf_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_i);
                        bt.launch(cfg_nf_tail)?;
                    }
                    let mut bb = st.launch_builder(&kernels.fn_nf_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_nf_step_info12)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_nf_tr_tgt8)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i);
                    bb.launch(cfg_rays)?;

                    let n_valid_i = st.clone_dtoh(&self.d_tr_count)?[0].clamp(1, max_rows_i);
                    let cfg_nf_wmma = LaunchConfig {
                        grid_dim: (div_ceil(max_rows_i as usize, 32), 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bf = st.launch_builder(&kernels.fn_nf_train_step);
                    bf.arg(&self.d_tr_geom)
                        .arg(&self.d_nf_tr_tgt8)
                        .arg(&self.d_nf_params)
                        .arg(&self.d_nf_f16_t)
                        .arg(&self.d_nf_f16_nt)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_nf_grads)
                        .arg(&mut self.d_loss_acc)
                        .arg(&max_rows_i).arg(&n_valid_i).arg(&blind_i).arg(&max_lvls_i);
                    bf.launch(cfg_nf_wmma)?;

                    self.nf_adam_step += 1;
                    let step_i = self.nf_adam_step as i32;
                    let lr_grid = cfg.lr * 1.4f32;
                    let lr_mlp = cfg.lr;
                    let cfg_nf_adam = LaunchConfig {
                        grid_dim: (div_ceil(NF_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_nf_adamw_ema);
                    ba.arg(&mut self.d_nf_params)
                        .arg(&mut self.d_nf_params_ema)
                        .arg(&mut self.d_nf_m)
                        .arg(&mut self.d_nf_v)
                        .arg(&self.d_nf_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                    ba.launch(cfg_nf_adam)?;

                    let cfg_nf_f16 = LaunchConfig {
                        grid_dim: (div_ceil(NF_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bm1 = st.launch_builder(&kernels.fn_nf_sync_f16);
                    bm1.arg(&self.d_nf_params).arg(&mut self.d_nf_f16_t).arg(&mut self.d_nf_f16_nt);
                    bm1.launch(cfg_nf_f16)?;
                    let mut bm2 = st.launch_builder(&kernels.fn_nf_sync_f16);
                    bm2.arg(&self.d_nf_params_ema).arg(&mut self.d_nf_ema_f16_t).arg(&mut self.d_nf_ema_f16_nt);
                    bm2.launch(cfg_nf_f16)?;
                    continue;
                }
                if use_v5 {
                    let prof_tr = std::env::var_os("NLO_PROF_TRAIN").is_some();
                    let tflag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
                    let ev0 = if prof_tr { Some(st.record_event(tflag)?) } else { None };
                    let fn_ct = if (cfg.fast_opts & 512) != 0 {
                        &kernels.fn_collect_train_v5_bd
                    } else {
                        &kernels.fn_collect_train_v5
                    };
                    let mut bc = st.launch_builder(fn_ct);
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
                        .arg(&mut self.d_v4_step_aux)
                        .arg(&mut self.d_tail_geom)
                        .arg(&mut self.d_v5_tail_aux)
                        .arg(&m_rays_i).arg(&s_tr);
                    bc.launch(cfg_rays)?;
                    let ev1 = if prof_tr { Some(st.record_event(tflag)?) } else { None };

                    st.memset_zeros(&mut self.d_v5_grads)?;
                    if use_tail_i != 0 {
                        if (cfg.fast_opts & 16) != 0 {
                            let cfg_tail_256 = LaunchConfig {
                                grid_dim: (div_ceil(m_rays, 256), 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let mut bt = st.launch_builder(&kernels.fn_v5_eval_tail_fast);
                            bt.arg(&self.d_tail_geom)
                                .arg(&self.d_v5_tail_aux)
                                .arg(&self.d_v5_params_ema)
                                .arg(&self.d_v5_ema_f16_t)
                                .arg(&self.d_world_box)
                                .arg(&mut self.d_tail_raw3)
                                .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_v3_i);
                            bt.launch(cfg_tail_256)?;
                        } else {
                            let mut bt = st.launch_builder(&kernels.fn_v5_eval_tail);
                            bt.arg(&self.d_tail_geom)
                                .arg(&self.d_v5_tail_aux)
                                .arg(&self.d_v5_params_ema)
                                .arg(&self.d_world_box)
                                .arg(&mut self.d_tail_raw3)
                                .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_v3_i);
                            bt.launch(cfg_rays)?;
                        }
                    }
                    let ev2 = if prof_tr { Some(st.record_event(tflag)?) } else { None };
                    let mut bb = st.launch_builder(&kernels.fn_v5_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_step_dw)
                        .arg(&self.d_v4_step_aux)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_tr_tgt)
                        .arg(&mut self.d_v4_tr_aux)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i);
                    bb.launch(cfg_rays)?;
                    let ev3 = if prof_tr { Some(st.record_event(tflag)?) } else { None };

                    for head_id in [0i32, 1i32] {
                        let mut bf = st.launch_builder(&kernels.fn_v5_train_head_wmma);
                        bf.arg(&self.d_tr_geom)
                            .arg(&self.d_tr_tgt)
                            .arg(&self.d_v4_tr_aux)
                            .arg(&self.d_tr_count)
                            .arg(&self.d_v5_params)
                            .arg(&self.d_v5_f16_t)
                            .arg(&self.d_v5_f16_nt)
                            .arg(&self.d_world_box)
                            .arg(&self.d_env)
                            .arg(&mut self.d_v5_grads)
                            .arg(&mut self.d_loss_acc)
                            .arg(&head_id)
                            .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bf.launch(cfg_train_v3_wmma)?;
                    }

                    // Sun-gated cached Head 2: 0 cost on non-sunlit scenes; on sunlit scenes collect 4096 probes 1x/frame & train across all steps!
                    if cfg.use_shadow_head && !cfg.blind_zero && self.has_sun {
                        let max_probes_i = V5_SHAD_PROBES as i32;
                        if step == 0 {
                            let s_sh = s_tr.wrapping_add(0x27D4EB2F165667C5);
                            st.memset_zeros(&mut self.d_v3_shad_count)?;
                            let mut bsp = st.launch_builder(&kernels.fn_collect_shadow_ao_v3);
                            bsp.arg(&self.d_tlas_nodes)
                                .arg(&self.d_tlas_instances)
                                .arg(&self.d_blas_nodes)
                                .arg(&self.d_blas_tri_isect)
                                .arg(&self.d_emissives)
                                .arg(&self.d_emissive_alias)
                                .arg(&nem_i).arg(&use_alias_i)
                                .arg(&self.d_env)
                                .arg(&self.d_g_pos_t[cur])
                                .arg(&self.d_g_norm_r[cur])
                                .arg(&self.d_g_spec_alb)
                                .arg(&mut self.d_v3_shad_geom)
                                .arg(&mut self.d_v3_shad_tgt)
                                .arg(&mut self.d_v3_shad_count)
                                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                                .arg(&w_i).arg(&h_i).arg(&max_probes_i).arg(&s_sh);
                            bsp.launch(cfg_shad_probes)?;
                        }

                        let head_shad = 2i32;
                        let mut bfs = st.launch_builder(&kernels.fn_v5_train_head_wmma);
                        bfs.arg(&self.d_v3_shad_geom)
                            .arg(&self.d_v3_shad_tgt)
                            .arg(&null_ptr)
                            .arg(&self.d_v3_shad_count)
                            .arg(&self.d_v5_params)
                            .arg(&self.d_v5_f16_t)
                            .arg(&self.d_v5_f16_nt)
                            .arg(&self.d_world_box)
                            .arg(&self.d_env)
                            .arg(&mut self.d_v5_grads)
                            .arg(&mut self.d_loss_acc)
                            .arg(&head_shad)
                            .arg(&max_probes_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bfs.launch(cfg_shad_wmma)?;
                    }

                    let ev4 = if prof_tr { Some(st.record_event(tflag)?) } else { None };
                    self.v5_adam_step += 1;
                    let step_i = self.v5_adam_step as i32;
                    let lr_grid = cfg.lr * 1.35f32;
                    let lr_mlp = cfg.lr * 0.85f32;
                    let cfg_v5_adam = LaunchConfig {
                        grid_dim: (div_ceil(V5_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_v5_adamw_ema);
                    ba.arg(&mut self.d_v5_params)
                        .arg(&mut self.d_v5_params_ema)
                        .arg(&mut self.d_v5_m)
                        .arg(&mut self.d_v5_v)
                        .arg(&self.d_v5_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                    ba.launch(cfg_v5_adam)?;
                    let ev5 = if prof_tr { Some(st.record_event(tflag)?) } else { None };

                    let cfg_v5_f16 = LaunchConfig {
                        grid_dim: (div_ceil(V5_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bs1 = st.launch_builder(&kernels.fn_v5_sync_f16);
                    bs1.arg(&self.d_v5_params).arg(&mut self.d_v5_f16_t).arg(&mut self.d_v5_f16_nt);
                    bs1.launch(cfg_v5_f16)?;
                    let mut bs2 = st.launch_builder(&kernels.fn_v5_sync_f16);
                    bs2.arg(&self.d_v5_params_ema).arg(&mut self.d_v5_ema_f16_t).arg(&mut self.d_v5_ema_f16_nt);
                    bs2.launch(cfg_v5_f16)?;
                    if let (Some(e0), Some(e1), Some(e2), Some(e3), Some(e4), Some(e5)) = (ev0, ev1, ev2, ev3, ev4, ev5) {
                        let e6 = st.record_event(tflag)?;
                        if step == 0 {
                            eprintln!("SUB_TR collect={:.3} tail={:.3} backup={:.3} wmma={:.3} adam={:.3} sync={:.3}",
                                e0.elapsed_ms(&e1)?, e1.elapsed_ms(&e2)?, e2.elapsed_ms(&e3)?,
                                e3.elapsed_ms(&e4)?, e4.elapsed_ms(&e5)?, e5.elapsed_ms(&e6)?);
                        }
                    }
                    continue;
                } else if use_v4 {
                    let mut bc = st.launch_builder(&kernels.fn_collect_train_v4);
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
                        .arg(&mut self.d_v4_step_aux)
                        .arg(&mut self.d_tail_geom)
                        .arg(&m_rays_i).arg(&s_tr);
                    bc.launch(cfg_rays)?;

                    st.memset_zeros(&mut self.d_v4_grads)?;
                    if use_tail_i != 0 {
                        let mut bt = st.launch_builder(&kernels.fn_v4_eval_tail);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_v4_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bt.launch(cfg_rays)?;
                    }
                    let mut bb = st.launch_builder(&kernels.fn_v4_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_step_dw)
                        .arg(&self.d_v4_step_aux)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_tr_tgt)
                        .arg(&mut self.d_v4_tr_aux)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i).arg(&blind_i);
                    bb.launch(cfg_rays)?;

                    for head_id in [0i32, 1i32] {
                        let mut bf = st.launch_builder(&kernels.fn_v4_train_head_wmma);
                        bf.arg(&self.d_tr_geom)
                            .arg(&self.d_tr_tgt)
                            .arg(&self.d_v4_tr_aux)
                            .arg(&self.d_tr_count)
                            .arg(&self.d_v4_params)
                            .arg(&self.d_v4_f16_t)
                            .arg(&self.d_v4_f16_nt)
                            .arg(&self.d_world_box)
                            .arg(&self.d_env)
                            .arg(&self.d_v4_cam_frustum)
                            .arg(&mut self.d_v4_grads)
                            .arg(&mut self.d_loss_acc)
                            .arg(&head_id)
                            .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bf.launch(cfg_train_v3_wmma)?;
                    }

                    let run_shad_probe = cfg.use_shadow_head && !cfg.blind_zero && (cfg.gi_mode != 9 || step == 0);
                    if run_shad_probe {
                        let max_probes_i = V4_SHAD_PROBES as i32;
                        if step == 0 {
                            let s_sh = s_tr.wrapping_add(0x27D4EB2F165667C5);
                            st.memset_zeros(&mut self.d_v4_shad_count)?;
                            let mut bsp = st.launch_builder(&kernels.fn_collect_shadow_ao_v4);
                            bsp.arg(&self.d_tlas_nodes)
                                .arg(&self.d_tlas_instances)
                                .arg(&self.d_blas_nodes)
                                .arg(&self.d_blas_tri_isect)
                                .arg(&self.d_blas_tri_shade)
                                .arg(&self.d_emissives)
                                .arg(&self.d_emissive_alias)
                                .arg(&nem_i).arg(&use_alias_i)
                                .arg(&self.d_env)
                                .arg(&self.d_g_pos_t[cur])
                                .arg(&self.d_g_norm_r[cur])
                                .arg(&self.d_g_spec_alb)
                                .arg(&mut self.d_v4_shad_geom)
                                .arg(&mut self.d_v4_shad_tgt)
                                .arg(&mut self.d_v4_shad_count)
                                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                                .arg(&w_i).arg(&h_i).arg(&max_probes_i).arg(&s_sh);
                            bsp.launch(cfg_shad_probes)?;
                        }

                        if step == 0 {
                            let head_shad = 2i32;
                            let mut bfs = st.launch_builder(&kernels.fn_v4_train_head_wmma);
                            bfs.arg(&self.d_v4_shad_geom)
                                .arg(&self.d_v4_shad_tgt)
                                .arg(&null_ptr)
                                .arg(&self.d_v4_shad_count)
                                .arg(&self.d_v4_params)
                                .arg(&self.d_v4_f16_t)
                                .arg(&self.d_v4_f16_nt)
                                .arg(&self.d_world_box)
                                .arg(&self.d_env)
                                .arg(&self.d_v4_cam_frustum)
                                .arg(&mut self.d_v4_grads)
                                .arg(&mut self.d_loss_acc)
                                .arg(&head_shad)
                                .arg(&max_probes_i).arg(&blind_i).arg(&max_lvls_v3_i);
                            bfs.launch(cfg_shad_wmma)?;
                        }
                    }

                    self.v4_adam_step += 1;
                    let step_i = self.v4_adam_step as i32;
                    let lr_grid = cfg.lr * 1.35f32;
                    let lr_mlp = cfg.lr * 0.85f32;
                    let cfg_v4_adam = LaunchConfig {
                        grid_dim: (div_ceil(V4_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_v4_adamw_ema);
                    ba.arg(&mut self.d_v4_params)
                        .arg(&mut self.d_v4_params_ema)
                        .arg(&mut self.d_v4_m)
                        .arg(&mut self.d_v4_v)
                        .arg(&self.d_v4_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                    ba.launch(cfg_v4_adam)?;

                    let cfg_v4_f16 = LaunchConfig {
                        grid_dim: (div_ceil(V4_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bs1 = st.launch_builder(&kernels.fn_v4_sync_f16);
                    bs1.arg(&self.d_v4_params).arg(&mut self.d_v4_f16_t).arg(&mut self.d_v4_f16_nt);
                    bs1.launch(cfg_v4_f16)?;
                    let mut bs2 = st.launch_builder(&kernels.fn_v4_sync_f16);
                    bs2.arg(&self.d_v4_params_ema).arg(&mut self.d_v4_ema_f16_t).arg(&mut self.d_v4_ema_f16_nt);
                    bs2.launch(cfg_v4_f16)?;
                    continue;
                } else if use_muller {
                    let mut bc = st.launch_builder(&kernels.fn_collect_train_muller);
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

                    st.memset_zeros(&mut self.d_muller_grads)?;
                    if use_tail_i != 0 {
                        let cfg_muller_tail = LaunchConfig {
                            grid_dim: (div_ceil(m_rays, 128), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bt = st.launch_builder(&kernels.fn_muller_eval_tail);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_muller_params_ema)
                            .arg(&self.d_muller_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_i);
                        bt.launch(cfg_muller_tail)?;
                    }
                    let mut bb = st.launch_builder(&kernels.fn_muller_backup_targets);
                    bb.arg(&self.d_step_geom)
                        .arg(&self.d_step_dw)
                        .arg(&self.d_tail_geom)
                        .arg(&self.d_tail_raw3)
                        .arg(&mut self.d_tr_geom)
                        .arg(&mut self.d_tr_tgt)
                        .arg(&mut self.d_tr_count)
                        .arg(&m_rays_i).arg(&max_rows_i).arg(&use_tail_i);
                    bb.launch(cfg_rays)?;

                    let cfg_muller_wmma = LaunchConfig {
                        grid_dim: (div_ceil(m_rays * MAX_TRAIN_DEPTH, 32), 1, 1),
                        block_dim: (64, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bf = st.launch_builder(&kernels.fn_muller_train_wmma);
                    bf.arg(&self.d_tr_geom)
                        .arg(&self.d_tr_tgt)
                        .arg(&self.d_tr_count)
                        .arg(&self.d_muller_params)
                        .arg(&self.d_muller_f16_t)
                        .arg(&self.d_muller_f16_nt)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_muller_grads)
                        .arg(&mut self.d_loss_acc)
                        .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_i);
                    bf.launch(cfg_muller_wmma)?;

                    self.muller_adam_step += 1;
                    let step_i = self.muller_adam_step as i32;
                    let lr_grid = cfg.lr * 1.4f32;
                    let lr_mlp = cfg.lr;
                    let cfg_m_adam = LaunchConfig {
                        grid_dim: (div_ceil(MULLER_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_muller_adamw_ema);
                    ba.arg(&mut self.d_muller_params)
                        .arg(&mut self.d_muller_params_ema)
                        .arg(&mut self.d_muller_m)
                        .arg(&mut self.d_muller_v)
                        .arg(&self.d_muller_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                    ba.launch(cfg_m_adam)?;

                    let cfg_m_f16 = LaunchConfig {
                        grid_dim: (div_ceil(MULLER_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bm1 = st.launch_builder(&kernels.fn_muller_sync_f16);
                    bm1.arg(&self.d_muller_params).arg(&mut self.d_muller_f16_t).arg(&mut self.d_muller_f16_nt);
                    bm1.launch(cfg_m_f16)?;
                    let mut bm2 = st.launch_builder(&kernels.fn_muller_sync_f16);
                    bm2.arg(&self.d_muller_params_ema).arg(&mut self.d_muller_ema_f16_t).arg(&mut self.d_muller_ema_f16_nt);
                    bm2.launch(cfg_m_f16)?;
                    continue;
                }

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

                if use_v3 {
                    st.memset_zeros(&mut self.d_v3_grads)?;
                    if use_tail_i != 0 {
                        let mut bt = st.launch_builder(&kernels.fn_v3_eval_tail);
                        bt.arg(&self.d_tail_geom)
                            .arg(&self.d_v3_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_tail_raw3)
                            .arg(&m_rays_i).arg(&blind_i).arg(&max_lvls_v3_i);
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

                    for head_id in [0i32, 1i32] {
                        let mut bf = st.launch_builder(&kernels.fn_v3_train_head_wmma);
                        bf.arg(&self.d_tr_geom)
                            .arg(&self.d_tr_tgt)
                            .arg(&self.d_tr_count)
                            .arg(&self.d_v3_params)
                            .arg(&self.d_v3_f16_t)
                            .arg(&self.d_v3_f16_nt)
                            .arg(&self.d_world_box)
                            .arg(&self.d_env)
                            .arg(&mut self.d_v3_grads)
                            .arg(&mut self.d_loss_acc)
                            .arg(&head_id)
                            .arg(&max_rows_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bf.launch(cfg_train_v3_wmma)?;
                    }

                    let run_shad_probe = cfg.use_shadow_head && !cfg.blind_zero && (cfg.gi_mode != 9 || step == 0);
                    if run_shad_probe {
                        let max_probes_i = V3_SHAD_PROBES as i32;
                        let s_sh = s_tr.wrapping_add(0x27D4EB2F165667C5);
                        st.memset_zeros(&mut self.d_v3_shad_count)?;
                        let mut bsp = st.launch_builder(&kernels.fn_collect_shadow_ao_v3);
                        bsp.arg(&self.d_tlas_nodes)
                            .arg(&self.d_tlas_instances)
                            .arg(&self.d_blas_nodes)
                            .arg(&self.d_blas_tri_isect)
                            .arg(&self.d_emissives)
                            .arg(&self.d_emissive_alias)
                            .arg(&nem_i).arg(&use_alias_i)
                            .arg(&self.d_env)
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_spec_alb)
                            .arg(&mut self.d_v3_shad_geom)
                            .arg(&mut self.d_v3_shad_tgt)
                            .arg(&mut self.d_v3_shad_count)
                            .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                            .arg(&w_i).arg(&h_i).arg(&max_probes_i).arg(&s_sh);
                        bsp.launch(cfg_shad_probes)?;

                        let head_shad = 2i32;
                        let mut bfs = st.launch_builder(&kernels.fn_v3_train_head_wmma);
                        bfs.arg(&self.d_v3_shad_geom)
                            .arg(&self.d_v3_shad_tgt)
                            .arg(&self.d_v3_shad_count)
                            .arg(&self.d_v3_params)
                            .arg(&self.d_v3_f16_t)
                            .arg(&self.d_v3_f16_nt)
                            .arg(&self.d_world_box)
                            .arg(&self.d_env)
                            .arg(&mut self.d_v3_grads)
                            .arg(&mut self.d_loss_acc)
                            .arg(&head_shad)
                            .arg(&max_probes_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bfs.launch(cfg_shad_wmma)?;
                    }

                    self.v3_adam_step += 1;
                    let step_i = self.v3_adam_step as i32;
                    let lr_grid = cfg.lr * 1.35f32;
                    let lr_mlp = cfg.lr * 0.85f32;
                    let cfg_v3_adam = LaunchConfig {
                        grid_dim: (div_ceil(V3_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_v3_adamw_ema);
                    ba.arg(&mut self.d_v3_params)
                        .arg(&mut self.d_v3_params_ema)
                        .arg(&mut self.d_v3_m)
                        .arg(&mut self.d_v3_v)
                        .arg(&self.d_v3_grads)
                        .arg(&lr_grid).arg(&lr_mlp).arg(&cfg.ema_decay).arg(&step_i);
                    ba.launch(cfg_v3_adam)?;

                    let cfg_v3_f16 = LaunchConfig {
                        grid_dim: (div_ceil(V3_F16_WEIGHTS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bs1 = st.launch_builder(&kernels.fn_v3_sync_f16);
                    bs1.arg(&self.d_v3_params).arg(&mut self.d_v3_f16_t).arg(&mut self.d_v3_f16_nt);
                    bs1.launch(cfg_v3_f16)?;
                    let mut bs2 = st.launch_builder(&kernels.fn_v3_sync_f16);
                    bs2.arg(&self.d_v3_params_ema).arg(&mut self.d_v3_ema_f16_t).arg(&mut self.d_v3_ema_f16_nt);
                    bs2.launch(cfg_v3_f16)?;
                } else if use_nbsrf {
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

    /// Evaluate N-BSRF 3.0 triple-head (`Head 0 Diff`, `Head 1 Spec`, `Head 2 Shad+AO`) via Tensor-Core WMMA (`block=32`).
    pub fn run_v3_primary_eval(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_v3_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let cfg_eval_v3 = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut be = st.launch_builder(&kernels.fn_v3_eval_primary);
            be.arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v3_params_ema)
                .arg(&self.d_v3_ema_f16_t)
                .arg(&self.d_world_box)
                .arg(&self.d_env)
                .arg(&mut self.d_v3_diff_pred_unc)
                .arg(&mut self.d_v3_spec_pred_unc)
                .arg(&mut self.d_v3_shad_pred_unc)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_v3_i);
            be.launch(cfg_eval_v3)?;
        }
        Ok(())
    }

    /// Evaluate N-BSRF 4.0 triple-head (`Head 0 Demodulated NIRC+L_scene`, `Head 1 Cone Spec+d_hit+MirrorWarp`, `Head 2 Frustum Shad+d_occ+AO+V_area`) via WMMA.
    pub fn run_v4_primary_eval(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_v4_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_mirror_warp_i = if cfg.unc_mode == 4 { 0i32 } else { 1i32 };
        let (f_v, r_v, u_v, _, _, _, _, _) = cam_basis(cam, self.width, self.height);
        let frustum = [
            cam.pos[0], cam.pos[1], cam.pos[2],
            f_v[0], f_v[1], f_v[2],
            r_v[0], r_v[1], r_v[2],
            u_v[0], u_v[1], u_v[2],
        ];
        st.memcpy_htod(&frustum, &mut self.d_v4_cam_frustum)?;
        let cfg_eval_v4 = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut be = st.launch_builder(&kernels.fn_v4_eval_primary);
            be.arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v4_params_ema)
                .arg(&self.d_v4_ema_f16_t)
                .arg(&self.d_world_box)
                .arg(&self.d_env)
                .arg(&self.d_v4_cam_frustum)
                .arg(&mut self.d_v4_diff_pred_unc)
                .arg(&mut self.d_v4_spec_pred_unc)
                .arg(&mut self.d_v4_shad_pred_unc)
                .arg(&mut self.d_v4_area_shad_unc)
                .arg(&mut self.d_v4_dhit_pred)
                .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_v4_i).arg(&use_mirror_warp_i);
            be.launch(cfg_eval_v4)?;
        }
        Ok(())
    }

    /// Evaluate N-BSRF 5.0 Neural-First (`Head 0 Demodulated Diff + Folded-vMF Guide`, `Head 1 Demodulated Spec`, `Sun-Gated Head 2`) via WMMA.
    pub fn run_v5_primary_eval(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_v5_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_shad_i = if cfg.use_shadow_head && self.has_sun { 1i32 } else { 0i32 };
        let cfg_eval_v5 = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            if (cfg.fast_opts & 64) != 0 && self.frame_idx >= 1 && (self.width & 1) == 0 {
                let half_total = (self.width >> 1) * self.height;
                let cfg_eval_chkr = LaunchConfig {
                    grid_dim: (div_ceil(half_total, 256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let parity_i = (self.frame_idx & 1) as i32;
                let mut be = st.launch_builder(&kernels.fn_v5_eval_primary_checker);
                be.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v5_params_ema)
                    .arg(&self.d_v5_ema_f16_t)
                    .arg(&self.d_world_box)
                    .arg(&self.d_env)
                    .arg(&mut self.d_v5_diff_pred_unc)
                    .arg(&mut self.d_v5_spec_pred_unc)
                    .arg(&mut self.d_v5_shad_pred_unc)
                    .arg(&mut self.d_v5_guide_pred)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_v5_i).arg(&use_shad_i).arg(&parity_i);
                be.launch(cfg_eval_chkr)?;
            } else {
                let fn_ep = if (cfg.fast_opts & 32) != 0 {
                    &kernels.fn_v5_eval_primary_fast
                } else {
                    &kernels.fn_v5_eval_primary
                };
                let mut be = st.launch_builder(fn_ep);
                be.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v5_params_ema)
                    .arg(&self.d_v5_ema_f16_t)
                    .arg(&self.d_world_box)
                    .arg(&self.d_env)
                    .arg(&mut self.d_v5_diff_pred_unc)
                    .arg(&mut self.d_v5_spec_pred_unc)
                    .arg(&mut self.d_v5_shad_pred_unc)
                    .arg(&mut self.d_v5_guide_pred)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_v5_i).arg(&use_shad_i);
                be.launch(cfg_eval_v5)?;
            }
        }
        Ok(())
    }

    /// Run N-BSRF 6.0 (gi_mode == 18) primary G-buffer eval with exact fp16-quantized SH2 residual.
    pub fn run_v6_primary_eval(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_v6_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_shad_i = if cfg.use_shadow_head && self.has_sun { 1i32 } else { 0i32 };
        let sh_order_i: i32 = match cfg.unc_mode {
            1 | 7 => 0,
            2 => 1,
            _ => 2,
        };
        let cfg_eval_v6 = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut be = st.launch_builder(&kernels.fn_v6_eval_primary);
            be.arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v6_params_ema)
                .arg(&self.d_v6_ema_f16_t)
                .arg(&self.d_world_box)
                .arg(&self.d_env)
                .arg(&mut self.d_v5_diff_pred_unc)
                .arg(&mut self.d_v6_diff_base)
                .arg(&mut self.d_v6_sh_h2)
                .arg(&mut self.d_v5_spec_pred_unc)
                .arg(&mut self.d_v5_shad_pred_unc)
                .arg(&mut self.d_v5_guide_pred)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&blind_i).arg(&max_lvls_v6_i).arg(&use_shad_i).arg(&sh_order_i);
            be.launch(cfg_eval_v6)?;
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
        let target_alpha_min = if (cfg.fast_opts & 1024) != 0 { 0.001f32 } else { 0.012f32 };
        self.set_ggx_alpha_min(eng, kernels, target_alpha_min)?;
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

        // 1B. N-BSRF 3.0 (gi_mode == 7): Train 3-Head WMMA + 4,096 Shadow/AO Probes + Primary Eval BEFORE Sun Shadow!
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let max_lvls_v3_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let ntex_i = self.num_textures as i32;
        let use_nbsrf = cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6;

        let mut pre_train_ms = 0.0f64;
        let mut pre_eval_ms = 0.0f64;
        if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
            let t_tr3 = Instant::now();
            self.run_online_training(eng, kernels, cam, cfg, seed)?;
            if prof { st.synchronize()?; }
            pre_train_ms = if prof { t_tr3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

            let t_ev3 = Instant::now();
            if cfg.gi_mode == 18 {
                self.run_v6_primary_eval(eng, kernels, cam, cfg)?;
            } else if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 19 {
                self.run_v5_primary_eval(eng, kernels, cam, cfg)?;
            } else if cfg.gi_mode == 8 {
                self.run_v4_primary_eval(eng, kernels, cam, cfg)?;
            } else {
                self.run_v3_primary_eval(eng, kernels, cam, cfg)?;
            }
            if prof { st.synchronize()?; }
            pre_eval_ms = if prof { t_ev3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        }

        // 2. O(1) Walker Alias Table ReSTIR DI (Split Diff/Spec Direct Output)
        let t1 = Instant::now();
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let is_pure_neural = (12..=16).contains(&cfg.gi_mode);
        let use_restir_i = if cfg.use_restir && !is_pure_neural { cfg.restir_mode as i32 } else { 0i32 };
        let dual_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
        let gi_mode_i = cfg.gi_mode as i32;
        let w_i = w as i32;
        let h_i = h as i32;
        let separate_sun_i = if cfg.gi_mode >= 6 { 1i32 } else { 0i32 };
        let use_shad_i = if cfg.use_shadow_head { 1i32 } else { 0i32 };
        let frame_idx_i = self.frame_idx as i32;
        let null_ptr: u64 = 0;
        {
            let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
            let s2 = s1.wrapping_add(0xBF58476D1CE4E5B9);
            unsafe {
                if cfg.gi_mode >= 6 {
                    if cfg.gi_mode == 8 {
                        st.memset_zeros(&mut self.d_shad_stats)?;
                        let mut bs = st.launch_builder(&kernels.fn_v4_sun_sw);
                        bs.arg(&self.d_tlas_nodes)
                            .arg(&self.d_tlas_instances)
                            .arg(&self.d_blas_nodes)
                            .arg(&self.d_blas_tri_isect)
                            .arg(&self.d_blas_tri_shade)
                            .arg(&self.d_env)
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_v4_shad_pred_unc)
                            .arg(&mut self.d_sun_vis)
                            .arg(&mut self.d_shad_stats)
                            .arg(&w_i).arg(&h_i).arg(&frame_idx_i).arg(&use_shad_i).arg(&blind_i).arg(&s1);
                        bs.launch(grid_pix)?;
                    } else if cfg.gi_mode == 7 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
                        st.memset_zeros(&mut self.d_shad_stats)?;
                        let shad_buf = if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 { &self.d_v5_shad_pred_unc } else { &self.d_v3_shad_pred_unc };
                        let mut bs = st.launch_builder(&kernels.fn_v3_sun_sw);
                        bs.arg(&self.d_tlas_nodes)
                            .arg(&self.d_tlas_instances)
                            .arg(&self.d_blas_nodes)
                            .arg(&self.d_blas_tri_isect)
                            .arg(&self.d_blas_tri_shade)
                            .arg(&self.d_env)
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(shad_buf)
                            .arg(&mut self.d_sun_vis)
                            .arg(&mut self.d_shad_stats)
                            .arg(&w_i).arg(&h_i).arg(&frame_idx_i).arg(&use_shad_i).arg(&blind_i).arg(&s1);
                        bs.launch(grid_pix)?;
                    } else {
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

                    if !is_pure_neural {
                        let (sha, shb) = self.d_sun_hist.split_at_mut(1);
                        let (sun_hp, sun_hc) = if cur == 0 { (&shb[0], &mut sha[0]) } else { (&sha[0], &mut shb[0]) };
                        let mut bst = st.launch_builder(&kernels.fn_sun_vis_temporal);
                        bst.arg(&self.d_sun_vis)
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&self.d_g_motion)
                            .arg(sun_hp)
                            .arg(&self.d_g_pos_t[prv])
                            .arg(&self.d_g_norm_r[prv])
                            .arg(&self.d_g_mat_id[prv])
                            .arg(sun_hc)
                            .arg(&mut self.d_sun_filtered)
                            .arg(&w_i).arg(&h_i).arg(&has_prev);
                        bst.launch(grid_pix)?;
                    }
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
                if is_pure_neural {
                    b2.arg(&self.d_sun_vis).arg(&mut self.d_direct_diff).arg(&mut self.d_vol_shaft);
                } else if cfg.gi_mode >= 6 {
                    b2.arg(&self.d_sun_filtered).arg(&mut self.d_direct_diff).arg(&mut self.d_vol_shaft);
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

        // 3. Online Self-Supervised Suffix Training via Fused sm_86 FP16 WMMA Tensor-Core Kernel (modes 0..6)
        let nrc_train_ms = if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
            pre_train_ms
        } else {
            let t2 = Instant::now();
            self.run_online_training(eng, kernels, cam, cfg, seed)?;
            if prof { st.synchronize()?; }
            if prof { t2.elapsed().as_secs_f64() * 1000.0 } else { 0.0 }
        };

        // 4. GI Stage (ZeroInd / Hyb1B / SplitLobe / ReSTIR GI / N-BSRF Adaptive / FullSpec / CV-NBSRF / V3 / V4 / V3.5 / V5)
        let t3 = Instant::now();
        let parity_i = (self.frame_idx & 1) as i32;
        let s_gi = seed ^ ((self.frame_idx as u64).wrapping_mul(0x632BE59BD9B4E019));
        let total_i = total as i32;
        let half_i = self.half_total as i32;

        if cfg.gi_mode >= 4 {
            st.memset_zeros(&mut self.d_adaptive_stats)?;
        }

        unsafe {
            if (12..=16).contains(&cfg.gi_mode) {
                if cfg.gi_mode == 12 || cfg.gi_mode == 14 || cfg.gi_mode == 15 || cfg.gi_mode == 16 {
                    self.run_nf_primary_eval(eng, kernels, cam, cfg, cur)?;
                }
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                if cfg.gi_mode == 15 || cfg.gi_mode == 16 {
                    let probe_stride = if cfg.gi_mode == 16 { 3i32 } else { 4i32 };
                    let jx_p = if cfg.gi_mode == 16 { (self.frame_idx % 3) as i32 } else { (self.frame_idx & 3) as i32 };
                    let jy_p = if cfg.gi_mode == 16 { ((self.frame_idx / 3) % 3) as i32 } else { ((self.frame_idx >> 2) & 3) as i32 };
                    let emit_spec_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
                    let mut bem = st.launch_builder(&kernels.fn_npt_emit_hybrid);
                    bem.arg(&self.d_env)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_probe_diff)
                        .arg(&mut self.d_probe_spec)
                        .arg(&mut self.d_probe_mask)
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_sw_ray_in)
                        .arg(&mut self.d_cv_meta_w_p)
                        .arg(&mut self.d_cv_lhat_pdf)
                        .arg(&mut self.d_cv_pix_kind)
                        .arg(&mut self.d_cv_count)
                        .arg(&mut self.d_adaptive_stats)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&jx_p).arg(&jy_p).arg(&probe_stride).arg(&emit_spec_i).arg(&s_gi);
                    bem.launch(grid_pix)?;
                } else {
                    let jx_p = (self.frame_idx & 3) as i32;
                    let jy_p = ((self.frame_idx >> 2) & 3) as i32;
                    let mut bem = st.launch_builder(&kernels.fn_sparse_probe_emit);
                    bem.arg(&self.d_env)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_probe_diff)
                        .arg(&mut self.d_probe_spec)
                        .arg(&mut self.d_probe_mask)
                        .arg(&mut self.d_sw_ray_in)
                        .arg(&mut self.d_cv_meta_w_p)
                        .arg(&mut self.d_cv_lhat_pdf)
                        .arg(&mut self.d_cv_pix_kind)
                        .arg(&mut self.d_cv_count)
                        .arg(&mut self.d_adaptive_stats)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&jx_p).arg(&jy_p).arg(&s_gi);
                    bem.launch(grid_pix)?;
                }

                let b1_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if b1_n > 0 {
                    let grid_b1 = LaunchConfig {
                        grid_dim: (div_ceil(b1_n, 256), 1, 1),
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
                    bt.launch(grid_b1)?;

                    if cfg.gi_mode == 15 || cfg.gi_mode == 16 {
                        let mut bfin = st.launch_builder(&kernels.fn_npt_finish_hybrid);
                        bfin.arg(&self.d_sw_ray_in)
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
                            .arg(&mut self.d_probe_diff)
                            .arg(&mut self.d_probe_spec)
                            .arg(&mut self.d_probe_mask)
                            .arg(&mut self.d_spec_hit_t)
                            .arg(&max_cv_i).arg(&s_gi);
                        bfin.launch(grid_b1)?;
                    } else {
                        let mut bfin = st.launch_builder(&kernels.fn_sparse_probe_finish);
                        bfin.arg(&self.d_sw_ray_in)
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
                            .arg(&mut self.d_probe_diff)
                            .arg(&mut self.d_probe_spec)
                            .arg(&mut self.d_probe_mask)
                            .arg(&max_cv_i).arg(&s_gi);
                        bfin.launch(grid_b1)?;
                    }
                }
            } else if cfg.gi_mode == 11 {
                st.memset_zeros(&mut self.d_cv_count)?;
                st.memset_zeros(&mut self.d_muller_q_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                let use_nrc_i = if cfg.use_nrc { 1i32 } else { 0i32 };
                let mut bem = st.launch_builder(&kernels.fn_muller_gi_emit_b1);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&mut self.d_sw_ray_in)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
                bem.launch(grid_pix)?;

                let b1_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if b1_n > 0 {
                    let grid_b1 = LaunchConfig {
                        grid_dim: (div_ceil(b1_n, 256), 1, 1),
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
                    bt.launch(grid_b1)?;

                    let mut bfin = st.launch_builder(&kernels.fn_muller_gi_finish_b1);
                    bfin.arg(&self.d_sw_ray_in)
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
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&mut self.d_muller_q_pix_kind)
                        .arg(&mut self.d_muller_q_count)
                        .arg(&max_cv_i).arg(&use_nrc_i).arg(&s_gi);
                    bfin.launch(grid_b1)?;

                    if cfg.use_nrc {
                        let grid_muller_wmma = LaunchConfig {
                            grid_dim: (div_ceil(b1_n, 128), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_muller_eval_wmma);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_muller_q_pix_kind)
                            .arg(&self.d_muller_q_count)
                            .arg(&self.d_muller_params_ema)
                            .arg(&self.d_muller_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_i);
                        bev.launch(grid_muller_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 18 {
                st.memset_zeros(&mut self.d_cv_count)?;
                st.memset_zeros(&mut self.d_v6_hv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let max_hv_i = V6_HARVEST_MAX as i32;
                let sh_order_i: i32 = match cfg.unc_mode {
                    1 | 7 => 0,
                    2 => 1,
                    _ => 2,
                };
                let do_harvest_i: i32 = if cfg.unc_mode != 3 && cfg.unc_mode != 6 && !cfg.blind_zero { 1 } else { 0 };
                let replay_cap_i = V6_REPLAY_CAP as i32;
                let unc_mode_i = cfg.unc_mode as i32;
                let mut bem = st.launch_builder(&kernels.fn_v6_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v5_diff_pred_unc)
                    .arg(&self.d_v6_diff_base)
                    .arg(&self.d_v6_sh_h2)
                    .arg(&self.d_v5_spec_pred_unc)
                    .arg(&self.d_v5_guide_pred)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&mut self.d_sw_ray_in)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i).arg(&sh_order_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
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

                    let mut bsh = st.launch_builder(&kernels.fn_v6_gi_shade_hits);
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
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&mut self.d_v6_hv_prim_geom)
                        .arg(&mut self.d_v6_hv_hit_geom)
                        .arg(&mut self.d_v6_hv_hit_aux)
                        .arg(&mut self.d_v6_hv_l1_wf)
                        .arg(&mut self.d_v6_hv_prim_aux)
                        .arg(&mut self.d_v6_hv_count)
                        .arg(&max_hv_i).arg(&do_harvest_i)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v6_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v6_params_ema)
                            .arg(&self.d_v6_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }

                    if do_harvest_i != 0 {
                        let use_tail_hv_i = if self.v6_adam_step >= 2 { 1i32 } else { 0i32 };
                        let grid_hv = LaunchConfig {
                            grid_dim: (div_ceil(V6_HARVEST_MAX, 128), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bfh = st.launch_builder(&kernels.fn_v6_finalize_harvest);
                        bfh.arg(&self.d_v6_hv_prim_geom)
                            .arg(&self.d_v6_hv_hit_geom)
                            .arg(&self.d_v6_hv_hit_aux)
                            .arg(&self.d_v6_hv_l1_wf)
                            .arg(&self.d_v6_hv_prim_aux)
                            .arg(&self.d_v6_hv_count)
                            .arg(&self.d_v6_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_v6_replay_geom)
                            .arg(&mut self.d_v6_replay_tgt)
                            .arg(&mut self.d_v6_replay_aux)
                            .arg(&mut self.d_v6_replay_cursor)
                            .arg(&max_hv_i).arg(&replay_cap_i).arg(&blind_i).arg(&max_lvls_v3_i).arg(&use_tail_hv_i);
                        bfh.launch(grid_hv)?;
                    }
                }
            } else if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 19 {
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let unc_mode_i = if cfg.gi_mode == 17 || cfg.gi_mode == 19 { 0i32 } else { cfg.unc_mode as i32 };
                let sw_zero_env_i: i32 = 0;
                let mut bem = st.launch_builder(&kernels.fn_v5_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v5_diff_pred_unc)
                    .arg(&self.d_v5_spec_pred_unc)
                    .arg(&self.d_v5_guide_pred)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&mut self.d_sw_ray_in)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi).arg(&gi_mode_i)
                    .arg(&sw_zero_env_i);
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

                    let mut bsh = st.launch_builder(&kernels.fn_v5_gi_shade_hits);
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
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v5_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v5_params_ema)
                            .arg(&self.d_v5_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 8 {
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let unc_mode_i = cfg.unc_mode as i32;
                let mut bem = st.launch_builder(&kernels.fn_v4_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v4_diff_pred_unc)
                    .arg(&self.d_v4_spec_pred_unc)
                    .arg(&self.d_v4_area_shad_unc)
                    .arg(&self.d_v4_dhit_pred)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&mut self.d_sw_ray_in)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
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

                    let mut bsh = st.launch_builder(&kernels.fn_v3_gi_shade_hits);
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
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v4_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v4_params_ema)
                            .arg(&self.d_v4_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 7 || cfg.gi_mode == 9 {
                // N-BSRF 3.0 / 3.5 Hybrid: 48-wide V3 predictions + clean full-res mirrors + bounded CV
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let unc_mode_i = cfg.unc_mode as i32;
                let mut bem = st.launch_builder(&kernels.fn_v3_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v3_diff_pred_unc)
                    .arg(&self.d_v3_spec_pred_unc)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&mut self.d_sw_ray_in)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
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

                    let mut bsh = st.launch_builder(&kernels.fn_v3_gi_shade_hits);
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
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v3_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v3_params_ema)
                            .arg(&self.d_v3_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 6 {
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
                let frame_idx_i = self.frame_idx as i32;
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
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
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
        let mut nrc_eval_ms = if prof { pre_eval_ms + t3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 5. Dual Diffuse + Roughness-Adaptive Specular SVGF + Post-SVGF Diffuse Eval + Composite
        let (svgf_ms, extra_nrc_ms) = self.run_svgf_and_composite(
            eng,
            kernels,
            cam,
            cfg,
            cur,
            prv,
            has_prev,
            seed,
            ext_rgba8_dev_ptr,
        )?;
        nrc_eval_ms += extra_nrc_ms;
        if prof { st.synchronize()?; }
        self.last_gpu_end = Some(Instant::now());

        let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
        self.prev_cam = Some(*cam);
        self.prev_jitter = (jx, jy);
        self.frame_idx += 1;

        let (glossy_rays_skipped, glossy_rays_traced, diffuse_rays_skipped, diffuse_rays_traced) =
            if cfg.gi_mode >= 4 {
                let st_v = st.clone_dtoh(&self.d_adaptive_stats)?;
                (st_v[0], st_v[1], st_v[2], st_v[3])
            } else {
                (0, 0, 0, 0)
            };
        let (shad_rays_skipped, shad_rays_traced) = if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
            let ss = st.clone_dtoh(&self.d_shad_stats)?;
            (ss[0], ss[1])
        } else {
            (0, 0)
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
            gpu_only_ms: self.last_gpu_end.map(|t| (t.duration_since(t_total_start)).as_secs_f64() * 1000.0).unwrap_or(total_ms),
            solver_ms: self.last_solver_ms,
            taa_ms: self.last_taa_ms,
            nedo_did_train: self.last_nedo_did_train,
            glossy_rays_skipped,
            glossy_rays_traced,
            diffuse_rays_skipped,
            diffuse_rays_traced,
            shad_rays_skipped,
            shad_rays_traced,
            nvc_rs_traced: 0,
            nvc_rs_active: 0,
            nvc_sh_traced: 0,
            nvc_sh_active: 0,
        })
    }

    /// Shared Stage 5 (Checkerboard Recon + Dual SVGF + Smooth Diffuse Neural Eval + Composite) used by both SW TLAS and Unified Vulkan HW RT!
    fn run_svgf_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        cur: usize,
        prv: usize,
        has_prev: i32,
        seed: u64,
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
        let is_split_direct = cfg.gi_mode == 6 || cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 11 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19;
        let null_ptr: u64 = 0;
        let prof = cfg.profile_stages;
        let pcam = self.prev_cam.unwrap_or(*cam);
        let (_, _, _, pfu, pru, puu, pinv_w, pinv_h) = cam_basis(&pcam, w, h);
        let (pjx, pjy) = self.prev_jitter;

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
        if cfg.gi_mode == 19 {
            self.run_kpcn_wmma_and_composite(
                eng,
                kernels,
                cam,
                cfg,
                cur,
                prv,
                has_prev,
                ext_rgba8_dev_ptr,
            )?;
            if prof { st.synchronize()?; }
            let recon_ms = if prof { t4.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            return Ok((recon_ms, 0.0));
        }
        if cfg.gi_mode == 17 || cfg.gi_mode == 18 {
            self.run_kpn_reblur_and_composite(
                eng,
                kernels,
                cam,
                cfg,
                cur,
                prv,
                has_prev,
                seed,
                ext_rgba8_dev_ptr,
            )?;
            if prof { st.synchronize()?; }
            let recon_ms = if prof { t4.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            return Ok((recon_ms, 0.0));
        }
        if (12..=16).contains(&cfg.gi_mode) {
            self.run_pure_neural_recon_and_composite(
                eng,
                kernels,
                cam,
                cfg,
                cur,
                prv,
                has_prev,
                ext_rgba8_dev_ptr,
            )?;
            if prof { st.synchronize()?; }
            let recon_ms = if prof { t4.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            return Ok((recon_ms, 0.0));
        }
        let mut extra_nrc_ms = 0.0f64;
        let eval_diff_after_svgf =
            cfg.use_nrc && cfg.use_svgf && cfg.gi_mode != 1 && cfg.gi_mode != 3 && cfg.gi_mode != 6 && cfg.gi_mode != 7 && cfg.gi_mode != 8 && cfg.gi_mode != 9 && cfg.gi_mode != 10 && cfg.gi_mode != 11;
        let need_cb_recon = cfg.dual_lobe && (cfg.gi_mode == 2 || cfg.gi_mode == 4 || cfg.gi_mode == 5 || cfg.gi_mode == 6);
        let use_v4_svgf = cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10;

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
                } else if !use_v4_svgf {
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
                    .arg(if use_v4_svgf { &self.d_spec_raw } else { &self.d_spec_filled })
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
                if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 11 {
                    bt.arg(&self.d_spec_hit_t);
                } else {
                    bt.arg(&null_ptr);
                }
                bt.arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                    .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                    .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                    .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                    .arg(&pinv_w).arg(&pinv_h)
                    .arg(&pjx).arg(&pjy);
                bt.launch(grid_pix)?;

                if use_v4_svgf {
                    let s1 = 1i32;
                    let s2 = 3i32;
                    let s4 = 7i32;
                    let (d_unc_buf, s_unc_buf) = if cfg.gi_mode == 10 {
                        (&self.d_v5_diff_pred_unc, &self.d_v5_spec_pred_unc)
                    } else if cfg.gi_mode == 9 {
                        (&self.d_v3_diff_pred_unc, &self.d_v3_spec_pred_unc)
                    } else {
                        (&self.d_v4_diff_pred_unc, &self.d_v4_spec_pred_unc)
                    };
                    let mut bfr1 = st.launch_builder(&kernels.fn_v4_fused_recon);
                    bfr1.arg(&self.d_diff_hist_ir[cur])
                        .arg(&self.d_diff_mom[cur])
                        .arg(&self.d_diff_hlen[cur])
                        .arg(&self.d_spec_hist_ir[cur])
                        .arg(&self.d_spec_mom[cur])
                        .arg(&self.d_spec_hlen[cur])
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(d_unc_buf)
                        .arg(s_unc_buf)
                        .arg(&mut self.d_pong)
                        .arg(&mut self.d_sping)
                        .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&s1);
                    bfr1.launch(grid_pix)?;

                    let mut bfr2 = st.launch_builder(&kernels.fn_v4_fused_recon);
                    bfr2.arg(&self.d_pong)
                        .arg(&self.d_diff_mom[cur])
                        .arg(&self.d_diff_hlen[cur])
                        .arg(&self.d_sping)
                        .arg(&self.d_spec_mom[cur])
                        .arg(&self.d_spec_hlen[cur])
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(d_unc_buf)
                        .arg(s_unc_buf)
                        .arg(&mut self.d_ping)
                        .arg(&mut self.d_spong)
                        .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&s2);
                    bfr2.launch(grid_pix)?;

                    let mut bfr3 = st.launch_builder(&kernels.fn_v4_fused_recon);
                    bfr3.arg(&self.d_ping)
                        .arg(&self.d_diff_mom[cur])
                        .arg(&self.d_diff_hlen[cur])
                        .arg(&self.d_spong)
                        .arg(&self.d_spec_mom[cur])
                        .arg(&self.d_spec_hlen[cur])
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(d_unc_buf)
                        .arg(s_unc_buf)
                        .arg(&mut self.d_pong)
                        .arg(&mut self.d_sping)
                        .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&s4);
                    bfr3.launch(grid_pix)?;
                } else {
                    let mut bv = st.launch_builder(&kernels.fn_dual_variance);
                    bv.arg(&self.d_diff_hist_ir[cur])
                        .arg(&self.d_diff_mom[cur])
                        .arg(&self.d_diff_hlen[cur])
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&mut self.d_ping)
                        .arg(&w_i).arg(&h_i);
                    bv.launch(grid_pix)?;

                    let diff_steps: &[(usize, i32)] = if cfg.gi_mode == 6 || cfg.gi_mode == 7 {
                        &[(0, 1i32), (1, 2i32), (2, 4i32), (3, 8i32)]
                    } else {
                        &[(0, 1i32), (1, 2i32), (2, 4i32)]
                    };
                    for &(pass, step) in diff_steps {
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
                    if cfg.gi_mode == 6 || cfg.gi_mode == 7 {
                        st.memcpy_dtod(&self.d_ping, &mut self.d_pong)?;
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

                if is_split_direct {
                    let (dha, dhb) = self.d_direct_hist.split_at_mut(1);
                    let (dma, dmb) = self.d_direct_mom.split_at_mut(1);
                    let (dla, dlb) = self.d_direct_hlen.split_at_mut(1);
                    let (dir_hp, dir_hc) = if cur == 0 { (&dhb[0], &mut dha[0]) } else { (&dha[0], &mut dhb[0]) };
                    let (dir_mp, dir_mc) = if cur == 0 { (&dmb[0], &mut dma[0]) } else { (&dma[0], &mut dmb[0]) };
                    let (dir_lp, dir_lc) = if cur == 0 { (&dlb[0], &mut dla[0]) } else { (&dla[0], &mut dlb[0]) };

                    let mut bdt = st.launch_builder(&kernels.fn_direct_temporal);
                    bdt.arg(&self.d_direct_diff)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&self.d_g_motion)
                        .arg(dir_hp).arg(dir_mp).arg(dir_lp)
                        .arg(&self.d_g_pos_t[prv])
                        .arg(&self.d_g_norm_r[prv])
                        .arg(&self.d_g_mat_id[prv])
                        .arg(dir_hc).arg(dir_mc).arg(dir_lc)
                        .arg(&w_i).arg(&h_i).arg(&has_prev);
                    bdt.launch(grid_pix)?;

                    // Variance + PCSS blocker-penumbra filter on temporally accumulated direct lighting/shadows
                    let step2 = 2i32;
                    if use_v4_svgf {
                        let s1 = 1i32;
                        let s3 = 3i32;
                        let mut bdr1 = st.launch_builder(&kernels.fn_v4_direct_recon);
                        bdr1.arg(&self.d_direct_hist[cur])
                            .arg(&self.d_direct_mom[cur])
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&mut self.d_direct_pong)
                            .arg(&w_i).arg(&h_i).arg(&s1);
                        bdr1.launch(grid_pix)?;
                        let mut bdr2 = st.launch_builder(&kernels.fn_v4_direct_recon);
                        bdr2.arg(&self.d_direct_pong)
                            .arg(&self.d_direct_mom[cur])
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&mut self.d_direct_ping)
                            .arg(&w_i).arg(&h_i).arg(&s3);
                        bdr2.launch(grid_pix)?;
                    } else {
                        let step1 = 1i32;
                        let step4 = 4i32;
                        let mut bd1 = st.launch_builder(&kernels.fn_direct_shadow_atrous);
                        bd1.arg(&self.d_direct_hist[cur])
                            .arg(&self.d_direct_mom[cur])
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&mut self.d_direct_ping)
                            .arg(&w_i).arg(&h_i).arg(&step1);
                        bd1.launch(grid_pix)?;
                        let mut bd2 = st.launch_builder(&kernels.fn_direct_shadow_atrous);
                        bd2.arg(&self.d_direct_ping)
                            .arg(&self.d_direct_mom[cur])
                            .arg(&self.d_g_pos_t[cur])
                            .arg(&self.d_g_norm_r[cur])
                            .arg(&self.d_g_mat_id[cur])
                            .arg(&mut self.d_direct_pong)
                            .arg(&w_i).arg(&h_i).arg(&step2);
                        bd2.launch(grid_pix)?;
                        if cfg.gi_mode == 6 || cfg.gi_mode == 7 {
                            let mut bd3 = st.launch_builder(&kernels.fn_direct_shadow_atrous);
                            bd3.arg(&self.d_direct_pong)
                                .arg(&self.d_direct_mom[cur])
                                .arg(&self.d_g_pos_t[cur])
                                .arg(&self.d_g_norm_r[cur])
                                .arg(&self.d_g_mat_id[cur])
                                .arg(&mut self.d_direct_ping)
                                .arg(&w_i).arg(&h_i).arg(&step4);
                            bd3.launch(grid_pix)?;
                        }
                    }

                    let mut bv_vol = st.launch_builder(&kernels.fn_vol_smooth);
                    bv_vol.arg(&self.d_vol_shaft)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&mut self.d_vol_smooth)
                        .arg(&w_i).arg(&h_i).arg(&step2);
                    bv_vol.launch(grid_pix)?;
                }

                let use_v5_ao = cfg.gi_mode == 10 && cfg.use_shadow_head;
                let use_v4_ao = cfg.gi_mode == 8 && cfg.use_shadow_head;
                let use_v3_ao = (cfg.gi_mode == 7 || cfg.gi_mode == 9) && cfg.use_shadow_head;
                if is_split_direct {
                    let direct_final = &self.d_direct_ping;
                    let mut bcomp = st.launch_builder(&kernels.fn_dual_composite);
                    bcomp.arg(&self.d_pong)
                        .arg(&self.d_sping)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&self.d_g_emit)
                        .arg(&self.d_env)
                        .arg(&mut self.d_taa_raw)
                        .arg(&null_ptr)
                        .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&cfg.exposure)
                        .arg(direct_final).arg(&self.d_vol_smooth);
                    if use_v5_ao {
                        bcomp.arg(&self.d_v5_shad_pred_unc);
                    } else if use_v4_ao {
                        bcomp.arg(&self.d_v4_shad_pred_unc);
                    } else if use_v3_ao {
                        bcomp.arg(&self.d_v3_shad_pred_unc);
                    } else {
                        bcomp.arg(&null_ptr);
                    }
                    bcomp.launch(grid_pix)?;

                    let (ta, tb) = self.d_taa_hist.split_at_mut(1);
                    let (taa_hp, taa_hc) = if cur == 0 { (&tb[0], &mut ta[0]) } else { (&ta[0], &mut tb[0]) };
                    let mut btaa = st.launch_builder(&kernels.fn_taa_resolve);
                    btaa.arg(&self.d_taa_raw)
                        .arg(taa_hp)
                        .arg(&self.d_g_motion)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(taa_hc)
                        .arg(&mut self.d_out_rgb)
                        .arg(&ext_rgba8_dev_ptr)
                        .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&cfg.exposure);
                    if cfg.gi_mode == 10 {
                        btaa.arg(&self.d_g_norm_r[cur]).arg(&self.d_g_spec_alb);
                    } else {
                        btaa.arg(&null_ptr).arg(&null_ptr);
                    }
                    btaa.launch(grid_pix)?;
                } else {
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
                        .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&cfg.exposure)
                        .arg(&null_ptr).arg(&null_ptr).arg(&null_ptr);
                    bcomp.launch(grid_pix)?;
                }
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
                if is_split_direct {
                    bcomp.arg(&self.d_direct_diff).arg(&self.d_vol_shaft);
                } else {
                    bcomp.arg(&null_ptr).arg(&null_ptr);
                }
                if cfg.gi_mode == 10 && cfg.use_shadow_head {
                    bcomp.arg(&self.d_v5_shad_pred_unc);
                } else if cfg.gi_mode == 8 && cfg.use_shadow_head {
                    bcomp.arg(&self.d_v4_shad_pred_unc);
                } else if (cfg.gi_mode == 7 || cfg.gi_mode == 9) && cfg.use_shadow_head {
                    bcomp.arg(&self.d_v3_shad_pred_unc);
                } else {
                    bcomp.arg(&null_ptr);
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
        let is_pure_neural = (12..=16).contains(&cfg.gi_mode);
        let use_restir_i = if cfg.use_restir && !is_pure_neural { cfg.restir_mode as i32 } else { 0i32 };
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let separate_sun_i = if cfg.gi_mode >= 6 { 1i32 } else { 0i32 };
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
        if (cfg.fast_opts & 4) == 0 {
            st.synchronize()?;
        }
        Ok(())
    }

    /// Stage 2S-A (HW RT): Emit dedicated jittered sun soft-shadow rays (`mode = 1` ClosestHit gives blocker distance!).
    pub fn hwrt_sun_shadow_emit(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cfg: AaaGiConfig,
        seed: u64,
        shared_ray_in_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let frame_idx_i = self.frame_idx as i32;
        let use_shad_i = if cfg.use_shadow_head { 1i32 } else { 0i32 };
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let s1 = seed ^ ((self.frame_idx as u64).wrapping_mul(0x9E3779B97F4A7C15));
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            if cfg.gi_mode == 8 {
                st.memset_zeros(&mut self.d_shad_stats)?;
                let mut b = st.launch_builder(&kernels.fn_v4_sun_emit);
                b.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_v4_shad_pred_unc)
                    .arg(&mut self.d_sun_vis)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_shad_stats)
                    .arg(&w_i).arg(&h_i).arg(&frame_idx_i).arg(&use_shad_i).arg(&blind_i).arg(&s1);
                b.launch(grid_pix)?;
            } else if cfg.gi_mode == 7 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
                st.memset_zeros(&mut self.d_shad_stats)?;
                let shad_buf = if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 { &self.d_v5_shad_pred_unc } else { &self.d_v3_shad_pred_unc };
                let mut b = st.launch_builder(&kernels.fn_v3_sun_emit);
                b.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(shad_buf)
                    .arg(&mut self.d_sun_vis)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_shad_stats)
                    .arg(&w_i).arg(&h_i).arg(&frame_idx_i).arg(&use_shad_i).arg(&blind_i).arg(&s1);
                b.launch(grid_pix)?;
            } else {
                let mut b = st.launch_builder(&kernels.fn_sun_shadow_emit);
                b.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&mut self.d_sun_vis)
                    .arg(&shared_ray_in_ptr)
                    .arg(&w_i).arg(&h_i).arg(&s1);
                b.launch(grid_pix)?;
            }
        }
        if (cfg.fast_opts & 4) == 0 {
            st.synchronize()?;
        }
        Ok(())
    }

    /// Stage 2S-B (HW RT): Consume sun blocker hits from `shared_hit_out_ptr` -> `d_sun_vis`.
    pub fn hwrt_sun_shadow_finish(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
        fast_opts: u32,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let cur = self.frame_idx & 1;
        let prv = 1 - cur;
        let has_prev = if self.prev_cam.is_some() { 1i32 } else { 0i32 };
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

            let (sha, shb) = self.d_sun_hist.split_at_mut(1);
            let (sun_hp, sun_hc) = if cur == 0 { (&shb[0], &mut sha[0]) } else { (&sha[0], &mut shb[0]) };
            let mut bst = st.launch_builder(&kernels.fn_sun_vis_temporal);
            bst.arg(&self.d_sun_vis)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_mat_id[cur])
                .arg(&self.d_g_motion)
                .arg(sun_hp)
                .arg(&self.d_g_pos_t[prv])
                .arg(&self.d_g_norm_r[prv])
                .arg(&self.d_g_mat_id[prv])
                .arg(sun_hc)
                .arg(&mut self.d_sun_filtered)
                .arg(&w_i).arg(&h_i).arg(&has_prev);
            bst.launch(grid_pix)?;
        }
        if (fast_opts & 4) == 0 {
            st.synchronize()?;
        }
        Ok(())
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
        has_godrays: bool,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let cur = self.frame_idx & 1;
        let prv = 1 - cur;
        let has_prev = if self.prev_cam.is_some() { 1i32 } else { 0i32 };
        let nem_i = self.num_emissives as i32;
        let use_restir_i = if cfg.use_restir && !(12..=16).contains(&cfg.gi_mode) { cfg.restir_mode as i32 } else { 0i32 };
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

            let gi_mode_i = cfg.gi_mode as i32;
            let has_godrays_i = if has_godrays { 1i32 } else { 0i32 };
            let use_fast_sp = (cfg.fast_opts & 4) != 0;
            let nvc_mode_i = cfg.nvc_mode as i32;
            let nvc_p_uni_f = cfg.nvc_p_uni;
            if cfg.nvc_mode != 0 {
                st.memset_zeros(&mut self.d_nvc_counts)?;
            }
            let mut be = st.launch_builder(if cfg.nvc_mode != 0 {
                &kernels.fn_hwrt_restir_spatial_emit_nvc
            } else if use_fast_sp {
                &kernels.fn_hwrt_restir_spatial_emit_fast
            } else {
                &kernels.fn_hwrt_restir_spatial_emit
            });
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
                .arg(&shared_ray_in_ptr);
            if cfg.nvc_mode != 0 {
                be.arg(&self.d_nvc_params)
                    .arg(&self.d_nvc_ema)
                    .arg(&self.d_world_box)
                    .arg(&mut self.d_nvc_rs_meta)
                    .arg(&mut self.d_nvc_counts)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&use_restir_i).arg(&s2).arg(&gi_mode_i)
                    .arg(&has_godrays_i).arg(&nvc_mode_i).arg(&nvc_p_uni_f);
            } else {
                be.arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&use_restir_i).arg(&s2).arg(&gi_mode_i);
                if use_fast_sp {
                    be.arg(&has_godrays_i);
                }
            }
            be.launch(grid_pix)?;
        }
        if cfg.nvc_mode != 0 {
            let cnts = st.clone_dtoh(&self.d_nvc_counts)?;
            self.last_nvc_rs_traced = cnts[0].max(0) as u32;
            self.last_nvc_rs_active = cnts[1].max(0) as u32;
        } else {
            self.last_nvc_rs_traced = 0;
            self.last_nvc_rs_active = 0;
            if (cfg.fast_opts & 4) == 0 {
                st.synchronize()?;
            }
        }
        self.last_nvc_sh_traced = 0;
        self.last_nvc_sh_active = 0;
        Ok(())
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

        let prof_sub = std::env::var_os("NLO_PROF_SUB").is_some();
        let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let ev_sp_s = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
        unsafe {
            let nvc_mode_i = cfg.nvc_mode as i32;
            let frame_hash_u = ((self.frame_idx as u32).wrapping_mul(0x9E3779B9)) ^ (seed as u32);
            let mut bf = st.launch_builder(if cfg.nvc_mode != 0 {
                &kernels.fn_hwrt_restir_spatial_finish_nvc
            } else {
                &kernels.fn_hwrt_restir_spatial_finish
            });
            bf.arg(&shared_hit_out_ptr);
            if cfg.nvc_mode != 0 {
                bf.arg(&self.d_nvc_rs_meta)
                    .arg(&mut self.d_nvc_train_rec)
                    .arg(&mut self.d_nvc_counts);
            }
            bf.arg(&self.d_emissives).arg(&nem_i)
                .arg(&self.d_env)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&mut self.d_res_a[cur])
                .arg(&mut self.d_res_b[cur])
                .arg(&mut self.d_diff_raw)
                .arg(&mut self.d_spec_raw);
            if (12..=16).contains(&cfg.gi_mode) {
                bf.arg(&self.d_sun_vis).arg(&mut self.d_direct_diff).arg(&mut self.d_vol_shaft);
            } else if cfg.gi_mode >= 6 {
                bf.arg(&self.d_sun_filtered).arg(&mut self.d_direct_diff).arg(&mut self.d_vol_shaft);
            } else {
                bf.arg(&null_ptr).arg(&null_ptr).arg(&null_ptr);
            }
            bf.arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&gi_mode_i);
            if cfg.nvc_mode != 0 {
                bf.arg(&nvc_mode_i).arg(&frame_hash_u);
            }
            bf.launch(grid_pix)?;
        }
        if let Some(es) = ev_sp_s {
            let ee = st.record_event(timing_flag)?;
            eprintln!("SUB_FIN_RESTIR={:.3}", es.elapsed_ms(&ee)?);
        }

        let train_ms = if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
            0.0 // Online V3/V4/V3.5/V5 training & primary triple-head eval run cleanly before Sun Shadow in Stage 1B!
        } else {
            let t_tr = Instant::now();
            self.run_online_training(eng, kernels, cam, cfg, seed)?;
            if cfg.profile_stages { st.synchronize()?; }
            if cfg.profile_stages { t_tr.elapsed().as_secs_f64() * 1000.0 } else { 0.0 }
        };

        if cfg.gi_mode >= 4 {
            st.memset_zeros(&mut self.d_adaptive_stats)?;
        }

        let mut dispatch_rays = 0u32;
        unsafe {
            if (12..=16).contains(&cfg.gi_mode) {
                if cfg.gi_mode == 12 || cfg.gi_mode == 14 || cfg.gi_mode == 15 || cfg.gi_mode == 16 {
                    self.run_nf_primary_eval(eng, kernels, cam, cfg, cur)?;
                }
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                if cfg.gi_mode == 15 || cfg.gi_mode == 16 {
                    let probe_stride = if cfg.gi_mode == 16 { 3i32 } else { 4i32 };
                    let jx_p = if cfg.gi_mode == 16 { (self.frame_idx % 3) as i32 } else { (self.frame_idx & 3) as i32 };
                    let jy_p = if cfg.gi_mode == 16 { ((self.frame_idx / 3) % 3) as i32 } else { ((self.frame_idx >> 2) & 3) as i32 };
                    let emit_spec_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
                    let mut bem = st.launch_builder(&kernels.fn_npt_emit_hybrid);
                    bem.arg(&self.d_env)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_probe_diff)
                        .arg(&mut self.d_probe_spec)
                        .arg(&mut self.d_probe_mask)
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&shared_ray_in_ptr)
                        .arg(&mut self.d_cv_meta_w_p)
                        .arg(&mut self.d_cv_lhat_pdf)
                        .arg(&mut self.d_cv_pix_kind)
                        .arg(&mut self.d_cv_count)
                        .arg(&mut self.d_adaptive_stats)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&jx_p).arg(&jy_p).arg(&probe_stride).arg(&emit_spec_i).arg(&s_gi);
                    bem.launch(grid_pix)?;
                } else {
                    let jx_p = (self.frame_idx & 3) as i32;
                    let jy_p = ((self.frame_idx >> 2) & 3) as i32;
                    let mut bem = st.launch_builder(&kernels.fn_sparse_probe_emit);
                    bem.arg(&self.d_env)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_probe_diff)
                        .arg(&mut self.d_probe_spec)
                        .arg(&mut self.d_probe_mask)
                        .arg(&shared_ray_in_ptr)
                        .arg(&mut self.d_cv_meta_w_p)
                        .arg(&mut self.d_cv_lhat_pdf)
                        .arg(&mut self.d_cv_pix_kind)
                        .arg(&mut self.d_cv_count)
                        .arg(&mut self.d_adaptive_stats)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&jx_p).arg(&jy_p).arg(&s_gi);
                    bem.launch(grid_pix)?;
                }
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
            } else if cfg.gi_mode == 11 {
                st.memset_zeros(&mut self.d_cv_count)?;
                st.memset_zeros(&mut self.d_muller_q_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                let mut bem = st.launch_builder(&kernels.fn_muller_gi_emit_b1);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
                bem.launch(grid_pix)?;
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
            } else if cfg.gi_mode == 18 {
                st.memset_zeros(&mut self.d_cv_count)?;
                st.memset_zeros(&mut self.d_v6_hv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                let sh_order_i: i32 = match cfg.unc_mode {
                    1 | 7 => 0,
                    2 => 1,
                    _ => 2,
                };
                let mut bem = st.launch_builder(&kernels.fn_v6_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v5_diff_pred_unc)
                    .arg(&self.d_v6_diff_base)
                    .arg(&self.d_v6_sh_h2)
                    .arg(&self.d_v5_spec_pred_unc)
                    .arg(&self.d_v5_guide_pred)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i).arg(&sh_order_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
                bem.launch(grid_pix)?;
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
            } else if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 19 {
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                let v5_unc_i = if cfg.gi_mode == 17 || cfg.gi_mode == 19 { 0i32 } else { unc_mode_i };
                self.cur_cam_pos = cam.pos;
                let use_envbrdf_i: i32 = if cfg.gi_mode == 19 && (cfg.unc_mode == 7 || cfg.unc_mode == 8) { 1 } else { 0 };
                let mut bem = st.launch_builder(&kernels.fn_v5_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v5_diff_pred_unc)
                    .arg(&self.d_v5_spec_pred_unc)
                    .arg(&self.d_v5_guide_pred)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&v5_unc_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi).arg(&gi_mode_i)
                    .arg(&use_envbrdf_i);
                let ev_em_s = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
                bem.launch(grid_pix)?;
                let ev_em_e = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
                if let (Some(es), Some(ee)) = (ev_em_s, ev_em_e) {
                    eprintln!("SUB_EMIT_B1={:.3} dispatch_b1={}", es.elapsed_ms(&ee)?, dispatch_rays);
                }
            } else if cfg.gi_mode == 8 {
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                let mut bem = st.launch_builder(&kernels.fn_v4_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v4_diff_pred_unc)
                    .arg(&self.d_v4_spec_pred_unc)
                    .arg(&self.d_v4_area_shad_unc)
                    .arg(&self.d_v4_dhit_pred)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
                bem.launch(grid_pix)?;
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
            } else if cfg.gi_mode == 7 || cfg.gi_mode == 9 {
                st.memset_zeros(&mut self.d_cv_count)?;
                let max_cv_i = self.max_cv_rays as i32;
                let frame_idx_i = self.frame_idx as i32;
                let mut bem = st.launch_builder(&kernels.fn_v3_gi_emit_rays);
                bem.arg(&self.d_env)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_v3_diff_pred_unc)
                    .arg(&self.d_v3_spec_pred_unc)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&mut self.d_spec_hit_t)
                    .arg(&shared_ray_in_ptr)
                    .arg(&mut self.d_cv_meta_w_p)
                    .arg(&mut self.d_cv_lhat_pdf)
                    .arg(&mut self.d_cv_pix_kind)
                    .arg(&mut self.d_cv_count)
                    .arg(&mut self.d_adaptive_stats)
                    .arg(&cfg.tau_unc).arg(&unc_mode_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
                bem.launch(grid_pix)?;
                dispatch_rays = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as u32;
            } else if cfg.gi_mode == 6 {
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
                let frame_idx_i = self.frame_idx as i32;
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
                    .arg(&w_i).arg(&h_i).arg(&max_cv_i).arg(&frame_idx_i).arg(&s_gi);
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

    /// exp_041b: Update `g_ggx_alpha_min` in `tlas_trace.cu` (cached so steady-state frames launch 0 kernels).
    pub fn set_ggx_alpha_min(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        val: f32,
    ) -> Result<(), DriverError> {
        let clamped = val.clamp(1e-5, 0.25);
        if (self.cur_ggx_alpha_min - clamped).abs() <= 1e-7 {
            return Ok(());
        }
        let cfg1 = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = eng.stream.launch_builder(&kernels.fn_set_ggx_alpha_min);
            b.arg(&clamped);
            b.launch(cfg1)?;
        }
        self.cur_ggx_alpha_min = clamped;
        Ok(())
    }

    /// exp_041: Emit primary mirror PSR rays (`rough < 0.08 && spec_frac > 0.25`) into `shared_ray_in`.
    pub fn hwrt_psr_emit(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        shared_ray_in_ptr: u64,
    ) -> Result<u32, DriverError> {
        let st = &eng.stream;
        let total = self.width * self.height;
        let total_i = total as i32;
        let cur = self.frame_idx & 1;
        st.memset_zeros(&mut self.d_mb3_counts)?;
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_psr_emit);
            b.arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_spec_alb)
                .arg(&shared_ray_in_ptr)
                .arg(&mut self.d_mb3_b_cv_flags[0])
                .arg(&mut self.d_mb3_b_w_pdf[0])
                .arg(&mut self.d_mb3_counts)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&total_i);
            b.launch(grid_pix)?;
        }
        let cnts = st.clone_dtoh(&self.d_mb3_counts)?;
        Ok(cnts[0].clamp(0, total_i) as u32)
    }

    /// exp_041: Shade PSR reflection hit (`bounce_id = 1` or `2`), replacing primary G-buffer slot on room hit.
    pub fn hwrt_psr_shade(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        bounce_id: i32,
        n_in: u32,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
    ) -> Result<u32, DriverError> {
        if n_in == 0 { return Ok(0); }
        let st = &eng.stream;
        let total = self.width * self.height;
        let max_i = total as i32;
        let n_i = n_in as i32;
        let ntex_i = self.num_textures as i32;
        let cur = self.frame_idx & 1;
        let grid = LaunchConfig {
            grid_dim: (div_ceil(n_in as usize, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (flags_a, flags_b) = self.d_mb3_b_cv_flags.split_at_mut(1);
        let (thru_a, thru_b) = self.d_mb3_b_w_pdf.split_at_mut(1);
        let (pix_in, pix_out) = if bounce_id == 1 { (&flags_a[0], &mut flags_b[0]) } else { (&flags_b[0], &mut flags_a[0]) };
        let (th_in, th_out) = if bounce_id == 1 { (&thru_a[0], &mut thru_b[0]) } else { (&thru_b[0], &mut thru_a[0]) };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_psr_shade);
            b.arg(&shared_ray_in_ptr)
                .arg(&shared_hit_out_ptr)
                .arg(pix_in)
                .arg(th_in)
                .arg(&n_i)
                .arg(&bounce_id)
                .arg(&self.d_tlas_instances)
                .arg(&self.d_blas_tri_isect)
                .arg(&self.d_blas_tri_shade)
                .arg(&self.d_mats)
                .arg(&self.d_atlas_ar)
                .arg(&self.d_atlas_nm)
                .arg(&ntex_i)
                .arg(&self.d_env)
                .arg(&mut self.d_g_pos_t[cur])
                .arg(&mut self.d_g_norm_r[cur])
                .arg(&mut self.d_g_diff_alb)
                .arg(&mut self.d_g_spec_alb)
                .arg(&mut self.d_g_emit)
                .arg(&mut self.d_g_mat_id[cur])
                .arg(&mut self.d_mb3_b_ray)
                .arg(pix_out)
                .arg(th_out)
                .arg(&mut self.d_mb3_counts)
                .arg(&max_i);
            b.launch(grid)?;
        }
        if bounce_id == 1 {
            let cnts = st.clone_dtoh(&self.d_mb3_counts)?;
            Ok(cnts[1].clamp(0, max_i) as u32)
        } else {
            st.synchronize()?;
            Ok(0)
        }
    }

    /// exp_036: Pure-HWRT Wavefront MB3 bounce-1 shading + bounce-2 & shadow ray emission (zero SW-BVH).
    pub fn hwrt_mb3_shade_b1(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cfg: AaaGiConfig,
        seed: u64,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
    ) -> Result<(u32, u32, u32), DriverError> {
        let st = &eng.stream;
        let max_cv_i = self.max_cv_rays as i32;
        let max_b_i = (self.width * self.height) as i32;
        let max_sh_i = (self.width * self.height * 3) as i32;
        let ntex_i = self.num_textures as i32;
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let s_gi = seed ^ ((self.frame_idx as u64).wrapping_mul(0x632BE59BD9B4E019));
        let cur_g = self.frame_idx & 1;
        let use_envbrdf_i: i32 = if cfg.gi_mode == 19 && (cfg.unc_mode == 7 || cfg.unc_mode == 8) { 1 } else { 0 };
        let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
        st.memset_zeros(&mut self.d_mb3_counts)?;
        if cv_n == 0 {
            return Ok((0, 0, 0));
        }
        let grid_cv = LaunchConfig {
            grid_dim: (div_ceil(cv_n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut b1 = st.launch_builder(&kernels.fn_v5_mb3_shade_b1);
            b1.arg(&shared_ray_in_ptr)
                .arg(&shared_hit_out_ptr)
                .arg(&self.d_cv_meta_w_p)
                .arg(&self.d_cv_lhat_pdf)
                .arg(&self.d_cv_pix_kind)
                .arg(&self.d_cv_count)
                .arg(&self.d_tlas_instances)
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
                .arg(&mut self.d_spec_hit_t)
                .arg(&mut self.d_q_cv_geom)
                .arg(&mut self.d_q_cv_thru)
                .arg(&mut self.d_mb3_l_known)
                .arg(&mut self.d_mb3_b_ray)
                .arg(&mut self.d_mb3_b_w_pdf[0])
                .arg(&mut self.d_mb3_b_cv_flags[0])
                .arg(&mut self.d_mb3_sh_ray)
                .arg(&mut self.d_mb3_sh_rgb_cv)
                .arg(&mut self.d_mb3_counts)
                .arg(&max_cv_i).arg(&max_b_i).arg(&max_sh_i).arg(&s_gi)
                .arg(&self.d_g_pos_t[cur_g]).arg(&self.d_g_norm_r[cur_g])
                .arg(&self.cur_cam_pos[0]).arg(&self.cur_cam_pos[1]).arg(&self.cur_cam_pos[2])
                .arg(&use_envbrdf_i);
            b1.launch(grid_cv)?;
        }
        let cnts = st.clone_dtoh(&self.d_mb3_counts)?;
        Ok((cv_n as u32, cnts[0].clamp(0, max_b_i) as u32, cnts[2].clamp(0, max_sh_i) as u32))
    }

    pub fn hwrt_mb3_copy_b_rays(&self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, shared_ray_in_ptr: u64, n_b: u32) -> Result<(), DriverError> {
        if n_b == 0 { return Ok(()); }
        let n_i = n_b as i32;
        let grid = LaunchConfig { grid_dim: (div_ceil(n_b as usize, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let mut bc = eng.stream.launch_builder(&kernels.fn_copy_ray_pair);
            bc.arg(&self.d_mb3_b_ray).arg(&shared_ray_in_ptr).arg(&n_i);
            bc.launch(grid)?;
        }
        Ok(())
    }

    pub fn hwrt_mb3_copy_sh_rays(&self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, shared_ray_in_ptr: u64, n_sh: u32) -> Result<(), DriverError> {
        if n_sh == 0 { return Ok(()); }
        let n_i = n_sh as i32;
        let grid = LaunchConfig { grid_dim: (div_ceil(n_sh as usize, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let mut bc = eng.stream.launch_builder(&kernels.fn_copy_ray_pair);
            bc.arg(&self.d_mb3_sh_ray).arg(&shared_ray_in_ptr).arg(&n_i);
            bc.launch(grid)?;
        }
        Ok(())
    }

    pub fn hwrt_mb3_shade_bnext(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cfg: AaaGiConfig,
        seed: u64,
        bounce_id: i32,
        n_b: u32,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
    ) -> Result<(u32, u32), DriverError> {
        if n_b == 0 { return Ok((0, 0)); }
        let st = &eng.stream;
        let max_cv_i = self.max_cv_rays as i32;
        let max_b_i = (self.width * self.height) as i32;
        let max_sh_i = (self.width * self.height * 3) as i32;
        let ntex_i = self.num_textures as i32;
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let s_gi = seed ^ ((self.frame_idx as u64).wrapping_mul(0x632BE59BD9B4E019));
        let cur_g = self.frame_idx & 1;
        let use_envbrdf_i: i32 = if cfg.gi_mode == 19 && (cfg.unc_mode == 7 || cfg.unc_mode == 8) { 1 } else { 0 };
        let n_b_i = n_b as i32;
        let grid_b = LaunchConfig { grid_dim: (div_ceil(n_b as usize, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let (wp_a, wp_b) = self.d_mb3_b_w_pdf.split_at_mut(1);
            let (cf_a, cf_b) = self.d_mb3_b_cv_flags.split_at_mut(1);
            let (wp_in, wp_out): (&CudaSlice<f32>, &mut CudaSlice<f32>) = if bounce_id == 2 { (&wp_a[0], &mut wp_b[0]) } else { (&wp_b[0], &mut wp_a[0]) };
            let (cf_in, cf_out): (&CudaSlice<u32>, &mut CudaSlice<u32>) = if bounce_id == 2 { (&cf_a[0], &mut cf_b[0]) } else { (&cf_b[0], &mut cf_a[0]) };
            let mut bn = st.launch_builder(&kernels.fn_v5_mb3_shade_bnext);
            bn.arg(&shared_ray_in_ptr)
                .arg(&shared_hit_out_ptr)
                .arg(wp_in)
                .arg(cf_in)
                .arg(&n_b_i).arg(&bounce_id)
                .arg(&self.d_cv_meta_w_p)
                .arg(&self.d_cv_pix_kind)
                .arg(&self.d_tlas_instances)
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
                .arg(&mut self.d_q_cv_geom)
                .arg(&mut self.d_q_cv_thru)
                .arg(&mut self.d_mb3_l_known)
                .arg(&mut self.d_mb3_b_ray)
                .arg(wp_out)
                .arg(cf_out)
                .arg(&mut self.d_mb3_sh_ray)
                .arg(&mut self.d_mb3_sh_rgb_cv)
                .arg(&mut self.d_mb3_counts)
                .arg(&max_cv_i).arg(&max_b_i).arg(&max_sh_i).arg(&s_gi)
                .arg(&self.d_g_pos_t[cur_g]).arg(&self.d_g_norm_r[cur_g])
                .arg(&self.cur_cam_pos[0]).arg(&self.cur_cam_pos[1]).arg(&self.cur_cam_pos[2])
                .arg(&use_envbrdf_i);
            bn.launch(grid_b)?;
        }
        let cnts = st.clone_dtoh(&self.d_mb3_counts)?;
        Ok((cnts[1].clamp(0, max_b_i) as u32, cnts[2].clamp(0, max_sh_i) as u32))
    }

    /// exp_042 Path B: Filter & compact MB3 shadow rays directly into `shared_ray_in` using online NVC.
    pub fn hwrt_mb3_filter_sh_nvc(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cfg: AaaGiConfig,
        seed: u64,
        shared_ray_in_ptr: u64,
        n_sh: u32,
    ) -> Result<u32, DriverError> {
        if n_sh == 0 {
            self.last_nvc_sh_traced = 0;
            self.last_nvc_sh_active = 0;
            return Ok(0);
        }
        let st = &eng.stream;
        let n_sh_i = n_sh as i32;
        let nvc_mode_i = cfg.nvc_mode as i32;
        let nvc_p_uni_f = cfg.nvc_p_uni;
        let s_sh = seed ^ ((self.frame_idx as u64).wrapping_mul(0xBF58476D1CE4E5B9));
        let grid = LaunchConfig { grid_dim: (div_ceil(n_sh as usize, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let mut b = st.launch_builder(&kernels.fn_v5_mb3_filter_sh_nvc);
            b.arg(&self.d_mb3_sh_ray)
                .arg(&self.d_mb3_sh_rgb_cv)
                .arg(&n_sh_i)
                .arg(&self.d_nvc_params)
                .arg(&self.d_nvc_ema)
                .arg(&self.d_world_box)
                .arg(&mut self.d_mb3_l_known)
                .arg(&shared_ray_in_ptr)
                .arg(&mut self.d_nvc_sh_rgb_cv)
                .arg(&mut self.d_nvc_sh_meta)
                .arg(&mut self.d_nvc_counts)
                .arg(&nvc_mode_i)
                .arg(&nvc_p_uni_f)
                .arg(&s_sh);
            b.launch(grid)?;
        }
        let cnts = st.clone_dtoh(&self.d_nvc_counts)?;
        let traced = cnts[2].max(0) as u32;
        self.last_nvc_sh_traced = traced;
        self.last_nvc_sh_active = cnts[3].max(0) as u32;
        Ok(traced)
    }

    /// exp_042 Path B: Train online NVC (BCE + AdamW for MLP modes 2/3, EMA update for HashOnly mode 6).
    pub fn run_nvc_train_step(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        nvc_mode: usize,
    ) -> Result<(), DriverError> {
        if !(nvc_mode == 2 || nvc_mode == 3 || nvc_mode == 6) {
            return Ok(());
        }
        let st = &eng.stream;
        let cnts = st.clone_dtoh(&self.d_nvc_counts)?;
        let n_tr = (cnts[4].max(0) as usize).min(NVC_TRAIN_CAP);
        if n_tr == 0 {
            return Ok(());
        }
        let cap_i = NVC_TRAIN_CAP as i32;
        unsafe {
            if nvc_mode == 6 {
                let n_ema_i = NVC_EMA_TOTAL as i32;
                let decay = 0.92f32;
                let cfg_d = LaunchConfig { grid_dim: (div_ceil(NVC_EMA_TOTAL, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bd = st.launch_builder(&kernels.fn_nvc_ema_decay);
                bd.arg(&mut self.d_nvc_ema).arg(&n_ema_i).arg(&decay);
                bd.launch(cfg_d)?;
                let cfg_u = LaunchConfig { grid_dim: (div_ceil(n_tr, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bu = st.launch_builder(&kernels.fn_nvc_ema_update);
                bu.arg(&self.d_world_box).arg(&self.d_nvc_train_rec).arg(&self.d_nvc_counts).arg(&mut self.d_nvc_ema).arg(&cap_i);
                bu.launch(cfg_u)?;
            } else {
                let cfg_b = LaunchConfig { grid_dim: (div_ceil(n_tr, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bb = st.launch_builder(&kernels.fn_nvc_train_bce);
                bb.arg(&self.d_nvc_params)
                    .arg(&self.d_world_box)
                    .arg(&self.d_nvc_train_rec)
                    .arg(&self.d_nvc_counts)
                    .arg(&mut self.d_nvc_grads)
                    .arg(&cap_i);
                bb.launch(cfg_b)?;
                self.nvc_adam_step += 1;
                let t = self.nvc_adam_step as f32;
                let bc1_inv = 1.0f32 / (1.0f32 - 0.9f32.powf(t)).max(1e-4);
                let bc2_inv = 1.0f32 / (1.0f32 - 0.99f32.powf(t)).max(1e-4);
                let n_p_i = NVC_TOTAL_PARAMS as i32;
                let lr = 0.015f32;
                let cfg_a = LaunchConfig { grid_dim: (div_ceil(NVC_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut ba = st.launch_builder(&kernels.fn_nvc_adamw_step);
                ba.arg(&mut self.d_nvc_params)
                    .arg(&mut self.d_nvc_grads)
                    .arg(&mut self.d_nvc_m)
                    .arg(&mut self.d_nvc_v)
                    .arg(&n_p_i).arg(&lr).arg(&bc1_inv).arg(&bc2_inv);
                ba.launch(cfg_a)?;
            }
        }
        Ok(())
    }

    pub fn hwrt_mb3_finalize_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        cv_n: u32,
        n_sh: u32,
        shared_ray_in_ptr: u64,
        shared_hit_out_ptr: u64,
        ext_rgba8_dev_ptr: u64,
        readback_hdr: bool,
    ) -> Result<(Vec<f32>, f64, f64, u32, u32, u32, u32, u32, u32), DriverError> {
        let st = &eng.stream;
        let cur = self.frame_idx & 1;
        let prv = 1 - cur;
        let has_prev = if self.prev_cam.is_some() { 1i32 } else { 0i32 };
        let (jx, jy) = self.current_frame_jitter(cfg);
        let max_cv_i = self.max_cv_rays as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_v3_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let prof_sub = std::env::var_os("NLO_PROF_SUB").is_some();
        let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let t_ev = Instant::now();
        let ev_as_s = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
        let mut ev_as_e = None;
        let mut ev_fc_e = None;
        let mut ev_ec_e = None;
        unsafe {
            if n_sh > 0 {
                let n_sh_i = n_sh as i32;
                let grid_sh = LaunchConfig { grid_dim: (div_ceil(n_sh as usize, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                if cfg.nvc_mode >= 3 {
                    let nvc_mode_i = cfg.nvc_mode as i32;
                    let frame_hash_u = ((self.frame_idx as u32).wrapping_mul(0x517CC1B7)) ^ (seed as u32);
                    let mut ba = st.launch_builder(&kernels.fn_v5_mb3_accum_shadow_nvc);
                    ba.arg(&shared_ray_in_ptr)
                        .arg(&shared_hit_out_ptr)
                        .arg(&self.d_nvc_sh_rgb_cv)
                        .arg(&self.d_nvc_sh_meta)
                        .arg(&mut self.d_mb3_l_known)
                        .arg(&mut self.d_nvc_train_rec)
                        .arg(&mut self.d_nvc_counts)
                        .arg(&n_sh_i).arg(&nvc_mode_i).arg(&frame_hash_u);
                    ba.launch(grid_sh)?;
                } else {
                    let mut ba = st.launch_builder(&kernels.fn_v5_mb3_accum_shadow);
                    ba.arg(&shared_hit_out_ptr).arg(&self.d_mb3_sh_rgb_cv).arg(&mut self.d_mb3_l_known).arg(&n_sh_i);
                    ba.launch(grid_sh)?;
                }
            }
            if prof_sub { ev_as_e = Some(st.record_event(timing_flag)?); }
            if cv_n > 0 {
                let cv_n_i = cv_n as i32;
                let grid_cv = LaunchConfig { grid_dim: (div_ceil(cv_n as usize, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bf = st.launch_builder(&kernels.fn_v5_mb3_finalize_cv);
                let use_envbrdf_i: i32 = if cfg.gi_mode == 19 && (cfg.unc_mode == 7 || cfg.unc_mode == 8) { 1 } else { 0 };
                bf.arg(&self.d_cv_meta_w_p)
                    .arg(&self.d_cv_lhat_pdf)
                    .arg(&self.d_cv_pix_kind)
                    .arg(&self.d_mb3_l_known)
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&mut self.d_diff_raw)
                    .arg(&mut self.d_spec_raw)
                    .arg(&cv_n_i)
                    .arg(&self.d_g_pos_t[cur]).arg(&self.d_g_norm_r[cur])
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&use_envbrdf_i);
                bf.launch(grid_cv)?;
                if prof_sub { ev_fc_e = Some(st.record_event(timing_flag)?); }
                if cfg.use_nrc {
                    let fn_ev = if (cfg.fast_opts & 8) != 0 {
                        &kernels.fn_v5_eval_cv_bounce_fast
                    } else {
                        &kernels.fn_v5_eval_cv_bounce
                    };
                    let cv_lvls_i = if cfg.cv_max_levels > 0 {
                        cfg.cv_max_levels.clamp(1, HASH_LEVELS) as i32
                    } else {
                        max_lvls_v3_i
                    };
                    let mut bev = st.launch_builder(fn_ev);
                    bev.arg(&self.d_q_cv_geom)
                        .arg(&self.d_q_cv_thru)
                        .arg(&self.d_cv_pix_kind)
                        .arg(&self.d_cv_count)
                        .arg(&self.d_v5_params_ema)
                        .arg(&self.d_v5_ema_f16_t)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&max_cv_i).arg(&blind_i).arg(&cv_lvls_i);
                    bev.launch(grid_cv)?;
                }
                if prof_sub { ev_ec_e = Some(st.record_event(timing_flag)?); }
            }
        }
        if let (Some(es), Some(ea), Some(ef), Some(ee)) = (ev_as_s, ev_as_e, ev_fc_e, ev_ec_e) {
            eprintln!("SUB_EVFIN accum_sh={:.3} fin_cv={:.3} eval_cv={:.3}", es.elapsed_ms(&ea)?, ea.elapsed_ms(&ef)?, ef.elapsed_ms(&ee)?);
        }
        if cfg.profile_stages { st.synchronize()?; }
        self.last_gpu_end = Some(Instant::now());
        let mut eval_ms = if cfg.profile_stages { t_ev.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let ev_sg_s = if cfg.profile_stages && (cfg.fast_opts & 8) != 0 { Some(st.record_event(timing_flag)?) } else { None };
        let (mut svgf_ms, extra_nrc_ms) = self.run_svgf_and_composite(
            eng, kernels, cam, cfg, cur, prv, has_prev, seed, ext_rgba8_dev_ptr,
        )?;
        if let Some(es) = ev_sg_s {
            let ee = st.record_event(timing_flag)?;
            svgf_ms = es.elapsed_ms(&ee)? as f64;
        }
        eval_ms += extra_nrc_ms;
        if cfg.profile_stages { st.synchronize()?; }
        self.last_gpu_end = Some(Instant::now());
        self.prev_cam = Some(*cam);
        self.prev_jitter = (jx, jy);
        self.frame_idx += 1;
        let prof_sub = std::env::var_os("NLO_PROF_SUB").is_some();
        let t_fin_rb = Instant::now();
        let v = st.clone_dtoh(&self.d_adaptive_stats)?;
        let ss = st.clone_dtoh(&self.d_shad_stats)?;
        let hdr = if readback_hdr { st.clone_dtoh(&self.d_out_rgb)? } else { Vec::new() };
        if prof_sub {
            eprintln!("SUB_READBACK={:.3}", t_fin_rb.elapsed().as_secs_f64() * 1000.0);
        }
        Ok((hdr, eval_ms, svgf_ms, v[0], v[1], v[2], v[3], ss[0], ss[1]))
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
    ) -> Result<(Vec<f32>, f64, f64, u32, u32, u32, u32, u32, u32), DriverError> {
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
        let max_lvls_v3_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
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
            if (12..=16).contains(&cfg.gi_mode) {
                let max_cv_i = self.max_cv_rays as i32;
                let b1_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if b1_n > 0 {
                    let grid_b1 = LaunchConfig {
                        grid_dim: (div_ceil(b1_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    if cfg.gi_mode == 15 || cfg.gi_mode == 16 {
                        let mut bfin = st.launch_builder(&kernels.fn_npt_finish_hybrid);
                        bfin.arg(&shared_ray_in_ptr)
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
                            .arg(&mut self.d_probe_diff)
                            .arg(&mut self.d_probe_spec)
                            .arg(&mut self.d_probe_mask)
                            .arg(&mut self.d_spec_hit_t)
                            .arg(&max_cv_i).arg(&s_gi);
                        bfin.launch(grid_b1)?;
                    } else {
                        let mut bfin = st.launch_builder(&kernels.fn_sparse_probe_finish);
                        bfin.arg(&shared_ray_in_ptr)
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
                            .arg(&mut self.d_probe_diff)
                            .arg(&mut self.d_probe_spec)
                            .arg(&mut self.d_probe_mask)
                            .arg(&max_cv_i).arg(&s_gi);
                        bfin.launch(grid_b1)?;
                    }
                }
            } else if cfg.gi_mode == 11 {
                let max_cv_i = self.max_cv_rays as i32;
                let use_nrc_i = if cfg.use_nrc { 1i32 } else { 0i32 };
                let b1_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if b1_n > 0 {
                    let grid_b1 = LaunchConfig {
                        grid_dim: (div_ceil(b1_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bfin = st.launch_builder(&kernels.fn_muller_gi_finish_b1);
                    bfin.arg(&shared_ray_in_ptr)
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
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&mut self.d_muller_q_pix_kind)
                        .arg(&mut self.d_muller_q_count)
                        .arg(&max_cv_i).arg(&use_nrc_i).arg(&s_gi);
                    bfin.launch(grid_b1)?;

                    if cfg.use_nrc {
                        let grid_muller_wmma = LaunchConfig {
                            grid_dim: (div_ceil(b1_n, 128), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_muller_eval_wmma);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_muller_q_pix_kind)
                            .arg(&self.d_muller_q_count)
                            .arg(&self.d_muller_params_ema)
                            .arg(&self.d_muller_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_i);
                        bev.launch(grid_muller_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 18 {
                let max_cv_i = self.max_cv_rays as i32;
                let max_hv_i = V6_HARVEST_MAX as i32;
                let do_harvest_i: i32 = if cfg.unc_mode != 3 && cfg.unc_mode != 6 && !cfg.blind_zero { 1 } else { 0 };
                let replay_cap_i = V6_REPLAY_CAP as i32;
                let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if cv_n > 0 {
                    let grid_cv = LaunchConfig {
                        grid_dim: (div_ceil(cv_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bsh = st.launch_builder(&kernels.fn_v6_gi_shade_hits);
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
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&mut self.d_diff_raw)
                        .arg(&mut self.d_spec_raw)
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&mut self.d_v6_hv_prim_geom)
                        .arg(&mut self.d_v6_hv_hit_geom)
                        .arg(&mut self.d_v6_hv_hit_aux)
                        .arg(&mut self.d_v6_hv_l1_wf)
                        .arg(&mut self.d_v6_hv_prim_aux)
                        .arg(&mut self.d_v6_hv_count)
                        .arg(&max_hv_i).arg(&do_harvest_i)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v6_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v6_params_ema)
                            .arg(&self.d_v6_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }

                    if do_harvest_i != 0 {
                        let use_tail_hv_i = if self.v6_adam_step >= 2 { 1i32 } else { 0i32 };
                        let grid_hv = LaunchConfig {
                            grid_dim: (div_ceil(V6_HARVEST_MAX, 128), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bfh = st.launch_builder(&kernels.fn_v6_finalize_harvest);
                        bfh.arg(&self.d_v6_hv_prim_geom)
                            .arg(&self.d_v6_hv_hit_geom)
                            .arg(&self.d_v6_hv_hit_aux)
                            .arg(&self.d_v6_hv_l1_wf)
                            .arg(&self.d_v6_hv_prim_aux)
                            .arg(&self.d_v6_hv_count)
                            .arg(&self.d_v6_params_ema)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_v6_replay_geom)
                            .arg(&mut self.d_v6_replay_tgt)
                            .arg(&mut self.d_v6_replay_aux)
                            .arg(&mut self.d_v6_replay_cursor)
                            .arg(&max_hv_i).arg(&replay_cap_i).arg(&blind_i).arg(&max_lvls_v3_i).arg(&use_tail_hv_i);
                        bfh.launch(grid_hv)?;
                    }
                }
            } else if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 19 {
                let max_cv_i = self.max_cv_rays as i32;
                let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if cv_n > 0 {
                    let grid_cv = LaunchConfig {
                        grid_dim: (div_ceil(cv_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bsh = st.launch_builder(&kernels.fn_v5_gi_shade_hits);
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
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v5_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v5_params_ema)
                            .arg(&self.d_v5_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 8 {
                let max_cv_i = self.max_cv_rays as i32;
                let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if cv_n > 0 {
                    let grid_cv = LaunchConfig {
                        grid_dim: (div_ceil(cv_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bsh = st.launch_builder(&kernels.fn_v3_gi_shade_hits);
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
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v4_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v4_params_ema)
                            .arg(&self.d_v4_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 7 || cfg.gi_mode == 9 {
                let max_cv_i = self.max_cv_rays as i32;
                let cv_n = st.clone_dtoh(&self.d_cv_count)?[0].clamp(0, max_cv_i) as usize;
                if cv_n > 0 {
                    let grid_cv = LaunchConfig {
                        grid_dim: (div_ceil(cv_n, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut bsh = st.launch_builder(&kernels.fn_v3_gi_shade_hits);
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
                        .arg(&mut self.d_spec_hit_t)
                        .arg(&mut self.d_q_cv_geom)
                        .arg(&mut self.d_q_cv_thru)
                        .arg(&max_cv_i).arg(&s_gi);
                    bsh.launch(grid_cv)?;

                    if cfg.use_nrc {
                        let grid_cv_wmma = LaunchConfig {
                            grid_dim: (div_ceil(cv_n, 256), 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        };
                        let mut bev = st.launch_builder(&kernels.fn_v3_eval_cv_bounce);
                        bev.arg(&self.d_q_cv_geom)
                            .arg(&self.d_q_cv_thru)
                            .arg(&self.d_cv_pix_kind)
                            .arg(&self.d_cv_count)
                            .arg(&self.d_v3_params_ema)
                            .arg(&self.d_v3_ema_f16_t)
                            .arg(&self.d_world_box)
                            .arg(&mut self.d_diff_raw)
                            .arg(&mut self.d_spec_raw)
                            .arg(&max_cv_i).arg(&blind_i).arg(&max_lvls_v3_i);
                        bev.launch(grid_cv_wmma)?;
                    }
                }
            } else if cfg.gi_mode == 6 {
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
            cam,
            cfg,
            cur,
            prv,
            has_prev,
            seed,
            ext_rgba8_dev_ptr,
        )?;
        eval_ms += extra_nrc_ms;
        if cfg.profile_stages { st.synchronize()?; }
        self.last_gpu_end = Some(Instant::now());

        self.prev_cam = Some(*cam);
        self.prev_jitter = (jx, jy);
        self.frame_idx += 1;

        let (skipped, traced, diff_sk, diff_tr) = if cfg.gi_mode >= 4 {
            let v = st.clone_dtoh(&self.d_adaptive_stats)?;
            (v[0], v[1], v[2], v[3])
        } else {
            (0, 0, 0, 0)
        };
        let (shad_sk, shad_tr) = if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
            let ss = st.clone_dtoh(&self.d_shad_stats)?;
            (ss[0], ss[1])
        } else {
            (0, 0)
        };
        let hdr = if readback_hdr {
            st.clone_dtoh(&self.d_out_rgb)?
        } else {
            Vec::new()
        };
        Ok((hdr, eval_ms, svgf_ms, skipped, traced, diff_sk, diff_tr, shad_sk, shad_tr))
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

    pub fn set_offline_unet_weights(&mut self, eng: &CudaEngine, weights: &[f32]) -> Result<(), String> {
        if weights.len() != UNET_TOTAL_PARAMS {
            return Err(format!("expected {} UNet weights, got {}", UNET_TOTAL_PARAMS, weights.len()));
        }
        eng.stream
            .memcpy_htod(weights, &mut self.d_unet_weights)
            .map_err(|e| format!("upload UNet weights failed: {e:?}"))
    }

    pub fn clear_offline_unet_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, seed: u64) -> Result<(), DriverError> {
        let cfg_un_init = LaunchConfig {
            grid_dim: (div_ceil(UNET_TOTAL_PARAMS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bu = eng.stream.launch_builder(&kernels.fn_unet_init_rand);
            bu.arg(&mut self.d_unet_weights).arg(&seed);
            bu.launch(cfg_un_init)?;
        }
        Ok(())
    }

    fn sync_pw_wt_f16_buf(
        st: &Arc<cudarc::driver::CudaStream>,
        kernels: &CudaAaaGiKernels,
        src_w: &CudaSlice<f32>,
        dst_wt: &mut CudaSlice<u16>,
    ) -> Result<(), DriverError> {
        unsafe {
            for &(w_off, wt_off, ci, co) in &NRW_PW_LAYERS {
                let nw = (ci as usize) * (co as usize);
                let wv = src_w.slice(w_off..w_off + nw);
                let mut wtv = dst_wt.slice_mut(wt_off..wt_off + nw);
                let cfg_t = LaunchConfig { grid_dim: (div_ceil(nw, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bt = st.launch_builder(&kernels.fn_nrw_transpose_pw_to_f16);
                bt.arg(&wv).arg(&mut wtv).arg(&ci).arg(&co);
                bt.launch(cfg_t)?;
            }
        }
        Ok(())
    }

    pub fn set_wmma_unet_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, weights: &[f32]) -> Result<(), String> {
        if weights.len() != NRW_TOTAL_PARAMS {
            return Err(format!("expected {} WMMA UNet weights, got {}", NRW_TOTAL_PARAMS, weights.len()));
        }
        eng.stream
            .memcpy_htod(weights, &mut self.d_nrw_weights)
            .map_err(|e| format!("upload WMMA UNet weights failed: {e:?}"))?;
        Self::sync_pw_wt_f16_buf(&eng.stream, kernels, &self.d_nrw_weights, &mut self.d_nrw_pw_wt_f16)
            .map_err(|e| format!("sync WMMA FP16 weights failed: {e:?}"))
    }

    pub fn clear_wmma_unet_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, seed: u64) -> Result<(), DriverError> {
        let cfg_nrw_init = LaunchConfig {
            grid_dim: (div_ceil(NRW_TOTAL_PARAMS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bnrw = eng.stream.launch_builder(&kernels.fn_nrw_init_rand);
            bnrw.arg(&mut self.d_nrw_weights).arg(&seed);
            bnrw.launch(cfg_nrw_init)?;
        }
        Self::sync_pw_wt_f16_buf(&eng.stream, kernels, &self.d_nrw_weights, &mut self.d_nrw_pw_wt_f16)
    }

    pub fn set_wmma2_unet_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, weights: &[f32]) -> Result<(), String> {
        if weights.len() != NRW_TOTAL_PARAMS {
            return Err(format!("expected {} WMMA2 UNet weights, got {}", NRW_TOTAL_PARAMS, weights.len()));
        }
        eng.stream
            .memcpy_htod(weights, &mut self.d_nrw2_weights)
            .map_err(|e| format!("upload WMMA2 UNet weights failed: {e:?}"))?;
        Self::sync_pw_wt_f16_buf(&eng.stream, kernels, &self.d_nrw2_weights, &mut self.d_nrw2_pw_wt_f16)
            .map_err(|e| format!("sync WMMA2 FP16 weights failed: {e:?}"))
    }

    pub fn clear_wmma2_unet_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, seed: u64) -> Result<(), DriverError> {
        let cfg_nrw_init = LaunchConfig {
            grid_dim: (div_ceil(NRW_TOTAL_PARAMS, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bnrw = eng.stream.launch_builder(&kernels.fn_nrw_init_rand);
            bnrw.arg(&mut self.d_nrw2_weights).arg(&seed);
            bnrw.launch(cfg_nrw_init)?;
        }
        Self::sync_pw_wt_f16_buf(&eng.stream, kernels, &self.d_nrw2_weights, &mut self.d_nrw2_pw_wt_f16)
    }

    fn run_nf_primary_eval(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        cur: usize,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width as i32;
        let h = self.height as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let max_lvls_i = cfg.max_hash_levels.clamp(1, HASH_LEVELS) as i32;
        let use_nrc_i = if cfg.use_nrc { 1i32 } else { 0i32 };
        let grid_wmma_full = LaunchConfig {
            grid_dim: (div_ceil(self.width, 16), div_ceil(self.height, 8), 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut be = st.launch_builder(&kernels.fn_nf_eval_primary);
            be.arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_nf_params_ema)
                .arg(&self.d_nf_ema_f16_t)
                .arg(&self.d_world_box)
                .arg(&mut self.d_nf_diff_irrad)
                .arg(&mut self.d_nf_spec_irrad)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&w).arg(&h).arg(&blind_i).arg(&max_lvls_i).arg(&use_nrc_i);
            be.launch(grid_wmma_full)?;
        }
        Ok(())
    }

    fn run_unet_forward_device(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width as i32;
        let h = self.height as i32;
        let hw = (self.width * self.height) as i32;
        let w1 = (self.width / 2).max(1) as i32;
        let h1 = (self.height / 2).max(1) as i32;
        let w2 = ((self.width / 2).max(1) / 2).max(1) as i32;
        let h2 = ((self.height / 2).max(1) / 2).max(1) as i32;

        let launch_conv1x1 = |inp: &CudaSlice<f32>,
                              out: &mut CudaSlice<f32>,
                              w_off: usize,
                              ci: i32,
                              co: i32,
                              relu: i32| -> Result<(), DriverError> {
            let b_off = w_off + (co as usize) * (ci as usize);
            let wv = self.d_unet_weights.slice(w_off..b_off);
            let bv = self.d_unet_weights.slice(b_off..b_off + (co as usize));
            let cfg_s = LaunchConfig {
                grid_dim: (div_ceil(hw as usize, 256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                let mut bs = st.launch_builder(&kernels.fn_unet_conv1x1);
                bs.arg(inp).arg(&wv).arg(&bv).arg(out).arg(&ci).arg(&co).arg(&hw).arg(&relu);
                bs.launch(cfg_s)?;
            }
            Ok(())
        };

        let launch_conv = |inp: &CudaSlice<f32>,
                           out: &mut CudaSlice<f32>,
                           w_off: usize,
                           ci: i32,
                           co: i32,
                           hh: i32,
                           ww: i32,
                           dil: i32,
                           relu: i32| -> Result<(), DriverError> {
            let b_off = w_off + (co as usize) * (ci as usize) * 9;
            let wv = self.d_unet_weights.slice(w_off..b_off);
            let bv = self.d_unet_weights.slice(b_off..b_off + (co as usize));
            let cfg_c = LaunchConfig {
                grid_dim: (div_ceil(ww as usize, 16), div_ceil(hh as usize, 16), div_ceil(co as usize, 8)),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                let mut bc = st.launch_builder(&kernels.fn_unet_conv3x3);
                bc.arg(inp).arg(&wv).arg(&bv).arg(out).arg(&ci).arg(&co).arg(&hh).arg(&ww).arg(&dil).arg(&relu);
                bc.launch(cfg_c)?;
            }
            Ok(())
        };

        let launch_pool = |inp: &CudaSlice<f32>, out: &mut CudaSlice<f32>, ch: i32, h_in: i32, w_in: i32| -> Result<(), DriverError> {
            let h_out = h_in / 2;
            let w_out = w_in / 2;
            let cfg_p = LaunchConfig {
                grid_dim: (div_ceil(w_out as usize, 16), div_ceil(h_out as usize, 16), ch as u32),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                let mut bp = st.launch_builder(&kernels.fn_unet_avgpool);
                bp.arg(inp).arg(out).arg(&ch).arg(&h_in).arg(&w_in);
                bp.launch(cfg_p)?;
            }
            Ok(())
        };

        let launch_upconcat = |low: &CudaSlice<f32>,
                               skip: &CudaSlice<f32>,
                               out: &mut CudaSlice<f32>,
                               w_off: usize,
                               c_low: i32,
                               c_skip: i32,
                               co: i32,
                               hh: i32,
                               ww: i32| -> Result<(), DriverError> {
            let b_off = w_off + (co as usize) * ((c_low + c_skip) as usize);
            let wv = self.d_unet_weights.slice(w_off..b_off);
            let bv = self.d_unet_weights.slice(b_off..b_off + (co as usize));
            let cfg_u = LaunchConfig {
                grid_dim: (div_ceil(ww as usize, 16), div_ceil(hh as usize, 16), div_ceil(co as usize, 8)),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                let mut bu = st.launch_builder(&kernels.fn_unet_upconcat_1x1);
                bu.arg(low).arg(skip).arg(&wv).arg(&bv).arg(out).arg(&c_low).arg(&c_skip).arg(&co).arg(&hh).arg(&ww);
                bu.launch(cfg_u)?;
            }
            Ok(())
        };

        launch_conv1x1(&self.d_unet_in, &mut self.d_unet_tmp0, 0, 24, 12, 1)?;
        launch_conv(&self.d_unet_tmp0, &mut self.d_unet_skip0, 300, 12, 12, h, w, 1, 1)?;
        launch_pool(&self.d_unet_skip0, &mut self.d_unet_pool0, 12, h, w)?;
        launch_conv(&self.d_unet_pool0, &mut self.d_unet_tmp1, 1608, 12, 32, h1, w1, 1, 1)?;
        launch_conv(&self.d_unet_tmp1, &mut self.d_unet_skip1, 5096, 32, 32, h1, w1, 1, 1)?;
        launch_pool(&self.d_unet_skip1, &mut self.d_unet_pool1, 32, h1, w1)?;
        launch_conv(&self.d_unet_pool1, &mut self.d_unet_bot0, 14344, 32, 48, h2, w2, 1, 1)?;
        launch_conv(&self.d_unet_bot0, &mut self.d_unet_bot1, 28216, 48, 48, h2, w2, 2, 1)?;
        launch_conv(&self.d_unet_bot1, &mut self.d_unet_pool1, 49000, 48, 32, h2, w2, 1, 1)?;
        launch_upconcat(&self.d_unet_pool1, &self.d_unet_skip1, &mut self.d_unet_tmp1, 62856, 32, 32, 32, h1, w1)?;
        launch_conv(&self.d_unet_tmp1, &mut self.d_unet_skip1, 64936, 32, 24, h1, w1, 1, 1)?;
        launch_upconcat(&self.d_unet_skip1, &self.d_unet_skip0, &mut self.d_unet_tmp0, 71872, 24, 12, 16, h, w)?;
        launch_conv(&self.d_unet_tmp0, &mut self.d_unet_out12, 72464, 16, 12, h, w, 1, 0)?;
        Ok(())
    }

    pub fn run_unet_forward(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        input_nchw: &[f32],
    ) -> Result<Vec<f32>, String> {
        let expected = UNET_IN_CH * self.width * self.height;
        if input_nchw.len() != expected {
            return Err(format!("expected {} floats, got {}", expected, input_nchw.len()));
        }
        eng.stream
            .memcpy_htod(input_nchw, &mut self.d_unet_in)
            .map_err(|e| format!("htod unet_in: {e:?}"))?;
        self.run_unet_forward_device(eng, kernels)
            .map_err(|e| format!("run_unet_forward_device: {e:?}"))?;
        eng.stream
            .synchronize()
            .map_err(|e| format!("sync: {e:?}"))?;
        eng.stream
            .clone_dtoh(&self.d_unet_out12)
            .map_err(|e| format!("dtoh unet_out12: {e:?}"))
    }

    fn collect_nrw_ptrs(&self, st: &cudarc::driver::CudaStream, use_nrw2: bool) -> [u64; 16] {
        let p_w = if use_nrw2 { self.d_nrw2_weights.device_ptr(st).0 } else { self.d_nrw_weights.device_ptr(st).0 };
        let p_wt = if use_nrw2 { self.d_nrw2_pw_wt_f16.device_ptr(st).0 } else { self.d_nrw_pw_wt_f16.device_ptr(st).0 };
        let p_in0 = self.d_nrw_in0.device_ptr(st).0;
        let p_s0 = self.d_nrw_s0.device_ptr(st).0;
        let p_t0a = self.d_nrw_t0a.device_ptr(st).0;
        let p_t0b = self.d_nrw_t0b.device_ptr(st).0;
        let p_up0 = self.d_nrw_up0.device_ptr(st).0;
        let p_p0 = self.d_nrw_p0.device_ptr(st).0;
        let p_s1 = self.d_nrw_s1.device_ptr(st).0;
        let p_t1 = self.d_nrw_t1.device_ptr(st).0;
        let p_t1b = self.d_nrw_t1b.device_ptr(st).0;
        let p_up1 = self.d_nrw_up1.device_ptr(st).0;
        let p_p1 = self.d_nrw_p1.device_ptr(st).0;
        let p_b0 = self.d_nrw_b0.device_ptr(st).0;
        let p_b1 = self.d_nrw_b1.device_ptr(st).0;
        let p_b2 = self.d_nrw_b2.device_ptr(st).0;
        [
            p_w, p_wt, p_in0, p_s0, p_t0a, p_t0b, p_up0, p_p0,
            p_s1, p_t1, p_t1b, p_up1, p_p1, p_b0, p_b1, p_b2,
        ]
    }

    fn run_wmma_unet_forward_device(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels) -> Result<(), DriverError> {
        let st = &eng.stream;
        if let Some(ref g) = self.nrw_graph {
            return unsafe { cu_result::graph::launch(g.cu_graph_exec(), st.cu_stream()) };
        }
        let ptrs = self.collect_nrw_ptrs(st, false);
        st.synchronize()?;
        let cap_st = eng.ctx.new_stream()?;
        cap_st.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let cap_res = self.launch_wmma_unet_kernels_raw(&cap_st, kernels, &ptrs);
        let graph_res = cap_st.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        cap_res?;
        if let Some(g) = graph_res? {
            let _ = unsafe { cu_result::graph::launch(g.cu_graph_exec(), st.cu_stream()) }?;
            self.nrw_graph = Some(g);
            return Ok(());
        }
        self.launch_wmma_unet_kernels_raw(st, kernels, &ptrs)
    }

    fn run_wmma2_unet_forward_device(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels) -> Result<(), DriverError> {
        let st = &eng.stream;
        if let Some(ref g) = self.nrw2_graph {
            return unsafe { cu_result::graph::launch(g.cu_graph_exec(), st.cu_stream()) };
        }
        let ptrs = self.collect_nrw_ptrs(st, true);
        st.synchronize()?;
        let cap_st = eng.ctx.new_stream()?;
        cap_st.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let cap_res = self.launch_wmma_unet_kernels_raw(&cap_st, kernels, &ptrs);
        let graph_res = cap_st.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        cap_res?;
        if let Some(g) = graph_res? {
            let _ = unsafe { cu_result::graph::launch(g.cu_graph_exec(), st.cu_stream()) }?;
            self.nrw2_graph = Some(g);
            return Ok(());
        }
        self.launch_wmma_unet_kernels_raw(st, kernels, &ptrs)
    }

    fn launch_wmma_unet_kernels_raw(
        &self,
        st: &cudarc::driver::CudaStream,
        kernels: &CudaAaaGiKernels,
        ptrs: &[u64; 16],
    ) -> Result<(), DriverError> {
        let cu_st = st.cu_stream();
        let [p_w, p_wt, p_in0, p_s0, p_t0a, p_t0b, p_up0, p_p0, p_s1, p_t1, p_t1b, p_up1, p_p1, p_b0, p_b1, p_b2] = *ptrs;
        let w2 = (self.width / 2).max(1) as i32;
        let h2 = (self.height / 2).max(1) as i32;
        let w4 = (w2 / 2).max(1);
        let h4 = (h2 / 2).max(1);
        let w8 = (w4 / 2).max(1);
        let h8 = (h4 / 2).max(1);
        let tok0 = w2 * h2;
        let tok1 = w4 * h4;
        let tok2 = w8 * h8;

        let launch_pw = |mut inp: u64,
                         mut out: u64,
                         mut res: u64,
                         w_off: usize,
                         wt_off: usize,
                         mut n_tok: i32,
                         mut ci: i32,
                         mut co: i32,
                         mut use_silu: i32| -> Result<(), DriverError> {
            let nw = (ci as usize) * (co as usize);
            let b_off = w_off + nw;
            let mut wtv = p_wt + (wt_off * 2) as u64;
            let mut bv = p_w + (b_off * 4) as u64;
            let cfg = LaunchConfig {
                grid_dim: (div_ceil(n_tok as usize, 64), div_ceil(co as usize, 64), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut args: [*mut std::ffi::c_void; 9] = [
                (&mut inp) as *mut _ as _,
                (&mut wtv) as *mut _ as _,
                (&mut bv) as *mut _ as _,
                (&mut res) as *mut _ as _,
                (&mut out) as *mut _ as _,
                (&mut n_tok) as *mut _ as _,
                (&mut ci) as *mut _ as _,
                (&mut co) as *mut _ as _,
                (&mut use_silu) as *mut _ as _,
            ];
            unsafe {
                cu_result::launch_kernel(
                    kernels.fn_nrw_pw_wmma_nhwc.cu_function(),
                    cfg.grid_dim,
                    cfg.block_dim,
                    cfg.shared_mem_bytes,
                    cu_st,
                    &mut args,
                )
            }
        };

        let launch_dw = |mut inp: u64,
                         mut out: u64,
                         w_off: usize,
                         mut hh: i32,
                         mut ww: i32,
                         mut c: i32,
                         mut dil: i32| -> Result<(), DriverError> {
            let nw = (c as usize) * 9;
            let b_off = w_off + nw;
            let mut wv = p_w + (w_off * 4) as u64;
            let mut bv = p_w + (b_off * 4) as u64;
            let w4_pix = div_ceil(ww as usize, 4) as usize;
            let cfg = LaunchConfig {
                grid_dim: (div_ceil((c / 2) as usize, 8), div_ceil((hh as usize) * w4_pix, 16), 1),
                block_dim: (8, 16, 1),
                shared_mem_bytes: 0,
            };
            let mut args: [*mut std::ffi::c_void; 8] = [
                (&mut inp) as *mut _ as _,
                (&mut wv) as *mut _ as _,
                (&mut bv) as *mut _ as _,
                (&mut out) as *mut _ as _,
                (&mut hh) as *mut _ as _,
                (&mut ww) as *mut _ as _,
                (&mut c) as *mut _ as _,
                (&mut dil) as *mut _ as _,
            ];
            unsafe {
                cu_result::launch_kernel(
                    kernels.fn_nrw_dw3x3_nhwc.cu_function(),
                    cfg.grid_dim,
                    cfg.block_dim,
                    cfg.shared_mem_bytes,
                    cu_st,
                    &mut args,
                )
            }
        };

        let launch_pool = |mut inp: u64, mut out: u64, mut hh: i32, mut ww: i32, mut c: i32| -> Result<(), DriverError> {
            let n_out = (hh / 2) * (ww / 2);
            let cfg = LaunchConfig {
                grid_dim: (div_ceil((c / 8) as usize, 8), div_ceil(n_out as usize, 16), 1),
                block_dim: (8, 16, 1),
                shared_mem_bytes: 0,
            };
            let mut args: [*mut std::ffi::c_void; 5] = [
                (&mut inp) as *mut _ as _,
                (&mut out) as *mut _ as _,
                (&mut hh) as *mut _ as _,
                (&mut ww) as *mut _ as _,
                (&mut c) as *mut _ as _,
            ];
            unsafe {
                cu_result::launch_kernel(
                    kernels.fn_nrw_avgpool2x2_nhwc.cu_function(),
                    cfg.grid_dim,
                    cfg.block_dim,
                    cfg.shared_mem_bytes,
                    cu_st,
                    &mut args,
                )
            }
        };

        let launch_upconcat = |mut up: u64,
                               mut skip: u64,
                               mut out: u64,
                               mut hh: i32,
                               mut ww: i32,
                               mut c_up: i32,
                               mut c_sk: i32| -> Result<(), DriverError> {
            let ctot8 = ((c_up + c_sk) / 8) as usize;
            let cfg = LaunchConfig {
                grid_dim: (div_ceil(ctot8, 8), div_ceil((hh * ww) as usize, 16), 1),
                block_dim: (8, 16, 1),
                shared_mem_bytes: 0,
            };
            let mut args: [*mut std::ffi::c_void; 7] = [
                (&mut up) as *mut _ as _,
                (&mut skip) as *mut _ as _,
                (&mut out) as *mut _ as _,
                (&mut hh) as *mut _ as _,
                (&mut ww) as *mut _ as _,
                (&mut c_up) as *mut _ as _,
                (&mut c_sk) as *mut _ as _,
            ];
            unsafe {
                cu_result::launch_kernel(
                    kernels.fn_nrw_up2x_concat_nhwc.cu_function(),
                    cfg.grid_dim,
                    cfg.block_dim,
                    cfg.shared_mem_bytes,
                    cu_st,
                    &mut args,
                )
            }
        };

        // Stem @ H/2, W/2
        launch_pw(p_in0, p_t0a, 0, 0, 0, tok0, 112, 48, 1)?;
        launch_dw(p_t0a, p_t0b, 5424, h2, w2, 48, 1)?;
        launch_pw(p_t0b, p_s0, p_t0a, 5904, 5376, tok0, 48, 48, 1)?;

        // Down 1 -> H/4, W/4
        launch_pool(p_s0, p_p0, h2, w2, 48)?;
        launch_pw(p_p0, p_t1, 0, 8256, 7680, tok1, 48, 64, 1)?;
        launch_dw(p_t1, p_t1b, 11392, h4, w4, 64, 1)?;
        launch_pw(p_t1b, p_s1, p_t1, 12032, 10752, tok1, 64, 64, 1)?;

        // Down 2 -> H/8, W/8 (Bottleneck)
        launch_pool(p_s1, p_p1, h4, w4, 64)?;
        launch_pw(p_p1, p_b0, 0, 16192, 14848, tok2, 64, 96, 1)?;
        launch_dw(p_b0, p_b1, 22432, h8, w8, 96, 2)?;
        launch_pw(p_b1, p_b2, p_b0, 23392, 20992, tok2, 96, 96, 1)?;
        launch_dw(p_b2, p_b1, 32704, h8, w8, 96, 1)?;
        launch_pw(p_b1, p_p1, 0, 33664, 30208, tok2, 96, 64, 1)?;

        // Dec 1 -> H/4, W/4
        launch_upconcat(p_p1, p_s1, p_up1, h4, w4, 64, 64)?;
        launch_pw(p_up1, p_t1, 0, 39872, 36352, tok1, 128, 64, 1)?;
        launch_dw(p_t1, p_t1b, 48128, h4, w4, 64, 1)?;
        launch_pw(p_t1b, p_s1, 0, 48768, 44544, tok1, 64, 48, 1)?;

        // Dec 0 -> H/2, W/2 -> Head (output in d_nrw_t0a [tok0, 48])
        launch_upconcat(p_s1, p_s0, p_up0, h2, w2, 48, 48)?;
        launch_pw(p_up0, p_t0a, 0, 51888, 47616, tok0, 96, 48, 1)?;
        launch_dw(p_t0a, p_t0b, 56544, h2, w2, 48, 1)?;
        launch_pw(p_t0b, p_s0, 0, 57024, 52224, tok0, 48, 48, 1)?;
        launch_pw(p_s0, p_t0a, 0, 59376, 54528, tok0, 48, 48, 0)?;
        Ok(())
    }

    pub fn run_wmma_unet_forward(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        pix24_nchw: &[f32],
        h_prev_nchw: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let w2 = (self.width / 2).max(1);
        let h2 = (self.height / 2).max(1);
        let exp_pix = NRW_IN_CH * self.width * self.height;
        let exp_h = NRW_H_CH * w2 * h2;
        if pix24_nchw.len() != exp_pix {
            return Err(format!("expected {} pix24 floats, got {}", exp_pix, pix24_nchw.len()));
        }
        if h_prev_nchw.len() != exp_h {
            return Err(format!("expected {} h_prev floats, got {}", exp_h, h_prev_nchw.len()));
        }
        let st = &eng.stream;
        st.memcpy_htod(pix24_nchw, &mut self.d_nrw_pix24_tmp)
            .map_err(|e| format!("htod nrw pix24: {e:?}"))?;
        st.memcpy_htod(h_prev_nchw, &mut self.d_nrw_h16_prev_tmp)
            .map_err(|e| format!("htod nrw h_prev: {e:?}"))?;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let cfg2 = LaunchConfig {
            grid_dim: (div_ceil(w2, 16), div_ceil(h2, 16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bp = st.launch_builder(&kernels.fn_nrw_pack_nchw_to_nhwc);
            bp.arg(&self.d_nrw_pix24_tmp)
                .arg(&self.d_nrw_h16_prev_tmp)
                .arg(&mut self.d_nrw_in0)
                .arg(&w_i).arg(&h_i);
            bp.launch(cfg2).map_err(|e| format!("pack nchw->nhwc: {e:?}"))?;
        }
        self.run_wmma_unet_forward_device(eng, kernels)
            .map_err(|e| format!("run_wmma_unet_forward_device: {e:?}"))?;
        unsafe {
            let mut bu = st.launch_builder(&kernels.fn_nrw_unpack_head_to_nchw);
            bu.arg(&self.d_nrw_t0a)
                .arg(&mut self.d_nrw_raw8_tmp)
                .arg(&mut self.d_nrw_h16_curr_tmp)
                .arg(&w_i).arg(&h_i);
            bu.launch(cfg2).map_err(|e| format!("unpack head->nchw: {e:?}"))?;
        }
        st.synchronize().map_err(|e| format!("sync: {e:?}"))?;
        let raw8 = st.clone_dtoh(&self.d_nrw_raw8_tmp).map_err(|e| format!("dtoh raw8: {e:?}"))?;
        let h_curr = st.clone_dtoh(&self.d_nrw_h16_curr_tmp).map_err(|e| format!("dtoh h_curr: {e:?}"))?;
        Ok((raw8, h_curr))
    }

    fn sync_kpcn_pw_wt_f16(
        st: &Arc<cudarc::driver::CudaStream>,
        kernels: &CudaAaaGiKernels,
        src_w: &CudaSlice<f32>,
        dst_wt: &mut CudaSlice<u16>,
    ) -> Result<(), DriverError> {
        unsafe {
            for &(w_off, wt_off, ci, co) in &KPCN_PW_LAYERS {
                let nw = (ci as usize) * (co as usize);
                let wv = src_w.slice(w_off..w_off + nw);
                let mut wtv = dst_wt.slice_mut(wt_off..wt_off + nw);
                let cfg_t = LaunchConfig { grid_dim: (div_ceil(nw, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let mut bt = st.launch_builder(&kernels.fn_nrw_transpose_pw_to_f16);
                bt.arg(&wv).arg(&mut wtv).arg(&ci).arg(&co);
                bt.launch(cfg_t)?;
            }
        }
        Ok(())
    }

    pub fn set_kpcn_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, weights: &[f32]) -> Result<(), String> {
        if weights.len() != KPCN_TOTAL_PARAMS {
            return Err(format!("expected {} KPCN weights, got {}", KPCN_TOTAL_PARAMS, weights.len()));
        }
        eng.stream.memcpy_htod(weights, &mut self.d_kpcn_weights).map_err(|e| format!("htod kpcn: {e:?}"))?;
        Self::sync_kpcn_pw_wt_f16(&eng.stream, kernels, &self.d_kpcn_weights, &mut self.d_kpcn_pw_wt_f16).map_err(|e| format!("sync kpcn wt: {e:?}"))
    }

    pub fn clear_kpcn_weights(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels, seed: u64) -> Result<(), DriverError> {
        let cfg_i = LaunchConfig { grid_dim: (div_ceil(KPCN_TOTAL_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let mut bi = eng.stream.launch_builder(&kernels.fn_kpcn_init_rand);
            bi.arg(&mut self.d_kpcn_weights).arg(&seed);
            bi.launch(cfg_i)?;
        }
        Self::sync_kpcn_pw_wt_f16(&eng.stream, kernels, &self.d_kpcn_weights, &mut self.d_kpcn_pw_wt_f16)
    }

    fn launch_kpcn_unet_kernels_raw(
        &self,
        st: &cudarc::driver::CudaStream,
        kernels: &CudaAaaGiKernels,
        ptrs: &[u64; 17],
    ) -> Result<(), DriverError> {
        let cu_st = st.cu_stream();
        let [p_w, p_wt, p_in0, p_s0, p_t0a, p_t0b, p_up0, p_p0, p_s1, p_t1, p_t1b, p_up1, p_p1, p_b0, p_b1, p_b2, p_head] = *ptrs;
        let w2 = (self.width / 2).max(1) as i32;
        let h2 = (self.height / 2).max(1) as i32;
        let w4 = (w2 / 2).max(1);
        let h4 = (h2 / 2).max(1);
        let w8 = (w4 / 2).max(1);
        let h8 = (h4 / 2).max(1);
        let tok0 = w2 * h2;
        let tok1 = w4 * h4;
        let tok2 = w8 * h8;

        let launch_pw = |mut inp: u64, mut out: u64, mut res: u64, w_off: usize, wt_off: usize, mut n_tok: i32, mut ci: i32, mut co: i32, mut use_silu: i32| -> Result<(), DriverError> {
            let nw = (ci as usize) * (co as usize);
            let b_off = w_off + nw;
            let mut wtv = p_wt + (wt_off * 2) as u64;
            let mut bv = p_w + (b_off * 4) as u64;
            let cfg = LaunchConfig { grid_dim: (div_ceil(n_tok as usize, 64), div_ceil(co as usize, 64), 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let mut args: [*mut std::ffi::c_void; 9] = [
                (&mut inp) as *mut _ as _, (&mut wtv) as *mut _ as _, (&mut bv) as *mut _ as _,
                (&mut res) as *mut _ as _, (&mut out) as *mut _ as _, (&mut n_tok) as *mut _ as _,
                (&mut ci) as *mut _ as _, (&mut co) as *mut _ as _, (&mut use_silu) as *mut _ as _,
            ];
            unsafe { cu_result::launch_kernel(kernels.fn_nrw_pw_wmma_nhwc.cu_function(), cfg.grid_dim, cfg.block_dim, cfg.shared_mem_bytes, cu_st, &mut args) }
        };
        let launch_dw = |mut inp: u64, mut out: u64, w_off: usize, mut hh: i32, mut ww: i32, mut c: i32, mut dil: i32| -> Result<(), DriverError> {
            let nw = (c as usize) * 9;
            let b_off = w_off + nw;
            let mut wv = p_w + (w_off * 4) as u64;
            let mut bv = p_w + (b_off * 4) as u64;
            let w4_pix = div_ceil(ww as usize, 4) as usize;
            let cfg = LaunchConfig { grid_dim: (div_ceil((c / 2) as usize, 8), div_ceil((hh as usize) * w4_pix, 16), 1), block_dim: (8, 16, 1), shared_mem_bytes: 0 };
            let mut args: [*mut std::ffi::c_void; 8] = [
                (&mut inp) as *mut _ as _, (&mut wv) as *mut _ as _, (&mut bv) as *mut _ as _,
                (&mut out) as *mut _ as _, (&mut hh) as *mut _ as _, (&mut ww) as *mut _ as _,
                (&mut c) as *mut _ as _, (&mut dil) as *mut _ as _,
            ];
            unsafe { cu_result::launch_kernel(kernels.fn_nrw_dw3x3_nhwc.cu_function(), cfg.grid_dim, cfg.block_dim, cfg.shared_mem_bytes, cu_st, &mut args) }
        };
        let launch_pool = |mut inp: u64, mut out: u64, mut hh: i32, mut ww: i32, mut c: i32| -> Result<(), DriverError> {
            let n_out = (hh / 2) * (ww / 2);
            let cfg = LaunchConfig { grid_dim: (div_ceil((c / 8) as usize, 8), div_ceil(n_out as usize, 16), 1), block_dim: (8, 16, 1), shared_mem_bytes: 0 };
            let mut args: [*mut std::ffi::c_void; 5] = [
                (&mut inp) as *mut _ as _, (&mut out) as *mut _ as _, (&mut hh) as *mut _ as _,
                (&mut ww) as *mut _ as _, (&mut c) as *mut _ as _,
            ];
            unsafe { cu_result::launch_kernel(kernels.fn_nrw_avgpool2x2_nhwc.cu_function(), cfg.grid_dim, cfg.block_dim, cfg.shared_mem_bytes, cu_st, &mut args) }
        };
        let launch_upconcat = |mut up: u64, mut skip: u64, mut out: u64, mut hh: i32, mut ww: i32, mut c_up: i32, mut c_sk: i32| -> Result<(), DriverError> {
            let ctot8 = ((c_up + c_sk) / 8) as usize;
            let cfg = LaunchConfig { grid_dim: (div_ceil(ctot8, 8), div_ceil((hh * ww) as usize, 16), 1), block_dim: (8, 16, 1), shared_mem_bytes: 0 };
            let mut args: [*mut std::ffi::c_void; 7] = [
                (&mut up) as *mut _ as _, (&mut skip) as *mut _ as _, (&mut out) as *mut _ as _,
                (&mut hh) as *mut _ as _, (&mut ww) as *mut _ as _, (&mut c_up) as *mut _ as _, (&mut c_sk) as *mut _ as _,
            ];
            unsafe { cu_result::launch_kernel(kernels.fn_nrw_up2x_concat_nhwc.cu_function(), cfg.grid_dim, cfg.block_dim, cfg.shared_mem_bytes, cu_st, &mut args) }
        };

        launch_pw(p_in0, p_t0a, 0, 0, 0, tok0, 112, 48, 1)?;
        launch_dw(p_t0a, p_t0b, 5424, h2, w2, 48, 1)?;
        launch_pw(p_t0b, p_s0, p_t0a, 5904, 5376, tok0, 48, 48, 1)?;

        launch_pool(p_s0, p_p0, h2, w2, 48)?;
        launch_pw(p_p0, p_t1, 0, 8256, 7680, tok1, 48, 64, 1)?;
        launch_dw(p_t1, p_t1b, 11392, h4, w4, 64, 1)?;
        launch_pw(p_t1b, p_s1, p_t1, 12032, 10752, tok1, 64, 64, 1)?;

        launch_pool(p_s1, p_p1, h4, w4, 64)?;
        launch_pw(p_p1, p_b0, 0, 16192, 14848, tok2, 64, 96, 1)?;
        launch_dw(p_b0, p_b1, 22432, h8, w8, 96, 2)?;
        launch_pw(p_b1, p_b2, p_b0, 23392, 20992, tok2, 96, 96, 1)?;
        launch_dw(p_b2, p_b1, 32704, h8, w8, 96, 1)?;
        launch_pw(p_b1, p_p1, 0, 33664, 30208, tok2, 96, 64, 1)?;

        launch_upconcat(p_p1, p_s1, p_up1, h4, w4, 64, 64)?;
        launch_pw(p_up1, p_t1, 0, 39872, 36352, tok1, 128, 64, 1)?;
        launch_dw(p_t1, p_t1b, 48128, h4, w4, 64, 1)?;
        launch_pw(p_t1b, p_s1, 0, 48768, 44544, tok1, 64, 48, 1)?;

        launch_upconcat(p_s1, p_s0, p_up0, h2, w2, 48, 48)?;
        launch_pw(p_up0, p_t0a, 0, 51888, 47616, tok0, 96, 48, 1)?;
        launch_dw(p_t0a, p_t0b, 56544, h2, w2, 48, 1)?;
        launch_pw(p_t0b, p_s0, 0, 57024, 52224, tok0, 48, 48, 1)?;
        launch_pw(p_s0, p_head, 0, 59376, 54528, tok0, 48, 128, 0)?;
        Ok(())
    }

    fn run_kpcn_unet_forward_device(&mut self, eng: &CudaEngine, kernels: &CudaAaaGiKernels) -> Result<(), DriverError> {
        let st = &eng.stream;
        if let Some(ref g) = self.kpcn_graph {
            return unsafe { cu_result::graph::launch(g.cu_graph_exec(), st.cu_stream()) };
        }
        let ptrs = [
            self.d_kpcn_weights.device_ptr(st).0,
            self.d_kpcn_pw_wt_f16.device_ptr(st).0,
            self.d_nrw_in0.device_ptr(st).0,
            self.d_nrw_s0.device_ptr(st).0,
            self.d_nrw_t0a.device_ptr(st).0,
            self.d_nrw_t0b.device_ptr(st).0,
            self.d_nrw_up0.device_ptr(st).0,
            self.d_nrw_p0.device_ptr(st).0,
            self.d_nrw_s1.device_ptr(st).0,
            self.d_nrw_t1.device_ptr(st).0,
            self.d_nrw_t1b.device_ptr(st).0,
            self.d_nrw_up1.device_ptr(st).0,
            self.d_nrw_p1.device_ptr(st).0,
            self.d_nrw_b0.device_ptr(st).0,
            self.d_nrw_b1.device_ptr(st).0,
            self.d_nrw_b2.device_ptr(st).0,
            self.d_kpcn_head.device_ptr(st).0,
        ];
        st.synchronize()?;
        let cap_st = eng.ctx.new_stream()?;
        cap_st.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let cap_res = self.launch_kpcn_unet_kernels_raw(&cap_st, kernels, &ptrs);
        let graph_res = cap_st.end_capture(
            cudarc::driver::sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        cap_res?;
        if let Some(g) = graph_res? {
            let _ = unsafe { cu_result::graph::launch(g.cu_graph_exec(), st.cu_stream()) }?;
            self.kpcn_graph = Some(g);
            return Ok(());
        }
        self.launch_kpcn_unet_kernels_raw(st, kernels, &ptrs)
    }

    pub fn run_kpcn_forward(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        pix24_nchw: &[f32],
        h_prev_nchw: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let w = self.width;
        let h = self.height;
        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let tok0 = w2 * h2;
        if pix24_nchw.len() != KPCN_IN_CH * h * w || h_prev_nchw.len() != KPCN_H_CH * h2 * w2 {
            return Err("kpcn input shape mismatch".to_string());
        }
        // Pack into NHWC [tok0, 112] matching PyTorch PixelUnshuffle(2)
        let mut in0_f32 = vec![0.0f32; tok0 * 112];
        for y2 in 0..h2 {
            for x2 in 0..w2 {
                let tok = y2 * w2 + x2;
                let dst = &mut in0_f32[tok * 112..(tok + 1) * 112];
                for c in 0..KPCN_IN_CH {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let y = y2 * 2 + dy;
                            let x = x2 * 2 + dx;
                            let sub = (dy << 1) | dx;
                            dst[c * 4 + sub] = pix24_nchw[(c * h + y) * w + x];
                        }
                    }
                }
                for k in 0..KPCN_H_CH {
                    dst[96 + k] = h_prev_nchw[(k * h2 + y2) * w2 + x2];
                }
            }
        }
        fn f32_to_f16_bits(x: f32) -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            let exp = ((b >> 23) & 0xff) as i32;
            let mant = b & 0x007f_ffff;
            if exp == 255 {
                return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
            }
            let e = exp - 127 + 15;
            if e >= 31 { return sign | 0x7c00; }
            if e <= 0 {
                if e < -10 { return sign; }
                let m = (mant | 0x0080_0000) >> (14 - e);
                return sign | (m as u16);
            }
            sign | ((e as u16) << 10) | (((mant + 0x1000) >> 13) as u16)
        }
        fn f16_bits_to_f32(h: u16) -> f32 {
            let sign = ((h & 0x8000) as u32) << 16;
            let exp = ((h >> 10) & 0x1f) as u32;
            let mant = (h & 0x03ff) as u32;
            if exp == 0 {
                if mant == 0 { return f32::from_bits(sign); }
                let mut m = mant;
                let mut e: u32 = 127 - 15 + 1;
                while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
                return f32::from_bits(sign | (e << 23) | ((m & 0x03ff) << 13));
            }
            if exp == 31 { return f32::from_bits(sign | 0x7f80_0000 | (mant << 13)); }
            f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
        }
        let in0_f16: Vec<u16> = in0_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
        eng.stream.memcpy_htod(&in0_f16, &mut self.d_nrw_in0).map_err(|e| format!("htod in0: {e:?}"))?;
        self.run_kpcn_unet_forward_device(eng, kernels).map_err(|e| format!("kpcn fwd: {e:?}"))?;
        eng.stream.synchronize().map_err(|e| format!("sync: {e:?}"))?;
        let head_f16 = eng.stream.clone_dtoh(&self.d_kpcn_head).map_err(|e| format!("dtoh head: {e:?}"))?;
        let mut ctrl28 = vec![0.0f32; KPCN_OUT_CH * h * w];
        let mut h_curr = vec![0.0f32; KPCN_H_CH * h2 * w2];
        for y2 in 0..h2 {
            for x2 in 0..w2 {
                let tok = y2 * w2 + x2;
                let src = &head_f16[tok * KPCN_HEAD_CH..(tok + 1) * KPCN_HEAD_CH];
                for c in 0..KPCN_OUT_CH {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let y = y2 * 2 + dy;
                            let x = x2 * 2 + dx;
                            let sub = (dy << 1) | dx;
                            ctrl28[(c * h + y) * w + x] = f16_bits_to_f32(src[c * 4 + sub]);
                        }
                    }
                }
                for k in 0..KPCN_H_CH {
                    let v = f16_bits_to_f32(src[112 + k]).clamp(-10.0, 10.0).tanh();
                    h_curr[(k * h2 + y2) * w2 + x2] = v;
                }
            }
        }
        Ok((ctrl28, h_curr))
    }

    pub fn should_train_frame(&self, train_every: usize) -> bool {
        let te = train_every.max(1);
        te <= 1 || self.frame_idx < 2 || (self.frame_idx % te) == 0
    }

    /// Pre-trained Convex Spatiotemporal KPCN-WMMA Reconstruction (`gi_mode == 19`).
    /// `unc_mode`: 0 = Full KPCN-WMMA, 1 = Null_UniformKernel_KPCN.
    fn run_kpcn_wmma_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        cur: usize,
        prv: usize,
        has_prev: i32,
        ext_rgba8_dev_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let w2 = (w / 2).max(1);
        let h2 = (h / 2).max(1);
        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let uniform_null_i = if cfg.unc_mode >= 1 { 1i32 } else { 0i32 };
        let split_mode_i: i32 = match cfg.unc_mode {
            1 | 2 | 4 | 6 | 7 | 8 | 9 | 16 | 17 => 1,
            3 | 5 => 2,
            _ => 0,
        };
        let use_envbrdf_i: i32 = if cfg.unc_mode == 7 || cfg.unc_mode == 8 { 1 } else { 0 };
        let resp_mode_i: i32 = match cfg.unc_mode {
            8 | 9 | 16 | 17 | 20 => 1,
            _ => 0,
        };
        let guide_mode_i: i32 = match cfg.unc_mode {
            1 | 3 => 1,
            2 => 2,
            _ => 0,
        };
        let pcam = self.prev_cam.unwrap_or(*cam);
        let (_, _, _, pfu, pru, puu, pinv_w, pinv_h) = cam_basis(&pcam, w, h);
        let (pjx, pjy) = self.prev_jitter;

        let grid_pix = LaunchConfig { grid_dim: (div_ceil(total, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_h2 = LaunchConfig { grid_dim: (div_ceil(w2, 16), div_ceil(h2, 16), 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };

        fn split_pair<T>(pair: &mut [T; 2], cur: usize) -> (&T, &mut T) {
            let (a, b) = pair.split_at_mut(1);
            if cur == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
        }

        let prof_sub = std::env::var_os("NLO_PROF_SUB").is_some();
        let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let fused_nosplit = (cfg.fast_opts & 2) != 0 && uniform_null_i == 1 && split_mode_i == 0;
        unsafe {
            if fused_nosplit {
                let ev_rb_s = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
                let (dh_p, dh_c) = split_pair(&mut self.d_kpcn_diff_hist, cur);
                let (sh_p, sh_c) = split_pair(&mut self.d_kpcn_spec_hist, cur);
                let (rh_p, rh_c) = split_pair(&mut self.d_kpcn_dir_hist, cur);
                let grid_tile = LaunchConfig {
                    grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                let mut brb = st.launch_builder(&kernels.fn_kpcn_reproject_blend_nosplit);
                brb.arg(&self.d_diff_raw)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_direct_diff)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_spec_hit_t)
                    .arg(dh_p).arg(sh_p).arg(rh_p)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(dh_c).arg(sh_c).arg(rh_c)
                    .arg(&mut self.d_kpcn_pack_gb)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                    .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                    .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                    .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                    .arg(&pinv_w).arg(&pinv_h)
                    .arg(&pjx).arg(&pjy)
                    .arg(&w_i).arg(&h_i).arg(&has_prev);
                brb.launch(grid_tile)?;
                if let Some(es) = ev_rb_s {
                    let ee = st.record_event(timing_flag)?;
                    eprintln!("SUB_KPCN_REPROJ_BLEND_FUSED={:.3}", es.elapsed_ms(&ee)?);
                }
            } // end if fused_nosplit
            if !fused_nosplit {
            // 1. Temporal reprojection (motion-vector diffuse/direct + virtual-hit specular parallax)
            let ev_rp_s = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
            let mut br = st.launch_builder(&kernels.fn_kpcn_reproject);
            br.arg(&self.d_diff_raw)
                .arg(&self.d_spec_raw)
                .arg(&self.d_direct_diff)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_mat_id[cur])
                .arg(&self.d_g_motion)
                .arg(&self.d_spec_hit_t)
                .arg(&self.d_kpcn_diff_hist[prv])
                .arg(&self.d_kpcn_spec_hist[prv])
                .arg(&self.d_kpcn_dir_hist[prv])
                .arg(&self.d_g_pos_t[prv])
                .arg(&self.d_g_norm_r[prv])
                .arg(&self.d_g_mat_id[prv])
                .arg(&mut self.d_kpcn_diff_cur)
                .arg(&mut self.d_kpcn_spec_cur)
                .arg(&mut self.d_kpcn_diff_prev_w)
                .arg(&mut self.d_kpcn_spec_prev_w)
                .arg(&mut self.d_kpcn_dir_prev_w)
                .arg(&mut self.d_kpcn_warp_d)
                .arg(&mut self.d_kpcn_warp_s)
                .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                .arg(&pinv_w).arg(&pinv_h)
                .arg(&pjx).arg(&pjy)
                .arg(&w_i).arg(&h_i).arg(&has_prev)
                .arg(&self.d_v5_diff_pred_unc)
                .arg(&self.d_v5_spec_pred_unc)
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_env)
                .arg(&self.d_kpcn_meta_hist[prv])
                .arg(&mut self.d_kpcn_meta_prev_w)
                .arg(&mut self.d_kpcn_chat_d)
                .arg(&mut self.d_kpcn_chat_s)
                .arg(&mut self.d_kpcn_pack_gb)
                .arg(&split_mode_i)
                .arg(&use_envbrdf_i);
            br.launch(grid_pix)?;
            if let Some(es) = ev_rp_s {
                let ee = st.record_event(timing_flag)?;
                eprintln!("SUB_KPCN_REPROJ={:.3}", es.elapsed_ms(&ee)?);
            }

            // 2. Pack pix24 + warped 16-ch hidden state into NHWC half [H2*W2, 112]
            if uniform_null_i == 0 {
                let mut bp = st.launch_builder(&kernels.fn_kpcn_pack_nhwc);
                bp.arg(&self.d_kpcn_diff_cur)
                    .arg(&self.d_kpcn_spec_cur)
                    .arg(&self.d_direct_diff)
                    .arg(&self.d_kpcn_diff_prev_w)
                    .arg(&self.d_kpcn_spec_prev_w)
                    .arg(&self.d_kpcn_dir_prev_w)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_kpcn_h_nhwc[prv])
                    .arg(&mut self.d_nrw_in0)
                    .arg(&mut self.d_nrw_warp_idx)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i);
                bp.launch(grid_h2)?;
            }
            } // end if !fused_nosplit
        }

        // 3. Tensor-Core FP16 WMMA CudaGraph inference
        if !fused_nosplit && uniform_null_i == 0 {
            self.run_kpcn_unet_forward_device(eng, kernels)?;
        }

        unsafe {
            if !fused_nosplit {
            // 4. Update hidden state + learned temporal blend
            let (dh_p, dh_c) = split_pair(&mut self.d_kpcn_diff_hist, cur);
            let (sh_p, sh_c) = split_pair(&mut self.d_kpcn_spec_hist, cur);
            let (rh_p, rh_c) = split_pair(&mut self.d_kpcn_dir_hist, cur);
            let (_, hc_c) = split_pair(&mut self.d_kpcn_h_nhwc, cur);
            let (_, mh_c) = split_pair(&mut self.d_kpcn_meta_hist, cur);
            let _ = (dh_p, sh_p, rh_p);
            let ev_bl_s = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };
            let mut bb = st.launch_builder(&kernels.fn_kpcn_blend);
            bb.arg(&self.d_kpcn_head)
                .arg(hc_c)
                .arg(&self.d_kpcn_diff_cur)
                .arg(&self.d_kpcn_spec_cur)
                .arg(&self.d_direct_diff)
                .arg(&self.d_kpcn_diff_prev_w)
                .arg(&self.d_kpcn_spec_prev_w)
                .arg(&self.d_kpcn_dir_prev_w)
                .arg(&self.d_g_pos_t[cur])
                .arg(dh_c).arg(sh_c).arg(rh_c)
                .arg(&w_i).arg(&h_i).arg(&uniform_null_i)
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v5_diff_pred_unc)
                .arg(&self.d_v5_spec_pred_unc)
                .arg(&self.d_env)
                .arg(&self.d_kpcn_meta_prev_w)
                .arg(mh_c)
                .arg(&self.d_kpcn_chat_d)
                .arg(&self.d_kpcn_chat_s)
                .arg(&split_mode_i)
                .arg(&resp_mode_i);
            bb.launch(grid_pix)?;
            if let Some(es) = ev_bl_s {
                let ee = st.record_event(timing_flag)?;
                eprintln!("SUB_KPCN_BLEND={:.3}", es.elapsed_ms(&ee)?);
            }
            } // end !fused_nosplit

            // 5. Spatial filter + Composite:
            //    exp_039a Lean pure-SMEM symmetric specular (unc_mode 16..19),
            //    exp_038 Lobe-Split/LazySym NeDO (13..15), exp_037 NeDO (10..12), exp_036 tiled (4, 6..9); legacy (0..3, 5).
            self.last_nedo_did_train = false;
            self.last_taa_ms = 0.0;
            if cfg.unc_mode >= 16 {
                let (fv, rs, us, _, _, _, _, _) = cam_basis(cam, w, h);
                let (jx, jy) = self.current_frame_jitter(cfg);
                let is_lazy = cfg.unc_mode == 17;
                let is_h9_ctrl = cfg.unc_mode == 18;
                let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
                let ev_s = if cfg.profile_stages || prof_sub { Some(st.record_event(timing_flag)?) } else { None };
                let grid_tile = LaunchConfig {
                    grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                let (d_in0, d_out0) = split_pair(&mut self.d_kpcn_d_f16, 0);
                let (s_in0, s_out0) = split_pair(&mut self.d_kpcn_s_f16, 0);
                let (_, r_out0) = split_pair(&mut self.d_kpcn_r_f16, 0);
                let _ = (d_in0, s_in0);
                let fn_p0 = if is_h9_ctrl {
                    &kernels.fn_kpcn_p0_tiled
                } else if is_lazy {
                    &kernels.fn_sym_spec_p0_lazy
                } else {
                    &kernels.fn_sym_spec_p0_fixed8
                };
                let mut bp0 = st.launch_builder(fn_p0);
                bp0.arg(&self.d_kpcn_diff_hist[cur])
                    .arg(&self.d_kpcn_spec_hist[cur])
                    .arg(&self.d_kpcn_dir_hist[cur])
                    .arg(&self.d_kpcn_chat_d)
                    .arg(&self.d_kpcn_chat_s)
                    .arg(&self.d_kpcn_pack_gb)
                    .arg(d_out0).arg(s_out0).arg(r_out0)
                    .arg(&w_i).arg(&h_i).arg(&split_mode_i)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2])
                    .arg(&rs[0]).arg(&rs[1]).arg(&rs[2])
                    .arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bp0.launch(grid_tile)?;
                let ev_p0 = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };

                let (d_in1, d_out1) = split_pair(&mut self.d_kpcn_d_f16, 1);
                let (s_in1, s_out1) = split_pair(&mut self.d_kpcn_s_f16, 1);
                let fn_p1 = if is_h9_ctrl {
                    &kernels.fn_kpcn_p1_packed
                } else if is_lazy {
                    &kernels.fn_sym_spec_p1_lazy
                } else {
                    &kernels.fn_sym_spec_p1_fixed8
                };
                let mut bp1 = st.launch_builder(fn_p1);
                bp1.arg(d_in1).arg(s_in1)
                    .arg(&self.d_kpcn_pack_gb)
                    .arg(d_out1).arg(s_out1)
                    .arg(&w_i).arg(&h_i)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2])
                    .arg(&rs[0]).arg(&rs[1]).arg(&rs[2])
                    .arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bp1.launch(if is_lazy { grid_tile } else { grid_pix })?;
                let ev_p1 = if prof_sub { Some(st.record_event(timing_flag)?) } else { None };

                let zero_rgba: u64 = 0;
                let fn_p2 = if is_h9_ctrl {
                    &kernels.fn_kpcn_p2_composite
                } else if is_lazy {
                    &kernels.fn_sym_spec_p2_lazy
                } else {
                    &kernels.fn_sym_spec_p2_fixed8
                };
                let mut bp2 = st.launch_builder(fn_p2);
                bp2.arg(&self.d_kpcn_d_f16[1])
                    .arg(&self.d_kpcn_s_f16[1])
                    .arg(&self.d_kpcn_r_f16[0])
                    .arg(&self.d_vol_shaft)
                    .arg(&self.d_kpcn_pack_gb)
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_kpcn_chat_d)
                    .arg(&self.d_kpcn_chat_s)
                    .arg(&mut self.d_taa_raw)
                    .arg(&zero_rgba)
                    .arg(&w_i).arg(&h_i).arg(&cfg.exposure).arg(&split_mode_i)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2])
                    .arg(&rs[0]).arg(&rs[1]).arg(&rs[2])
                    .arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy)
                    .arg(&use_envbrdf_i);
                bp2.launch(if is_lazy { grid_tile } else { grid_pix })?;
                if let Some(es) = ev_s {
                    let ee = st.record_event(timing_flag)?;
                    if let (Some(e0), Some(e1)) = (ev_p0, ev_p1) {
                        eprintln!("SUB_SOLV p0={:.3} p1={:.3} p2={:.3}", es.elapsed_ms(&e0)?, e0.elapsed_ms(&e1)?, e1.elapsed_ms(&ee)?);
                    }
                    self.last_solver_ms = es.elapsed_ms(&ee)? as f64;
                }

                let ev_ts = if cfg.profile_stages { Some(st.record_event(timing_flag)?) } else { None };
                let (ta, tb) = self.d_taa_hist.split_at_mut(1);
                let (taa_hp, taa_hc) = if cur == 0 { (&tb[0], &mut ta[0]) } else { (&ta[0], &mut tb[0]) };
                let mut btaa = st.launch_builder(&kernels.fn_kpcn_taa_unbiased);
                btaa.arg(&self.d_taa_raw)
                    .arg(taa_hp)
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(taa_hc)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&cfg.exposure)
                    .arg(&self.d_g_norm_r[cur]).arg(&self.d_g_spec_alb);
                btaa.launch(grid_pix)?;
                if let Some(ets) = ev_ts {
                    let ete = st.record_event(timing_flag)?;
                    self.last_taa_ms = ets.elapsed_ms(&ete)? as f64;
                }
                return Ok(());
            }
            if cfg.unc_mode >= 13 {
                let (fv, rs, us, _, _, _, _, _) = cam_basis(cam, w, h);
                let (jx, jy) = self.current_frame_jitter(cfg);
                let frozen_null_i: i32 = if cfg.unc_mode == 14 { 1 } else { 0 };
                let (lobe_mode, cap_d, cap_s) = if cfg.unc_mode == 15 {
                    if self.nedo_cfg.lobe_mode == 1 { (0, 2, 2) } else { (1, 2, 0) }
                } else {
                    (self.nedo_cfg.lobe_mode, self.nedo_cfg.cap_d, self.nedo_cfg.cap_s)
                };
                let te = self.nedo_cfg.train_every.max(1);
                let do_train = cfg.unc_mode != 14
                    && has_prev != 0
                    && !cfg.blind_zero
                    && ((self.frame_idx.saturating_sub(1) % te) == 0);
                self.last_nedo_did_train = do_train;
                let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
                let ev_s = if cfg.profile_stages { Some(st.record_event(timing_flag)?) } else { None };
                if do_train {
                    self.run_nedo38_online_train(eng, kernels, &pcam, pjx, pjy, cur, prv, lobe_mode == 1, cap_d, cap_s)?;
                }
                self.run_nedo38_spatial_and_composite(
                    eng, kernels, w, h, cur, prv, fv, rs, us, jx, jy,
                    frozen_null_i, lobe_mode, cap_d, cap_s,
                )?;
                if let Some(es) = ev_s {
                    let ee = st.record_event(timing_flag)?;
                    self.last_solver_ms = es.elapsed_ms(&ee)? as f64;
                }
                std::mem::swap(&mut self.d_kpcn_pack_gb, &mut self.d_nedo_pack_gb_prev);
                std::mem::swap(&mut self.d_kpcn_chat_d, &mut self.d_nedo_chat_d_prev);
                std::mem::swap(&mut self.d_kpcn_chat_s, &mut self.d_nedo_chat_s_prev);

                let (ta, tb) = self.d_taa_hist.split_at_mut(1);
                let (taa_hp, taa_hc) = if cur == 0 { (&tb[0], &mut ta[0]) } else { (&ta[0], &mut tb[0]) };
                let mut btaa = st.launch_builder(&kernels.fn_kpcn_taa_unbiased);
                btaa.arg(&self.d_taa_raw)
                    .arg(taa_hp)
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(taa_hc)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&cfg.exposure)
                    .arg(&self.d_g_norm_r[cur]).arg(&self.d_g_spec_alb);
                btaa.launch(grid_pix)?;
                return Ok(());
            }
            if cfg.unc_mode >= 10 {
                let (fv, rs, us, _, _, _, _, _) = cam_basis(cam, w, h);
                let (jx, jy) = self.current_frame_jitter(cfg);
                let frozen_null_i: i32 = if cfg.unc_mode == 11 { 1 } else { 0 };
                let use_rbar_i: i32 = if cfg.unc_mode == 10 && self.nedo_cfg.node_mode == 0 { 1 } else { 0 };
                let do_train = cfg.unc_mode != 11 && has_prev != 0 && !cfg.blind_zero;
                let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
                let ev_s = if cfg.profile_stages { Some(st.record_event(timing_flag)?) } else { None };
                if do_train {
                    self.run_nedo_online_train(eng, kernels, &pcam, pjx, pjy, cur, prv, use_rbar_i)?;
                }
                self.run_nedo_spatial_and_composite(
                    eng, kernels, w, h, cur, prv, fv, rs, us, jx, jy,
                    cfg.exposure, ext_rgba8_dev_ptr, frozen_null_i, use_rbar_i,
                )?;
                if let Some(es) = ev_s {
                    let ee = st.record_event(timing_flag)?;
                    self.last_solver_ms = es.elapsed_ms(&ee)? as f64;
                }
                // Zero-copy swap current G-buffer / C_hat into prev slots for frame t+1 replay
                std::mem::swap(&mut self.d_kpcn_pack_gb, &mut self.d_nedo_pack_gb_prev);
                std::mem::swap(&mut self.d_kpcn_chat_d, &mut self.d_nedo_chat_d_prev);
                std::mem::swap(&mut self.d_kpcn_chat_s, &mut self.d_nedo_chat_s_prev);

                let (ta, tb) = self.d_taa_hist.split_at_mut(1);
                let (taa_hp, taa_hc) = if cur == 0 { (&tb[0], &mut ta[0]) } else { (&ta[0], &mut tb[0]) };
                let mut btaa = st.launch_builder(&kernels.fn_kpcn_taa_unbiased);
                btaa.arg(&self.d_taa_raw)
                    .arg(taa_hp)
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(taa_hc)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&cfg.exposure)
                    .arg(&self.d_g_norm_r[cur]).arg(&self.d_g_spec_alb);
                btaa.launch(grid_pix)?;
                return Ok(());
            }
            if cfg.unc_mode == 4 || cfg.unc_mode >= 6 {
                let (fv, rs, us, _, _, _, _, _) = cam_basis(cam, w, h);
                let (jx, jy) = self.current_frame_jitter(cfg);
                let timing_flag = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
                let ev_s = if cfg.profile_stages { Some(st.record_event(timing_flag)?) } else { None };
                let grid_tile = LaunchConfig {
                    grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                let (d_in0, d_out0) = split_pair(&mut self.d_kpcn_d_f16, 0);
                let (s_in0, s_out0) = split_pair(&mut self.d_kpcn_s_f16, 0);
                let (_, r_out0) = split_pair(&mut self.d_kpcn_r_f16, 0);
                let _ = (d_in0, s_in0);
                let mut bp0 = st.launch_builder(&kernels.fn_kpcn_p0_tiled);
                bp0.arg(&self.d_kpcn_diff_hist[cur])
                    .arg(&self.d_kpcn_spec_hist[cur])
                    .arg(&self.d_kpcn_dir_hist[cur])
                    .arg(&self.d_kpcn_chat_d)
                    .arg(&self.d_kpcn_chat_s)
                    .arg(&self.d_kpcn_pack_gb)
                    .arg(d_out0).arg(s_out0).arg(r_out0)
                    .arg(&w_i).arg(&h_i).arg(&split_mode_i)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2])
                    .arg(&rs[0]).arg(&rs[1]).arg(&rs[2])
                    .arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bp0.launch(grid_tile)?;

                let (d_in1, d_out1) = split_pair(&mut self.d_kpcn_d_f16, 1);
                let (s_in1, s_out1) = split_pair(&mut self.d_kpcn_s_f16, 1);
                let mut bp1 = st.launch_builder(&kernels.fn_kpcn_p1_packed);
                bp1.arg(d_in1).arg(s_in1)
                    .arg(&self.d_kpcn_pack_gb)
                    .arg(d_out1).arg(s_out1)
                    .arg(&w_i).arg(&h_i)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2])
                    .arg(&rs[0]).arg(&rs[1]).arg(&rs[2])
                    .arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bp1.launch(grid_pix)?;

                let zero_rgba: u64 = 0;
                let mut bp2 = st.launch_builder(&kernels.fn_kpcn_p2_composite);
                bp2.arg(&self.d_kpcn_d_f16[1])
                    .arg(&self.d_kpcn_s_f16[1])
                    .arg(&self.d_kpcn_r_f16[0])
                    .arg(&self.d_vol_shaft)
                    .arg(&self.d_kpcn_pack_gb)
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_kpcn_chat_d)
                    .arg(&self.d_kpcn_chat_s)
                    .arg(&mut self.d_taa_raw)
                    .arg(&zero_rgba)
                    .arg(&w_i).arg(&h_i).arg(&cfg.exposure).arg(&split_mode_i)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2])
                    .arg(&rs[0]).arg(&rs[1]).arg(&rs[2])
                    .arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy)
                    .arg(&use_envbrdf_i);
                bp2.launch(grid_pix)?;
                if let Some(es) = ev_s {
                    let ee = st.record_event(timing_flag)?;
                    self.last_solver_ms = es.elapsed_ms(&ee)? as f64;
                }

                // exp_035a/035b: Karis TAA parity (unc_mode == 4) vs unbiased linear-HDR TAA (unc_mode >= 6).
                let ev_ts = if cfg.profile_stages { Some(st.record_event(timing_flag)?) } else { None };
                let (ta, tb) = self.d_taa_hist.split_at_mut(1);
                let (taa_hp, taa_hc) = if cur == 0 { (&tb[0], &mut ta[0]) } else { (&ta[0], &mut tb[0]) };
                let taa_fn = if cfg.unc_mode >= 6 { &kernels.fn_kpcn_taa_unbiased } else { &kernels.fn_taa_resolve };
                let mut btaa = st.launch_builder(taa_fn);
                btaa.arg(&self.d_taa_raw)
                    .arg(taa_hp)
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(taa_hc)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&cfg.exposure)
                    .arg(&self.d_g_norm_r[cur]).arg(&self.d_g_spec_alb);
                btaa.launch(grid_pix)?;
                if let Some(ets) = ev_ts {
                    let ete = st.record_event(timing_flag)?;
                    self.last_taa_ms = ets.elapsed_ms(&ete)? as f64;
                }
                return Ok(());
            }

            // 5 (legacy). Strictly convex 3-pass cascaded spatial filter (exp_034b: decoupled EMA guide + 3x3 rough-spec!)
            let (p0, p1, p2) = (0i32, 1i32, 2i32);
            let mut bs0 = st.launch_builder(&kernels.fn_kpcn_spatial);
            bs0.arg(&self.d_kpcn_head)
                .arg(&self.d_kpcn_diff_hist[cur])
                .arg(&self.d_kpcn_spec_hist[cur])
                .arg(&self.d_kpcn_dir_hist[cur])
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_mat_id[cur])
                .arg(&mut self.d_pong).arg(&mut self.d_sping).arg(&mut self.d_direct_pong)
                .arg(&w_i).arg(&h_i).arg(&p0).arg(&uniform_null_i)
                .arg(&self.d_kpcn_meta_prev_w)
                .arg(&self.d_diff_raw)
                .arg(&self.d_spec_raw)
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v5_diff_pred_unc)
                .arg(&self.d_v5_spec_pred_unc)
                .arg(&self.d_env)
                .arg(&self.d_kpcn_chat_d)
                .arg(&self.d_kpcn_chat_s)
                .arg(&self.d_spec_hit_t)
                .arg(&split_mode_i).arg(&guide_mode_i);
            bs0.launch(grid_pix)?;

            let mut bs1 = st.launch_builder(&kernels.fn_kpcn_spatial);
            bs1.arg(&self.d_kpcn_head)
                .arg(&self.d_pong).arg(&self.d_sping).arg(&self.d_direct_pong)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_mat_id[cur])
                .arg(&mut self.d_ping).arg(&mut self.d_spong).arg(&mut self.d_direct_ping)
                .arg(&w_i).arg(&h_i).arg(&p1).arg(&uniform_null_i)
                .arg(&self.d_kpcn_meta_prev_w)
                .arg(&self.d_diff_raw)
                .arg(&self.d_spec_raw)
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v5_diff_pred_unc)
                .arg(&self.d_v5_spec_pred_unc)
                .arg(&self.d_env)
                .arg(&self.d_kpcn_chat_d)
                .arg(&self.d_kpcn_chat_s)
                .arg(&self.d_spec_hit_t)
                .arg(&split_mode_i).arg(&guide_mode_i);
            bs1.launch(grid_pix)?;

            let mut bs2 = st.launch_builder(&kernels.fn_kpcn_spatial);
            bs2.arg(&self.d_kpcn_head)
                .arg(&self.d_ping).arg(&self.d_spong).arg(&self.d_direct_ping)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_mat_id[cur])
                .arg(&mut self.d_pong).arg(&mut self.d_sping).arg(&mut self.d_direct_pong)
                .arg(&w_i).arg(&h_i).arg(&p2).arg(&uniform_null_i)
                .arg(&self.d_kpcn_meta_prev_w)
                .arg(&self.d_diff_raw)
                .arg(&self.d_spec_raw)
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_v5_diff_pred_unc)
                .arg(&self.d_v5_spec_pred_unc)
                .arg(&self.d_env)
                .arg(&self.d_kpcn_chat_d)
                .arg(&self.d_kpcn_chat_s)
                .arg(&self.d_spec_hit_t)
                .arg(&split_mode_i).arg(&guide_mode_i);
            bs2.launch(grid_pix)?;

            // 6. Exact albedo remodulation + C_hat add-back (when split_mode==1) + direct + vol + emit
            let mut bcomp = st.launch_builder(&kernels.fn_kpcn_composite);
            let out_rgba_opt: u64 = ext_rgba8_dev_ptr;
            bcomp.arg(&self.d_pong)
                .arg(&self.d_sping)
                .arg(&self.d_direct_pong)
                .arg(&self.d_vol_shaft)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_emit)
                .arg(&mut self.d_out_rgb)
                .arg(&out_rgba_opt)
                .arg(&w_i).arg(&h_i).arg(&cfg.exposure)
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_kpcn_chat_d)
                .arg(&self.d_kpcn_chat_s)
                .arg(&split_mode_i);
            bcomp.launch(grid_pix)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nedo_spatial_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        w: usize,
        h: usize,
        cur: usize,
        prv: usize,
        fv: [f32; 3],
        rs: [f32; 3],
        us: [f32; 3],
        jx: f32,
        jy: f32,
        exposure: f32,
        _ext_rgba8_dev_ptr: u64,
        frozen_null_i: i32,
        use_rbar_i: i32,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let node_mode = self.nedo_cfg.node_mode;
        let cap_mode = self.nedo_cfg.cap_mode;
        let grid_pix = LaunchConfig { grid_dim: (div_ceil(total, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_tile = LaunchConfig { grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
        let zero_u64: u64 = 0;

        fn split_pair<T>(pair: &mut [T; 2], dst: usize) -> (&T, &mut T) {
            let (a, b) = pair.split_at_mut(1);
            if dst == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
        }

        unsafe {
            // Fast sm_86 path: fused WMMA node embed + half4 inline bitwise-symmetric flux (zero c_d/c_s/c_r DRAM buffers!)
            let grid_wmma = LaunchConfig { grid_dim: (div_ceil(total, 64), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            let (vh_p, vh_c) = split_pair(&mut self.d_nedo_var_hist, cur);
            let do_ext_1 = 1i32;
            let do_emb_wmma = if frozen_null_i == 0 && node_mode != 2 { 1i32 } else { 0i32 };
            let (k0, s1, ur0) = (0i32, 1i32, 0i32);
            let mut bp0 = st.launch_builder(&kernels.fn_nedo_wmma_prep_k0);
            bp0.arg(&self.d_nedo_params).arg(&self.d_nedo_w_f16)
                .arg(&self.d_kpcn_diff_hist[cur]).arg(&self.d_kpcn_spec_hist[cur]).arg(&self.d_kpcn_dir_hist[cur])
                .arg(&self.d_kpcn_diff_cur).arg(&self.d_kpcn_spec_cur)
                .arg(&self.d_kpcn_diff_prev_w).arg(&self.d_kpcn_spec_prev_w)
                .arg(&self.d_kpcn_chat_d).arg(&self.d_kpcn_chat_s)
                .arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                .arg(vh_p).arg(vh_c)
                .arg(&mut self.d_nedo_rh_d[0]).arg(&mut self.d_nedo_rh_s[0]).arg(&mut self.d_nedo_rh_r[0])
                .arg(&mut self.d_nedo_h)
                .arg(&w_i).arg(&h_i).arg(&do_ext_1).arg(&do_emb_wmma).arg(&k0).arg(&s1).arg(&ur0)
                .arg(&zero_u64).arg(&zero_u64);
            bp0.launch(grid_wmma)?;

            if frozen_null_i == 0 && node_mode == 2 {
                let mut bh8 = st.launch_builder(&kernels.fn_nedo_h8_embed);
                bh8.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb)
                    .arg(&self.d_kpcn_meta_prev_w).arg(&self.d_nedo_var_hist[prv])
                    .arg(&mut self.d_nedo_h).arg(&w_i).arg(&h_i);
                bh8.launch(grid_pix)?;
            }

            let strides_d = [1i32, 3i32, 7i32];
            let strides_s = [1i32, 2i32, 3i32];

            // Pass k = 0 (18x18 SMEM tile, D/S/R simultaneously)
            if cap_mode == 1 {
                let do_d = 1i32;
                let mut bs0 = st.launch_builder(&kernels.fn_nedo_fast_sum_s);
                bs0.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&mut self.d_nedo_sh_d).arg(&mut self.d_nedo_sh_s).arg(&mut self.d_nedo_sh_r)
                    .arg(&w_i).arg(&h_i).arg(&k0).arg(&s1).arg(&s1).arg(&node_mode).arg(&frozen_null_i).arg(&do_d)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bs0.launch(grid_pix)?;
            }
            {
                let (rd_in, rd_out) = split_pair(&mut self.d_nedo_rh_d, 1);
                let (rs_in, rs_out) = split_pair(&mut self.d_nedo_rh_s, 1);
                let (rr_in, rr_out) = split_pair(&mut self.d_nedo_rh_r, 1);
                let k0_fn = if frozen_null_i != 0 {
                    &kernels.fn_nedo_fast_fused_k0_frz
                } else if node_mode == 2 {
                    &kernels.fn_nedo_fast_fused_k0_h8
                } else {
                    &kernels.fn_nedo_fast_fused_k0_h16
                };
                let mut bk0 = st.launch_builder(k0_fn);
                bk0.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(rd_in).arg(rs_in).arg(rr_in).arg(rd_out).arg(rs_out).arg(rr_out)
                    .arg(&w_i).arg(&h_i).arg(&cap_mode);
                if cap_mode == 1 { bk0.arg(&self.d_nedo_sh_d).arg(&self.d_nedo_sh_s).arg(&self.d_nedo_sh_r); }
                else { bk0.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                bk0.arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bk0.launch(grid_tile)?;
            }

            // Pass k = 1 (diff stride=3, spec stride=2)
            let k1 = 1i32;
            let (sd1, ss1) = (strides_d[1], strides_s[1]);
            if frozen_null_i == 0 && node_mode == 0 {
                let (vh_p, vh_c) = split_pair(&mut self.d_nedo_var_hist, cur);
                let (do_ext_0, do_emb_1) = (0i32, 1i32);
                let mut bp1 = st.launch_builder(&kernels.fn_nedo_wmma_prep_k0);
                bp1.arg(&self.d_nedo_params).arg(&self.d_nedo_w_f16)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(vh_p).arg(vh_c)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&mut self.d_nedo_h)
                    .arg(&w_i).arg(&h_i).arg(&do_ext_0).arg(&do_emb_1).arg(&k1).arg(&sd1).arg(&use_rbar_i)
                    .arg(&self.d_nedo_rh_d[1]).arg(&self.d_nedo_rh_s[1]);
                bp1.launch(grid_wmma)?;
            }
            if cap_mode == 1 {
                let do_d = 0i32;
                let mut bs1 = st.launch_builder(&kernels.fn_nedo_fast_sum_s);
                bs1.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&mut self.d_nedo_sh_d).arg(&mut self.d_nedo_sh_s).arg(&zero_u64)
                    .arg(&w_i).arg(&h_i).arg(&k1).arg(&sd1).arg(&ss1).arg(&node_mode).arg(&frozen_null_i).arg(&do_d)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bs1.launch(grid_pix)?;
            }
            {
                let (rd_in, rd_out) = split_pair(&mut self.d_nedo_rh_d, 0);
                let (rs_in, rs_out) = split_pair(&mut self.d_nedo_rh_s, 0);
                let do_comp_0 = 0i32;
                let mut bk1 = st.launch_builder(&kernels.fn_nedo_fast_fused_k);
                bk1.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(rd_in).arg(rs_in).arg(&zero_u64).arg(rd_out).arg(rs_out)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&w_i).arg(&h_i).arg(&k1).arg(&sd1).arg(&ss1).arg(&node_mode).arg(&cap_mode).arg(&frozen_null_i).arg(&do_comp_0);
                if cap_mode == 1 { bk1.arg(&self.d_nedo_sh_d).arg(&self.d_nedo_sh_s); }
                else { bk1.arg(&zero_u64).arg(&zero_u64); }
                bk1.arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bk1.launch(grid_pix)?;
            }

            // Pass k = 2 (diff stride=7, spec stride=3) fused with Split-Residual composite into d_taa_raw
            let k2 = 2i32;
            let (sd2, ss2) = (strides_d[2], strides_s[2]);
            if frozen_null_i == 0 && node_mode == 0 {
                let (vh_p, vh_c) = split_pair(&mut self.d_nedo_var_hist, cur);
                let (do_ext_0, do_emb_1) = (0i32, 1i32);
                let mut bp2 = st.launch_builder(&kernels.fn_nedo_wmma_prep_k0);
                bp2.arg(&self.d_nedo_params).arg(&self.d_nedo_w_f16)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(vh_p).arg(vh_c)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&mut self.d_nedo_h)
                    .arg(&w_i).arg(&h_i).arg(&do_ext_0).arg(&do_emb_1).arg(&k2).arg(&sd2).arg(&use_rbar_i)
                    .arg(&self.d_nedo_rh_d[0]).arg(&self.d_nedo_rh_s[0]);
                bp2.launch(grid_wmma)?;
            }
            if cap_mode == 1 {
                let do_d = 0i32;
                let mut bs2 = st.launch_builder(&kernels.fn_nedo_fast_sum_s);
                bs2.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&mut self.d_nedo_sh_d).arg(&mut self.d_nedo_sh_s).arg(&zero_u64)
                    .arg(&w_i).arg(&h_i).arg(&k2).arg(&sd2).arg(&ss2).arg(&node_mode).arg(&frozen_null_i).arg(&do_d)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bs2.launch(grid_pix)?;
            }
            {
                let do_comp_1 = 1i32;
                let mut bk2 = st.launch_builder(&kernels.fn_nedo_fast_fused_k);
                bk2.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&self.d_nedo_rh_d[0]).arg(&self.d_nedo_rh_s[0]).arg(&self.d_nedo_rh_r[1])
                    .arg(&zero_u64).arg(&zero_u64)
                    .arg(&self.d_vol_shaft).arg(&self.d_g_diff_alb).arg(&self.d_g_spec_alb).arg(&self.d_g_emit)
                    .arg(&self.d_kpcn_chat_d).arg(&self.d_kpcn_chat_s)
                    .arg(&mut self.d_taa_raw)
                    .arg(&w_i).arg(&h_i).arg(&k2).arg(&sd2).arg(&ss2).arg(&node_mode).arg(&cap_mode).arg(&frozen_null_i).arg(&do_comp_1);
                if cap_mode == 1 { bk2.arg(&self.d_nedo_sh_d).arg(&self.d_nedo_sh_s); }
                else { bk2.arg(&zero_u64).arg(&zero_u64); }
                bk2.arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bk2.launch(grid_pix)?;
            }
        }
        let _ = exposure;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nedo_online_train(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        pcam: &McCamera3D,
        pjx: f32,
        pjy: f32,
        _cur: usize,
        prv: usize,
        use_rbar_i: i32,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        if w < NEDO_TILE_W || h < NEDO_TILE_W {
            return Ok(());
        }
        let n_tiles = self.nedo_cfg.n_tiles.clamp(1, NEDO_MAX_TILES);
        let n_tiles_i = n_tiles as i32;
        let node_mode = self.nedo_cfg.node_mode;
        let cap_mode = self.nedo_cfg.cap_mode;
        let (pfv, prs, pus, _, _, _, _, _) = cam_basis(pcam, w, h);

        // Stratified jittered 32x32 tile origins in frame t-1 coordinates
        let cols = if n_tiles >= 8 { 4 } else { 2 };
        let rows = (n_tiles + cols - 1) / cols;
        let mut txy = vec![0i32; NEDO_MAX_TILES * 2];
        let mut rng = (self.frame_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for t in 0..n_tiles {
            let cx = t % cols;
            let cy = t / cols;
            let x0_min = (cx * w) / cols;
            let x0_max = (((cx + 1) * w) / cols).saturating_sub(NEDO_TILE_W).max(x0_min);
            let y0_min = (cy * h) / rows;
            let y0_max = (((cy + 1) * h) / rows).saturating_sub(NEDO_TILE_W).max(y0_min);
            let rx = if x0_max > x0_min { (next_u64() % ((x0_max - x0_min + 1) as u64)) as usize } else { 0 };
            let ry = if y0_max > y0_min { (next_u64() % ((y0_max - y0_min + 1) as u64)) as usize } else { 0 };
            txy[t * 2] = (x0_min + rx).min(w - NEDO_TILE_W) as i32;
            txy[t * 2 + 1] = (y0_min + ry).min(h - NEDO_TILE_W) as i32;
        }
        st.memcpy_htod(&txy, &mut self.d_nt_tile_xy)?;

        // Clear tile target/gradient accumulators
        st.memset_zeros(&mut self.d_nt_tgt_d)?;
        st.memset_zeros(&mut self.d_nt_tgt_s)?;
        st.memset_zeros(&mut self.d_nt_tgt_r)?;
        st.memset_zeros(&mut self.d_nt_cg_d)?;
        st.memset_zeros(&mut self.d_nt_cg_s)?;
        st.memset_zeros(&mut self.d_nedo_g_params)?;
        st.memset_zeros(&mut self.d_nedo_loss_acc)?;
        for k in 0..4 {
            st.memset_zeros(&mut self.d_nt_grd[k])?;
            st.memset_zeros(&mut self.d_nt_grs[k])?;
        }
        for k in 0..2 { st.memset_zeros(&mut self.d_nt_grr[k])?; }
        for k in 0..3 { st.memset_zeros(&mut self.d_nt_gh[k])?; }

        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let pad_n = n_tiles * NEDO_PAD_AREA;
        let int_n = n_tiles * NEDO_INT_AREA;
        let grid_pix = LaunchConfig { grid_dim: (div_ceil(total, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_pad = LaunchConfig { grid_dim: (div_ceil(pad_n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_int = LaunchConfig { grid_dim: (div_ceil(int_n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let zero_u64: u64 = 0;

        let strides_d = [1i32, 3i32, 7i32];
        let strides_s = [1i32, 2i32, 3i32];

        unsafe {
            // 1. Scatter frame-t unbiased raw targets into frame t-1 tile interior
            let mut bsc = st.launch_builder(&kernels.fn_nedo_tr_scatter);
            bsc.arg(&self.d_nt_tile_xy).arg(&n_tiles_i)
                .arg(&self.d_kpcn_warp_d).arg(&self.d_kpcn_warp_s)
                .arg(&self.d_diff_raw).arg(&self.d_spec_raw).arg(&self.d_direct_diff)
                .arg(&self.d_kpcn_chat_d).arg(&self.d_kpcn_chat_s)
                .arg(&self.d_kpcn_diff_prev_w).arg(&self.d_kpcn_spec_prev_w).arg(&self.d_kpcn_meta_prev_w)
                .arg(&self.d_kpcn_pack_gb).arg(&self.d_nedo_pack_gb_prev)
                .arg(&mut self.d_nt_tgt_d).arg(&mut self.d_nt_tgt_s).arg(&mut self.d_nt_tgt_r)
                .arg(&mut self.d_nt_cg_d).arg(&mut self.d_nt_cg_s)
                .arg(&w_i).arg(&h_i);
            bsc.launch(grid_pix)?;

            // 2. Load strictly frame t-1 inputs into contiguous padded tiles
            let mut bld = st.launch_builder(&kernels.fn_nedo_tr_load);
            bld.arg(&self.d_nt_tile_xy).arg(&n_tiles_i)
                .arg(&self.d_nedo_pack_gb_prev).arg(&self.d_kpcn_meta_hist[prv]).arg(&self.d_nedo_var_hist[prv])
                .arg(&self.d_kpcn_diff_hist[prv]).arg(&self.d_kpcn_spec_hist[prv]).arg(&self.d_kpcn_dir_hist[prv])
                .arg(&self.d_nedo_chat_d_prev).arg(&self.d_nedo_chat_s_prev)
                .arg(&mut self.d_nt_gb).arg(&mut self.d_nt_meta).arg(&mut self.d_nt_var)
                .arg(&mut self.d_nt_rd[0]).arg(&mut self.d_nt_rs[0]).arg(&mut self.d_nt_rr[0])
                .arg(&w_i).arg(&h_i);
            bld.launch(grid_pad)?;

            // 3. Forward pass k = 0, 1, 2
            for k in 0..3usize {
                let k_i = k as i32;
                let sd = strides_d[k];
                let ss = strides_s[k];
                let h_slot = if node_mode == 0 { k } else { 0 };
                if k == 0 || node_mode == 0 {
                    let ur = if k >= 1 { use_rbar_i } else { 0 };
                    let mut bfn = st.launch_builder(&kernels.fn_nedo_tr_fwd_node);
                    bfn.arg(&self.d_nedo_params)
                        .arg(&self.d_nt_gb).arg(&self.d_nt_meta).arg(&self.d_nt_var)
                        .arg(&self.d_nt_rd[k]).arg(&self.d_nt_rs[k])
                        .arg(&mut self.d_nt_x[k]).arg(&mut self.d_nt_z0[k]).arg(&mut self.d_nt_a0[k])
                        .arg(&mut self.d_nt_z1[k]).arg(&mut self.d_nt_a1[k]).arg(&mut self.d_nt_h[k])
                        .arg(&n_tiles_i).arg(&k_i).arg(&sd).arg(&node_mode).arg(&ur);
                    bfn.launch(grid_pad)?;
                }
                {
                    let mut bfe = st.launch_builder(&kernels.fn_nedo_tr_fwd_edges);
                    bfe.arg(&self.d_nedo_params).arg(&self.d_nt_tile_xy)
                        .arg(&self.d_nt_gb).arg(&self.d_nt_meta).arg(&self.d_nt_var)
                        .arg(&self.d_nt_h[h_slot])
                        .arg(&mut self.d_nt_cd_raw[k]).arg(&mut self.d_nt_cs_raw[k]);
                    if k == 0 { bfe.arg(&mut self.d_nt_cr_raw); } else { bfe.arg(&zero_u64); }
                    bfe.arg(&mut self.d_nt_dz_d[k]).arg(&mut self.d_nt_dz_s[k]);
                    if k == 0 { bfe.arg(&mut self.d_nt_dz_r); } else { bfe.arg(&zero_u64); }
                    bfe.arg(&n_tiles_i).arg(&k_i).arg(&sd).arg(&ss).arg(&node_mode).arg(&cap_mode)
                        .arg(&w_i).arg(&h_i)
                        .arg(&pfv[0]).arg(&pfv[1]).arg(&pfv[2])
                        .arg(&prs[0]).arg(&prs[1]).arg(&prs[2])
                        .arg(&pus[0]).arg(&pus[1]).arg(&pus[2])
                        .arg(&pjx).arg(&pjy);
                    bfe.launch(grid_pad)?;
                }
                let do_dir = if k == 0 { 1i32 } else { 0i32 };
                if cap_mode == 1 {
                    let mut bss = st.launch_builder(&kernels.fn_nedo_tr_sum_s);
                    bss.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if k == 0 { bss.arg(&self.d_nt_cr_raw); } else { bss.arg(&zero_u64); }
                    bss.arg(&mut self.d_nt_sd[k]).arg(&mut self.d_nt_ss[k]);
                    if k == 0 { bss.arg(&mut self.d_nt_sr); } else { bss.arg(&zero_u64); }
                    bss.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir);
                    bss.launch(grid_pad)?;
                }
                {
                    let (rd_a, rd_b) = self.d_nt_rd.split_at_mut(k + 1);
                    let (rs_a, rs_b) = self.d_nt_rs.split_at_mut(k + 1);
                    let mut bff = st.launch_builder(&kernels.fn_nedo_tr_fwd_flux);
                    bff.arg(&rd_a[k]).arg(&rs_a[k]);
                    if k == 0 {
                        let (rr_a, rr_b) = self.d_nt_rr.split_at_mut(1);
                        bff.arg(&rr_a[0]);
                        bff.arg(&self.d_nt_cd_raw[0]).arg(&self.d_nt_cs_raw[0]).arg(&self.d_nt_cr_raw);
                        if cap_mode == 1 { bff.arg(&self.d_nt_sd[0]).arg(&self.d_nt_ss[0]).arg(&self.d_nt_sr); }
                        else { bff.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                        bff.arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&mut rr_b[0]);
                    } else {
                        bff.arg(&zero_u64);
                        bff.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]).arg(&zero_u64);
                        if cap_mode == 1 { bff.arg(&self.d_nt_sd[k]).arg(&self.d_nt_ss[k]).arg(&zero_u64); }
                        else { bff.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                        bff.arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&zero_u64);
                    }
                    bff.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_mode);
                    bff.launch(grid_pad)?;
                }
            }

            // 4. Unbiased cross-frame linear-L2 loss & initial adjoints
            let mut bl = st.launch_builder(&kernels.fn_nedo_tr_loss_grad);
            bl.arg(&self.d_nt_rd[3]).arg(&self.d_nt_rs[3]).arg(&self.d_nt_rr[1])
                .arg(&self.d_nt_rd[0]).arg(&self.d_nt_rs[0]).arg(&self.d_nt_rr[0])
                .arg(&self.d_nt_tgt_d).arg(&self.d_nt_tgt_s).arg(&self.d_nt_tgt_r)
                .arg(&self.d_nt_cg_d).arg(&self.d_nt_cg_s)
                .arg(&mut self.d_nt_grd[3]).arg(&mut self.d_nt_grs[3]).arg(&mut self.d_nt_grr[1])
                .arg(&mut self.d_nedo_loss_acc)
                .arg(&n_tiles_i).arg(&self.nedo_cfg.eps);
            bl.launch(grid_int)?;

            // 5. Exact reverse-mode adjoint k = 2, 1, 0
            for k in (0..3usize).rev() {
                let k_i = k as i32;
                let sd = strides_d[k];
                let ss = strides_s[k];
                let do_dir = if k == 0 { 1i32 } else { 0i32 };
                let h_slot = if node_mode == 0 { k } else { 0 };
                {
                    let (grd_a, grd_b) = self.d_nt_grd.split_at_mut(k + 1);
                    let (grs_a, grs_b) = self.d_nt_grs.split_at_mut(k + 1);
                    let (grr_a, grr_b) = self.d_nt_grr.split_at_mut(1);
                    let mut bbf = st.launch_builder(&kernels.fn_nedo_tr_bwd_flux);
                    bbf.arg(&self.d_nt_rd[k]).arg(&self.d_nt_rs[k]);
                    if k == 0 { bbf.arg(&self.d_nt_rr[0]); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&grd_b[0]).arg(&grs_b[0]);
                    if k == 0 { bbf.arg(&grr_b[0]); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if k == 0 { bbf.arg(&self.d_nt_cr_raw); } else { bbf.arg(&zero_u64); }
                    if cap_mode == 1 {
                        bbf.arg(&self.d_nt_sd[k]).arg(&self.d_nt_ss[k]);
                        if k == 0 { bbf.arg(&self.d_nt_sr); } else { bbf.arg(&zero_u64); }
                    } else {
                        bbf.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
                    }
                    bbf.arg(&mut grd_a[k]).arg(&mut grs_a[k]);
                    if k == 0 { bbf.arg(&mut grr_a[0]); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&mut self.d_nt_gcd).arg(&mut self.d_nt_gcs);
                    if k == 0 { bbf.arg(&mut self.d_nt_gcr); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_mode);
                    bbf.launch(grid_pad)?;
                }
                if cap_mode == 1 {
                    st.memset_zeros(&mut self.d_nt_gsd)?;
                    st.memset_zeros(&mut self.d_nt_gss)?;
                    st.memset_zeros(&mut self.d_nt_gsr)?;
                    let mut bbs = st.launch_builder(&kernels.fn_nedo_tr_bwd_symnorm);
                    bbs.arg(&self.d_nt_gcd).arg(&self.d_nt_gcs);
                    if k == 0 { bbs.arg(&self.d_nt_gcr); } else { bbs.arg(&zero_u64); }
                    bbs.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if k == 0 { bbs.arg(&self.d_nt_cr_raw); } else { bbs.arg(&zero_u64); }
                    bbs.arg(&self.d_nt_sd[k]).arg(&self.d_nt_ss[k]);
                    if k == 0 { bbs.arg(&self.d_nt_sr); } else { bbs.arg(&zero_u64); }
                    bbs.arg(&mut self.d_nt_gsd).arg(&mut self.d_nt_gss).arg(&mut self.d_nt_gsr);
                    bbs.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir);
                    bbs.launch(grid_pad)?;
                }
                {
                    let mut bbe = st.launch_builder(&kernels.fn_nedo_tr_bwd_edges);
                    bbe.arg(&self.d_nedo_params).arg(&self.d_nt_tile_xy)
                        .arg(&self.d_nt_gb).arg(&self.d_nt_meta).arg(&self.d_nt_var)
                        .arg(&self.d_nt_h[h_slot])
                        .arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if k == 0 { bbe.arg(&self.d_nt_cr_raw); } else { bbe.arg(&zero_u64); }
                    bbe.arg(&self.d_nt_dz_d[k]).arg(&self.d_nt_dz_s[k]);
                    if k == 0 { bbe.arg(&self.d_nt_dz_r); } else { bbe.arg(&zero_u64); }
                    if cap_mode == 1 {
                        bbe.arg(&self.d_nt_sd[k]).arg(&self.d_nt_ss[k]);
                        if k == 0 { bbe.arg(&self.d_nt_sr); } else { bbe.arg(&zero_u64); }
                    } else {
                        bbe.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
                    }
                    bbe.arg(&self.d_nt_gcd).arg(&self.d_nt_gcs);
                    if k == 0 { bbe.arg(&self.d_nt_gcr); } else { bbe.arg(&zero_u64); }
                    if cap_mode == 1 {
                        bbe.arg(&self.d_nt_gsd).arg(&self.d_nt_gss);
                        if k == 0 { bbe.arg(&self.d_nt_gsr); } else { bbe.arg(&zero_u64); }
                    } else {
                        bbe.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64);
                    }
                    bbe.arg(&mut self.d_nt_gh[h_slot])
                        .arg(&mut self.d_nedo_g_params)
                        .arg(&n_tiles_i).arg(&k_i).arg(&sd).arg(&ss).arg(&node_mode).arg(&cap_mode)
                        .arg(&w_i).arg(&h_i)
                        .arg(&pfv[0]).arg(&pfv[1]).arg(&pfv[2])
                        .arg(&prs[0]).arg(&prs[1]).arg(&prs[2])
                        .arg(&pus[0]).arg(&pus[1]).arg(&pus[2])
                        .arg(&pjx).arg(&pjy);
                    bbe.launch(grid_pad)?;
                }
                if node_mode == 0 {
                    if k >= 1 && use_rbar_i != 0 {
                        let mut bbr = st.launch_builder(&kernels.fn_nedo_tr_bwd_rbar);
                        bbr.arg(&self.d_nedo_params).arg(&self.d_nt_gb)
                            .arg(&self.d_nt_x[k]).arg(&self.d_nt_z0[k]).arg(&self.d_nt_a0[k])
                            .arg(&self.d_nt_z1[k]).arg(&self.d_nt_a1[k]).arg(&self.d_nt_gh[k])
                            .arg(&self.d_nt_rd[k]).arg(&self.d_nt_rs[k])
                            .arg(&mut self.d_nt_grd[k]).arg(&mut self.d_nt_grs[k])
                            .arg(&n_tiles_i).arg(&node_mode);
                        bbr.launch(grid_pad)?;
                    }
                    let mut bbn = st.launch_builder(&kernels.fn_nedo_fast_bwd_node);
                    bbn.arg(&self.d_nedo_params).arg(&self.d_nt_gb)
                        .arg(&self.d_nt_x[k]).arg(&self.d_nt_z0[k]).arg(&self.d_nt_a0[k])
                        .arg(&self.d_nt_z1[k]).arg(&self.d_nt_a1[k]).arg(&self.d_nt_gh[k])
                        .arg(&mut self.d_nedo_g_params)
                        .arg(&n_tiles_i).arg(&node_mode);
                    bbn.launch(grid_pad)?;
                }
            }
            if node_mode != 0 {
                let mut bbn = st.launch_builder(&kernels.fn_nedo_fast_bwd_node);
                bbn.arg(&self.d_nedo_params).arg(&self.d_nt_gb)
                    .arg(&self.d_nt_x[0]).arg(&self.d_nt_z0[0]).arg(&self.d_nt_a0[0])
                    .arg(&self.d_nt_z1[0]).arg(&self.d_nt_a1[0]).arg(&self.d_nt_gh[0])
                    .arg(&mut self.d_nedo_g_params)
                    .arg(&n_tiles_i).arg(&node_mode);
                bbn.launch(grid_pad)?;
            }

            // 6. Single-block Adam update (FP32 master weights, global grad-norm clip, edge weight decay) + FP16 WMMA sync
            self.nedo_adam_step += 1;
            let mut bad = st.launch_builder(&kernels.fn_nedo_adam);
            bad.arg(&mut self.d_nedo_params)
                .arg(&mut self.d_nedo_m)
                .arg(&mut self.d_nedo_v)
                .arg(&self.d_nedo_g_params)
                .arg(&self.d_nedo_loss_acc)
                .arg(&self.nedo_cfg.lr)
                .arg(&self.nedo_cfg.wd_edge)
                .arg(&self.nedo_cfg.max_grad_norm)
                .arg(&self.nedo_adam_step)
                .arg(&node_mode);
            bad.launch(grid_1)?;
            if node_mode != 2 {
                let mut bsf = st.launch_builder(&kernels.fn_nedo_sync_f16);
                bsf.arg(&self.d_nedo_params).arg(&mut self.d_nedo_w_f16);
                bsf.launch(LaunchConfig { grid_dim: (div_ceil(2048, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            }
        }
        Ok(())
    }

    /// Run exact production NeDO CUDA kernels on a synthetic tile to verify Falsifier-5 invariants:
    /// symmetry, discrete max principle, zero-sum conservation, init parity, and central FD gradient parity.
    pub fn nedo_audit_invariants(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cap_mode: i32,
        node_mode: i32,
        use_rbar: bool,
        seed: u64,
    ) -> Result<(f64, f64, f64, f64, f64), DriverError> {
        let st = &eng.stream;
        let w = NEDO_PAD_W;
        let h = NEDO_PAD_W;
        let n = w * h;
        let n_i = 1i32;
        let w_i = w as i32;
        let h_i = h as i32;
        let use_rbar_i = if use_rbar { 1i32 } else { 0i32 };

        let mut rng = seed ^ 0xA5A5_1234_5678_9ABC;
        let mut nf = || -> f32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z & 0xFFFFFF) as f32) / 16777216.0
        };
        let pack_oct = |nx: f32, ny: f32, nz: f32| -> u32 {
            // Exact match to kpcn_pack_oct16 (uint16 SNORM, fixing exp_037 audit mismatch!)
            let l1 = (nx.abs() + ny.abs() + nz.abs()).max(1e-8);
            let (mut ox, mut oy) = (nx / l1, ny / l1);
            if nz < 0.0 {
                let (px, py) = (ox, oy);
                ox = (1.0 - py.abs()) * if px >= 0.0 { 1.0 } else { -1.0 };
                oy = (1.0 - px.abs()) * if py >= 0.0 { 1.0 } else { -1.0 };
            }
            let ix = ((ox.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32768).clamp(0, 65535) as u32;
            let iy = ((oy.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32768).clamp(0, 65535) as u32;
            ix | (iy << 16)
        };
        let f32_to_f16 = |x: f32| -> u16 {
            let bits = x.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = bits & 0x7FFFFF;
            if exp <= 0 { sign }
            else if exp >= 31 { sign | 0x7C00 }
            else { sign | ((exp as u16) << 10) | ((mant >> 13) as u16) }
        };

        let mut gb = vec![0u32; n * 4];
        let mut meta = vec![0.0f32; n * 4];
        let mut var = vec![0u16; n * 2];
        let mut rd0 = vec![0.0f32; n * 4];
        let mut rs0 = vec![0.0f32; n * 4];
        let mut rr0 = vec![0.0f32; n * 4];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let is_sky = x == 0 && y == 0;
                if is_sky {
                    gb[idx * 4] = (-1.0f32).to_bits();
                } else {
                    let t = 2.0 + 0.008 * (x as f32) + 0.005 * (y as f32) + 0.01 * (nf() - 0.5);
                    let nx = 0.08 * (nf() - 0.5);
                    let ny = 0.08 * (nf() - 0.5);
                    let nz = (1.0 - nx * nx - ny * ny).max(0.1).sqrt();
                    let rough = 0.25 + 0.45 * nf();
                    let ht = 1.0 + 2.0 * nf();
                    gb[idx * 4] = t.to_bits();
                    gb[idx * 4 + 1] = pack_oct(nx, ny, nz);
                    gb[idx * 4 + 2] = (f32_to_f16(rough) as u32) | ((f32_to_f16(ht) as u32) << 16);
                    gb[idx * 4 + 3] = if x < 28 { 1 } else { 2 };
                }
                meta[idx * 4] = 4.0 + 6.0 * nf();
                meta[idx * 4 + 1] = 3.0 + 8.0 * nf();
                meta[idx * 4 + 2] = 0.2 + 1.5 * nf();
                meta[idx * 4 + 3] = 0.1 + 1.2 * nf();
                var[idx * 2] = f32_to_f16(0.05 + 0.4 * nf());
                var[idx * 2 + 1] = f32_to_f16(0.05 + 0.6 * nf());
                for c in 0..3 {
                    rd0[idx * 4 + c] = 4.0 * (nf() - 0.5);
                    rs0[idx * 4 + c] = 4.0 * (nf() - 0.5);
                    rr0[idx * 4 + c] = 2.0 * nf();
                }
            }
        }
        let mut tgt_d = vec![0.0f32; NEDO_INT_AREA * 4];
        let mut tgt_s = vec![0.0f32; NEDO_INT_AREA * 4];
        let mut tgt_r = vec![0.0f32; NEDO_INT_AREA * 4];
        let mut cg_d = vec![0.0f32; NEDO_INT_AREA];
        let mut cg_s = vec![0.0f32; NEDO_INT_AREA];
        for i in 0..NEDO_INT_AREA {
            for c in 0..3 {
                tgt_d[i * 4 + c] = 3.0 * (nf() - 0.5);
                tgt_s[i * 4 + c] = 3.0 * (nf() - 0.5);
                tgt_r[i * 4 + c] = 2.0 * nf();
            }
            tgt_d[i * 4 + 3] = 1.0;
            tgt_s[i * 4 + 3] = 1.0;
            tgt_r[i * 4 + 3] = 1.0;
            cg_d[i] = 0.5 + nf();
            cg_s[i] = 0.4 + nf();
        }
        let tile_xy = vec![NEDO_TILE_HALO as i32, NEDO_TILE_HALO as i32];
        let (fv, rs, us) = ([0.0f32, 0.0f32, 1.0f32], [0.5f32, 0.0f32, 0.0f32], [0.0f32, 0.5f32, 0.0f32]);
        let (jx, jy) = (0.0f32, 0.0f32);
        let grid_pad = LaunchConfig { grid_dim: (div_ceil(n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_int = LaunchConfig { grid_dim: (div_ceil(NEDO_INT_AREA, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let zero_u64: u64 = 0;

        let d_gb = st.clone_htod(&gb)?;
        let d_meta = st.clone_htod(&meta)?;
        let d_var = st.clone_htod(&var)?;
        let d_rd0 = st.clone_htod(&rd0)?;
        let d_rs0 = st.clone_htod(&rs0)?;
        let d_rr0 = st.clone_htod(&rr0)?;
        let d_txy = st.clone_htod(&tile_xy)?;
        let d_td = st.clone_htod(&tgt_d)?;
        let d_ts = st.clone_htod(&tgt_s)?;
        let d_tr = st.clone_htod(&tgt_r)?;
        let d_cgd = st.clone_htod(&cg_d)?;
        let d_cgs = st.clone_htod(&cg_s)?;

        // Check init parity (We=0, be=0 => frozen_null=0 matches frozen_null=1 on exact k0_smem + flux_k kernels)
        let d_cd0 = st.alloc_zeros::<f32>(n * 4)?;
        let d_cs0 = st.alloc_zeros::<f32>(n * 4)?;
        let d_cr0 = st.alloc_zeros::<f32>(n * 4)?;
        let d_cd1 = st.alloc_zeros::<f32>(n * 4)?;
        let d_cs1 = st.alloc_zeros::<f32>(n * 4)?;
        let d_cr1 = st.alloc_zeros::<f32>(n * 4)?;
        let d_sd = st.alloc_zeros::<f32>(n)?;
        let d_ss = st.alloc_zeros::<f32>(n)?;
        let d_sr = st.alloc_zeros::<f32>(n)?;
        let d_h_t = st.alloc_zeros::<u16>(n * 16)?;
        let mut d_p = st.alloc_zeros::<f32>(NEDO_MAX_PARAMS)?;
        let mut d_cd0m = d_cd0;
        let mut d_cs0m = d_cs0;
        let mut d_cr0m = d_cr0;
        let mut d_cd1m = d_cd1;
        let mut d_cs1m = d_cs1;
        let mut d_cr1m = d_cr1;
        let mut d_sdm = d_sd;
        let mut d_ssm = d_ss;
        let mut d_srm = d_sr;
        let mut d_htm = d_h_t;
        let grid_tile = LaunchConfig { grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };

        unsafe {
            let mut bi = st.launch_builder(&kernels.fn_nedo_init_params);
            bi.arg(&mut d_p).arg(&seed).arg(&node_mode);
            bi.launch(LaunchConfig { grid_dim: (div_ceil(NEDO_MAX_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
            let (k0, s0, ur0) = (0i32, 1i32, 0i32);
            let mut bn = st.launch_builder(&kernels.fn_nedo_node_embed);
            bn.arg(&d_p).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_rd0).arg(&d_rs0).arg(&mut d_htm)
                .arg(&w_i).arg(&h_i).arg(&k0).arg(&s0).arg(&node_mode).arg(&ur0);
            bn.launch(grid_pad)?;
            let mut f0 = 0i32;
            let mut be0 = st.launch_builder(&kernels.fn_nedo_edges_k0_smem);
            be0.arg(&d_p).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_htm)
                .arg(&mut d_cd0m).arg(&mut d_cs0m).arg(&mut d_cr0m)
                .arg(&w_i).arg(&h_i).arg(&node_mode).arg(&cap_mode).arg(&f0)
                .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
            be0.launch(grid_tile)?;
            f0 = 1;
            let mut be1 = st.launch_builder(&kernels.fn_nedo_edges_k0_smem);
            be1.arg(&d_p).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_htm)
                .arg(&mut d_cd1m).arg(&mut d_cs1m).arg(&mut d_cr1m)
                .arg(&w_i).arg(&h_i).arg(&node_mode).arg(&cap_mode).arg(&f0)
                .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
            be1.launch(grid_tile)?;
        }
        let c0 = st.clone_dtoh(&d_cd0m)?;
        let c1 = st.clone_dtoh(&d_cd1m)?;
        let mut init_parity_err = 0.0f64;
        for i in 0..c0.len() {
            init_parity_err = init_parity_err.max((c0[i] - c1[i]).abs() as f64);
        }

        // Now randomize We/be to nonzero values for strict symmetry, max-principle, conservation, and FD gradient checks!
        let mut p_host = st.clone_dtoh(&d_p)?;
        let (off_we, p_tot) = if node_mode == 2 { (1208usize, 1283usize) } else { (2128usize, 2251usize) };
        for i in off_we..p_tot {
            p_host[i] = 0.8 * (nf() - 0.5);
        }
        st.memcpy_htod(&p_host, &mut d_p)?;

        // Check max principle, zero-sum conservation, and edge-weight symmetry across k=0 (s=1) with randomized We/be
        let mut d_rd1 = st.alloc_zeros::<f32>(n * 4)?;
        let mut d_rs1 = st.alloc_zeros::<f32>(n * 4)?;
        let mut d_rr1 = st.alloc_zeros::<f32>(n * 4)?;
        unsafe {
            let (k0, s0, ur0) = (0i32, 1i32, 0i32);
            let mut bn = st.launch_builder(&kernels.fn_nedo_node_embed);
            bn.arg(&d_p).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_rd0).arg(&d_rs0).arg(&mut d_htm)
                .arg(&w_i).arg(&h_i).arg(&k0).arg(&s0).arg(&node_mode).arg(&ur0);
            bn.launch(grid_pad)?;
            let f0 = 0i32;
            let mut be = st.launch_builder(&kernels.fn_nedo_edges_k0_smem);
            be.arg(&d_p).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_htm)
                .arg(&mut d_cd0m).arg(&mut d_cs0m).arg(&mut d_cr0m)
                .arg(&w_i).arg(&h_i).arg(&node_mode).arg(&cap_mode).arg(&f0)
                .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
            be.launch(grid_tile)?;
            if cap_mode == 1 {
                let (s1, do_d) = (1i32, 1i32);
                let mut bs = st.launch_builder(&kernels.fn_nedo_sum_s_k);
                bs.arg(&d_cd0m).arg(&d_cs0m).arg(&d_cr0m)
                    .arg(&mut d_sdm).arg(&mut d_ssm).arg(&mut d_srm)
                    .arg(&w_i).arg(&h_i).arg(&s1).arg(&s1).arg(&do_d);
                bs.launch(grid_pad)?;
            }
            let (s1, do_d) = (1i32, 1i32);
            let mut bf = st.launch_builder(&kernels.fn_nedo_flux_k);
            bf.arg(&d_rd0).arg(&d_rs0).arg(&d_rr0)
                .arg(&d_cd0m).arg(&d_cs0m).arg(&d_cr0m)
                .arg(&d_sdm).arg(&d_ssm).arg(&d_srm)
                .arg(&mut d_rd1).arg(&mut d_rs1).arg(&mut d_rr1)
                .arg(&w_i).arg(&h_i).arg(&s1).arg(&s1).arg(&do_d).arg(&cap_mode);
            bf.launch(grid_pad)?;
        }
        let rd1_h = st.clone_dtoh(&d_rd1)?;
        let cd_h = st.clone_dtoh(&d_cd0m)?;
        let s_h = st.clone_dtoh(&d_sdm)?;
        let mut sym_err = 0.0f64;
        let mut max_prin_viol = 0.0f64;
        let (mut sum0, mut sum1, mut sum_abs) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for c in 0..3 {
                    sum0[c] += rd0[p * 4 + c] as f64;
                    sum1[c] += rd1_h[p * 4 + c] as f64;
                    sum_abs[c] += (rd0[p * 4 + c] as f64).abs();
                    let mut lo = rd0[p * 4 + c];
                    let mut hi = lo;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let nx = x as i32 + dx;
                            let ny = y as i32 + dy;
                            if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                                let v = rd0[(ny as usize * w + nx as usize) * 4 + c];
                                lo = lo.min(v); hi = hi.max(v);
                            }
                        }
                    }
                    let o = rd1_h[p * 4 + c];
                    if o < lo { max_prin_viol = max_prin_viol.max((lo - o) as f64); }
                    if o > hi { max_prin_viol = max_prin_viol.max((o - hi) as f64); }
                }
                // Check normalized c_pq == c_qp explicitly on all 4 forward edges
                let offs = [(1i32, 0i32), (0, 1), (1, 1), (1, -1)];
                for e in 0..4 {
                    let nx = x as i32 + offs[e].0;
                    let ny = y as i32 + offs[e].1;
                    if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                        let q = ny as usize * w + nx as usize;
                        let craw = cd_h[p * 4 + e];
                        let mpq = if cap_mode == 1 { 1.0f32.max(s_h[p].max(s_h[q])) } else { 1.0 };
                        let cpq = craw / mpq;
                        let cqp = craw / (if cap_mode == 1 { 1.0f32.max(s_h[q].max(s_h[p])) } else { 1.0 });
                        sym_err = sym_err.max((cpq - cqp).abs() as f64);
                    }
                }
            }
        }
        let mut cons_err = 0.0f64;
        for c in 0..3 {
            cons_err = cons_err.max((sum1[c] - sum0[c]).abs() / sum_abs[c].max(1e-6));
        }

        // Helper closure: evaluate exact forward loss + optional backward gradient on the 56x56 synthetic tile
        let strides_d = [1i32, 3i32, 7i32];
        let strides_s = [1i32, 2i32, 3i32];
        let eps_loss = 0.05f32;
        let eval_tile = |ws: &mut CudaAaaGiWorkspace, params_in: &[f32], want_grad: bool| -> Result<(f64, Vec<f32>), DriverError> {
            st.memcpy_htod(params_in, &mut ws.d_nedo_params)?;
            st.memcpy_htod(&rd0, &mut ws.d_nt_rd[0])?;
            st.memcpy_htod(&rs0, &mut ws.d_nt_rs[0])?;
            st.memcpy_htod(&rr0, &mut ws.d_nt_rr[0])?;
            st.memset_zeros(&mut ws.d_nedo_loss_acc)?;
            if want_grad {
                st.memset_zeros(&mut ws.d_nedo_g_params)?;
                for k in 0..4 { st.memset_zeros(&mut ws.d_nt_grd[k])?; st.memset_zeros(&mut ws.d_nt_grs[k])?; }
                for k in 0..2 { st.memset_zeros(&mut ws.d_nt_grr[k])?; }
                for k in 0..3 { st.memset_zeros(&mut ws.d_nt_gh[k])?; }
            }
            unsafe {
                for k in 0..3usize {
                    let (k_i, sd, ss) = (k as i32, strides_d[k], strides_s[k]);
                    let h_slot = if node_mode == 0 { k } else { 0 };
                    let do_dir = if k == 0 { 1i32 } else { 0i32 };
                    if k == 0 || node_mode == 0 {
                        let ur = if k >= 1 { use_rbar_i } else { 0 };
                        let mut bfn = st.launch_builder(&kernels.fn_nedo_tr_fwd_node);
                        bfn.arg(&ws.d_nedo_params).arg(&d_gb).arg(&d_meta).arg(&d_var)
                            .arg(&ws.d_nt_rd[k]).arg(&ws.d_nt_rs[k])
                            .arg(&mut ws.d_nt_x[k]).arg(&mut ws.d_nt_z0[k]).arg(&mut ws.d_nt_a0[k])
                            .arg(&mut ws.d_nt_z1[k]).arg(&mut ws.d_nt_a1[k]).arg(&mut ws.d_nt_h[k])
                            .arg(&n_i).arg(&k_i).arg(&sd).arg(&node_mode).arg(&ur);
                        bfn.launch(grid_pad)?;
                    }
                    {
                        let mut bfe = st.launch_builder(&kernels.fn_nedo_tr_fwd_edges);
                        bfe.arg(&ws.d_nedo_params).arg(&d_txy).arg(&d_gb).arg(&d_meta).arg(&d_var)
                            .arg(&ws.d_nt_h[h_slot])
                            .arg(&mut ws.d_nt_cd_raw[k]).arg(&mut ws.d_nt_cs_raw[k]);
                        if k == 0 { bfe.arg(&mut ws.d_nt_cr_raw); } else { bfe.arg(&zero_u64); }
                        bfe.arg(&mut ws.d_nt_dz_d[k]).arg(&mut ws.d_nt_dz_s[k]);
                        if k == 0 { bfe.arg(&mut ws.d_nt_dz_r); } else { bfe.arg(&zero_u64); }
                        bfe.arg(&n_i).arg(&k_i).arg(&sd).arg(&ss).arg(&node_mode).arg(&cap_mode)
                            .arg(&w_i).arg(&h_i)
                            .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
                        bfe.launch(grid_pad)?;
                    }
                    if cap_mode == 1 {
                        let mut bss = st.launch_builder(&kernels.fn_nedo_tr_sum_s);
                        bss.arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                        if k == 0 { bss.arg(&ws.d_nt_cr_raw); } else { bss.arg(&zero_u64); }
                        bss.arg(&mut ws.d_nt_sd[k]).arg(&mut ws.d_nt_ss[k]);
                        if k == 0 { bss.arg(&mut ws.d_nt_sr); } else { bss.arg(&zero_u64); }
                        bss.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir);
                        bss.launch(grid_pad)?;
                    }
                    {
                        let (rd_a, rd_b) = ws.d_nt_rd.split_at_mut(k + 1);
                        let (rs_a, rs_b) = ws.d_nt_rs.split_at_mut(k + 1);
                        let mut bff = st.launch_builder(&kernels.fn_nedo_tr_fwd_flux);
                        bff.arg(&rd_a[k]).arg(&rs_a[k]);
                        if k == 0 {
                            let (rr_a, rr_b) = ws.d_nt_rr.split_at_mut(1);
                            bff.arg(&rr_a[0]).arg(&ws.d_nt_cd_raw[0]).arg(&ws.d_nt_cs_raw[0]).arg(&ws.d_nt_cr_raw);
                            if cap_mode == 1 { bff.arg(&ws.d_nt_sd[0]).arg(&ws.d_nt_ss[0]).arg(&ws.d_nt_sr); }
                            else { bff.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                            bff.arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&mut rr_b[0]);
                        } else {
                            bff.arg(&zero_u64).arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]).arg(&zero_u64);
                            if cap_mode == 1 { bff.arg(&ws.d_nt_sd[k]).arg(&ws.d_nt_ss[k]).arg(&zero_u64); }
                            else { bff.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                            bff.arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&zero_u64);
                        }
                        bff.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_mode);
                        bff.launch(grid_pad)?;
                    }
                }
                let mut bl = st.launch_builder(&kernels.fn_nedo_tr_loss_grad);
                bl.arg(&ws.d_nt_rd[3]).arg(&ws.d_nt_rs[3]).arg(&ws.d_nt_rr[1])
                    .arg(&ws.d_nt_rd[0]).arg(&ws.d_nt_rs[0]).arg(&ws.d_nt_rr[0])
                    .arg(&d_td).arg(&d_ts).arg(&d_tr).arg(&d_cgd).arg(&d_cgs)
                    .arg(&mut ws.d_nt_grd[3]).arg(&mut ws.d_nt_grs[3]).arg(&mut ws.d_nt_grr[1])
                    .arg(&mut ws.d_nedo_loss_acc).arg(&n_i).arg(&eps_loss);
                bl.launch(grid_int)?;

                if want_grad {
                    for k in (0..3usize).rev() {
                        let (k_i, sd, ss) = (k as i32, strides_d[k], strides_s[k]);
                        let do_dir = if k == 0 { 1i32 } else { 0i32 };
                        let h_slot = if node_mode == 0 { k } else { 0 };
                        {
                            let (grd_a, grd_b) = ws.d_nt_grd.split_at_mut(k + 1);
                            let (grs_a, grs_b) = ws.d_nt_grs.split_at_mut(k + 1);
                            let (grr_a, grr_b) = ws.d_nt_grr.split_at_mut(1);
                            let mut bbf = st.launch_builder(&kernels.fn_nedo_tr_bwd_flux);
                            bbf.arg(&ws.d_nt_rd[k]).arg(&ws.d_nt_rs[k]);
                            if k == 0 { bbf.arg(&ws.d_nt_rr[0]); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&grd_b[0]).arg(&grs_b[0]);
                            if k == 0 { bbf.arg(&grr_b[0]); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                            if k == 0 { bbf.arg(&ws.d_nt_cr_raw); } else { bbf.arg(&zero_u64); }
                            if cap_mode == 1 {
                                bbf.arg(&ws.d_nt_sd[k]).arg(&ws.d_nt_ss[k]);
                                if k == 0 { bbf.arg(&ws.d_nt_sr); } else { bbf.arg(&zero_u64); }
                            } else { bbf.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                            bbf.arg(&mut grd_a[k]).arg(&mut grs_a[k]);
                            if k == 0 { bbf.arg(&mut grr_a[0]); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&mut ws.d_nt_gcd).arg(&mut ws.d_nt_gcs);
                            if k == 0 { bbf.arg(&mut ws.d_nt_gcr); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_mode);
                            bbf.launch(grid_pad)?;
                        }
                        if cap_mode == 1 {
                            st.memset_zeros(&mut ws.d_nt_gsd)?;
                            st.memset_zeros(&mut ws.d_nt_gss)?;
                            st.memset_zeros(&mut ws.d_nt_gsr)?;
                            let mut bbs = st.launch_builder(&kernels.fn_nedo_tr_bwd_symnorm);
                            bbs.arg(&ws.d_nt_gcd).arg(&ws.d_nt_gcs);
                            if k == 0 { bbs.arg(&ws.d_nt_gcr); } else { bbs.arg(&zero_u64); }
                            bbs.arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                            if k == 0 { bbs.arg(&ws.d_nt_cr_raw); } else { bbs.arg(&zero_u64); }
                            bbs.arg(&ws.d_nt_sd[k]).arg(&ws.d_nt_ss[k]);
                            if k == 0 { bbs.arg(&ws.d_nt_sr); } else { bbs.arg(&zero_u64); }
                            bbs.arg(&mut ws.d_nt_gsd).arg(&mut ws.d_nt_gss).arg(&mut ws.d_nt_gsr);
                            bbs.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir);
                            bbs.launch(grid_pad)?;
                        }
                        {
                            let mut bbe = st.launch_builder(&kernels.fn_nedo_tr_bwd_edges);
                            bbe.arg(&ws.d_nedo_params).arg(&d_txy).arg(&d_gb).arg(&d_meta).arg(&d_var)
                                .arg(&ws.d_nt_h[h_slot])
                                .arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                            if k == 0 { bbe.arg(&ws.d_nt_cr_raw); } else { bbe.arg(&zero_u64); }
                            bbe.arg(&ws.d_nt_dz_d[k]).arg(&ws.d_nt_dz_s[k]);
                            if k == 0 { bbe.arg(&ws.d_nt_dz_r); } else { bbe.arg(&zero_u64); }
                            if cap_mode == 1 {
                                bbe.arg(&ws.d_nt_sd[k]).arg(&ws.d_nt_ss[k]);
                                if k == 0 { bbe.arg(&ws.d_nt_sr); } else { bbe.arg(&zero_u64); }
                            } else { bbe.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                            bbe.arg(&ws.d_nt_gcd).arg(&ws.d_nt_gcs);
                            if k == 0 { bbe.arg(&ws.d_nt_gcr); } else { bbe.arg(&zero_u64); }
                            if cap_mode == 1 {
                                bbe.arg(&ws.d_nt_gsd).arg(&ws.d_nt_gss);
                                if k == 0 { bbe.arg(&ws.d_nt_gsr); } else { bbe.arg(&zero_u64); }
                            } else { bbe.arg(&zero_u64).arg(&zero_u64).arg(&zero_u64); }
                            bbe.arg(&mut ws.d_nt_gh[h_slot]).arg(&mut ws.d_nedo_g_params)
                                .arg(&n_i).arg(&k_i).arg(&sd).arg(&ss).arg(&node_mode).arg(&cap_mode)
                                .arg(&w_i).arg(&h_i)
                                .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
                            bbe.launch(grid_pad)?;
                        }
                        if node_mode == 0 {
                            if k >= 1 && use_rbar_i != 0 {
                                let mut bbr = st.launch_builder(&kernels.fn_nedo_tr_bwd_rbar);
                                bbr.arg(&ws.d_nedo_params).arg(&d_gb)
                                    .arg(&ws.d_nt_x[k]).arg(&ws.d_nt_z0[k]).arg(&ws.d_nt_a0[k])
                                    .arg(&ws.d_nt_z1[k]).arg(&ws.d_nt_a1[k]).arg(&ws.d_nt_gh[k])
                                    .arg(&ws.d_nt_rd[k]).arg(&ws.d_nt_rs[k])
                                    .arg(&mut ws.d_nt_grd[k]).arg(&mut ws.d_nt_grs[k])
                                    .arg(&n_i).arg(&node_mode);
                                bbr.launch(grid_pad)?;
                            }
                            let mut bbn = st.launch_builder(&kernels.fn_nedo_tr_bwd_node);
                            bbn.arg(&ws.d_nedo_params).arg(&d_gb)
                                .arg(&ws.d_nt_x[k]).arg(&ws.d_nt_z0[k]).arg(&ws.d_nt_a0[k])
                                .arg(&ws.d_nt_z1[k]).arg(&ws.d_nt_a1[k]).arg(&ws.d_nt_gh[k])
                                .arg(&mut ws.d_nedo_g_params).arg(&n_i).arg(&node_mode);
                            bbn.launch(grid_pad)?;
                        }
                    }
                    if node_mode != 0 {
                        let mut bbn = st.launch_builder(&kernels.fn_nedo_tr_bwd_node);
                        bbn.arg(&ws.d_nedo_params).arg(&d_gb)
                            .arg(&ws.d_nt_x[0]).arg(&ws.d_nt_z0[0]).arg(&ws.d_nt_a0[0])
                            .arg(&ws.d_nt_z1[0]).arg(&ws.d_nt_a1[0]).arg(&ws.d_nt_gh[0])
                            .arg(&mut ws.d_nedo_g_params).arg(&n_i).arg(&node_mode);
                        bbn.launch(grid_pad)?;
                    }
                }
            }
            let la = st.clone_dtoh(&ws.d_nedo_loss_acc)?;
            let mut loss_f64 = la[0] as f64;
            if !want_grad {
                // Recompute loss in exact f64 on host to avoid FP32 atomicAdd rounding noise in central FD!
                let rd_f = st.clone_dtoh(&ws.d_nt_rd[3])?;
                let rs_f = st.clone_dtoh(&ws.d_nt_rs[3])?;
                let rr_f = st.clone_dtoh(&ws.d_nt_rr[1])?;
                let inv_n = 1.0f64 / (NEDO_INT_AREA as f64);
                let luma = |x: f32, y: f32, z: f32| -> f64 {
                    0.2126 * (x as f64) + 0.7152 * (y as f64) + 0.0722 * (z as f64)
                };
                let mut acc = 0.0f64;
                for i in 0..NEDO_INT_AREA {
                    let iy = i / NEDO_TILE_W;
                    let ix = i - iy * NEDO_TILE_W;
                    let pidx = (iy + NEDO_TILE_HALO) * NEDO_PAD_W + (ix + NEDO_TILE_HALO);
                    let d_den = (cg_d[i] as f64 + luma(rd0[pidx * 4], rd0[pidx * 4 + 1], rd0[pidx * 4 + 2]).abs() + eps_loss as f64).max(eps_loss as f64);
                    let s_den = (cg_s[i] as f64 + luma(rs0[pidx * 4], rs0[pidx * 4 + 1], rs0[pidx * 4 + 2]).abs() + eps_loss as f64).max(eps_loss as f64);
                    let r_den = (luma(rr0[pidx * 4], rr0[pidx * 4 + 1], rr0[pidx * 4 + 2]).abs() + eps_loss as f64).max(eps_loss as f64);
                    let mut ld = 0.0; let mut ls = 0.0; let mut lr = 0.0;
                    for c in 0..3 {
                        let ed = rd_f[pidx * 4 + c] as f64 - tgt_d[i * 4 + c] as f64;
                        let es = rs_f[pidx * 4 + c] as f64 - tgt_s[i * 4 + c] as f64;
                        let er = rr_f[pidx * 4 + c] as f64 - tgt_r[i * 4 + c] as f64;
                        ld += ed * ed; ls += es * es; lr += er * er;
                    }
                    acc += ld / (d_den * d_den) + ls / (s_den * s_den) + lr / (r_den * r_den);
                }
                loss_f64 = acc * inv_n;
            }
            let g = if want_grad { st.clone_dtoh(&ws.d_nedo_g_params)? } else { Vec::new() };
            Ok((loss_f64, g))
        };

        let (_, g_ana) = eval_tile(self, &p_host, true)?;
        // Central finite-difference check across all layers (W0, b0, W1, b1, W2, b2, We, be)
        let probe_idxs: Vec<usize> = if node_mode == 2 {
            vec![5, 200, 390, 500, 965, 1050, 1200, 1210, 1225, 1245, 1270, 1280, 1281, 1282]
        } else {
            vec![7, 300, 520, 900, 1580, 1750, 2120, 2130, 2150, 2180, 2220, 2248, 2249, 2250]
        };
        // Optimal FP32 central-difference step size: cbrt(f32::EPSILON) ~= 4.92e-3
        let eps_fd = 5e-3f32;
        let mut max_rel_fd = 0.0f64;
        for &pi in &probe_idxs {
            let mut pp = p_host.clone();
            pp[pi] += eps_fd;
            let (lp, _) = eval_tile(self, &pp, false)?;
            pp[pi] = p_host[pi] - eps_fd;
            let (lm, _) = eval_tile(self, &pp, false)?;
            let g_fd = (lp - lm) / (2.0 * eps_fd as f64);
            let ga = g_ana[pi] as f64;
            let rel = (ga - g_fd).abs() / (ga.abs().max(g_fd.abs()).max(1e-4));
            if rel > max_rel_fd {
                max_rel_fd = rel;
            }
        }
        // Note: restore clean initialized params for self
        self.configure_nedo(eng, kernels, self.nedo_cfg, seed)?;
        Ok((sym_err, max_prin_viol, cons_err, init_parity_err, max_rel_fd))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nedo38_spatial_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        w: usize,
        h: usize,
        cur: usize,
        prv: usize,
        fv: [f32; 3],
        rs: [f32; 3],
        us: [f32; 3],
        jx: f32,
        jy: f32,
        frozen_null_i: i32,
        lobe_mode: i32,
        cap_d: i32,
        cap_s: i32,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let grid_pix = LaunchConfig { grid_dim: (div_ceil(total, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_tile = LaunchConfig { grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
        let zero_u64: u64 = 0;

        fn split_pair<T>(pair: &mut [T; 2], dst: usize) -> (&T, &mut T) {
            let (a, b) = pair.split_at_mut(1);
            if dst == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
        }

        let need_d_sum = lobe_mode == 0 && cap_d >= 1;
        let need_s_sum = cap_s >= 1;
        let need_any_sum = need_d_sum || need_s_sum;
        let k0 = 0i32;
        let s1 = 1i32;

        unsafe {
            // 1. Fused R^(0) extraction + var_hist[cur] update + optional vectorized H8 node embed (1 single pass!)
            let (vh_p, vh_c) = split_pair(&mut self.d_nedo_var_hist, cur);
            let prep_fn = if frozen_null_i != 0 { &kernels.fn_nedo38_prep_r0_only } else { &kernels.fn_nedo38_prep_and_h8 };
            let mut bp0 = st.launch_builder(prep_fn);
            bp0.arg(&self.d_nedo_params)
                .arg(&self.d_kpcn_diff_hist[cur]).arg(&self.d_kpcn_spec_hist[cur]).arg(&self.d_kpcn_dir_hist[cur])
                .arg(&self.d_kpcn_diff_cur).arg(&self.d_kpcn_spec_cur)
                .arg(&self.d_kpcn_diff_prev_w).arg(&self.d_kpcn_spec_prev_w)
                .arg(&self.d_kpcn_chat_d).arg(&self.d_kpcn_chat_s)
                .arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                .arg(vh_p).arg(vh_c)
                .arg(&mut self.d_nedo_rh_d[0]).arg(&mut self.d_nedo_rh_s[0]).arg(&mut self.d_nedo_rh_r[0])
                .arg(&mut self.d_nedo_h)
                .arg(&w_i).arg(&h_i);
            bp0.launch(grid_pix)?;

            let strides_d = [1i32, 3i32, 7i32];
            let strides_s = [1i32, 2i32, 3i32];

            // Pass k = 0
            if need_any_sum {
                let do_d = 1i32;
                let mut bs0 = st.launch_builder(&kernels.fn_nedo38_sum_s);
                bs0.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&mut self.d_nedo_sh_d).arg(&mut self.d_nedo_sh_s).arg(&mut self.d_nedo_sh_r)
                    .arg(&w_i).arg(&h_i).arg(&k0).arg(&s1).arg(&s1)
                    .arg(&lobe_mode).arg(&cap_d).arg(&cap_s).arg(&frozen_null_i).arg(&do_d)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bs0.launch(grid_pix)?;
            }
            {
                let (rd_in, rd_out) = split_pair(&mut self.d_nedo_rh_d, 1);
                let (rs_in, rs_out) = split_pair(&mut self.d_nedo_rh_s, 1);
                let (rr_in, rr_out) = split_pair(&mut self.d_nedo_rh_r, 1);
                let k0_fn = if frozen_null_i != 0 { &kernels.fn_nedo38_fused_k0_frz } else { &kernels.fn_nedo38_fused_k0_h8 };
                let mut bk0 = st.launch_builder(k0_fn);
                bk0.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(rd_in).arg(rs_in).arg(rr_in).arg(rd_out).arg(rs_out).arg(rr_out)
                    .arg(&w_i).arg(&h_i).arg(&lobe_mode).arg(&cap_d).arg(&cap_s);
                if need_d_sum { bk0.arg(&self.d_nedo_sh_d); } else { bk0.arg(&zero_u64); }
                if need_s_sum { bk0.arg(&self.d_nedo_sh_s); } else { bk0.arg(&zero_u64); }
                if need_d_sum { bk0.arg(&self.d_nedo_sh_r); } else { bk0.arg(&zero_u64); }
                bk0.arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bk0.launch(grid_tile)?;
            }

            // Pass k = 1
            let (k1, sd1, ss1) = (1i32, strides_d[1], strides_s[1]);
            if need_any_sum {
                let do_d = 0i32;
                let mut bs1 = st.launch_builder(&kernels.fn_nedo38_sum_s);
                bs1.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&mut self.d_nedo_sh_d).arg(&mut self.d_nedo_sh_s).arg(&zero_u64)
                    .arg(&w_i).arg(&h_i).arg(&k1).arg(&sd1).arg(&ss1)
                    .arg(&lobe_mode).arg(&cap_d).arg(&cap_s).arg(&frozen_null_i).arg(&do_d)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bs1.launch(grid_pix)?;
            }
            {
                let (rd_in, rd_out) = split_pair(&mut self.d_nedo_rh_d, 0);
                let (rs_in, rs_out) = split_pair(&mut self.d_nedo_rh_s, 0);
                let do_comp_0 = 0i32;
                let mut bk1 = st.launch_builder(&kernels.fn_nedo38_fused_k);
                bk1.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(rd_in).arg(rs_in).arg(&zero_u64).arg(rd_out).arg(rs_out)
                    .arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64).arg(&zero_u64)
                    .arg(&w_i).arg(&h_i).arg(&k1).arg(&sd1).arg(&ss1)
                    .arg(&lobe_mode).arg(&cap_d).arg(&cap_s).arg(&frozen_null_i).arg(&do_comp_0);
                if need_d_sum { bk1.arg(&self.d_nedo_sh_d); } else { bk1.arg(&zero_u64); }
                if need_s_sum { bk1.arg(&self.d_nedo_sh_s); } else { bk1.arg(&zero_u64); }
                bk1.arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bk1.launch(grid_pix)?;
            }

            // Pass k = 2 fused with Split-Residual composite
            let (k2, sd2, ss2) = (2i32, strides_d[2], strides_s[2]);
            if need_any_sum {
                let do_d = 0i32;
                let mut bs2 = st.launch_builder(&kernels.fn_nedo38_sum_s);
                bs2.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&mut self.d_nedo_sh_d).arg(&mut self.d_nedo_sh_s).arg(&zero_u64)
                    .arg(&w_i).arg(&h_i).arg(&k2).arg(&sd2).arg(&ss2)
                    .arg(&lobe_mode).arg(&cap_d).arg(&cap_s).arg(&frozen_null_i).arg(&do_d)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bs2.launch(grid_pix)?;
            }
            {
                let do_comp_1 = 1i32;
                let mut bk2 = st.launch_builder(&kernels.fn_nedo38_fused_k);
                bk2.arg(&self.d_nedo_params).arg(&self.d_kpcn_pack_gb).arg(&self.d_kpcn_meta_prev_w)
                    .arg(&self.d_nedo_var_hist[prv]).arg(&self.d_nedo_h)
                    .arg(&self.d_nedo_rh_d[0]).arg(&self.d_nedo_rh_s[0]).arg(&self.d_nedo_rh_r[1])
                    .arg(&zero_u64).arg(&zero_u64)
                    .arg(&self.d_vol_shaft).arg(&self.d_g_diff_alb).arg(&self.d_g_spec_alb).arg(&self.d_g_emit)
                    .arg(&self.d_kpcn_chat_d).arg(&self.d_kpcn_chat_s)
                    .arg(&mut self.d_taa_raw)
                    .arg(&w_i).arg(&h_i).arg(&k2).arg(&sd2).arg(&ss2)
                    .arg(&lobe_mode).arg(&cap_d).arg(&cap_s).arg(&frozen_null_i).arg(&do_comp_1);
                if need_d_sum { bk2.arg(&self.d_nedo_sh_d); } else { bk2.arg(&zero_u64); }
                if need_s_sum { bk2.arg(&self.d_nedo_sh_s); } else { bk2.arg(&zero_u64); }
                bk2.arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2])
                    .arg(&jx).arg(&jy);
                bk2.launch(grid_pix)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_nedo38_online_train(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        pcam: &McCamera3D,
        pjx: f32,
        pjy: f32,
        _cur: usize,
        prv: usize,
        spec_only: bool,
        cap_d: i32,
        cap_s: i32,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        if w < NEDO_TILE_W || h < NEDO_TILE_W {
            return Ok(());
        }
        let n_tiles = self.nedo_cfg.n_tiles.clamp(1, NEDO_MAX_TILES);
        let n_tiles_i = n_tiles as i32;
        let node_mode = 2i32; // exp_038 uses shared_h8 (1,283 params)
        let spec_only_i = if spec_only { 1i32 } else { 0i32 };
        let (pfv, prs, pus, _, _, _, _, _) = cam_basis(pcam, w, h);

        let cols = if n_tiles >= 8 { 4 } else if n_tiles >= 2 { 2 } else { 1 };
        let rows = (n_tiles + cols - 1) / cols;
        let mut txy = vec![0i32; NEDO_MAX_TILES * 2];
        let mut rng = (self.frame_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51F7_A8C1_3B9E_2417;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for t in 0..n_tiles {
            let cx = t % cols;
            let cy = t / cols;
            let x0_min = (cx * w) / cols;
            let x0_max = (((cx + 1) * w) / cols).saturating_sub(NEDO_TILE_W).max(x0_min);
            let y0_min = (cy * h) / rows;
            let y0_max = (((cy + 1) * h) / rows).saturating_sub(NEDO_TILE_W).max(y0_min);
            let rx = if x0_max > x0_min { (next_u64() % ((x0_max - x0_min + 1) as u64)) as usize } else { 0 };
            let ry = if y0_max > y0_min { (next_u64() % ((y0_max - y0_min + 1) as u64)) as usize } else { 0 };
            txy[t * 2] = (x0_min + rx).min(w - NEDO_TILE_W) as i32;
            txy[t * 2 + 1] = (y0_min + ry).min(h - NEDO_TILE_W) as i32;
        }
        st.memcpy_htod(&txy, &mut self.d_nt_tile_xy)?;

        if !spec_only {
            st.memset_zeros(&mut self.d_nt_tgt_d)?;
            st.memset_zeros(&mut self.d_nt_tgt_r)?;
            st.memset_zeros(&mut self.d_nt_cg_d)?;
            for k in 0..4 { st.memset_zeros(&mut self.d_nt_grd[k])?; }
            for k in 0..2 { st.memset_zeros(&mut self.d_nt_grr[k])?; }
        }
        st.memset_zeros(&mut self.d_nt_tgt_s)?;
        st.memset_zeros(&mut self.d_nt_cg_s)?;
        st.memset_zeros(&mut self.d_nedo_g_params)?;
        st.memset_zeros(&mut self.d_nedo_loss_acc)?;
        for k in 0..4 { st.memset_zeros(&mut self.d_nt_grs[k])?; }
        st.memset_zeros(&mut self.d_nt_gh[0])?;

        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let pad_n = n_tiles * NEDO_PAD_AREA;
        let int_n = n_tiles * NEDO_INT_AREA;
        let grid_pix = LaunchConfig { grid_dim: (div_ceil(total, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_pad = LaunchConfig { grid_dim: (div_ceil(pad_n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_int = LaunchConfig { grid_dim: (div_ceil(int_n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let zero_u64: u64 = 0;
        let strides_d = [1i32, 3i32, 7i32];
        let strides_s = [1i32, 2i32, 3i32];

        unsafe {
            let mut bsc = st.launch_builder(&kernels.fn_nedo38_tr_scatter);
            bsc.arg(&self.d_nt_tile_xy).arg(&n_tiles_i)
                .arg(&self.d_kpcn_warp_d).arg(&self.d_kpcn_warp_s)
                .arg(&self.d_diff_raw).arg(&self.d_spec_raw).arg(&self.d_direct_diff)
                .arg(&self.d_kpcn_chat_d).arg(&self.d_kpcn_chat_s)
                .arg(&self.d_kpcn_diff_prev_w).arg(&self.d_kpcn_spec_prev_w).arg(&self.d_kpcn_meta_prev_w)
                .arg(&self.d_kpcn_pack_gb).arg(&self.d_nedo_pack_gb_prev)
                .arg(&mut self.d_nt_tgt_d).arg(&mut self.d_nt_tgt_s).arg(&mut self.d_nt_tgt_r)
                .arg(&mut self.d_nt_cg_d).arg(&mut self.d_nt_cg_s)
                .arg(&w_i).arg(&h_i).arg(&spec_only_i);
            bsc.launch(grid_pix)?;

            let mut bld = st.launch_builder(&kernels.fn_nedo_tr_load);
            bld.arg(&self.d_nt_tile_xy).arg(&n_tiles_i)
                .arg(&self.d_nedo_pack_gb_prev).arg(&self.d_kpcn_meta_hist[prv]).arg(&self.d_nedo_var_hist[prv])
                .arg(&self.d_kpcn_diff_hist[prv]).arg(&self.d_kpcn_spec_hist[prv]).arg(&self.d_kpcn_dir_hist[prv])
                .arg(&self.d_nedo_chat_d_prev).arg(&self.d_nedo_chat_s_prev)
                .arg(&mut self.d_nt_gb).arg(&mut self.d_nt_meta).arg(&mut self.d_nt_var)
                .arg(&mut self.d_nt_rd[0]).arg(&mut self.d_nt_rs[0]).arg(&mut self.d_nt_rr[0])
                .arg(&w_i).arg(&h_i);
            bld.launch(grid_pad)?;

            // Shared H8 node forward (once at k=0)
            let (k0_i, sd0, ur0) = (0i32, 1i32, 0i32);
            let mut bfn = st.launch_builder(&kernels.fn_nedo_tr_fwd_node);
            bfn.arg(&self.d_nedo_params)
                .arg(&self.d_nt_gb).arg(&self.d_nt_meta).arg(&self.d_nt_var)
                .arg(&self.d_nt_rd[0]).arg(&self.d_nt_rs[0])
                .arg(&mut self.d_nt_x[0]).arg(&mut self.d_nt_z0[0]).arg(&mut self.d_nt_a0[0])
                .arg(&mut self.d_nt_z1[0]).arg(&mut self.d_nt_a1[0]).arg(&mut self.d_nt_h[0])
                .arg(&n_tiles_i).arg(&k0_i).arg(&sd0).arg(&node_mode).arg(&ur0);
            bfn.launch(grid_pad)?;

            let need_any_sum = (!spec_only && cap_d >= 1) || cap_s >= 1;
            for k in 0..3usize {
                let (k_i, sd, ss) = (k as i32, strides_d[k], strides_s[k]);
                let do_dir = if k == 0 && !spec_only { 1i32 } else { 0i32 };
                {
                    let mut bfe = st.launch_builder(&kernels.fn_nedo38_tr_fwd_edges);
                    bfe.arg(&self.d_nedo_params).arg(&self.d_nt_tile_xy)
                        .arg(&self.d_nt_gb).arg(&self.d_nt_meta).arg(&self.d_nt_var)
                        .arg(&self.d_nt_h[0])
                        .arg(&mut self.d_nt_cd_raw[k]).arg(&mut self.d_nt_cs_raw[k]);
                    if do_dir != 0 { bfe.arg(&mut self.d_nt_cr_raw); } else { bfe.arg(&zero_u64); }
                    bfe.arg(&mut self.d_nt_dz_d[k]).arg(&mut self.d_nt_dz_s[k]);
                    if do_dir != 0 { bfe.arg(&mut self.d_nt_dz_r); } else { bfe.arg(&zero_u64); }
                    bfe.arg(&n_tiles_i).arg(&k_i).arg(&sd).arg(&ss)
                        .arg(&node_mode).arg(&cap_d).arg(&cap_s).arg(&spec_only_i)
                        .arg(&w_i).arg(&h_i)
                        .arg(&pfv[0]).arg(&pfv[1]).arg(&pfv[2])
                        .arg(&prs[0]).arg(&prs[1]).arg(&prs[2])
                        .arg(&pus[0]).arg(&pus[1]).arg(&pus[2])
                        .arg(&pjx).arg(&pjy);
                    bfe.launch(grid_pad)?;
                }
                if need_any_sum {
                    let mut bss = st.launch_builder(&kernels.fn_nedo38_tr_sum_s);
                    bss.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if do_dir != 0 { bss.arg(&self.d_nt_cr_raw); } else { bss.arg(&zero_u64); }
                    bss.arg(&mut self.d_nt_sd[k]).arg(&mut self.d_nt_ss[k]);
                    if do_dir != 0 { bss.arg(&mut self.d_nt_sr); } else { bss.arg(&zero_u64); }
                    bss.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&spec_only_i).arg(&cap_d).arg(&cap_s);
                    bss.launch(grid_pad)?;
                }
                {
                    let (rd_a, rd_b) = self.d_nt_rd.split_at_mut(k + 1);
                    let (rs_a, rs_b) = self.d_nt_rs.split_at_mut(k + 1);
                    let mut bff = st.launch_builder(&kernels.fn_nedo38_tr_fwd_flux);
                    bff.arg(&rd_a[k]).arg(&rs_a[k]);
                    if do_dir != 0 {
                        let (rr_a, rr_b) = self.d_nt_rr.split_at_mut(1);
                        bff.arg(&rr_a[0]).arg(&self.d_nt_cd_raw[0]).arg(&self.d_nt_cs_raw[0]).arg(&self.d_nt_cr_raw);
                        if cap_d >= 1 { bff.arg(&self.d_nt_sd[0]); } else { bff.arg(&zero_u64); }
                        if cap_s >= 1 { bff.arg(&self.d_nt_ss[0]); } else { bff.arg(&zero_u64); }
                        if cap_d >= 1 { bff.arg(&self.d_nt_sr); } else { bff.arg(&zero_u64); }
                        bff.arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&mut rr_b[0]);
                    } else {
                        bff.arg(&zero_u64).arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]).arg(&zero_u64);
                        if !spec_only && cap_d >= 1 { bff.arg(&self.d_nt_sd[k]); } else { bff.arg(&zero_u64); }
                        if cap_s >= 1 { bff.arg(&self.d_nt_ss[k]); } else { bff.arg(&zero_u64); }
                        bff.arg(&zero_u64).arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&zero_u64);
                    }
                    bff.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_d).arg(&cap_s).arg(&spec_only_i);
                    bff.launch(grid_pad)?;
                }
            }

            let mut bl = st.launch_builder(&kernels.fn_nedo38_tr_loss_grad);
            bl.arg(&self.d_nt_rd[3]).arg(&self.d_nt_rs[3]).arg(&self.d_nt_rr[1])
                .arg(&self.d_nt_rd[0]).arg(&self.d_nt_rs[0]).arg(&self.d_nt_rr[0])
                .arg(&self.d_nt_tgt_d).arg(&self.d_nt_tgt_s).arg(&self.d_nt_tgt_r)
                .arg(&self.d_nt_cg_d).arg(&self.d_nt_cg_s)
                .arg(&mut self.d_nt_grd[3]).arg(&mut self.d_nt_grs[3]).arg(&mut self.d_nt_grr[1])
                .arg(&mut self.d_nedo_loss_acc)
                .arg(&n_tiles_i).arg(&self.nedo_cfg.eps).arg(&spec_only_i);
            bl.launch(grid_int)?;

            for k in (0..3usize).rev() {
                let (k_i, sd, ss) = (k as i32, strides_d[k], strides_s[k]);
                let do_dir = if k == 0 && !spec_only { 1i32 } else { 0i32 };
                {
                    let (grd_a, grd_b) = self.d_nt_grd.split_at_mut(k + 1);
                    let (grs_a, grs_b) = self.d_nt_grs.split_at_mut(k + 1);
                    let (grr_a, grr_b) = self.d_nt_grr.split_at_mut(1);
                    let mut bbf = st.launch_builder(&kernels.fn_nedo38_tr_bwd_flux);
                    bbf.arg(&self.d_nt_rd[k]).arg(&self.d_nt_rs[k]);
                    if do_dir != 0 { bbf.arg(&self.d_nt_rr[0]); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&grd_b[0]).arg(&grs_b[0]);
                    if do_dir != 0 { bbf.arg(&grr_b[0]); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if do_dir != 0 { bbf.arg(&self.d_nt_cr_raw); } else { bbf.arg(&zero_u64); }
                    if !spec_only && cap_d >= 1 { bbf.arg(&self.d_nt_sd[k]); } else { bbf.arg(&zero_u64); }
                    if cap_s >= 1 { bbf.arg(&self.d_nt_ss[k]); } else { bbf.arg(&zero_u64); }
                    if do_dir != 0 && cap_d >= 1 { bbf.arg(&self.d_nt_sr); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&mut grd_a[k]).arg(&mut grs_a[k]);
                    if do_dir != 0 { bbf.arg(&mut grr_a[0]); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&mut self.d_nt_gcd).arg(&mut self.d_nt_gcs);
                    if do_dir != 0 { bbf.arg(&mut self.d_nt_gcr); } else { bbf.arg(&zero_u64); }
                    bbf.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_d).arg(&cap_s).arg(&spec_only_i);
                    bbf.launch(grid_pad)?;
                }
                if need_any_sum {
                    if !spec_only && cap_d >= 1 { st.memset_zeros(&mut self.d_nt_gsd)?; }
                    if cap_s >= 1 { st.memset_zeros(&mut self.d_nt_gss)?; }
                    if do_dir != 0 && cap_d >= 1 { st.memset_zeros(&mut self.d_nt_gsr)?; }
                    let mut bbs = st.launch_builder(&kernels.fn_nedo38_tr_bwd_symnorm);
                    bbs.arg(&self.d_nt_gcd).arg(&self.d_nt_gcs);
                    if do_dir != 0 { bbs.arg(&self.d_nt_gcr); } else { bbs.arg(&zero_u64); }
                    bbs.arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if do_dir != 0 { bbs.arg(&self.d_nt_cr_raw); } else { bbs.arg(&zero_u64); }
                    if !spec_only && cap_d >= 1 { bbs.arg(&self.d_nt_sd[k]); } else { bbs.arg(&zero_u64); }
                    if cap_s >= 1 { bbs.arg(&self.d_nt_ss[k]); } else { bbs.arg(&zero_u64); }
                    if do_dir != 0 && cap_d >= 1 { bbs.arg(&self.d_nt_sr); } else { bbs.arg(&zero_u64); }
                    bbs.arg(&mut self.d_nt_gsd).arg(&mut self.d_nt_gss).arg(&mut self.d_nt_gsr);
                    bbs.arg(&n_tiles_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_d).arg(&cap_s).arg(&spec_only_i);
                    bbs.launch(grid_pad)?;
                }
                {
                    let mut bbe = st.launch_builder(&kernels.fn_nedo38_tr_bwd_edges);
                    bbe.arg(&self.d_nedo_params).arg(&self.d_nt_tile_xy)
                        .arg(&self.d_nt_gb).arg(&self.d_nt_meta).arg(&self.d_nt_var)
                        .arg(&self.d_nt_h[0])
                        .arg(&self.d_nt_cd_raw[k]).arg(&self.d_nt_cs_raw[k]);
                    if do_dir != 0 { bbe.arg(&self.d_nt_cr_raw); } else { bbe.arg(&zero_u64); }
                    bbe.arg(&self.d_nt_dz_d[k]).arg(&self.d_nt_dz_s[k]);
                    if do_dir != 0 { bbe.arg(&self.d_nt_dz_r); } else { bbe.arg(&zero_u64); }
                    if !spec_only && cap_d >= 1 { bbe.arg(&self.d_nt_sd[k]); } else { bbe.arg(&zero_u64); }
                    if cap_s >= 1 { bbe.arg(&self.d_nt_ss[k]); } else { bbe.arg(&zero_u64); }
                    if do_dir != 0 && cap_d >= 1 { bbe.arg(&self.d_nt_sr); } else { bbe.arg(&zero_u64); }
                    bbe.arg(&self.d_nt_gcd).arg(&self.d_nt_gcs);
                    if do_dir != 0 { bbe.arg(&self.d_nt_gcr); } else { bbe.arg(&zero_u64); }
                    if !spec_only && cap_d >= 1 { bbe.arg(&self.d_nt_gsd); } else { bbe.arg(&zero_u64); }
                    if cap_s >= 1 { bbe.arg(&self.d_nt_gss); } else { bbe.arg(&zero_u64); }
                    if do_dir != 0 && cap_d >= 1 { bbe.arg(&self.d_nt_gsr); } else { bbe.arg(&zero_u64); }
                    bbe.arg(&mut self.d_nt_gh[0]).arg(&mut self.d_nedo_g_params)
                        .arg(&n_tiles_i).arg(&k_i).arg(&sd).arg(&ss)
                        .arg(&node_mode).arg(&cap_d).arg(&cap_s).arg(&spec_only_i)
                        .arg(&w_i).arg(&h_i)
                        .arg(&pfv[0]).arg(&pfv[1]).arg(&pfv[2])
                        .arg(&prs[0]).arg(&prs[1]).arg(&prs[2])
                        .arg(&pus[0]).arg(&pus[1]).arg(&pus[2])
                        .arg(&pjx).arg(&pjy);
                    bbe.launch(grid_pad)?;
                }
            }

            let mut bbn = st.launch_builder(&kernels.fn_nedo_fast_bwd_node);
            bbn.arg(&self.d_nedo_params).arg(&self.d_nt_gb)
                .arg(&self.d_nt_x[0]).arg(&self.d_nt_z0[0]).arg(&self.d_nt_a0[0])
                .arg(&self.d_nt_z1[0]).arg(&self.d_nt_a1[0]).arg(&self.d_nt_gh[0])
                .arg(&mut self.d_nedo_g_params)
                .arg(&n_tiles_i).arg(&node_mode);
            bbn.launch(grid_pad)?;

            self.nedo_adam_step += 1;
            let mut bad = st.launch_builder(&kernels.fn_nedo_adam);
            bad.arg(&mut self.d_nedo_params)
                .arg(&mut self.d_nedo_m).arg(&mut self.d_nedo_v)
                .arg(&self.d_nedo_g_params).arg(&self.d_nedo_loss_acc)
                .arg(&self.nedo_cfg.lr).arg(&self.nedo_cfg.wd_edge)
                .arg(&self.nedo_cfg.max_grad_norm).arg(&self.nedo_adam_step)
                .arg(&node_mode);
            bad.launch(grid_1)?;
        }
        Ok(())
    }

    /// Strict mathematical invariant audit for exp_038 (cap_mode in {0, 1, 2}, spec_only in {false, true}, shared_h8).
    /// exp_039a audit: verifies exact symmetry, discrete maximum principle, FP64 conservation,
    /// AND production SMEM kernel (`p0`/`p1`/`p2`) parity vs FP64 host reference on either a
    /// synthetic tile (`use_live_gb=false`) or the live scene's `d_kpcn_pack_gb` crop (`use_live_gb=true`).
    pub fn lean_sym_spec_audit_invariants(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cap_mode: i32,
        pass_k: i32,
        use_live_gb: bool,
        seed: u64,
    ) -> Result<(f64, f64, f64, f64), DriverError> {
        let st = &eng.stream;
        let w = 48usize;
        let h = 48usize;
        let n = w * h;
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            let m = b & 0x7FFFFF;
            if e <= 0 { s } else if e >= 31 { s | 0x7C00 } else { s | ((e as u16) << 10) | ((m >> 13) as u16) }
        };
        let f16_to_f32 = |hbits: u16| -> f32 {
            let s = ((hbits & 0x8000) as u32) << 16;
            let e = ((hbits >> 10) & 0x1F) as i32;
            let m = (hbits & 0x03FF) as u32;
            let bits = if e == 0 {
                if m == 0 { s } else {
                    let mut mm = m; let mut ee = -14i32;
                    while (mm & 0x0400) == 0 { mm <<= 1; ee -= 1; }
                    mm &= 0x03FF;
                    s | (((ee + 127) as u32) << 23) | (mm << 13)
                }
            } else if e == 31 {
                s | 0x7F80_0000 | (m << 13)
            } else {
                s | (((e - 15 + 127) as u32) << 23) | (m << 13)
            };
            f32::from_bits(bits)
        };
        let pack_oct = |nx: f32, ny: f32, nz: f32| -> u32 {
            let l1 = (nx.abs() + ny.abs() + nz.abs()).max(1e-8);
            let (mut ox, mut oy) = (nx / l1, ny / l1);
            if nz < 0.0 {
                let (px, py) = (ox, oy);
                ox = (1.0 - py.abs()) * if px >= 0.0 { 1.0 } else { -1.0 };
                oy = (1.0 - px.abs()) * if py >= 0.0 { 1.0 } else { -1.0 };
            }
            let ix = ((ox.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32768).clamp(0, 65535) as u32;
            let iy = ((oy.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32768).clamp(0, 65535) as u32;
            ix | (iy << 16)
        };

        let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut nf = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };

        let mut gb_h = vec![0u32; n * 4];
        if use_live_gb && self.width >= w && self.height >= h {
            let full_gb = st.clone_dtoh(&self.d_kpcn_pack_gb)?;
            let ox = (self.width - w) / 2;
            let oy = (self.height - h) / 2;
            for y in 0..h {
                for x in 0..w {
                    let src = (oy + y) * self.width + (ox + x);
                    let dst = y * w + x;
                    for c in 0..4 {
                        gb_h[dst * 4 + c] = full_gb[src * 4 + c];
                    }
                }
            }
        } else {
            for y in 0..h {
                for x in 0..w {
                    let p = y * w + x;
                    if x == 0 && y == 0 {
                        gb_h[p * 4] = (-1.0f32).to_bits();
                        continue;
                    }
                    let t = 4.0 + 0.025 * (x as f32 - 24.0) + 0.02 * (y as f32 - 24.0);
                    let rough = if y < 12 { 0.04 } else { 0.30 + 0.18 * (0.5 + 0.5 * nf()) };
                    let ht = 2.0 + 0.12 * nf();
                    let mid = if x < 32 { 1u32 } else { 2u32 };
                    gb_h[p * 4] = t.to_bits();
                    gb_h[p * 4 + 1] = pack_oct(0.06 * nf(), 0.06 * nf(), 1.0);
                    gb_h[p * 4 + 2] = (f32_to_f16(rough) as u32) | ((f32_to_f16(ht) as u32) << 16);
                    gb_h[p * 4 + 3] = mid;
                }
            }
        }

        let mut rs_f4 = vec![0.0f32; n * 4];
        let mut rs_h4 = vec![0u16; n * 4];
        let zero_f4 = vec![0.0f32; n * 4];
        let mut zero_h4 = vec![0u16; n * 4];
        for p in 0..n {
            for c in 0..3 {
                let v = if f32::from_bits(gb_h[p * 4]) >= 0.0 { 1.5 * nf() } else { 0.0 };
                rs_f4[p * 4 + c] = v;
                rs_h4[p * 4 + c] = f32_to_f16(v);
            }
            rs_h4[p * 4 + 3] = f32_to_f16(1.0);
            zero_h4[p * 4 + 3] = f32_to_f16(1.0);
        }

        let d_gb = st.clone_htod(&gb_h)?;
        let mut d_w = st.alloc_zeros::<f32>(n * 8)?;
        let mut d_s = st.alloc_zeros::<f32>(n)?;
        let w_i = w as i32;
        let h_i = h as i32;
        let (fx, fy, fz) = (0.0f32, 0.0f32, 1.0f32);
        let (rx, ry, rz) = (0.5f32, 0.0f32, 0.0f32);
        let (ux, uy, uz) = (0.0f32, 0.5f32, 0.0f32);
        let (jx, jy) = (0.12f32, -0.07f32);
        let g1 = LaunchConfig { grid_dim: (div_ceil(n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let g_tile = LaunchConfig { grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };

        unsafe {
            let mut ba = st.launch_builder(&kernels.fn_sym_spec_audit_edges);
            ba.arg(&d_gb).arg(&mut d_w).arg(&mut d_s)
                .arg(&w_i).arg(&h_i).arg(&pass_k).arg(&cap_mode)
                .arg(&fx).arg(&fy).arg(&fz)
                .arg(&rx).arg(&ry).arg(&rz)
                .arg(&ux).arg(&uy).arg(&uz)
                .arg(&jx).arg(&jy);
            ba.launch(g1)?;
        }
        let w_h = st.clone_dtoh(&d_w)?;
        let s_h = st.clone_dtoh(&d_s)?;

        let stride = match pass_k { 0 => 1i32, 1 => 2i32, _ => 3i32 };
        let mut offs = Vec::with_capacity(8);
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx != 0 || dy != 0 { offs.push((dx, dy)); }
            }
        }
        let mut sym_err = 0.0f64;
        let mut max_prin_viol = 0.0f64;
        let mut sum_in = [0.0f64; 3];
        let mut sum_out = [0.0f64; 3];
        let mut ref_out = vec![[0.0f64; 3]; n];
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                let mut sum_c = 0.0f64;
                let mut acc = [0.0f64; 3];
                for c in 0..3 {
                    let vp = rs_f4[p * 4 + c] as f64;
                    sum_in[c] += vp;
                    acc[c] = vp;
                }
                for (slot, &(dx, dy)) in offs.iter().enumerate() {
                    let qx = x as i32 + dx * stride;
                    let qy = y as i32 + dy * stride;
                    if qx < 0 || qx >= w as i32 || qy < 0 || qy >= h as i32 { continue; }
                    let q = (qy as usize) * w + (qx as usize);
                    let rev_slot = 7 - slot;
                    let wpq = w_h[p * 8 + slot] as f64;
                    let wqp = w_h[q * 8 + rev_slot] as f64;
                    let cpq = if cap_mode == 2 {
                        wpq / (1.0 + (s_h[p] as f64).max(s_h[q] as f64))
                    } else {
                        wpq
                    };
                    let cqp = if cap_mode == 2 {
                        wqp / (1.0 + (s_h[q] as f64).max(s_h[p] as f64))
                    } else {
                        wqp
                    };
                    sym_err = sym_err.max((cpq - cqp).abs());
                    sum_c += cpq;
                    for c in 0..3 {
                        acc[c] += cpq * ((rs_f4[q * 4 + c] as f64) - (rs_f4[p * 4 + c] as f64));
                    }
                }
                if sum_c > 1.0 {
                    max_prin_viol = max_prin_viol.max(sum_c - 1.0);
                }
                ref_out[p] = acc;
                for c in 0..3 { sum_out[c] += acc[c]; }
            }
        }
        let mut cons_err = 0.0f64;
        for c in 0..3 {
            cons_err = cons_err.max((sum_out[c] - sum_in[c]).abs() / (sum_in[c].abs() + n as f64));
        }

        // Verify the actual production SMEM kernel (`p0`/`p1`/`p2`) matches the FP64 reference!
        let mut smem_vs_ref_max_abs = 0.0f64;
        if pass_k == 0 {
            let d_z4 = st.clone_htod(&zero_f4)?;
            let d_rs4 = st.clone_htod(&rs_f4)?;
            let mut d_do = st.alloc_zeros::<u16>(n * 4)?;
            let mut d_so = st.alloc_zeros::<u16>(n * 4)?;
            let mut d_ro = st.alloc_zeros::<u16>(n * 4)?;
            let split_0 = 0i32;
            let fn_p0 = if cap_mode == 2 { &kernels.fn_sym_spec_p0_lazy } else { &kernels.fn_sym_spec_p0_fixed8 };
            unsafe {
                let mut bp = st.launch_builder(fn_p0);
                bp.arg(&d_z4).arg(&d_rs4).arg(&d_z4).arg(&d_z4).arg(&d_z4).arg(&d_gb)
                    .arg(&mut d_do).arg(&mut d_so).arg(&mut d_ro)
                    .arg(&w_i).arg(&h_i).arg(&split_0)
                    .arg(&fx).arg(&fy).arg(&fz).arg(&rx).arg(&ry).arg(&rz).arg(&ux).arg(&uy).arg(&uz).arg(&jx).arg(&jy);
                bp.launch(g_tile)?;
            }
            let so_h = st.clone_dtoh(&d_so)?;
            for p in 0..n {
                for c in 0..3 {
                    let gv = f16_to_f32(so_h[p * 4 + c]) as f64;
                    let rv = ref_out[p][c];
                    smem_vs_ref_max_abs = smem_vs_ref_max_abs.max((gv - rv).abs());
                }
            }
        } else if pass_k == 1 {
            let d_zh = st.clone_htod(&zero_h4)?;
            let d_rsh = st.clone_htod(&rs_h4)?;
            let mut d_do = st.alloc_zeros::<u16>(n * 4)?;
            let mut d_so = st.alloc_zeros::<u16>(n * 4)?;
            let fn_p1 = if cap_mode == 2 { &kernels.fn_sym_spec_p1_lazy } else { &kernels.fn_sym_spec_p1_fixed8 };
            unsafe {
                let mut bp = st.launch_builder(fn_p1);
                bp.arg(&d_zh).arg(&d_rsh).arg(&d_gb).arg(&mut d_do).arg(&mut d_so)
                    .arg(&w_i).arg(&h_i)
                    .arg(&fx).arg(&fy).arg(&fz).arg(&rx).arg(&ry).arg(&rz).arg(&ux).arg(&uy).arg(&uz).arg(&jx).arg(&jy);
                bp.launch(if cap_mode == 2 { g_tile } else { g1 })?;
            }
            let so_h = st.clone_dtoh(&d_so)?;
            for p in 0..n {
                let rp = f16_to_f32((gb_h[p * 4 + 2] & 0xFFFF) as u16);
                let base_r = if rp < 0.12 { [f16_to_f32(rs_h4[p * 4]) as f64, f16_to_f32(rs_h4[p * 4 + 1]) as f64, f16_to_f32(rs_h4[p * 4 + 2]) as f64] } else { ref_out[p] };
                for c in 0..3 {
                    let gv = f16_to_f32(so_h[p * 4 + c]) as f64;
                    smem_vs_ref_max_abs = smem_vs_ref_max_abs.max((gv - base_r[c]).abs());
                }
            }
        } else {
            // Pass 2 composite: set diff_alb=0, emit=0, spec_alb=(1,1,1,1) -> output equals max(si, 0)!
            let d_zh = st.clone_htod(&zero_h4)?;
            let d_rsh = st.clone_htod(&rs_h4)?;
            let d_z4 = st.clone_htod(&zero_f4)?;
            let one4 = vec![1.0f32; n * 4];
            let d_one4 = st.clone_htod(&one4)?;
            let mut d_rgb = st.alloc_zeros::<f32>(n * 3)?;
            let zero_rgba: u64 = 0;
            let zero_vol: u64 = 0;
            let split_0 = 0i32;
            let env0 = 0i32;
            let exp1 = 1.0f32;
            let fn_p2 = if cap_mode == 2 { &kernels.fn_sym_spec_p2_lazy } else { &kernels.fn_sym_spec_p2_fixed8 };
            unsafe {
                let mut bp = st.launch_builder(fn_p2);
                bp.arg(&d_zh).arg(&d_rsh).arg(&d_zh).arg(&zero_vol).arg(&d_gb)
                    .arg(&d_z4).arg(&d_one4).arg(&d_z4).arg(&d_z4).arg(&d_z4)
                    .arg(&mut d_rgb).arg(&zero_rgba)
                    .arg(&w_i).arg(&h_i).arg(&exp1).arg(&split_0)
                    .arg(&fx).arg(&fy).arg(&fz).arg(&rx).arg(&ry).arg(&rz).arg(&ux).arg(&uy).arg(&uz).arg(&jx).arg(&jy)
                    .arg(&env0);
                bp.launch(if cap_mode == 2 { g_tile } else { g1 })?;
            }
            let rgb_h = st.clone_dtoh(&d_rgb)?;
            for p in 0..n {
                if f32::from_bits(gb_h[p * 4]) < 0.0 { continue; }
                let rp = f16_to_f32((gb_h[p * 4 + 2] & 0xFFFF) as u16);
                let base_r = if rp < 0.22 { [f16_to_f32(rs_h4[p * 4]) as f64, f16_to_f32(rs_h4[p * 4 + 1]) as f64, f16_to_f32(rs_h4[p * 4 + 2]) as f64] } else { ref_out[p] };
                for c in 0..3 {
                    let gv = rgb_h[p * 3 + c] as f64;
                    let rv = base_r[c].max(0.0);
                    smem_vs_ref_max_abs = smem_vs_ref_max_abs.max((gv - rv).abs());
                }
            }
        }
        let _ = zero_f4;
        Ok((sym_err, max_prin_viol, cons_err, smem_vs_ref_max_abs))
    }

    pub fn nedo38_audit_invariants(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cap_d: i32,
        cap_s: i32,
        spec_only: bool,
        seed: u64,
    ) -> Result<(f64, f64, f64, f64, f64), DriverError> {
        let st = &eng.stream;
        let w = NEDO_PAD_W;
        let h = NEDO_PAD_W;
        let pad_n = NEDO_PAD_AREA;
        let int_n = NEDO_INT_AREA;
        let node_mode = 2i32;
        let spec_only_i = if spec_only { 1i32 } else { 0i32 };
        let n_i = 1i32;
        let w_i = w as i32;
        let h_i = h as i32;

        let mut rng = seed ^ 0x9F1C_2345_6789_ABCD;
        let mut nf = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let f32_to_f16 = |x: f32| -> u16 {
            let b = x.to_bits();
            let s = ((b >> 16) & 0x8000) as u16;
            let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            let m = b & 0x7FFFFF;
            if e <= 0 { s } else if e >= 31 { s | 0x7C00 } else { s | ((e as u16) << 10) | ((m >> 13) as u16) }
        };
        let pack_oct = |nx: f32, ny: f32, nz: f32| -> u32 {
            let l1 = (nx.abs() + ny.abs() + nz.abs()).max(1e-8);
            let (mut ox, mut oy) = (nx / l1, ny / l1);
            if nz < 0.0 {
                let (px, py) = (ox, oy);
                ox = (1.0 - py.abs()) * if px >= 0.0 { 1.0 } else { -1.0 };
                oy = (1.0 - px.abs()) * if py >= 0.0 { 1.0 } else { -1.0 };
            }
            let ix = ((ox.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32768).clamp(0, 65535) as u32;
            let iy = ((oy.clamp(-1.0, 1.0) * 32767.0).round() as i32 + 32768).clamp(0, 65535) as u32;
            ix | (iy << 16)
        };

        let mut gb_h = vec![0u32; pad_n * 4];
        let mut meta_h = vec![0f32; pad_n * 4];
        let mut var_h = vec![0u16; pad_n * 2];
        let mut rd0 = vec![0f32; pad_n * 4];
        let mut rs0 = vec![0f32; pad_n * 4];
        let mut rr0 = vec![0f32; pad_n * 4];
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                let t = 4.0 + 0.03 * (x as f32 - 28.0) + 0.02 * (y as f32 - 28.0);
                let rough = 0.28 + 0.20 * (0.5 + 0.5 * nf());
                let ht = 2.0 + 0.5 * nf();
                let mid = if x < 40 { 1u32 } else { 2u32 };
                gb_h[p * 4] = t.to_bits();
                gb_h[p * 4 + 1] = pack_oct(0.05 * nf(), 0.05 * nf(), 1.0);
                gb_h[p * 4 + 2] = (f32_to_f16(rough) as u32) | ((f32_to_f16(ht) as u32) << 16);
                gb_h[p * 4 + 3] = mid;
                meta_h[p * 4] = 6.0 + 3.0 * nf();
                meta_h[p * 4 + 1] = 8.0 + 4.0 * nf();
                meta_h[p * 4 + 2] = 0.8 + 0.3 * nf();
                meta_h[p * 4 + 3] = 0.6 + 0.3 * nf();
                var_h[p * 2] = f32_to_f16(0.2 + 0.1 * nf());
                var_h[p * 2 + 1] = f32_to_f16(0.3 + 0.1 * nf());
                for c in 0..3 {
                    rd0[p * 4 + c] = 0.5 * nf();
                    rs0[p * 4 + c] = 0.7 * nf();
                    rr0[p * 4 + c] = 0.4 * nf();
                }
            }
        }
        let mut tgt_d = vec![0f32; int_n * 4];
        let mut tgt_s = vec![0f32; int_n * 4];
        let mut tgt_r = vec![0f32; int_n * 4];
        let mut cg_d = vec![0f32; int_n];
        let mut cg_s = vec![0f32; int_n];
        for i in 0..int_n {
            for c in 0..3 {
                tgt_d[i * 4 + c] = 0.5 * nf();
                tgt_s[i * 4 + c] = 0.7 * nf();
                tgt_r[i * 4 + c] = 0.4 * nf();
            }
            tgt_d[i * 4 + 3] = 1.0;
            tgt_s[i * 4 + 3] = 1.0;
            tgt_r[i * 4 + 3] = 1.0;
            cg_d[i] = 0.4 + 0.2 * (0.5 + 0.5 * nf());
            cg_s[i] = 0.3 + 0.2 * (0.5 + 0.5 * nf());
        }

        let mut d_gb = st.alloc_zeros::<u32>(pad_n * 4)?;
        let mut d_meta = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_var = st.alloc_zeros::<u16>(pad_n * 2)?;
        let mut d_txy = st.alloc_zeros::<i32>(2)?;
        let mut d_td = st.alloc_zeros::<f32>(int_n * 4)?;
        let mut d_ts = st.alloc_zeros::<f32>(int_n * 4)?;
        let mut d_tr = st.alloc_zeros::<f32>(int_n * 4)?;
        let mut d_cgd = st.alloc_zeros::<f32>(int_n)?;
        let mut d_cgs = st.alloc_zeros::<f32>(int_n)?;
        st.memcpy_htod(&gb_h, &mut d_gb)?;
        st.memcpy_htod(&meta_h, &mut d_meta)?;
        st.memcpy_htod(&var_h, &mut d_var)?;
        st.memcpy_htod(&[NEDO_TILE_HALO as i32, NEDO_TILE_HALO as i32], &mut d_txy)?;
        st.memcpy_htod(&tgt_d, &mut d_td)?;
        st.memcpy_htod(&tgt_s, &mut d_ts)?;
        st.memcpy_htod(&tgt_r, &mut d_tr)?;
        st.memcpy_htod(&cg_d, &mut d_cgd)?;
        st.memcpy_htod(&cg_s, &mut d_cgs)?;

        let fv = [0.0f32, 0.0, 1.0];
        let rs = [1.0f32, 0.0, 0.0];
        let us = [0.0f32, 1.0, 0.0];
        let (jx, jy) = (0.0f32, 0.0f32);
        let grid_pad = LaunchConfig { grid_dim: (div_ceil(pad_n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let grid_int = LaunchConfig { grid_dim: (div_ceil(int_n, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let zero_u64: u64 = 0;

        // Init params (We=0, be=0) and verify init parity with frozen_null=1
        unsafe {
            let mut bn = st.launch_builder(&kernels.fn_nedo_init_params);
            bn.arg(&mut self.d_nedo_params).arg(&seed).arg(&node_mode);
            bn.launch(LaunchConfig { grid_dim: (div_ceil(NEDO_MAX_PARAMS, 256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })?;
        }
        let mut d_h = st.alloc_zeros::<u16>(pad_n * 8)?;
        let mut d_rd0 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_rs0 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_rr0 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_cd0 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_cs0 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_cr0 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_cd1 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_cs1 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_cr1 = st.alloc_zeros::<f32>(pad_n * 4)?;
        st.memcpy_htod(&rd0, &mut d_rd0)?;
        st.memcpy_htod(&rs0, &mut d_rs0)?;
        st.memcpy_htod(&rr0, &mut d_rr0)?;
        unsafe {
            let (k0, s1, ur0) = (0i32, 1i32, 0i32);
            let mut be = st.launch_builder(&kernels.fn_nedo_node_embed);
            be.arg(&self.d_nedo_params).arg(&d_gb).arg(&d_meta).arg(&d_var)
                .arg(&d_rd0).arg(&d_rs0).arg(&mut d_h)
                .arg(&w_i).arg(&h_i).arg(&k0).arg(&s1).arg(&node_mode).arg(&ur0);
            be.launch(grid_pad)?;
            for frz in [0i32, 1i32] {
                let mut bk = st.launch_builder(&kernels.fn_nedo38_edges_k0_audit);
                bk.arg(&self.d_nedo_params).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_h);
                if frz == 0 { bk.arg(&mut d_cd0).arg(&mut d_cs0).arg(&mut d_cr0); }
                else { bk.arg(&mut d_cd1).arg(&mut d_cs1).arg(&mut d_cr1); }
                bk.arg(&w_i).arg(&h_i).arg(&node_mode).arg(&cap_d).arg(&cap_s).arg(&frz)
                    .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
                bk.launch(grid_pad)?;
            }
        }
        let cd0_h = st.clone_dtoh(&d_cd0)?;
        let cs0_h = st.clone_dtoh(&d_cs0)?;
        let cr0_h = st.clone_dtoh(&d_cr0)?;
        let cd1_h = st.clone_dtoh(&d_cd1)?;
        let cs1_h = st.clone_dtoh(&d_cs1)?;
        let cr1_h = st.clone_dtoh(&d_cr1)?;
        let mut init_parity_err = 0.0f64;
        for i in 0..(pad_n * 4) {
            init_parity_err = init_parity_err
                .max((cd0_h[i] - cd1_h[i]).abs() as f64)
                .max((cs0_h[i] - cs1_h[i]).abs() as f64)
                .max((cr0_h[i] - cr1_h[i]).abs() as f64);
        }

        // Perturb We/be + hidden weights strictly for symmetry/conservation/max-prin/FD check
        let mut p_host = st.clone_dtoh(&self.d_nedo_params)?;
        for i in 1208..1283 { p_host[i] = 0.20 * nf(); }
        st.memcpy_htod(&p_host, &mut self.d_nedo_params)?;

        let mut d_sdm = st.alloc_zeros::<f32>(pad_n)?;
        let mut d_ssm = st.alloc_zeros::<f32>(pad_n)?;
        let mut d_srm = st.alloc_zeros::<f32>(pad_n)?;
        let mut d_rd1 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_rs1 = st.alloc_zeros::<f32>(pad_n * 4)?;
        let mut d_rr1 = st.alloc_zeros::<f32>(pad_n * 4)?;
        unsafe {
            let (k0, s1, ur0, frz0, do_d) = (0i32, 1i32, 0i32, 0i32, 1i32);
            let mut be = st.launch_builder(&kernels.fn_nedo_node_embed);
            be.arg(&self.d_nedo_params).arg(&d_gb).arg(&d_meta).arg(&d_var)
                .arg(&d_rd0).arg(&d_rs0).arg(&mut d_h)
                .arg(&w_i).arg(&h_i).arg(&k0).arg(&s1).arg(&node_mode).arg(&ur0);
            be.launch(grid_pad)?;
            let mut bk = st.launch_builder(&kernels.fn_nedo38_edges_k0_audit);
            bk.arg(&self.d_nedo_params).arg(&d_gb).arg(&d_meta).arg(&d_var).arg(&d_h)
                .arg(&mut d_cd0).arg(&mut d_cs0).arg(&mut d_cr0)
                .arg(&w_i).arg(&h_i).arg(&node_mode).arg(&cap_d).arg(&cap_s).arg(&frz0)
                .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
            bk.launch(grid_pad)?;
            if cap_d >= 1 || cap_s >= 1 {
                let mut bs = st.launch_builder(&kernels.fn_nedo38_tr_sum_s);
                bs.arg(&d_cd0).arg(&d_cs0).arg(&d_cr0)
                    .arg(&mut d_sdm).arg(&mut d_ssm).arg(&mut d_srm)
                    .arg(&n_i).arg(&s1).arg(&s1).arg(&do_d).arg(&spec_only_i).arg(&cap_d).arg(&cap_s);
                bs.launch(grid_pad)?;
            }
            let mut bf = st.launch_builder(&kernels.fn_nedo38_flux_k_audit);
            bf.arg(&d_rd0).arg(&d_rs0).arg(&d_rr0)
                .arg(&d_cd0).arg(&d_cs0).arg(&d_cr0)
                .arg(&d_sdm).arg(&d_ssm).arg(&d_srm)
                .arg(&mut d_rd1).arg(&mut d_rs1).arg(&mut d_rr1)
                .arg(&w_i).arg(&h_i).arg(&s1).arg(&s1).arg(&do_d).arg(&cap_d).arg(&cap_s);
            bf.launch(grid_pad)?;
        }
        let check_in = if spec_only { &rs0 } else { &rd0 };
        let check_out = if spec_only { st.clone_dtoh(&d_rs1)? } else { st.clone_dtoh(&d_rd1)? };
        let c_h = if spec_only { st.clone_dtoh(&d_cs0)? } else { st.clone_dtoh(&d_cd0)? };
        let s_h = if spec_only { st.clone_dtoh(&d_ssm)? } else { st.clone_dtoh(&d_sdm)? };
        let cm_check = if spec_only { cap_s } else { cap_d };
        let denom = |sp: f32, sq: f32| -> f32 {
            if cm_check == 2 { 1.0 + sp.max(sq) } else if cm_check == 1 { 1.0f32.max(sp.max(sq)) } else { 1.0 }
        };
        let mut sym_err = 0.0f64;
        let mut max_prin_viol = 0.0f64;
        let (mut sum0, mut sum1, mut sum_abs) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                for c in 0..3 {
                    sum0[c] += check_in[p * 4 + c] as f64;
                    sum1[c] += check_out[p * 4 + c] as f64;
                    sum_abs[c] += (check_in[p * 4 + c] as f64).abs();
                    let mut lo = check_in[p * 4 + c];
                    let mut hi = lo;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                            if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                                let v = check_in[(ny as usize * w + nx as usize) * 4 + c];
                                lo = lo.min(v); hi = hi.max(v);
                            }
                        }
                    }
                    let o = check_out[p * 4 + c];
                    if o < lo { max_prin_viol = max_prin_viol.max((lo - o) as f64); }
                    if o > hi { max_prin_viol = max_prin_viol.max((o - hi) as f64); }
                }
                for (e, &(ox, oy)) in [(1i32, 0i32), (0, 1), (1, 1), (1, -1)].iter().enumerate() {
                    let (nx, ny) = (x as i32 + ox, y as i32 + oy);
                    if nx >= 0 && nx < w as i32 && ny >= 0 && ny < h as i32 {
                        let q = ny as usize * w + nx as usize;
                        let craw = c_h[p * 4 + e];
                        let cpq = craw / denom(s_h[p], s_h[q]);
                        let cqp = craw / denom(s_h[q], s_h[p]);
                        sym_err = sym_err.max((cpq - cqp).abs() as f64);
                    }
                }
            }
        }
        let mut cons_err = 0.0f64;
        for c in 0..3 { cons_err = cons_err.max((sum1[c] - sum0[c]).abs() / sum_abs[c].max(1e-6)); }

        let strides_d = [1i32, 3i32, 7i32];
        let strides_s = [1i32, 2i32, 3i32];
        let eps_loss = 0.05f32;
        let eval_tile = |ws: &mut CudaAaaGiWorkspace, params_in: &[f32], want_grad: bool| -> Result<(f64, Vec<f32>), DriverError> {
            st.memcpy_htod(params_in, &mut ws.d_nedo_params)?;
            st.memcpy_htod(&rd0, &mut ws.d_nt_rd[0])?;
            st.memcpy_htod(&rs0, &mut ws.d_nt_rs[0])?;
            st.memcpy_htod(&rr0, &mut ws.d_nt_rr[0])?;
            st.memset_zeros(&mut ws.d_nedo_loss_acc)?;
            if want_grad {
                st.memset_zeros(&mut ws.d_nedo_g_params)?;
                for k in 0..4 { st.memset_zeros(&mut ws.d_nt_grd[k])?; st.memset_zeros(&mut ws.d_nt_grs[k])?; }
                for k in 0..2 { st.memset_zeros(&mut ws.d_nt_grr[k])?; }
                st.memset_zeros(&mut ws.d_nt_gh[0])?;
            }
            let need_any_sum = (!spec_only && cap_d >= 1) || cap_s >= 1;
            unsafe {
                let (k0_i, sd0, ur0) = (0i32, 1i32, 0i32);
                let mut bfn = st.launch_builder(&kernels.fn_nedo_tr_fwd_node);
                bfn.arg(&ws.d_nedo_params).arg(&d_gb).arg(&d_meta).arg(&d_var)
                    .arg(&ws.d_nt_rd[0]).arg(&ws.d_nt_rs[0])
                    .arg(&mut ws.d_nt_x[0]).arg(&mut ws.d_nt_z0[0]).arg(&mut ws.d_nt_a0[0])
                    .arg(&mut ws.d_nt_z1[0]).arg(&mut ws.d_nt_a1[0]).arg(&mut ws.d_nt_h[0])
                    .arg(&n_i).arg(&k0_i).arg(&sd0).arg(&node_mode).arg(&ur0);
                bfn.launch(grid_pad)?;
                for k in 0..3usize {
                    let (k_i, sd, ss) = (k as i32, strides_d[k], strides_s[k]);
                    let do_dir = if k == 0 && !spec_only { 1i32 } else { 0i32 };
                    {
                        let mut bfe = st.launch_builder(&kernels.fn_nedo38_tr_fwd_edges);
                        bfe.arg(&ws.d_nedo_params).arg(&d_txy).arg(&d_gb).arg(&d_meta).arg(&d_var)
                            .arg(&ws.d_nt_h[0])
                            .arg(&mut ws.d_nt_cd_raw[k]).arg(&mut ws.d_nt_cs_raw[k]);
                        if do_dir != 0 { bfe.arg(&mut ws.d_nt_cr_raw); } else { bfe.arg(&zero_u64); }
                        bfe.arg(&mut ws.d_nt_dz_d[k]).arg(&mut ws.d_nt_dz_s[k]);
                        if do_dir != 0 { bfe.arg(&mut ws.d_nt_dz_r); } else { bfe.arg(&zero_u64); }
                        bfe.arg(&n_i).arg(&k_i).arg(&sd).arg(&ss).arg(&node_mode).arg(&cap_d).arg(&cap_s).arg(&spec_only_i)
                            .arg(&w_i).arg(&h_i)
                            .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
                        bfe.launch(grid_pad)?;
                    }
                    if need_any_sum {
                        let mut bss = st.launch_builder(&kernels.fn_nedo38_tr_sum_s);
                        bss.arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                        if do_dir != 0 { bss.arg(&ws.d_nt_cr_raw); } else { bss.arg(&zero_u64); }
                        bss.arg(&mut ws.d_nt_sd[k]).arg(&mut ws.d_nt_ss[k]);
                        if do_dir != 0 { bss.arg(&mut ws.d_nt_sr); } else { bss.arg(&zero_u64); }
                        bss.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&spec_only_i).arg(&cap_d).arg(&cap_s);
                        bss.launch(grid_pad)?;
                    }
                    {
                        let (rd_a, rd_b) = ws.d_nt_rd.split_at_mut(k + 1);
                        let (rs_a, rs_b) = ws.d_nt_rs.split_at_mut(k + 1);
                        let mut bff = st.launch_builder(&kernels.fn_nedo38_tr_fwd_flux);
                        bff.arg(&rd_a[k]).arg(&rs_a[k]);
                        if do_dir != 0 {
                            let (rr_a, rr_b) = ws.d_nt_rr.split_at_mut(1);
                            bff.arg(&rr_a[0]).arg(&ws.d_nt_cd_raw[0]).arg(&ws.d_nt_cs_raw[0]).arg(&ws.d_nt_cr_raw);
                            if cap_d >= 1 { bff.arg(&ws.d_nt_sd[0]); } else { bff.arg(&zero_u64); }
                            if cap_s >= 1 { bff.arg(&ws.d_nt_ss[0]); } else { bff.arg(&zero_u64); }
                            if cap_d >= 1 { bff.arg(&ws.d_nt_sr); } else { bff.arg(&zero_u64); }
                            bff.arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&mut rr_b[0]);
                        } else {
                            bff.arg(&zero_u64).arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]).arg(&zero_u64);
                            if !spec_only && cap_d >= 1 { bff.arg(&ws.d_nt_sd[k]); } else { bff.arg(&zero_u64); }
                            if cap_s >= 1 { bff.arg(&ws.d_nt_ss[k]); } else { bff.arg(&zero_u64); }
                            bff.arg(&zero_u64).arg(&mut rd_b[0]).arg(&mut rs_b[0]).arg(&zero_u64);
                        }
                        bff.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_d).arg(&cap_s).arg(&spec_only_i);
                        bff.launch(grid_pad)?;
                    }
                }
                let mut bl = st.launch_builder(&kernels.fn_nedo38_tr_loss_grad);
                bl.arg(&ws.d_nt_rd[3]).arg(&ws.d_nt_rs[3]).arg(&ws.d_nt_rr[1])
                    .arg(&ws.d_nt_rd[0]).arg(&ws.d_nt_rs[0]).arg(&ws.d_nt_rr[0])
                    .arg(&d_td).arg(&d_ts).arg(&d_tr).arg(&d_cgd).arg(&d_cgs)
                    .arg(&mut ws.d_nt_grd[3]).arg(&mut ws.d_nt_grs[3]).arg(&mut ws.d_nt_grr[1])
                    .arg(&mut ws.d_nedo_loss_acc).arg(&n_i).arg(&eps_loss).arg(&spec_only_i);
                bl.launch(grid_int)?;
                if want_grad {
                    for k in (0..3usize).rev() {
                        let (k_i, sd, ss) = (k as i32, strides_d[k], strides_s[k]);
                        let do_dir = if k == 0 && !spec_only { 1i32 } else { 0i32 };
                        {
                            let (grd_a, grd_b) = ws.d_nt_grd.split_at_mut(k + 1);
                            let (grs_a, grs_b) = ws.d_nt_grs.split_at_mut(k + 1);
                            let (grr_a, grr_b) = ws.d_nt_grr.split_at_mut(1);
                            let mut bbf = st.launch_builder(&kernels.fn_nedo38_tr_bwd_flux);
                            bbf.arg(&ws.d_nt_rd[k]).arg(&ws.d_nt_rs[k]);
                            if do_dir != 0 { bbf.arg(&ws.d_nt_rr[0]); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&grd_b[0]).arg(&grs_b[0]);
                            if do_dir != 0 { bbf.arg(&grr_b[0]); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                            if do_dir != 0 { bbf.arg(&ws.d_nt_cr_raw); } else { bbf.arg(&zero_u64); }
                            if !spec_only && cap_d >= 1 { bbf.arg(&ws.d_nt_sd[k]); } else { bbf.arg(&zero_u64); }
                            if cap_s >= 1 { bbf.arg(&ws.d_nt_ss[k]); } else { bbf.arg(&zero_u64); }
                            if do_dir != 0 && cap_d >= 1 { bbf.arg(&ws.d_nt_sr); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&mut grd_a[k]).arg(&mut grs_a[k]);
                            if do_dir != 0 { bbf.arg(&mut grr_a[0]); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&mut ws.d_nt_gcd).arg(&mut ws.d_nt_gcs);
                            if do_dir != 0 { bbf.arg(&mut ws.d_nt_gcr); } else { bbf.arg(&zero_u64); }
                            bbf.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_d).arg(&cap_s).arg(&spec_only_i);
                            bbf.launch(grid_pad)?;
                        }
                        if need_any_sum {
                            if !spec_only && cap_d >= 1 { st.memset_zeros(&mut ws.d_nt_gsd)?; }
                            if cap_s >= 1 { st.memset_zeros(&mut ws.d_nt_gss)?; }
                            if do_dir != 0 && cap_d >= 1 { st.memset_zeros(&mut ws.d_nt_gsr)?; }
                            let mut bbs = st.launch_builder(&kernels.fn_nedo38_tr_bwd_symnorm);
                            bbs.arg(&ws.d_nt_gcd).arg(&ws.d_nt_gcs);
                            if do_dir != 0 { bbs.arg(&ws.d_nt_gcr); } else { bbs.arg(&zero_u64); }
                            bbs.arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                            if do_dir != 0 { bbs.arg(&ws.d_nt_cr_raw); } else { bbs.arg(&zero_u64); }
                            if !spec_only && cap_d >= 1 { bbs.arg(&ws.d_nt_sd[k]); } else { bbs.arg(&zero_u64); }
                            if cap_s >= 1 { bbs.arg(&ws.d_nt_ss[k]); } else { bbs.arg(&zero_u64); }
                            if do_dir != 0 && cap_d >= 1 { bbs.arg(&ws.d_nt_sr); } else { bbs.arg(&zero_u64); }
                            bbs.arg(&mut ws.d_nt_gsd).arg(&mut ws.d_nt_gss).arg(&mut ws.d_nt_gsr);
                            bbs.arg(&n_i).arg(&sd).arg(&ss).arg(&do_dir).arg(&cap_d).arg(&cap_s).arg(&spec_only_i);
                            bbs.launch(grid_pad)?;
                        }
                        {
                            let mut bbe = st.launch_builder(&kernels.fn_nedo38_tr_bwd_edges);
                            bbe.arg(&ws.d_nedo_params).arg(&d_txy).arg(&d_gb).arg(&d_meta).arg(&d_var)
                                .arg(&ws.d_nt_h[0])
                                .arg(&ws.d_nt_cd_raw[k]).arg(&ws.d_nt_cs_raw[k]);
                            if do_dir != 0 { bbe.arg(&ws.d_nt_cr_raw); } else { bbe.arg(&zero_u64); }
                            bbe.arg(&ws.d_nt_dz_d[k]).arg(&ws.d_nt_dz_s[k]);
                            if do_dir != 0 { bbe.arg(&ws.d_nt_dz_r); } else { bbe.arg(&zero_u64); }
                            if !spec_only && cap_d >= 1 { bbe.arg(&ws.d_nt_sd[k]); } else { bbe.arg(&zero_u64); }
                            if cap_s >= 1 { bbe.arg(&ws.d_nt_ss[k]); } else { bbe.arg(&zero_u64); }
                            if do_dir != 0 && cap_d >= 1 { bbe.arg(&ws.d_nt_sr); } else { bbe.arg(&zero_u64); }
                            bbe.arg(&ws.d_nt_gcd).arg(&ws.d_nt_gcs);
                            if do_dir != 0 { bbe.arg(&ws.d_nt_gcr); } else { bbe.arg(&zero_u64); }
                            if !spec_only && cap_d >= 1 { bbe.arg(&ws.d_nt_gsd); } else { bbe.arg(&zero_u64); }
                            if cap_s >= 1 { bbe.arg(&ws.d_nt_gss); } else { bbe.arg(&zero_u64); }
                            if do_dir != 0 && cap_d >= 1 { bbe.arg(&ws.d_nt_gsr); } else { bbe.arg(&zero_u64); }
                            bbe.arg(&mut ws.d_nt_gh[0]).arg(&mut ws.d_nedo_g_params)
                                .arg(&n_i).arg(&k_i).arg(&sd).arg(&ss).arg(&node_mode).arg(&cap_d).arg(&cap_s).arg(&spec_only_i)
                                .arg(&w_i).arg(&h_i)
                                .arg(&fv[0]).arg(&fv[1]).arg(&fv[2]).arg(&rs[0]).arg(&rs[1]).arg(&rs[2]).arg(&us[0]).arg(&us[1]).arg(&us[2]).arg(&jx).arg(&jy);
                            bbe.launch(grid_pad)?;
                        }
                    }
                    let mut bbn = st.launch_builder(&kernels.fn_nedo_fast_bwd_node);
                    bbn.arg(&ws.d_nedo_params).arg(&d_gb)
                        .arg(&ws.d_nt_x[0]).arg(&ws.d_nt_z0[0]).arg(&ws.d_nt_a0[0])
                        .arg(&ws.d_nt_z1[0]).arg(&ws.d_nt_a1[0]).arg(&ws.d_nt_gh[0])
                        .arg(&mut ws.d_nedo_g_params).arg(&n_i).arg(&node_mode);
                    bbn.launch(grid_pad)?;
                }
            }
            let mut loss_f64 = 0.0f64;
            if !want_grad {
                let rd_f = st.clone_dtoh(&ws.d_nt_rd[3])?;
                let rs_f = st.clone_dtoh(&ws.d_nt_rs[3])?;
                let rr_f = st.clone_dtoh(&ws.d_nt_rr[1])?;
                let luma = |x: f32, y: f32, z: f32| -> f64 { 0.2126 * (x as f64) + 0.7152 * (y as f64) + 0.0722 * (z as f64) };
                let mut acc = 0.0f64;
                for i in 0..NEDO_INT_AREA {
                    let iy = i / NEDO_TILE_W;
                    let ix = i - iy * NEDO_TILE_W;
                    let pidx = (iy + NEDO_TILE_HALO) * NEDO_PAD_W + (ix + NEDO_TILE_HALO);
                    if !spec_only {
                        let d_den = (cg_d[i] as f64 + luma(rd0[pidx * 4], rd0[pidx * 4 + 1], rd0[pidx * 4 + 2]).abs() + eps_loss as f64).max(eps_loss as f64);
                        let r_den = (luma(rr0[pidx * 4], rr0[pidx * 4 + 1], rr0[pidx * 4 + 2]).abs() + eps_loss as f64).max(eps_loss as f64);
                        let (mut ld, mut lr) = (0.0, 0.0);
                        for c in 0..3 {
                            let ed = rd_f[pidx * 4 + c] as f64 - tgt_d[i * 4 + c] as f64;
                            let er = rr_f[pidx * 4 + c] as f64 - tgt_r[i * 4 + c] as f64;
                            ld += ed * ed; lr += er * er;
                        }
                        acc += ld / (d_den * d_den) + lr / (r_den * r_den);
                    }
                    let s_den = (cg_s[i] as f64 + luma(rs0[pidx * 4], rs0[pidx * 4 + 1], rs0[pidx * 4 + 2]).abs() + eps_loss as f64).max(eps_loss as f64);
                    let mut ls = 0.0;
                    for c in 0..3 {
                        let es = rs_f[pidx * 4 + c] as f64 - tgt_s[i * 4 + c] as f64;
                        ls += es * es;
                    }
                    acc += ls / (s_den * s_den);
                }
                loss_f64 = acc / (NEDO_INT_AREA as f64);
            }
            let g = if want_grad { st.clone_dtoh(&ws.d_nedo_g_params)? } else { Vec::new() };
            Ok((loss_f64, g))
        };

        let (_, g_ana) = eval_tile(self, &p_host, true)?;
        let probe_idxs = vec![5, 200, 390, 500, 965, 1050, 1200, 1210, 1225, 1245, 1270, 1280, 1281, 1282];
        let eps_fd = 5e-3f32;
        let mut max_rel_fd = 0.0f64;
        for &pi in &probe_idxs {
            let mut pp = p_host.clone();
            pp[pi] += eps_fd;
            let (lp, _) = eval_tile(self, &pp, false)?;
            pp[pi] = p_host[pi] - eps_fd;
            let (lm, _) = eval_tile(self, &pp, false)?;
            let g_fd = (lp - lm) / (2.0 * eps_fd as f64);
            let ga = g_ana[pi] as f64;
            let rel = (ga - g_fd).abs() / (ga.abs().max(g_fd.abs()).max(1e-4));
            if rel > 1e-2 {
                eprintln!("[nedo38_fd] cap_d={cap_d} cap_s={cap_s} spec={spec_only} pi={pi}: ga={ga:.6e} g_fd={g_fd:.6e} rel={rel:.6}");
            }
            if rel > max_rel_fd { max_rel_fd = rel; }
        }
        self.configure_nedo(eng, kernels, self.nedo_cfg, seed)?;
        Ok((sym_err, max_prin_viol, cons_err, init_parity_err, max_rel_fd))
    }

    /// Capture one live `gi_mode = 19` frame's exact pre-denoiser buffers + `spp`-spp MC ground truth for offline KPCN training.
    pub fn capture_kpcn_sample(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        spp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>), DriverError> {
        let _ = self.render_frame_ex(eng, kernels, cam, cfg, seed, 0, false)?;
        let st = &eng.stream;
        let prev_cur = 1 - (self.frame_idx & 1);
        let diff_cur = st.clone_dtoh(&self.d_kpcn_diff_cur)?;
        let spec_cur = st.clone_dtoh(&self.d_kpcn_spec_cur)?;
        let dir_cur = st.clone_dtoh(&self.d_direct_diff)?;
        let vol = st.clone_dtoh(&self.d_vol_shaft)?;
        let pos_t = st.clone_dtoh(&self.d_g_pos_t[prev_cur])?;
        let norm_r = st.clone_dtoh(&self.d_g_norm_r[prev_cur])?;
        let diff_alb = st.clone_dtoh(&self.d_g_diff_alb)?;
        let spec_alb = st.clone_dtoh(&self.d_g_spec_alb)?;
        let emit = st.clone_dtoh(&self.d_g_emit)?;
        let mat_id = st.clone_dtoh(&self.d_g_mat_id[prev_cur])?;
        let spec_hit_t = st.clone_dtoh(&self.d_spec_hit_t)?;
        let warp_d = st.clone_dtoh(&self.d_kpcn_warp_d)?;
        let warp_s = st.clone_dtoh(&self.d_kpcn_warp_s)?;
        let warp_h2 = st.clone_dtoh(&self.d_nrw_warp_idx)?;
        let (gt_hdr, _) = self.render_pure_mc(eng, kernels, cam, spp, 6, true, seed ^ 0xBEEF_CAFE)?;
        Ok((diff_cur, spec_cur, dir_cur, vol, pos_t, norm_r, diff_alb, spec_alb, emit, mat_id, spec_hit_t, warp_d, warp_s, warp_h2, gt_hdr))
    }

    /// Zero-Data Online Nonlinear-N2N KPN + Contiguous ReBLUR Reconstruction & Live Online Training (`gi_mode == 17`).
    /// - 0 offline weights, 0 training datasets, 0 RGB hallucination; strictly convex positive spatial/temporal weights.
    /// - `cfg.unc_mode`:
    ///   - 0: Full `ZeroData_N2N_KPN` (ReBLUR invariants + live N2N-trained KPN control multipliers)
    ///   - 1: `ZeroData_ReBLUR_Fixed` ablation (ReBLUR invariants only, fixed `ctrl = 1.0`, 0 KPN)
    ///   - 2: `Null_Untrained_KPN` (randomized KPN outputs, 0 KPN training steps)
    ///   - 3: `Null_UniformKernel` (uniform spatial weights without tangent-plane/YCoCg/hitDist edge stopping)
    fn run_kpn_reblur_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        cur: usize,
        prv: usize,
        has_prev: i32,
        seed: u64,
        ext_rgba8_dev_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let dual_i = if cfg.dual_lobe { 1i32 } else { 0i32 };
        let ntex_i = self.num_textures as i32;
        let nem_i = self.num_emissives as i32;
        let use_alias_i = if cfg.use_alias_table { 1i32 } else { 0i32 };
        let null_ptr: u64 = 0;
        let pcam = self.prev_cam.unwrap_or(*cam);
        let (_, _, _, pfu, pru, puu, pinv_w, pinv_h) = cam_basis(&pcam, w, h);
        let (pjx, pjy) = self.prev_jitter;
        let use_kpn_i = if cfg.gi_mode == 17 && (cfg.unc_mode == 0 || cfg.unc_mode == 2) && !cfg.blind_zero { 1i32 } else { 0i32 };
        let uniform_null_i = if cfg.gi_mode == 17 && cfg.unc_mode == 3 { 1i32 } else { 0i32 };
        let ec_mode_i = if cfg.gi_mode == 18 && cfg.unc_mode != 4 { 1i32 } else { 0i32 };

        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        fn split_pair<T>(pair: &mut [T; 2], cur: usize) -> (&T, &mut T) {
            let (a, b) = pair.split_at_mut(1);
            if cur == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
        }

        unsafe {
            if cfg.use_svgf {
                // 1. Predict pixelwise convex filter controls via EMA KPN (or identity 1.0 when use_kpn_i == 0)
                let mut bkp = st.launch_builder(&kernels.fn_kpn_predict);
                bkp.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_motion)
                    .arg(&self.d_diff_raw)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_diff_hlen[prv])
                    .arg(&self.d_spec_hlen[prv])
                    .arg(&self.d_kpn_params_ema)
                    .arg(&self.d_world_box)
                    .arg(&mut self.d_kpn_ctrl0)
                    .arg(&mut self.d_kpn_ctrl1)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&use_kpn_i);
                bkp.launch(grid_pix)?;

                // 2. Parallax + Surface Dual Specular & Diffuse Temporal ReBLUR
                let (dh_prv, dh_cur) = split_pair(&mut self.d_diff_hist_ir, cur);
                let (dm_prv, dm_cur) = split_pair(&mut self.d_diff_mom, cur);
                let (dl_prv, dl_cur) = split_pair(&mut self.d_diff_hlen, cur);
                let (sh_prv, sh_cur) = split_pair(&mut self.d_spec_hist_ir, cur);
                let (sm_prv, sm_cur) = split_pair(&mut self.d_spec_mom, cur);
                let (sl_prv, sl_cur) = split_pair(&mut self.d_spec_hlen, cur);

                let mut bkt = st.launch_builder(&kernels.fn_kpn_temporal);
                bkt.arg(&self.d_diff_raw)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(dh_prv).arg(dm_prv).arg(dl_prv)
                    .arg(sh_prv).arg(sm_prv).arg(sl_prv)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_kpn_ctrl0)
                    .arg(dh_cur).arg(dm_cur).arg(dl_cur)
                    .arg(sh_cur).arg(sm_cur).arg(sl_cur)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                    .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                    .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                    .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                    .arg(&pinv_w).arg(&pinv_h)
                    .arg(&pjx).arg(&pjy)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&ec_mode_i);
                bkt.launch(grid_pix)?;

                // 3. Contiguous ReBLUR Spatial Passes (step = 1, 3, 7) -> outputs into d_pong & d_sping
                let s1 = 1i32;
                let s3 = 3i32;
                let s7 = 7i32;
                let mut bks1 = st.launch_builder(&kernels.fn_kpn_spatial);
                bks1.arg(&self.d_diff_hist_ir[cur])
                    .arg(&self.d_diff_mom[cur])
                    .arg(&self.d_diff_hlen[cur])
                    .arg(&self.d_spec_hist_ir[cur])
                    .arg(&self.d_spec_mom[cur])
                    .arg(&self.d_spec_hlen[cur])
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_kpn_ctrl0)
                    .arg(&self.d_kpn_ctrl1)
                    .arg(&mut self.d_pong)
                    .arg(&mut self.d_sping)
                    .arg(&w_i).arg(&h_i).arg(&s1).arg(&uniform_null_i).arg(&ec_mode_i);
                bks1.launch(grid_pix)?;

                let mut bks2 = st.launch_builder(&kernels.fn_kpn_spatial);
                bks2.arg(&self.d_pong)
                    .arg(&self.d_diff_mom[cur])
                    .arg(&self.d_diff_hlen[cur])
                    .arg(&self.d_sping)
                    .arg(&self.d_spec_mom[cur])
                    .arg(&self.d_spec_hlen[cur])
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_kpn_ctrl0)
                    .arg(&self.d_kpn_ctrl1)
                    .arg(&mut self.d_ping)
                    .arg(&mut self.d_spong)
                    .arg(&w_i).arg(&h_i).arg(&s3).arg(&uniform_null_i).arg(&ec_mode_i);
                bks2.launch(grid_pix)?;

                let mut bks3 = st.launch_builder(&kernels.fn_kpn_spatial);
                bks3.arg(&self.d_ping)
                    .arg(&self.d_diff_mom[cur])
                    .arg(&self.d_diff_hlen[cur])
                    .arg(&self.d_spong)
                    .arg(&self.d_spec_mom[cur])
                    .arg(&self.d_spec_hlen[cur])
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_kpn_ctrl0)
                    .arg(&self.d_kpn_ctrl1)
                    .arg(&mut self.d_pong)
                    .arg(&mut self.d_sping)
                    .arg(&w_i).arg(&h_i).arg(&s7).arg(&uniform_null_i).arg(&ec_mode_i);
                bks3.launch(grid_pix)?;

                // 4. Direct Lighting & Volumetric Shaft Reconstruction
                let (dha, dhb) = self.d_direct_hist.split_at_mut(1);
                let (dma, dmb) = self.d_direct_mom.split_at_mut(1);
                let (dla, dlb) = self.d_direct_hlen.split_at_mut(1);
                let (dir_hp, dir_hc) = if cur == 0 { (&dhb[0], &mut dha[0]) } else { (&dha[0], &mut dhb[0]) };
                let (dir_mp, dir_mc) = if cur == 0 { (&dmb[0], &mut dma[0]) } else { (&dma[0], &mut dmb[0]) };
                let (dir_lp, dir_lc) = if cur == 0 { (&dlb[0], &mut dla[0]) } else { (&dla[0], &mut dlb[0]) };
                let mut bdt = st.launch_builder(&kernels.fn_direct_temporal);
                bdt.arg(&self.d_direct_diff)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(dir_hp).arg(dir_mp).arg(dir_lp)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(dir_hc).arg(dir_mc).arg(dir_lc)
                    .arg(&w_i).arg(&h_i).arg(&has_prev);
                bdt.launch(grid_pix)?;

                let mut bkd1 = st.launch_builder(&kernels.fn_kpn_direct);
                bkd1.arg(&self.d_direct_hist[cur])
                    .arg(&self.d_direct_mom[cur])
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&mut self.d_direct_pong)
                    .arg(&w_i).arg(&h_i).arg(&s1);
                bkd1.launch(grid_pix)?;

                let mut bkd2 = st.launch_builder(&kernels.fn_kpn_direct);
                bkd2.arg(&self.d_direct_pong)
                    .arg(&self.d_direct_mom[cur])
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&mut self.d_direct_ping)
                    .arg(&w_i).arg(&h_i).arg(&s3);
                bkd2.launch(grid_pix)?;

                let step2 = 2i32;
                let mut bv_vol = st.launch_builder(&kernels.fn_vol_smooth);
                bv_vol.arg(&self.d_vol_shaft)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&mut self.d_vol_smooth)
                    .arg(&w_i).arg(&h_i).arg(&step2);
                bv_vol.launch(grid_pix)?;

                // 5. Composite + Specular-Aware TAA
                let mut bcomp = st.launch_builder(&kernels.fn_dual_composite);
                bcomp.arg(&self.d_pong)
                    .arg(&self.d_sping)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_env)
                    .arg(&mut self.d_taa_raw)
                    .arg(&null_ptr)
                    .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&cfg.exposure)
                    .arg(&self.d_direct_ping).arg(&self.d_vol_smooth);
                if cfg.use_shadow_head {
                    bcomp.arg(&self.d_v5_shad_pred_unc);
                } else {
                    bcomp.arg(&null_ptr);
                }
                bcomp.launch(grid_pix)?;

                let (ta, tb) = self.d_taa_hist.split_at_mut(1);
                let (taa_hp, taa_hc) = if cur == 0 { (&tb[0], &mut ta[0]) } else { (&ta[0], &mut tb[0]) };
                let mut btaa = st.launch_builder(&kernels.fn_taa_resolve);
                btaa.arg(&self.d_taa_raw)
                    .arg(taa_hp)
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(taa_hc)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&cfg.exposure)
                    .arg(&self.d_g_norm_r[cur]).arg(&self.d_g_spec_alb);
                btaa.launch(grid_pix)?;

                // 6. Live Zero-Data Online Nonlinear Noise2Noise Adaptation (KPN_SPLIT_COUNT = 2048 split targets)
                if cfg.gi_mode == 17 && cfg.unc_mode == 0 && !cfg.blind_zero && cfg.use_nrc && cfg.train_steps > 0 {
                    let s_kpn = seed ^ ((self.frame_idx as u64).wrapping_mul(0xD6E8FEB86659FD93));
                    let n_split_i = KPN_SPLIT_COUNT as i32;
                    let grid_split = LaunchConfig {
                        grid_dim: (div_ceil(KPN_SPLIT_COUNT, 128), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let grid_kpn_p = LaunchConfig {
                        grid_dim: (div_ceil(KPN_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };

                    let mut bkcol = st.launch_builder(&kernels.fn_tlas_kpn_collect);
                    bkcol.arg(&self.d_tlas_nodes)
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
                        .arg(&mut self.d_kpn_split_pix)
                        .arg(&mut self.d_kpn_split_diff)
                        .arg(&mut self.d_kpn_split_spec)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&n_split_i).arg(&s_kpn);
                    bkcol.launch(grid_split)?;

                    st.memset_zeros(&mut self.d_kpn_grads)?;
                    let mut bkgrad = st.launch_builder(&kernels.fn_kpn_train_grads);
                    bkgrad.arg(&self.d_kpn_split_pix)
                        .arg(&self.d_kpn_split_diff)
                        .arg(&self.d_kpn_split_spec)
                        .arg(&n_split_i)
                        .arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&self.d_g_diff_alb)
                        .arg(&self.d_g_spec_alb)
                        .arg(&self.d_g_motion)
                        .arg(&self.d_diff_raw)
                        .arg(&self.d_spec_raw)
                        .arg(&self.d_diff_hist_ir[cur])
                        .arg(&self.d_spec_hist_ir[cur])
                        .arg(&self.d_diff_hist_ir[prv])
                        .arg(&self.d_spec_hist_ir[prv])
                        .arg(&self.d_diff_hlen[cur])
                        .arg(&self.d_spec_hlen[cur])
                        .arg(&self.d_spec_hit_t)
                        .arg(&self.d_g_pos_t[prv])
                        .arg(&self.d_kpn_params)
                        .arg(&self.d_world_box)
                        .arg(&mut self.d_kpn_grads)
                        .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                        .arg(&w_i).arg(&h_i).arg(&has_prev);
                    bkgrad.launch(grid_split)?;

                    self.kpn_adam_step += 1;
                    let step_i = self.kpn_adam_step as i32;
                    let kpn_lr = (cfg.lr * 0.45f32).clamp(1e-3, 8e-3);
                    let kpn_ema = cfg.ema_decay.clamp(0.80, 0.99);
                    let mut bka = st.launch_builder(&kernels.fn_kpn_adamw_ema);
                    bka.arg(&mut self.d_kpn_params)
                        .arg(&mut self.d_kpn_params_ema)
                        .arg(&mut self.d_kpn_m)
                        .arg(&mut self.d_kpn_v)
                        .arg(&self.d_kpn_grads)
                        .arg(&kpn_lr)
                        .arg(&kpn_ema)
                        .arg(&step_i);
                    bka.launch(grid_kpn_p)?;
                }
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
                    .arg(&w_i).arg(&h_i).arg(&dual_i).arg(&cfg.exposure)
                    .arg(&self.d_direct_diff).arg(&self.d_vol_shaft);
                if cfg.use_shadow_head {
                    bcomp.arg(&self.d_v5_shad_pred_unc);
                } else {
                    bcomp.arg(&null_ptr);
                }
                bcomp.launch(grid_pix)?;
            }
        }
        Ok(())
    }

    fn run_pure_neural_recon_and_composite(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        cur: usize,
        prv: usize,
        has_prev: i32,
        ext_rgba8_dev_ptr: u64,
    ) -> Result<(), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let total = w * h;
        let w_i = w as i32;
        let h_i = h as i32;
        let blind_i = if cfg.blind_zero { 1i32 } else { 0i32 };
        let ab_mode = cfg.unc_mode as i32;
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        fn split_pair<T>(pair: &mut [T; 2], cur: usize) -> (&T, &mut T) {
            let (a, b) = pair.split_at_mut(1);
            if cur == 0 { (&b[0], &mut a[0]) } else { (&a[0], &mut b[0]) }
        }

        if cfg.gi_mode == 16 {
            let w2 = (w / 2).max(1);
            let h2 = (h / 2).max(1);
            let grid_pack = LaunchConfig {
                grid_dim: (div_ceil(w2, 32), div_ceil(h2, 2), 1),
                block_dim: (32, 2, 1),
                shared_mem_bytes: 0,
            };
            let grid_full2d = LaunchConfig {
                grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let use_nf_i = if cfg.use_nrc && !cfg.blind_zero { 1i32 } else { 0i32 };
            let pcam = self.prev_cam.unwrap_or(*cam);
            let (_, _, _, pfu, pru, puu, pinv_w, pinv_h) = cam_basis(&pcam, w, h);
            let (pjx, pjy) = self.prev_jitter;

            unsafe {
                let mut bpg = st.launch_builder(&kernels.fn_nrw2_pregather_full);
                bpg.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_direct_diff)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_nf_diff_irrad)
                    .arg(&self.d_probe_diff)
                    .arg(&self.d_probe_spec)
                    .arg(&self.d_probe_mask)
                    .arg(&self.d_spec_hit_t)
                    .arg(&self.d_nrw2_spec_hist[prv])
                    .arg(&mut self.d_nrw2_probe_gth)
                    .arg(&mut self.d_nrw2_dd_filt)
                    .arg(&mut self.d_nrw2_ds_filt)
                    .arg(&mut self.d_nrw2_spec_cb)
                    .arg(&mut self.d_nrw2_w_up)
                    .arg(&mut self.d_nrw2_warp_full)
                    .arg(&mut self.d_nrw2_spec_warp_full)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&use_nf_i)
                    .arg(&cam.pos[0]).arg(&cam.pos[1]).arg(&cam.pos[2])
                    .arg(&pcam.pos[0]).arg(&pcam.pos[1]).arg(&pcam.pos[2])
                    .arg(&pfu[0]).arg(&pfu[1]).arg(&pfu[2])
                    .arg(&pru[0]).arg(&pru[1]).arg(&pru[2])
                    .arg(&puu[0]).arg(&puu[1]).arg(&puu[2])
                    .arg(&pinv_w).arg(&pinv_h)
                    .arg(&pjx).arg(&pjy);
                bpg.launch(grid_full2d)?;

                let (h_prv, _h_cur_unused) = split_pair(&mut self.d_nrw2_h_hist, cur);
                let mut bp = st.launch_builder(&kernels.fn_nrw2_pack_unshuffle_nhwc);
                bp.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_nrw2_dd_filt)
                    .arg(&self.d_nf_diff_irrad)
                    .arg(&self.d_nf_spec_irrad)
                    .arg(&self.d_nrw2_probe_gth)
                    .arg(&self.d_nrw2_spec_cb)
                    .arg(&self.d_probe_mask)
                    .arg(&self.d_nrw2_warp_full)
                    .arg(&self.d_nrw2_ind_d_hist[prv])
                    .arg(h_prv)
                    .arg(&mut self.d_nrw_in0)
                    .arg(&mut self.d_nrw_warp_idx)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i).arg(&use_nf_i);
                bp.launch(grid_pack)?;
            }
            self.run_wmma2_unet_forward_device(eng, kernels)?;
            unsafe {
                let (_h_prv2, h_cur) = split_pair(&mut self.d_nrw2_h_hist, cur);
                let (dd_prv, dd_cur) = split_pair(&mut self.d_nrw2_dir_d_hist, cur);
                let (ds_prv, ds_cur) = split_pair(&mut self.d_nrw2_dir_s_hist, cur);
                let (id_prv, id_cur) = split_pair(&mut self.d_nrw2_ind_d_hist, cur);
                let (sp_prv, sp_cur) = split_pair(&mut self.d_nrw2_spec_hist, cur);
                let mut bdc = st.launch_builder(&kernels.fn_nrw2_decode_composite);
                bdc.arg(&self.d_nrw_t0a)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_vol_shaft)
                    .arg(&self.d_direct_diff)
                    .arg(&self.d_nrw2_dd_filt)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_nrw2_ds_filt)
                    .arg(&self.d_nf_diff_irrad)
                    .arg(&self.d_nf_spec_irrad)
                    .arg(&self.d_nrw2_probe_gth)
                    .arg(&self.d_nrw2_spec_cb)
                    .arg(&self.d_nrw2_w_up)
                    .arg(&self.d_nrw2_warp_full)
                    .arg(&self.d_nrw2_spec_warp_full)
                    .arg(dd_prv).arg(ds_prv).arg(id_prv).arg(sp_prv)
                    .arg(dd_cur).arg(ds_cur).arg(id_cur).arg(sp_cur)
                    .arg(h_cur)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i).arg(&use_nf_i).arg(&cfg.exposure);
                bdc.launch(grid_full2d)?;
            }
            return Ok(());
        }

        if cfg.gi_mode == 12 || cfg.unc_mode == 2 {
            // Option 1 (PureNeural_Online, zero SVGF, zero TAA!) OR Null_NoRecon / Null_RawSparseNoNet
            unsafe {
                if cfg.gi_mode == 12 && cfg.use_nrc && cfg.unc_mode == 0 && !cfg.blind_zero {
                    let jx_p = (self.frame_idx & 3) as i32;
                    let jy_p = ((self.frame_idx >> 2) & 3) as i32;
                    let tw = div_ceil(w, 4) as usize;
                    let th = div_ceil(h, 4) as usize;
                    let grid_probes = LaunchConfig {
                        grid_dim: (div_ceil(tw, 16), div_ceil(th, 16), 1),
                        block_dim: (16, 16, 1),
                        shared_mem_bytes: 0,
                    };
                    st.memset_zeros(&mut self.d_or_grads)?;
                    let mut btr = st.launch_builder(&kernels.fn_orecon_train_probes);
                    btr.arg(&self.d_g_pos_t[cur])
                        .arg(&self.d_g_norm_r[cur])
                        .arg(&self.d_g_mat_id[cur])
                        .arg(&self.d_g_motion)
                        .arg(&self.d_direct_diff)
                        .arg(&self.d_spec_raw)
                        .arg(&self.d_nf_diff_irrad)
                        .arg(&self.d_nf_spec_irrad)
                        .arg(&self.d_probe_diff)
                        .arg(&self.d_probe_spec)
                        .arg(&self.d_recon_diff_hist[prv])
                        .arg(&self.d_recon_spec_hist[prv])
                        .arg(&self.d_g_pos_t[prv])
                        .arg(&self.d_g_norm_r[prv])
                        .arg(&self.d_g_mat_id[prv])
                        .arg(&self.d_or_params)
                        .arg(&mut self.d_or_grads)
                        .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i).arg(&jx_p).arg(&jy_p);
                    btr.launch(grid_probes)?;

                    self.or_adam_step += 1;
                    let step_i = self.or_adam_step as i32;
                    let or_lr = (cfg.lr * 0.6f32).min(0.01f32);
                    let cfg_or_adam = LaunchConfig {
                        grid_dim: (div_ceil(OR_TOTAL_PARAMS, 256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut ba = st.launch_builder(&kernels.fn_orecon_adamw);
                    ba.arg(&mut self.d_or_params)
                        .arg(&mut self.d_or_m)
                        .arg(&mut self.d_or_v)
                        .arg(&self.d_or_grads)
                        .arg(&or_lr).arg(&step_i);
                    ba.launch(cfg_or_adam)?;
                }

                let jx_p = (self.frame_idx & 3) as i32;
                let jy_p = ((self.frame_idx >> 2) & 3) as i32;
                let (rd_prv, rd_cur) = split_pair(&mut self.d_recon_diff_hist, cur);
                let (rs_prv, rs_cur) = split_pair(&mut self.d_recon_spec_hist, cur);
                let mut binf = st.launch_builder(&kernels.fn_orecon_infer_composite);
                binf.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_direct_diff)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_vol_shaft)
                    .arg(&self.d_nf_diff_irrad)
                    .arg(&self.d_nf_spec_irrad)
                    .arg(&self.d_probe_diff)
                    .arg(&self.d_probe_spec)
                    .arg(rd_prv).arg(rs_prv)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_or_params)
                    .arg(rd_cur).arg(rs_cur)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i).arg(&ab_mode).arg(&cfg.exposure).arg(&jx_p).arg(&jy_p);
                let grid_or_2d = LaunchConfig {
                    grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
                    block_dim: (16, 16, 1),
                    shared_mem_bytes: 0,
                };
                binf.launch(grid_or_2d)?;
            }
            return Ok(());
        }

        if cfg.gi_mode == 15 {
            // NeuralPT_WMMA (exp_025): Zero SVGF, Zero Karis TAA; FP16 WMMA Recurrent PixelUnshuffle U-Net
            let w2 = (w / 2).max(1);
            let h2 = (h / 2).max(1);
            let grid_pack = LaunchConfig {
                grid_dim: (div_ceil(w2, 32), div_ceil(h2, 2), 1),
                block_dim: (32, 2, 1),
                shared_mem_bytes: 0,
            };
            let grid_full2d = LaunchConfig {
                grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
                block_dim: (16, 16, 1),
                shared_mem_bytes: 0,
            };
            let use_nf_i = if cfg.use_nrc && !cfg.blind_zero { 1i32 } else { 0i32 };
            unsafe {
                let (h_prv, _h_cur_unused) = split_pair(&mut self.d_nrw_h_hist, cur);
                let mut bp = st.launch_builder(&kernels.fn_nrw_pack_unshuffle_nhwc);
                bp.arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_norm_r[cur])
                    .arg(&self.d_g_motion)
                    .arg(&self.d_g_pos_t[prv])
                    .arg(&self.d_g_norm_r[prv])
                    .arg(&self.d_g_mat_id[cur])
                    .arg(&self.d_g_mat_id[prv])
                    .arg(&self.d_direct_diff)
                    .arg(&self.d_spec_raw)
                    .arg(&self.d_nf_diff_irrad)
                    .arg(&self.d_nf_spec_irrad)
                    .arg(&self.d_probe_diff)
                    .arg(&self.d_probe_spec)
                    .arg(&self.d_probe_mask)
                    .arg(h_prv)
                    .arg(&mut self.d_nrw_in0)
                    .arg(&mut self.d_nrw_warp_idx)
                    .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i).arg(&use_nf_i);
                bp.launch(grid_pack)?;
            }
            self.run_wmma_unet_forward_device(eng, kernels)?;
            unsafe {
                let (_h_prv2, h_cur) = split_pair(&mut self.d_nrw_h_hist, cur);
                let mut bdc = st.launch_builder(&kernels.fn_nrw_decode_composite);
                bdc.arg(&self.d_nrw_t0a)
                    .arg(&self.d_g_pos_t[cur])
                    .arg(&self.d_g_diff_alb)
                    .arg(&self.d_g_spec_alb)
                    .arg(&self.d_g_emit)
                    .arg(&self.d_vol_shaft)
                    .arg(&self.d_nf_diff_irrad)
                    .arg(&self.d_nf_spec_irrad)
                    .arg(h_cur)
                    .arg(&mut self.d_out_rgb)
                    .arg(&ext_rgba8_dev_ptr)
                    .arg(&w_i).arg(&h_i).arg(&use_nf_i).arg(&cfg.exposure);
                bdc.launch(grid_full2d)?;
            }
            return Ok(());
        }

        // Option 3: OfflineGen_ZeroShot (gi_mode=13) & OfflineGen_OnlineAdapt (gi_mode=14)
        let total_i = total as i32;
        if cfg.gi_mode == 14 {
            unsafe {
                let mut bm = st.launch_builder(&kernels.fn_nf_merge_probes);
                bm.arg(&mut self.d_nf_diff_irrad)
                    .arg(&mut self.d_nf_spec_irrad)
                    .arg(&self.d_probe_diff)
                    .arg(&self.d_probe_spec)
                    .arg(&self.d_probe_mask)
                    .arg(&total_i);
                bm.launch(grid_pix)?;
            }
        }
        let gi_diff_buf = if cfg.gi_mode == 14 { &self.d_nf_diff_irrad } else { &self.d_probe_diff };
        let gi_spec_buf = if cfg.gi_mode == 14 { &self.d_nf_spec_irrad } else { &self.d_probe_spec };
        unsafe {
            let mut bpk = st.launch_builder(&kernels.fn_unet_pack_input);
            bpk.arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_norm_r[cur])
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_mat_id[cur])
                .arg(&self.d_g_motion)
                .arg(&self.d_direct_diff)
                .arg(&self.d_spec_raw)
                .arg(gi_diff_buf)
                .arg(gi_spec_buf)
                .arg(&self.d_probe_mask)
                .arg(&self.d_recon_diff_hist[prv])
                .arg(&self.d_recon_spec_hist[prv])
                .arg(&self.d_g_pos_t[prv])
                .arg(&self.d_g_norm_r[prv])
                .arg(&self.d_g_mat_id[prv])
                .arg(&mut self.d_unet_in)
                .arg(&w_i).arg(&h_i).arg(&has_prev).arg(&blind_i);
            bpk.launch(grid_pix)?;
        }

        self.run_unet_forward_device(eng, kernels)?;

        unsafe {
            let (rd_prv, rd_cur) = split_pair(&mut self.d_recon_diff_hist, cur);
            let (rs_prv, rs_cur) = split_pair(&mut self.d_recon_spec_hist, cur);
            let _ = (rd_prv, rs_prv);
            let mut bdc = st.launch_builder(&kernels.fn_unet_decode_composite);
            bdc.arg(&self.d_unet_out12)
                .arg(&self.d_g_pos_t[cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_emit)
                .arg(&self.d_vol_shaft)
                .arg(rd_cur).arg(rs_cur)
                .arg(&mut self.d_out_rgb)
                .arg(&ext_rgba8_dev_ptr)
                .arg(&w_i).arg(&h_i).arg(&cfg.exposure);
            bdc.launch(grid_pix)?;
        }
        Ok(())
    }

    /// Capture one frame of exact OfflineGen_UNet [24,H,W] input + [10,H,W] aux modulation + converged MC GT!
    pub fn capture_offline_unet_sample(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        spp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), DriverError> {
        let _ = self.render_frame_ex(eng, kernels, cam, cfg, seed, 0, false)?;
        let st = &eng.stream;
        let w_i = self.width as i32;
        let h_i = self.height as i32;
        let prev_cur = 1 - (self.frame_idx & 1);
        let grid_pix = LaunchConfig {
            grid_dim: (div_ceil(self.width * self.height, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut ba = st.launch_builder(&kernels.fn_unet_pack_aux10);
            ba.arg(&self.d_g_pos_t[prev_cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_emit)
                .arg(&self.d_vol_shaft)
                .arg(&mut self.d_unet_aux10)
                .arg(&w_i).arg(&h_i);
            ba.launch(grid_pix)?;
        }
        let unet_in = st.clone_dtoh(&self.d_unet_in)?;
        let aux10 = st.clone_dtoh(&self.d_unet_aux10)?;
        let (gt_hdr, _) = self.render_pure_mc(eng, kernels, cam, spp, 6, true, seed ^ 0xBEEF_CAFE)?;
        Ok((unet_in, aux10, gt_hdr))
    }

    pub fn capture_wmma_unet_buffers(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        spp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<i32>, Vec<f32>), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let w_i = w as i32;
        let h_i = h as i32;
        let prev_cur = 1 - (self.frame_idx & 1);
        let use_nf_i = if cfg.use_nrc && !cfg.blind_zero { 1i32 } else { 0i32 };
        let grid2d = LaunchConfig {
            grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bp = st.launch_builder(&kernels.fn_nrw_pack_capture_nchw);
            bp.arg(&self.d_nrw_in0)
                .arg(&self.d_g_pos_t[prev_cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_emit)
                .arg(&self.d_vol_shaft)
                .arg(&self.d_nf_diff_irrad)
                .arg(&self.d_nf_spec_irrad)
                .arg(&mut self.d_nrw_pix24_tmp)
                .arg(&mut self.d_nrw_aux16)
                .arg(&w_i).arg(&h_i).arg(&use_nf_i);
            bp.launch(grid2d)?;
        }
        let pix24 = st.clone_dtoh(&self.d_nrw_pix24_tmp)?;
        let aux16 = st.clone_dtoh(&self.d_nrw_aux16)?;
        let warp_idx = st.clone_dtoh(&self.d_nrw_warp_idx)?;
        let (gt_hdr, _) = self.render_pure_mc(eng, kernels, cam, spp, 6, true, seed ^ 0xBEEF_CAFE)?;
        Ok((pix24, aux16, warp_idx, gt_hdr))
    }

    pub fn capture_wmma_unet_sample(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        spp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<i32>, Vec<f32>), DriverError> {
        let _ = self.render_frame_ex(eng, kernels, cam, cfg, seed, 0, false)?;
        self.capture_wmma_unet_buffers(eng, kernels, cam, cfg, seed, spp)
    }

    pub fn capture_wmma2_unet_buffers(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        spp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>), DriverError> {
        let st = &eng.stream;
        let w = self.width;
        let h = self.height;
        let w_i = w as i32;
        let h_i = h as i32;
        let prev_cur = 1 - (self.frame_idx & 1);
        let use_nf_i = if cfg.use_nrc && !cfg.blind_zero { 1i32 } else { 0i32 };
        let grid2d = LaunchConfig {
            grid_dim: (div_ceil(w, 16), div_ceil(h, 16), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            let mut bp = st.launch_builder(&kernels.fn_nrw2_capture_pack);
            bp.arg(&self.d_nrw_in0)
                .arg(&self.d_g_pos_t[prev_cur])
                .arg(&self.d_g_norm_r[prev_cur])
                .arg(&self.d_g_diff_alb)
                .arg(&self.d_g_spec_alb)
                .arg(&self.d_g_emit)
                .arg(&self.d_vol_shaft)
                .arg(&self.d_direct_diff)
                .arg(&self.d_nrw2_dd_filt)
                .arg(&self.d_spec_raw)
                .arg(&self.d_nrw2_ds_filt)
                .arg(&self.d_nf_diff_irrad)
                .arg(&self.d_nf_spec_irrad)
                .arg(&self.d_nrw2_probe_gth)
                .arg(&self.d_nrw2_spec_cb)
                .arg(&self.d_nrw2_w_up)
                .arg(&mut self.d_nrw_pix24_tmp)
                .arg(&mut self.d_nrw2_aux39)
                .arg(&w_i).arg(&h_i).arg(&use_nf_i);
            bp.launch(grid2d)?;
        }
        let pix24 = st.clone_dtoh(&self.d_nrw_pix24_tmp)?;
        let aux39 = st.clone_dtoh(&self.d_nrw2_aux39)?;
        let warp_full = st.clone_dtoh(&self.d_nrw2_warp_full)?;
        let spec_warp_full = st.clone_dtoh(&self.d_nrw2_spec_warp_full)?;
        let warp_h2 = st.clone_dtoh(&self.d_nrw_warp_idx)?;
        let (gt_hdr, _) = self.render_pure_mc(eng, kernels, cam, spp, 6, true, seed ^ 0xBEEF_CAFE)?;
        Ok((pix24, aux39, warp_full, spec_warp_full, warp_h2, gt_hdr))
    }

    pub fn capture_wmma2_unet_sample(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        spp: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<f32>), DriverError> {
        let _ = self.render_frame_ex(eng, kernels, cam, cfg, seed, 0, false)?;
        self.capture_wmma2_unet_buffers(eng, kernels, cam, cfg, seed, spp)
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

    /// Diagnostic read-only split readback for `exp_033a_oracle_decomp_audit` right after a `gi_mode = 19` frame.
    pub fn read_exp033a_pred_split(
        &self,
        eng: &CudaEngine,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>), DriverError> {
        let st = &eng.stream;
        let prev_cur = 1 - (self.frame_idx & 1);
        Ok((
            st.clone_dtoh(&self.d_pong)?,
            st.clone_dtoh(&self.d_sping)?,
            st.clone_dtoh(&self.d_direct_pong)?,
            st.clone_dtoh(&self.d_kpcn_diff_cur)?,
            st.clone_dtoh(&self.d_kpcn_spec_cur)?,
            st.clone_dtoh(&self.d_direct_diff)?,
            st.clone_dtoh(&self.d_vol_shaft)?,
            st.clone_dtoh(&self.d_g_pos_t[prev_cur])?,
            st.clone_dtoh(&self.d_g_norm_r[prev_cur])?,
            st.clone_dtoh(&self.d_g_diff_alb)?,
            st.clone_dtoh(&self.d_g_spec_alb)?,
            st.clone_dtoh(&self.d_g_emit)?,
            st.clone_dtoh(&self.d_g_mat_id[prev_cur])?,
            st.clone_dtoh(&self.d_diff_raw)?,
            st.clone_dtoh(&self.d_spec_raw)?,
        ))
    }

    /// Diagnostic read-only `kpcn` temporal metadata readback for `exp_034c` (`hist_len`, `dg_d`/`dg_s` reset rates, `v5` C_hat preds).
    #[allow(clippy::type_complexity)]
    pub fn read_exp034c_kpcn_diag(
        &self,
        eng: &CudaEngine,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), DriverError> {
        let st = &eng.stream;
        let prev_cur = 1 - (self.frame_idx & 1);
        Ok((
            st.clone_dtoh(&self.d_kpcn_meta_hist[prev_cur])?,
            st.clone_dtoh(&self.d_kpcn_meta_prev_w)?,
            st.clone_dtoh(&self.d_kpcn_diff_prev_w)?,
            st.clone_dtoh(&self.d_kpcn_spec_prev_w)?,
            st.clone_dtoh(&self.d_v5_diff_pred_unc)?,
            st.clone_dtoh(&self.d_v5_spec_pred_unc)?,
        ))
    }

    /// Diagnostic read-only 512-spp split MC oracle (`exp_033a`): exact same RNG & path loop as `render_pure_mc`.
    #[allow(clippy::type_complexity)]
    pub fn render_pure_mc_decomp(
        &mut self,
        eng: &CudaEngine,
        kernels: &CudaAaaGiKernels,
        cam: &McCamera3D,
        spp: usize,
        max_bounces: usize,
        use_alias_table: bool,
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), DriverError> {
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
        let mut d_dd = st.alloc_zeros::<f32>(total * 3)?;
        let mut d_ds = st.alloc_zeros::<f32>(total * 3)?;
        let mut d_id = st.alloc_zeros::<f32>(total * 3)?;
        let mut d_is = st.alloc_zeros::<f32>(total * 3)?;
        let mut d_ev = st.alloc_zeros::<f32>(total * 3)?;
        let mut d_pa = st.alloc_zeros::<f32>(total * 3)?;
        let mut d_pn = st.alloc_zeros::<f32>(total * 3)?;
        let chunk = if total >= 400_000 { 4usize } else { 16usize };
        let mut done = 0usize;
        let mut batch_idx = 0u64;
        while done < spp {
            let cur_s = (spp - done).min(chunk);
            let spp_i = cur_s as i32;
            let acc_i = 1i32;
            let bseed = seed ^ batch_idx.wrapping_mul(0x9E3779B97F4A7C15);
            unsafe {
                let mut b = st.launch_builder(&kernels.fn_pure_mc_decomp);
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
                    .arg(&mut d_dd).arg(&mut d_ds)
                    .arg(&mut d_id).arg(&mut d_is)
                    .arg(&mut d_ev).arg(&mut d_pa).arg(&mut d_pn)
                    .arg(&w_i).arg(&h_i).arg(&spp_i).arg(&mb_i).arg(&acc_i).arg(&bseed);
                b.launch(grid_pix)?;
            }
            st.synchronize()?;
            done += cur_s;
            batch_idx += 1;
        }
        let inv = 1.0f32 / spp as f32;
        let mut dd = st.clone_dtoh(&d_dd)?;
        let mut ds = st.clone_dtoh(&d_ds)?;
        let mut id = st.clone_dtoh(&d_id)?;
        let mut is_v = st.clone_dtoh(&d_is)?;
        let mut ev = st.clone_dtoh(&d_ev)?;
        let mut pa = st.clone_dtoh(&d_pa)?;
        let mut pn = st.clone_dtoh(&d_pn)?;
        for buf in [&mut dd, &mut ds, &mut id, &mut is_v, &mut ev, &mut pa, &mut pn] {
            for v in buf.iter_mut() {
                *v *= inv;
            }
        }
        Ok((dd, ds, id, is_v, ev, pa, pn))
    }
}
