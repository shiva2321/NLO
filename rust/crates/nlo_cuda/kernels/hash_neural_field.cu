// Pure Neural GI Kernel Suite (exp_024 Option 1):
// 1. NeuralField64+:
//    - 5-level normal-biased spatial hash (16..384, T=32768, F=4 -> 20 dims, 655,360 params)
//    - 6-octave triangle-wave frequency encoding (18 dims) + 6-bin roughness + 6-bin |n.wo| + 4-bin SpecFrac
//    - + wo(3), normal(3), reflected(3), bias(1) = 64 dims total
//    - Unified 4x64 ReLU sm_86 FP16 WMMA Tensor-Core trunk -> 6 demodulated outputs (I_diff[3], I_spec[3])
//    - Total: 672,390 FP32 params (~2.56 MB VRAM -> L2-resident on RTX 3060)
// 2. OnlineNeuralRecon:
//    - 16 -> 24 -> 12 online leave-one-out self-supervised Reconstructor MLP (~708 params)
//    - Predicts spatial sensitivity (tau_z, tau_n, tau_l), probe-vs-NN weight, temporal alpha (diff/spec),
//      and per-channel demodulated calibration gains directly from sparse 1/16 unbiased probes (ZERO SVGF/TAA!)

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define NF_HASH_LEVELS 5
#define NF_HASH_SIZE 32768
#define NF_HASH_MASK 32767
#define NF_F_DIM 4
#define NF_LVL_PARAMS (NF_HASH_SIZE * NF_F_DIM)          // 131072
#define NF_GRID_PARAMS (NF_HASH_LEVELS * NF_LVL_PARAMS)  // 655360

#define NF_IN_DIM 64
#define NF_H_DIM 64
#define NF_OUT_DIM 6
#define NF_LAYER_W (NF_H_DIM * NF_H_DIM)                 // 4096

#define NF_OFF_W0 0
#define NF_OFF_B0 (NF_OFF_W0 + NF_LAYER_W)               // 4096
#define NF_OFF_W1 (NF_OFF_B0 + NF_H_DIM)                 // 4160
#define NF_OFF_B1 (NF_OFF_W1 + NF_LAYER_W)               // 8256
#define NF_OFF_W2 (NF_OFF_B1 + NF_H_DIM)                 // 8320
#define NF_OFF_B2 (NF_OFF_W2 + NF_LAYER_W)               // 12416
#define NF_OFF_W3 (NF_OFF_B2 + NF_H_DIM)                 // 12480
#define NF_OFF_B3 (NF_OFF_W3 + NF_LAYER_W)               // 16576
#define NF_OFF_W4 (NF_OFF_B3 + NF_H_DIM)                 // 16640
#define NF_OFF_B4 (NF_OFF_W4 + NF_OUT_DIM * NF_H_DIM)    // 17024
#define NF_MLP_PARAMS (NF_OFF_B4 + NF_OUT_DIM)           // 17030
#define NF_TOTAL_PARAMS (NF_GRID_PARAMS + NF_MLP_PARAMS) // 672390

#define NF_F16_STRIDE 4096
#define NF_MLP_F16_WEIGHTS (4 * NF_F16_STRIDE)           // 16384 halfs

// OnlineNeuralRecon MLP layout: 16 -> 24 -> 12
#define OR_IN_DIM 16
#define OR_H_DIM 24
#define OR_OUT_DIM 12
#define OR_OFF_W0 0
#define OR_OFF_B0 (OR_IN_DIM * OR_H_DIM)                 // 384
#define OR_OFF_W1 (OR_OFF_B0 + OR_H_DIM)                 // 408
#define OR_OFF_B1 (OR_OFF_W1 + OR_H_DIM * OR_OUT_DIM)    // 696
#define OR_TOTAL_PARAMS (OR_OFF_B1 + OR_OUT_DIM)         // 708

__constant__ int NF_H_RES_W[NF_HASH_LEVELS] = {16, 32, 64, 128, 384};

__inline__ __device__ float nf_softplus(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float nf_sigmoid(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ float nf_tri_wave(float x) {
    float f = x - floorf(x + 0.5f);
    return 4.0f * fabsf(f) - 1.0f;
}

__inline__ __device__ unsigned int nf_spatial_hash(int lvl, int res, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & NF_HASH_MASK);
    }
    unsigned int h = ((unsigned int)ix) ^ ((unsigned int)iy * 2654435761U) ^ ((unsigned int)iz * 805459861U);
    return h & (unsigned int)NF_HASH_MASK;
}

__device__ void encode_nf_vertex(
    const float* geom,       // [0..3): pos, [3..6): wo, [6..9): norm, [9..12): eff_alb, [12]: rough, [13]: sf, [14]: |n.wo|
    const float* hash_params,
    const float* world_box,
    float* out_enc,
    int blind_zero, int max_levels
) {
    if (blind_zero) {
        for (int i = 0; i < NF_IN_DIM; ++i) out_enc[i] = 0.0f;
        return;
    }

    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    // [0..20): 5-level normal-biased spatial hash (F=4)
    for (int lvl = 0; lvl < NF_HASH_LEVELS; ++lvl) {
        if (lvl >= max_levels) {
            for (int f = 0; f < NF_F_DIM; ++f) out_enc[lvl * NF_F_DIM + f] = 0.0f;
            continue;
        }
        int res = NF_H_RES_W[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        const float4* tbl4 = (const float4*)(hash_params + lvl * NF_LVL_PARAMS);
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};

        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    unsigned int slot = nf_spatial_hash(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    float4 pv = __ldg(&tbl4[slot]);
                    f0 = fmaf(w, pv.x, f0);
                    f1 = fmaf(w, pv.y, f1);
                    f2 = fmaf(w, pv.z, f2);
                    f3 = fmaf(w, pv.w, f3);
                }
            }
        }
        out_enc[lvl * NF_F_DIM + 0] = f0;
        out_enc[lvl * NF_F_DIM + 1] = f1;
        out_enc[lvl * NF_F_DIM + 2] = f2;
        out_enc[lvl * NF_F_DIM + 3] = f3;
    }

    // [20..38): 6 octaves triangle-wave frequency encoding
    float freq = 1.0f;
    for (int oct = 0; oct < 6; ++oct) {
        out_enc[20 + oct * 3 + 0] = nf_tri_wave(nxb * freq);
        out_enc[20 + oct * 3 + 1] = nf_tri_wave(nyb * freq);
        out_enc[20 + oct * 3 + 2] = nf_tri_wave(nzb * freq);
        freq *= 2.0f;
    }

    // [38..44): 6-bin One-Blob roughness
    float rgh = fminf(fmaxf(geom[12], 0.0f), 1.0f);
    for (int b = 0; b < 6; ++b) {
        float c = ((float)b + 0.5f) / 6.0f;
        float d = (rgh - c) * 6.0f;
        out_enc[38 + b] = expf(-0.5f * d * d);
    }

    // [44..50): 6-bin One-Blob |n.wo|
    float ndw = fminf(fmaxf(geom[14], 0.0f), 1.0f);
    for (int b = 0; b < 6; ++b) {
        float c = ((float)b + 0.5f) / 6.0f;
        float d = (ndw - c) * 6.0f;
        out_enc[44 + b] = expf(-0.5f * d * d);
    }

    // [50..54): 4-bin One-Blob SpecFrac
    float sf = fminf(fmaxf(geom[13], 0.0f), 1.0f);
    for (int b = 0; b < 4; ++b) {
        float c = ((float)b + 0.5f) * 0.25f;
        float d = (sf - c) * 4.0f;
        out_enc[50 + b] = expf(-0.5f * d * d);
    }

    // [54..64): wo(3), normal(3), refl(3), bias(1)
    float wox = geom[3], woy = geom[4], woz = geom[5];
    float ndwo = nrx * wox + nry * woy + nrz * woz;
    out_enc[54] = wox; out_enc[55] = woy; out_enc[56] = woz;
    out_enc[57] = nrx; out_enc[58] = nry; out_enc[59] = nrz;
    out_enc[60] = 2.0f * ndwo * nrx - wox;
    out_enc[61] = 2.0f * ndwo * nry - woy;
    out_enc[62] = 2.0f * ndwo * nrz - woz;
    out_enc[63] = 1.0f;
}

__device__ void encode_nf_hash_bwd(
    const float* geom,
    const float* world_box,
    const float* grad_enc,
    float* grad_hash,
    int blind_zero, int max_levels
) {
    if (blind_zero) return;
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    int cap = min(max_levels, NF_HASH_LEVELS);
    for (int lvl = 0; lvl < cap; ++lvl) {
        int res = NF_H_RES_W[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        float* g_tbl = grad_hash + lvl * NF_LVL_PARAMS;
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        float ge0 = grad_enc[lvl * 4 + 0], ge1 = grad_enc[lvl * 4 + 1];
        float ge2 = grad_enc[lvl * 4 + 2], ge3 = grad_enc[lvl * 4 + 3];

        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    if (w == 0.0f) continue;
                    unsigned int slot = nf_spatial_hash(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    if (ge0 != 0.0f) atomicAdd(&g_tbl[slot * 4 + 0], w * ge0);
                    if (ge1 != 0.0f) atomicAdd(&g_tbl[slot * 4 + 1], w * ge1);
                    if (ge2 != 0.0f) atomicAdd(&g_tbl[slot * 4 + 2], w * ge2);
                    if (ge3 != 0.0f) atomicAdd(&g_tbl[slot * 4 + 3], w * ge3);
                }
            }
        }
    }
}

extern "C" __global__ void nf_init_params_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    unsigned long long seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NF_TOTAL_PARAMS) return;
    unsigned long long z = seed ^ ((unsigned long long)(i + 1) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = (float)((z >> 11) & ((1ULL << 24) - 1)) * (1.0f / 16777216.0f) * 2.0f - 1.0f;

    float v = 0.0f;
    if (i < NF_GRID_PARAMS) {
        v = u * 1e-4f;
    } else {
        int off = i - NF_GRID_PARAMS;
        if (off == NF_OFF_B0 + (off - NF_OFF_B0) && off >= NF_OFF_B0 && off < NF_OFF_W1) v = 0.0f;
        else if (off >= NF_OFF_B1 && off < NF_OFF_W2) v = 0.0f;
        else if (off >= NF_OFF_B2 && off < NF_OFF_W3) v = 0.0f;
        else if (off >= NF_OFF_B3 && off < NF_OFF_W4) v = 0.0f;
        else if (off >= NF_OFF_B4) v = -0.35f;
        else if (off >= NF_OFF_W4) v = u * 0.10f;
        else v = u * sqrtf(2.0f / 64.0f);
    }
    params[i] = v;
    params_ema[i] = v;
}

extern "C" __global__ void nf_sync_fp16_kernel(
    const float* __restrict__ params_src,
    half* __restrict__ mlp_f16_t,
    half* __restrict__ mlp_f16_nt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NF_MLP_F16_WEIGHTS) return;
    int layer = idx >> 12;
    int rem = idx & 4095;
    int r = rem >> 6;
    int c = rem & 63;
    int off = (layer == 0) ? NF_OFF_W0 : ((layer == 1) ? NF_OFF_W1 : ((layer == 2) ? NF_OFF_W2 : NF_OFF_W3));
    const float* w_f32 = params_src + NF_GRID_PARAMS + off;
    half v = __float2half(w_f32[r * 64 + c]);
    mlp_f16_nt[layer * 4096 + r * 64 + c] = v;
    mlp_f16_t[layer * 4096 + c * 64 + r] = v;
}

__device__ __forceinline__ void nf_wmma_64x64_relu(
    half* s_act_tile,
    float* s_tmp_tile,
    const half* s_w_t,
    const float* s_bias,
    int lane
) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1, a2, a3;
    wmma::load_matrix_sync(a0, s_act_tile + 0, 64);
    wmma::load_matrix_sync(a1, s_act_tile + 16, 64);
    wmma::load_matrix_sync(a2, s_act_tile + 32, 64);
    wmma::load_matrix_sync(a3, s_act_tile + 48, 64);

    for (int pass = 0; pass < 2; ++pass) {
        int col_base = pass * 32;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b0, b1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>& ak =
                (k == 0) ? a0 : ((k == 1) ? a1 : ((k == 2) ? a2 : a3));
            wmma::load_matrix_sync(b0, s_w_t + (k * 16) * 64 + col_base + 0, 64);
            wmma::load_matrix_sync(b1, s_w_t + (k * 16) * 64 + col_base + 16, 64);
            wmma::mma_sync(c0, ak, b0, c0);
            wmma::mma_sync(c1, ak, b1, c1);
        }
        wmma::store_matrix_sync(s_tmp_tile + col_base + 0, c0, 64, wmma::mem_row_major);
        wmma::store_matrix_sync(s_tmp_tile + col_base + 16, c1, 64, wmma::mem_row_major);
    }
    __syncwarp();

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int c0 = lane, c1 = lane + 32;
        s_act_tile[r * 64 + c0] = __float2half(fmaxf(s_tmp_tile[r * 64 + c0] + s_bias[c0], 0.0f));
        s_act_tile[r * 64 + c1] = __float2half(fmaxf(s_tmp_tile[r * 64 + c1] + s_bias[c1], 0.0f));
    }
    __syncwarp();
}

// Primary-Pixel Dense Neural Field Evaluation (0 bounce rays cast!):
// Evaluates 4x64 WMMA NeuralField64+ at every non-sky G-buffer pixel -> nn_diff[3], nn_spec[3]
// Launch: grid = (div_ceil(W, 16), div_ceil(H, 8), 1), block = (128, 1, 1)
extern "C" __global__ void __launch_bounds__(128, 2) nf_eval_primary_gbuf_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const half*   __restrict__ mlp_ema_f16_t,
    const float*  __restrict__ world_box,
    float4* __restrict__ nn_diff_out,
    float4* __restrict__ nn_spec_out,
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels, int use_nrc
) {
    __shared__ alignas(16) half  s_w_tile[4096];
    __shared__ alignas(16) half  s_act[4][32 * 64];
    __shared__ alignas(16) float s_tmp[4][16 * 64];
    __shared__ alignas(16) float s_bias[64];
    __shared__ alignas(16) float s_w4[384];
    __shared__ alignas(16) float s_b4[8];

    int tid = (int)threadIdx.x;
    int px = (int)blockIdx.x * 16 + (tid & 15);
    int py = (int)blockIdx.y * 8 + (tid >> 4);
    bool in_bounds = (px < W) && (py < H);
    int pix = in_bounds ? (py * W + px) : 0;

    const float* g_mlp = params_ema + NF_GRID_PARAMS;
    const float4* g_w4 = (const float4*)(g_mlp + NF_OFF_W4);
    float4* sw4 = (float4*)s_w4;
    if (tid < 96) sw4[tid] = __ldg(&g_w4[tid]);
    if (tid < 6) s_b4[tid] = __ldg(&g_mlp[NF_OFF_B4 + tid]);

    int warp_id = tid >> 5;
    int lane = tid & 31;
    half* my_row = s_act[warp_id] + lane * 64;

    float4 pt = in_bounds ? __ldg(&g_pos_t[pix]) : make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    bool valid = in_bounds && (pt.w >= 0.0f) && (use_nrc != 0);

    if (valid) {
        float4 nr = __ldg(&g_norm_r[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float wx = cx - pt.x, wy = cy - pt.y, wz = cz - pt.z;
        float inv_w = rsqrtf(fmaxf(wx * wx + wy * wy + wz * wz, 1e-10f));
        wx *= inv_w; wy *= inv_w; wz *= inv_w;
        float ndw = fabsf(nr.x * wx + nr.y * wy + nr.z * wz);

        float geom[15];
        geom[0] = pt.x; geom[1] = pt.y; geom[2] = pt.z;
        geom[3] = wx;   geom[4] = wy;   geom[5] = wz;
        geom[6] = nr.x; geom[7] = nr.y; geom[8] = nr.z;
        geom[9] = 1.0f; geom[10] = 1.0f; geom[11] = 1.0f;
        geom[12] = nr.w; geom[13] = sa.w; geom[14] = ndw;

        float x_f[NF_IN_DIM];
        encode_nf_vertex(geom, params_ema, world_box, x_f, blind_zero, max_levels);
        uint4* my_u4 = (uint4*)my_row;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4 u; half2* h2 = (half2*)&u;
            h2[0] = __floats2half2_rn(x_f[k * 8 + 0], x_f[k * 8 + 1]);
            h2[1] = __floats2half2_rn(x_f[k * 8 + 2], x_f[k * 8 + 3]);
            h2[2] = __floats2half2_rn(x_f[k * 8 + 4], x_f[k * 8 + 5]);
            h2[3] = __floats2half2_rn(x_f[k * 8 + 6], x_f[k * 8 + 7]);
            my_u4[k] = u;
        }
    } else {
        uint4* my_u4 = (uint4*)my_row;
        #pragma unroll
        for (int k = 0; k < 8; ++k) my_u4[k] = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    for (int l = 0; l < 4; ++l) {
        const uint4* src_w4 = (const uint4*)(mlp_ema_f16_t + l * NF_F16_STRIDE);
        uint4* s_w4_tile = (uint4*)s_w_tile;
        int b_off = (l == 0) ? NF_OFF_B0 : ((l == 1) ? NF_OFF_B1 : ((l == 2) ? NF_OFF_B2 : NF_OFF_B3));
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_w4_tile[i * 128 + tid] = __ldg(&src_w4[i * 128 + tid]);
        if (tid < 64) s_bias[tid] = __ldg(&g_mlp[b_off + tid]);
        __syncthreads();

        for (int sub = 0; sub < 2; ++sub) {
            nf_wmma_64x64_relu(s_act[warp_id] + sub * (16 * 64), s_tmp[warp_id], s_w_tile, s_bias, lane);
        }
        __syncthreads();
    }

    if (!in_bounds) return;
    if (!valid) {
        nn_diff_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        nn_spec_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float z[6] = {s_b4[0], s_b4[1], s_b4[2], s_b4[3], s_b4[4], s_b4[5]};
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        float a = __half2float(my_row[k]);
        #pragma unroll
        for (int o = 0; o < 6; ++o) z[o] = fmaf(a, s_w4[o * 64 + k], z[o]);
    }
    nn_diff_out[pix] = make_float4(
        fminf(nf_softplus(z[0]), 64.0f),
        fminf(nf_softplus(z[1]), 64.0f),
        fminf(nf_softplus(z[2]), 64.0f),
        1.0f
    );
    nn_spec_out[pix] = make_float4(
        fminf(nf_softplus(z[3]), 64.0f),
        fminf(nf_softplus(z[4]), 64.0f),
        fminf(nf_softplus(z[5]), 64.0f),
        1.0f
    );
}

// Tail Evaluation for NeuralField64+ Multi-Bounce Self-Training (returns total 3-ch outgoing at tail vertex)
extern "C" __global__ void nf_eval_tail_kernel(
    const float* __restrict__ tail_geom,    // M * 16: pos[3], wo[3], norm[3], diff_k[3], rough, sf, |n.wo|, valid
    const float* __restrict__ tail_spec_k,  // M * 3: spec_k[3]
    const float* __restrict__ params_ema,
    const half*  __restrict__ mlp_ema_f16_t,
    const float* __restrict__ world_box,
    float* __restrict__ tail_out3,
    int M_rays, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_w_tile[4096];
    __shared__ alignas(16) half  s_act[4][32 * 64];
    __shared__ alignas(16) float s_tmp[4][16 * 64];
    __shared__ alignas(16) float s_bias[64];
    __shared__ alignas(16) float s_w4[384];
    __shared__ alignas(16) float s_b4[8];

    const float* g_mlp = params_ema + NF_GRID_PARAMS;
    for (int i = threadIdx.x; i < 384; i += blockDim.x) s_w4[i] = g_mlp[NF_OFF_W4 + i];
    if (threadIdx.x < 6) s_b4[threadIdx.x] = g_mlp[NF_OFF_B4 + threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = (int)blockIdx.x * 128 + (int)threadIdx.x;

    bool valid = (idx < M_rays) && (tail_geom[idx * 16 + 15] > 0.5f);
    half* my_row = s_act[warp_id] + lane * 64;
    if (valid) {
        const float* geom = tail_geom + idx * 16;
        float x_f[NF_IN_DIM];
        encode_nf_vertex(geom, params_ema, world_box, x_f, blind_zero, max_levels);
        #pragma unroll
        for (int k = 0; k < NF_IN_DIM; ++k) my_row[k] = __float2half(x_f[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < NF_IN_DIM; ++k) my_row[k] = __float2half(0.0f);
    }
    __syncthreads();

    for (int l = 0; l < 4; ++l) {
        const half* src_w = mlp_ema_f16_t + l * NF_F16_STRIDE;
        int b_off = (l == 0) ? NF_OFF_B0 : ((l == 1) ? NF_OFF_B1 : ((l == 2) ? NF_OFF_B2 : NF_OFF_B3));
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w[i];
        if (threadIdx.x < 64) s_bias[threadIdx.x] = g_mlp[b_off + threadIdx.x];
        __syncthreads();
        for (int sub = 0; sub < 2; ++sub) {
            nf_wmma_64x64_relu(s_act[warp_id] + sub * (16 * 64), s_tmp[warp_id], s_w_tile, s_bias, lane);
        }
        __syncthreads();
    }

    if (idx < M_rays) {
        if (!valid) {
            tail_out3[idx * 3 + 0] = 0.0f;
            tail_out3[idx * 3 + 1] = 0.0f;
            tail_out3[idx * 3 + 2] = 0.0f;
            return;
        }
        float z[6] = {s_b4[0], s_b4[1], s_b4[2], s_b4[3], s_b4[4], s_b4[5]};
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            float a = __half2float(my_row[k]);
            #pragma unroll
            for (int o = 0; o < 6; ++o) z[o] = fmaf(a, s_w4[o * 64 + k], z[o]);
        }
        const float* geom = tail_geom + idx * 16;
        const float* sk = tail_spec_k + idx * 3;
        float dk0 = fmaxf(geom[9], 0.0f), dk1 = fmaxf(geom[10], 0.0f), dk2 = fmaxf(geom[11], 0.0f);
        float sk0 = fmaxf(sk[0], 0.0f), sk1 = fmaxf(sk[1], 0.0f), sk2 = fmaxf(sk[2], 0.0f);
        tail_out3[idx * 3 + 0] = fminf(nf_softplus(z[0]) * dk0 + nf_softplus(z[3]) * sk0, 100.0f);
        tail_out3[idx * 3 + 1] = fminf(nf_softplus(z[1]) * dk1 + nf_softplus(z[4]) * sk1, 100.0f);
        tail_out3[idx * 3 + 2] = fminf(nf_softplus(z[2]) * dk2 + nf_softplus(z[5]) * sk2, 100.0f);
    }
}

// Fused NeuralField64+ Online Training Kernel (Demodulated Diffuse & Specular Targets, Relative L2)
// Grid: ceil(batch / 32), Block: 64 (2 warps x 16 rows). Target packed as [tgt_diff[3], tgt_spec[3], valid_diff, valid_spec]
extern "C" __global__ void nf_train_step_kernel(
    const float* __restrict__ train_geom,    // batch * 16
    const float* __restrict__ train_tgt8,    // batch * 8: diff_tgt[3], spec_tgt[3], w_diff, w_spec
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    float* __restrict__ grads,
    float* __restrict__ loss_accum,
    int batch, int n_valid, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_w_tile[4096];
    __shared__ alignas(16) half  s_a0[2][16 * 64];
    __shared__ alignas(16) half  s_a1[2][16 * 64];
    __shared__ alignas(16) half  s_a2[2][16 * 64];
    __shared__ alignas(16) half  s_a3[2][16 * 64];
    __shared__ alignas(16) half  s_a4[2][16 * 64];
    __shared__ alignas(16) half  s_gbuf[2][16 * 64];
    __shared__ alignas(16) float s_tmp[2][16 * 64];
    __shared__ alignas(16) float s_bias[64];
    __shared__ alignas(16) float s_w4[384];
    __shared__ alignas(16) float s_b4[8];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_idx = (int)blockIdx.x * 32 + warp_id * 16 + lane;

    const float* g_mlp = params + NF_GRID_PARAMS;
    for (int i = threadIdx.x; i < 384; i += blockDim.x) s_w4[i] = g_mlp[NF_OFF_W4 + i];
    if (threadIdx.x < 6) s_b4[threadIdx.x] = g_mlp[NF_OFF_B4 + threadIdx.x];

    bool row_valid = (lane < 16) && (row_idx < batch) && (train_geom[row_idx * 16 + 15] > 0.5f);
    float td[3] = {0, 0, 0}, ts[3] = {0, 0, 0}, wd = 0.0f, ws = 0.0f;

    if (lane < 16) {
        if (row_valid) {
            float row_geom[15];
            #pragma unroll
            for (int k = 0; k < 15; ++k) row_geom[k] = train_geom[row_idx * 16 + k];
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                td[c] = train_tgt8[row_idx * 8 + 0 + c];
                ts[c] = train_tgt8[row_idx * 8 + 3 + c];
            }
            wd = train_tgt8[row_idx * 8 + 6];
            ws = train_tgt8[row_idx * 8 + 7];
            float x_f[NF_IN_DIM];
            encode_nf_vertex(row_geom, params, world_box, x_f, blind_zero, max_levels);
            #pragma unroll
            for (int k = 0; k < NF_IN_DIM; ++k) s_a0[warp_id][lane * 64 + k] = __float2half(x_f[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < NF_IN_DIM; ++k) s_a0[warp_id][lane * 64 + k] = __float2half(0.0f);
        }
    }
    __syncthreads();

    half* acts[5] = {s_a0[warp_id], s_a1[warp_id], s_a2[warp_id], s_a3[warp_id], s_a4[warp_id]};
    const int w_offs[4] = {NF_OFF_W0, NF_OFF_W1, NF_OFF_W2, NF_OFF_W3};
    const int b_offs[4] = {NF_OFF_B0, NF_OFF_B1, NF_OFF_B2, NF_OFF_B3};

    for (int l = 0; l < 4; ++l) {
        const half* src_w = mlp_f16_t + l * NF_F16_STRIDE;
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w[i];
        if (threadIdx.x < 64) s_bias[threadIdx.x] = g_mlp[b_offs[l] + threadIdx.x];
        __syncthreads();

        half* cur_in = acts[l];
        half* cur_out = acts[l + 1];
        for (int r = 0; r < 16; ++r) {
            cur_out[r * 64 + lane] = cur_in[r * 64 + lane];
            cur_out[r * 64 + lane + 32] = cur_in[r * 64 + lane + 32];
        }
        __syncwarp();
        nf_wmma_64x64_relu(cur_out, s_tmp[warp_id], s_w_tile, s_bias, lane);
        __syncthreads();
    }

    float dz4[6] = {0, 0, 0, 0, 0, 0};
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);

    if (lane < 16) {
        if (row_valid) {
            float z4[6] = {s_b4[0], s_b4[1], s_b4[2], s_b4[3], s_b4[4], s_b4[5]};
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                float h = __half2float(s_a4[warp_id][lane * 64 + k]);
                #pragma unroll
                for (int o = 0; o < 6; ++o) z4[o] = fmaf(h, s_w4[o * 64 + k], z4[o]);
            }
            for (int c = 0; c < 3; ++c) {
                if (wd > 0.0f) {
                    float sp = nf_softplus(z4[c]);
                    float diff = sp - td[c];
                    float inv_d = 1.0f / (sp * sp + 0.01f);
                    row_loss += wd * (diff * diff) * inv_d * (1.0f / 6.0f);
                    float sig = nf_sigmoid(z4[c]);
                    dz4[c] = fminf(fmaxf(wd * (2.0f * diff * inv_d) * (1.0f / 6.0f) * sig, -16.0f), 16.0f);
                }
                if (ws > 0.0f) {
                    float sp = nf_softplus(z4[3 + c]);
                    float diff = sp - ts[c];
                    float inv_d = 1.0f / (sp * sp + 0.01f);
                    row_loss += ws * (diff * diff) * inv_d * (1.0f / 6.0f);
                    float sig = nf_sigmoid(z4[3 + c]);
                    dz4[3 + c] = fminf(fmaxf(ws * (2.0f * diff * inv_d) * (1.0f / 6.0f) * sig, -16.0f), 16.0f);
                }
            }
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                float g = 0.0f;
                #pragma unroll
                for (int o = 0; o < 6; ++o) g += dz4[o] * s_w4[o * 64 + k];
                float a = __half2float(s_a4[warp_id][lane * 64 + k]);
                s_gbuf[warp_id][lane * 64 + k] = __float2half((a > 0.0f) ? g : 0.0f);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 64; ++k) s_gbuf[warp_id][lane * 64 + k] = __float2half(0.0f);
        }
        #pragma unroll
        for (int o = 0; o < 6; ++o) s_tmp[warp_id][o * 16 + lane] = dz4[o];
    }
    __syncwarp();

    float* g_mlp_out = grads + NF_GRID_PARAMS;
    for (int off = 16; off > 0; off >>= 1) row_loss += __shfl_down_sync(0xFFFFFFFFU, row_loss, off);
    if (lane == 0 && row_loss > 0.0f) atomicAdd(loss_accum, row_loss * inv_n);

    for (int o = 0; o < 6; ++o) {
        float gb = dz4[o];
        for (int off = 16; off > 0; off >>= 1) gb += __shfl_down_sync(0xFFFFFFFFU, gb, off);
        if (lane == 0) atomicAdd(&g_mlp_out[NF_OFF_B4 + o], gb * inv_n);
    }

    float gwa[6] = {0, 0, 0, 0, 0, 0};
    float gwb[6] = {0, 0, 0, 0, 0, 0};
    for (int r = 0; r < 16; ++r) {
        float ha = __half2float(s_a4[warp_id][r * 64 + lane]);
        float hb = __half2float(s_a4[warp_id][r * 64 + lane + 32]);
        #pragma unroll
        for (int o = 0; o < 6; ++o) {
            float d = s_tmp[warp_id][o * 16 + r];
            gwa[o] = fmaf(d, ha, gwa[o]);
            gwb[o] = fmaf(d, hb, gwb[o]);
        }
    }
    for (int o = 0; o < 6; ++o) {
        atomicAdd(&g_mlp_out[NF_OFF_W4 + o * 64 + lane], gwa[o] * inv_n);
        atomicAdd(&g_mlp_out[NF_OFF_W4 + o * 64 + lane + 32], gwb[o] * inv_n);
    }
    __syncthreads();

    for (int l = 3; l >= 0; --l) {
        const half* prev_a = acts[l];
        const half* src_w_nt = mlp_f16_nt + l * NF_F16_STRIDE;
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w_nt[i];
        __syncthreads();

        float gba = 0.0f, gbb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            gba += __half2float(s_gbuf[warp_id][r * 64 + lane]);
            gbb += __half2float(s_gbuf[warp_id][r * 64 + lane + 32]);
        }
        atomicAdd(&g_mlp_out[b_offs[l] + lane], gba * inv_n);
        atomicAdd(&g_mlp_out[b_offs[l] + lane + 32], gbb * inv_n);

        for (int om = 0; om < 4; ++om) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> ga;
            wmma::load_matrix_sync(ga, s_gbuf[warp_id] + om * 16, 64);
            for (int pass = 0; pass < 2; ++pass) {
                int im_base = pass * 32;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> pb0, pb1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw0, dw1;
                wmma::load_matrix_sync(pb0, prev_a + im_base + 0, 64);
                wmma::load_matrix_sync(pb1, prev_a + im_base + 16, 64);
                wmma::fill_fragment(dw0, 0.0f); wmma::fill_fragment(dw1, 0.0f);
                wmma::mma_sync(dw0, ga, pb0, dw0);
                wmma::mma_sync(dw1, ga, pb1, dw1);
                wmma::store_matrix_sync(s_tmp[warp_id] + im_base + 0, dw0, 64, wmma::mem_row_major);
                wmma::store_matrix_sync(s_tmp[warp_id] + im_base + 16, dw1, 64, wmma::mem_row_major);
            }
            __syncwarp();
            for (int r = 0; r < 16; ++r) {
                int row_w = om * 16 + r;
                atomicAdd(&g_mlp_out[w_offs[l] + row_w * 64 + lane], s_tmp[warp_id][r * 64 + lane] * inv_n);
                atomicAdd(&g_mlp_out[w_offs[l] + row_w * 64 + lane + 32], s_tmp[warp_id][r * 64 + lane + 32] * inv_n);
            }
            __syncwarp();
        }

        for (int pass = 0; pass < 2; ++pass) {
            int col_base = pass * 32;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
            wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
            for (int k = 0; k < 4; ++k) {
                wmma::load_matrix_sync(fa, s_gbuf[warp_id] + k * 16, 64);
                wmma::load_matrix_sync(fb0, s_w_tile + (k * 16) * 64 + col_base + 0, 64);
                wmma::load_matrix_sync(fb1, s_w_tile + (k * 16) * 64 + col_base + 16, 64);
                wmma::mma_sync(fc0, fa, fb0, fc0);
                wmma::mma_sync(fc1, fa, fb1, fc1);
            }
            wmma::store_matrix_sync(s_tmp[warp_id] + col_base + 0, fc0, 64, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + col_base + 16, fc1, 64, wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int c0 = lane, c1 = lane + 32;
            float g0 = s_tmp[warp_id][r * 64 + c0];
            float g1 = s_tmp[warp_id][r * 64 + c1];
            if (l > 0) {
                float p0 = __half2float(prev_a[r * 64 + c0]);
                float p1 = __half2float(prev_a[r * 64 + c1]);
                g0 = (p0 > 0.0f) ? g0 : 0.0f;
                g1 = (p1 > 0.0f) ? g1 : 0.0f;
            }
            s_gbuf[warp_id][r * 64 + c0] = __float2half(g0);
            s_gbuf[warp_id][r * 64 + c1] = __float2half(g1);
        }
        __syncthreads();
    }

    if (lane < 16 && row_valid) {
        float ge[NF_HASH_LEVELS * NF_F_DIM];
        float geom_pos_nrm[9];
        #pragma unroll
        for (int i = 0; i < NF_HASH_LEVELS * NF_F_DIM; ++i) {
            ge[i] = __half2float(s_gbuf[warp_id][lane * 64 + i]) * inv_n;
        }
        #pragma unroll
        for (int i = 0; i < 9; ++i) geom_pos_nrm[i] = train_geom[row_idx * 16 + i];
        encode_nf_hash_bwd(geom_pos_nrm, world_box, ge, grads, blind_zero, max_levels);
    }
}

extern "C" __global__ void nf_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float ema_decay, int step
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NF_TOTAL_PARAMS) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float g = grads[i];
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -4.0f), 4.0f);

    float m = b1 * m_buf[i] + (1.0f - b1) * g;
    float v = b2 * v_buf[i] + (1.0f - b2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;

    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    float mh = m / fmaxf(bc1, 1e-6f);
    float vh = v / fmaxf(bc2, 1e-6f);

    bool is_mlp = (i >= NF_GRID_PARAMS);
    float lr = is_mlp ? lr_mlp : lr_grid;
    float wd = is_mlp ? 1e-4f : 1e-6f;
    float p = params[i] - lr * (mh / (sqrtf(vh) + eps) + wd * params[i]);
    p = is_mlp ? fminf(fmaxf(p, -6.0f), 6.0f) : fminf(fmaxf(p, -2.5f), 2.5f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}

// =========================================================================
// Section 2: OnlineNeuralRecon (Option 1 — Zero SVGF, Zero TAA, Zero CV!)
// =========================================================================

extern "C" __global__ void orecon_init_params_kernel(float* __restrict__ p, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= OR_TOTAL_PARAMS) return;
    unsigned long long z = seed ^ ((unsigned long long)(i + 17) * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = z ^ (z >> 29);
    float u = (float)((z >> 12) & ((1ULL << 23) - 1)) * (1.0f / 8388608.0f) * 2.0f - 1.0f;

    float v = 0.0f;
    if (i < OR_OFF_B0) v = u * sqrtf(2.0f / (float)OR_IN_DIM);
    else if (i < OR_OFF_W1) v = 0.0f;
    else if (i < OR_OFF_B1) v = u * sqrtf(2.0f / (float)OR_H_DIM) * 0.25f;
    else {
        int o = i - OR_OFF_B1;
        // Neutral reasonable initial priors (refined via online leave-one-out backprop!)
        if (o == 0 || o == 1 || o == 2) v = 0.0f; // tau_z, tau_n, tau_l
        else if (o == 3) v = -0.5f;               // w_probe_vs_nn
        else if (o == 4 || o == 5) v = 1.4f;      // alpha_diff, alpha_spec (sigmoid ~ 0.80 history)
        else v = -0.2513f;                        // 0.65 + 0.80 * sigmoid(-0.2513) = 1.000 calibration gain
    }
    p[i] = v;
}

__device__ void orecon_extract_neighborhood_and_feats(
    int x, int y, int W, int H, int exclude_center,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ probe_spec,
    const float4* __restrict__ prev_diff,
    const float4* __restrict__ prev_spec,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    int has_prev, int blind_zero,
    float* feat16,
    float3* out_prev_d, float3* out_prev_s, float* out_prev_ok,
    float3* out_nnd, float3* out_nns
) {
    int pix = y * W + x;
    float4 pt = g_pos_t[pix];
    float4 nr = g_norm_r[pix];
    unsigned int mid = g_mat_id[pix];
    float4 dd0 = direct_diff[pix];
    float4 ds0 = direct_spec[pix];
    float4 nd0 = nn_diff[pix];
    float4 ns0 = nn_spec[pix];
    float3 nn_d = make_float3(nd0.x, nd0.y, nd0.z);
    float3 nn_s = make_float3(ns0.x, ns0.y, ns0.z);
    *out_nnd = nn_d;
    *out_nns = nn_s;

    // Temporal reprojection check
    float3 pd = make_float3(0, 0, 0), ps = make_float3(0, 0, 0);
    float p_ok = 0.0f;
    if (has_prev) {
        float2 mv = g_motion[pix];
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 ptq = g_pos_t_prev[qpix];
            float4 nrq = g_norm_r_prev[qpix];
            float nd_t = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (ptq.w > 0.0f && g_mat_id_prev[qpix] == mid && nd_t > 0.88f &&
                fabsf(pt.w - ptq.w) / fmaxf(pt.w, 0.25f) < 0.08f) {
                float4 p4d = prev_diff[qpix];
                float4 p4s = prev_spec[qpix];
                pd = make_float3(p4d.x, p4d.y, p4d.z);
                ps = make_float3(p4s.x, p4s.y, p4s.z);
                p_ok = 1.0f;
            }
        }
    }
    *out_prev_d = pd;
    *out_prev_s = ps;
    *out_prev_ok = p_ok;

    // Compute local depth/normal edge statistics over 3x3
    float dz_sum = 0.0f, dn_sum = 0.0f;
    int cnt = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        int qy = y + dy; if (qy < 0 || qy >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int qx = x + dx; if (qx < 0 || qx >= W) continue;
            int qp = qy * W + qx;
            float4 ptq = g_pos_t[qp];
            if (ptq.w < 0.0f) { dz_sum += 1.0f; dn_sum += 1.0f; cnt++; continue; }
            float4 nrq = g_norm_r[qp];
            dz_sum += fminf(fabsf(pt.w - ptq.w) / fmaxf(pt.w, 0.25f), 1.0f);
            dn_sum += 1.0f - fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            cnt++;
        }
    }
    float gz = (cnt > 0) ? (dz_sum / (float)cnt) : 0.0f;
    float gn = (cnt > 0) ? (dn_sum / (float)cnt) : 0.0f;

    float d_lum = 0.2126f * dd0.x + 0.7152f * dd0.y + 0.0722f * dd0.z;
    float s_lum = 0.2126f * ds0.x + 0.7152f * ds0.y + 0.0722f * ds0.z;
    float nnd_l = 0.2126f * nn_d.x + 0.7152f * nn_d.y + 0.0722f * nn_d.z;
    float nns_l = 0.2126f * nn_s.x + 0.7152f * nn_s.y + 0.0722f * nn_s.z;
    float pr_l  = 0.2126f * pd.x + 0.7152f * pd.y + 0.0722f * pd.z;

    if (blind_zero) {
        for (int i = 0; i < OR_IN_DIM; ++i) feat16[i] = 0.0f;
        return;
    }

    feat16[0] = log1pf(fmaxf(dd0.x, 0.0f));
    feat16[1] = log1pf(fmaxf(dd0.y, 0.0f));
    feat16[2] = log1pf(fmaxf(dd0.z, 0.0f));
    feat16[3] = log1pf(fmaxf(nn_d.x, 0.0f));
    feat16[4] = log1pf(fmaxf(nn_d.y, 0.0f));
    feat16[5] = log1pf(fmaxf(nn_d.z, 0.0f));
    feat16[6] = log1pf(fmaxf(d_lum + nnd_l, 0.0f));
    feat16[7] = log1pf(fmaxf(s_lum + nns_l, 0.0f));
    feat16[8] = p_ok;
    feat16[9] = p_ok * fabsf(log1pf(fmaxf(d_lum + nnd_l, 0.0f)) - log1pf(fmaxf(pr_l, 0.0f)));
    feat16[10] = nr.w;                         // rough
    feat16[11] = (float)(exclude_center ? 0.0f : probe_diff[pix].w);
    feat16[12] = fminf(log1pf(pt.w) * 0.25f, 2.0f);
    feat16[13] = gz;
    feat16[14] = gn;
    feat16[15] = 1.0f;
}

__device__ void orecon_bilateral_gather(
    int x, int y, int W, int H, int exclude_center,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ probe_spec,
    float tau_z, float tau_n, float tau_l,
    float3* out_dd, float3* out_ds, float3* out_pr_d, float3* out_pr_s, float* out_pr_w
) {
    int pix = y * W + x;
    float4 pt0 = g_pos_t[pix];
    float4 nr0 = g_norm_r[pix];
    float4 nnd0 = nn_diff[pix];
    float ref_l = 0.2126f * nnd0.x + 0.7152f * nnd0.y + 0.0722f * nnd0.z;

    float3 acc_dd = make_float3(0, 0, 0), acc_ds = make_float3(0, 0, 0);
    float wsum_d = 0.0f;
    float3 acc_pd = make_float3(0, 0, 0), acc_ps = make_float3(0, 0, 0);
    float wsum_p = 0.0f;

    // Learned-bandwidth multi-scale geometry + NeuralField64+ spatial reconstruction (5x5 @ step=1 + outer ring step=2)
    for (int dy = -2; dy <= 2; ++dy) {
        int oy = (abs(dy) == 2) ? (dy * 2) : dy;
        int qy = y + oy; if (qy < 0 || qy >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            int ox = (abs(dx) == 2) ? (dx * 2) : dx;
            int qx = x + ox; if (qx < 0 || qx >= W) continue;
            bool is_ctr = (ox == 0 && oy == 0);
            int qp = qy * W + qx;
            float4 ptq = g_pos_t[qp];
            if (ptq.w < 0.0f) continue;
            float4 nrq = g_norm_r[qp];
            float4 ddq = direct_diff[qp];
            float4 dsq = direct_spec[qp];
            float4 nndq = nn_diff[qp];

            float dz = fabsf(pt0.w - ptq.w) / fmaxf(pt0.w, 0.25f);
            float nd = fmaxf(nr0.x * nrq.x + nr0.y * nrq.y + nr0.z * nrq.z, 0.0f);
            float ql = 0.2126f * nndq.x + 0.7152f * nndq.y + 0.0722f * nndq.z;
            float dl = fabsf(ref_l - ql) / fmaxf(ref_l + ql, 0.25f);
            float dr2 = (float)(dx * dx + dy * dy) * 0.14f;

            float w = expf(-dz * tau_z - (1.0f - nd) * tau_n - dl * tau_l - dr2);
            if (!(exclude_center && is_ctr)) {
                acc_dd.x += w * ddq.x; acc_dd.y += w * ddq.y; acc_dd.z += w * ddq.z;
                acc_ds.x += w * dsq.x; acc_ds.y += w * dsq.y; acc_ds.z += w * dsq.z;
                wsum_d += w;

                float4 prd = probe_diff[qp];
                if (prd.w > 0.5f) {
                    float4 prs = probe_spec[qp];
                    float wp = expf(-dz * tau_z - (1.0f - nd) * tau_n - dl * tau_l);
                    acc_pd.x += wp * prd.x; acc_pd.y += wp * prd.y; acc_pd.z += wp * prd.z;
                    acc_ps.x += wp * prs.x; acc_ps.y += wp * prs.y; acc_ps.z += wp * prs.z;
                    wsum_p += wp;
                }
            }
        }
    }

    if (wsum_d > 1e-6f) {
        *out_dd = make_float3(acc_dd.x / wsum_d, acc_dd.y / wsum_d, acc_dd.z / wsum_d);
        *out_ds = make_float3(acc_ds.x / wsum_d, acc_ds.y / wsum_d, acc_ds.z / wsum_d);
    } else {
        *out_dd = make_float3(direct_diff[pix].x, direct_diff[pix].y, direct_diff[pix].z);
        *out_ds = make_float3(direct_spec[pix].x, direct_spec[pix].y, direct_spec[pix].z);
    }
    if (wsum_p > 1e-5f) {
        *out_pr_d = make_float3(acc_pd.x / wsum_p, acc_pd.y / wsum_p, acc_pd.z / wsum_p);
        *out_pr_s = make_float3(acc_ps.x / wsum_p, acc_ps.y / wsum_p, acc_ps.z / wsum_p);
        *out_pr_w = fminf(wsum_p, 1.0f);
    } else {
        *out_pr_d = make_float3(0, 0, 0);
        *out_pr_s = make_float3(0, 0, 0);
        *out_pr_w = 0.0f;
    }
}

// Leave-one-out self-supervised training on active 1/16 sparse probe pixels
extern "C" __global__ void orecon_train_probes_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ probe_spec,
    const float4* __restrict__ prev_diff,
    const float4* __restrict__ prev_spec,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float*  __restrict__ or_params,
    float* __restrict__ or_grads,
    int W, int H, int has_prev, int blind_zero, int jx, int jy
) {
    __shared__ float s_p[OR_TOTAL_PARAMS];
    __shared__ float s_g[OR_TOTAL_PARAMS];
    int tid = (int)threadIdx.y * (int)blockDim.x + (int)threadIdx.x;
    for (int k = tid; k < OR_TOTAL_PARAMS; k += 256) {
        s_p[k] = or_params[k];
        s_g[k] = 0.0f;
    }
    __syncthreads();

    int tx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int ty = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    int x = tx * 4 + jx;
    int y = ty * 4 + jy;
    bool active = (x < W && y < H && !blind_zero);
    float4 tgt_pd = make_float4(0, 0, 0, 0);
    if (active) {
        int pix = y * W + x;
        if (g_pos_t[pix].w < 0.0f) {
            active = false;
        } else {
            tgt_pd = probe_diff[pix];
            if (tgt_pd.w < 0.5f) active = false;
        }
    }

    if (active) {
        int pix = y * W + x;
        float4 tgt_ps = probe_spec[pix];
        float4 dd_pix = direct_diff[pix];
        float4 ds_pix = direct_spec[pix];

        float feat[OR_IN_DIM];
        float3 pd, ps, nnd, nns;
        float pok;
        orecon_extract_neighborhood_and_feats(
            x, y, W, H, 1,
            g_pos_t, g_norm_r, g_mat_id, g_motion,
            direct_diff, direct_spec, nn_diff, nn_spec, probe_diff, probe_spec,
            prev_diff, prev_spec, g_pos_t_prev, g_norm_r_prev, g_mat_id_prev,
            has_prev, 0, feat, &pd, &ps, &pok, &nnd, &nns
        );

        float h[OR_H_DIM], z_out[OR_OUT_DIM];
        for (int j = 0; j < OR_H_DIM; ++j) {
            float acc = s_p[OR_OFF_B0 + j];
            for (int i = 0; i < OR_IN_DIM; ++i) acc = fmaf(feat[i], s_p[OR_OFF_W0 + j * OR_IN_DIM + i], acc);
            h[j] = fmaxf(acc, 0.0f);
        }
        for (int o = 0; o < OR_OUT_DIM; ++o) {
            float acc = s_p[OR_OFF_B1 + o];
            for (int j = 0; j < OR_H_DIM; ++j) acc = fmaf(h[j], s_p[OR_OFF_W1 + o * OR_H_DIM + j], acc);
            z_out[o] = acc;
        }

        float tau_z = 2.0f + 18.0f * nf_sigmoid(z_out[0]);
        float tau_n = 4.0f + 32.0f * nf_sigmoid(z_out[1]);
        float tau_l = 0.2f + 4.0f  * nf_sigmoid(z_out[2]);
        float w_pr  = 0.35f * nf_sigmoid(z_out[3]);
        float al_d  = nf_sigmoid(z_out[4]);
        float al_s  = nf_sigmoid(z_out[5]);

        float3 b_dd, b_ds, pr_d, pr_s;
        float pr_w;
        orecon_bilateral_gather(
            x, y, W, H, 1,
            g_pos_t, g_norm_r, direct_diff, direct_spec, nn_diff, nn_spec, probe_diff, probe_spec,
            tau_z, tau_n, tau_l, &b_dd, &b_ds, &pr_d, &pr_s, &pr_w
        );

        float w_p = w_pr * pr_w;
        float3 gi_d = make_float3(nnd.x * (1.0f - w_p) + pr_d.x * w_p, nnd.y * (1.0f - w_p) + pr_d.y * w_p, nnd.z * (1.0f - w_p) + pr_d.z * w_p);
        float3 gi_s = make_float3(nns.x * (1.0f - w_p) + pr_s.x * w_p, nns.y * (1.0f - w_p) + pr_s.y * w_p, nns.z * (1.0f - w_p) + pr_s.z * w_p);

        float gd_s[3] = { nf_sigmoid(z_out[6]), nf_sigmoid(z_out[7]), nf_sigmoid(z_out[8]) };
        float gs_s[3] = { nf_sigmoid(z_out[9]), nf_sigmoid(z_out[10]), nf_sigmoid(z_out[11]) };
        float g_d[3] = { 0.65f + 0.80f * gd_s[0], 0.65f + 0.80f * gd_s[1], 0.65f + 0.80f * gd_s[2] };
        float g_s[3] = { 0.65f + 0.80f * gs_s[0], 0.65f + 0.80f * gs_s[1], 0.65f + 0.80f * gs_s[2] };

        // Apply calibration BEFORE temporal history blend (eliminates gain^n recursive compounding!)
        float3 curr_d = make_float3((b_dd.x + gi_d.x) * g_d[0], (b_dd.y + gi_d.y) * g_d[1], (b_dd.z + gi_d.z) * g_d[2]);
        float3 curr_s = make_float3((b_ds.x + gi_s.x) * g_s[0], (b_ds.y + gi_s.y) * g_s[1], (b_ds.z + gi_s.z) * g_s[2]);

        float hd_mix = al_d * pok;
        float hs_mix = al_s * pok;

        float pred_d[3] = {
            curr_d.x * (1.0f - hd_mix) + pd.x * hd_mix,
            curr_d.y * (1.0f - hd_mix) + pd.y * hd_mix,
            curr_d.z * (1.0f - hd_mix) + pd.z * hd_mix
        };
        float pred_s[3] = {
            curr_s.x * (1.0f - hs_mix) + ps.x * hs_mix,
            curr_s.y * (1.0f - hs_mix) + ps.y * hs_mix,
            curr_s.z * (1.0f - hs_mix) + ps.z * hs_mix
        };
        float tgt_d[3]  = { dd_pix.x + tgt_pd.x, dd_pix.y + tgt_pd.y, dd_pix.z + tgt_pd.z };
        float tgt_s[3]  = { ds_pix.x + tgt_ps.x, ds_pix.y + tgt_ps.y, ds_pix.z + tgt_ps.z };

        float inv_n = 1.0f / (float)max((W / 4) * (H / 4), 1);
        float dz_out[OR_OUT_DIM] = {0};

        float d_curr_d[3], d_curr_s[3];
        for (int c = 0; c < 3; ++c) {
            float bd = (c == 0) ? (b_dd.x + gi_d.x) : ((c == 1) ? (b_dd.y + gi_d.y) : (b_dd.z + gi_d.z));
            float bs = (c == 0) ? (b_ds.x + gi_s.x) : ((c == 1) ? (b_ds.y + gi_s.y) : (b_ds.z + gi_s.z));
            float diff_d = pred_d[c] - tgt_d[c];
            float inv_dd = 1.0f / (pred_d[c] * pred_d[c] + 0.02f);
            float g_pd = 2.0f * diff_d * inv_dd * (1.0f / 6.0f);
            float d_gd = 0.80f * gd_s[c] * (1.0f - gd_s[c]);
            dz_out[6 + c] = fminf(fmaxf(g_pd * (1.0f - hd_mix) * bd * d_gd, -4.0f), 4.0f);
            d_curr_d[c] = g_pd;

            float diff_s = pred_s[c] - tgt_s[c];
            float inv_ds = 1.0f / (pred_s[c] * pred_s[c] + 0.02f);
            float g_ps = 2.0f * diff_s * inv_ds * (1.0f / 6.0f);
            float d_gs = 0.80f * gs_s[c] * (1.0f - gs_s[c]);
            dz_out[9 + c] = fminf(fmaxf(g_ps * (1.0f - hs_mix) * bs * d_gs, -4.0f), 4.0f);
            d_curr_s[c] = g_ps;
        }

        float g_al_d =
            d_curr_d[0] * (pd.x - curr_d.x) +
            d_curr_d[1] * (pd.y - curr_d.y) +
            d_curr_d[2] * (pd.z - curr_d.z);
        float g_al_s =
            d_curr_s[0] * (ps.x - curr_s.x) +
            d_curr_s[1] * (ps.y - curr_s.y) +
            d_curr_s[2] * (ps.z - curr_s.z);
        dz_out[4] = fminf(fmaxf(g_al_d * pok * al_d * (1.0f - al_d), -4.0f), 4.0f);
        dz_out[5] = fminf(fmaxf(g_al_s * pok * al_s * (1.0f - al_s), -4.0f), 4.0f);

        float g_wp =
            d_curr_d[0] * (1.0f - hd_mix) * g_d[0] * (pr_d.x - nnd.x) +
            d_curr_d[1] * (1.0f - hd_mix) * g_d[1] * (pr_d.y - nnd.y) +
            d_curr_d[2] * (1.0f - hd_mix) * g_d[2] * (pr_d.z - nnd.z) +
            d_curr_s[0] * (1.0f - hs_mix) * g_s[0] * (pr_s.x - nns.x) +
            d_curr_s[1] * (1.0f - hs_mix) * g_s[1] * (pr_s.y - nns.y) +
            d_curr_s[2] * (1.0f - hs_mix) * g_s[2] * (pr_s.z - nns.z);
        dz_out[3] = fminf(fmaxf(g_wp * pr_w * (w_pr / 0.35f) * (1.0f - w_pr / 0.35f) * 0.35f, -4.0f), 4.0f);

        float dh[OR_H_DIM] = {0};
        for (int o = 0; o < OR_OUT_DIM; ++o) {
            float go = dz_out[o] * inv_n;
            if (go == 0.0f) continue;
            atomicAdd(&s_g[OR_OFF_B1 + o], go);
            for (int j = 0; j < OR_H_DIM; ++j) {
                atomicAdd(&s_g[OR_OFF_W1 + o * OR_H_DIM + j], go * h[j]);
                dh[j] += dz_out[o] * s_p[OR_OFF_W1 + o * OR_H_DIM + j];
            }
        }
        for (int j = 0; j < OR_H_DIM; ++j) {
            if (h[j] <= 0.0f || dh[j] == 0.0f) continue;
            float gj = dh[j] * inv_n;
            atomicAdd(&s_g[OR_OFF_B0 + j], gj);
            for (int i = 0; i < OR_IN_DIM; ++i) {
                if (feat[i] != 0.0f) atomicAdd(&s_g[OR_OFF_W0 + j * OR_IN_DIM + i], gj * feat[i]);
            }
        }
    }
    __syncthreads();
    for (int k = tid; k < OR_TOTAL_PARAMS; k += 256) {
        if (s_g[k] != 0.0f) atomicAdd(&or_grads[k], s_g[k]);
    }
}

extern "C" __global__ void orecon_adamw_step_kernel(
    float* __restrict__ params,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grads,
    float lr, int step
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= OR_TOTAL_PARAMS) return;
    float g = grads[i];
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -2.0f), 2.0f);
    const float b1 = 0.9f, b2 = 0.999f;
    float m = b1 * m_buf[i] + (1.0f - b1) * g;
    float v = b2 * v_buf[i] + (1.0f - b2) * g * g;
    m_buf[i] = m; v_buf[i] = v;
    float mh = m / fmaxf(1.0f - powf(b1, (float)step), 1e-6f);
    float vh = v / fmaxf(1.0f - powf(b2, (float)step), 1e-6f);
    float p = params[i] - lr * (mh / (sqrtf(vh) + 1e-8f) + 1e-4f * params[i]);
    params[i] = fminf(fmaxf(p, -5.0f), 5.0f);
}

__inline__ __device__ unsigned int nf_lin_to_srgb_u8(float x) {
    float c = x / (1.0f + x);
    float s = (c <= 0.0031308f) ? (12.92f * c) : (1.055f * powf(fmaxf(c, 0.0f), 1.0f / 2.4f) - 0.055f);
    int b = (int)(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f + 0.5f);
    return (unsigned int)b;
}

// Full-Resolution 2D SMEM-Tiled Neural Reconstruction + Composite (ZERO SVGF, ZERO TAA!)
// Block: (16, 16, 1), Grid: (ceil(W/16), ceil(H/16), 1)
// Loads 20x20 spatial tile into ~33.6 KB SMEM once per block -> eliminates 15x uncached global reads!
extern "C" __global__ void __launch_bounds__(256, 2) orecon_infer_composite_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ direct_diff,
    const float4* __restrict__ direct_spec,
    const float4* __restrict__ vol_shaft,
    const float4* __restrict__ nn_diff,
    const float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ probe_spec,
    const float4* __restrict__ prev_diff,
    const float4* __restrict__ prev_spec,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float*  __restrict__ or_params,
    float4* __restrict__ out_diff_curr,
    float4* __restrict__ out_spec_curr,
    float*  __restrict__ out_hdr_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, int has_prev, int blind_zero, int ablation_mode, float exposure, int jx_p, int jy_p
) {
    __shared__ float4 s_zn[324];   // 18x18 tile (.x=depth, .y=nx, .z=ny, .w=nz)
    __shared__ float4 s_dd[324];
    __shared__ float4 s_ds[324];
    __shared__ float  s_nnd_l[324];
    __shared__ float  s_or[OR_TOTAL_PARAMS]; // 19.6 KB total SMEM

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int x = (int)blockIdx.x * 16 + tx;
    int y = (int)blockIdx.y * 16 + ty;
    int tid = ty * 16 + tx;

    if (ablation_mode == 0) {
        for (int k = tid; k < OR_TOTAL_PARAMS; k += 256) {
            s_or[k] = or_params[k];
        }
        int bx0 = (int)blockIdx.x * 16 - 1;
        int by0 = (int)blockIdx.y * 16 - 1;
        for (int p = tid; p < 324; p += 256) {
            int sy = p / 18;
            int sx = p - sy * 18;
            int gx = bx0 + sx;
            int gy = by0 + sy;
            if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
                int gp = gy * W + gx;
                float4 ptq = __ldg(&g_pos_t[gp]);
                float4 nrq = __ldg(&g_norm_r[gp]);
                float4 nndq = __ldg(&nn_diff[gp]);
                s_zn[p] = make_float4(ptq.w, nrq.x, nrq.y, nrq.z);
                s_dd[p] = __ldg(&direct_diff[gp]);
                s_ds[p] = __ldg(&direct_spec[gp]);
                s_nnd_l[p] = 0.2126f * nndq.x + 0.7152f * nndq.y + 0.0722f * nndq.z;
            } else {
                s_zn[p] = make_float4(-1.0f, 0.0f, 1.0f, 0.0f);
                s_dd[p] = make_float4(0, 0, 0, 0);
                s_ds[p] = make_float4(0, 0, 0, 0);
                s_nnd_l[p] = 0.0f;
            }
        }
        __syncthreads();
    }

    if (x >= W || y >= H) return;
    int pix = y * W + x;

    float4 pt = g_pos_t[pix];
    float4 em = g_emit[pix];
    float r = em.x, g = em.y, b = em.z;

    if (pt.w < 0.0f) {
        out_diff_curr[pix] = make_float4(0, 0, 0, 0);
        out_spec_curr[pix] = make_float4(0, 0, 0, 0);
        r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
        out_hdr_rgb[pix * 3 + 0] = r;
        out_hdr_rgb[pix * 3 + 1] = g;
        out_hdr_rgb[pix * 3 + 2] = b;
        if (out_rgba8 != nullptr) {
            out_rgba8[pix] = nf_lin_to_srgb_u8(r * exposure) |
                (nf_lin_to_srgb_u8(g * exposure) << 8) |
                (nf_lin_to_srgb_u8(b * exposure) << 16) | (0xFFU << 24);
        }
        return;
    }

    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    float wd = da.w;
    float sf = sa.w;
    float dk[3] = { fmaxf(da.x * wd, 0.03f), fmaxf(da.y * wd, 0.03f), fmaxf(da.z * wd, 0.03f) };
    float sk[3] = { fmaxf(sa.x * sf, 0.03f), fmaxf(sa.y * sf, 0.03f), fmaxf(sa.z * sf, 0.03f) };

    float3 fin_d, fin_s;
    if (ablation_mode == 1) {
        float4 dd = direct_diff[pix];
        float4 ds = direct_spec[pix];
        float4 nd = nn_diff[pix];
        float4 ns = nn_spec[pix];
        fin_d = make_float3(dd.x + nd.x, dd.y + nd.y, dd.z + nd.z);
        fin_s = make_float3(ds.x + ns.x, ds.y + ns.y, ds.z + ns.z);
    } else if (ablation_mode == 2) {
        float4 dd = direct_diff[pix];
        float4 ds = direct_spec[pix];
        float4 prd = probe_diff[pix];
        float4 prs = probe_spec[pix];
        fin_d = make_float3(dd.x + prd.x, dd.y + prd.y, dd.z + prd.z);
        fin_s = make_float3(ds.x + prs.x, ds.y + prs.y, ds.z + prs.z);
    } else {
        int cx_s = tx + 1, cy_s = ty + 1;
        int c_p = cy_s * 18 + cx_s;
        float4 zn0 = s_zn[c_p];
        float4 dd0 = s_dd[c_p];
        float4 ds0 = s_ds[c_p];
        float4 nnd0 = nn_diff[pix];
        float4 nns0 = nn_spec[pix];
        float3 nnd = make_float3(nnd0.x, nnd0.y, nnd0.z);
        float3 nns = make_float3(nns0.x, nns0.y, nns0.z);
        float ref_l = s_nnd_l[c_p];
        unsigned int mid = g_mat_id[pix];
        float rough = g_norm_r[pix].w;

        // 3x3 edge statistics from SMEM
        float dz_sum = 0.0f, dn_sum = 0.0f;
        int cnt = 0;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float4 znq = s_zn[(cy_s + dy) * 18 + (cx_s + dx)];
                if (znq.x < 0.0f) { dz_sum += 1.0f; dn_sum += 1.0f; cnt++; continue; }
                dz_sum += fminf(fabsf(zn0.x - znq.x) / fmaxf(zn0.x, 0.25f), 1.0f);
                dn_sum += 1.0f - fmaxf(zn0.y * znq.y + zn0.z * znq.z + zn0.w * znq.w, 0.0f);
                cnt++;
            }
        }
        float gz = (cnt > 0) ? (dz_sum / (float)cnt) : 0.0f;
        float gn = (cnt > 0) ? (dn_sum / (float)cnt) : 0.0f;

        // Temporal reprojection check
        float3 pd = make_float3(0, 0, 0), ps = make_float3(0, 0, 0);
        float pok = 0.0f;
        if (has_prev) {
            float2 mv = g_motion[pix];
            int qx = (int)llroundf((float)x + mv.x);
            int qy = (int)llroundf((float)y + mv.y);
            if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
                int qpix = qy * W + qx;
                float4 ptq = g_pos_t_prev[qpix];
                float4 nrq = g_norm_r_prev[qpix];
                float nd_t = zn0.y * nrq.x + zn0.z * nrq.y + zn0.w * nrq.z;
                if (ptq.w > 0.0f && g_mat_id_prev[qpix] == mid && nd_t > 0.88f &&
                    fabsf(zn0.x - ptq.w) / fmaxf(zn0.x, 0.25f) < 0.08f) {
                    float4 p4d = prev_diff[qpix];
                    float4 p4s = prev_spec[qpix];
                    pd = make_float3(p4d.x, p4d.y, p4d.z);
                    ps = make_float3(p4s.x, p4s.y, p4s.z);
                    pok = 1.0f;
                }
            }
        }

        float feat[OR_IN_DIM];
        if (blind_zero) {
            for (int i = 0; i < OR_IN_DIM; ++i) feat[i] = 0.0f;
        } else {
            float d_lum = 0.2126f * dd0.x + 0.7152f * dd0.y + 0.0722f * dd0.z;
            float s_lum = 0.2126f * ds0.x + 0.7152f * ds0.y + 0.0722f * ds0.z;
            float nnd_l = ref_l;
            float nns_l = 0.2126f * nns.x + 0.7152f * nns.y + 0.0722f * nns.z;
            float pr_l  = 0.2126f * pd.x + 0.7152f * pd.y + 0.0722f * pd.z;
            feat[0] = log1pf(fmaxf(dd0.x, 0.0f));
            feat[1] = log1pf(fmaxf(dd0.y, 0.0f));
            feat[2] = log1pf(fmaxf(dd0.z, 0.0f));
            feat[3] = log1pf(fmaxf(nnd.x, 0.0f));
            feat[4] = log1pf(fmaxf(nnd.y, 0.0f));
            feat[5] = log1pf(fmaxf(nnd.z, 0.0f));
            feat[6] = log1pf(fmaxf(d_lum + nnd_l, 0.0f));
            feat[7] = log1pf(fmaxf(s_lum + nns_l, 0.0f));
            feat[8] = pok;
            feat[9] = pok * fabsf(log1pf(fmaxf(d_lum + nnd_l, 0.0f)) - log1pf(fmaxf(pr_l, 0.0f)));
            feat[10] = rough;
            feat[11] = ((x & 3) == jx_p && (y & 3) == jy_p) ? 1.0f : 0.0f;
            feat[12] = fminf(log1pf(zn0.x) * 0.25f, 2.0f);
            feat[13] = gz;
            feat[14] = gn;
            feat[15] = 1.0f;
        }

        float h_v[OR_H_DIM], z_out[OR_OUT_DIM];
        for (int j = 0; j < OR_H_DIM; ++j) {
            float acc = s_or[OR_OFF_B0 + j];
            for (int i = 0; i < OR_IN_DIM; ++i) acc = fmaf(feat[i], s_or[OR_OFF_W0 + j * OR_IN_DIM + i], acc);
            h_v[j] = fmaxf(acc, 0.0f);
        }
        for (int o = 0; o < OR_OUT_DIM; ++o) {
            float acc = s_or[OR_OFF_B1 + o];
            for (int j = 0; j < OR_H_DIM; ++j) acc = fmaf(h_v[j], s_or[OR_OFF_W1 + o * OR_H_DIM + j], acc);
            z_out[o] = acc;
        }

        float tau_z = 2.0f + 18.0f * nf_sigmoid(z_out[0]);
        float tau_n = 4.0f + 32.0f * nf_sigmoid(z_out[1]);
        float tau_l = 0.2f + 4.0f  * nf_sigmoid(z_out[2]);
        float w_pr  = 0.35f * nf_sigmoid(z_out[3]);
        float al_d  = nf_sigmoid(z_out[4]);
        float al_s  = nf_sigmoid(z_out[5]);

        // 3x3 direct bilateral from 16.8 KB SMEM (9 reads!) + exact 2x2 sparse 1/16 probe gather (4 reads!)
        float3 acc_dd = make_float3(0, 0, 0), acc_ds = make_float3(0, 0, 0);
        float wsum_d = 0.0f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int r_off = (cy_s + dy) * 18;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                int q_p = r_off + (cx_s + dx);
                float4 znq = s_zn[q_p];
                if (znq.x < 0.0f) continue;
                float dz = fabsf(zn0.x - znq.x) / fmaxf(zn0.x, 0.25f);
                float nd = fmaxf(zn0.y * znq.y + zn0.z * znq.z + zn0.w * znq.w, 0.0f);
                float ql = s_nnd_l[q_p];
                float dl = fabsf(ref_l - ql) / fmaxf(ref_l + ql, 0.25f);
                float dr2 = (float)(dx * dx + dy * dy) * 0.16f;
                float w = expf(-dz * tau_z - (1.0f - nd) * tau_n - dl * tau_l - dr2);

                float4 ddq = s_dd[q_p];
                float4 dsq = s_ds[q_p];
                acc_dd.x += w * ddq.x; acc_dd.y += w * ddq.y; acc_dd.z += w * ddq.z;
                acc_ds.x += w * dsq.x; acc_ds.y += w * dsq.y; acc_ds.z += w * dsq.z;
                wsum_d += w;
            }
        }

        float3 acc_pd = make_float3(0, 0, 0), acc_ps = make_float3(0, 0, 0);
        float wsum_p = 0.0f;
        int px0 = (x >= jx_p) ? (((x - jx_p) & ~3) + jx_p) : (jx_p - 4);
        int py0 = (y >= jy_p) ? (((y - jy_p) & ~3) + jy_p) : (jy_p - 4);
        #pragma unroll
        for (int py_i = 0; py_i < 2; ++py_i) {
            int qy = py0 + py_i * 4;
            if (qy < 0 || qy >= H) continue;
            #pragma unroll
            for (int px_i = 0; px_i < 2; ++px_i) {
                int qx = px0 + px_i * 4;
                if (qx < 0 || qx >= W) continue;
                int qp = qy * W + qx;
                float4 prd = __ldg(&probe_diff[qp]);
                if (prd.w < 0.5f) continue;
                float4 ptq = __ldg(&g_pos_t[qp]);
                if (ptq.w < 0.0f) continue;
                float4 nrq = __ldg(&g_norm_r[qp]);
                float dz = fabsf(zn0.x - ptq.w) / fmaxf(zn0.x, 0.25f);
                float nd = fmaxf(zn0.y * nrq.x + zn0.z * nrq.y + zn0.w * nrq.z, 0.0f);
                float d2 = (float)((qx - x) * (qx - x) + (qy - y) * (qy - y)) * 0.08f;
                float wp = expf(-dz * tau_z - (1.0f - nd) * tau_n - d2);
                float4 prs = __ldg(&probe_spec[qp]);
                acc_pd.x += wp * prd.x; acc_pd.y += wp * prd.y; acc_pd.z += wp * prd.z;
                acc_ps.x += wp * prs.x; acc_ps.y += wp * prs.y; acc_ps.z += wp * prs.z;
                wsum_p += wp;
            }
        }

        float3 b_dd = (wsum_d > 1e-6f) ? make_float3(acc_dd.x / wsum_d, acc_dd.y / wsum_d, acc_dd.z / wsum_d) : make_float3(dd0.x, dd0.y, dd0.z);
        float3 b_ds = (wsum_d > 1e-6f) ? make_float3(acc_ds.x / wsum_d, acc_ds.y / wsum_d, acc_ds.z / wsum_d) : make_float3(ds0.x, ds0.y, ds0.z);
        float pr_w = (wsum_p > 1e-5f) ? fminf(wsum_p, 1.0f) : 0.0f;
        float3 pr_d = (wsum_p > 1e-5f) ? make_float3(acc_pd.x / wsum_p, acc_pd.y / wsum_p, acc_pd.z / wsum_p) : make_float3(0, 0, 0);
        float3 pr_s = (wsum_p > 1e-5f) ? make_float3(acc_ps.x / wsum_p, acc_ps.y / wsum_p, acc_ps.z / wsum_p) : make_float3(0, 0, 0);

        float w_p = w_pr * pr_w;
        float3 gi_d = make_float3(nnd.x * (1.0f - w_p) + pr_d.x * w_p, nnd.y * (1.0f - w_p) + pr_d.y * w_p, nnd.z * (1.0f - w_p) + pr_d.z * w_p);
        float3 gi_s = make_float3(nns.x * (1.0f - w_p) + pr_s.x * w_p, nns.y * (1.0f - w_p) + pr_s.y * w_p, nns.z * (1.0f - w_p) + pr_s.z * w_p);

        float3 curr_d = make_float3(
            (b_dd.x + gi_d.x) * (0.65f + 0.80f * nf_sigmoid(z_out[6])),
            (b_dd.y + gi_d.y) * (0.65f + 0.80f * nf_sigmoid(z_out[7])),
            (b_dd.z + gi_d.z) * (0.65f + 0.80f * nf_sigmoid(z_out[8]))
        );
        float3 curr_s = make_float3(
            (b_ds.x + gi_s.x) * (0.65f + 0.80f * nf_sigmoid(z_out[9])),
            (b_ds.y + gi_s.y) * (0.65f + 0.80f * nf_sigmoid(z_out[10])),
            (b_ds.z + gi_s.z) * (0.65f + 0.80f * nf_sigmoid(z_out[11]))
        );

        float hd_mix = al_d * pok;
        float hs_mix = al_s * pok;

        fin_d = make_float3(
            curr_d.x * (1.0f - hd_mix) + pd.x * hd_mix,
            curr_d.y * (1.0f - hd_mix) + pd.y * hd_mix,
            curr_d.z * (1.0f - hd_mix) + pd.z * hd_mix
        );
        fin_s = make_float3(
            curr_s.x * (1.0f - hs_mix) + ps.x * hs_mix,
            curr_s.y * (1.0f - hs_mix) + ps.y * hs_mix,
            curr_s.z * (1.0f - hs_mix) + ps.z * hs_mix
        );
    }

    out_diff_curr[pix] = make_float4(fin_d.x, fin_d.y, fin_d.z, 1.0f);
    out_spec_curr[pix] = make_float4(fin_s.x, fin_s.y, fin_s.z, 1.0f);

    r += fmaxf(fin_d.x, 0.0f) * dk[0] + fmaxf(fin_s.x, 0.0f) * sk[0];
    g += fmaxf(fin_d.y, 0.0f) * dk[1] + fmaxf(fin_s.y, 0.0f) * sk[1];
    b += fmaxf(fin_d.z, 0.0f) * dk[2] + fmaxf(fin_s.z, 0.0f) * sk[2];
    if (vol_shaft != nullptr) {
        float4 vv = vol_shaft[pix];
        r += fmaxf(vv.x, 0.0f);
        g += fmaxf(vv.y, 0.0f);
        b += fmaxf(vv.z, 0.0f);
    }
    r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;

    out_hdr_rgb[pix * 3 + 0] = r;
    out_hdr_rgb[pix * 3 + 1] = g;
    out_hdr_rgb[pix * 3 + 2] = b;
    if (out_rgba8 != nullptr) {
        out_rgba8[pix] = nf_lin_to_srgb_u8(r * exposure) |
            (nf_lin_to_srgb_u8(g * exposure) << 8) |
            (nf_lin_to_srgb_u8(b * exposure) << 16) | (0xFFU << 24);
    }
}

extern "C" __global__ void nf_backup_targets_kernel(
    const float* __restrict__ step_geom,    // M_rays * 3 * 16
    const float* __restrict__ step_info16,  // M_rays * 3 * 16: nee[3], wd_demod[3], ws_demod[3], term_rad[3], bw_tot[3], pad
    const float* __restrict__ tail_geom,    // M_rays * 16
    const float* __restrict__ tail_out3,    // M_rays * 3
    float* __restrict__ tr_geom,            // max_rows * 16
    float* __restrict__ tr_tgt8,            // max_rows * 8
    int*   __restrict__ tr_count,
    int M_rays, int max_rows, int use_tail
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    float fut0 = 0.0f, fut1 = 0.0f, fut2 = 0.0f;
    if (use_tail != 0 && tail_geom[r * 16 + 15] > 0.5f) {
        fut0 = tail_out3[r * 3 + 0];
        fut1 = tail_out3[r * 3 + 1];
        fut2 = tail_out3[r * 3 + 2];
    }

    for (int k = 2; k >= 0; --k) {
        int sidx = r * 3 + k;
        const float* gp = step_geom + sidx * 16;
        if (gp[15] < 0.5f) continue;

        const float* si = step_info16 + sidx * 16;
        float l_next0 = si[9]  + fut0;
        float l_next1 = si[10] + fut1;
        float l_next2 = si[11] + fut2;

        float id0 = fminf(si[3] * l_next0, 64.0f);
        float id1 = fminf(si[4] * l_next1, 64.0f);
        float id2 = fminf(si[5] * l_next2, 64.0f);
        float is0 = fminf(si[6] * l_next0, 64.0f);
        float is1 = fminf(si[7] * l_next1, 64.0f);
        float is2 = fminf(si[8] * l_next2, 64.0f);

        int slot = atomicAdd(tr_count, 1);
        if (slot < max_rows) {
            float* dst = tr_geom + slot * 16;
            for (int j = 0; j < 15; ++j) dst[j] = gp[j];
            dst[15] = 1.0f;
            float* td = tr_tgt8 + slot * 8;
            td[0] = id0; td[1] = id1; td[2] = id2;
            td[3] = is0; td[4] = is1; td[5] = is2;
            td[6] = 1.0f; td[7] = 1.0f;
        }
        fut0 = fminf(si[0] + si[12] * l_next0, 64.0f);
        fut1 = fminf(si[1] + si[13] * l_next1, 64.0f);
        fut2 = fminf(si[2] + si[14] * l_next2, 64.0f);
    }
}

extern "C" __global__ void nf_merge_probes_kernel(
    float4* __restrict__ nn_diff,
    float4* __restrict__ nn_spec,
    const float4* __restrict__ probe_diff,
    const float4* __restrict__ probe_spec,
    const float*  __restrict__ probe_mask,
    int total
) {
    int pix = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (pix >= total) return;
    if (probe_mask[pix] > 0.5f) {
        float4 pd = probe_diff[pix];
        float4 ps = probe_spec[pix];
        nn_diff[pix] = make_float4(pd.x, pd.y, pd.z, 1.0f);
        nn_spec[pix] = make_float4(ps.x, ps.y, ps.z, 1.0f);
    }
}
