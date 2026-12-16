// Faithful Müller et al. (2021) "Real-Time Neural Radiance Caching for Path Tracing" Kernel:
// - 4 hidden layers of width 64 with ReLU activations on hardware sm_86 FP16 WMMA Tensor Cores
// - 64-dim hybrid input encoding: 5-level multires spatial hash (32K*2) + 6-octave triangle-wave frequency
//   encoding + 8-bin one-blob roughness + 8-bin one-blob cos(theta) + 6-bin one-blob SpecFrac + directions
// - Linear 64->3 output + Softplus * primary reflectance factorization (eff_albedo)
// - Relative L2 loss, FP32 master weights, AdamW + EMA smoothing

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define M_QUERY_STRIDE 16
#define M_MAX_TRAIN_DEPTH 3

#define M_HASH_LEVELS 5
#define M_HASH_SIZE 32768
#define M_HASH_MASK 32767
#define M_F_DIM 2
#define M_HASH_LEVEL_PARAMS (M_HASH_SIZE * M_F_DIM)          // 65536
#define M_GRID_PARAMS (M_HASH_LEVELS * M_HASH_LEVEL_PARAMS)  // 327680

#define M_IN_DIM 64
#define M_H_DIM 64
#define M_OUT_DIM 3
#define M_LAYER_W (M_H_DIM * M_H_DIM)                        // 4096

// 4 hidden layers (W0..W3: [64, 64] + B0..B3: [64]) + output layer (W4: [3, 64] + B4: [3])
#define M_OFF_W0 0
#define M_OFF_B0 (M_OFF_W0 + M_LAYER_W)                      // 4096
#define M_OFF_W1 (M_OFF_B0 + M_H_DIM)                        // 4160
#define M_OFF_B1 (M_OFF_W1 + M_LAYER_W)                      // 8256
#define M_OFF_W2 (M_OFF_B1 + M_H_DIM)                        // 8320
#define M_OFF_B2 (M_OFF_W2 + M_LAYER_W)                      // 12416
#define M_OFF_W3 (M_OFF_B2 + M_H_DIM)                        // 12480
#define M_OFF_B3 (M_OFF_W3 + M_LAYER_W)                      // 16576
#define M_OFF_W4 (M_OFF_B3 + M_H_DIM)                        // 16640
#define M_OFF_B4 (M_OFF_W4 + M_OUT_DIM * M_H_DIM)            // 16832
#define M_MLP_PARAMS (M_OFF_B4 + M_OUT_DIM)                  // 16835
#define M_TOTAL_PARAMS (M_GRID_PARAMS + M_MLP_PARAMS)        // 344515

#define M_F16_STRIDE 4096
#define M_MLP_F16_WEIGHTS (4 * M_F16_STRIDE)                 // 16384 halfs

__constant__ int M_H_RES_W[M_HASH_LEVELS] = {16, 32, 64, 128, 256};

__inline__ __device__ float m_softplus(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float m_tri_wave(float x) {
    // Scaled to [-1, 1] triangle wave
    float f = x - floorf(x + 0.5f);
    return 4.0f * fabsf(f) - 1.0f;
}

__inline__ __device__ unsigned int m_spatial_hash(int lvl, int res, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & M_HASH_MASK);
    }
    unsigned int h = ((unsigned int)ix) ^ ((unsigned int)iy * 2654435761U) ^ ((unsigned int)iz * 805459861U);
    return h & (unsigned int)M_HASH_MASK;
}

__device__ void encode_muller_vertex(
    const float* geom,
    const float* hash_params,
    const float* world_box,
    float* out_enc,
    int blind_zero, int max_levels
) {
    if (blind_zero) {
        for (int i = 0; i < M_IN_DIM; ++i) out_enc[i] = 0.0f;
        return;
    }

    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    // [0..10): 5-level multiresolution spatial hash features
    for (int lvl = 0; lvl < M_HASH_LEVELS; ++lvl) {
        if (lvl >= max_levels) {
            out_enc[lvl * M_F_DIM + 0] = 0.0f;
            out_enc[lvl * M_F_DIM + 1] = 0.0f;
            continue;
        }
        int res = M_H_RES_W[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        const float2* tbl2 = (const float2*)(hash_params + lvl * M_HASH_LEVEL_PARAMS);
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};

        float f0 = 0.0f, f1 = 0.0f;
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    unsigned int slot = m_spatial_hash(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&tbl2[slot]);
                    f0 = fmaf(w, pv.x, f0);
                    f1 = fmaf(w, pv.y, f1);
                }
            }
        }
        out_enc[lvl * M_F_DIM + 0] = f0;
        out_enc[lvl * M_F_DIM + 1] = f1;
    }

    // [10..28): 6 octaves triangle-wave frequency encoding (Müller et al. 2021 §3)
    float freq = 1.0f;
    for (int oct = 0; oct < 6; ++oct) {
        out_enc[10 + oct * 3 + 0] = m_tri_wave(nxb * freq);
        out_enc[10 + oct * 3 + 1] = m_tri_wave(nyb * freq);
        out_enc[10 + oct * 3 + 2] = m_tri_wave(nzb * freq);
        freq *= 2.0f;
    }

    // [28..36): 8-bin One-Blob encoding of roughness
    float rgh = fminf(fmaxf(geom[12], 0.0f), 1.0f);
    for (int b = 0; b < 8; ++b) {
        float c = ((float)b + 0.5f) * 0.125f;
        float d = (rgh - c) * 8.0f;
        out_enc[28 + b] = expf(-0.5f * d * d);
    }

    // [36..44): 8-bin One-Blob encoding of |n . wo|
    float ndw = fminf(fmaxf(geom[14], 0.0f), 1.0f);
    for (int b = 0; b < 8; ++b) {
        float c = ((float)b + 0.5f) * 0.125f;
        float d = (ndw - c) * 8.0f;
        out_enc[36 + b] = expf(-0.5f * d * d);
    }

    // [44..50): 6-bin One-Blob encoding of SpecFrac
    float sf = fminf(fmaxf(geom[13], 0.0f), 1.0f);
    for (int b = 0; b < 6; ++b) {
        float c = ((float)b + 0.5f) / 6.0f;
        float d = (sf - c) * 6.0f;
        out_enc[44 + b] = expf(-0.5f * d * d);
    }

    // [50..62): wo, normal, reflected dir, effective albedo
    float wox = geom[3], woy = geom[4], woz = geom[5];
    float ndwo = nrx * wox + nry * woy + nrz * woz;
    out_enc[50] = wox; out_enc[51] = woy; out_enc[52] = woz;
    out_enc[53] = nrx; out_enc[54] = nry; out_enc[55] = nrz;
    out_enc[56] = 2.0f * ndwo * nrx - wox;
    out_enc[57] = 2.0f * ndwo * nry - woy;
    out_enc[58] = 2.0f * ndwo * nrz - woz;
    out_enc[59] = geom[9]; out_enc[60] = geom[10]; out_enc[61] = geom[11];

    // [62..64): normalized coordinate cross-term + bias
    out_enc[62] = (nxb * 2.0f - 1.0f) * (nyb * 2.0f - 1.0f);
    out_enc[63] = 1.0f;
}

__device__ void encode_muller_hash_bwd(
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

    int cap = min(max_levels, M_HASH_LEVELS);
    for (int lvl = 0; lvl < cap; ++lvl) {
        int res = M_H_RES_W[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        float* g_tbl = grad_hash + lvl * M_HASH_LEVEL_PARAMS;
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        float ge0 = grad_enc[lvl * M_F_DIM + 0], ge1 = grad_enc[lvl * M_F_DIM + 1];

        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    if (w == 0.0f) continue;
                    unsigned int slot = m_spatial_hash(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    if (ge0 != 0.0f) atomicAdd(&g_tbl[slot * M_F_DIM + 0], w * ge0);
                    if (ge1 != 0.0f) atomicAdd(&g_tbl[slot * M_F_DIM + 1], w * ge1);
                }
            }
        }
    }
}

extern "C" __global__ void hash_muller_sync_fp16_kernel(
    const float* __restrict__ params_src,
    half* __restrict__ mlp_f16_t,
    half* __restrict__ mlp_f16_nt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M_MLP_F16_WEIGHTS) return;
    int layer = idx >> 12;          // 0..3
    int rem = idx & 4095;
    int r = rem >> 6;               // 0..63 (out)
    int c = rem & 63;               // 0..63 (in)
    int off = (layer == 0) ? M_OFF_W0 : ((layer == 1) ? M_OFF_W1 : ((layer == 2) ? M_OFF_W2 : M_OFF_W3));
    const float* w_f32 = params_src + M_GRID_PARAMS + off;
    half v = __float2half(w_f32[r * 64 + c]);
    mlp_f16_nt[layer * 4096 + r * 64 + c] = v;
    mlp_f16_t[layer * 4096 + c * 64 + r] = v;
}

// Warp-level [16, 64] * [64, 64] WMMA Tensor-Core layer + Bias + ReLU epilogue
__device__ __forceinline__ void wmma_layer_64x64_relu(
    half* s_act_tile,       // [16, 64] half row-major
    float* s_tmp_tile,      // [16, 64] float row-major scratch
    const half* s_w_t,      // [64, 64] half row-major W^T
    const float* s_bias,    // [64] float
    int lane
) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1, a2, a3;
    wmma::load_matrix_sync(a0, s_act_tile + 0, 64);
    wmma::load_matrix_sync(a1, s_act_tile + 16, 64);
    wmma::load_matrix_sync(a2, s_act_tile + 32, 64);
    wmma::load_matrix_sync(a3, s_act_tile + 48, 64);

    // Compute 2 output 16-col tiles per pass (cols 0..31 then 32..63) to minimize register pressure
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
        int c0 = lane;
        int c1 = lane + 32;
        float v0 = fmaxf(s_tmp_tile[r * 64 + c0] + s_bias[c0], 0.0f);
        float v1 = fmaxf(s_tmp_tile[r * 64 + c1] + s_bias[c1], 0.0f);
        s_act_tile[r * 64 + c0] = __float2half(v0);
        s_act_tile[r * 64 + c1] = __float2half(v1);
    }
    __syncwarp();
}

// Evaluates compact Müller bounce queries (total_q <= W*H) -> adds thru * pred into diff/spec raw buffers!
// BlockDim = 128 (4 warps x 32 queries/warp). Shared weight tile streams 4 layers seamlessly.
extern "C" __global__ void hash_muller_eval_wmma_kernel(
    const float* __restrict__ q_geom_soa,     // 16 * cap
    const float* __restrict__ q_thru_soa,     // 3 * cap
    const int*   __restrict__ q_pix_kind,     // cap: bit0 = is_spec, val>>1 = pix
    const int*   __restrict__ q_count_buf,    // scalar count [1] (or nullptr => cap = total_q_arg)
    const float* __restrict__ params_ema,
    const half*  __restrict__ mlp_ema_f16_t,
    const float* __restrict__ world_box,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    int max_q, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_w_tile[4096];
    __shared__ alignas(16) half  s_act[4][32 * 64];
    __shared__ alignas(16) float s_tmp[4][16 * 64];
    __shared__ alignas(16) float s_bias[64];
    __shared__ alignas(16) float s_w4[192];
    __shared__ alignas(16) float s_b4[4];

    int active_q = (q_count_buf != nullptr) ? min(q_count_buf[0], max_q) : max_q;
    int total_blocks = (active_q + 127) >> 7;
    if ((int)blockIdx.x >= total_blocks) return;

    const float* g_mlp = params_ema + M_GRID_PARAMS;
    for (int i = threadIdx.x; i < 192; i += blockDim.x) s_w4[i] = g_mlp[M_OFF_W4 + i];
    if (threadIdx.x < 3) s_b4[threadIdx.x] = g_mlp[M_OFF_B4 + threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = (int)blockIdx.x * 128 + (int)threadIdx.x;

    bool valid = (idx < active_q) && (q_geom_soa[15 * max_q + idx] > 0.5f);
    float alb0 = 1.0f, alb1 = 1.0f, alb2 = 1.0f;
    half* my_row = s_act[warp_id] + lane * 64;
    if (valid) {
        float geom[15];
        #pragma unroll
        for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * max_q + idx];
        if (!blind_zero) { alb0 = geom[9]; alb1 = geom[10]; alb2 = geom[11]; }
        float x_f[M_IN_DIM];
        encode_muller_vertex(geom, params_ema, world_box, x_f, blind_zero, max_levels);
        #pragma unroll
        for (int k = 0; k < M_IN_DIM; ++k) my_row[k] = __float2half(x_f[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < M_IN_DIM; ++k) my_row[k] = __float2half(0.0f);
    }
    __syncthreads();

    // Stream each of the 4 64x64 hidden layers through SMEM
    for (int l = 0; l < 4; ++l) {
        const half* src_w = mlp_ema_f16_t + l * M_F16_STRIDE;
        int b_off = (l == 0) ? M_OFF_B0 : ((l == 1) ? M_OFF_B1 : ((l == 2) ? M_OFF_B2 : M_OFF_B3));
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w[i];
        if (threadIdx.x < 64) s_bias[threadIdx.x] = g_mlp[b_off + threadIdx.x];
        __syncthreads();

        for (int sub = 0; sub < 2; ++sub) {
            wmma_layer_64x64_relu(s_act[warp_id] + sub * (16 * 64), s_tmp[warp_id], s_w_tile, s_bias, lane);
        }
        __syncthreads();
    }

    if (!valid) return;
    float acc0 = s_b4[0], acc1 = s_b4[1], acc2 = s_b4[2];
    #pragma unroll
    for (int k = 0; k < 64; ++k) {
        float a = __half2float(my_row[k]);
        acc0 = fmaf(a, s_w4[0 * 64 + k], acc0);
        acc1 = fmaf(a, s_w4[1 * 64 + k], acc1);
        acc2 = fmaf(a, s_w4[2 * 64 + k], acc2);
    }
    float t0 = q_thru_soa[0 * max_q + idx];
    float t1 = q_thru_soa[1 * max_q + idx];
    float t2 = q_thru_soa[2 * max_q + idx];
    float ir0 = m_softplus(acc0) * alb0 * t0;
    float ir1 = m_softplus(acc1) * alb1 * t1;
    float ir2 = m_softplus(acc2) * alb2 * t2;

    int pk = q_pix_kind[idx];
    int dst_pix = pk >> 1;
    bool is_spec = ((pk & 1) != 0);
    if (is_spec) {
        float4 cur = spec_irrad_buf[dst_pix];
        spec_irrad_buf[dst_pix] = make_float4(cur.x + ir0, cur.y + ir1, cur.z + ir2, cur.w);
    } else {
        float4 cur = diff_irrad_buf[dst_pix];
        diff_irrad_buf[dst_pix] = make_float4(cur.x + ir0, cur.y + ir1, cur.z + ir2, cur.w);
    }
}

// Tail evaluation for Müller online self-training (128 queries/block)
extern "C" __global__ void hash_muller_eval_tail_kernel(
    const float* __restrict__ tail_geom,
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
    __shared__ alignas(16) float s_w4[192];
    __shared__ alignas(16) float s_b4[4];

    const float* g_mlp = params_ema + M_GRID_PARAMS;
    for (int i = threadIdx.x; i < 192; i += blockDim.x) s_w4[i] = g_mlp[M_OFF_W4 + i];
    if (threadIdx.x < 3) s_b4[threadIdx.x] = g_mlp[M_OFF_B4 + threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = (int)blockIdx.x * 128 + (int)threadIdx.x;

    bool valid = (idx < M_rays) && (tail_geom[idx * 16 + 15] > 0.5f);
    float alb0 = 1.0f, alb1 = 1.0f, alb2 = 1.0f;
    half* my_row = s_act[warp_id] + lane * 64;
    if (valid) {
        const float* geom = tail_geom + idx * 16;
        if (!blind_zero) { alb0 = geom[9]; alb1 = geom[10]; alb2 = geom[11]; }
        float x_f[M_IN_DIM];
        encode_muller_vertex(geom, params_ema, world_box, x_f, blind_zero, max_levels);
        #pragma unroll
        for (int k = 0; k < M_IN_DIM; ++k) my_row[k] = __float2half(x_f[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < M_IN_DIM; ++k) my_row[k] = __float2half(0.0f);
    }
    __syncthreads();

    for (int l = 0; l < 4; ++l) {
        const half* src_w = mlp_ema_f16_t + l * M_F16_STRIDE;
        int b_off = (l == 0) ? M_OFF_B0 : ((l == 1) ? M_OFF_B1 : ((l == 2) ? M_OFF_B2 : M_OFF_B3));
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w[i];
        if (threadIdx.x < 64) s_bias[threadIdx.x] = g_mlp[b_off + threadIdx.x];
        __syncthreads();

        for (int sub = 0; sub < 2; ++sub) {
            wmma_layer_64x64_relu(s_act[warp_id] + sub * (16 * 64), s_tmp[warp_id], s_w_tile, s_bias, lane);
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
        float acc0 = s_b4[0], acc1 = s_b4[1], acc2 = s_b4[2];
        #pragma unroll
        for (int k = 0; k < 64; ++k) {
            float a = __half2float(my_row[k]);
            acc0 = fmaf(a, s_w4[0 * 64 + k], acc0);
            acc1 = fmaf(a, s_w4[1 * 64 + k], acc1);
            acc2 = fmaf(a, s_w4[2 * 64 + k], acc2);
        }
        tail_out3[idx * 3 + 0] = fminf(m_softplus(acc0) * alb0, 32.0f);
        tail_out3[idx * 3 + 1] = fminf(m_softplus(acc1) * alb1, 32.0f);
        tail_out3[idx * 3 + 2] = fminf(m_softplus(acc2) * alb2, 32.0f);
    }
}

extern "C" __global__ void hash_muller_backup_targets_kernel(
    const float* __restrict__ step_geom,
    const float* __restrict__ step_direct_w,
    const float* __restrict__ tail_geom,
    const float* __restrict__ tail_out3,
    float* __restrict__ tr_geom,
    float* __restrict__ tr_tgt,
    int* __restrict__ tr_count,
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

    for (int k = M_MAX_TRAIN_DEPTH - 1; k >= 0; --k) {
        int sidx = r * M_MAX_TRAIN_DEPTH + k;
        const float* gp = step_geom + sidx * 16;
        if (gp[15] < 0.5f) continue;

        const float* dw = step_direct_w + sidx * 6;
        float rad0 = fminf(dw[0] + dw[3] * fut0, 32.0f);
        float rad1 = fminf(dw[1] + dw[4] * fut1, 32.0f);
        float rad2 = fminf(dw[2] + dw[5] * fut2, 32.0f);

        int slot = atomicAdd(tr_count, 1);
        if (slot < max_rows) {
            float* dst = tr_geom + slot * 16;
            for (int j = 0; j < 16; ++j) dst[j] = gp[j];
            tr_tgt[slot * 3 + 0] = rad0;
            tr_tgt[slot * 3 + 1] = rad1;
            tr_tgt[slot * 3 + 2] = rad2;
        }
        fut0 = rad0; fut1 = rad1; fut2 = rad2;
    }
}

// Forward + Backprop on hardware sm_86 FP16 WMMA Tensor Cores (blockDim=64 = 2 warps, 16 rows/warp = 32 rows/block)
extern "C" __global__ void hash_muller_train_wmma_kernel(
    const float* __restrict__ tr_geom,
    const float* __restrict__ tr_tgt,
    const int*   __restrict__ tr_count_buf,
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    float* __restrict__ grads,
    float* __restrict__ loss_accum,
    int max_rows, int blind_zero, int max_levels
) {
    // 2 warps per block, 16 rows per warp => 32 rows per block
    // SMEM: 5 * 2 * 16 * 64 half (20 KB) + 4096 half weight tile (8 KB) + 2 * 16 * 64 half gbuf (4 KB) + 2 * 16 * 64 float tmp (8 KB) ~ 41 KB!
    __shared__ alignas(16) half  s_a0[2][16 * 64];
    __shared__ alignas(16) half  s_a1[2][16 * 64];
    __shared__ alignas(16) half  s_a2[2][16 * 64];
    __shared__ alignas(16) half  s_a3[2][16 * 64];
    __shared__ alignas(16) half  s_a4[2][16 * 64];
    __shared__ alignas(16) half  s_gbuf[2][16 * 64];
    __shared__ alignas(16) half  s_w_tile[4096];
    __shared__ alignas(16) float s_tmp[2][16 * 64];
    __shared__ alignas(16) float s_bias[64];
    __shared__ alignas(16) float s_w4[192];
    __shared__ alignas(16) float s_b4[4];

    int n_valid = min(tr_count_buf[0], max_rows);
    int total_blocks = (n_valid + 31) >> 5;
    if ((int)blockIdx.x >= total_blocks) return;

    const float* g_mlp = params + M_GRID_PARAMS;
    for (int i = threadIdx.x; i < 192; i += blockDim.x) s_w4[i] = g_mlp[M_OFF_W4 + i];
    if (threadIdx.x < 3) s_b4[threadIdx.x] = g_mlp[M_OFF_B4 + threadIdx.x];

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = (int)blockIdx.x * 32 + warp_id * 16;

    // Lanes 0..15 encode their row; lanes 16..31 zero-pad if needed
    float alb[3] = {1.0f, 1.0f, 1.0f};
    float tgt[3] = {0.0f, 0.0f, 0.0f};
    float row_geom[16];
    bool row_valid = false;
    if (lane < 16) {
        int row = base_row + lane;
        row_valid = (row < n_valid) && (tr_geom[row * 16 + 15] > 0.5f);
        if (row_valid) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) row_geom[j] = tr_geom[row * 16 + j];
            if (!blind_zero) { alb[0] = row_geom[9]; alb[1] = row_geom[10]; alb[2] = row_geom[11]; }
            tgt[0] = tr_tgt[row * 3 + 0];
            tgt[1] = tr_tgt[row * 3 + 1];
            tgt[2] = tr_tgt[row * 3 + 2];
            float x_f[M_IN_DIM];
            encode_muller_vertex(row_geom, params, world_box, x_f, blind_zero, max_levels);
            #pragma unroll
            for (int k = 0; k < M_IN_DIM; ++k) s_a0[warp_id][lane * 64 + k] = __float2half(x_f[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < M_IN_DIM; ++k) s_a0[warp_id][lane * 64 + k] = __float2half(0.0f);
        }
    }
    __syncthreads();

    // Forward pass across 4 hidden layers (64->64 ReLU)
    half* acts[5] = {s_a0[warp_id], s_a1[warp_id], s_a2[warp_id], s_a3[warp_id], s_a4[warp_id]};
    int b_offs[4] = {M_OFF_B0, M_OFF_B1, M_OFF_B2, M_OFF_B3};
    int w_offs[4] = {M_OFF_W0, M_OFF_W1, M_OFF_W2, M_OFF_W3};

    for (int l = 0; l < 4; ++l) {
        const half* src_w = mlp_f16_t + l * M_F16_STRIDE;
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w[i];
        if (threadIdx.x < 64) s_bias[threadIdx.x] = g_mlp[b_offs[l] + threadIdx.x];
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1, a2, a3;
        wmma::load_matrix_sync(a0, acts[l] + 0, 64);
        wmma::load_matrix_sync(a1, acts[l] + 16, 64);
        wmma::load_matrix_sync(a2, acts[l] + 32, 64);
        wmma::load_matrix_sync(a3, acts[l] + 48, 64);

        for (int pass = 0; pass < 2; ++pass) {
            int col_base = pass * 32;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b0, b1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
            wmma::fill_fragment(c0, 0.0f); wmma::fill_fragment(c1, 0.0f);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>& ak =
                    (k == 0) ? a0 : ((k == 1) ? a1 : ((k == 2) ? a2 : a3));
                wmma::load_matrix_sync(b0, s_w_tile + (k * 16) * 64 + col_base + 0, 64);
                wmma::load_matrix_sync(b1, s_w_tile + (k * 16) * 64 + col_base + 16, 64);
                wmma::mma_sync(c0, ak, b0, c0);
                wmma::mma_sync(c1, ak, b1, c1);
            }
            wmma::store_matrix_sync(s_tmp[warp_id] + col_base + 0, c0, 64, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + col_base + 16, c1, 64, wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int c0 = lane, c1 = lane + 32;
            float v0 = fmaxf(s_tmp[warp_id][r * 64 + c0] + s_bias[c0], 0.0f);
            float v1 = fmaxf(s_tmp[warp_id][r * 64 + c1] + s_bias[c1], 0.0f);
            acts[l + 1][r * 64 + c0] = __float2half(v0);
            acts[l + 1][r * 64 + c1] = __float2half(v1);
        }
        __syncthreads();
    }

    // L4 Output 64->3 + Relative L2 Loss + dL/dz4 -> s_gbuf[warp_id]
    float dz4[3] = {0.0f, 0.0f, 0.0f};
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);
    if (lane < 16) {
        if (row_valid) {
            float z4[3] = {s_b4[0], s_b4[1], s_b4[2]};
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                float h = __half2float(s_a4[warp_id][lane * 64 + k]);
                z4[0] = fmaf(h, s_w4[0 * 64 + k], z4[0]);
                z4[1] = fmaf(h, s_w4[1 * 64 + k], z4[1]);
                z4[2] = fmaf(h, s_w4[2 * 64 + k], z4[2]);
            }
            for (int c = 0; c < 3; ++c) {
                float sp = m_softplus(z4[c]);
                float pred = sp * alb[c];
                float diff = pred - tgt[c];
                float inv_d = 1.0f / (pred * pred + 0.01f);
                row_loss += (diff * diff) * inv_d * (1.0f / 3.0f);
                float sig = (z4[c] > 16.0f) ? 1.0f : ((z4[c] < -16.0f) ? 0.0f : (1.0f / (1.0f + expf(-z4[c]))));
                dz4[c] = fminf(fmaxf((2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sig, -16.0f), 16.0f);
            }
            #pragma unroll
            for (int k = 0; k < 64; ++k) {
                float g = dz4[0] * s_w4[0 * 64 + k] + dz4[1] * s_w4[1 * 64 + k] + dz4[2] * s_w4[2 * 64 + k];
                float a = __half2float(s_a4[warp_id][lane * 64 + k]);
                s_gbuf[warp_id][lane * 64 + k] = __float2half((a > 0.0f) ? g : 0.0f);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 64; ++k) s_gbuf[warp_id][lane * 64 + k] = __float2half(0.0f);
        }
        s_tmp[warp_id][0 * 16 + lane] = dz4[0];
        s_tmp[warp_id][1 * 16 + lane] = dz4[1];
        s_tmp[warp_id][2 * 16 + lane] = dz4[2];
    }
    __syncwarp();

    float* g_mlp_out = grads + M_GRID_PARAMS;
    for (int off = 16; off > 0; off >>= 1) row_loss += __shfl_down_sync(0xFFFFFFFFU, row_loss, off);
    if (lane == 0 && row_loss > 0.0f) atomicAdd(loss_accum, row_loss * inv_n);

    float gb4_0 = dz4[0], gb4_1 = dz4[1], gb4_2 = dz4[2];
    for (int off = 16; off > 0; off >>= 1) {
        gb4_0 += __shfl_down_sync(0xFFFFFFFFU, gb4_0, off);
        gb4_1 += __shfl_down_sync(0xFFFFFFFFU, gb4_1, off);
        gb4_2 += __shfl_down_sync(0xFFFFFFFFU, gb4_2, off);
    }
    if (lane == 0) {
        atomicAdd(&g_mlp_out[M_OFF_B4 + 0], gb4_0 * inv_n);
        atomicAdd(&g_mlp_out[M_OFF_B4 + 1], gb4_1 * inv_n);
        atomicAdd(&g_mlp_out[M_OFF_B4 + 2], gb4_2 * inv_n);
    }
    // Accumulate dW4[3, 64] (lane handles col c0=lane and c1=lane+32 across 16 rows)
    float gw0a = 0.0f, gw1a = 0.0f, gw2a = 0.0f;
    float gw0b = 0.0f, gw1b = 0.0f, gw2b = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        float d0 = s_tmp[warp_id][0 * 16 + r];
        float d1 = s_tmp[warp_id][1 * 16 + r];
        float d2 = s_tmp[warp_id][2 * 16 + r];
        float ha = __half2float(s_a4[warp_id][r * 64 + lane]);
        float hb = __half2float(s_a4[warp_id][r * 64 + lane + 32]);
        gw0a = fmaf(d0, ha, gw0a); gw1a = fmaf(d1, ha, gw1a); gw2a = fmaf(d2, ha, gw2a);
        gw0b = fmaf(d0, hb, gw0b); gw1b = fmaf(d1, hb, gw1b); gw2b = fmaf(d2, hb, gw2b);
    }
    atomicAdd(&g_mlp_out[M_OFF_W4 + 0 * 64 + lane], gw0a * inv_n);
    atomicAdd(&g_mlp_out[M_OFF_W4 + 1 * 64 + lane], gw1a * inv_n);
    atomicAdd(&g_mlp_out[M_OFF_W4 + 2 * 64 + lane], gw2a * inv_n);
    atomicAdd(&g_mlp_out[M_OFF_W4 + 0 * 64 + lane + 32], gw0b * inv_n);
    atomicAdd(&g_mlp_out[M_OFF_W4 + 1 * 64 + lane + 32], gw1b * inv_n);
    atomicAdd(&g_mlp_out[M_OFF_W4 + 2 * 64 + lane + 32], gw2b * inv_n);
    __syncthreads();

    // Backward through hidden layers l = 3, 2, 1, 0 via WMMA
    for (int l = 3; l >= 0; --l) {
        const half* prev_a = acts[l];
        const half* src_w_nt = mlp_f16_nt + l * M_F16_STRIDE;
        for (int i = threadIdx.x; i < 4096; i += blockDim.x) s_w_tile[i] = src_w_nt[i];
        __syncthreads();

        // dBias[64]
        float gba = 0.0f, gbb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            gba += __half2float(s_gbuf[warp_id][r * 64 + lane]);
            gbb += __half2float(s_gbuf[warp_id][r * 64 + lane + 32]);
        }
        atomicAdd(&g_mlp_out[b_offs[l] + lane], gba * inv_n);
        atomicAdd(&g_mlp_out[b_offs[l] + lane + 32], gbb * inv_n);

        // dW[64, 64] = (s_gbuf)^T [64, 16] * prev_a [16, 64] via 16x16x16 WMMA tiles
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
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int row_w = om * 16 + r;
                atomicAdd(&g_mlp_out[w_offs[l] + row_w * 64 + lane], s_tmp[warp_id][r * 64 + lane] * inv_n);
                atomicAdd(&g_mlp_out[w_offs[l] + row_w * 64 + lane + 32], s_tmp[warp_id][r * 64 + lane + 32] * inv_n);
            }
            __syncwarp();
        }

        // Backprop activation gradient dPrev = s_gbuf * W_nt (s_w_tile) * ReLU'(prev_a)
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1, fa2, fa3;
        wmma::load_matrix_sync(fa0, s_gbuf[warp_id] + 0, 64);
        wmma::load_matrix_sync(fa1, s_gbuf[warp_id] + 16, 64);
        wmma::load_matrix_sync(fa2, s_gbuf[warp_id] + 32, 64);
        wmma::load_matrix_sync(fa3, s_gbuf[warp_id] + 48, 64);

        for (int pass = 0; pass < 2; ++pass) {
            int col_base = pass * 32;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
            wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>& ak =
                    (k == 0) ? fa0 : ((k == 1) ? fa1 : ((k == 2) ? fa2 : fa3));
                wmma::load_matrix_sync(fb0, s_w_tile + (k * 16) * 64 + col_base + 0, 64);
                wmma::load_matrix_sync(fb1, s_w_tile + (k * 16) * 64 + col_base + 16, 64);
                wmma::mma_sync(fc0, ak, fb0, fc0);
                wmma::mma_sync(fc1, ak, fb1, fc1);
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

    // Scatter hash grid input gradients for valid rows (lanes 0..15)
    if (lane < 16 && row_valid) {
        float ge[M_HASH_LEVELS * M_F_DIM];
        #pragma unroll
        for (int i = 0; i < M_HASH_LEVELS * M_F_DIM; ++i) {
            ge[i] = __half2float(s_gbuf[warp_id][lane * 64 + i]) * inv_n;
        }
        encode_muller_hash_bwd(row_geom, world_box, ge, grads, blind_zero, max_levels);
    }
}

extern "C" __global__ void hash_muller_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float ema_decay, int step
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M_TOTAL_PARAMS) return;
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

    bool is_mlp = (i >= M_GRID_PARAMS);
    float lr = is_mlp ? lr_mlp : lr_grid;
    float wd = is_mlp ? 1e-4f : 1e-6f;
    float p = params[i] - lr * (mh / (sqrtf(vh) + eps) + wd * params[i]);
    p = is_mlp ? fminf(fmaxf(p, -6.0f), 6.0f) : fminf(fmaxf(p, -2.5f), 2.5f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}
