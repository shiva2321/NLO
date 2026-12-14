// Hardware sm_86 FP16 Tensor-Core WMMA (16x16x16) Fused Multi-Resolution Hash-NRC
// Preserves anti-leak normal-biased coarse voxels (16^3..256^3, T=32768) + ReLU half-space encoding,
// FP32 master weights + AdamW/EMA, and supports an exact FP32 scalar mode (use_wmma=0) for parity & speedup ablation.

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define QUERY_STRIDE 16
#define MAX_TRAIN_DEPTH 3

#define HASH_LEVELS 5
#define HASH_SIZE 32768
#define HASH_MASK 32767
#define F_DIM 2
#define HASH_LEVEL_PARAMS (HASH_SIZE * F_DIM)              // 65536
#define GRID_PARAMS (HASH_LEVELS * HASH_LEVEL_PARAMS)      // 327680

#define IN_DIM 32
#define H_DIM 32
#define OUT_DIM 3

#define OFF_W0 0
#define OFF_B0 (H_DIM * IN_DIM)                            // 1024
#define OFF_W1 (OFF_B0 + H_DIM)                            // 1056
#define OFF_B1 (OFF_W1 + H_DIM * H_DIM)                    // 2080
#define OFF_W2 (OFF_B1 + H_DIM)                            // 2112
#define OFF_B2 (OFF_W2 + H_DIM * H_DIM)                    // 3136
#define OFF_W3 (OFF_B2 + H_DIM)                            // 3168
#define OFF_B3 (OFF_W3 + OUT_DIM * H_DIM)                  // 3264
#define MLP_PARAMS (OFF_B3 + OUT_DIM)                      // 3267
#define TOTAL_PARAMS (GRID_PARAMS + MLP_PARAMS)            // 330947

// FP16 transposed weight buffer layout (3 * 32 * 32 = 3072 halfs):
// W0_T [0..1024), W1_T [1024..2048), W2_T [2048..3072), each [IN=32, OUT=32] row-major!
#define OFF_F16_W0 0
#define OFF_F16_W1 1024
#define OFF_F16_W2 2048
#define MLP_F16_WEIGHTS 3072

__constant__ int H_RES_W[HASH_LEVELS] = {16, 32, 64, 128, 256};

__inline__ __device__ float softplus_f(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ unsigned int spatial_hash_idx(int lvl, int res, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & HASH_MASK);
    }
    unsigned int h = ((unsigned int)ix) ^ ((unsigned int)iy * 2654435761U) ^ ((unsigned int)iz * 805459861U);
    return h & (unsigned int)HASH_MASK;
}

__device__ void encode_hash_vertex(
    const float* geom,
    const float* hash_params,
    const float* world_box,
    float* out_enc,
    int blind_zero, int max_levels
) {
    if (blind_zero) {
        for (int i = 0; i < IN_DIM; ++i) out_enc[i] = 0.0f;
        return;
    }

    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    for (int lvl = 0; lvl < HASH_LEVELS; ++lvl) {
        if (lvl >= max_levels) {
            out_enc[lvl * F_DIM + 0] = 0.0f;
            out_enc[lvl * F_DIM + 1] = 0.0f;
            continue;
        }
        int res = H_RES_W[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        const float2* tbl2 = (const float2*)(hash_params + lvl * HASH_LEVEL_PARAMS);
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
                    unsigned int slot = spatial_hash_idx(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&tbl2[slot]);
                    f0 = fmaf(w, pv.x, f0);
                    f1 = fmaf(w, pv.y, f1);
                }
            }
        }
        out_enc[lvl * F_DIM + 0] = f0;
        out_enc[lvl * F_DIM + 1] = f1;
    }

    float wox = geom[3], woy = geom[4], woz = geom[5];
    float ndwo = nrx * wox + nry * woy + nrz * woz;
    float rfx = 2.0f * ndwo * nrx - wox;
    float rfy = 2.0f * ndwo * nry - woy;
    float rfz = 2.0f * ndwo * nrz - woz;
    float cx = nxb * 2.0f - 1.0f, cy = nyb * 2.0f - 1.0f, cz = nzb * 2.0f - 1.0f;

    out_enc[10] = wox; out_enc[11] = woy; out_enc[12] = woz;
    out_enc[13] = nrx; out_enc[14] = nry; out_enc[15] = nrz;
    out_enc[16] = rfx; out_enc[17] = rfy; out_enc[18] = rfz;
    out_enc[19] = geom[12];
    out_enc[20] = geom[14];
    out_enc[21] = cx;  out_enc[22] = cy;  out_enc[23] = cz;
    out_enc[24] = fmaxf(0.0f, cx);  out_enc[25] = fmaxf(0.0f, -cx);
    out_enc[26] = fmaxf(0.0f, cy);  out_enc[27] = fmaxf(0.0f, -cy);
    out_enc[28] = fmaxf(0.0f, cz);  out_enc[29] = fmaxf(0.0f, -cz);
    out_enc[30] = geom[9]; out_enc[31] = 1.0f;
}

__device__ void encode_hash_bwd_atomic(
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

    int cap = min(max_levels, HASH_LEVELS);
    for (int lvl = 0; lvl < cap; ++lvl) {
        int res = H_RES_W[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        float* g_tbl = grad_hash + lvl * HASH_LEVEL_PARAMS;
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        float ge0 = grad_enc[lvl * F_DIM + 0], ge1 = grad_enc[lvl * F_DIM + 1];

        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    if (w == 0.0f) continue;
                    unsigned int slot = spatial_hash_idx(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    if (ge0 != 0.0f) atomicAdd(&g_tbl[slot * F_DIM + 0], w * ge0);
                    if (ge1 != 0.0f) atomicAdd(&g_tbl[slot * F_DIM + 1], w * ge1);
                }
            }
        }
    }
}

// Convert FP32 MLP weights W0,W1,W2 ([OUT=32, IN=32]) -> FP16 transposed W0_T,W1_T,W2_T ([IN=32, OUT=32])
// Also produces non-transposed FP16 W0_NT,W1_NT,W2_NT ([OUT=32, IN=32]) for WMMA backward dX = dH * W!
extern "C" __global__ void hash_nrc_sync_fp16_weights_kernel(
    const float* __restrict__ params_src,
    half* __restrict__ mlp_f16_t,   // 3 * 1024 halfs: W_T[in * 32 + out]
    half* __restrict__ mlp_f16_nt   // 3 * 1024 halfs: W[out * 32 + in]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MLP_F16_WEIGHTS) return;
    int layer = idx >> 10;          // 0, 1, 2
    int rem = idx & 1023;
    int r = rem >> 5;               // 0..31
    int c = rem & 31;               // 0..31
    int off_f32 = (layer == 0) ? OFF_W0 : ((layer == 1) ? OFF_W1 : OFF_W2);
    const float* w_f32 = params_src + GRID_PARAMS + off_f32;
    // W_f32 is [out=r, in=c]
    half val = __float2half(w_f32[r * 32 + c]);
    mlp_f16_nt[layer * 1024 + r * 32 + c] = val;
    mlp_f16_t[layer * 1024 + c * 32 + r] = val;
}

// Warp-level 16x32 * 32x32 WMMA Tensor-Core layer + fused Bias & LeakyReLU(0.01) epilogue
__device__ __forceinline__ void wmma_layer_32x32(
    half* s_act_tile,       // [16, 32] half row-major (in/out)
    float* s_tmp_tile,      // [16, 32] float row-major scratch
    const half* s_w_t,      // [32, 32] half row-major (W^T)
    const float* s_bias,    // [32] float
    int lane
) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b00, b10, b01, b11;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;

    wmma::load_matrix_sync(a0, s_act_tile + 0, 32);
    wmma::load_matrix_sync(a1, s_act_tile + 16, 32);

    wmma::load_matrix_sync(b00, s_w_t + 0 * 32 + 0, 32);
    wmma::load_matrix_sync(b10, s_w_t + 16 * 32 + 0, 32);
    wmma::load_matrix_sync(b01, s_w_t + 0 * 32 + 16, 32);
    wmma::load_matrix_sync(b11, s_w_t + 16 * 32 + 16, 32);

    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);

    wmma::mma_sync(c0, a0, b00, c0);
    wmma::mma_sync(c0, a1, b10, c0);
    wmma::mma_sync(c1, a0, b01, c1);
    wmma::mma_sync(c1, a1, b11, c1);

    wmma::store_matrix_sync(s_tmp_tile + 0, c0, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(s_tmp_tile + 16, c1, 32, wmma::mem_row_major);
    __syncwarp();

    // Fused Bias + LeakyReLU(0.01) -> half across all 32 lanes (16 elements per lane!)
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int pos = r * 32 + lane;
        float v = s_tmp_tile[pos] + s_bias[lane];
        v = (v > 0.0f) ? v : (0.01f * v);
        s_act_tile[pos] = __float2half(v);
    }
    __syncwarp();
}

// ---- Kernel 1: Hardware sm_86 FP16 WMMA Tensor-Core Fused Hash-NRC Evaluation ----
// Launch with blockDim.x = 128 (4 warps per block = 128 pixels per block).
// Supports direct pixel addressing (pix_map == nullptr) OR indirect half-res addressing (pix_map != nullptr)!
extern "C" __global__ void hash_nrc_eval_wmma_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const int*   __restrict__ pix_map,      // nullptr => dst_pix = idx, else dst_pix = pix_map[idx]
    const float* __restrict__ params_ema,
    const half*  __restrict__ mlp_ema_f16_t,
    const float* __restrict__ world_box,
    float4* __restrict__ irrad_buf,
    int total_q, int blind_zero, int max_levels
) {
    // Shared memory layout (blockDim.x = 128 => 4 warps):
    // s_w_t:    3 * 1024 half  = 6144 B
    // s_b:      3 * 32 float   = 384 B
    // s_w3:     3 * 32 float   = 384 B
    // s_b3:     3 float        = 12 B
    // s_act:    4 * 32 * 32 half  = 8192 B (each warp holds 32 pixels x 32 dims!)
    // s_tmp:    4 * 16 * 32 float = 8192 B (each warp holds 16x32 float WMMA scratch!)
    // Total SMEM = ~23.3 KB -> high occupancy on sm_86!
    __shared__ alignas(16) half  s_w_t[MLP_F16_WEIGHTS];
    __shared__ alignas(16) half  s_act[4][32 * 32];
    __shared__ alignas(16) float s_tmp[4][16 * 32];
    __shared__ alignas(16) float s_b0[32], s_b1[32], s_b2[32], s_w3[96], s_b3[4];

    const float* g_mlp = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_F16_WEIGHTS; i += blockDim.x) {
        s_w_t[i] = mlp_ema_f16_t[i];
    }
    if (threadIdx.x < 32) {
        s_b0[threadIdx.x] = g_mlp[OFF_B0 + threadIdx.x];
        s_b1[threadIdx.x] = g_mlp[OFF_B1 + threadIdx.x];
        s_b2[threadIdx.x] = g_mlp[OFF_B2 + threadIdx.x];
    }
    if (threadIdx.x < 96) {
        s_w3[threadIdx.x] = g_mlp[OFF_W3 + threadIdx.x];
    }
    if (threadIdx.x < 3) {
        s_b3[threadIdx.x] = g_mlp[OFF_B3 + threadIdx.x];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    bool valid = (idx < total_q) && (q_geom_soa[15 * total_q + idx] > 0.5f);
    // Warp-level early exit when all 32 lanes are sky or inactive!
    if (__all_sync(0xFFFFFFFFU, !valid)) return;

    float alb0 = 1.0f, alb1 = 1.0f, alb2 = 1.0f;
    half* my_row = s_act[warp_id] + lane * 32;
    if (valid) {
        float geom[15];
        #pragma unroll
        for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * total_q + idx];
        if (!blind_zero) {
            alb0 = geom[9]; alb1 = geom[10]; alb2 = geom[11];
        }
        float x_f[IN_DIM];
        encode_hash_vertex(geom, params_ema, world_box, x_f, blind_zero, max_levels);
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) my_row[k] = __float2half(x_f[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) my_row[k] = __float2half(0.0f);
    }
    __syncwarp();

    // Run 3 hidden layers (32->32->32->32) on hardware sm_86 Tensor Cores for sub-tile 0 (lanes 0..15) and sub-tile 1 (lanes 16..31)
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        half* tile = s_act[warp_id] + sub * (16 * 32);
        wmma_layer_32x32(tile, s_tmp[warp_id], s_w_t + OFF_F16_W0, s_b0, lane);
        wmma_layer_32x32(tile, s_tmp[warp_id], s_w_t + OFF_F16_W1, s_b1, lane);
        wmma_layer_32x32(tile, s_tmp[warp_id], s_w_t + OFF_F16_W2, s_b2, lane);
    }

    if (!valid) return;

    // Final linear 32->3 in FP32 registers + softplus * albedo * throughput
    float acc0 = s_b3[0], acc1 = s_b3[1], acc2 = s_b3[2];
    #pragma unroll
    for (int k = 0; k < H_DIM; ++k) {
        float h = __half2float(my_row[k]);
        acc0 = fmaf(h, s_w3[0 * 32 + k], acc0);
        acc1 = fmaf(h, s_w3[1 * 32 + k], acc1);
        acc2 = fmaf(h, s_w3[2 * 32 + k], acc2);
    }
    float p0 = softplus_f(acc0) * alb0 * q_thru_soa[0 * total_q + idx];
    float p1 = softplus_f(acc1) * alb1 * q_thru_soa[1 * total_q + idx];
    float p2 = softplus_f(acc2) * alb2 * q_thru_soa[2 * total_q + idx];

    int dst_pix = (pix_map != nullptr) ? pix_map[idx] : idx;
    float4 cur = irrad_buf[dst_pix];
    irrad_buf[dst_pix] = make_float4(cur.x + p0, cur.y + p1, cur.z + p2, cur.w);
}

// ---- Kernel 1B: Exact FP32 Scalar Reference Inference (for parity testing & FP16 WMMA speedup ablation) ----
extern "C" __global__ void hash_nrc_eval_fp32_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const int*   __restrict__ pix_map,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ irrad_buf,
    int total_q, int blind_zero, int max_levels
) {
    __shared__ float s_mlp[MLP_PARAMS];
    const float* g_mlp = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_PARAMS; i += blockDim.x) s_mlp[i] = g_mlp[i];
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_q) return;
    if (q_geom_soa[15 * total_q + idx] < 0.5f) return;

    float geom[15];
    for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * total_q + idx];
    float x[IN_DIM];
    encode_hash_vertex(geom, params_ema, world_box, x, blind_zero, max_levels);

    float h_a[H_DIM], h_b[H_DIM];
    const float* W0 = s_mlp + OFF_W0, *B0 = s_mlp + OFF_B0;
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B0[o]; const float* wr = W0 + o * IN_DIM;
        for (int k = 0; k < IN_DIM; ++k) acc = fmaf(x[k], wr[k], acc);
        h_a[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W1 = s_mlp + OFF_W1, *B1 = s_mlp + OFF_B1;
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B1[o]; const float* wr = W1 + o * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        h_b[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W2 = s_mlp + OFF_W2, *B2 = s_mlp + OFF_B2;
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B2[o]; const float* wr = W2 + o * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_b[k], wr[k], acc);
        h_a[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W3 = s_mlp + OFF_W3, *B3 = s_mlp + OFF_B3;
    float add_c[3];
    for (int c = 0; c < 3; ++c) {
        float acc = B3[c]; const float* wr = W3 + c * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        float alb_c = blind_zero ? 1.0f : geom[9 + c];
        add_c[c] = q_thru_soa[c * total_q + idx] * softplus_f(acc) * alb_c;
    }
    int dst_pix = (pix_map != nullptr) ? pix_map[idx] : idx;
    float4 cur = irrad_buf[dst_pix];
    irrad_buf[dst_pix] = make_float4(cur.x + add_c[0], cur.y + add_c[1], cur.z + add_c[2], cur.w);
}

// ---- Kernel 2: Tail Evaluation (WMMA Tensor Cores for Infinite-Bounce Bootstrapping) ----
extern "C" __global__ void hash_nrc_eval_tail_wmma_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ params_ema,
    const half*  __restrict__ mlp_ema_f16_t,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_w_t[MLP_F16_WEIGHTS];
    __shared__ alignas(16) half  s_act[4][32 * 32];
    __shared__ alignas(16) float s_tmp[4][16 * 32];
    __shared__ alignas(16) float s_b0[32], s_b1[32], s_b2[32], s_w3[96], s_b3[4];

    const float* g_mlp = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_F16_WEIGHTS; i += blockDim.x) s_w_t[i] = mlp_ema_f16_t[i];
    if (threadIdx.x < 32) {
        s_b0[threadIdx.x] = g_mlp[OFF_B0 + threadIdx.x];
        s_b1[threadIdx.x] = g_mlp[OFF_B1 + threadIdx.x];
        s_b2[threadIdx.x] = g_mlp[OFF_B2 + threadIdx.x];
    }
    if (threadIdx.x < 96) s_w3[threadIdx.x] = g_mlp[OFF_W3 + threadIdx.x];
    if (threadIdx.x < 3)  s_b3[threadIdx.x] = g_mlp[OFF_B3 + threadIdx.x];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    bool valid = (row < N) && (geom[row * QUERY_STRIDE + 15] > 0.5f);
    if (__all_sync(0xFFFFFFFFU, !valid)) return;

    half* my_row = s_act[warp_id] + lane * 32;
    if (valid) {
        float x_f[IN_DIM];
        encode_hash_vertex(geom + row * QUERY_STRIDE, params_ema, world_box, x_f, blind_zero, max_levels);
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) my_row[k] = __float2half(x_f[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) my_row[k] = __float2half(0.0f);
    }
    __syncwarp();

    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        half* tile = s_act[warp_id] + sub * (16 * 32);
        wmma_layer_32x32(tile, s_tmp[warp_id], s_w_t + OFF_F16_W0, s_b0, lane);
        wmma_layer_32x32(tile, s_tmp[warp_id], s_w_t + OFF_F16_W1, s_b1, lane);
        wmma_layer_32x32(tile, s_tmp[warp_id], s_w_t + OFF_F16_W2, s_b2, lane);
    }

    if (!valid) return;
    float acc0 = s_b3[0], acc1 = s_b3[1], acc2 = s_b3[2];
    #pragma unroll
    for (int k = 0; k < H_DIM; ++k) {
        float h = __half2float(my_row[k]);
        acc0 = fmaf(h, s_w3[0 * 32 + k], acc0);
        acc1 = fmaf(h, s_w3[1 * 32 + k], acc1);
        acc2 = fmaf(h, s_w3[2 * 32 + k], acc2);
    }
    tail_raw3[row * 3 + 0] = acc0;
    tail_raw3[row * 3 + 1] = acc1;
    tail_raw3[row * 3 + 2] = acc2;
}

// ---- Kernel 3: Suffix Target Backup ----
extern "C" __global__ void hash_nrc_backup_targets_kernel(
    const float* __restrict__ step_geom,
    const float* __restrict__ step_direct_w,
    const float* __restrict__ tail_geom,
    const float* __restrict__ tail_raw3,
    float* __restrict__ train_geom,
    float* __restrict__ train_target,
    int*   __restrict__ train_count,
    int M_rays, int max_rows, int use_tail_bootstrap, int blind_zero
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    float G[3] = {0.0f, 0.0f, 0.0f};
    const float* tg = tail_geom + r * QUERY_STRIDE;
    if (use_tail_bootstrap && tg[15] > 0.5f) {
        const float* rz = tail_raw3 + r * 3;
        G[0] = softplus_f(rz[0]) * (blind_zero ? 1.0f : tg[9]);
        G[1] = softplus_f(rz[1]) * (blind_zero ? 1.0f : tg[10]);
        G[2] = softplus_f(rz[2]) * (blind_zero ? 1.0f : tg[11]);
    }

    for (int k = MAX_TRAIN_DEPTH - 1; k >= 0; --k) {
        int sidx = r * MAX_TRAIN_DEPTH + k;
        const float* g = step_geom + sidx * QUERY_STRIDE;
        if (g[15] < 0.5f) continue;

        const float* dw = step_direct_w + sidx * 6;
        G[0] = dw[0] + dw[3] * G[0];
        G[1] = dw[1] + dw[4] * G[1];
        G[2] = dw[2] + dw[5] * G[2];

        int row = atomicAdd(train_count, 1);
        if (row < max_rows) {
            float* dst_g = train_geom + row * QUERY_STRIDE;
            for (int j = 0; j < QUERY_STRIDE; ++j) dst_g[j] = g[j];
            train_target[row * 3 + 0] = fminf(fmaxf(G[0], 0.0f), 80.0f);
            train_target[row * 3 + 1] = fminf(fmaxf(G[1], 0.0f), 80.0f);
            train_target[row * 3 + 2] = fminf(fmaxf(G[2], 0.0f), 80.0f);
        }
    }
}

// ---- Kernel 4: Fused WMMA Tensor-Core Online Training Forward + Backward + Grid Gradient Scatter ----
// Each block (128 threads = 4 warps = 128 rows) runs:
//   Encode -> WMMA Fwd (L0,L1,L2) -> L3 & Relative-L2 Loss Grad -> WMMA Bwd (dH2,dH1,dX)
//   -> Block-reduced FP32 MLP Weight Gradients (atomicAdd once per block!) + Hash Grid atomicAdd!
// This replaces 8 separate global-memory GEMM kernels with ONE single fused Tensor-Core training kernel!
extern "C" __global__ void hash_nrc_train_fused_wmma_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ train_target,
    const int*   __restrict__ train_count,
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    float* __restrict__ grads,          // TOTAL_PARAMS FP32 gradient buffer (zeroed before launch)
    float* __restrict__ loss_accum,     // 1 float
    int max_rows, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_wt[MLP_F16_WEIGHTS];
    __shared__ alignas(16) half  s_wnt[MLP_F16_WEIGHTS];
    __shared__ alignas(16) half  s_a0[2][32 * 32];
    __shared__ alignas(16) half  s_a1[2][32 * 32];
    __shared__ alignas(16) half  s_a2[2][32 * 32];
    __shared__ alignas(16) half  s_a3[2][32 * 32];
    __shared__ alignas(16) half  s_gbuf[2][32 * 32];
    __shared__ alignas(16) float s_tmp[2][16 * 32];
    __shared__ alignas(16) float s_b0[32], s_b1[32], s_b2[32], s_w3[96], s_b3[4];

    const float* g_mlp = params + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_F16_WEIGHTS; i += blockDim.x) {
        s_wt[i] = mlp_f16_t[i];
        s_wnt[i] = mlp_f16_nt[i];
    }
    if (threadIdx.x < 32) {
        s_b0[threadIdx.x] = g_mlp[OFF_B0 + threadIdx.x];
        s_b1[threadIdx.x] = g_mlp[OFF_B1 + threadIdx.x];
        s_b2[threadIdx.x] = g_mlp[OFF_B2 + threadIdx.x];
    }
    if (threadIdx.x < 64) {
        s_w3[threadIdx.x] = g_mlp[OFF_W3 + threadIdx.x];
        if (threadIdx.x < 32) s_w3[64 + threadIdx.x] = g_mlp[OFF_W3 + 64 + threadIdx.x];
    }
    if (threadIdx.x < 3) s_b3[threadIdx.x] = g_mlp[OFF_B3 + threadIdx.x];
    __syncthreads();

    int n_valid = min(*train_count, max_rows);
    if (n_valid <= 0) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (row < n_valid);
    if (__all_sync(0xFFFFFFFFU, !valid)) return;

    const float* gp = valid ? (train_geom + row * QUERY_STRIDE) : nullptr;
    float alb[3] = {1.0f, 1.0f, 1.0f};
    float tgt[3] = {0.0f, 0.0f, 0.0f};
    if (valid) {
        if (!blind_zero) { alb[0] = gp[9]; alb[1] = gp[10]; alb[2] = gp[11]; }
        tgt[0] = train_target[row * 3 + 0];
        tgt[1] = train_target[row * 3 + 1];
        tgt[2] = train_target[row * 3 + 2];
        float xf[IN_DIM];
        encode_hash_vertex(gp, params, world_box, xf, blind_zero, max_levels);
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) s_a0[warp_id][lane * 32 + k] = __float2half(xf[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) s_a0[warp_id][lane * 32 + k] = __float2half(0.0f);
    }
    __syncwarp();

    // Forward L0 -> s_a1, L1 -> s_a2, L2 -> s_a3 using WMMA Tensor Cores!
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int off = sub * (16 * 32);
        // Copy s_a0 -> s_a1 scratch and run L0
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb00, fb10, fb01, fb11;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;

        // L0: s_a0 * W0_T -> s_a1
        wmma::load_matrix_sync(fa0, s_a0[warp_id] + off, 32);
        wmma::load_matrix_sync(fa1, s_a0[warp_id] + off + 16, 32);
        wmma::load_matrix_sync(fb00, s_wt + OFF_F16_W0, 32);
        wmma::load_matrix_sync(fb10, s_wt + OFF_F16_W0 + 16 * 32, 32);
        wmma::load_matrix_sync(fb01, s_wt + OFF_F16_W0 + 16, 32);
        wmma::load_matrix_sync(fb11, s_wt + OFF_F16_W0 + 16 * 32 + 16, 32);
        wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
        wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
        wmma::mma_sync(fc1, fa0, fb01, fc1); wmma::mma_sync(fc1, fa1, fb11, fc1);
        wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(s_tmp[warp_id] + 16, fc1, 32, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = s_tmp[warp_id][r * 32 + lane] + s_b0[lane];
            s_a1[warp_id][off + r * 32 + lane] = __float2half((v > 0.0f) ? v : (0.01f * v));
        }
        __syncwarp();

        // L1: s_a1 * W1_T -> s_a2
        wmma::load_matrix_sync(fa0, s_a1[warp_id] + off, 32);
        wmma::load_matrix_sync(fa1, s_a1[warp_id] + off + 16, 32);
        wmma::load_matrix_sync(fb00, s_wt + OFF_F16_W1, 32);
        wmma::load_matrix_sync(fb10, s_wt + OFF_F16_W1 + 16 * 32, 32);
        wmma::load_matrix_sync(fb01, s_wt + OFF_F16_W1 + 16, 32);
        wmma::load_matrix_sync(fb11, s_wt + OFF_F16_W1 + 16 * 32 + 16, 32);
        wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
        wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
        wmma::mma_sync(fc1, fa0, fb01, fc1); wmma::mma_sync(fc1, fa1, fb11, fc1);
        wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(s_tmp[warp_id] + 16, fc1, 32, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = s_tmp[warp_id][r * 32 + lane] + s_b1[lane];
            s_a2[warp_id][off + r * 32 + lane] = __float2half((v > 0.0f) ? v : (0.01f * v));
        }
        __syncwarp();

        // L2: s_a2 * W2_T -> s_a3
        wmma::load_matrix_sync(fa0, s_a2[warp_id] + off, 32);
        wmma::load_matrix_sync(fa1, s_a2[warp_id] + off + 16, 32);
        wmma::load_matrix_sync(fb00, s_wt + OFF_F16_W2, 32);
        wmma::load_matrix_sync(fb10, s_wt + OFF_F16_W2 + 16 * 32, 32);
        wmma::load_matrix_sync(fb01, s_wt + OFF_F16_W2 + 16, 32);
        wmma::load_matrix_sync(fb11, s_wt + OFF_F16_W2 + 16 * 32 + 16, 32);
        wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
        wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
        wmma::mma_sync(fc1, fa0, fb01, fc1); wmma::mma_sync(fc1, fa1, fb11, fc1);
        wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(s_tmp[warp_id] + 16, fc1, 32, wmma::mem_row_major);
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = s_tmp[warp_id][r * 32 + lane] + s_b2[lane];
            s_a3[warp_id][off + r * 32 + lane] = __float2half((v > 0.0f) ? v : (0.01f * v));
        }
        __syncwarp();
    }

    // L3 Forward + Relative-L2 Loss + dL/dz3 -> dL/da3 into s_gbuf!
    float dz3[3] = {0.0f, 0.0f, 0.0f};
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);
    if (valid) {
        float z3[3] = {s_b3[0], s_b3[1], s_b3[2]};
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float h = __half2float(s_a3[warp_id][lane * 32 + k]);
            z3[0] = fmaf(h, s_w3[0 * 32 + k], z3[0]);
            z3[1] = fmaf(h, s_w3[1 * 32 + k], z3[1]);
            z3[2] = fmaf(h, s_w3[2 * 32 + k], z3[2]);
        }
        for (int c = 0; c < 3; ++c) {
            float sp = softplus_f(z3[c]);
            float pred = sp * alb[c];
            float diff = pred - tgt[c];
            float denom = pred * pred + 0.01f;
            float inv_d = 1.0f / denom;
            row_loss += (diff * diff) * inv_d * (1.0f / 3.0f);
            float sig = (z3[c] > 16.0f) ? 1.0f : ((z3[c] < -16.0f) ? 0.0f : (1.0f / (1.0f + expf(-z3[c]))));
            float g_c = (2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sig;
            dz3[c] = fminf(fmaxf(g_c, -16.0f), 16.0f);
        }
        // dZ2 = (W3^T * dz3) * lrelu'(a3)
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float g = dz3[0] * s_w3[0 * 32 + k] + dz3[1] * s_w3[1 * 32 + k] + dz3[2] * s_w3[2 * 32 + k];
            float a = __half2float(s_a3[warp_id][lane * 32 + k]);
            s_gbuf[warp_id][lane * 32 + k] = __float2half((a > 0.0f) ? g : (0.01f * g));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) s_gbuf[warp_id][lane * 32 + k] = __float2half(0.0f);
    }
    __syncwarp();

    // Warp-reduce loss & L3 weight/bias gradients -> single atomicAdd per warp!
    float* g_mlp_out = grads + GRID_PARAMS;
    for (int off = 16; off > 0; off >>= 1) row_loss += __shfl_down_sync(0xFFFFFFFFU, row_loss, off);
    if (lane == 0 && row_loss > 0.0f) atomicAdd(loss_accum, row_loss * inv_n);

    // L3 W3 & B3 gradient reduction across warp's 32 rows (lane k accumulates col k across all 32 rows!)
    float gw3_0 = 0.0f, gw3_1 = 0.0f, gw3_2 = 0.0f;
    float gb3_0 = dz3[0], gb3_1 = dz3[1], gb3_2 = dz3[2];
    for (int off = 16; off > 0; off >>= 1) {
        gb3_0 += __shfl_down_sync(0xFFFFFFFFU, gb3_0, off);
        gb3_1 += __shfl_down_sync(0xFFFFFFFFU, gb3_1, off);
        gb3_2 += __shfl_down_sync(0xFFFFFFFFU, gb3_2, off);
    }
    if (lane == 0) {
        atomicAdd(&g_mlp_out[OFF_B3 + 0], gb3_0 * inv_n);
        atomicAdd(&g_mlp_out[OFF_B3 + 1], gb3_1 * inv_n);
        atomicAdd(&g_mlp_out[OFF_B3 + 2], gb3_2 * inv_n);
    }
    // Use s_tmp to broadcast dz3[32][3] cleanly so lane k reduces W3[c, k] in 32 iterations
    if (lane < 32) {
        s_tmp[warp_id][0 * 32 + lane] = dz3[0];
        s_tmp[warp_id][1 * 32 + lane] = dz3[1];
        s_tmp[warp_id][2 * 32 + lane] = dz3[2];
    }
    __syncwarp();
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float h = __half2float(s_a3[warp_id][r * 32 + lane]);
        gw3_0 = fmaf(s_tmp[warp_id][0 * 32 + r], h, gw3_0);
        gw3_1 = fmaf(s_tmp[warp_id][1 * 32 + r], h, gw3_1);
        gw3_2 = fmaf(s_tmp[warp_id][2 * 32 + r], h, gw3_2);
    }
    atomicAdd(&g_mlp_out[OFF_W3 + 0 * 32 + lane], gw3_0 * inv_n);
    atomicAdd(&g_mlp_out[OFF_W3 + 1 * 32 + lane], gw3_1 * inv_n);
    atomicAdd(&g_mlp_out[OFF_W3 + 2 * 32 + lane], gw3_2 * inv_n);
    __syncwarp();

    // Helper lambda-style backward step for Layer L in {2, 1, 0}:
    // 1. Reduce dB[lane] = sum_r gbuf[r, lane]
    // 2. Reduce dW[o, k] = sum_r gbuf[r, o] * prev_a[r, k] using WMMA (gbuf^T * prev_a)!!
    //    Wait: gbuf is [32, 32] (rows x out), prev_a is [32, 32] (rows x in):
    //    dW[out, in] = gbuf^T [32, 32] * prev_a [32, 32] -> 4 WMMA col_major x row_major tiles!!
    // 3. Backprop dPrev = gbuf [32, 32] * W_nt [32, 32] -> 2 sub-tiles x 4 WMMA tiles + lrelu'(prev_a)!

    // ---- Backward Layer 2 (s_gbuf = dZ2, prev = s_a2) ----
    {
        float gb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) gb += __half2float(s_gbuf[warp_id][r * 32 + lane]);
        atomicAdd(&g_mlp_out[OFF_B2 + lane], gb * inv_n);

        // dW2[32, 32] = (s_gbuf)^T * s_a2 via WMMA! (col_major load of [32, 32] row-major IS transpose!)
        for (int om = 0; om < 2; ++om) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> ga0, ga1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> pb00, pb10, pb01, pb11;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw0, dw1;
            wmma::load_matrix_sync(ga0, s_gbuf[warp_id] + 0 * 32 + om * 16, 32);
            wmma::load_matrix_sync(ga1, s_gbuf[warp_id] + 16 * 32 + om * 16, 32);
            wmma::load_matrix_sync(pb00, s_a2[warp_id] + 0 * 32 + 0, 32);
            wmma::load_matrix_sync(pb10, s_a2[warp_id] + 16 * 32 + 0, 32);
            wmma::load_matrix_sync(pb01, s_a2[warp_id] + 0 * 32 + 16, 32);
            wmma::load_matrix_sync(pb11, s_a2[warp_id] + 16 * 32 + 16, 32);
            wmma::fill_fragment(dw0, 0.0f); wmma::fill_fragment(dw1, 0.0f);
            wmma::mma_sync(dw0, ga0, pb00, dw0); wmma::mma_sync(dw0, ga1, pb10, dw0);
            wmma::mma_sync(dw1, ga0, pb01, dw1); wmma::mma_sync(dw1, ga1, pb11, dw1);
            wmma::store_matrix_sync(s_tmp[warp_id] + 0, dw0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + 16, dw1, 32, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                atomicAdd(&g_mlp_out[OFF_W2 + (om * 16 + r) * 32 + lane], s_tmp[warp_id][r * 32 + lane] * inv_n);
            }
            __syncwarp();
        }

        // dZ1 = (dZ2 * W2_nt) * lrelu'(s_a2)
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int off = sub * (16 * 32);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb00, fb10, fb01, fb11;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
            wmma::load_matrix_sync(fa0, s_gbuf[warp_id] + off, 32);
            wmma::load_matrix_sync(fa1, s_gbuf[warp_id] + off + 16, 32);
            wmma::load_matrix_sync(fb00, s_wnt + OFF_F16_W2, 32);
            wmma::load_matrix_sync(fb10, s_wnt + OFF_F16_W2 + 16 * 32, 32);
            wmma::load_matrix_sync(fb01, s_wnt + OFF_F16_W2 + 16, 32);
            wmma::load_matrix_sync(fb11, s_wnt + OFF_F16_W2 + 16 * 32 + 16, 32);
            wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
            wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
            wmma::mma_sync(fc1, fa0, fb01, fc1); wmma::mma_sync(fc1, fa1, fb11, fc1);
            wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + 16, fc1, 32, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float g = s_tmp[warp_id][r * 32 + lane];
                float a = __half2float(s_a2[warp_id][off + r * 32 + lane]);
                s_gbuf[warp_id][off + r * 32 + lane] = __float2half((a > 0.0f) ? g : (0.01f * g));
            }
            __syncwarp();
        }
    }

    // ---- Backward Layer 1 (s_gbuf = dZ1, prev = s_a1) ----
    {
        float gb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) gb += __half2float(s_gbuf[warp_id][r * 32 + lane]);
        atomicAdd(&g_mlp_out[OFF_B1 + lane], gb * inv_n);

        for (int om = 0; om < 2; ++om) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> ga0, ga1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> pb00, pb10, pb01, pb11;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw0, dw1;
            wmma::load_matrix_sync(ga0, s_gbuf[warp_id] + 0 * 32 + om * 16, 32);
            wmma::load_matrix_sync(ga1, s_gbuf[warp_id] + 16 * 32 + om * 16, 32);
            wmma::load_matrix_sync(pb00, s_a1[warp_id] + 0 * 32 + 0, 32);
            wmma::load_matrix_sync(pb10, s_a1[warp_id] + 16 * 32 + 0, 32);
            wmma::load_matrix_sync(pb01, s_a1[warp_id] + 0 * 32 + 16, 32);
            wmma::load_matrix_sync(pb11, s_a1[warp_id] + 16 * 32 + 16, 32);
            wmma::fill_fragment(dw0, 0.0f); wmma::fill_fragment(dw1, 0.0f);
            wmma::mma_sync(dw0, ga0, pb00, dw0); wmma::mma_sync(dw0, ga1, pb10, dw0);
            wmma::mma_sync(dw1, ga0, pb01, dw1); wmma::mma_sync(dw1, ga1, pb11, dw1);
            wmma::store_matrix_sync(s_tmp[warp_id] + 0, dw0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + 16, dw1, 32, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                atomicAdd(&g_mlp_out[OFF_W1 + (om * 16 + r) * 32 + lane], s_tmp[warp_id][r * 32 + lane] * inv_n);
            }
            __syncwarp();
        }

        // dZ0 = (dZ1 * W1_nt) * lrelu'(s_a1)
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int off = sub * (16 * 32);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb00, fb10, fb01, fb11;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;
            wmma::load_matrix_sync(fa0, s_gbuf[warp_id] + off, 32);
            wmma::load_matrix_sync(fa1, s_gbuf[warp_id] + off + 16, 32);
            wmma::load_matrix_sync(fb00, s_wnt + OFF_F16_W1, 32);
            wmma::load_matrix_sync(fb10, s_wnt + OFF_F16_W1 + 16 * 32, 32);
            wmma::load_matrix_sync(fb01, s_wnt + OFF_F16_W1 + 16, 32);
            wmma::load_matrix_sync(fb11, s_wnt + OFF_F16_W1 + 16 * 32 + 16, 32);
            wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
            wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
            wmma::mma_sync(fc1, fa0, fb01, fc1); wmma::mma_sync(fc1, fa1, fb11, fc1);
            wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + 16, fc1, 32, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float g = s_tmp[warp_id][r * 32 + lane];
                float a = __half2float(s_a1[warp_id][off + r * 32 + lane]);
                s_gbuf[warp_id][off + r * 32 + lane] = __float2half((a > 0.0f) ? g : (0.01f * g));
            }
            __syncwarp();
        }
    }

    // ---- Backward Layer 0 (s_gbuf = dZ0, prev = s_a0) + Scatter Hash Grid Gradients ----
    {
        float gb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) gb += __half2float(s_gbuf[warp_id][r * 32 + lane]);
        atomicAdd(&g_mlp_out[OFF_B0 + lane], gb * inv_n);

        for (int om = 0; om < 2; ++om) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> ga0, ga1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> pb00, pb10, pb01, pb11;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw0, dw1;
            wmma::load_matrix_sync(ga0, s_gbuf[warp_id] + 0 * 32 + om * 16, 32);
            wmma::load_matrix_sync(ga1, s_gbuf[warp_id] + 16 * 32 + om * 16, 32);
            wmma::load_matrix_sync(pb00, s_a0[warp_id] + 0 * 32 + 0, 32);
            wmma::load_matrix_sync(pb10, s_a0[warp_id] + 16 * 32 + 0, 32);
            wmma::load_matrix_sync(pb01, s_a0[warp_id] + 0 * 32 + 16, 32);
            wmma::load_matrix_sync(pb11, s_a0[warp_id] + 16 * 32 + 16, 32);
            wmma::fill_fragment(dw0, 0.0f); wmma::fill_fragment(dw1, 0.0f);
            wmma::mma_sync(dw0, ga0, pb00, dw0); wmma::mma_sync(dw0, ga1, pb10, dw0);
            wmma::mma_sync(dw1, ga0, pb01, dw1); wmma::mma_sync(dw1, ga1, pb11, dw1);
            wmma::store_matrix_sync(s_tmp[warp_id] + 0, dw0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + 16, dw1, 32, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                atomicAdd(&g_mlp_out[OFF_W0 + (om * 16 + r) * 32 + lane], s_tmp[warp_id][r * 32 + lane] * inv_n);
            }
            __syncwarp();
        }

        // Only need first 10 input gradients (5 levels * 2 features) -> single 16x16 col tile!
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int off = sub * (16 * 32);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb00, fb10;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0;
            wmma::load_matrix_sync(fa0, s_gbuf[warp_id] + off, 32);
            wmma::load_matrix_sync(fa1, s_gbuf[warp_id] + off + 16, 32);
            wmma::load_matrix_sync(fb00, s_wnt + OFF_F16_W0, 32);
            wmma::load_matrix_sync(fb10, s_wnt + OFF_F16_W0 + 16 * 32, 32);
            wmma::fill_fragment(fc0, 0.0f);
            wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
            wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
            __syncwarp();
            if (lane < 16) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_a0[warp_id][off + r * 32 + lane] = __float2half(s_tmp[warp_id][r * 32 + lane]);
                }
            }
            __syncwarp();
        }
    }

    if (valid && !blind_zero) {
        float grad_enc[10];
        #pragma unroll
        for (int k = 0; k < 10; ++k) grad_enc[k] = __half2float(s_a0[warp_id][lane * 32 + k]) * inv_n;
        encode_hash_bwd_atomic(gp, world_box, grad_enc, grads, blind_zero, max_levels);
    }
}

// ---- Kernel 5: AdamW + EMA Step (FP32 Master Weights) ----
extern "C" __global__ void hash_nrc_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float wd_grid, float wd_mlp, float ema_decay,
    float bc1, float bc2, int n_params
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_params) return;

    float g = grads[i];
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -2.0f), 2.0f);

    float m = 0.9f * m_buf[i] + 0.1f * g;
    float v = 0.99f * v_buf[i] + 0.01f * (g * g);
    m_buf[i] = m;
    v_buf[i] = v;

    float mhat = m / bc1;
    float vhat = v / bc2;
    float p = params[i];
    bool is_grid = (i < GRID_PARAMS);
    float lr = is_grid ? lr_grid : lr_mlp;
    float wd = is_grid ? wd_grid : wd_mlp;
    p -= lr * (mhat / (sqrtf(vhat) + 1e-6f) + wd * p);
    if (is_grid) p = fminf(fmaxf(p, -4.0f), 4.0f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}
