// Dual-Head Neural Bidirectional Split-Lobe Radiance Field (N-BSRF)
// with Learned Aleatoric Specular Uncertainty & Hardware sm_86 FP16 WMMA Online Training.
//
// Parameter Layout (334,280 total FP32 parameters — symmetric dual uncertainty heads!):
//   [0 .. 327,680)        : Shared 5-level normal-biased anti-leak hash grid (16^3..256^3, T=32768, F=2)
//   [327,680 .. 330,980)  : Head 1 MLP_diff (32->32->32->4, 3,300 params, view-independent L_diff + sigma_diff!)
//   [330,980 .. 334,280)  : Head 2 MLP_spec (32->32->32->4, 3,300 params, reflection + log-roughness L_spec + sigma_spec!)

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define QUERY_STRIDE 16
#define HASH_LEVELS 5
#define HASH_SIZE 32768
#define HASH_MASK 32767
#define F_DIM 2
#define HASH_LEVEL_PARAMS (HASH_SIZE * F_DIM)              // 65536
#define GRID_PARAMS (HASH_LEVELS * HASH_LEVEL_PARAMS)      // 327680

#define IN_DIM 32
#define H_DIM 32

// Head 1 (Diffuse + Aleatoric Diffuse Uncertainty, OUT=4)
#define OFF_D_W0 0
#define OFF_D_B0 1024
#define OFF_D_W1 1056
#define OFF_D_B1 2080
#define OFF_D_W2 2112
#define OFF_D_B2 3136
#define OFF_D_W3 3168                                      // 4 * 32 = 128
#define OFF_D_B3 3296                                      // 4
#define MLP_DIFF_PARAMS 3300

// Head 2 (Specular + Aleatoric Specular Uncertainty, OUT=4)
#define HEAD_SPEC_BASE (GRID_PARAMS + MLP_DIFF_PARAMS)     // 330980
#define OFF_S_W0 0
#define OFF_S_B0 1024
#define OFF_S_W1 1056
#define OFF_S_B1 2080
#define OFF_S_W2 2112
#define OFF_S_B2 3136
#define OFF_S_W3 3168                                      // 4 * 32 = 128
#define OFF_S_B3 3296                                      // 4
#define MLP_SPEC_PARAMS 3300

#define NBSRF_TOTAL_PARAMS (GRID_PARAMS + MLP_DIFF_PARAMS + MLP_SPEC_PARAMS) // 334280

// FP16 weight buffers: 6 * 1024 = 6144 halfs (layers 0..2 = Head 1 Diff, layers 3..5 = Head 2 Spec)
#define NBSRF_F16_WEIGHTS 6144
#define OFF_F16_D0 0
#define OFF_F16_D1 1024
#define OFF_F16_D2 2048
#define OFF_F16_S0 3072
#define OFF_F16_S1 4096
#define OFF_F16_S2 5120

__constant__ int H_RES_NB[HASH_LEVELS] = {16, 32, 64, 128, 256};

__inline__ __device__ float softplus_nb(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float sigmoid_nb(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ unsigned int hash_slot_nb(int lvl, int res, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & HASH_MASK);
    }
    unsigned int h = ((unsigned int)ix) ^ ((unsigned int)iy * 2654435761U) ^ ((unsigned int)iz * 805459861U);
    return h & (unsigned int)HASH_MASK;
}

// ---- Encoding 1: Strictly View-Independent Diffuse Irradiance Encoding (ZERO wo / ZERO refl!) ----
__device__ void encode_nbsrf_diff(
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
        int res = H_RES_NB[lvl];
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
                    unsigned int slot = hash_slot_nb(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&tbl2[slot]);
                    f0 = fmaf(w, pv.x, f0);
                    f1 = fmaf(w, pv.y, f1);
                }
            }
        }
        out_enc[lvl * F_DIM + 0] = f0;
        out_enc[lvl * F_DIM + 1] = f1;
    }

    float cx = nxb * 2.0f - 1.0f, cy = nyb * 2.0f - 1.0f, cz = nzb * 2.0f - 1.0f;
    out_enc[10] = nrx; out_enc[11] = nry; out_enc[12] = nrz;
    out_enc[13] = fmaxf(0.0f, nrx); out_enc[14] = fmaxf(0.0f, -nrx);
    out_enc[15] = fmaxf(0.0f, nry); out_enc[16] = fmaxf(0.0f, -nry);
    out_enc[17] = fmaxf(0.0f, nrz); out_enc[18] = fmaxf(0.0f, -nrz);
    out_enc[19] = cx;  out_enc[20] = cy;  out_enc[21] = cz;
    out_enc[22] = fmaxf(0.0f, cx);  out_enc[23] = fmaxf(0.0f, -cx);
    out_enc[24] = fmaxf(0.0f, cy);  out_enc[25] = fmaxf(0.0f, -cy);
    out_enc[26] = fmaxf(0.0f, cz);  out_enc[27] = fmaxf(0.0f, -cz);
    out_enc[28] = geom[9]; out_enc[29] = geom[10]; out_enc[30] = geom[11];
    out_enc[31] = 1.0f;
}

// ---- Encoding 2: Reflection-Vector + Log-Roughness Conditioned Specular Encoding ----
__device__ void encode_nbsrf_spec(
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
    float wox = geom[3], woy = geom[4], woz = geom[5];
    float ndwo = nrx * wox + nry * woy + nrz * woz;
    float rfx = 2.0f * ndwo * nrx - wox;
    float rfy = 2.0f * ndwo * nry - woy;
    float rfz = 2.0f * ndwo * nrz - woz;

    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    for (int lvl = 0; lvl < HASH_LEVELS; ++lvl) {
        if (lvl >= max_levels) {
            out_enc[lvl * F_DIM + 0] = 0.0f;
            out_enc[lvl * F_DIM + 1] = 0.0f;
            continue;
        }
        int res = H_RES_NB[lvl];
        float nb = (lvl <= 2) ? (0.30f / (float)res) : (0.10f / (float)res);
        float rb = (lvl <= 2) ? (0.10f / (float)res) : (0.04f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * nb + rfx * rb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb + rfy * rb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb + rfz * rb, 0.0f), 0.99999f);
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
                    unsigned int slot = hash_slot_nb(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&tbl2[slot]);
                    f0 = fmaf(w, pv.x, f0);
                    f1 = fmaf(w, pv.y, f1);
                }
            }
        }
        out_enc[lvl * F_DIM + 0] = f0;
        out_enc[lvl * F_DIM + 1] = f1;
    }

    float cx = nxb * 2.0f - 1.0f, cy = nyb * 2.0f - 1.0f, cz = nzb * 2.0f - 1.0f;
    float log_r = logf(fminf(fmaxf(geom[12], 0.02f), 1.0f)) * 0.35f + 1.0f;
    out_enc[10] = rfx; out_enc[11] = rfy; out_enc[12] = rfz;
    out_enc[13] = fmaxf(0.0f, rfx); out_enc[14] = fmaxf(0.0f, -rfx);
    out_enc[15] = fmaxf(0.0f, rfy); out_enc[16] = fmaxf(0.0f, -rfy);
    out_enc[17] = fmaxf(0.0f, rfz); out_enc[18] = fmaxf(0.0f, -rfz);
    out_enc[19] = nrx; out_enc[20] = nry; out_enc[21] = nrz;
    out_enc[22] = wox; out_enc[23] = woy; out_enc[24] = woz;
    out_enc[25] = log_r;
    out_enc[26] = geom[14]; // |n.wo|
    out_enc[27] = cx; out_enc[28] = cy; out_enc[29] = cz;
    out_enc[30] = geom[13]; // spec_frac
    out_enc[31] = 1.0f;
}

__device__ void hash_bwd_scatter_nb(
    const float* geom, const float* world_box, const float* grad_enc, float* grad_hash,
    int is_spec, int blind_zero, int max_levels
) {
    if (blind_zero) return;
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
    if (is_spec) {
        float wox = geom[3], woy = geom[4], woz = geom[5];
        float ndwo = nrx * wox + nry * woy + nrz * woz;
        rfx = 2.0f * ndwo * nrx - wox;
        rfy = 2.0f * ndwo * nry - woy;
        rfz = 2.0f * ndwo * nrz - woz;
    }
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    int cap = min(max_levels, HASH_LEVELS);
    for (int lvl = 0; lvl < cap; ++lvl) {
        int res = H_RES_NB[lvl];
        float nb = is_spec ? ((lvl <= 2) ? (0.30f / (float)res) : (0.10f / (float)res))
                           : ((lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res));
        float rb = is_spec ? ((lvl <= 2) ? (0.10f / (float)res) : (0.04f / (float)res)) : 0.0f;
        float nx = fminf(fmaxf(nxb + nrx * nb + rfx * rb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb + rfy * rb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb + rfz * rb, 0.0f), 0.99999f);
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
                    unsigned int slot = hash_slot_nb(lvl, res, x0 + dx, y0 + dy, z0 + dz);
                    if (ge0 != 0.0f) atomicAdd(&g_tbl[slot * F_DIM + 0], w * ge0);
                    if (ge1 != 0.0f) atomicAdd(&g_tbl[slot * F_DIM + 1], w * ge1);
                }
            }
        }
    }
}

// Fast register-resident FP32 MLP helper (zero WMMA overhead on H_DIM=32 inference!)
__device__ void eval_mlp_32x32x32_fp32(
    const float* x_in,
    const float* s_mlp, // starts at OFF_W0
    int out_dim,
    float* z_out
) {
    float h_a[H_DIM], h_b[H_DIM];
    const float* W0 = s_mlp + OFF_D_W0, *B0 = s_mlp + OFF_D_B0;
    #pragma unroll
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B0[o]; const float* wr = W0 + o * IN_DIM;
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) acc = fmaf(x_in[k], wr[k], acc);
        h_a[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W1 = s_mlp + OFF_D_W1, *B1 = s_mlp + OFF_D_B1;
    #pragma unroll
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B1[o]; const float* wr = W1 + o * H_DIM;
        #pragma unroll
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        h_b[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W2 = s_mlp + OFF_D_W2, *B2 = s_mlp + OFF_D_B2;
    #pragma unroll
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B2[o]; const float* wr = W2 + o * H_DIM;
        #pragma unroll
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_b[k], wr[k], acc);
        h_a[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W3 = s_mlp + OFF_D_W3;
    const float* B3 = s_mlp + (out_dim == 4 ? OFF_S_B3 : OFF_D_B3);
    for (int c = 0; c < out_dim; ++c) {
        float acc = B3[c]; const float* wr = W3 + c * H_DIM;
        #pragma unroll
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        z_out[c] = acc;
    }
}

// ---- Kernel 0: Sync FP32 Dual-Head MLP Weights -> FP16 Transposed & Non-Transposed for WMMA ----
extern "C" __global__ void hash_nbsrf_sync_fp16_kernel(
    const float* __restrict__ params_src,
    half* __restrict__ mlp_f16_t,
    half* __restrict__ mlp_f16_nt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= NBSRF_F16_WEIGHTS) return;
    int layer = idx >> 10; // 0..2 = Diff, 3..5 = Spec
    int rem = idx & 1023;
    int r = rem >> 5;
    int c = rem & 31;
    const float* base = (layer < 3) ? (params_src + GRID_PARAMS) : (params_src + HEAD_SPEC_BASE);
    int ll = (layer < 3) ? layer : (layer - 3);
    int off = (ll == 0) ? OFF_D_W0 : ((ll == 1) ? OFF_D_W1 : OFF_D_W2);
    half v = __float2half(base[off + r * 32 + c]);
    mlp_f16_nt[layer * 1024 + r * 32 + c] = v;
    mlp_f16_t[layer * 1024 + c * 32 + r] = v;
}

// ---- Kernel 1: Pre-Pass Head 2 Specular + Uncertainty Prediction on Glossy Primary G-Buffer Pixels ----
extern "C" __global__ void hash_nbsrf_pre_spec_unc_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_spec_alb,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ nbsrf_spec_pred_unc, // (L_spec_R, L_spec_G, L_spec_B, sigma_spec)
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels
) {
    __shared__ float s_spec[MLP_SPEC_PARAMS];
    const float* g_spec = params_ema + HEAD_SPEC_BASE;
    for (int i = threadIdx.x; i < MLP_SPEC_PARAMS; i += blockDim.x) s_spec[i] = g_spec[i];
    __syncthreads();

    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        nbsrf_spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        return;
    }
    float4 nr = g_norm_r[pix];
    float4 sa = g_spec_alb[pix];
    float rough = nr.w;
    float sf = sa.w;
    // Early exit for matte pixels (zero wasted compute!)
    if (!(sf > 0.15f && rough < 0.48f)) {
        nbsrf_spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float dx = cx - pt.x, dy = cy - pt.y, dz = cz - pt.z;
    float inv_l = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-12f));
    float wox = dx * inv_l, woy = dy * inv_l, woz = dz * inv_l;

    float geom[15];
    geom[0] = pt.x; geom[1] = pt.y; geom[2] = pt.z;
    geom[3] = wox;  geom[4] = woy;  geom[5] = woz;
    geom[6] = nr.x; geom[7] = nr.y; geom[8] = nr.z;
    geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
    geom[12] = rough;
    geom[13] = sf;
    geom[14] = fabsf(nr.x * wox + nr.y * woy + nr.z * woz);

    float x[IN_DIM];
    encode_nbsrf_spec(geom, params_ema, world_box, x, blind_zero, max_levels);
    float z[4];
    eval_mlp_32x32x32_fp32(x, s_spec, 4, z);

    float s0 = blind_zero ? 1.0f : (sa.x * sf);
    float s1 = blind_zero ? 1.0f : (sa.y * sf);
    float s2 = blind_zero ? 1.0f : (sa.z * sf);
    float l0 = softplus_nb(z[0]) * s0;
    float l1 = softplus_nb(z[1]) * s1;
    float l2 = softplus_nb(z[2]) * s2;
    float sig = softplus_nb(z[3]);
    nbsrf_spec_pred_unc[pix] = make_float4(l0, l1, l2, sig);
}

// ---- Kernel 1B: Combined Dual-Head Pre-Pass for CV-NBSRF (Predicts BOTH Diffuse & Specular + Uncertainties!) ----
extern "C" __global__ void hash_nbsrf_pre_dual_unc_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const float*  __restrict__ world_box,
    float4* __restrict__ nbsrf_diff_pred_unc, // (L_diff_R, L_diff_G, L_diff_B, sigma_diff)
    float4* __restrict__ nbsrf_spec_pred_unc, // (L_spec_R, L_spec_G, L_spec_B, sigma_spec)
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels
) {
    __shared__ float s_diff[MLP_DIFF_PARAMS];
    __shared__ float s_spec[MLP_SPEC_PARAMS];
    const float* g_diff = params_ema + GRID_PARAMS;
    const float* g_spec = params_ema + HEAD_SPEC_BASE;
    for (int i = threadIdx.x; i < MLP_DIFF_PARAMS; i += blockDim.x) s_diff[i] = g_diff[i];
    for (int i = threadIdx.x; i < MLP_SPEC_PARAMS; i += blockDim.x) s_spec[i] = g_spec[i];
    __syncthreads();

    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        nbsrf_diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        nbsrf_spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float4 nr = g_norm_r[pix];
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    float rough = nr.w;
    float sf = sa.w;
    float wd = 1.0f - sf;

    float dx = cx - pt.x, dy = cy - pt.y, dz = cz - pt.z;
    float inv_l = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-12f));
    float wox = dx * inv_l, woy = dy * inv_l, woz = dz * inv_l;

    float geom[15];
    geom[0] = pt.x; geom[1] = pt.y; geom[2] = pt.z;
    geom[3] = wox;  geom[4] = woy;  geom[5] = woz;
    geom[6] = nr.x; geom[7] = nr.y; geom[8] = nr.z;
    geom[12] = rough;
    geom[13] = sf;
    geom[14] = fabsf(nr.x * wox + nr.y * woy + nr.z * woz);

    if (wd > 0.02f) {
        geom[9] = da.x * wd; geom[10] = da.y * wd; geom[11] = da.z * wd;
        float xd[IN_DIM], zd[4];
        encode_nbsrf_diff(geom, params_ema, world_box, xd, blind_zero, max_levels);
        eval_mlp_32x32x32_fp32(xd, s_diff, 4, zd);
        float a0 = blind_zero ? 1.0f : (da.x * wd);
        float a1 = blind_zero ? 1.0f : (da.y * wd);
        float a2 = blind_zero ? 1.0f : (da.z * wd);
        nbsrf_diff_pred_unc[pix] = make_float4(
            softplus_nb(zd[0]) * a0,
            softplus_nb(zd[1]) * a1,
            softplus_nb(zd[2]) * a2,
            softplus_nb(zd[3])
        );
    } else {
        nbsrf_diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    if (sf > 0.15f && rough < 0.48f) {
        geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
        float xs[IN_DIM], zs[4];
        encode_nbsrf_spec(geom, params_ema, world_box, xs, blind_zero, max_levels);
        eval_mlp_32x32x32_fp32(xs, s_spec, 4, zs);
        float s0 = blind_zero ? 1.0f : (sa.x * sf);
        float s1 = blind_zero ? 1.0f : (sa.y * sf);
        float s2 = blind_zero ? 1.0f : (sa.z * sf);
        nbsrf_spec_pred_unc[pix] = make_float4(
            softplus_nb(zs[0]) * s0,
            softplus_nb(zs[1]) * s1,
            softplus_nb(zs[2]) * s2,
            softplus_nb(zs[3])
        );
    } else {
        nbsrf_spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---- Kernel 2: Fast FP32 Head 1 (Strictly View-Independent Diffuse Irradiance) Evaluation ----
extern "C" __global__ void hash_nbsrf_eval_diff_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const int*   __restrict__ pix_map,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ irrad_buf,
    int total_q, int blind_zero, int max_levels
) {
    __shared__ float s_diff[MLP_DIFF_PARAMS];
    const float* g_diff = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_DIFF_PARAMS; i += blockDim.x) s_diff[i] = g_diff[i];
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_q) return;
    if (q_geom_soa[15 * total_q + idx] < 0.5f) return;

    float geom[15];
    for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * total_q + idx];
    float x[IN_DIM];
    encode_nbsrf_diff(geom, params_ema, world_box, x, blind_zero, max_levels);
    float z[4];
    eval_mlp_32x32x32_fp32(x, s_diff, 4, z);

    float a0 = blind_zero ? 1.0f : geom[9];
    float a1 = blind_zero ? 1.0f : geom[10];
    float a2 = blind_zero ? 1.0f : geom[11];
    float p0 = q_thru_soa[0 * total_q + idx] * softplus_nb(z[0]) * a0;
    float p1 = q_thru_soa[1 * total_q + idx] * softplus_nb(z[1]) * a1;
    float p2 = q_thru_soa[2 * total_q + idx] * softplus_nb(z[2]) * a2;

    int dst = (pix_map != nullptr) ? pix_map[idx] : idx;
    float4 cur = irrad_buf[dst];
    irrad_buf[dst] = make_float4(cur.x + p0, cur.y + p1, cur.z + p2, cur.w);
}

__inline__ __device__ void eval_dual_bounce_rgb_nb(
    const float* geom,
    const float* params_ema,
    const float* world_box,
    const float* s_diff,
    const float* s_spec,
    int blind_zero, int max_levels,
    float* out_rgb
) {
    float sf = fminf(fmaxf(geom[13], 0.0f), 0.96f);
    float wd = 1.0f - sf;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (wd > 0.02f) {
        float xd[IN_DIM], zd[4];
        encode_nbsrf_diff(geom, params_ema, world_box, xd, blind_zero, max_levels);
        eval_mlp_32x32x32_fp32(xd, s_diff, 4, zd);
        r0 += wd * softplus_nb(zd[0]);
        r1 += wd * softplus_nb(zd[1]);
        r2 += wd * softplus_nb(zd[2]);
    }
    if (sf > 0.08f) {
        float xs[IN_DIM], zs[4];
        encode_nbsrf_spec(geom, params_ema, world_box, xs, blind_zero, max_levels);
        eval_mlp_32x32x32_fp32(xs, s_spec, 4, zs);
        r0 += sf * softplus_nb(zs[0]);
        r1 += sf * softplus_nb(zs[1]);
        r2 += sf * softplus_nb(zs[2]);
    }
    float a0 = blind_zero ? 1.0f : geom[9];
    float a1 = blind_zero ? 1.0f : geom[10];
    float a2 = blind_zero ? 1.0f : geom[11];
    out_rgb[0] = r0 * a0;
    out_rgb[1] = r1 * a1;
    out_rgb[2] = r2 * a2;
}

// ---- Kernel 3: Dual-Head Bounce Evaluation (Routes Glossy/Mirror Bounce Hits to Head 2 MLP_spec!) ----
extern "C" __global__ void hash_nbsrf_eval_bounce_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const int*   __restrict__ pix_map,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ irrad_buf,
    int total_q, int blind_zero, int max_levels
) {
    __shared__ float s_diff[MLP_DIFF_PARAMS];
    __shared__ float s_spec[MLP_SPEC_PARAMS];
    const float* g_diff = params_ema + GRID_PARAMS;
    const float* g_spec = params_ema + HEAD_SPEC_BASE;
    for (int i = threadIdx.x; i < MLP_DIFF_PARAMS; i += blockDim.x) s_diff[i] = g_diff[i];
    for (int i = threadIdx.x; i < MLP_SPEC_PARAMS; i += blockDim.x) s_spec[i] = g_spec[i];
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_q) return;
    if (q_geom_soa[15 * total_q + idx] < 0.5f) return;

    float geom[15];
    for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * total_q + idx];
    float out_rgb[3];
    eval_dual_bounce_rgb_nb(geom, params_ema, world_box, s_diff, s_spec, blind_zero, max_levels, out_rgb);

    int dst = (pix_map != nullptr) ? pix_map[idx] : idx;
    float4 cur = irrad_buf[dst];
    irrad_buf[dst] = make_float4(
        cur.x + q_thru_soa[0 * total_q + idx] * out_rgb[0],
        cur.y + q_thru_soa[1 * total_q + idx] * out_rgb[1],
        cur.z + q_thru_soa[2 * total_q + idx] * out_rgb[2],
        cur.w
    );
}

// ---- Kernel 3B: Compact Dual-Queue CV-NBSRF Bounce Tail (accumulates diffuse & specular hits into separate buffers!) ----
extern "C" __global__ void hash_nbsrf_eval_cv_bounce_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const int*   __restrict__ cv_pix_kind,  // bits [0..29] = dst_pix, bit 30 = is_spec, bit 31 = valid
    const int*   __restrict__ cv_count,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    int max_q, int blind_zero, int max_levels
) {
    __shared__ float s_diff[MLP_DIFF_PARAMS];
    __shared__ float s_spec[MLP_SPEC_PARAMS];
    const float* g_diff = params_ema + GRID_PARAMS;
    const float* g_spec = params_ema + HEAD_SPEC_BASE;
    for (int i = threadIdx.x; i < MLP_DIFF_PARAMS; i += blockDim.x) s_diff[i] = g_diff[i];
    for (int i = threadIdx.x; i < MLP_SPEC_PARAMS; i += blockDim.x) s_spec[i] = g_spec[i];
    __syncthreads();

    int n_act = min(*cv_count, max_q);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_act) return;
    if (q_geom_soa[15 * max_q + idx] < 0.5f) return;

    unsigned int pk = (unsigned int)cv_pix_kind[idx];
    if ((pk & 0x80000000U) == 0U) return;
    int dst = (int)(pk & 0x3FFFFFFFU);
    bool is_spec = ((pk & 0x40000000U) != 0U);

    float geom[15];
    for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * max_q + idx];
    float out_rgb[3];
    eval_dual_bounce_rgb_nb(geom, params_ema, world_box, s_diff, s_spec, blind_zero, max_levels, out_rgb);

    float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
    float4 cur = dst_buf[dst];
    dst_buf[dst] = make_float4(
        cur.x + q_thru_soa[0 * max_q + idx] * out_rgb[0],
        cur.y + q_thru_soa[1 * max_q + idx] * out_rgb[1],
        cur.z + q_thru_soa[2 * max_q + idx] * out_rgb[2],
        cur.w
    );
}

// ---- Kernel 4: Dual-Head Tail Bootstrap Evaluation (produces raw log-space or pre-softplus tail3) ----
extern "C" __global__ void hash_nbsrf_eval_tail_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    __shared__ float s_diff[MLP_DIFF_PARAMS];
    __shared__ float s_spec[MLP_SPEC_PARAMS];
    const float* g_diff = params_ema + GRID_PARAMS;
    const float* g_spec = params_ema + HEAD_SPEC_BASE;
    for (int i = threadIdx.x; i < MLP_DIFF_PARAMS; i += blockDim.x) s_diff[i] = g_diff[i];
    for (int i = threadIdx.x; i < MLP_SPEC_PARAMS; i += blockDim.x) s_spec[i] = g_spec[i];
    __syncthreads();

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* g = geom + row * QUERY_STRIDE;
    if (g[15] < 0.5f) return;

    float rough = g[12], sf = g[13];
    float w_spec = fminf(fmaxf((sf - 0.12f) / 0.45f, 0.0f), 1.0f)
                 * fminf(fmaxf((0.55f - rough) / 0.40f, 0.0f), 1.0f);

    float xd[IN_DIM], zd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    encode_nbsrf_diff(g, params_ema, world_box, xd, blind_zero, max_levels);
    eval_mlp_32x32x32_fp32(xd, s_diff, 4, zd);

    if (w_spec > 0.05f) {
        float xs[IN_DIM], zs[4];
        encode_nbsrf_spec(g, params_ema, world_box, xs, blind_zero, max_levels);
        eval_mlp_32x32x32_fp32(xs, s_spec, 4, zs);
        float wd = 1.0f - w_spec;
        tail_raw3[row * 3 + 0] = wd * zd[0] + w_spec * zs[0];
        tail_raw3[row * 3 + 1] = wd * zd[1] + w_spec * zs[1];
        tail_raw3[row * 3 + 2] = wd * zd[2] + w_spec * zs[2];
    } else {
        tail_raw3[row * 3 + 0] = zd[0];
        tail_raw3[row * 3 + 1] = zd[1];
        tail_raw3[row * 3 + 2] = zd[2];
    }
}

// ---- Kernel 5: Fused sm_86 FP16 WMMA Tensor-Core Online Trainer for a Selected Head (head_id: 0=Diff, 1=Spec+Unc) ----
// Launch with blockDim.x = 64 (2 warps per block = 64 rows per block).
// Uses exact alignas(16) tiles & deferred FP32 inv_n scaling to avoid FP16 backward gradient underflow!
extern "C" __global__ void hash_nbsrf_train_head_wmma_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ train_target,
    const int*   __restrict__ train_count,
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    float* __restrict__ grads,          // NBSRF_TOTAL_PARAMS FP32 gradient buffer
    float* __restrict__ loss_accum,     // 1 float
    int head_id,                        // 0 = Head 1 (Diffuse, OUT=3), 1 = Head 2 (Spec+Unc, OUT=4)
    int max_rows, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_wt[3 * 1024];
    __shared__ alignas(16) half  s_wnt[3 * 1024];
    __shared__ alignas(16) half  s_a0[2][32 * 32];
    __shared__ alignas(16) half  s_a1[2][32 * 32];
    __shared__ alignas(16) half  s_a2[2][32 * 32];
    __shared__ alignas(16) half  s_a3[2][32 * 32];
    __shared__ alignas(16) half  s_gbuf[2][32 * 32];
    __shared__ alignas(16) float s_tmp[2][16 * 32];
    __shared__ alignas(16) float s_b0[32], s_b1[32], s_b2[32], s_w3[128], s_b3[4];

    const int head_base = (head_id == 0) ? GRID_PARAMS : HEAD_SPEC_BASE;
    const int out_dim = 4;
    const int f16_off = (head_id == 0) ? 0 : 3072;
    const float* g_mlp = params + head_base;

    for (int i = threadIdx.x; i < 3072; i += blockDim.x) {
        s_wt[i] = mlp_f16_t[f16_off + i];
        s_wnt[i] = mlp_f16_nt[f16_off + i];
    }
    if (threadIdx.x < 32) {
        s_b0[threadIdx.x] = g_mlp[OFF_D_B0 + threadIdx.x];
        s_b1[threadIdx.x] = g_mlp[OFF_D_B1 + threadIdx.x];
        s_b2[threadIdx.x] = g_mlp[OFF_D_B2 + threadIdx.x];
    }
    for (int i = threadIdx.x; i < out_dim * 32; i += blockDim.x) {
        s_w3[i] = g_mlp[OFF_D_W3 + i];
    }
    int off_b3 = (head_id == 0) ? OFF_D_B3 : OFF_S_B3;
    if (threadIdx.x < out_dim) s_b3[threadIdx.x] = g_mlp[off_b3 + threadIdx.x];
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
    float row_w = 0.0f;
    float r_s = 0.0f;

    if (valid) {
        float sf = fminf(fmaxf(gp[13], 0.0f), 0.96f);
        r_s = fminf(fmaxf(gp[15] - 1.0f, 0.0f), 1.0f);
        float wd = 1.0f - sf;

        // Exact unbiased split-lobe targets with ZERO extra rays!
        //   E[(1 - r_s) * G_total] = L_ind,diff  (albedo factor = eff * (1 - sf))
        //   E[r_s       * G_total] = L_ind,spec  (albedo factor = eff * sf)
        if (head_id == 0) {
            float lobe_scale = fmaxf(wd, 0.04f);
            if (!blind_zero) {
                alb[0] = gp[9] * lobe_scale;
                alb[1] = gp[10] * lobe_scale;
                alb[2] = gp[11] * lobe_scale;
            }
            float w_tgt = 1.0f - r_s;
            tgt[0] = train_target[row * 3 + 0] * w_tgt;
            tgt[1] = train_target[row * 3 + 1] * w_tgt;
            tgt[2] = train_target[row * 3 + 2] * w_tgt;
            row_w = (wd > 0.05f) ? 1.0f : 0.0f;
        } else {
            float lobe_scale = fmaxf(sf, 0.04f);
            if (!blind_zero) {
                alb[0] = gp[9] * lobe_scale;
                alb[1] = gp[10] * lobe_scale;
                alb[2] = gp[11] * lobe_scale;
            }
            tgt[0] = train_target[row * 3 + 0] * r_s;
            tgt[1] = train_target[row * 3 + 1] * r_s;
            tgt[2] = train_target[row * 3 + 2] * r_s;
            // Supervise Head 2 strongly on glossy/reflective vertices (sf > 0.10)!
            row_w = (sf > 0.10f) ? 1.0f : 0.0f;
        }

        float xf[IN_DIM];
        if (head_id == 0) {
            encode_nbsrf_diff(gp, params, world_box, xf, blind_zero, max_levels);
        } else {
            encode_nbsrf_spec(gp, params, world_box, xf, blind_zero, max_levels);
        }
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) s_a0[warp_id][lane * 32 + k] = __float2half(xf[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < IN_DIM; ++k) s_a0[warp_id][lane * 32 + k] = __float2half(0.0f);
    }
    __syncwarp();

    // Forward L0 -> s_a1, L1 -> s_a2, L2 -> s_a3 on sm_86 Tensor Cores!
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int off = sub * (16 * 32);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb00, fb10, fb01, fb11;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;

        // L0
        wmma::load_matrix_sync(fa0, s_a0[warp_id] + off, 32);
        wmma::load_matrix_sync(fa1, s_a0[warp_id] + off + 16, 32);
        wmma::load_matrix_sync(fb00, s_wt + 0, 32);
        wmma::load_matrix_sync(fb10, s_wt + 16 * 32, 32);
        wmma::load_matrix_sync(fb01, s_wt + 16, 32);
        wmma::load_matrix_sync(fb11, s_wt + 16 * 32 + 16, 32);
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

        // L1
        wmma::load_matrix_sync(fa0, s_a1[warp_id] + off, 32);
        wmma::load_matrix_sync(fa1, s_a1[warp_id] + off + 16, 32);
        wmma::load_matrix_sync(fb00, s_wt + 1024, 32);
        wmma::load_matrix_sync(fb10, s_wt + 1024 + 16 * 32, 32);
        wmma::load_matrix_sync(fb01, s_wt + 1024 + 16, 32);
        wmma::load_matrix_sync(fb11, s_wt + 1024 + 16 * 32 + 16, 32);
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

        // L2
        wmma::load_matrix_sync(fa0, s_a2[warp_id] + off, 32);
        wmma::load_matrix_sync(fa1, s_a2[warp_id] + off + 16, 32);
        wmma::load_matrix_sync(fb00, s_wt + 2048, 32);
        wmma::load_matrix_sync(fb10, s_wt + 2048 + 16 * 32, 32);
        wmma::load_matrix_sync(fb01, s_wt + 2048 + 16, 32);
        wmma::load_matrix_sync(fb11, s_wt + 2048 + 16 * 32 + 16, 32);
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

    // L3 Forward + Relative-L2 Loss (+ Online Residual-Variance Uncertainty Loss on Head 2!)
    float dz3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);

    if (valid && row_w > 1e-4f) {
        float z3[4] = {s_b3[0], s_b3[1], s_b3[2], (out_dim == 4) ? s_b3[3] : 0.0f};
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float a = __half2float(s_a3[warp_id][lane * 32 + k]);
            z3[0] = fmaf(a, s_w3[0 * 32 + k], z3[0]);
            z3[1] = fmaf(a, s_w3[1 * 32 + k], z3[1]);
            z3[2] = fmaf(a, s_w3[2 * 32 + k], z3[2]);
            if (out_dim == 4) z3[3] = fmaf(a, s_w3[3 * 32 + k], z3[3]);
        }
        float abs_err_sum = 0.0f;
        float tgt_sum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            float sp = softplus_nb(z3[c]);
            float pred = sp * alb[c];
            float diff = pred - tgt[c];
            // Exact Müller (2021) Relative-L2 denominator: pred^2 + 0.01 (prevents 100x gradient blow-up on dark pixels!)
            float inv_d = 1.0f / (pred * pred + 0.01f);
            row_loss += row_w * diff * diff * inv_d * (1.0f / 3.0f);
            float g_c = (2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sigmoid_nb(z3[c]);
            dz3[c] = row_w * fminf(fmaxf(g_c, -16.0f), 16.0f);
            abs_err_sum += fabsf(diff);
            tgt_sum += tgt[c];
        }
        if ((head_id == 1 && r_s > 0.25f) || (head_id == 0 && r_s < 0.75f)) {
            // Supervise aleatoric uncertainty on BOTH Diffuse (r_s < 0.75) & Specular (r_s > 0.25) lobes!
            float sig_pred = softplus_nb(z3[3]);
            float u_tgt = fminf((abs_err_sum * 0.3333333f) / (tgt_sum * 0.3333333f + 0.08f), 3.0f);
            float du = fminf(fmaxf(sig_pred - u_tgt, -4.0f), 4.0f);
            row_loss += 0.5f * row_w * du * du;
            dz3[3] = row_w * du * sigmoid_nb(z3[3]);
        }
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            float g = dz3[0] * s_w3[0 * 32 + k] + dz3[1] * s_w3[1 * 32 + k] + dz3[2] * s_w3[2 * 32 + k];
            if (out_dim == 4) g += dz3[3] * s_w3[3 * 32 + k];
            float a = __half2float(s_a3[warp_id][lane * 32 + k]);
            g *= (a > 0.0f) ? 1.0f : 0.01f;
            s_gbuf[warp_id][lane * 32 + k] = __float2half(g);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 32; ++k) s_gbuf[warp_id][lane * 32 + k] = __float2half(0.0f);
    }
    __syncwarp();

    float* g_mlp_out = grads + head_base;

    // Warp-reduced loss + L3 weight/bias gradients (FP32 scaled by inv_n!)
    float w_loss = row_loss;
    for (int sh = 16; sh > 0; sh >>= 1) w_loss += __shfl_down_sync(0xFFFFFFFFU, w_loss, sh);
    if (lane == 0 && w_loss > 0.0f) atomicAdd(loss_accum, w_loss * inv_n);

    for (int c = 0; c < out_dim; ++c) {
        float sb = dz3[c];
        for (int sh = 16; sh > 0; sh >>= 1) sb += __shfl_down_sync(0xFFFFFFFFU, sb, sh);
        if (lane == 0 && sb != 0.0f) atomicAdd(&g_mlp_out[off_b3 + c], sb * inv_n);
    }
    for (int c = 0; c < out_dim; ++c) {
        float gw = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float dz_r = __shfl_sync(0xFFFFFFFFU, dz3[c], r);
            gw = fmaf(dz_r, __half2float(s_a3[warp_id][r * 32 + lane]), gw);
        }
        if (gw != 0.0f) atomicAdd(&g_mlp_out[OFF_D_W3 + c * 32 + lane], gw * inv_n);
    }

    // Backprop L2, L1, L0 via WMMA (dW = G^T * A_prev, dA_prev = G * W_NT)
    for (int layer = 2; layer >= 0; --layer) {
        half (*s_ap)[32 * 32] = (layer == 2) ? s_a2 : ((layer == 1) ? s_a1 : s_a0);
        int off_w = (layer == 2) ? OFF_D_W2 : ((layer == 1) ? OFF_D_W1 : OFF_D_W0);
        int off_b = (layer == 2) ? OFF_D_B2 : ((layer == 1) ? OFF_D_B1 : OFF_D_B0);
        int f_off = layer * 1024;

        // Bias grad
        float gb = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) gb += __half2float(s_gbuf[warp_id][r * 32 + lane]);
        if (gb != 0.0f) atomicAdd(&g_mlp_out[off_b + lane], gb * inv_n);

        // Weight grad dW[o, k] = sum_r G[r, o] * A[r, k] via WMMA col_major A x row_major B!
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> ga0, ga1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> ab0, ab1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw;
        #pragma unroll
        for (int bo = 0; bo < 2; ++bo) {
            #pragma unroll
            for (int bk = 0; bk < 2; ++bk) {
                wmma::fill_fragment(dw, 0.0f);
                wmma::load_matrix_sync(ga0, s_gbuf[warp_id] + bo * 16, 32);
                wmma::load_matrix_sync(ab0, s_ap[warp_id] + bk * 16, 32);
                wmma::mma_sync(dw, ga0, ab0, dw);
                wmma::load_matrix_sync(ga1, s_gbuf[warp_id] + 16 * 32 + bo * 16, 32);
                wmma::load_matrix_sync(ab1, s_ap[warp_id] + 16 * 32 + bk * 16, 32);
                wmma::mma_sync(dw, ga1, ab1, dw);
                wmma::store_matrix_sync(s_tmp[warp_id], dw, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int elem = i * 32 + lane;
                    int rr = elem >> 4;
                    int cc = elem & 15;
                    float v = s_tmp[warp_id][elem] * inv_n;
                    if (v != 0.0f) atomicAdd(&g_mlp_out[off_w + (bo * 16 + rr) * 32 + (bk * 16 + cc)], v);
                }
                __syncwarp();
            }
        }

        // Propagate dA_prev = G * W_NT into s_gbuf (with LeakyReLU' for layer > 0)
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int soff = sub * (16 * 32);
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb00, fb10, fb01, fb11;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1;

            wmma::load_matrix_sync(fa0, s_gbuf[warp_id] + soff, 32);
            wmma::load_matrix_sync(fa1, s_gbuf[warp_id] + soff + 16, 32);
            wmma::load_matrix_sync(fb00, s_wnt + f_off + 0, 32);
            wmma::load_matrix_sync(fb10, s_wnt + f_off + 16 * 32, 32);
            wmma::load_matrix_sync(fb01, s_wnt + f_off + 16, 32);
            wmma::load_matrix_sync(fb11, s_wnt + f_off + 16 * 32 + 16, 32);
            wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
            wmma::mma_sync(fc0, fa0, fb00, fc0); wmma::mma_sync(fc0, fa1, fb10, fc0);
            wmma::mma_sync(fc1, fa0, fb01, fc1); wmma::mma_sync(fc1, fa1, fb11, fc1);
            wmma::store_matrix_sync(s_tmp[warp_id], fc0, 32, wmma::mem_row_major);
            wmma::store_matrix_sync(s_tmp[warp_id] + 16, fc1, 32, wmma::mem_row_major);
            __syncwarp();

            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float gv = s_tmp[warp_id][r * 32 + lane];
                if (layer > 0) {
                    float ap = __half2float(s_ap[warp_id][soff + r * 32 + lane]);
                    gv *= (ap > 0.0f) ? 1.0f : 0.01f;
                }
                s_gbuf[warp_id][soff + r * 32 + lane] = __float2half(gv);
            }
            __syncwarp();
        }
    }

    // Scatter dX[0..10) into shared 5-level hash grid!
    if (valid && row_w > 1e-4f) {
        float gx[10];
        #pragma unroll
        for (int k = 0; k < 10; ++k) gx[k] = __half2float(s_gbuf[warp_id][lane * 32 + k]) * inv_n;
        hash_bwd_scatter_nb(gp, world_box, gx, grads, head_id, blind_zero, max_levels);
    }
}

// ---- Kernel 6: AdamW + EMA Parameter Update (all 334,247 params) ----
extern "C" __global__ void hash_nbsrf_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float ema_decay, int step_t
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NBSRF_TOTAL_PARAMS) return;

    float g = grads[i];
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -2.0f), 2.0f);

    float m = 0.9f * adam_m[i] + 0.1f * g;
    float v = 0.99f * adam_v[i] + 0.01f * g * g;
    adam_m[i] = m;
    adam_v[i] = v;

    float bc1 = 1.0f - powf(0.9f, (float)step_t);
    float bc2 = 1.0f - powf(0.99f, (float)step_t);
    float mh = m / fmaxf(bc1, 1e-6f);
    float vh = v / fmaxf(bc2, 1e-6f);

    bool is_grid = (i < GRID_PARAMS);
    float lr = is_grid ? lr_grid : lr_mlp;
    float wd = is_grid ? 2e-4f : 1e-4f;
    float p = params[i];
    p -= lr * (mh / (sqrtf(vh) + 1e-6f) + wd * p);
    if (is_grid) p = fminf(fmaxf(p, -4.0f), 4.0f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}
