// N-BSRF 6.0 (exp_028):
// Online Demodulated 48-Wide FP16 WMMA Neural Field + Zero-Extra-Ray 2nd-Order Spherical Harmonics
// Directional Control Variate (SH2-CV) + Live Vulkan HWRT Sample Harvesting & GPU Ring Replay
// + Balanced Prime Hash Grid + Stabilized Relative-L2 Loss (802,651 FP32 params, ~3.06 MB VRAM).
//
// Parameter Layout:
//   [0       .. 655,360) : SPATIAL_GRID (5 balanced levels: {16,32,64,96,160}, T=32768, F=4 -> 20 dims)
//   [655,360 .. 786,432) : SHAD_GRID    (4 levels: {32,64,128,256}, T=16384, F=2 -> 8 dims)
//   [786,432 .. 791,332) : Head 0 MLP_diff  (48->48->48->4: I_diff[3] + sigma_diff, demodulated mat.alb)
//   [791,332 .. 796,232) : Head 1 MLP_spec  (48->48->48->4: I_spec[3] + sigma_spec, demodulated mat.spec_alb)
//   [796,232 .. 801,132) : Head 2 MLP_shad  (48->48->48->4: V_sun, AO_contact, V_area, sigma_shad)
//   [801,132 .. 801,328) : Head 0 Guide Probe (W2_guide[4*48] + B2_guide[4]: g_dir[3], g_conf)
//   [801,328 .. 802,651) : Head 0 SH2 Residual Head (W2_sh[27*48] + B2_sh[27]: 9 SH2 coefs x 3 RGB)

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define V6_QUERY_STRIDE 16
#define V6_SPATIAL_HASH_SIZE 32768
#define V6_SPATIAL_HASH_MASK 32767
#define V6_SPATIAL_F 4
#define V6_SPATIAL_LVLS 5
#define V6_SPATIAL_LVL_PARAMS (V6_SPATIAL_HASH_SIZE * V6_SPATIAL_F)
#define V6_SPATIAL_GRID_BASE 0
#define V6_SPATIAL_GRID_PARAMS (V6_SPATIAL_LVLS * V6_SPATIAL_LVL_PARAMS) // 655360

#define V6_SHAD_HASH_SIZE 16384
#define V6_SHAD_HASH_MASK 16383
#define V6_SHAD_F 2
#define V6_SHAD_LVLS 4
#define V6_SHAD_LVL_PARAMS (V6_SHAD_HASH_SIZE * V6_SHAD_F)
#define V6_SHAD_GRID_BASE V6_SPATIAL_GRID_PARAMS            // 655360
#define V6_SHAD_GRID_PARAMS (V6_SHAD_LVLS * V6_SHAD_LVL_PARAMS) // 131072

#define V6_GRID_END (V6_SHAD_GRID_BASE + V6_SHAD_GRID_PARAMS) // 786432

#define V6_IN_DIM 48
#define V6_H_DIM 48
#define V6_OUT_DIM 4

#define V6_OFF_W0 0
#define V6_OFF_B0 2304
#define V6_OFF_W1 2352
#define V6_OFF_B1 4656
#define V6_OFF_W2 4704
#define V6_OFF_B2 4896
#define V6_MLP_PARAMS 4900

#define V6_HEAD_DIFF_BASE V6_GRID_END                           // 786432
#define V6_HEAD_SPEC_BASE (V6_HEAD_DIFF_BASE + V6_MLP_PARAMS)   // 791332
#define V6_HEAD_SHAD_BASE (V6_HEAD_SPEC_BASE + V6_MLP_PARAMS)   // 796232
#define V6_GUIDE_BASE     (V6_HEAD_SHAD_BASE + V6_MLP_PARAMS)   // 801132
#define V6_GUIDE_W2_OFF   0
#define V6_GUIDE_B2_OFF   192
#define V6_GUIDE_PARAMS   196
#define V6_SH_BASE        (V6_GUIDE_BASE + V6_GUIDE_PARAMS)     // 801328
#define V6_SH_COEFS       9
#define V6_SH_OUT_DIM     27                                    // 9 * 3 RGB
#define V6_SH_W2_OFF      0
#define V6_SH_B2_OFF      (V6_SH_OUT_DIM * V6_H_DIM)            // 1296
#define V6_SH_PARAMS      (V6_SH_B2_OFF + V6_SH_OUT_DIM)        // 1323
#define V6_TOTAL_PARAMS   (V6_SH_BASE + V6_SH_PARAMS)           // 802651
#define V6_SH_PACKED_U32  14                                    // 28 halfs (27 coefs + 1 pad)

#define V6_F16_PER_MAT 2304
#define V6_F16_PER_HEAD 4608
#define V6_F16_WEIGHTS (3 * V6_F16_PER_HEAD) // 13824

// Balanced resolutions for T=32768 (dramatically fewer hash collisions at fine levels than V5's 128/384)
__constant__ int V6_RES_5[5] = {16, 32, 64, 96, 160};
__constant__ int V6_SHAD_RES_4[4] = {32, 64, 128, 256};

__inline__ __device__ float softplus_v6(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float sigmoid_v6(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ float3 unpack_rgb8_v6(unsigned int p) {
    return make_float3(
        (float)(p & 0xFFU) * (1.0f / 255.0f),
        (float)((p >> 8) & 0xFFU) * (1.0f / 255.0f),
        (float)((p >> 16) & 0xFFU) * (1.0f / 255.0f)
    );
}

__inline__ __device__ float3 unpack_dir10_v6(unsigned int p) {
    float x = ((float)(p & 1023U) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
    float y = ((float)((p >> 10) & 1023U) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
    float z = ((float)((p >> 20) & 1023U) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
    float inv_l = rsqrtf(fmaxf(x * x + y * y + z * z, 1e-8f));
    return make_float3(x * inv_l, y * inv_l, z * inv_l);
}

__inline__ __device__ unsigned int pack_rgb8_v6(float3 c) {
    unsigned int r = (unsigned int)min(max((int)(fminf(fmaxf(c.x, 0.0f), 1.0f) * 255.0f + 0.5f), 0), 255);
    unsigned int g = (unsigned int)min(max((int)(fminf(fmaxf(c.y, 0.0f), 1.0f) * 255.0f + 0.5f), 0), 255);
    unsigned int b = (unsigned int)min(max((int)(fminf(fmaxf(c.z, 0.0f), 1.0f) * 255.0f + 0.5f), 0), 255);
    return 0xFF000000U | r | (g << 8) | (b << 16);
}

__inline__ __device__ unsigned int pack_dir10_v6(float3 v) {
    unsigned int ix = (unsigned int)min(max((int)((v.x * 0.5f + 0.5f) * 1023.0f + 0.5f), 0), 1023);
    unsigned int iy = (unsigned int)min(max((int)((v.y * 0.5f + 0.5f) * 1023.0f + 0.5f), 0), 1023);
    unsigned int iz = (unsigned int)min(max((int)((v.z * 0.5f + 0.5f) * 1023.0f + 0.5f), 0), 1023);
    return 0x40000000U | ix | (iy << 10) | (iz << 20);
}

// Pure prime-XOR spatial hash (Teschner et al. / Muller et al. 2022)
__inline__ __device__ unsigned int hash_slot_v6(int lvl, int res, int mask, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & mask);
    }
    unsigned int h = ((unsigned int)ix * 73856093U) ^ ((unsigned int)iy * 19349663U) ^ ((unsigned int)iz * 83492791U);
    return h & (unsigned int)mask;
}

// Exact degree-0/1/2 real spherical-harmonic polynomial basis (harmonic polynomials, Laplacian = 0)
__inline__ __device__ void sh2_basis_v6(float x, float y, float z, float* b) {
    b[0] = 1.0f;
    b[1] = x;
    b[2] = y;
    b[3] = z;
    b[4] = x * y;
    b[5] = y * z;
    b[6] = x * z;
    b[7] = x * x - y * y;
    b[8] = 3.0f * z * z - 1.0f;
}

// Exact analytical clamped-cosine hemispherical average weights:
//   (1/pi) * \int_{\Omega^+(n)} B_k(w) * (n . w) dw
// By Funk-Hecke: band 0 -> 1, band 1 -> 2/3, band 2 -> 1/4.
__inline__ __device__ void sh_clamped_cos_weights_v6(float nx, float ny, float nz, int sh_order, float* w) {
    w[0] = 1.0f;
    w[1] = (sh_order >= 1) ? (0.66666667f * nx) : 0.0f;
    w[2] = (sh_order >= 1) ? (0.66666667f * ny) : 0.0f;
    w[3] = (sh_order >= 1) ? (0.66666667f * nz) : 0.0f;
    if (sh_order >= 2) {
        w[4] = 0.25f * (nx * ny);
        w[5] = 0.25f * (ny * nz);
        w[6] = 0.25f * (nx * nz);
        w[7] = 0.25f * (nx * nx - ny * ny);
        w[8] = 0.25f * (3.0f * nz * nz - 1.0f);
    } else {
        for (int k = 4; k < 9; ++k) w[k] = 0.0f;
    }
}

__device__ void lookup_spatial_f4_v6(
    const float* __restrict__ params,
    int max_lvls,
    float nxb, float nyb, float nzb,
    float nrx, float nry, float nrz,
    float* out_f20
) {
    const float* grid_base = params + V6_SPATIAL_GRID_BASE;
    for (int lvl = 0; lvl < V6_SPATIAL_LVLS; ++lvl) {
        if (lvl >= max_lvls) {
            out_f20[lvl * 4 + 0] = 0.0f;
            out_f20[lvl * 4 + 1] = 0.0f;
            out_f20[lvl * 4 + 2] = 0.0f;
            out_f20[lvl * 4 + 3] = 0.0f;
            continue;
        }
        int res = V6_RES_5[lvl];
        float nb = (lvl <= 2) ? (0.34f / (float)res) : (0.14f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * nb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb, 0.0f), 0.99999f);

        const float4* tbl4 = (const float4*)(grid_base + lvl * V6_SPATIAL_LVL_PARAMS);
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    unsigned int slot = hash_slot_v6(lvl, res, V6_SPATIAL_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
                    float4 pv = __ldg(&tbl4[slot]);
                    acc.x = fmaf(w, pv.x, acc.x);
                    acc.y = fmaf(w, pv.y, acc.y);
                    acc.z = fmaf(w, pv.z, acc.z);
                    acc.w = fmaf(w, pv.w, acc.w);
                }
            }
        }
        out_f20[lvl * 4 + 0] = acc.x;
        out_f20[lvl * 4 + 1] = acc.y;
        out_f20[lvl * 4 + 2] = acc.z;
        out_f20[lvl * 4 + 3] = acc.w;
    }
}

__device__ void lookup_shad_f2_v6(
    const float* __restrict__ params,
    int max_lvls,
    float nxb, float nyb, float nzb,
    float nrx, float nry, float nrz,
    float sun_ox, float sun_oy, float sun_oz,
    float* out_f8
) {
    const float* grid_base = params + V6_SHAD_GRID_BASE;
    for (int lvl = 0; lvl < V6_SHAD_LVLS; ++lvl) {
        if (lvl >= max_lvls) {
            out_f8[lvl * 2 + 0] = 0.0f;
            out_f8[lvl * 2 + 1] = 0.0f;
            continue;
        }
        int res = V6_SHAD_RES_4[lvl];
        float nb = (lvl <= 1) ? (0.30f / (float)res) : (0.10f / (float)res);
        float sb = (lvl <= 2) ? (0.06f / (float)res) : 0.0f;
        float nx = fminf(fmaxf(nxb + nrx * nb + sun_ox * sb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb + sun_oy * sb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb + sun_oz * sb, 0.0f), 0.99999f);

        const float2* tbl2 = (const float2*)(grid_base + lvl * V6_SHAD_LVL_PARAMS);
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = max(0, min((int)floorf(ux), res - 2));
        int y0 = max(0, min((int)floorf(uy), res - 2));
        int z0 = max(0, min((int)floorf(uz), res - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        float2 acc = make_float2(0.0f, 0.0f);
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    unsigned int slot = hash_slot_v6(lvl, res, V6_SHAD_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&tbl2[slot]);
                    acc.x = fmaf(w, pv.x, acc.x);
                    acc.y = fmaf(w, pv.y, acc.y);
                }
            }
        }
        out_f8[lvl * 2 + 0] = acc.x;
        out_f8[lvl * 2 + 1] = acc.y;
    }
}

__inline__ __device__ void pack_diff_48_v6(
    const float* g20, const float* geom, float nxb, float nyb, float nzb, float* out_enc, int blind_zero
) {
    if (blind_zero) {
        for (int i = 0; i < 48; ++i) out_enc[i] = 0.0f;
        return;
    }
    for (int i = 0; i < 20; ++i) out_enc[i] = g20[i];
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float cx = nxb * 2.0f - 1.0f, cy = nyb * 2.0f - 1.0f, cz = nzb * 2.0f - 1.0f;
    out_enc[20] = nrx; out_enc[21] = nry; out_enc[22] = nrz;
    out_enc[23] = fmaxf(0.0f, nrx); out_enc[24] = fmaxf(0.0f, -nrx);
    out_enc[25] = fmaxf(0.0f, nry); out_enc[26] = fmaxf(0.0f, -nry);
    out_enc[27] = fmaxf(0.0f, nrz); out_enc[28] = fmaxf(0.0f, -nrz);
    out_enc[29] = cx;  out_enc[30] = cy;  out_enc[31] = cz;
    out_enc[32] = fmaxf(0.0f, cx); out_enc[33] = fmaxf(0.0f, -cx);
    out_enc[34] = fmaxf(0.0f, cy); out_enc[35] = fmaxf(0.0f, -cy);
    out_enc[36] = fmaxf(0.0f, cz); out_enc[37] = fmaxf(0.0f, -cz);
    out_enc[38] = geom[9]; out_enc[39] = geom[10]; out_enc[40] = geom[11];
    const float p1 = 3.14159265f;
    sincosf(p1 * cx, &out_enc[41], &out_enc[42]);
    sincosf(p1 * cy, &out_enc[43], &out_enc[44]);
    sincosf(p1 * cz, &out_enc[45], &out_enc[46]);
    out_enc[47] = 1.0f;
}

__inline__ __device__ void pack_spec_48_v6(
    const float* g20, const float* geom, float nxb, float nyb, float nzb, float* out_enc, int blind_zero
) {
    if (blind_zero) {
        for (int i = 0; i < 48; ++i) out_enc[i] = 0.0f;
        return;
    }
    for (int i = 0; i < 20; ++i) out_enc[i] = g20[i];
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float wox = geom[3], woy = geom[4], woz = geom[5];
    float ndwo = nrx * wox + nry * woy + nrz * woz;
    float rfx = 2.0f * ndwo * nrx - wox;
    float rfy = 2.0f * ndwo * nry - woy;
    float rfz = 2.0f * ndwo * nrz - woz;
    float rough = fminf(fmaxf(geom[12], 0.02f), 1.0f);
    float log_r = logf(rough) * 0.35f + 1.0f;
    float av = fminf(fmaxf(geom[14], 0.0f), 1.0f);
    float omc = 1.0f - av;
    float fres = omc * omc * omc * omc * omc;

    out_enc[20] = rfx; out_enc[21] = rfy; out_enc[22] = rfz;
    out_enc[23] = fmaxf(0.0f, rfx); out_enc[24] = fmaxf(0.0f, -rfx);
    out_enc[25] = fmaxf(0.0f, rfy); out_enc[26] = fmaxf(0.0f, -rfy);
    out_enc[27] = fmaxf(0.0f, rfz); out_enc[28] = fmaxf(0.0f, -rfz);
    const float p1 = 3.14159265f;
    sincosf(p1 * rfx, &out_enc[29], &out_enc[30]);
    sincosf(p1 * rfy, &out_enc[31], &out_enc[32]);
    sincosf(p1 * rfz, &out_enc[33], &out_enc[34]);
    out_enc[35] = nrx; out_enc[36] = nry; out_enc[37] = nrz;
    out_enc[38] = geom[9]; out_enc[39] = geom[10]; out_enc[40] = geom[11];
    out_enc[41] = log_r; out_enc[42] = rough * rough; out_enc[43] = geom[13];
    out_enc[44] = av; out_enc[45] = fres;
    out_enc[46] = nxb * 2.0f - 1.0f;
    out_enc[47] = 1.0f;
}

__inline__ __device__ void pack_shad_48_v6(
    const float* s8, const float* geom, const float* env, float nxb, float nyb, float nzb, float* out_enc, int blind_zero
) {
    if (blind_zero) {
        for (int i = 0; i < 48; ++i) out_enc[i] = 0.0f;
        return;
    }
    for (int i = 0; i < 8; ++i) out_enc[i] = s8[i];
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float sdx = env[0], sdy = env[1], sdz = env[2];
    float has_sun = ((env[4] + env[5] + env[6]) > 1e-4f) ? 1.0f : 0.0f;
    float cx = nxb * 2.0f - 1.0f, cy = nyb * 2.0f - 1.0f, cz = nzb * 2.0f - 1.0f;

    out_enc[8]  = nrx; out_enc[9]  = nry; out_enc[10] = nrz;
    out_enc[11] = fmaxf(0.0f, nrx); out_enc[12] = fmaxf(0.0f, -nrx);
    out_enc[13] = fmaxf(0.0f, nry); out_enc[14] = fmaxf(0.0f, -nry);
    out_enc[15] = fmaxf(0.0f, nrz); out_enc[16] = fmaxf(0.0f, -nrz);
    out_enc[17] = cx;  out_enc[18] = cy;  out_enc[19] = cz;
    out_enc[20] = fmaxf(0.0f, cx); out_enc[21] = fmaxf(0.0f, -cx);
    out_enc[22] = fmaxf(0.0f, cy); out_enc[23] = fmaxf(0.0f, -cy);
    out_enc[24] = fmaxf(0.0f, cz); out_enc[25] = fmaxf(0.0f, -cz);
    out_enc[26] = nrx * sdx + nry * sdy + nrz * sdz;
    out_enc[27] = sdx * has_sun; out_enc[28] = sdy * has_sun; out_enc[29] = sdz * has_sun;
    out_enc[30] = has_sun;
    const float p1 = 3.14159265f, p2 = 6.28318530f;
    sincosf(p1 * cx, &out_enc[31], &out_enc[32]);
    sincosf(p1 * cy, &out_enc[33], &out_enc[34]);
    sincosf(p1 * cz, &out_enc[35], &out_enc[36]);
    sincosf(p2 * cx, &out_enc[37], &out_enc[38]);
    sincosf(p2 * cy, &out_enc[39], &out_enc[40]);
    sincosf(p2 * cz, &out_enc[41], &out_enc[42]);
    sincosf(p1 * nrx, &out_enc[43], &out_enc[44]);
    sincosf(p1 * nry, &out_enc[45], &out_enc[46]);
    out_enc[47] = 1.0f;
}

__device__ void hash_bwd_scatter_v6(
    const float* geom, const float* world_box, const float* env, const float* grad_enc, float* grad_all,
    int head_id, int blind_zero, int max_levels
) {
    if (blind_zero) return;
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    if (head_id < 2) {
        int cap = min(max_levels, V6_SPATIAL_LVLS);
        for (int lvl = 0; lvl < cap; ++lvl) {
            int res = V6_RES_5[lvl];
            float nb = (lvl <= 2) ? (0.34f / (float)res) : (0.14f / (float)res);
            float nx = fminf(fmaxf(nxb + nrx * nb, 0.0f), 0.99999f);
            float ny = fminf(fmaxf(nyb + nry * nb, 0.0f), 0.99999f);
            float nz = fminf(fmaxf(nzb + nrz * nb, 0.0f), 0.99999f);

            float* g_tbl = grad_all + V6_SPATIAL_GRID_BASE + lvl * V6_SPATIAL_LVL_PARAMS;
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
                        unsigned int base = hash_slot_v6(lvl, res, V6_SPATIAL_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 4U;
                        atomicAdd(&g_tbl[base + 0], w * ge0);
                        atomicAdd(&g_tbl[base + 1], w * ge1);
                        atomicAdd(&g_tbl[base + 2], w * ge2);
                        atomicAdd(&g_tbl[base + 3], w * ge3);
                    }
                }
            }
        }
    } else {
        float has_sun = (env != nullptr && (env[4] + env[5] + env[6]) > 1e-4f) ? 1.0f : 0.0f;
        float sox = (has_sun > 0.5f) ? env[0] : 0.0f;
        float soy = (has_sun > 0.5f) ? env[1] : 0.0f;
        float soz = (has_sun > 0.5f) ? env[2] : 0.0f;
        int cap = min(max_levels, V6_SHAD_LVLS);
        for (int lvl = 0; lvl < cap; ++lvl) {
            int res = V6_SHAD_RES_4[lvl];
            float nb = (lvl <= 1) ? (0.30f / (float)res) : (0.10f / (float)res);
            float sb = (lvl <= 2) ? (0.06f / (float)res) : 0.0f;
            float nx = fminf(fmaxf(nxb + nrx * nb + sox * sb, 0.0f), 0.99999f);
            float ny = fminf(fmaxf(nyb + nry * nb + soy * sb, 0.0f), 0.99999f);
            float nz = fminf(fmaxf(nzb + nrz * nb + soz * sb, 0.0f), 0.99999f);

            float* g_tbl = grad_all + V6_SHAD_GRID_BASE + lvl * V6_SHAD_LVL_PARAMS;
            float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
            int x0 = max(0, min((int)floorf(ux), res - 2));
            int y0 = max(0, min((int)floorf(uy), res - 2));
            int z0 = max(0, min((int)floorf(uz), res - 2));
            float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
            float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
            float ge0 = grad_enc[lvl * 2 + 0], ge1 = grad_enc[lvl * 2 + 1];
            for (int dz = 0; dz < 2; ++dz) {
                for (int dy = 0; dy < 2; ++dy) {
                    float wyz = wy[dy] * wz[dz];
                    for (int dx = 0; dx < 2; ++dx) {
                        float w = wx[dx] * wyz;
                        unsigned int base = hash_slot_v6(lvl, res, V6_SHAD_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 2U;
                        atomicAdd(&g_tbl[base + 0], w * ge0);
                        atomicAdd(&g_tbl[base + 1], w * ge1);
                    }
                }
            }
        }
    }
}

__device__ void eval_mlp_48_wmma_warp_v6(
    half* s_a0, half* s_a1, half* s_a2,
    const half* s_wt, const float* s_b0, const float* s_b1,
    const float* s_w2, const float* s_b2, float* s_tmp,
    int lane, float* z_out
) {
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        int off = sub * (16 * 48);
        #pragma unroll
        for (int bo = 0; bo < 3; ++bo) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int bk = 0; bk < 3; ++bk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, s_a0 + off + bk * 16, 48);
                wmma::load_matrix_sync(fb, s_wt + bk * 16 * 48 + bo * 16, 48);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(s_tmp + bo * 16, fc, 48, wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v0 = s_tmp[r * 48 + lane] + s_b0[lane];
            s_a1[off + r * 48 + lane] = __float2half((v0 > 0.0f) ? v0 : (0.01f * v0));
            if (lane < 16) {
                float v1 = s_tmp[r * 48 + lane + 32] + s_b0[lane + 32];
                s_a1[off + r * 48 + lane + 32] = __float2half((v1 > 0.0f) ? v1 : (0.01f * v1));
            }
        }
        __syncwarp();

        #pragma unroll
        for (int bo = 0; bo < 3; ++bo) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            #pragma unroll
            for (int bk = 0; bk < 3; ++bk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, s_a1 + off + bk * 16, 48);
                wmma::load_matrix_sync(fb, s_wt + V6_F16_PER_MAT + bk * 16 * 48 + bo * 16, 48);
                wmma::mma_sync(fc, fa, fb, fc);
            }
            wmma::store_matrix_sync(s_tmp + bo * 16, fc, 48, wmma::mem_row_major);
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v0 = s_tmp[r * 48 + lane] + s_b1[lane];
            s_a2[off + r * 48 + lane] = __float2half((v0 > 0.0f) ? v0 : (0.01f * v0));
            if (lane < 16) {
                float v1 = s_tmp[r * 48 + lane + 32] + s_b1[lane + 32];
                s_a2[off + r * 48 + lane + 32] = __float2half((v1 > 0.0f) ? v1 : (0.01f * v1));
            }
        }
        __syncwarp();
    }

    const half* row_a = s_a2 + lane * 48;
    for (int c = 0; c < V6_OUT_DIM; ++c) {
        float acc = s_b2[c];
        const float* row_w = s_w2 + c * 48;
        #pragma unroll
        for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), row_w[k], acc);
        z_out[c] = acc;
    }
}

__inline__ __device__ void run_v6_head_wmma_256(
    half* s_wt, half* s_a, float* s_b0, float* s_b1,
    float* s_w2, float* s_b2, const float* gp, const half* ft,
    int tid, int wid, int lane, float* z_out,
    const float* guide_p = nullptr, float* s_gw2 = nullptr, float* s_gb2 = nullptr, float* zg_out = nullptr,
    const float* sh_p = nullptr, half* s_shw = nullptr, float* s_shb = nullptr, int sh_order = 0, float* sh_out = nullptr, bool active_sh = true
) {
    half* w_a = s_a + wid * (32 * 48);

    for (int i = tid; i < V6_F16_PER_HEAD; i += 256) s_wt[i] = ft[i];
    if (tid < 48) {
        s_b0[tid] = gp[V6_OFF_B0 + tid];
        s_b1[tid] = gp[V6_OFF_B1 + tid];
    }
    if (tid < 192) {
        s_w2[tid] = gp[V6_OFF_W2 + tid];
        if (guide_p != nullptr) s_gw2[tid] = guide_p[V6_GUIDE_W2_OFF + tid];
    }
    if (tid < 4) {
        s_b2[tid] = gp[V6_OFF_B2 + tid];
        if (guide_p != nullptr) s_gb2[tid] = guide_p[V6_GUIDE_B2_OFF + tid];
    }
    if (sh_p != nullptr && sh_order > 0) {
        int n_sh = (sh_order >= 2) ? 27 : 12;
        int n_w = n_sh * 48;
        for (int i = tid; i < n_w; i += 256) s_shw[i] = __float2half(sh_p[V6_SH_W2_OFF + i]);
        if (tid < n_sh) s_shb[tid] = sh_p[V6_SH_B2_OFF + tid];
    }
    __syncthreads();

    for (int layer = 0; layer < 2; ++layer) {
        const half* wt_mat = s_wt + layer * V6_F16_PER_MAT;
        const float* bv = (layer == 0) ? s_b0 : s_b1;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int off = sub * (16 * 48);
            wmma::fragment<wmma::accumulator, 16, 16, 16, half> fc[3];
            #pragma unroll
            for (int bo = 0; bo < 3; ++bo) wmma::fill_fragment(fc[bo], __float2half(0.0f));
            #pragma unroll
            for (int bk = 0; bk < 3; ++bk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, w_a + off + bk * 16, 48);
                #pragma unroll
                for (int bo = 0; bo < 3; ++bo) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fb, wt_mat + bk * 16 * 48 + bo * 16, 48);
                    wmma::mma_sync(fc[bo], fa, fb, fc[bo]);
                }
            }
            #pragma unroll
            for (int bo = 0; bo < 3; ++bo) {
                wmma::store_matrix_sync(w_a + off + bo * 16, fc[bo], 48, wmma::mem_row_major);
            }
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float v0 = __half2float(w_a[off + r * 48 + lane]) + bv[lane];
                w_a[off + r * 48 + lane] = __float2half((v0 > 0.0f) ? v0 : (0.01f * v0));
                if (lane < 16) {
                    float v1 = __half2float(w_a[off + r * 48 + lane + 32]) + bv[lane + 32];
                    w_a[off + r * 48 + lane + 32] = __float2half((v1 > 0.0f) ? v1 : (0.01f * v1));
                }
            }
            __syncwarp();
        }
    }

    const half* row_a = w_a + lane * 48;
    for (int c = 0; c < V6_OUT_DIM; ++c) {
        float acc = s_b2[c];
        const float* row_w = s_w2 + c * 48;
        #pragma unroll
        for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), row_w[k], acc);
        z_out[c] = acc;
    }
    if (guide_p != nullptr) {
        for (int c = 0; c < 4; ++c) {
            float acc = s_gb2[c];
            const float* row_w = s_gw2 + c * 48;
            #pragma unroll
            for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), row_w[k], acc);
            zg_out[c] = acc;
        }
    }
    if (sh_p != nullptr && sh_order > 0 && active_sh) {
        int n_sh = (sh_order >= 2) ? 27 : 12;
        for (int c = 0; c < n_sh; ++c) {
            float acc = s_shb[c];
            const half* row_w = s_shw + c * 48;
            #pragma unroll
            for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), __half2float(row_w[k]), acc);
            sh_out[c] = acc;
        }
    }
    __syncthreads();
}

__device__ void eval_mlp_48_fp32_v6(const float* x_in, const float* s_mlp, float* z_out) {
    float h0[48], h1[48];
    const float* W0 = s_mlp + V6_OFF_W0, *B0 = s_mlp + V6_OFF_B0;
    const float* W1 = s_mlp + V6_OFF_W1, *B1 = s_mlp + V6_OFF_B1;
    const float* W2 = s_mlp + V6_OFF_W2, *B2 = s_mlp + V6_OFF_B2;
    for (int o = 0; o < 48; ++o) {
        float acc = B0[o];
        for (int k = 0; k < 48; ++k) acc = fmaf(x_in[k], W0[k * 48 + o], acc);
        h0[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    for (int o = 0; o < 48; ++o) {
        float acc = B1[o];
        for (int k = 0; k < 48; ++k) acc = fmaf(h0[k], W1[k * 48 + o], acc);
        h1[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    for (int c = 0; c < V6_OUT_DIM; ++c) {
        float acc = B2[c];
        for (int k = 0; k < 48; ++k) acc = fmaf(h1[k], W2[c * 48 + k], acc);
        z_out[c] = acc;
    }
}

// ---- Kernel 0: Sync FP16 Tensor-Core weight buffers (Head 0, 1, 2) ----
extern "C" __global__ void hash_nbsrf_v6_sync_fp16_kernel(
    const float* __restrict__ params,
    half* __restrict__ mlp_f16_t,
    half* __restrict__ mlp_f16_nt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V6_F16_WEIGHTS) return;
    int head = idx / V6_F16_PER_HEAD;
    int rem = idx % V6_F16_PER_HEAD;
    int layer = rem / V6_F16_PER_MAT;
    int m = rem % V6_F16_PER_MAT;
    int row = m / 48;
    int col = m % 48;

    int head_base = (head == 0) ? V6_HEAD_DIFF_BASE : ((head == 1) ? V6_HEAD_SPEC_BASE : V6_HEAD_SHAD_BASE);
    int off_w = (layer == 0) ? V6_OFF_W0 : V6_OFF_W1;
    float w = params[head_base + off_w + row * 48 + col];
    half h = __float2half(w);
    mlp_f16_t[idx] = h;
    mlp_f16_nt[head * V6_F16_PER_HEAD + layer * V6_F16_PER_MAT + col * 48 + row] = h;
}

// ---- Kernel 1: Primary G-buffer eval (Head 0 + Guide + Exact-Quantized SH2 + Head 1 + Head 2) ----
extern "C" __global__ void hash_nbsrf_v6_eval_primary_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const half*   __restrict__ mlp_ema_f16_t,
    const float*  __restrict__ world_box,
    const float*  __restrict__ env,
    float4* __restrict__ diff_pred_unc,     // .xyz = analytical SH-integrated demodulated diff * da*wd; .w = sigma_diff
    float4* __restrict__ diff_base_out,     // .xyz = isotropic base I_diff (unmultiplied); .w = unused
    unsigned int* __restrict__ sh_out_h2,   // [W*H * 14] packed half2 (27 SH2 coefs + pad)
    float4* __restrict__ spec_pred_unc,
    float4* __restrict__ shad_pred_unc,
    float4* __restrict__ guide_pred,
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels, int use_shadow_head, int sh_order
) {
    __shared__ alignas(16) half s_wt[2 * 2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4], s_gw2[192], s_gb2[4];
    __shared__ half s_shw[27 * 48];
    __shared__ float s_shb[27];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int pix = blockIdx.x * 256 + tid;
    int total = W * H;
    bool valid = (pix < total);

    float4 pt = valid ? g_pos_t[pix] : make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    bool hit = valid && (pt.w >= 0.0f);

    float4 nr = hit ? g_norm_r[pix] : make_float4(0.0f, 1.0f, 0.0f, 1.0f);
    float4 da = hit ? g_diff_alb[pix] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sa = hit ? g_spec_alb[pix] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float rough = nr.w, sf = sa.w, wd = 1.0f - sf;

    float dx = cx - pt.x, dy = cy - pt.y, dz = cz - pt.z;
    float inv_l = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-12f));
    float wox = dx * inv_l, woy = dy * inv_l, woz = dz * inv_l;

    float geom[15];
    geom[0] = pt.x; geom[1] = pt.y; geom[2] = pt.z;
    geom[3] = wox;  geom[4] = woy;  geom[5] = woz;
    geom[6] = nr.x; geom[7] = nr.y; geom[8] = nr.z;
    geom[12] = rough; geom[13] = sf;
    geom[14] = fabsf(nr.x * wox + nr.y * woy + nr.z * woz);

    float nxb = fminf(fmaxf((pt.x - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((pt.y - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((pt.z - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    float g20[20];
    if (hit && !blind_zero) {
        lookup_spatial_f4_v6(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, g20);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;

    // ---- Head 0: Diffuse GI + Guide Probe + SH2 Directional Residual ----
    if (hit && wd > 0.02f) {
        geom[9] = da.x * wd; geom[10] = da.y * wd; geom[11] = da.z * wd;
        float xd[48];
        pack_diff_48_v6(g20, geom, nxb, nyb, nzb, xd, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zd[4], zg[4], zsh[27];
    run_v6_head_wmma_256(
        s_wt, s_a, s_b0, s_b1, s_w2, s_b2,
        params_ema + V6_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V6_F16_PER_HEAD,
        tid, wid, lane, zd,
        params_ema + V6_GUIDE_BASE, s_gw2, s_gb2, zg,
        params_ema + V6_SH_BASE, s_shw, s_shb, blind_zero ? 0 : sh_order, zsh, (hit && wd > 0.02f)
    );
    if (hit && wd > 0.02f) {
        float a0 = blind_zero ? 1.0f : (da.x * wd);
        float a1 = blind_zero ? 1.0f : (da.y * wd);
        float a2 = blind_zero ? 1.0f : (da.z * wd);
        float i0 = softplus_v6(zd[0]);
        float i1 = softplus_v6(zd[1]);
        float i2 = softplus_v6(zd[2]);
        float int0 = i0, int1 = i1, int2 = i2;

        if (sh_order > 0 && !blind_zero && sh_out_h2 != nullptr) {
            int n_k = (sh_order >= 2) ? 9 : 4;
            float wk[9];
            sh_clamped_cos_weights_v6(nr.x, nr.y, nr.z, sh_order, wk);
            half hq[28];
            for (int k = 0; k < 28; ++k) hq[k] = __float2half(0.0f);
            for (int k = 0; k < n_k; ++k) {
                float c0 = fminf(fmaxf(zsh[k * 3 + 0], -12.0f), 12.0f);
                float c1 = fminf(fmaxf(zsh[k * 3 + 1], -12.0f), 12.0f);
                float c2 = fminf(fmaxf(zsh[k * 3 + 2], -12.0f), 12.0f);
                half q0 = __float2half(c0);
                half q1 = __float2half(c1);
                half q2 = __float2half(c2);
                hq[k * 3 + 0] = q0;
                hq[k * 3 + 1] = q1;
                hq[k * 3 + 2] = q2;
                // Exact analytical integral computed from the IDENTICAL fp16-quantized coefficients!
                int0 += __half2float(q0) * wk[k];
                int1 += __half2float(q1) * wk[k];
                int2 += __half2float(q2) * wk[k];
            }
            unsigned int* dst_sh = sh_out_h2 + (size_t)pix * V6_SH_PACKED_U32;
            int n_u32 = (sh_order >= 2) ? V6_SH_PACKED_U32 : 6;
            for (int j = 0; j < n_u32; ++j) {
                half2 p = make_half2(hq[j * 2 + 0], hq[j * 2 + 1]);
                dst_sh[j] = *reinterpret_cast<const unsigned int*>(&p);
            }
        }
        diff_pred_unc[pix] = make_float4(int0 * a0, int1 * a1, int2 * a2, softplus_v6(zd[3]));
        if (diff_base_out != nullptr) diff_base_out[pix] = make_float4(i0, i1, i2, 0.0f);

        float gx = blind_zero ? nr.x : tanhf(zg[0]);
        float gy = blind_zero ? nr.y : tanhf(zg[1]);
        float gz = blind_zero ? nr.z : tanhf(zg[2]);
        float gconf = blind_zero ? 0.0f : sigmoid_v6(zg[3]);
        guide_pred[pix] = make_float4(gx, gy, gz, gconf);
    } else if (valid) {
        diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (diff_base_out != nullptr) diff_base_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        guide_pred[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // ---- Head 1: Specular Reflections (demodulated mat.spec_alb, reusing g20) ----
    if (hit && sf > 0.04f) {
        geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
        float xs[48];
        pack_spec_48_v6(g20, geom, nxb, nyb, nzb, xs, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zs[4];
    run_v6_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V6_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V6_F16_PER_HEAD, tid, wid, lane, zs);
    if (hit && sf > 0.04f) {
        float s0 = blind_zero ? 1.0f : (sa.x * sf);
        float s1 = blind_zero ? 1.0f : (sa.y * sf);
        float s2 = blind_zero ? 1.0f : (sa.z * sf);
        spec_pred_unc[pix] = make_float4(softplus_v6(zs[0]) * s0, softplus_v6(zs[1]) * s1, softplus_v6(zs[2]) * s2, softplus_v6(zs[3]));
    } else if (valid) {
        spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // ---- Head 2: Sun-Gated Neural Sun Visibility + Contact AO ----
    bool has_sun = ((env[4] + env[5] + env[6]) > 1e-4f);
    if (!has_sun || use_shadow_head == 0) {
        if (valid) shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        return;
    }

    if (hit) {
        float s8[8];
        if (!blind_zero) {
            lookup_shad_f2_v6(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, env[0], env[1], env[2], s8);
        }
        float xv[48];
        pack_shad_48_v6(s8, geom, env, nxb, nyb, nzb, xv, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xv[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zv[4];
    run_v6_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V6_HEAD_SHAD_BASE, mlp_ema_f16_t + 2 * V6_F16_PER_HEAD, tid, wid, lane, zv);
    if (hit) {
        shad_pred_unc[pix] = make_float4(sigmoid_v6(zv[0]), sigmoid_v6(zv[1]), sigmoid_v6(zv[2]), softplus_v6(zv[3]));
    } else if (valid) {
        shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    }
}

// ---- Kernel 2: Bounce-Tail Bootstrap Evaluation ----
extern "C" __global__ void hash_nbsrf_v6_eval_tail_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ tail_aux,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float* gp = geom + idx * V6_QUERY_STRIDE;
    if (gp[15] < 0.5f) {
        tail_raw3[idx * 3 + 0] = 0.0f;
        tail_raw3[idx * 3 + 1] = 0.0f;
        tail_raw3[idx * 3 + 2] = 0.0f;
        return;
    }

    float nxb = fminf(fmaxf((gp[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((gp[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((gp[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);
    float g20[20];
    if (!blind_zero) lookup_spatial_f4_v6(params_ema, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], g20);

    float sf = fminf(fmaxf(gp[13], 0.0f), 0.96f);
    float wd = 1.0f - sf;
    float3 da = (tail_aux != nullptr && !blind_zero) ? unpack_rgb8_v6(__float_as_uint(tail_aux[idx * 2 + 0])) : make_float3(gp[9], gp[10], gp[11]);
    float3 sa = (tail_aux != nullptr && !blind_zero) ? unpack_rgb8_v6(__float_as_uint(tail_aux[idx * 2 + 1])) : make_float3(gp[9], gp[10], gp[11]);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (wd > 0.02f) {
        float gtmp[15];
        for (int k = 0; k < 15; ++k) gtmp[k] = gp[k];
        gtmp[9] = da.x * wd; gtmp[10] = da.y * wd; gtmp[11] = da.z * wd;
        float xd[48], zd[4];
        pack_diff_48_v6(g20, gtmp, nxb, nyb, nzb, xd, blind_zero);
        eval_mlp_48_fp32_v6(xd, params_ema + V6_HEAD_DIFF_BASE, zd);
        float a0 = blind_zero ? 1.0f : (da.x * wd), a1 = blind_zero ? 1.0f : (da.y * wd), a2 = blind_zero ? 1.0f : (da.z * wd);
        r0 += softplus_v6(zd[0]) * a0;
        r1 += softplus_v6(zd[1]) * a1;
        r2 += softplus_v6(zd[2]) * a2;
    }
    if (sf > 0.06f) {
        float gtmp[15];
        for (int k = 0; k < 15; ++k) gtmp[k] = gp[k];
        gtmp[9] = sa.x * sf; gtmp[10] = sa.y * sf; gtmp[11] = sa.z * sf;
        float xs[48], zs[4];
        pack_spec_48_v6(g20, gtmp, nxb, nyb, nzb, xs, blind_zero);
        eval_mlp_48_fp32_v6(xs, params_ema + V6_HEAD_SPEC_BASE, zs);
        float s0 = blind_zero ? 1.0f : (sa.x * sf), s1 = blind_zero ? 1.0f : (sa.y * sf), s2 = blind_zero ? 1.0f : (sa.z * sf);
        r0 += softplus_v6(zs[0]) * s0;
        r1 += softplus_v6(zs[1]) * s1;
        r2 += softplus_v6(zs[2]) * s2;
    }
    auto inv_sp = [](float y) -> float {
        float c = fmaxf(y, 1e-4f);
        return (c > 16.0f) ? c : logf(fmaxf(expm1f(c), 1e-5f));
    };
    tail_raw3[idx * 3 + 0] = inv_sp(r0);
    tail_raw3[idx * 3 + 1] = inv_sp(r1);
    tail_raw3[idx * 3 + 2] = inv_sp(r2);
}

// ---- Kernel 2B: Bounce-Tail Bellman Backup (writes into train_buf OR replay ring buffer) ----
extern "C" __global__ void hash_nbsrf_v6_backup_targets_kernel(
    const float* __restrict__ step_geom,
    const float* __restrict__ step_direct_w,
    const float* __restrict__ step_aux,
    const float* __restrict__ tail_geom,
    const float* __restrict__ tail_raw3,
    float* __restrict__ train_geom,
    float* __restrict__ train_target,
    float* __restrict__ train_aux,
    int*   __restrict__ train_count,
    int M_rays, int max_rows, int use_tail_bootstrap
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    float G[3] = {0.0f, 0.0f, 0.0f};
    const float* tg = tail_geom + r * V6_QUERY_STRIDE;
    if (use_tail_bootstrap && tg[15] > 0.5f) {
        const float* rz = tail_raw3 + r * 3;
        G[0] = softplus_v6(rz[0]);
        G[1] = softplus_v6(rz[1]);
        G[2] = softplus_v6(rz[2]);
    }

    for (int k = 2; k >= 0; --k) {
        int sidx = r * 3 + k;
        const float* g = step_geom + sidx * V6_QUERY_STRIDE;
        if (g[15] < 0.5f) continue;

        const float* dw = step_direct_w + sidx * 6;
        G[0] = dw[0] + dw[3] * G[0];
        G[1] = dw[1] + dw[4] * G[1];
        G[2] = dw[2] + dw[5] * G[2];

        int row = atomicAdd(train_count, 1);
        if (row < max_rows) {
            float* dst_g = train_geom + row * V6_QUERY_STRIDE;
            for (int j = 0; j < V6_QUERY_STRIDE; ++j) dst_g[j] = g[j];
            train_target[row * 3 + 0] = fminf(fmaxf(G[0], 0.0f), 80.0f);
            train_target[row * 3 + 1] = fminf(fmaxf(G[1], 0.0f), 80.0f);
            train_target[row * 3 + 2] = fminf(fmaxf(G[2], 0.0f), 80.0f);
            for (int j = 0; j < 3; ++j) train_aux[row * 4 + j] = step_aux[sidx * 4 + j];
            train_aux[row * 4 + 3] = 0.0f; // 0.0 = SW anchored multi-bounce row
        }
    }
}

// ---- Kernel 2C: Finalize Live HWRT Diffuse Harvest (add bounce-2 NRC_EMA tail & push into ring buffer!) ----
extern "C" __global__ void hash_nbsrf_v6_finalize_harvest_kernel(
    const float* __restrict__ hv_prim_geom,  // [N * 16] primary hit geometry
    const float* __restrict__ hv_hit_geom,   // [N * 16] secondary hit geometry (slot 15 > 0.5 if non-emissive hit)
    const float* __restrict__ hv_hit_aux,    // [N * 2]  secondary da_rgb8, sa_rgb8
    const float* __restrict__ hv_l1_wf,      // [N * 4]  l_bounce1_rgb (demodulated incoming Li along wi_d), wf_g
    const float* __restrict__ hv_prim_aux,   // [N * 4]  da_rgb8, sa_rgb8, wi_dir10, 0
    const int*   __restrict__ hv_count,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float* __restrict__ replay_geom,
    float* __restrict__ replay_tgt,
    float* __restrict__ replay_aux,
    int*   __restrict__ replay_cursor,
    int max_hv, int replay_cap, int blind_zero, int max_levels, int use_tail_bootstrap
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*hv_count, max_hv);
    if (idx >= n_act) return;

    const float* pg = hv_prim_geom + idx * V6_QUERY_STRIDE;
    if (pg[15] < 0.5f) return;

    float r0 = hv_l1_wf[idx * 4 + 0];
    float r1 = hv_l1_wf[idx * 4 + 1];
    float r2 = hv_l1_wf[idx * 4 + 2];
    float wf_g = hv_l1_wf[idx * 4 + 3];

    // Add bounce-2+ NRC_EMA radiance at secondary hit (if hit non-emissive surface)
    const float* hg = hv_hit_geom + idx * V6_QUERY_STRIDE;
    if (use_tail_bootstrap && hg[15] > 0.5f && !blind_zero) {
        float nxb = fminf(fmaxf((hg[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        float nyb = fminf(fmaxf((hg[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        float nzb = fminf(fmaxf((hg[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);
        float g20[20];
        lookup_spatial_f4_v6(params_ema, max_levels, nxb, nyb, nzb, hg[6], hg[7], hg[8], g20);

        float sf1 = fminf(fmaxf(hg[13], 0.0f), 0.96f);
        float wd1 = 1.0f - sf1;
        float3 da1 = unpack_rgb8_v6(__float_as_uint(hv_hit_aux[idx * 2 + 0]));
        float3 sa1 = unpack_rgb8_v6(__float_as_uint(hv_hit_aux[idx * 2 + 1]));
        float b2_0 = 0.0f, b2_1 = 0.0f, b2_2 = 0.0f;
        if (wd1 > 0.02f) {
            float gtmp[15];
            for (int k = 0; k < 15; ++k) gtmp[k] = hg[k];
            gtmp[9] = da1.x * wd1; gtmp[10] = da1.y * wd1; gtmp[11] = da1.z * wd1;
            float xd[48], zd[4];
            pack_diff_48_v6(g20, gtmp, nxb, nyb, nzb, xd, 0);
            eval_mlp_48_fp32_v6(xd, params_ema + V6_HEAD_DIFF_BASE, zd);
            b2_0 += softplus_v6(zd[0]) * (da1.x * wd1);
            b2_1 += softplus_v6(zd[1]) * (da1.y * wd1);
            b2_2 += softplus_v6(zd[2]) * (da1.z * wd1);
        }
        if (sf1 > 0.06f) {
            float gtmp[15];
            for (int k = 0; k < 15; ++k) gtmp[k] = hg[k];
            gtmp[9] = sa1.x * sf1; gtmp[10] = sa1.y * sf1; gtmp[11] = sa1.z * sf1;
            float xs[48], zs[4];
            pack_spec_48_v6(g20, gtmp, nxb, nyb, nzb, xs, 0);
            eval_mlp_48_fp32_v6(xs, params_ema + V6_HEAD_SPEC_BASE, zs);
            b2_0 += softplus_v6(zs[0]) * (sa1.x * sf1);
            b2_1 += softplus_v6(zs[1]) * (sa1.y * sf1);
            b2_2 += softplus_v6(zs[2]) * (sa1.z * sf1);
        }
        // hg[9..11] carries seg_t (t_b1) replicated in xyz for harvested hits
        float t_b1 = hg[9];
        r0 += t_b1 * b2_0;
        r1 += t_b1 * b2_1;
        r2 += t_b1 * b2_2;
    }

    int slot = (int)((unsigned int)atomicAdd(replay_cursor, 1) % (unsigned int)replay_cap);
    float* dg = replay_geom + slot * V6_QUERY_STRIDE;
    for (int j = 0; j < V6_QUERY_STRIDE; ++j) dg[j] = pg[j];
    replay_tgt[slot * 3 + 0] = fminf(fmaxf(r0, 0.0f), 80.0f);
    replay_tgt[slot * 3 + 1] = fminf(fmaxf(r1, 0.0f), 80.0f);
    replay_tgt[slot * 3 + 2] = fminf(fmaxf(r2, 0.0f), 80.0f);
    replay_aux[slot * 4 + 0] = hv_prim_aux[idx * 4 + 0];
    replay_aux[slot * 4 + 1] = hv_prim_aux[idx * 4 + 1];
    replay_aux[slot * 4 + 2] = hv_prim_aux[idx * 4 + 2];
    replay_aux[slot * 4 + 3] = fminf(fmaxf(wf_g, 0.05f), 4.0f); // > 0 => HWRT harvested diffuse row with raw Li
}

// ---- Kernel 2D: Copy anchored SW rows into ring buffer ----
extern "C" __global__ void hash_nbsrf_v6_push_replay_kernel(
    const float* __restrict__ src_geom,
    const float* __restrict__ src_tgt,
    const float* __restrict__ src_aux,
    const int*   __restrict__ src_count,
    float* __restrict__ replay_geom,
    float* __restrict__ replay_tgt,
    float* __restrict__ replay_aux,
    int*   __restrict__ replay_cursor,
    int max_src, int replay_cap
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_act = min(*src_count, max_src);
    if (idx >= n_act) return;

    int slot = (int)((unsigned int)atomicAdd(replay_cursor, 1) % (unsigned int)replay_cap);
    const float* sg = src_geom + idx * V6_QUERY_STRIDE;
    float* dg = replay_geom + slot * V6_QUERY_STRIDE;
    for (int j = 0; j < V6_QUERY_STRIDE; ++j) dg[j] = sg[j];
    replay_tgt[slot * 3 + 0] = src_tgt[idx * 3 + 0];
    replay_tgt[slot * 3 + 1] = src_tgt[idx * 3 + 1];
    replay_tgt[slot * 3 + 2] = src_tgt[idx * 3 + 2];
    for (int j = 0; j < 4; ++j) replay_aux[slot * 4 + j] = src_aux[idx * 4 + j];
}

// ---- Kernel 2E: Gather mini-batch from ring replay buffer (fast coalesced copy) ----
extern "C" __global__ void hash_nbsrf_v6_sample_replay_kernel(
    const float* __restrict__ replay_geom,
    const float* __restrict__ replay_tgt,
    const float* __restrict__ replay_aux,
    const int*   __restrict__ replay_valid,
    float* __restrict__ batch_geom,
    float* __restrict__ batch_tgt,
    float* __restrict__ batch_aux,
    int*   __restrict__ batch_count,
    int batch_size, int replay_cap, unsigned long long seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_val = min(*replay_valid, replay_cap);
    if (idx == 0) *batch_count = (n_val > 0) ? min(batch_size, n_val) : 0;
    if (idx >= batch_size || n_val <= 0) return;

    unsigned long long z = (seed ^ ((unsigned long long)idx * 0x9E3779B97F4A7C15ULL)) + 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    int src = (int)(z % (unsigned long long)n_val);

    const float* sg = replay_geom + src * V6_QUERY_STRIDE;
    float* dg = batch_geom + idx * V6_QUERY_STRIDE;
    for (int j = 0; j < V6_QUERY_STRIDE; ++j) dg[j] = sg[j];
    batch_tgt[idx * 3 + 0] = replay_tgt[src * 3 + 0];
    batch_tgt[idx * 3 + 1] = replay_tgt[src * 3 + 1];
    batch_tgt[idx * 3 + 2] = replay_tgt[src * 3 + 2];
    for (int j = 0; j < 4; ++j) batch_aux[idx * 4 + j] = replay_aux[src * 4 + j];
}

// ---- Kernel 3: Tensor-Core WMMA CV Bounce Evaluation (Demodulated da/sa) ----
extern "C" __global__ void hash_nbsrf_v6_eval_cv_bounce_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const int*   __restrict__ cv_pix_kind,
    const int*   __restrict__ cv_count,
    const float* __restrict__ params_ema,
    const half*  __restrict__ mlp_ema_f16_t,
    const float* __restrict__ world_box,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    int max_q, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half s_wt[2 * 2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int idx = blockIdx.x * 256 + tid;
    int n_act = min(*cv_count, max_q);

    bool valid = (idx < n_act);
    unsigned int pk = valid ? (unsigned int)cv_pix_kind[idx] : 0U;
    if (valid && (q_geom_soa[15 * max_q + idx] < 0.5f || (pk & 0x80000000U) == 0U)) valid = false;

    float geom[15];
    float g20[20];
    float nxb = 0.0f, nyb = 0.0f, nzb = 0.0f;
    float sf = 0.0f, wd = 0.0f;
    float3 da = make_float3(1.0f, 1.0f, 1.0f), sa = make_float3(1.0f, 1.0f, 1.0f);
    if (valid) {
        for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * max_q + idx];
        sf = fminf(fmaxf(geom[13], 0.0f), 0.96f);
        wd = 1.0f - sf;
        nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);
        if (!blind_zero) {
            lookup_spatial_f4_v6(params_ema, max_levels, nxb, nyb, nzb, geom[6], geom[7], geom[8], g20);
        }
        unsigned int da_pk = __float_as_uint(q_thru_soa[3 * max_q + idx]);
        unsigned int sa_pk = __float_as_uint(q_thru_soa[4 * max_q + idx]);
        da = (da_pk != 0U) ? unpack_rgb8_v6(da_pk) : make_float3(geom[9], geom[10], geom[11]);
        sa = (sa_pk != 0U) ? unpack_rgb8_v6(sa_pk) : make_float3(geom[9], geom[10], geom[11]);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;

    if (valid && wd > 0.02f) {
        float gd[15];
        for (int k = 0; k < 15; ++k) gd[k] = geom[k];
        gd[9] = da.x * wd; gd[10] = da.y * wd; gd[11] = da.z * wd;
        float xd[48];
        pack_diff_48_v6(g20, gd, nxb, nyb, nzb, xd, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zd[4];
    run_v6_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V6_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V6_F16_PER_HEAD, tid, wid, lane, zd);
    if (valid && wd > 0.02f) {
        float a0 = blind_zero ? wd : (da.x * wd), a1 = blind_zero ? wd : (da.y * wd), a2 = blind_zero ? wd : (da.z * wd);
        r0 += softplus_v6(zd[0]) * a0;
        r1 += softplus_v6(zd[1]) * a1;
        r2 += softplus_v6(zd[2]) * a2;
    }

    if (valid && sf > 0.06f) {
        float gs[15];
        for (int k = 0; k < 15; ++k) gs[k] = geom[k];
        gs[9] = sa.x * sf; gs[10] = sa.y * sf; gs[11] = sa.z * sf;
        float xs[48];
        pack_spec_48_v6(g20, gs, nxb, nyb, nzb, xs, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zs[4];
    run_v6_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V6_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V6_F16_PER_HEAD, tid, wid, lane, zs);
    if (valid && sf > 0.06f) {
        float s0 = blind_zero ? sf : (sa.x * sf), s1 = blind_zero ? sf : (sa.y * sf), s2 = blind_zero ? sf : (sa.z * sf);
        r0 += softplus_v6(zs[0]) * s0;
        r1 += softplus_v6(zs[1]) * s1;
        r2 += softplus_v6(zs[2]) * s2;
    }

    if (valid) {
        int dst = (int)(pk & 0x07FFFFFFU);
        bool is_spec = ((pk & 0x40000000U) != 0U);
        float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
        float4 cur = dst_buf[dst];
        dst_buf[dst] = make_float4(
            cur.x + q_thru_soa[0 * max_q + idx] * r0,
            cur.y + q_thru_soa[1 * max_q + idx] * r1,
            cur.z + q_thru_soa[2 * max_q + idx] * r2,
            cur.w
        );
    }
}

// ---- Kernel 4: Fused sm_86 FP16 WMMA Online Trainer (Stabilized Rel-L2 + Guide + Convex SH2 Head) ----
extern "C" __global__ void hash_nbsrf_v6_train_head_wmma_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ train_target,
    const float* __restrict__ train_aux, // [max_rows * 4]: da_rgb8, sa_rgb8, wi_dir10, hv_wf_g (0 => SW anchored, >0 => HWRT raw Li)
    const int*   __restrict__ train_count,
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    const float* __restrict__ env,
    float* __restrict__ grads,
    float* __restrict__ loss_accum,
    int head_id, // 0=Diff(+Guide+SH2), 1=Spec, 2=Shadow+AO
    int max_rows, int blind_zero, int max_levels, int sh_order, float loss_eps
) {
    __shared__ alignas(16) half  s_wt[2 * 2304];
    __shared__ alignas(16) half  s_a0[32 * 48];
    __shared__ alignas(16) half  s_a1[32 * 48];
    __shared__ alignas(16) half  s_a2[32 * 48];
    __shared__ alignas(16) half  s_gbuf[32 * 48];
    __shared__ alignas(16) float s_tmp[16 * 48];
    __shared__ alignas(16) float s_b0[48], s_b1[48], s_w2[192], s_b2[4];
    __shared__ float s_gw2[192], s_gb2[4];
    __shared__ float s_shw[27 * 48], s_shb[27];

    const int head_base = (head_id == 0) ? V6_HEAD_DIFF_BASE : ((head_id == 1) ? V6_HEAD_SPEC_BASE : V6_HEAD_SHAD_BASE);
    const int f16_off = head_id * V6_F16_PER_HEAD;
    const float* g_mlp = params + head_base;
    int lane = threadIdx.x & 31;

    for (int i = lane; i < V6_F16_PER_HEAD; i += 32) s_wt[i] = mlp_f16_t[f16_off + i];
    s_b0[lane] = g_mlp[V6_OFF_B0 + lane];
    s_b1[lane] = g_mlp[V6_OFF_B1 + lane];
    if (lane < 16) {
        s_b0[lane + 32] = g_mlp[V6_OFF_B0 + lane + 32];
        s_b1[lane + 32] = g_mlp[V6_OFF_B1 + lane + 32];
    }
    for (int i = lane; i < 192; i += 32) s_w2[i] = g_mlp[V6_OFF_W2 + i];
    if (lane < 4) s_b2[lane] = g_mlp[V6_OFF_B2 + lane];
    if (head_id == 0) {
        const float* gp_gd = params + V6_GUIDE_BASE;
        for (int i = lane; i < 192; i += 32) s_gw2[i] = gp_gd[V6_GUIDE_W2_OFF + i];
        if (lane < 4) s_gb2[lane] = gp_gd[V6_GUIDE_B2_OFF + lane];
        if (sh_order > 0) {
            const float* gp_sh = params + V6_SH_BASE;
            int n_sh = (sh_order >= 2) ? 27 : 12;
            int n_w = n_sh * 48;
            for (int i = lane; i < n_w; i += 32) s_shw[i] = gp_sh[V6_SH_W2_OFF + i];
            if (lane < n_sh) s_shb[lane] = gp_sh[V6_SH_B2_OFF + lane];
        }
    }
    __syncwarp();

    int n_valid = min(*train_count, max_rows);
    if (n_valid <= 0) return;

    int row = blockIdx.x * 32 + lane;
    bool valid = (row < n_valid);
    if (__all_sync(0xFFFFFFFFU, !valid)) return;

    const float* gp = valid ? (train_geom + row * V6_QUERY_STRIDE) : nullptr;
    float alb[3] = {1.0f, 1.0f, 1.0f};
    float tgt[3] = {0.0f, 0.0f, 0.0f};
    float li_demod[3] = {0.0f, 0.0f, 0.0f};
    float row_w = 0.0f;
    float r_s = 0.0f;
    float hv_wf = 0.0f;
    float3 wi_gt = make_float3(0.0f, 1.0f, 0.0f);
    bool has_wi = false;

    if (valid && gp[15] >= 0.5f) {
        float sf = fminf(fmaxf(gp[13], 0.0f), 0.96f);
        r_s = fminf(fmaxf(gp[15] - 1.0f, 0.0f), 1.0f);
        float wd = 1.0f - sf;

        float nxb = fminf(fmaxf((gp[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        float nyb = fminf(fmaxf((gp[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        float nzb = fminf(fmaxf((gp[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

        float xf[48];
        if (head_id < 2) {
            float g20[20];
            if (!blind_zero) lookup_spatial_f4_v6(params, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], g20);
            float3 da = (train_aux != nullptr) ? unpack_rgb8_v6(__float_as_uint(train_aux[row * 4 + 0])) : make_float3(gp[9], gp[10], gp[11]);
            float3 sa = (train_aux != nullptr) ? unpack_rgb8_v6(__float_as_uint(train_aux[row * 4 + 1])) : make_float3(gp[9], gp[10], gp[11]);
            if (train_aux != nullptr) {
                unsigned int wipk = __float_as_uint(train_aux[row * 4 + 2]);
                if (wipk != 0U) {
                    wi_gt = unpack_dir10_v6(wipk);
                    has_wi = true;
                }
                hv_wf = train_aux[row * 4 + 3];
            }
            float gtmp[15];
            for (int k = 0; k < 15; ++k) gtmp[k] = gp[k];
            if (head_id == 0) {
                float ls = fmaxf(wd, 0.04f);
                gtmp[9] = da.x * wd; gtmp[10] = da.y * wd; gtmp[11] = da.z * wd;
                if (!blind_zero) { alb[0] = da.x * ls; alb[1] = da.y * ls; alb[2] = da.z * ls; }
                if (hv_wf > 0.0f) {
                    // Harvested HWRT diffuse row: raw unweighted Li stored in train_target, wf_g in train_aux[3]
                    li_demod[0] = train_target[row * 3 + 0];
                    li_demod[1] = train_target[row * 3 + 1];
                    li_demod[2] = train_target[row * 3 + 2];
                    tgt[0] = li_demod[0] * alb[0] * hv_wf;
                    tgt[1] = li_demod[1] * alb[1] * hv_wf;
                    tgt[2] = li_demod[2] * alb[2] * hv_wf;
                    row_w = (wd > 0.04f) ? 1.0f : 0.0f;
                } else {
                    float wt = 1.0f - r_s;
                    tgt[0] = train_target[row * 3 + 0] * wt;
                    tgt[1] = train_target[row * 3 + 1] * wt;
                    tgt[2] = train_target[row * 3 + 2] * wt;
                    li_demod[0] = tgt[0] / fmaxf(alb[0], 0.04f);
                    li_demod[1] = tgt[1] / fmaxf(alb[1], 0.04f);
                    li_demod[2] = tgt[2] / fmaxf(alb[2], 0.04f);
                    row_w = (wd > 0.04f) ? 1.0f : 0.0f;
                }
                pack_diff_48_v6(g20, gtmp, nxb, nyb, nzb, xf, blind_zero);
            } else {
                // Head 1 (specular) trains only on SW anchored rows (hv_wf == 0)
                if (hv_wf > 0.0f) {
                    row_w = 0.0f;
                    for (int k = 0; k < 48; ++k) xf[k] = 0.0f;
                } else {
                    float ls = fmaxf(sf, 0.04f);
                    gtmp[9] = sa.x * sf; gtmp[10] = sa.y * sf; gtmp[11] = sa.z * sf;
                    if (!blind_zero) { alb[0] = sa.x * ls; alb[1] = sa.y * ls; alb[2] = sa.z * ls; }
                    tgt[0] = train_target[row * 3 + 0] * r_s;
                    tgt[1] = train_target[row * 3 + 1] * r_s;
                    tgt[2] = train_target[row * 3 + 2] * r_s;
                    row_w = (sf > 0.04f) ? 1.0f : 0.0f;
                    pack_spec_48_v6(g20, gtmp, nxb, nyb, nzb, xf, blind_zero);
                }
            }
        } else {
            float s8[8];
            if (!blind_zero) {
                float has_sun = ((env[4] + env[5] + env[6]) > 1e-4f) ? 1.0f : 0.0f;
                lookup_shad_f2_v6(params, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], env[0] * has_sun, env[1] * has_sun, env[2] * has_sun, s8);
            }
            tgt[0] = train_target[row * 3 + 0];
            tgt[1] = train_target[row * 3 + 1];
            tgt[2] = train_target[row * 3 + 2];
            row_w = 1.0f;
            pack_shad_48_v6(s8, gp, env, nxb, nyb, nzb, xf, blind_zero);
        }
        for (int k = 0; k < 48; ++k) s_a0[lane * 48 + k] = __float2half(xf[k]);
    } else {
        for (int k = 0; k < 48; ++k) s_a0[lane * 48 + k] = __float2half(0.0f);
    }
    __syncwarp();

    float z2[4];
    eval_mlp_48_wmma_warp_v6(s_a0, s_a1, s_a2, s_wt, s_b0, s_b1, s_w2, s_b2, s_tmp, lane, z2);

    float dz2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float dsh_err[3] = {0.0f, 0.0f, 0.0f};
    float sh_bk[9] = {0.0f};
    bool train_sh_row = false;
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);

    if (valid && row_w > 1e-4f) {
        if (head_id < 2) {
            float abs_err_sum = 0.0f, tgt_sum = 0.0f, pred_sum = 0.0f;
            float base_sp[3];
            for (int c = 0; c < 3; ++c) {
                float sp = softplus_v6(z2[c]);
                base_sp[c] = sp;
                float pred = sp * alb[c];
                float diff = pred - tgt[c];
                float inv_d = 1.0f / (pred * pred + loss_eps);
                row_loss += row_w * diff * diff * inv_d * (1.0f / 3.0f);
                float gc = (2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sigmoid_v6(z2[c]);
                dz2[c] = row_w * fminf(fmaxf(gc, -10.0f), 10.0f);
                abs_err_sum += fabsf(diff);
                tgt_sum += tgt[c];
                pred_sum += pred;
            }
            if ((head_id == 1 && r_s > 0.20f) || (head_id == 0 && r_s < 0.80f)) {
                float sig_p = softplus_v6(z2[3]);
                float u_tgt = fminf((abs_err_sum * 0.3333333f) / (tgt_sum * 0.3333333f + 0.08f), 3.0f);
                float du = fminf(fmaxf(sig_p - u_tgt, -4.0f), 4.0f);
                row_loss += 0.5f * row_w * du * du;
                dz2[3] = row_w * du * sigmoid_v6(z2[3]);
            }
            // Linear Path Guiding Probe on Head 0 s_a2 (zero backprop into s_gbuf)
            if (head_id == 0 && has_wi && !blind_zero) {
                const half* row_a = s_a2 + lane * 48;
                float zg[4];
                for (int c = 0; c < 4; ++c) {
                    float acc = s_gb2[c];
                    for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), s_gw2[c * 48 + k], acc);
                    zg[c] = acc;
                }
                float gx = tanhf(zg[0]), gy = tanhf(zg[1]), gz = tanhf(zg[2]);
                float conf = sigmoid_v6(zg[3]);
                float wg = fminf(tgt_sum / (tgt_sum + pred_sum + 0.12f), 1.0f);
                float u_conf = fminf(1.35f * wg, 1.0f);
                dg[0] = 0.6f * wg * (gx - wi_gt.x) * fmaxf(1.0f - gx * gx, 0.02f);
                dg[1] = 0.6f * wg * (gy - wi_gt.y) * fmaxf(1.0f - gy * gy, 0.02f);
                dg[2] = 0.6f * wg * (gz - wi_gt.z) * fmaxf(1.0f - gz * gz, 0.02f);
                dg[3] = 0.4f * (conf - u_conf) * fmaxf(conf * (1.0f - conf), 0.02f);

                // Strictly convex SH2 residual regression on Head 0 s_a2 (stop-gradient into s_gbuf!)
                if (sh_order > 0 && (hv_wf > 0.0f || r_s < 0.35f)) {
                    train_sh_row = true;
                    sh2_basis_v6(wi_gt.x, wi_gt.y, wi_gt.z, sh_bk);
                    int n_k = (sh_order >= 2) ? 9 : 4;
                    float base_l = 0.2126f * base_sp[0] + 0.7152f * base_sp[1] + 0.0722f * base_sp[2];
                    float w_sh = 1.0f / (base_l * base_l + 0.25f);
                    for (int c = 0; c < 3; ++c) {
                        float sh_p = 0.0f;
                        for (int k = 0; k < n_k; ++k) {
                            int oid = k * 3 + c;
                            float acc = s_shb[oid];
                            const float* wrow = s_shw + oid * 48;
                            for (int j = 0; j < 48; ++j) acc = fmaf(__half2float(row_a[j]), wrow[j], acc);
                            sh_p += acc * sh_bk[k];
                        }
                        float dt = fminf(fmaxf(li_demod[c], 0.0f), 16.0f) - base_sp[c];
                        float err = fminf(fmaxf(sh_p - dt, -6.0f), 6.0f);
                        dsh_err[c] = 0.28f * w_sh * err;
                    }
                }
            }
        } else {
            for (int c = 0; c < 3; ++c) {
                float p = sigmoid_v6(z2[c]);
                float y = fminf(fmaxf(tgt[c], 0.0f), 1.0f);
                float wt = (c == 0) ? 1.5f : 1.0f;
                dz2[c] = wt * (p - y);
                float err = fabsf(p - y);
                row_loss += wt * err * err;
            }
            float p_sun = sigmoid_v6(z2[0]);
            float y_sun = fminf(fmaxf(tgt[0], 0.0f), 1.0f);
            float sig_p = softplus_v6(z2[3]);
            float u_tgt = fminf(fabsf(p_sun - y_sun) * 2.0f, 2.0f);
            float du = fminf(fmaxf(sig_p - u_tgt, -3.0f), 3.0f);
            row_loss += 0.5f * du * du;
            dz2[3] = du * sigmoid_v6(z2[3]);
        }

        const half* row_a2 = s_a2 + lane * 48;
        for (int k = 0; k < 48; ++k) {
            float g = dz2[0] * s_w2[0 * 48 + k] + dz2[1] * s_w2[1 * 48 + k] + dz2[2] * s_w2[2 * 48 + k] + dz2[3] * s_w2[3 * 48 + k];
            float a = __half2float(row_a2[k]);
            g *= (a > 0.0f) ? 1.0f : 0.01f;
            s_gbuf[lane * 48 + k] = __float2half(g);
        }
    } else {
        for (int k = 0; k < 48; ++k) s_gbuf[lane * 48 + k] = __float2half(0.0f);
    }
    __syncwarp();

    float* g_mlp_out = grads + head_base;
    float w_loss = row_loss;
    for (int sh = 16; sh > 0; sh >>= 1) w_loss += __shfl_down_sync(0xFFFFFFFFU, w_loss, sh);
    if (lane == 0 && w_loss > 0.0f) atomicAdd(loss_accum, w_loss * inv_n);

    for (int c = 0; c < 4; ++c) {
        float sb = dz2[c];
        for (int sh = 16; sh > 0; sh >>= 1) sb += __shfl_down_sync(0xFFFFFFFFU, sb, sh);
        if (lane == 0 && sb != 0.0f) atomicAdd(&g_mlp_out[V6_OFF_B2 + c], sb * inv_n);
    }
    for (int c = 0; c < 4; ++c) {
        float gw0 = 0.0f, gw1 = 0.0f;
        for (int r = 0; r < 32; ++r) {
            float dz_r = __shfl_sync(0xFFFFFFFFU, dz2[c], r);
            gw0 = fmaf(dz_r, __half2float(s_a2[r * 48 + lane]), gw0);
            if (lane < 16) gw1 = fmaf(dz_r, __half2float(s_a2[r * 48 + lane + 32]), gw1);
        }
        if (gw0 != 0.0f) atomicAdd(&g_mlp_out[V6_OFF_W2 + c * 48 + lane], gw0 * inv_n);
        if (lane < 16 && gw1 != 0.0f) atomicAdd(&g_mlp_out[V6_OFF_W2 + c * 48 + lane + 32], gw1 * inv_n);
    }

    if (head_id == 0) {
        float* g_guide_out = grads + V6_GUIDE_BASE;
        for (int c = 0; c < 4; ++c) {
            float sb = dg[c];
            for (int sh = 16; sh > 0; sh >>= 1) sb += __shfl_down_sync(0xFFFFFFFFU, sb, sh);
            if (lane == 0 && sb != 0.0f) atomicAdd(&g_guide_out[V6_GUIDE_B2_OFF + c], sb * inv_n);
        }
        for (int c = 0; c < 4; ++c) {
            float gw0 = 0.0f, gw1 = 0.0f;
            for (int r = 0; r < 32; ++r) {
                float dg_r = __shfl_sync(0xFFFFFFFFU, dg[c], r);
                gw0 = fmaf(dg_r, __half2float(s_a2[r * 48 + lane]), gw0);
                if (lane < 16) gw1 = fmaf(dg_r, __half2float(s_a2[r * 48 + lane + 32]), gw1);
            }
            if (gw0 != 0.0f) atomicAdd(&g_guide_out[V6_GUIDE_W2_OFF + c * 48 + lane], gw0 * inv_n);
            if (lane < 16 && gw1 != 0.0f) atomicAdd(&g_guide_out[V6_GUIDE_W2_OFF + c * 48 + lane + 32], gw1 * inv_n);
        }
        if (sh_order > 0 && __any_sync(0xFFFFFFFFU, train_sh_row)) {
            float* g_sh_out = grads + V6_SH_BASE;
            int n_k = (sh_order >= 2) ? 9 : 4;
            for (int k = 0; k < n_k; ++k) {
                float bk = train_sh_row ? sh_bk[k] : 0.0f;
                for (int c = 0; c < 3; ++c) {
                    int oid = k * 3 + c;
                    float ds = train_sh_row ? (dsh_err[c] * bk) : 0.0f;
                    float sb = ds;
                    for (int sh = 16; sh > 0; sh >>= 1) sb += __shfl_down_sync(0xFFFFFFFFU, sb, sh);
                    if (lane == 0 && sb != 0.0f) atomicAdd(&g_sh_out[V6_SH_B2_OFF + oid], sb * inv_n);
                    float gw0 = 0.0f, gw1 = 0.0f;
                    for (int r = 0; r < 32; ++r) {
                        float ds_r = __shfl_sync(0xFFFFFFFFU, ds, r);
                        if (ds_r != 0.0f) {
                            gw0 = fmaf(ds_r, __half2float(s_a2[r * 48 + lane]), gw0);
                            if (lane < 16) gw1 = fmaf(ds_r, __half2float(s_a2[r * 48 + lane + 32]), gw1);
                        }
                    }
                    if (gw0 != 0.0f) atomicAdd(&g_sh_out[V6_SH_W2_OFF + oid * 48 + lane], gw0 * inv_n);
                    if (lane < 16 && gw1 != 0.0f) atomicAdd(&g_sh_out[V6_SH_W2_OFF + oid * 48 + lane + 32], gw1 * inv_n);
                }
            }
        }
    }

    for (int i = lane; i < V6_F16_PER_HEAD; i += 32) s_wt[i] = mlp_f16_nt[f16_off + i];
    __syncwarp();

    for (int layer = 1; layer >= 0; --layer) {
        half* s_ap = (layer == 1) ? s_a1 : s_a0;
        int off_w = (layer == 1) ? V6_OFF_W1 : V6_OFF_W0;
        int off_b = (layer == 1) ? V6_OFF_B1 : V6_OFF_B0;
        int f_off = layer * V6_F16_PER_MAT;

        float gb0 = 0.0f, gb1 = 0.0f;
        for (int r = 0; r < 32; ++r) {
            gb0 += __half2float(s_gbuf[r * 48 + lane]);
            if (lane < 16) gb1 += __half2float(s_gbuf[r * 48 + lane + 32]);
        }
        if (gb0 != 0.0f) atomicAdd(&g_mlp_out[off_b + lane], gb0 * inv_n);
        if (lane < 16 && gb1 != 0.0f) atomicAdd(&g_mlp_out[off_b + lane + 32], gb1 * inv_n);

        #pragma unroll
        for (int bo = 0; bo < 3; ++bo) {
            #pragma unroll
            for (int bk = 0; bk < 3; ++bk) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::col_major> ga0, ga1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> ab0, ab1;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> dw;
                wmma::fill_fragment(dw, 0.0f);
                wmma::load_matrix_sync(ga0, s_gbuf + bo * 16, 48);
                wmma::load_matrix_sync(ab0, s_ap + bk * 16, 48);
                wmma::mma_sync(dw, ga0, ab0, dw);
                wmma::load_matrix_sync(ga1, s_gbuf + 16 * 48 + bo * 16, 48);
                wmma::load_matrix_sync(ab1, s_ap + 16 * 48 + bk * 16, 48);
                wmma::mma_sync(dw, ga1, ab1, dw);
                wmma::store_matrix_sync(s_tmp, dw, 16, wmma::mem_row_major);
                __syncwarp();
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int elem = i * 32 + lane;
                    int rr = elem >> 4;
                    int cc = elem & 15;
                    float v = s_tmp[elem] * inv_n;
                    if (v != 0.0f) atomicAdd(&g_mlp_out[off_w + (bo * 16 + rr) * 48 + (bk * 16 + cc)], v);
                }
                __syncwarp();
            }
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int soff = sub * (16 * 48);
            #pragma unroll
            for (int bo = 0; bo < 3; ++bo) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
                wmma::fill_fragment(fc, 0.0f);
                #pragma unroll
                for (int bk = 0; bk < 3; ++bk) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fa, s_gbuf + soff + bk * 16, 48);
                    wmma::load_matrix_sync(fb, s_wt + f_off + bk * 16 * 48 + bo * 16, 48);
                    wmma::mma_sync(fc, fa, fb, fc);
                }
                wmma::store_matrix_sync(s_tmp + bo * 16, fc, 48, wmma::mem_row_major);
            }
            __syncwarp();
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float gv0 = s_tmp[r * 48 + lane];
                if (layer > 0) {
                    float a0v = __half2float(s_ap[soff + r * 48 + lane]);
                    gv0 *= (a0v > 0.0f) ? 1.0f : 0.01f;
                }
                s_gbuf[soff + r * 48 + lane] = __float2half(gv0);
                if (lane < 16) {
                    float gv1 = s_tmp[r * 48 + lane + 32];
                    if (layer > 0) {
                        float a1v = __half2float(s_ap[soff + r * 48 + lane + 32]);
                        gv1 *= (a1v > 0.0f) ? 1.0f : 0.01f;
                    }
                    s_gbuf[soff + r * 48 + lane + 32] = __float2half(gv1);
                }
            }
            __syncwarp();
        }
    }

    if (valid && row_w > 1e-4f) {
        int n_hf = (head_id < 2) ? (V6_SPATIAL_LVLS * V6_SPATIAL_F) : (V6_SHAD_LVLS * V6_SHAD_F);
        float gx[20];
        for (int k = 0; k < n_hf; ++k) gx[k] = __half2float(s_gbuf[lane * 48 + k]) * inv_n;
        hash_bwd_scatter_v6(gp, world_box, env, gx, grads, head_id, blind_zero, max_levels);
    }
}

// ---- Kernel 5: AdamW + EMA Update across all 802,651 V6 Parameters ----
extern "C" __global__ void hash_nbsrf_v6_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float ema_decay, int step_t
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V6_TOTAL_PARAMS) return;

    float g = grads[i];
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -2.0f), 2.0f);

    float m = 0.9f * adam_m[i] + 0.1f * g;
    float v = 0.99f * adam_v[i] + 0.01f * g * g;
    adam_m[i] = m;
    adam_v[i] = v;

    float bc1 = 1.0f - powf(0.9f, (float)step_t);
    float bc2 = 1.0f - powf(0.99f, (float)step_t);
    float mhat = m / fmaxf(bc1, 1e-4f);
    float vhat = v / fmaxf(bc2, 1e-4f);

    bool is_grid = (i < V6_GRID_END);
    bool is_sh = (i >= V6_SH_BASE);
    float lr = is_grid ? lr_grid : (is_sh ? (lr_mlp * 1.15f) : lr_mlp);
    float wd = is_grid ? 2e-4f : (is_sh ? 1.5e-3f : 1e-4f);

    float p = params[i];
    p -= lr * (mhat / (sqrtf(vhat) + 1e-5f) + wd * p);
    if (!isfinite(p)) p = 0.0f;
    params[i] = p;

    float pe = params_ema[i];
    params_ema[i] = ema_decay * pe + (1.0f - ema_decay) * p;
}
