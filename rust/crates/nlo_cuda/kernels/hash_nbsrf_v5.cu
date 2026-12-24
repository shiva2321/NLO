// N-BSRF 5.0 Neural-First:
// Demodulated 48-Wide Triple-Head FP16 WMMA Neural Field + Online Folded-vMF Path Guiding Probe
// + Sun-Gated Shadow/AO Head (801,328 total FP32 parameters, ~3.06 MB VRAM -> L2-resident on RTX 3060).
//
// Parameter Layout:
//   [0       .. 655,360) : SPATIAL_GRID (5 levels: 16..384, T=32768, F=4 -> 20 dims)
//   [655,360 .. 786,432) : SHAD_GRID    (4 levels: 32..256, T=16384, F=2 -> 8 dims)
//   [786,432 .. 791,332) : Head 0 MLP_diff  (48->48->48->4: I_diff[3] + sigma_diff, trained on mat.alb)
//   [791,332 .. 796,232) : Head 1 MLP_spec  (48->48->48->4: I_spec[3] + sigma_spec, trained on mat.spec_alb)
//   [796,232 .. 801,132) : Head 2 MLP_shad  (48->48->48->4: V_sun, AO_contact, V_area, sigma_shad)
//   [801,132 .. 801,328) : Head 0 Guide Probe (W2_guide[4*48] + B2_guide[4]: g_dir[3], g_conf over Head 0 s_a2)

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define V5_QUERY_STRIDE 16
#define V5_SPATIAL_HASH_SIZE 32768
#define V5_SPATIAL_HASH_MASK 32767
#define V5_SPATIAL_F 4
#define V5_SPATIAL_LVLS 5
#define V5_SPATIAL_LVL_PARAMS (V5_SPATIAL_HASH_SIZE * V5_SPATIAL_F)
#define V5_SPATIAL_GRID_BASE 0
#define V5_SPATIAL_GRID_PARAMS (V5_SPATIAL_LVLS * V5_SPATIAL_LVL_PARAMS) // 655360

#define V5_SHAD_HASH_SIZE 16384
#define V5_SHAD_HASH_MASK 16383
#define V5_SHAD_F 2
#define V5_SHAD_LVLS 4
#define V5_SHAD_LVL_PARAMS (V5_SHAD_HASH_SIZE * V5_SHAD_F)
#define V5_SHAD_GRID_BASE V5_SPATIAL_GRID_PARAMS            // 655360
#define V5_SHAD_GRID_PARAMS (V5_SHAD_LVLS * V5_SHAD_LVL_PARAMS) // 131072

#define V5_GRID_END (V5_SHAD_GRID_BASE + V5_SHAD_GRID_PARAMS) // 786432

#define V5_IN_DIM 48
#define V5_H_DIM 48
#define V5_OUT_DIM 4

#define V5_OFF_W0 0
#define V5_OFF_B0 2304
#define V5_OFF_W1 2352
#define V5_OFF_B1 4656
#define V5_OFF_W2 4704
#define V5_OFF_B2 4896
#define V5_MLP_PARAMS 4900

#define V5_HEAD_DIFF_BASE V5_GRID_END                           // 786432
#define V5_HEAD_SPEC_BASE (V5_HEAD_DIFF_BASE + V5_MLP_PARAMS)   // 791332
#define V5_HEAD_SHAD_BASE (V5_HEAD_SPEC_BASE + V5_MLP_PARAMS)   // 796232
#define V5_GUIDE_BASE     (V5_HEAD_SHAD_BASE + V5_MLP_PARAMS)   // 801132
#define V5_GUIDE_W2_OFF   0
#define V5_GUIDE_B2_OFF   192
#define V5_GUIDE_PARAMS   196
#define V5_TOTAL_PARAMS   (V5_GUIDE_BASE + V5_GUIDE_PARAMS)     // 801328

#define V5_F16_PER_MAT 2304
#define V5_F16_PER_HEAD 4608
#define V5_F16_WEIGHTS (3 * V5_F16_PER_HEAD) // 13824

__constant__ int V5_RES_5[5] = {16, 32, 64, 128, 384};
__constant__ int V5_SHAD_RES_4[4] = {32, 64, 128, 256};

__inline__ __device__ float softplus_v5(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float sigmoid_v5(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ float3 unpack_rgb8_v5(unsigned int p) {
    return make_float3(
        (float)(p & 0xFFU) * (1.0f / 255.0f),
        (float)((p >> 8) & 0xFFU) * (1.0f / 255.0f),
        (float)((p >> 16) & 0xFFU) * (1.0f / 255.0f)
    );
}

__inline__ __device__ float3 unpack_dir10_v5(unsigned int p) {
    float x = ((float)(p & 1023U) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
    float y = ((float)((p >> 10) & 1023U) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
    float z = ((float)((p >> 20) & 1023U) * (1.0f / 1023.0f)) * 2.0f - 1.0f;
    float inv_l = rsqrtf(fmaxf(x * x + y * y + z * z, 1e-8f));
    return make_float3(x * inv_l, y * inv_l, z * inv_l);
}

__inline__ __device__ unsigned int hash_slot_v5(int lvl, int res, int mask, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & mask);
    }
    unsigned int h = ((unsigned int)ix) ^ ((unsigned int)iy * 2654435761U) ^ ((unsigned int)iz * 805459861U);
    return h & (unsigned int)mask;
}

__device__ void lookup_spatial_f4_v5(
    const float* __restrict__ params,
    int max_lvls,
    float nxb, float nyb, float nzb,
    float nrx, float nry, float nrz,
    float* out_f20
) {
    const float* grid_base = params + V5_SPATIAL_GRID_BASE;
    for (int lvl = 0; lvl < V5_SPATIAL_LVLS; ++lvl) {
        if (lvl >= max_lvls) {
            out_f20[lvl * 4 + 0] = 0.0f;
            out_f20[lvl * 4 + 1] = 0.0f;
            out_f20[lvl * 4 + 2] = 0.0f;
            out_f20[lvl * 4 + 3] = 0.0f;
            continue;
        }
        int res = V5_RES_5[lvl];
        float nb = (lvl <= 2) ? (0.34f / (float)res) : (0.10f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * nb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb, 0.0f), 0.99999f);

        const float4* tbl4 = (const float4*)(grid_base + lvl * V5_SPATIAL_LVL_PARAMS);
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
                    unsigned int slot = hash_slot_v5(lvl, res, V5_SPATIAL_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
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

__device__ void lookup_shad_f2_v5(
    const float* __restrict__ params,
    int max_lvls,
    float nxb, float nyb, float nzb,
    float nrx, float nry, float nrz,
    float sun_ox, float sun_oy, float sun_oz,
    float* out_f8
) {
    const float* grid_base = params + V5_SHAD_GRID_BASE;
    for (int lvl = 0; lvl < V5_SHAD_LVLS; ++lvl) {
        if (lvl >= max_lvls) {
            out_f8[lvl * 2 + 0] = 0.0f;
            out_f8[lvl * 2 + 1] = 0.0f;
            continue;
        }
        int res = V5_SHAD_RES_4[lvl];
        float nb = (lvl <= 1) ? (0.30f / (float)res) : (0.10f / (float)res);
        float sb = (lvl <= 2) ? (0.06f / (float)res) : 0.0f;
        float nx = fminf(fmaxf(nxb + nrx * nb + sun_ox * sb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb + sun_oy * sb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb + sun_oz * sb, 0.0f), 0.99999f);

        const float2* tbl2 = (const float2*)(grid_base + lvl * V5_SHAD_LVL_PARAMS);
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
                    unsigned int slot = hash_slot_v5(lvl, res, V5_SHAD_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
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

__inline__ __device__ void pack_diff_48_v5(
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

__inline__ __device__ void pack_spec_48_v5(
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

__inline__ __device__ void pack_shad_48_v5(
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

__device__ void hash_bwd_scatter_v5(
    const float* geom, const float* world_box, const float* env, const float* grad_enc, float* grad_all,
    int head_id, int blind_zero, int max_levels
) {
    if (blind_zero) return;
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    if (head_id < 2) {
        int cap = min(max_levels, V5_SPATIAL_LVLS);
        for (int lvl = 0; lvl < cap; ++lvl) {
            int res = V5_RES_5[lvl];
            float nb = (lvl <= 2) ? (0.34f / (float)res) : (0.10f / (float)res);
            float nx = fminf(fmaxf(nxb + nrx * nb, 0.0f), 0.99999f);
            float ny = fminf(fmaxf(nyb + nry * nb, 0.0f), 0.99999f);
            float nz = fminf(fmaxf(nzb + nrz * nb, 0.0f), 0.99999f);

            float* g_tbl = grad_all + V5_SPATIAL_GRID_BASE + lvl * V5_SPATIAL_LVL_PARAMS;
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
                        unsigned int base = hash_slot_v5(lvl, res, V5_SPATIAL_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 4U;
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
        int cap = min(max_levels, V5_SHAD_LVLS);
        for (int lvl = 0; lvl < cap; ++lvl) {
            int res = V5_SHAD_RES_4[lvl];
            float nb = (lvl <= 1) ? (0.30f / (float)res) : (0.10f / (float)res);
            float sb = (lvl <= 2) ? (0.06f / (float)res) : 0.0f;
            float nx = fminf(fmaxf(nxb + nrx * nb + sox * sb, 0.0f), 0.99999f);
            float ny = fminf(fmaxf(nyb + nry * nb + soy * sb, 0.0f), 0.99999f);
            float nz = fminf(fmaxf(nzb + nrz * nb + soz * sb, 0.0f), 0.99999f);

            float* g_tbl = grad_all + V5_SHAD_GRID_BASE + lvl * V5_SHAD_LVL_PARAMS;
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
                        unsigned int base = hash_slot_v5(lvl, res, V5_SHAD_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 2U;
                        atomicAdd(&g_tbl[base + 0], w * ge0);
                        atomicAdd(&g_tbl[base + 1], w * ge1);
                    }
                }
            }
        }
    }
}

__device__ void eval_mlp_48_wmma_warp_v5(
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
                wmma::load_matrix_sync(fb, s_wt + V5_F16_PER_MAT + bk * 16 * 48 + bo * 16, 48);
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
    for (int c = 0; c < V5_OUT_DIM; ++c) {
        float acc = s_b2[c];
        const float* row_w = s_w2 + c * 48;
        #pragma unroll
        for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), row_w[k], acc);
        z_out[c] = acc;
    }
}

__inline__ __device__ void run_v5_head_wmma_256(
    half* s_wt, half* s_a, float* s_b0, float* s_b1,
    float* s_w2, float* s_b2, const float* gp, const half* ft,
    int tid, int wid, int lane, float* z_out,
    const float* guide_p = nullptr, float* s_gw2 = nullptr, float* s_gb2 = nullptr, float* zg_out = nullptr
) {
    half* w_a = s_a + wid * (32 * 48);

    for (int i = tid; i < V5_F16_PER_HEAD; i += 256) s_wt[i] = ft[i];
    if (tid < 48) {
        s_b0[tid] = gp[V5_OFF_B0 + tid];
        s_b1[tid] = gp[V5_OFF_B1 + tid];
    }
    if (tid < 192) {
        s_w2[tid] = gp[V5_OFF_W2 + tid];
        if (guide_p != nullptr) s_gw2[tid] = guide_p[V5_GUIDE_W2_OFF + tid];
    }
    if (tid < 4) {
        s_b2[tid] = gp[V5_OFF_B2 + tid];
        if (guide_p != nullptr) s_gb2[tid] = guide_p[V5_GUIDE_B2_OFF + tid];
    }
    __syncthreads();

    for (int layer = 0; layer < 2; ++layer) {
        const half* wt_mat = s_wt + layer * V5_F16_PER_MAT;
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
    for (int c = 0; c < V5_OUT_DIM; ++c) {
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
    __syncthreads();
}

__device__ void eval_mlp_48_fp32_v5(const float* x_in, const float* s_mlp, float* z_out) {
    float h0[48], h1[48];
    const float* W0 = s_mlp + V5_OFF_W0, *B0 = s_mlp + V5_OFF_B0;
    for (int o = 0; o < 48; ++o) {
        float acc = B0[o];
        const float* wr = W0 + o * 48;
        for (int k = 0; k < 48; ++k) acc = fmaf(x_in[k], wr[k], acc);
        h0[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W1 = s_mlp + V5_OFF_W1, *B1 = s_mlp + V5_OFF_B1;
    for (int o = 0; o < 48; ++o) {
        float acc = B1[o];
        const float* wr = W1 + o * 48;
        for (int k = 0; k < 48; ++k) acc = fmaf(h0[k], wr[k], acc);
        h1[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W2 = s_mlp + V5_OFF_W2, *B2 = s_mlp + V5_OFF_B2;
    for (int c = 0; c < V5_OUT_DIM; ++c) {
        float acc = B2[c];
        const float* wr = W2 + c * 48;
        for (int k = 0; k < 48; ++k) acc = fmaf(h1[k], wr[k], acc);
        z_out[c] = acc;
    }
}

// ---- Kernel 0: Sync FP32 Weights -> FP16 T/NT ----
extern "C" __global__ void hash_nbsrf_v5_sync_fp16_kernel(
    const float* __restrict__ params_src,
    half* __restrict__ mlp_f16_t,
    half* __restrict__ mlp_f16_nt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V5_F16_WEIGHTS) return;
    int head = idx / V5_F16_PER_HEAD;
    int rem_h = idx % V5_F16_PER_HEAD;
    int mat = rem_h / V5_F16_PER_MAT;
    int elem = rem_h % V5_F16_PER_MAT;
    int r = elem / 48, c = elem % 48;
    int head_base = (head == 0) ? V5_HEAD_DIFF_BASE : ((head == 1) ? V5_HEAD_SPEC_BASE : V5_HEAD_SHAD_BASE);
    int w_off = (mat == 0) ? V5_OFF_W0 : V5_OFF_W1;
    half v = __float2half(params_src[head_base + w_off + r * 48 + c]);
    int out_base = head * V5_F16_PER_HEAD + mat * V5_F16_PER_MAT;
    mlp_f16_nt[out_base + r * 48 + c] = v;
    mlp_f16_t[out_base + c * 48 + r] = v;
}

// ---- Kernel 1: Full-Res Triple-Head + Folded-vMF Path-Guiding Primary Evaluation ----
// Sun-gated Head 2 skips SHAD_GRID + WMMA completely when env sun_rad <= 1e-4!
extern "C" __global__ void hash_nbsrf_v5_eval_primary_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const half*   __restrict__ mlp_ema_f16_t,
    const float*  __restrict__ world_box,
    const float*  __restrict__ env,
    float4* __restrict__ diff_pred_unc,
    float4* __restrict__ spec_pred_unc,
    float4* __restrict__ shad_pred_unc,
    float4* __restrict__ guide_pred,
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels, int use_shadow_head
) {
    __shared__ alignas(16) half s_wt[2 * 2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4], s_gw2[192], s_gb2[4];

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
        lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, g20);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;

    // ---- Head 0: Diffuse GI (demodulated mat.alb) + Neural Guiding Direction ----
    if (hit && wd > 0.02f) {
        geom[9] = da.x * wd; geom[10] = da.y * wd; geom[11] = da.z * wd;
        float xd[48];
        pack_diff_48_v5(g20, geom, nxb, nyb, nzb, xd, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zd[4], zg[4];
    run_v5_head_wmma_256(
        s_wt, s_a, s_b0, s_b1, s_w2, s_b2,
        params_ema + V5_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V5_F16_PER_HEAD,
        tid, wid, lane, zd,
        params_ema + V5_GUIDE_BASE, s_gw2, s_gb2, zg
    );
    if (hit && wd > 0.02f) {
        float a0 = blind_zero ? 1.0f : (da.x * wd);
        float a1 = blind_zero ? 1.0f : (da.y * wd);
        float a2 = blind_zero ? 1.0f : (da.z * wd);
        diff_pred_unc[pix] = make_float4(softplus_v5(zd[0]) * a0, softplus_v5(zd[1]) * a1, softplus_v5(zd[2]) * a2, softplus_v5(zd[3]));
        float gx = blind_zero ? nr.x : tanhf(zg[0]);
        float gy = blind_zero ? nr.y : tanhf(zg[1]);
        float gz = blind_zero ? nr.z : tanhf(zg[2]);
        float gconf = blind_zero ? 0.0f : sigmoid_v5(zg[3]);
        guide_pred[pix] = make_float4(gx, gy, gz, gconf);
    } else if (valid) {
        diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        guide_pred[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // ---- Head 1: Specular Reflections (demodulated mat.spec_alb, reusing g20!) ----
    if (hit && sf > 0.04f) {
        geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
        float xs[48];
        pack_spec_48_v5(g20, geom, nxb, nyb, nzb, xs, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zs[4];
    run_v5_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V5_F16_PER_HEAD, tid, wid, lane, zs);
    if (hit && sf > 0.04f) {
        float s0 = blind_zero ? 1.0f : (sa.x * sf);
        float s1 = blind_zero ? 1.0f : (sa.y * sf);
        float s2 = blind_zero ? 1.0f : (sa.z * sf);
        spec_pred_unc[pix] = make_float4(softplus_v5(zs[0]) * s0, softplus_v5(zs[1]) * s1, softplus_v5(zs[2]) * s2, softplus_v5(zs[3]));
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
            lookup_shad_f2_v5(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, env[0], env[1], env[2], s8);
        }
        float xv[48];
        pack_shad_48_v5(s8, geom, env, nxb, nyb, nzb, xv, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xv[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zv[4];
    run_v5_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SHAD_BASE, mlp_ema_f16_t + 2 * V5_F16_PER_HEAD, tid, wid, lane, zv);
    if (hit) {
        shad_pred_unc[pix] = make_float4(sigmoid_v5(zv[0]), sigmoid_v5(zv[1]), sigmoid_v5(zv[2]), softplus_v5(zv[3]));
    } else if (valid) {
        shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    }
}

// ---- Kernel 2: Compact Bounce-Tail Bootstrap Evaluation (Demodulated Tail Targets) ----
extern "C" __global__ void hash_nbsrf_v5_eval_tail_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ tail_aux,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float* gp = geom + idx * V5_QUERY_STRIDE;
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
    if (!blind_zero) lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], g20);

    float sf = fminf(fmaxf(gp[13], 0.0f), 0.96f);
    float wd = 1.0f - sf;
    float3 da = (tail_aux != nullptr && !blind_zero) ? unpack_rgb8_v5(__float_as_uint(tail_aux[idx * 2 + 0])) : make_float3(gp[9], gp[10], gp[11]);
    float3 sa = (tail_aux != nullptr && !blind_zero) ? unpack_rgb8_v5(__float_as_uint(tail_aux[idx * 2 + 1])) : make_float3(gp[9], gp[10], gp[11]);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (wd > 0.02f) {
        float gtmp[15];
        for (int k = 0; k < 15; ++k) gtmp[k] = gp[k];
        gtmp[9] = da.x * wd; gtmp[10] = da.y * wd; gtmp[11] = da.z * wd;
        float xd[48], zd[4];
        pack_diff_48_v5(g20, gtmp, nxb, nyb, nzb, xd, blind_zero);
        eval_mlp_48_fp32_v5(xd, params_ema + V5_HEAD_DIFF_BASE, zd);
        float a0 = blind_zero ? 1.0f : (da.x * wd), a1 = blind_zero ? 1.0f : (da.y * wd), a2 = blind_zero ? 1.0f : (da.z * wd);
        r0 += softplus_v5(zd[0]) * a0;
        r1 += softplus_v5(zd[1]) * a1;
        r2 += softplus_v5(zd[2]) * a2;
    }
    if (sf > 0.06f) {
        float gtmp[15];
        for (int k = 0; k < 15; ++k) gtmp[k] = gp[k];
        gtmp[9] = sa.x * sf; gtmp[10] = sa.y * sf; gtmp[11] = sa.z * sf;
        float xs[48], zs[4];
        pack_spec_48_v5(g20, gtmp, nxb, nyb, nzb, xs, blind_zero);
        eval_mlp_48_fp32_v5(xs, params_ema + V5_HEAD_SPEC_BASE, zs);
        float s0 = blind_zero ? 1.0f : (sa.x * sf), s1 = blind_zero ? 1.0f : (sa.y * sf), s2 = blind_zero ? 1.0f : (sa.z * sf);
        r0 += softplus_v5(zs[0]) * s0;
        r1 += softplus_v5(zs[1]) * s1;
        r2 += softplus_v5(zs[2]) * s2;
    }
    auto inv_sp = [](float y) -> float {
        float c = fmaxf(y, 1e-4f);
        return (c > 16.0f) ? c : logf(fmaxf(expm1f(c), 1e-5f));
    };
    tail_raw3[idx * 3 + 0] = inv_sp(r0);
    tail_raw3[idx * 3 + 1] = inv_sp(r1);
    tail_raw3[idx * 3 + 2] = inv_sp(r2);
}

// ---- Kernel 2B: Bounce-Tail Bellman Backup (Tail already includes demodulated albedos) ----
extern "C" __global__ void hash_nbsrf_v5_backup_targets_kernel(
    const float* __restrict__ step_geom,
    const float* __restrict__ step_direct_w,
    const float* __restrict__ step_aux,     // M_rays * 3 * 4: [da_u32, sa_u32, wi_u32, 0]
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
    const float* tg = tail_geom + r * V5_QUERY_STRIDE;
    if (use_tail_bootstrap && tg[15] > 0.5f) {
        const float* rz = tail_raw3 + r * 3;
        G[0] = softplus_v5(rz[0]);
        G[1] = softplus_v5(rz[1]);
        G[2] = softplus_v5(rz[2]);
    }

    for (int k = 2; k >= 0; --k) {
        int sidx = r * 3 + k;
        const float* g = step_geom + sidx * V5_QUERY_STRIDE;
        if (g[15] < 0.5f) continue;

        const float* dw = step_direct_w + sidx * 6;
        G[0] = dw[0] + dw[3] * G[0];
        G[1] = dw[1] + dw[4] * G[1];
        G[2] = dw[2] + dw[5] * G[2];

        int row = atomicAdd(train_count, 1);
        if (row < max_rows) {
            float* dst_g = train_geom + row * V5_QUERY_STRIDE;
            for (int j = 0; j < V5_QUERY_STRIDE; ++j) dst_g[j] = g[j];
            train_target[row * 3 + 0] = fminf(fmaxf(G[0], 0.0f), 80.0f);
            train_target[row * 3 + 1] = fminf(fmaxf(G[1], 0.0f), 80.0f);
            train_target[row * 3 + 2] = fminf(fmaxf(G[2], 0.0f), 80.0f);
            for (int j = 0; j < 4; ++j) train_aux[row * 4 + j] = step_aux[sidx * 4 + j];
        }
    }
}

// ---- Kernel 3: Tensor-Core WMMA CV Bounce Evaluation (Demodulated da/sa) ----
extern "C" __global__ void hash_nbsrf_v5_eval_cv_bounce_kernel(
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
            lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, geom[6], geom[7], geom[8], g20);
        }
        // When available, q_thru_soa rows 3 & 4 carry exact secondary mat da/sa RGB8; fallback uses geom[9..11]
        unsigned int da_pk = __float_as_uint(q_thru_soa[3 * max_q + idx]);
        unsigned int sa_pk = __float_as_uint(q_thru_soa[4 * max_q + idx]);
        da = (da_pk != 0U) ? unpack_rgb8_v5(da_pk) : make_float3(geom[9], geom[10], geom[11]);
        sa = (sa_pk != 0U) ? unpack_rgb8_v5(sa_pk) : make_float3(geom[9], geom[10], geom[11]);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;

    if (valid && wd > 0.02f) {
        float gd[15];
        for (int k = 0; k < 15; ++k) gd[k] = geom[k];
        gd[9] = da.x * wd; gd[10] = da.y * wd; gd[11] = da.z * wd;
        float xd[48];
        pack_diff_48_v5(g20, gd, nxb, nyb, nzb, xd, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zd[4];
    run_v5_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V5_F16_PER_HEAD, tid, wid, lane, zd);
    if (valid && wd > 0.02f) {
        float a0 = blind_zero ? wd : (da.x * wd), a1 = blind_zero ? wd : (da.y * wd), a2 = blind_zero ? wd : (da.z * wd);
        r0 += softplus_v5(zd[0]) * a0;
        r1 += softplus_v5(zd[1]) * a1;
        r2 += softplus_v5(zd[2]) * a2;
    }

    if (valid && sf > 0.06f) {
        float gs[15];
        for (int k = 0; k < 15; ++k) gs[k] = geom[k];
        gs[9] = sa.x * sf; gs[10] = sa.y * sf; gs[11] = sa.z * sf;
        float xs[48];
        pack_spec_48_v5(g20, gs, nxb, nyb, nzb, xs, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zs[4];
    run_v5_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V5_F16_PER_HEAD, tid, wid, lane, zs);
    if (valid && sf > 0.06f) {
        float s0 = blind_zero ? sf : (sa.x * sf), s1 = blind_zero ? sf : (sa.y * sf), s2 = blind_zero ? sf : (sa.z * sf);
        r0 += softplus_v5(zs[0]) * s0;
        r1 += softplus_v5(zs[1]) * s1;
        r2 += softplus_v5(zs[2]) * s2;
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

// ---- Kernel 4: Fused sm_86 FP16 WMMA Online Trainer (Demodulated da/sa + Guide Probe) ----
extern "C" __global__ void hash_nbsrf_v5_train_head_wmma_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ train_target,
    const float* __restrict__ train_aux, // [max_rows * 4]: da_rgb8, sa_rgb8, wi_dir10, unused (null for head 2)
    const int*   __restrict__ train_count,
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    const float* __restrict__ env,
    float* __restrict__ grads,
    float* __restrict__ loss_accum,
    int head_id, // 0=Diff(+Guide), 1=Spec, 2=Shadow+AO
    int max_rows, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_wt[2 * 2304];
    __shared__ alignas(16) half  s_a0[32 * 48];
    __shared__ alignas(16) half  s_a1[32 * 48];
    __shared__ alignas(16) half  s_a2[32 * 48];
    __shared__ alignas(16) half  s_gbuf[32 * 48];
    __shared__ alignas(16) float s_tmp[16 * 48];
    __shared__ alignas(16) float s_b0[48], s_b1[48], s_w2[192], s_b2[4];
    __shared__ float s_gw2[192], s_gb2[4];

    const int head_base = (head_id == 0) ? V5_HEAD_DIFF_BASE : ((head_id == 1) ? V5_HEAD_SPEC_BASE : V5_HEAD_SHAD_BASE);
    const int f16_off = head_id * V5_F16_PER_HEAD;
    const float* g_mlp = params + head_base;
    int lane = threadIdx.x & 31;

    for (int i = lane; i < V5_F16_PER_HEAD; i += 32) s_wt[i] = mlp_f16_t[f16_off + i];
    s_b0[lane] = g_mlp[V5_OFF_B0 + lane];
    s_b1[lane] = g_mlp[V5_OFF_B1 + lane];
    if (lane < 16) {
        s_b0[lane + 32] = g_mlp[V5_OFF_B0 + lane + 32];
        s_b1[lane + 32] = g_mlp[V5_OFF_B1 + lane + 32];
    }
    for (int i = lane; i < 192; i += 32) s_w2[i] = g_mlp[V5_OFF_W2 + i];
    if (lane < 4) s_b2[lane] = g_mlp[V5_OFF_B2 + lane];
    if (head_id == 0) {
        const float* gp_gd = params + V5_GUIDE_BASE;
        for (int i = lane; i < 192; i += 32) s_gw2[i] = gp_gd[V5_GUIDE_W2_OFF + i];
        if (lane < 4) s_gb2[lane] = gp_gd[V5_GUIDE_B2_OFF + lane];
    }
    __syncwarp();

    int n_valid = min(*train_count, max_rows);
    if (n_valid <= 0) return;

    int row = blockIdx.x * 32 + lane;
    bool valid = (row < n_valid);
    if (__all_sync(0xFFFFFFFFU, !valid)) return;

    const float* gp = valid ? (train_geom + row * V5_QUERY_STRIDE) : nullptr;
    float alb[3] = {1.0f, 1.0f, 1.0f};
    float tgt[3] = {0.0f, 0.0f, 0.0f};
    float row_w = 0.0f;
    float r_s = 0.0f;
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
            if (!blind_zero) lookup_spatial_f4_v5(params, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], g20);
            float3 da = (train_aux != nullptr) ? unpack_rgb8_v5(__float_as_uint(train_aux[row * 4 + 0])) : make_float3(gp[9], gp[10], gp[11]);
            float3 sa = (train_aux != nullptr) ? unpack_rgb8_v5(__float_as_uint(train_aux[row * 4 + 1])) : make_float3(gp[9], gp[10], gp[11]);
            if (train_aux != nullptr) {
                unsigned int wipk = __float_as_uint(train_aux[row * 4 + 2]);
                if (wipk != 0U) {
                    wi_gt = unpack_dir10_v5(wipk);
                    has_wi = true;
                }
            }
            float gtmp[15];
            for (int k = 0; k < 15; ++k) gtmp[k] = gp[k];
            if (head_id == 0) {
                float ls = fmaxf(wd, 0.04f);
                gtmp[9] = da.x * wd; gtmp[10] = da.y * wd; gtmp[11] = da.z * wd;
                if (!blind_zero) { alb[0] = da.x * ls; alb[1] = da.y * ls; alb[2] = da.z * ls; }
                float wt = 1.0f - r_s;
                tgt[0] = train_target[row * 3 + 0] * wt;
                tgt[1] = train_target[row * 3 + 1] * wt;
                tgt[2] = train_target[row * 3 + 2] * wt;
                row_w = (wd > 0.04f) ? 1.0f : 0.0f;
                pack_diff_48_v5(g20, gtmp, nxb, nyb, nzb, xf, blind_zero);
            } else {
                float ls = fmaxf(sf, 0.04f);
                gtmp[9] = sa.x * sf; gtmp[10] = sa.y * sf; gtmp[11] = sa.z * sf;
                if (!blind_zero) { alb[0] = sa.x * ls; alb[1] = sa.y * ls; alb[2] = sa.z * ls; }
                tgt[0] = train_target[row * 3 + 0] * r_s;
                tgt[1] = train_target[row * 3 + 1] * r_s;
                tgt[2] = train_target[row * 3 + 2] * r_s;
                row_w = (sf > 0.04f) ? 1.0f : 0.0f;
                pack_spec_48_v5(g20, gtmp, nxb, nyb, nzb, xf, blind_zero);
            }
        } else {
            float s8[8];
            if (!blind_zero) {
                float has_sun = ((env[4] + env[5] + env[6]) > 1e-4f) ? 1.0f : 0.0f;
                lookup_shad_f2_v5(params, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], env[0] * has_sun, env[1] * has_sun, env[2] * has_sun, s8);
            }
            tgt[0] = train_target[row * 3 + 0];
            tgt[1] = train_target[row * 3 + 1];
            tgt[2] = train_target[row * 3 + 2];
            row_w = 1.0f;
            pack_shad_48_v5(s8, gp, env, nxb, nyb, nzb, xf, blind_zero);
        }
        for (int k = 0; k < 48; ++k) s_a0[lane * 48 + k] = __float2half(xf[k]);
    } else {
        for (int k = 0; k < 48; ++k) s_a0[lane * 48 + k] = __float2half(0.0f);
    }
    __syncwarp();

    float z2[4];
    eval_mlp_48_wmma_warp_v5(s_a0, s_a1, s_a2, s_wt, s_b0, s_b1, s_w2, s_b2, s_tmp, lane, z2);

    float dz2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dg[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);

    if (valid && row_w > 1e-4f) {
        if (head_id < 2) {
            float abs_err_sum = 0.0f, tgt_sum = 0.0f, pred_sum = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float sp = softplus_v5(z2[c]);
                float pred = sp * alb[c];
                float diff = pred - tgt[c];
                float inv_d = 1.0f / (pred * pred + 0.01f);
                row_loss += row_w * diff * diff * inv_d * (1.0f / 3.0f);
                float gc = (2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sigmoid_v5(z2[c]);
                dz2[c] = row_w * fminf(fmaxf(gc, -16.0f), 16.0f);
                abs_err_sum += fabsf(diff);
                tgt_sum += tgt[c];
                pred_sum += pred;
            }
            if ((head_id == 1 && r_s > 0.20f) || (head_id == 0 && r_s < 0.80f)) {
                float sig_p = softplus_v5(z2[3]);
                float u_tgt = fminf((abs_err_sum * 0.3333333f) / (tgt_sum * 0.3333333f + 0.08f), 3.0f);
                float du = fminf(fmaxf(sig_p - u_tgt, -4.0f), 4.0f);
                row_loss += 0.5f * row_w * du * du;
                dz2[3] = row_w * du * sigmoid_v5(z2[3]);
            }
            // Linear Path Guiding Probe on Head 0 s_a2 (zero backprop interference into s_gbuf!)
            if (head_id == 0 && has_wi && !blind_zero) {
                const half* row_a = s_a2 + lane * 48;
                float zg[4];
                for (int c = 0; c < 4; ++c) {
                    float acc = s_gb2[c];
                    for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), s_gw2[c * 48 + k], acc);
                    zg[c] = acc;
                }
                float gx = tanhf(zg[0]), gy = tanhf(zg[1]), gz = tanhf(zg[2]);
                float conf = sigmoid_v5(zg[3]);
                float wg = fminf(tgt_sum / (tgt_sum + pred_sum + 0.12f), 1.0f);
                float u_conf = fminf(1.35f * wg, 1.0f);
                dg[0] = 0.6f * wg * (gx - wi_gt.x) * fmaxf(1.0f - gx * gx, 0.02f);
                dg[1] = 0.6f * wg * (gy - wi_gt.y) * fmaxf(1.0f - gy * gy, 0.02f);
                dg[2] = 0.6f * wg * (gz - wi_gt.z) * fmaxf(1.0f - gz * gz, 0.02f);
                dg[3] = 0.4f * (conf - u_conf) * fmaxf(conf * (1.0f - conf), 0.02f);
            }
        } else {
            for (int c = 0; c < 3; ++c) {
                float p = sigmoid_v5(z2[c]);
                float y = fminf(fmaxf(tgt[c], 0.0f), 1.0f);
                float wt = (c == 0) ? 1.5f : 1.0f;
                dz2[c] = wt * (p - y);
                float err = fabsf(p - y);
                row_loss += wt * err * err;
            }
            float p_sun = sigmoid_v5(z2[0]);
            float y_sun = fminf(fmaxf(tgt[0], 0.0f), 1.0f);
            float sig_p = softplus_v5(z2[3]);
            float u_tgt = fminf(fabsf(p_sun - y_sun) * 2.0f, 2.0f);
            float du = fminf(fmaxf(sig_p - u_tgt, -3.0f), 3.0f);
            row_loss += 0.5f * du * du;
            dz2[3] = du * sigmoid_v5(z2[3]);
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
        if (lane == 0 && sb != 0.0f) atomicAdd(&g_mlp_out[V5_OFF_B2 + c], sb * inv_n);
    }
    for (int c = 0; c < 4; ++c) {
        float gw0 = 0.0f, gw1 = 0.0f;
        for (int r = 0; r < 32; ++r) {
            float dz_r = __shfl_sync(0xFFFFFFFFU, dz2[c], r);
            gw0 = fmaf(dz_r, __half2float(s_a2[r * 48 + lane]), gw0);
            if (lane < 16) gw1 = fmaf(dz_r, __half2float(s_a2[r * 48 + lane + 32]), gw1);
        }
        if (gw0 != 0.0f) atomicAdd(&g_mlp_out[V5_OFF_W2 + c * 48 + lane], gw0 * inv_n);
        if (lane < 16 && gw1 != 0.0f) atomicAdd(&g_mlp_out[V5_OFF_W2 + c * 48 + lane + 32], gw1 * inv_n);
    }

    if (head_id == 0) {
        float* g_guide_out = grads + V5_GUIDE_BASE;
        for (int c = 0; c < 4; ++c) {
            float sb = dg[c];
            for (int sh = 16; sh > 0; sh >>= 1) sb += __shfl_down_sync(0xFFFFFFFFU, sb, sh);
            if (lane == 0 && sb != 0.0f) atomicAdd(&g_guide_out[V5_GUIDE_B2_OFF + c], sb * inv_n);
        }
        for (int c = 0; c < 4; ++c) {
            float gw0 = 0.0f, gw1 = 0.0f;
            for (int r = 0; r < 32; ++r) {
                float dg_r = __shfl_sync(0xFFFFFFFFU, dg[c], r);
                gw0 = fmaf(dg_r, __half2float(s_a2[r * 48 + lane]), gw0);
                if (lane < 16) gw1 = fmaf(dg_r, __half2float(s_a2[r * 48 + lane + 32]), gw1);
            }
            if (gw0 != 0.0f) atomicAdd(&g_guide_out[V5_GUIDE_W2_OFF + c * 48 + lane], gw0 * inv_n);
            if (lane < 16 && gw1 != 0.0f) atomicAdd(&g_guide_out[V5_GUIDE_W2_OFF + c * 48 + lane + 32], gw1 * inv_n);
        }
    }

    for (int i = lane; i < V5_F16_PER_HEAD; i += 32) s_wt[i] = mlp_f16_nt[f16_off + i];
    __syncwarp();

    for (int layer = 1; layer >= 0; --layer) {
        half* s_ap = (layer == 1) ? s_a1 : s_a0;
        int off_w = (layer == 1) ? V5_OFF_W1 : V5_OFF_W0;
        int off_b = (layer == 1) ? V5_OFF_B1 : V5_OFF_B0;
        int f_off = layer * V5_F16_PER_MAT;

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
        int n_hf = (head_id < 2) ? (V5_SPATIAL_LVLS * V5_SPATIAL_F) : (V5_SHAD_LVLS * V5_SHAD_F);
        float gx[20];
        for (int k = 0; k < n_hf; ++k) gx[k] = __half2float(s_gbuf[lane * 48 + k]) * inv_n;
        hash_bwd_scatter_v5(gp, world_box, env, gx, grads, head_id, blind_zero, max_levels);
    }
}

// ---- Kernel 5: AdamW + EMA Update across all 801,328 V5 Parameters ----
extern "C" __global__ void hash_nbsrf_v5_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float ema_decay, int step_t
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V5_TOTAL_PARAMS) return;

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

    bool is_grid = (i < V5_GRID_END);
    float lr = is_grid ? lr_grid : lr_mlp;
    float wd = is_grid ? 2e-4f : 1e-4f;

    float p = params[i];
    p -= lr * (mhat / (sqrtf(vhat) + 1e-5f) + wd * p);
    if (!isfinite(p)) p = 0.0f;
    params[i] = p;

    float pe = params_ema[i];
    params_ema[i] = ema_decay * pe + (1.0f - ema_decay) * p;
}

// exp_040 OPT-4d / exp_040b OPT-5a/5b/6a: 256-thread exact-math WMMA lean helper reusing single-layer s_wt[2304]
// Total static SMEM = 30,352 B (31,136 B w/ guide) < 32 KB so 64 KB SMEM / 64 KB L1 fits 2 blocks/SM (2.28x L1 vs 100 KB SMEM)!
__inline__ __device__ void run_v5_head_wmma_256_lean(
    half* s_wt, half* s_a, float* s_b0, float* s_b1,
    float* s_w2, float* s_b2, const float* gp, const half* ft,
    int tid, int wid, int lane, float* z_out,
    const float* guide_p = nullptr, float* s_gw2 = nullptr, float* s_gb2 = nullptr, float* zg_out = nullptr
) {
    half* w_a = s_a + wid * (32 * 48);
    if (tid < 48) {
        s_b0[tid] = __ldg(&gp[V5_OFF_B0 + tid]);
        s_b1[tid] = __ldg(&gp[V5_OFF_B1 + tid]);
    }
    if (tid < 192) {
        s_w2[tid] = __ldg(&gp[V5_OFF_W2 + tid]);
        if (guide_p != nullptr) s_gw2[tid] = __ldg(&guide_p[V5_GUIDE_W2_OFF + tid]);
    }
    if (tid < 4) {
        s_b2[tid] = __ldg(&gp[V5_OFF_B2 + tid]);
        if (guide_p != nullptr) s_gb2[tid] = __ldg(&guide_p[V5_GUIDE_B2_OFF + tid]);
    }

    for (int layer = 0; layer < 2; ++layer) {
        const half* ft_l = ft + layer * V5_F16_PER_MAT;
        for (int i = tid; i < V5_F16_PER_MAT; i += 256) s_wt[i] = __ldg(&ft_l[i]);
        __syncthreads();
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
                    wmma::load_matrix_sync(fb, s_wt + bk * 16 * 48 + bo * 16, 48);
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
        __syncthreads();
    }

    const half* row_a = w_a + lane * 48;
    for (int c = 0; c < V5_OUT_DIM; ++c) {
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
    __syncthreads();
}

extern "C" __global__ void hash_nbsrf_v5_eval_cv_bounce_fast_kernel(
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
    __shared__ alignas(16) half s_wt[2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int idx = blockIdx.x * 256 + tid;
    int n_act = min(*cv_count, max_q);

    bool valid = (idx < n_act);
    unsigned int pk = valid ? (unsigned int)__ldg(&cv_pix_kind[idx]) : 0U;
    if (valid && (__ldg(&q_geom_soa[15 * max_q + idx]) < 0.5f || (pk & 0x80000000U) == 0U)) valid = false;

    if (!__syncthreads_or(valid ? 1 : 0)) return;

    float geom[15];
    float g20[20];
    float nxb = 0.0f, nyb = 0.0f, nzb = 0.0f;
    float sf = 0.0f, wd = 0.0f;
    float3 da = make_float3(1.0f, 1.0f, 1.0f), sa = make_float3(1.0f, 1.0f, 1.0f);
    if (valid) {
        #pragma unroll
        for (int k = 0; k < 15; ++k) geom[k] = __ldg(&q_geom_soa[k * max_q + idx]);
        sf = fminf(fmaxf(geom[13], 0.0f), 0.96f);
        wd = 1.0f - sf;
        nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);
        if (!blind_zero) {
            lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, geom[6], geom[7], geom[8], g20);
        }
        unsigned int da_pk = __float_as_uint(__ldg(&q_thru_soa[3 * max_q + idx]));
        unsigned int sa_pk = __float_as_uint(__ldg(&q_thru_soa[4 * max_q + idx]));
        da = (da_pk != 0U) ? unpack_rgb8_v5(da_pk) : make_float3(geom[9], geom[10], geom[11]);
        sa = (sa_pk != 0U) ? unpack_rgb8_v5(sa_pk) : make_float3(geom[9], geom[10], geom[11]);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;

    bool need_diff = (valid && wd > 0.02f);
    if (__syncthreads_or(need_diff ? 1 : 0)) {
        if (need_diff) {
            float gd[15];
            #pragma unroll
            for (int k = 0; k < 15; ++k) gd[k] = geom[k];
            gd[9] = da.x * wd; gd[10] = da.y * wd; gd[11] = da.z * wd;
            float xd[48];
            pack_diff_48_v5(g20, gd, nxb, nyb, nzb, xd, blind_zero);
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zd[4];
        run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V5_F16_PER_HEAD, tid, wid, lane, zd);
        if (need_diff) {
            float a0 = blind_zero ? wd : (da.x * wd), a1 = blind_zero ? wd : (da.y * wd), a2 = blind_zero ? wd : (da.z * wd);
            r0 += softplus_v5(zd[0]) * a0;
            r1 += softplus_v5(zd[1]) * a1;
            r2 += softplus_v5(zd[2]) * a2;
        }
    }

    bool need_spec = (valid && sf > 0.06f);
    if (__syncthreads_or(need_spec ? 1 : 0)) {
        if (need_spec) {
            float gs[15];
            #pragma unroll
            for (int k = 0; k < 15; ++k) gs[k] = geom[k];
            gs[9] = sa.x * sf; gs[10] = sa.y * sf; gs[11] = sa.z * sf;
            float xs[48];
            pack_spec_48_v5(g20, gs, nxb, nyb, nzb, xs, blind_zero);
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zs[4];
        run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V5_F16_PER_HEAD, tid, wid, lane, zs);
        if (need_spec) {
            float s0 = blind_zero ? sf : (sa.x * sf), s1 = blind_zero ? sf : (sa.y * sf), s2 = blind_zero ? sf : (sa.z * sf);
            r0 += softplus_v5(zs[0]) * s0;
            r1 += softplus_v5(zs[1]) * s1;
            r2 += softplus_v5(zs[2]) * s2;
        }
    }

    if (valid) {
        int dst = (int)(pk & 0x07FFFFFFU);
        bool is_spec = ((pk & 0x40000000U) != 0U);
        float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
        float4 cur = dst_buf[dst];
        dst_buf[dst] = make_float4(
            cur.x + __ldg(&q_thru_soa[0 * max_q + idx]) * r0,
            cur.y + __ldg(&q_thru_soa[1 * max_q + idx]) * r1,
            cur.z + __ldg(&q_thru_soa[2 * max_q + idx]) * r2,
            cur.w
        );
    }
}

// exp_040b OPT-5a: FP16 WMMA bounce-tail eval (replaces scalar FP32 384B-spill eval_tail_kernel: 1.0ms -> ~0.12ms!)
extern "C" __global__ void hash_nbsrf_v5_eval_tail_fast_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ tail_aux,
    const float* __restrict__ params_ema,
    const half*  __restrict__ mlp_ema_f16_t,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half s_wt[2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int idx = blockIdx.x * 256 + tid;

    bool valid = (idx < N);
    const float* gp = valid ? (geom + idx * V5_QUERY_STRIDE) : nullptr;
    if (valid && __ldg(&gp[15]) < 0.5f) {
        tail_raw3[idx * 3 + 0] = 0.0f;
        tail_raw3[idx * 3 + 1] = 0.0f;
        tail_raw3[idx * 3 + 2] = 0.0f;
        valid = false;
    }
    if (!__syncthreads_or(valid ? 1 : 0)) return;

    float g_loc[15];
    float g20[20];
    float nxb = 0.0f, nyb = 0.0f, nzb = 0.0f;
    float sf = 0.0f, wd = 0.0f;
    float3 da = make_float3(1.0f, 1.0f, 1.0f), sa = make_float3(1.0f, 1.0f, 1.0f);
    if (valid) {
        #pragma unroll
        for (int k = 0; k < 15; ++k) g_loc[k] = __ldg(&gp[k]);
        nxb = fminf(fmaxf((g_loc[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        nyb = fminf(fmaxf((g_loc[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        nzb = fminf(fmaxf((g_loc[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);
        if (!blind_zero) lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, g_loc[6], g_loc[7], g_loc[8], g20);
        sf = fminf(fmaxf(g_loc[13], 0.0f), 0.96f);
        wd = 1.0f - sf;
        da = (tail_aux != nullptr && !blind_zero) ? unpack_rgb8_v5(__float_as_uint(__ldg(&tail_aux[idx * 2 + 0]))) : make_float3(g_loc[9], g_loc[10], g_loc[11]);
        sa = (tail_aux != nullptr && !blind_zero) ? unpack_rgb8_v5(__float_as_uint(__ldg(&tail_aux[idx * 2 + 1]))) : make_float3(g_loc[9], g_loc[10], g_loc[11]);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;

    bool need_diff = (valid && wd > 0.02f);
    if (__syncthreads_or(need_diff ? 1 : 0)) {
        if (need_diff) {
            float gtmp[15];
            #pragma unroll
            for (int k = 0; k < 15; ++k) gtmp[k] = g_loc[k];
            gtmp[9] = da.x * wd; gtmp[10] = da.y * wd; gtmp[11] = da.z * wd;
            float xd[48];
            pack_diff_48_v5(g20, gtmp, nxb, nyb, nzb, xd, blind_zero);
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zd[4];
        run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V5_F16_PER_HEAD, tid, wid, lane, zd);
        if (need_diff) {
            float a0 = blind_zero ? 1.0f : (da.x * wd), a1 = blind_zero ? 1.0f : (da.y * wd), a2 = blind_zero ? 1.0f : (da.z * wd);
            r0 += softplus_v5(zd[0]) * a0;
            r1 += softplus_v5(zd[1]) * a1;
            r2 += softplus_v5(zd[2]) * a2;
        }
    }

    bool need_spec = (valid && sf > 0.06f);
    if (__syncthreads_or(need_spec ? 1 : 0)) {
        if (need_spec) {
            float gtmp[15];
            #pragma unroll
            for (int k = 0; k < 15; ++k) gtmp[k] = g_loc[k];
            gtmp[9] = sa.x * sf; gtmp[10] = sa.y * sf; gtmp[11] = sa.z * sf;
            float xs[48];
            pack_spec_48_v5(g20, gtmp, nxb, nyb, nzb, xs, blind_zero);
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zs[4];
        run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V5_F16_PER_HEAD, tid, wid, lane, zs);
        if (need_spec) {
            float s0 = blind_zero ? 1.0f : (sa.x * sf), s1 = blind_zero ? 1.0f : (sa.y * sf), s2 = blind_zero ? 1.0f : (sa.z * sf);
            r0 += softplus_v5(zs[0]) * s0;
            r1 += softplus_v5(zs[1]) * s1;
            r2 += softplus_v5(zs[2]) * s2;
        }
    }

    if (valid) {
        auto inv_sp = [](float y) -> float {
            float c = fmaxf(y, 1e-4f);
            return (c > 16.0f) ? c : logf(fmaxf(expm1f(c), 1e-5f));
        };
        tail_raw3[idx * 3 + 0] = inv_sp(r0);
        tail_raw3[idx * 3 + 1] = inv_sp(r1);
        tail_raw3[idx * 3 + 2] = inv_sp(r2);
    }
}

// exp_040b OPT-5b: Primary eval reusing single-layer s_wt[2304] (31,136 B SMEM < 32 KB -> 2 blocks/SM + 64 KB L1!)
extern "C" __global__ void hash_nbsrf_v5_eval_primary_fast_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const half*   __restrict__ mlp_ema_f16_t,
    const float*  __restrict__ world_box,
    const float*  __restrict__ env,
    float4* __restrict__ diff_pred_unc,
    float4* __restrict__ spec_pred_unc,
    float4* __restrict__ shad_pred_unc,
    float4* __restrict__ guide_pred,
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels, int use_shadow_head
) {
    __shared__ alignas(16) half s_wt[2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4], s_gw2[192], s_gb2[4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int pix = blockIdx.x * 256 + tid;
    int total = W * H;
    bool valid = (pix < total);

    float4 pt = valid ? __ldg(&g_pos_t[pix]) : make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    bool hit = valid && (pt.w >= 0.0f);
    if (!__syncthreads_or(hit ? 1 : 0)) {
        if (valid) {
            diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            guide_pred[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        }
        return;
    }

    float4 nr = hit ? __ldg(&g_norm_r[pix]) : make_float4(0.0f, 1.0f, 0.0f, 1.0f);
    float4 da = hit ? __ldg(&g_diff_alb[pix]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sa = hit ? __ldg(&g_spec_alb[pix]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
        lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, g20);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;

    bool need_diff = (hit && wd > 0.02f);
    if (__syncthreads_or(need_diff ? 1 : 0)) {
        if (need_diff) {
            geom[9] = da.x * wd; geom[10] = da.y * wd; geom[11] = da.z * wd;
            float xd[48];
            pack_diff_48_v5(g20, geom, nxb, nyb, nzb, xd, blind_zero);
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zd[4], zg[4];
        run_v5_head_wmma_256_lean(
            s_wt, s_a, s_b0, s_b1, s_w2, s_b2,
            params_ema + V5_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V5_F16_PER_HEAD,
            tid, wid, lane, zd,
            params_ema + V5_GUIDE_BASE, s_gw2, s_gb2, zg
        );
        if (need_diff) {
            float a0 = blind_zero ? 1.0f : (da.x * wd);
            float a1 = blind_zero ? 1.0f : (da.y * wd);
            float a2 = blind_zero ? 1.0f : (da.z * wd);
            diff_pred_unc[pix] = make_float4(softplus_v5(zd[0]) * a0, softplus_v5(zd[1]) * a1, softplus_v5(zd[2]) * a2, softplus_v5(zd[3]));
            float gx = blind_zero ? nr.x : tanhf(zg[0]);
            float gy = blind_zero ? nr.y : tanhf(zg[1]);
            float gz = blind_zero ? nr.z : tanhf(zg[2]);
            float gconf = blind_zero ? 0.0f : sigmoid_v5(zg[3]);
            guide_pred[pix] = make_float4(gx, gy, gz, gconf);
        } else if (valid) {
            diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            guide_pred[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else if (valid) {
        diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        guide_pred[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    bool need_spec = (hit && sf > 0.04f);
    if (__syncthreads_or(need_spec ? 1 : 0)) {
        if (need_spec) {
            geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
            float xs[48];
            pack_spec_48_v5(g20, geom, nxb, nyb, nzb, xs, blind_zero);
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
        } else {
            #pragma unroll
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zs[4];
        run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V5_F16_PER_HEAD, tid, wid, lane, zs);
        if (need_spec) {
            float s0 = blind_zero ? 1.0f : (sa.x * sf);
            float s1 = blind_zero ? 1.0f : (sa.y * sf);
            float s2 = blind_zero ? 1.0f : (sa.z * sf);
            spec_pred_unc[pix] = make_float4(softplus_v5(zs[0]) * s0, softplus_v5(zs[1]) * s1, softplus_v5(zs[2]) * s2, softplus_v5(zs[3]));
        } else if (valid) {
            spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else if (valid) {
        spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    bool has_sun = ((env[4] + env[5] + env[6]) > 1e-4f);
    if (!has_sun || use_shadow_head == 0) {
        if (valid) shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        return;
    }

    if (hit) {
        float s8[8];
        if (!blind_zero) {
            lookup_shad_f2_v5(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, env[0], env[1], env[2], s8);
        }
        float xv[48];
        pack_shad_48_v5(s8, geom, env, nxb, nyb, nzb, xv, blind_zero);
        #pragma unroll
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xv[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zv[4];
    run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SHAD_BASE, mlp_ema_f16_t + 2 * V5_F16_PER_HEAD, tid, wid, lane, zv);
    if (hit) {
        shad_pred_unc[pix] = make_float4(sigmoid_v5(zv[0]), sigmoid_v5(zv[1]), sigmoid_v5(zv[2]), softplus_v5(zv[3]));
    } else if (valid) {
        shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    }
}

// exp_040b OPT-6a: Alternating checkerboard primary eval (2x fewer queries; copies to geometry-matched horizontal neighbor, zeros disjoint edges!)
extern "C" __global__ void hash_nbsrf_v5_eval_primary_checker_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const half*   __restrict__ mlp_ema_f16_t,
    const float*  __restrict__ world_box,
    const float*  __restrict__ env,
    float4* __restrict__ diff_pred_unc,
    float4* __restrict__ spec_pred_unc,
    float4* __restrict__ shad_pred_unc,
    float4* __restrict__ guide_pred,
    float cx, float cy, float cz,
    int W, int H, int blind_zero, int max_levels, int use_shadow_head, int parity
) {
    __shared__ alignas(16) half s_wt[2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[192], s_b2[4], s_gw2[192], s_gb2[4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int half_w = W >> 1;
    int pidx = blockIdx.x * 256 + tid;
    int half_total = half_w * H;
    bool valid = (pidx < half_total);
    int py = valid ? (pidx / half_w) : 0;
    int px = valid ? (((pidx - py * half_w) << 1) + ((py & 1) ^ parity)) : 0;
    int pix = py * W + px;
    int pix_n = py * W + (px ^ 1);

    float4 pt = valid ? __ldg(&g_pos_t[pix]) : make_float4(0.0f, 0.0f, 0.0f, -1.0f);
    bool hit = valid && (pt.w >= 0.0f);
    float4 nr = hit ? __ldg(&g_norm_r[pix]) : make_float4(0.0f, 1.0f, 0.0f, 1.0f);
    bool copy_ok = false;
    if (valid && (px ^ 1) < W) {
        float4 pt_n = __ldg(&g_pos_t[pix_n]);
        if (hit && pt_n.w >= 0.0f) {
            float4 nr_n = __ldg(&g_norm_r[pix_n]);
            copy_ok = (fabsf(pt_n.w - pt.w) <= 0.08f * fmaxf(pt.w, 0.25f))
                && ((nr.x * nr_n.x + nr.y * nr_n.y + nr.z * nr_n.z) > 0.85f);
        }
    }

    float4 d_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 g_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s_out = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sh_out = make_float4(1.0f, 1.0f, 1.0f, 0.0f);

    if (__syncthreads_or(hit ? 1 : 0)) {
        float4 da = hit ? __ldg(&g_diff_alb[pix]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sa = hit ? __ldg(&g_spec_alb[pix]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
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
            lookup_spatial_f4_v5(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, g20);
        }

        half* my_a = s_a + wid * (32 * 48) + lane * 48;
        bool need_diff = (hit && wd > 0.02f);
        if (__syncthreads_or(need_diff ? 1 : 0)) {
            if (need_diff) {
                geom[9] = da.x * wd; geom[10] = da.y * wd; geom[11] = da.z * wd;
                float xd[48];
                pack_diff_48_v5(g20, geom, nxb, nyb, nzb, xd, blind_zero);
                #pragma unroll
                for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
            } else {
                #pragma unroll
                for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
            }
            float zd[4], zg[4];
            run_v5_head_wmma_256_lean(
                s_wt, s_a, s_b0, s_b1, s_w2, s_b2,
                params_ema + V5_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V5_F16_PER_HEAD,
                tid, wid, lane, zd,
                params_ema + V5_GUIDE_BASE, s_gw2, s_gb2, zg
            );
            if (need_diff) {
                float a0 = blind_zero ? 1.0f : (da.x * wd), a1 = blind_zero ? 1.0f : (da.y * wd), a2 = blind_zero ? 1.0f : (da.z * wd);
                d_out = make_float4(softplus_v5(zd[0]) * a0, softplus_v5(zd[1]) * a1, softplus_v5(zd[2]) * a2, softplus_v5(zd[3]));
                g_out = make_float4(blind_zero ? nr.x : tanhf(zg[0]), blind_zero ? nr.y : tanhf(zg[1]), blind_zero ? nr.z : tanhf(zg[2]), blind_zero ? 0.0f : sigmoid_v5(zg[3]));
            }
        }

        bool need_spec = (hit && sf > 0.04f);
        if (__syncthreads_or(need_spec ? 1 : 0)) {
            if (need_spec) {
                geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
                float xs[48];
                pack_spec_48_v5(g20, geom, nxb, nyb, nzb, xs, blind_zero);
                #pragma unroll
                for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
            } else {
                #pragma unroll
                for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
            }
            float zs[4];
            run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V5_F16_PER_HEAD, tid, wid, lane, zs);
            if (need_spec) {
                float s0 = blind_zero ? 1.0f : (sa.x * sf), s1 = blind_zero ? 1.0f : (sa.y * sf), s2 = blind_zero ? 1.0f : (sa.z * sf);
                s_out = make_float4(softplus_v5(zs[0]) * s0, softplus_v5(zs[1]) * s1, softplus_v5(zs[2]) * s2, softplus_v5(zs[3]));
            }
        }

        bool has_sun = ((env[4] + env[5] + env[6]) > 1e-4f);
        if (has_sun && use_shadow_head != 0) {
            if (hit) {
                float s8[8];
                if (!blind_zero) lookup_shad_f2_v5(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, env[0], env[1], env[2], s8);
                float xv[48];
                pack_shad_48_v5(s8, geom, env, nxb, nyb, nzb, xv, blind_zero);
                #pragma unroll
                for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xv[k]);
            } else {
                #pragma unroll
                for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
            }
            float zv[4];
            run_v5_head_wmma_256_lean(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V5_HEAD_SHAD_BASE, mlp_ema_f16_t + 2 * V5_F16_PER_HEAD, tid, wid, lane, zv);
            if (hit) sh_out = make_float4(sigmoid_v5(zv[0]), sigmoid_v5(zv[1]), sigmoid_v5(zv[2]), softplus_v5(zv[3]));
        }
    }

    if (valid) {
        diff_pred_unc[pix] = d_out;
        spec_pred_unc[pix] = s_out;
        guide_pred[pix] = g_out;
        shad_pred_unc[pix] = sh_out;
        if ((px ^ 1) < W) {
            diff_pred_unc[pix_n] = copy_ok ? d_out : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            spec_pred_unc[pix_n] = copy_ok ? s_out : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            guide_pred[pix_n] = copy_ok ? g_out : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            shad_pred_unc[pix_n] = copy_ok ? sh_out : make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        }
    }
}
