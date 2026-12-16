// N-BSRF 4.0 (Self-Reliant Neural Engine):
// 48-Wide Triple-Head FP16 WMMA Architecture with:
//   - Demodulated Incoming NIRC Irradiance (exact da / sa separation) + Textured Scene Proxy L_scene
//   - Cone-Prefiltered Spatial Hash Lookup (Neural Cone Radiosity style) for smooth glossy lobes
//   - Neural Reflection Hit-Distance (d_hit) + Single-Query Mirror Warping (NeRF-Casting proxy)
//   - Signed Sun Blocker Distance (d_occ_norm), Area Light Visibility (V_area), + Camera-Frustum Near Grid
//
// Parameter Layout (834,488 total FP32 parameters, ~3.18 MB VRAM -> L2-resident on RTX 3060):
//   [0       .. 655,360)  : SPATIAL_GRID (5 levels: 16..256, T=32768, F=4, float4 aligned -> 20 dims)
//   [655,360 .. 786,432)  : SHAD_GRID    (4 levels: 32..256, T=16384, F=2, float2 aligned -> 8 dims)
//   [786,432 .. 819,200)  : FRUSTUM_GRID (1 level near-camera frustum hash: T=16384, F=2 -> 2 dims)
//   [819,200 .. 824,296)  : Head 0 MLP_diff (48->48->48->8, 5,096 params: I_diff[3], sig_d, L_scene[3], rsv)
//   [824,296 .. 829,392)  : Head 1 MLP_spec (48->48->48->8, 5,096 params: I_spec[3], sig_s, log1p_dhit, sig_dhit)
//   [829,392 .. 834,488)  : Head 2 MLP_shad (48->48->48->8, 5,096 params: V_sun, d_occ_norm, AO, sig_shad, V_area, sig_area)

#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

#define V4_QUERY_STRIDE 16
#define V4_SPATIAL_HASH_SIZE 32768
#define V4_SPATIAL_HASH_MASK 32767
#define V4_SPATIAL_F 4
#define V4_SPATIAL_LVLS 5
#define V4_SPATIAL_LVL_PARAMS (V4_SPATIAL_HASH_SIZE * V4_SPATIAL_F) // 131072
#define V4_SPATIAL_GRID_BASE 0
#define V4_SPATIAL_GRID_PARAMS (V4_SPATIAL_LVLS * V4_SPATIAL_LVL_PARAMS) // 655360

#define V4_SHAD_HASH_SIZE 16384
#define V4_SHAD_HASH_MASK 16383
#define V4_SHAD_F 2
#define V4_SHAD_LVLS 4
#define V4_SHAD_LVL_PARAMS (V4_SHAD_HASH_SIZE * V4_SHAD_F) // 32768
#define V4_SHAD_GRID_BASE V4_SPATIAL_GRID_PARAMS            // 655360
#define V4_SHAD_GRID_PARAMS (V4_SHAD_LVLS * V4_SHAD_LVL_PARAMS) // 131072

#define V4_FRUSTUM_HASH_SIZE 16384
#define V4_FRUSTUM_HASH_MASK 16383
#define V4_FRUSTUM_F 2
#define V4_FRUSTUM_GRID_BASE (V4_SHAD_GRID_BASE + V4_SHAD_GRID_PARAMS) // 786432
#define V4_FRUSTUM_GRID_PARAMS (V4_FRUSTUM_HASH_SIZE * V4_FRUSTUM_F)    // 32768

#define V4_GRID_END (V4_FRUSTUM_GRID_BASE + V4_FRUSTUM_GRID_PARAMS) // 819200

#define V4_IN_DIM 48
#define V4_H_DIM 48
#define V4_OUT_DIM 8

#define V4_OFF_W0 0
#define V4_OFF_B0 2304
#define V4_OFF_W1 2352
#define V4_OFF_B1 4656
#define V4_OFF_W2 4704
#define V4_OFF_B2 5088
#define V4_MLP_PARAMS 5096

#define V4_HEAD_DIFF_BASE V4_GRID_END                           // 819200
#define V4_HEAD_SPEC_BASE (V4_HEAD_DIFF_BASE + V4_MLP_PARAMS)   // 824296
#define V4_HEAD_SHAD_BASE (V4_HEAD_SPEC_BASE + V4_MLP_PARAMS)   // 829392
#define V4_TOTAL_PARAMS   (V4_HEAD_SHAD_BASE + V4_MLP_PARAMS)   // 834488

#define V4_F16_PER_MAT 2304
#define V4_F16_PER_HEAD 4608
#define V4_F16_WEIGHTS (3 * V4_F16_PER_HEAD) // 13824

__constant__ int V4_RES_5[5] = {16, 32, 64, 128, 256};
__constant__ int V4_SHAD_RES_4[4] = {32, 64, 128, 256};
__constant__ float V4_CONE_K[5] = {0.0f, 0.25f, 1.0f, 3.2f, 9.0f};

__inline__ __device__ float softplus_v4(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float sigmoid_v4(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ float3 unpack_rgb8_v4(unsigned int p) {
    return make_float3(
        (float)(p & 0xFFU) * (1.0f / 255.0f),
        (float)((p >> 8) & 0xFFU) * (1.0f / 255.0f),
        (float)((p >> 16) & 0xFFU) * (1.0f / 255.0f)
    );
}

__inline__ __device__ float3 unpack_logrgb8_v4(unsigned int p) {
    const float sc = 4.5f / 255.0f;
    return make_float3(
        expm1f((float)(p & 0xFFU) * sc),
        expm1f((float)((p >> 8) & 0xFFU) * sc),
        expm1f((float)((p >> 16) & 0xFFU) * sc)
    );
}

__inline__ __device__ unsigned int hash_slot_v4(int lvl, int res, int mask, int ix, int iy, int iz) {
    if (lvl <= 1) {
        return (unsigned int)(((iz * res + iy) * res + ix) & mask);
    }
    unsigned int h = ((unsigned int)ix) ^ ((unsigned int)iy * 2654435761U) ^ ((unsigned int)iz * 805459861U);
    return h & (unsigned int)mask;
}

__device__ void lookup_spatial_f4_v4(
    const float* __restrict__ params,
    int max_lvls,
    float nxb, float nyb, float nzb,
    float nrx, float nry, float nrz,
    float rough_cone,
    float* out_f20
) {
    const float* grid_base = params + V4_SPATIAL_GRID_BASE;
    float r2 = rough_cone * rough_cone;
    for (int lvl = 0; lvl < V4_SPATIAL_LVLS; ++lvl) {
        if (lvl >= max_lvls) {
            out_f20[lvl * 4 + 0] = 0.0f;
            out_f20[lvl * 4 + 1] = 0.0f;
            out_f20[lvl * 4 + 2] = 0.0f;
            out_f20[lvl * 4 + 3] = 0.0f;
            continue;
        }
        float cw = (rough_cone > 1e-4f) ? expf(-V4_CONE_K[lvl] * r2) : 1.0f;
        int res = V4_RES_5[lvl];
        float nb = (lvl <= 2) ? (0.34f / (float)res) : (0.11f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * nb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb, 0.0f), 0.99999f);

        const float4* tbl4 = (const float4*)(grid_base + lvl * V4_SPATIAL_LVL_PARAMS);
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
                    unsigned int slot = hash_slot_v4(lvl, res, V4_SPATIAL_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
                    float4 pv = __ldg(&tbl4[slot]);
                    acc.x = fmaf(w, pv.x, acc.x);
                    acc.y = fmaf(w, pv.y, acc.y);
                    acc.z = fmaf(w, pv.z, acc.z);
                    acc.w = fmaf(w, pv.w, acc.w);
                }
            }
        }
        out_f20[lvl * 4 + 0] = acc.x * cw;
        out_f20[lvl * 4 + 1] = acc.y * cw;
        out_f20[lvl * 4 + 2] = acc.z * cw;
        out_f20[lvl * 4 + 3] = acc.w * cw;
    }
}

__inline__ __device__ bool project_frustum_v4(
    float px, float py, float pz,
    const float* __restrict__ cam_frustum, // [cx,cy,cz, fx,fy,fz, rx,ry,rz, ux,uy,uz]
    float* fx_out, float* fy_out, float* fz_out
) {
    if (cam_frustum == nullptr) return false;
    float dx = px - cam_frustum[0], dy = py - cam_frustum[1], dz = pz - cam_frustum[2];
    float f0 = cam_frustum[3], f1 = cam_frustum[4], f2 = cam_frustum[5];
    float r0 = cam_frustum[6], r1 = cam_frustum[7], r2 = cam_frustum[8];
    float u0 = cam_frustum[9], u1 = cam_frustum[10], u2 = cam_frustum[11];
    float f2l = f0 * f0 + f1 * f1 + f2 * f2;
    float r2l = fmaxf(r0 * r0 + r1 * r1 + r2 * r2, 1e-8f);
    float u2l = fmaxf(u0 * u0 + u1 * u1 + u2 * u2, 1e-8f);
    float depth = (dx * f0 + dy * f1 + dz * f2) * rsqrtf(fmaxf(f2l, 1e-8f));
    if (depth <= 0.04f) return false;
    float px_ndc = ((dx * r0 + dy * r1 + dz * r2) / r2l) * sqrtf(fmaxf(f2l, 1e-8f)) / depth;
    float py_ndc = ((dx * u0 + dy * u1 + dz * u2) / u2l) * sqrtf(fmaxf(f2l, 1e-8f)) / depth;
    if (fabsf(px_ndc) > 1.05f || fabsf(py_ndc) > 1.05f) return false;
    *fx_out = fminf(fmaxf(px_ndc * 0.5f + 0.5f, 0.0f), 0.99999f);
    *fy_out = fminf(fmaxf(0.5f - py_ndc * 0.5f, 0.0f), 0.99999f);
    *fz_out = fminf(fmaxf(log2f(1.0f + depth) * 0.16f, 0.0f), 0.99999f);
    return true;
}

__device__ void lookup_shad_v4(
    const float* __restrict__ params,
    int max_lvls,
    float nxb, float nyb, float nzb,
    float nrx, float nry, float nrz,
    float sun_ox, float sun_oy, float sun_oz,
    float px, float py, float pz,
    const float* __restrict__ cam_frustum,
    float* out_f8,
    float* out_f2_frustum
) {
    const float* grid_base = params + V4_SHAD_GRID_BASE;
    for (int lvl = 0; lvl < V4_SHAD_LVLS; ++lvl) {
        if (lvl >= max_lvls) {
            out_f8[lvl * 2 + 0] = 0.0f;
            out_f8[lvl * 2 + 1] = 0.0f;
            continue;
        }
        int res = V4_SHAD_RES_4[lvl];
        float nb = (lvl <= 1) ? (0.30f / (float)res) : (0.10f / (float)res);
        float sb = (lvl <= 2) ? (0.06f / (float)res) : 0.0f;
        float nx = fminf(fmaxf(nxb + nrx * nb + sun_ox * sb, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * nb + sun_oy * sb, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * nb + sun_oz * sb, 0.0f), 0.99999f);

        const float2* tbl2 = (const float2*)(grid_base + lvl * V4_SHAD_LVL_PARAMS);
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
                    unsigned int slot = hash_slot_v4(lvl, res, V4_SHAD_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&tbl2[slot]);
                    acc.x = fmaf(w, pv.x, acc.x);
                    acc.y = fmaf(w, pv.y, acc.y);
                }
            }
        }
        out_f8[lvl * 2 + 0] = acc.x;
        out_f8[lvl * 2 + 1] = acc.y;
    }

    float fx_f, fy_f, fz_f;
    if (project_frustum_v4(px, py, pz, cam_frustum, &fx_f, &fy_f, &fz_f)) {
        const float2* ftbl = (const float2*)(params + V4_FRUSTUM_GRID_BASE);
        const int rx = 160, ry = 90, rz = 48;
        float ux = fx_f * (float)(rx - 1), uy = fy_f * (float)(ry - 1), uz = fz_f * (float)(rz - 1);
        int x0 = max(0, min((int)floorf(ux), rx - 2));
        int y0 = max(0, min((int)floorf(uy), ry - 2));
        int z0 = max(0, min((int)floorf(uz), rz - 2));
        float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        float2 acc = make_float2(0.0f, 0.0f);
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                float wyz = wy[dy] * wz[dz];
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wyz;
                    unsigned int slot = hash_slot_v4(3, rx, V4_FRUSTUM_HASH_MASK, x0 + dx, y0 + dy, z0 + dz);
                    float2 pv = __ldg(&ftbl[slot]);
                    acc.x = fmaf(w, pv.x, acc.x);
                    acc.y = fmaf(w, pv.y, acc.y);
                }
            }
        }
        out_f2_frustum[0] = acc.x;
        out_f2_frustum[1] = acc.y;
    } else {
        out_f2_frustum[0] = 0.0f;
        out_f2_frustum[1] = 0.0f;
    }
}

__inline__ __device__ void pack_diff_48_v4(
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
    out_enc[29] = cx; out_enc[30] = cy; out_enc[31] = cz;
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

__inline__ __device__ void pack_spec_48_v4(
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
    float av = fminf(fmaxf(ndwo, 0.0f), 1.0f);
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

__inline__ __device__ void pack_shad_48_v4(
    const float* s8, const float* f2, const float* geom, const float* env,
    float nxb, float nyb, float nzb, float* out_enc, int blind_zero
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

    out_enc[8] = nrx; out_enc[9] = nry; out_enc[10] = nrz;
    out_enc[11] = fmaxf(0.0f, nrx); out_enc[12] = fmaxf(0.0f, -nrx);
    out_enc[13] = fmaxf(0.0f, nry); out_enc[14] = fmaxf(0.0f, -nry);
    out_enc[15] = fmaxf(0.0f, nrz); out_enc[16] = fmaxf(0.0f, -nrz);
    out_enc[17] = cx; out_enc[18] = cy; out_enc[19] = cz;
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
    out_enc[45] = f2[0];
    out_enc[46] = f2[1];
    out_enc[47] = 1.0f;
}

__device__ void hash_bwd_scatter_v4(
    const float* geom, const float* world_box, const float* env, const float* cam_frustum,
    const float* grad_enc, const float* grad_frustum, float* grad_all,
    int head_id, float rough_cone, int blind_zero, int max_levels
) {
    if (blind_zero) return;
    float nrx = geom[6], nry = geom[7], nrz = geom[8];
    float nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
    float nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
    float nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

    if (head_id < 2) {
        int cap = min(max_levels, V4_SPATIAL_LVLS);
        float r2 = rough_cone * rough_cone;
        for (int lvl = 0; lvl < cap; ++lvl) {
            float cw = (rough_cone > 1e-4f) ? expf(-V4_CONE_K[lvl] * r2) : 1.0f;
            int res = V4_RES_5[lvl];
            float nb = (lvl <= 2) ? (0.34f / (float)res) : (0.11f / (float)res);
            float nx = fminf(fmaxf(nxb + nrx * nb, 0.0f), 0.99999f);
            float ny = fminf(fmaxf(nyb + nry * nb, 0.0f), 0.99999f);
            float nz = fminf(fmaxf(nzb + nrz * nb, 0.0f), 0.99999f);

            float* g_tbl = grad_all + V4_SPATIAL_GRID_BASE + lvl * V4_SPATIAL_LVL_PARAMS;
            float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
            int x0 = max(0, min((int)floorf(ux), res - 2));
            int y0 = max(0, min((int)floorf(uy), res - 2));
            int z0 = max(0, min((int)floorf(uz), res - 2));
            float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
            float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
            float ge0 = grad_enc[lvl * 4 + 0] * cw, ge1 = grad_enc[lvl * 4 + 1] * cw;
            float ge2 = grad_enc[lvl * 4 + 2] * cw, ge3 = grad_enc[lvl * 4 + 3] * cw;
            for (int dz = 0; dz < 2; ++dz) {
                for (int dy = 0; dy < 2; ++dy) {
                    float wyz = wy[dy] * wz[dz];
                    for (int dx = 0; dx < 2; ++dx) {
                        float w = wx[dx] * wyz;
                        unsigned int base = hash_slot_v4(lvl, res, V4_SPATIAL_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 4U;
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
        int cap = min(max_levels, V4_SHAD_LVLS);
        for (int lvl = 0; lvl < cap; ++lvl) {
            int res = V4_SHAD_RES_4[lvl];
            float nb = (lvl <= 1) ? (0.30f / (float)res) : (0.10f / (float)res);
            float sb = (lvl <= 2) ? (0.06f / (float)res) : 0.0f;
            float nx = fminf(fmaxf(nxb + nrx * nb + sox * sb, 0.0f), 0.99999f);
            float ny = fminf(fmaxf(nyb + nry * nb + soy * sb, 0.0f), 0.99999f);
            float nz = fminf(fmaxf(nzb + nrz * nb + soz * sb, 0.0f), 0.99999f);

            float* g_tbl = grad_all + V4_SHAD_GRID_BASE + lvl * V4_SHAD_LVL_PARAMS;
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
                        unsigned int base = hash_slot_v4(lvl, res, V4_SHAD_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 2U;
                        atomicAdd(&g_tbl[base + 0], w * ge0);
                        atomicAdd(&g_tbl[base + 1], w * ge1);
                    }
                }
            }
        }
        float fx_f, fy_f, fz_f;
        if (project_frustum_v4(geom[0], geom[1], geom[2], cam_frustum, &fx_f, &fy_f, &fz_f)) {
            float* g_ftbl = grad_all + V4_FRUSTUM_GRID_BASE;
            const int rx = 160, ry = 90, rz = 48;
            float ux = fx_f * (float)(rx - 1), uy = fy_f * (float)(ry - 1), uz = fz_f * (float)(rz - 1);
            int x0 = max(0, min((int)floorf(ux), rx - 2));
            int y0 = max(0, min((int)floorf(uy), ry - 2));
            int z0 = max(0, min((int)floorf(uz), rz - 2));
            float tx = ux - (float)x0, ty = uy - (float)y0, tz = uz - (float)z0;
            float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
            float gf0 = grad_frustum[0], gf1 = grad_frustum[1];
            for (int dz = 0; dz < 2; ++dz) {
                for (int dy = 0; dy < 2; ++dy) {
                    float wyz = wy[dy] * wz[dz];
                    for (int dx = 0; dx < 2; ++dx) {
                        float w = wx[dx] * wyz;
                        unsigned int base = hash_slot_v4(3, rx, V4_FRUSTUM_HASH_MASK, x0 + dx, y0 + dy, z0 + dz) * 2U;
                        atomicAdd(&g_ftbl[base + 0], w * gf0);
                        atomicAdd(&g_ftbl[base + 1], w * gf1);
                    }
                }
            }
        }
    }
}

__device__ void eval_mlp_48x8_wmma_warp(
    half* s_a0, half* s_a1, half* s_a2,
    const half* s_wt, const float* s_b0, const float* s_b1, const float* s_w2, const float* s_b2,
    float* s_tmp, int lane, float* z_out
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
                wmma::load_matrix_sync(fb, s_wt + V4_F16_PER_MAT + bk * 16 * 48 + bo * 16, 48);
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
    for (int c = 0; c < V4_OUT_DIM; ++c) {
        float acc = s_b2[c];
        const float* row_w = s_w2 + c * 48;
        #pragma unroll
        for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), row_w[k], acc);
        z_out[c] = acc;
    }
}

__inline__ __device__ void run_v4_head_wmma_256(
    half* s_wt, half* s_a, float* s_b0, float* s_b1, float* s_w2, float* s_b2,
    const float* gp, const half* ft, int tid, int wid, int lane, float* z_out
) {
    half* w_a = s_a + wid * (32 * 48);
    for (int i = tid; i < V4_F16_PER_HEAD; i += 256) s_wt[i] = ft[i];
    if (tid < 48) {
        s_b0[tid] = gp[V4_OFF_B0 + tid];
        s_b1[tid] = gp[V4_OFF_B1 + tid];
    }
    for (int i = tid; i < V4_OUT_DIM * 48; i += 256) s_w2[i] = gp[V4_OFF_W2 + i];
    if (tid < V4_OUT_DIM) s_b2[tid] = gp[V4_OFF_B2 + tid];
    __syncthreads();

    for (int layer = 0; layer < 2; ++layer) {
        const half* wt_mat = s_wt + layer * V4_F16_PER_MAT;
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
    for (int c = 0; c < V4_OUT_DIM; ++c) {
        float acc = s_b2[c];
        const float* row_w = s_w2 + c * 48;
        #pragma unroll
        for (int k = 0; k < 48; ++k) acc = fmaf(__half2float(row_a[k]), row_w[k], acc);
        z_out[c] = acc;
    }
    __syncthreads();
}

__device__ void eval_mlp_48x8_fp32_v4(const float* x_in, const float* s_mlp, float* z_out) {
    float h0[48], h1[48];
    const float* W0 = s_mlp + V4_OFF_W0, *B0 = s_mlp + V4_OFF_B0;
    for (int o = 0; o < 48; ++o) {
        float acc = B0[o];
        const float* wr = W0 + o * 48;
        for (int k = 0; k < 48; ++k) acc = fmaf(x_in[k], wr[k], acc);
        h0[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W1 = s_mlp + V4_OFF_W1, *B1 = s_mlp + V4_OFF_B1;
    for (int o = 0; o < 48; ++o) {
        float acc = B1[o];
        const float* wr = W1 + o * 48;
        for (int k = 0; k < 48; ++k) acc = fmaf(h0[k], wr[k], acc);
        h1[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }
    const float* W2 = s_mlp + V4_OFF_W2, *B2 = s_mlp + V4_OFF_B2;
    for (int c = 0; c < V4_OUT_DIM; ++c) {
        float acc = B2[c];
        const float* wr = W2 + c * 48;
        for (int k = 0; k < 48; ++k) acc = fmaf(h1[k], wr[k], acc);
        z_out[c] = acc;
    }
}

// ---- Kernel 0: Sync FP32 Triple-Head Weights -> FP16 T/NT ----
extern "C" __global__ void hash_nbsrf_v4_sync_fp16_kernel(
    const float* __restrict__ params_src,
    half* __restrict__ mlp_f16_t,
    half* __restrict__ mlp_f16_nt
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= V4_F16_WEIGHTS) return;
    int head = idx / V4_F16_PER_HEAD;
    int rem_h = idx % V4_F16_PER_HEAD;
    int mat = rem_h / V4_F16_PER_MAT;
    int elem = rem_h % V4_F16_PER_MAT;
    int r = elem / 48, c = elem % 48;
    int head_base = (head == 0) ? V4_HEAD_DIFF_BASE : ((head == 1) ? V4_HEAD_SPEC_BASE : V4_HEAD_SHAD_BASE);
    int w_off = (mat == 0) ? V4_OFF_W0 : V4_OFF_W1;
    half v = __float2half(params_src[head_base + w_off + r * 48 + c]);
    int out_base = head * V4_F16_PER_HEAD + mat * V4_F16_PER_MAT;
    mlp_f16_nt[out_base + r * 48 + c] = v;
    mlp_f16_t[out_base + c * 48 + r] = v;
}

// ---- Kernel 1: Full-Res Triple-Head + d_hit Mirror Proxy Warp Evaluation ----
extern "C" __global__ void hash_nbsrf_v4_eval_primary_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ params_ema,
    const half*   __restrict__ mlp_ema_f16_t,
    const float*  __restrict__ world_box,
    const float*  __restrict__ env,
    const float*  __restrict__ cam_frustum,
    float4* __restrict__ diff_pred_unc,
    float4* __restrict__ spec_pred_unc,
    float4* __restrict__ shad_pred_unc,
    float4* __restrict__ area_shad_pred_unc,
    float*  __restrict__ dhit_pred,
    int W, int H, int blind_zero, int max_levels, int use_mirror_warp
) {
    __shared__ alignas(16) half s_wt[2 * 2304];
    __shared__ alignas(16) half s_a[256 * 48];
    __shared__ float s_b0[48], s_b1[48], s_w2[V4_OUT_DIM * 48], s_b2[V4_OUT_DIM];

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

    float dx = cam_frustum[0] - pt.x, dy = cam_frustum[1] - pt.y, dz = cam_frustum[2] - pt.z;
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
        lookup_spatial_f4_v4(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, 0.0f, g20);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;

    // ---- Head 0: Demodulated Diffuse GI ----
    if (hit && wd > 0.02f) {
        geom[9] = da.x * wd; geom[10] = da.y * wd; geom[11] = da.z * wd;
        float xd[48];
        pack_diff_48_v4(g20, geom, nxb, nyb, nzb, xd, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zd[V4_OUT_DIM];
    run_v4_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V4_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V4_F16_PER_HEAD, tid, wid, lane, zd);
    if (hit && wd > 0.02f) {
        float a0 = blind_zero ? 1.0f : (da.x * wd);
        float a1 = blind_zero ? 1.0f : (da.y * wd);
        float a2 = blind_zero ? 1.0f : (da.z * wd);
        diff_pred_unc[pix] = make_float4(softplus_v4(zd[0]) * a0, softplus_v4(zd[1]) * a1, softplus_v4(zd[2]) * a2, softplus_v4(zd[3]));
    } else if (valid) {
        diff_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // ---- Head 1: Cone-Prefiltered Specular (reuses g20 in registers!) + d_hit Reflection Distance ----
    float g20_cone[20];
    if (hit && sf > 0.04f) {
        if (!blind_zero) {
            float r2 = rough * rough;
            for (int lvl = 0; lvl < 5; ++lvl) {
                float cw = (rough > 0.02f) ? expf(-V4_CONE_K[lvl] * r2) : 1.0f;
                g20_cone[lvl * 4 + 0] = g20[lvl * 4 + 0] * cw;
                g20_cone[lvl * 4 + 1] = g20[lvl * 4 + 1] * cw;
                g20_cone[lvl * 4 + 2] = g20[lvl * 4 + 2] * cw;
                g20_cone[lvl * 4 + 3] = g20[lvl * 4 + 3] * cw;
            }
        }
        geom[9] = sa.x * sf; geom[10] = sa.y * sf; geom[11] = sa.z * sf;
        float xs[48];
        pack_spec_48_v4(g20_cone, geom, nxb, nyb, nzb, xs, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zs[V4_OUT_DIM];
    run_v4_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V4_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V4_F16_PER_HEAD, tid, wid, lane, zs);
    float spec_r0 = 0.0f, spec_r1 = 0.0f, spec_r2 = 0.0f, sig_s = 0.0f, d_hit = 0.0f, sig_dh = 0.0f;
    if (hit && sf > 0.04f) {
        float s0 = blind_zero ? 1.0f : (sa.x * sf);
        float s1 = blind_zero ? 1.0f : (sa.y * sf);
        float s2 = blind_zero ? 1.0f : (sa.z * sf);
        spec_r0 = softplus_v4(zs[0]) * s0;
        spec_r1 = softplus_v4(zs[1]) * s1;
        spec_r2 = softplus_v4(zs[2]) * s2;
        sig_s = softplus_v4(zs[3]);
        d_hit = fminf(fmaxf(expm1f(fminf(softplus_v4(zs[4]), 4.0f)), 0.05f), 25.0f);
        sig_dh = softplus_v4(zs[5]);
    }
    if (valid && dhit_pred != nullptr) {
        dhit_pred[pix] = (hit && sf > 0.04f) ? d_hit : -1.0f;
    }

    // ---- Pass 1B: Neural Mirror Warping at x_refl = pos + d_hit * w_r using Head 0 Textured L_scene Proxy ----
    bool want_warp = (use_mirror_warp != 0 && hit && !blind_zero && sf > 0.12f && rough < 0.22f);
    bool warp_active = __syncthreads_or(want_warp);
    if (warp_active) {
        if (want_warp) {
            float ndwo = geom[14];
            float rdx = 2.0f * ndwo * nr.x - wox;
            float rdy = 2.0f * ndwo * nr.y - woy;
            float rdz = 2.0f * ndwo * nr.z - woz;
            float rxw = pt.x + d_hit * rdx;
            float ryw = pt.y + d_hit * rdy;
            float rzw = pt.z + d_hit * rdz;
            float nxb_r = fminf(fmaxf((rxw - world_box[0]) * world_box[3], 0.0f), 0.99999f);
            float nyb_r = fminf(fmaxf((ryw - world_box[1]) * world_box[4], 0.0f), 0.99999f);
            float nzb_r = fminf(fmaxf((rzw - world_box[2]) * world_box[5], 0.0f), 0.99999f);
            float g20_r[20];
            lookup_spatial_f4_v4(params_ema, max_levels, nxb_r, nyb_r, nzb_r, -rdx, -rdy, -rdz, rough * 0.5f, g20_r);
            float gr[15];
            gr[0] = rxw; gr[1] = ryw; gr[2] = rzw;
            gr[3] = -rdx; gr[4] = -rdy; gr[5] = -rdz;
            gr[6] = -rdx; gr[7] = -rdy; gr[8] = -rdz;
            gr[9] = 1.0f; gr[10] = 1.0f; gr[11] = 1.0f;
            float xw[48];
            pack_diff_48_v4(g20_r, gr, nxb_r, nyb_r, nzb_r, xw, 0);
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xw[k]);
        } else {
            for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
        }
        float zw[V4_OUT_DIM];
        run_v4_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V4_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V4_F16_PER_HEAD, tid, wid, lane, zw);
        if (want_warp) {
            float ndwo = fminf(fmaxf(geom[14], 0.0f), 1.0f);
            float omc = 1.0f - ndwo;
            float f_sch = omc * omc * omc * omc * omc;
            float f0 = sa.x + (1.0f - sa.x) * f_sch;
            float f1 = sa.y + (1.0f - sa.y) * f_sch;
            float f2 = sa.z + (1.0f - sa.z) * f_sch;
            float lr0 = softplus_v4(zw[4]) * f0 * sf;
            float lr1 = softplus_v4(zw[5]) * f1 * sf;
            float lr2 = softplus_v4(zw[6]) * f2 * sf;
            float w_m = fminf(fmaxf((0.22f - rough) / 0.16f, 0.0f), 1.0f) * expf(-0.85f * sig_dh);
            spec_r0 = spec_r0 + w_m * (lr0 - spec_r0);
            spec_r1 = spec_r1 + w_m * (lr1 - spec_r1);
            spec_r2 = spec_r2 + w_m * (lr2 - spec_r2);
            sig_s = sig_s + 0.35f * sig_dh * w_m;
        }
    }
    if (hit && sf > 0.04f) {
        spec_pred_unc[pix] = make_float4(spec_r0, spec_r1, spec_r2, sig_s);
    } else if (valid) {
        spec_pred_unc[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // ---- Head 2: Neural Sun Visibility + Blocker d_occ + Contact AO + Area Visibility ----
    if (hit) {
        float s8[8], f2[2];
        if (!blind_zero) {
            float has_sun = ((env[4] + env[5] + env[6]) > 1e-4f) ? 1.0f : 0.0f;
            lookup_shad_v4(params_ema, max_levels, nxb, nyb, nzb, nr.x, nr.y, nr.z, env[0] * has_sun, env[1] * has_sun, env[2] * has_sun, pt.x, pt.y, pt.z, cam_frustum, s8, f2);
        }
        float xv[48];
        pack_shad_48_v4(s8, f2, geom, env, nxb, nyb, nzb, xv, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xv[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zv[V4_OUT_DIM];
    run_v4_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V4_HEAD_SHAD_BASE, mlp_ema_f16_t + 2 * V4_F16_PER_HEAD, tid, wid, lane, zv);
    if (hit) {
        shad_pred_unc[pix] = make_float4(sigmoid_v4(zv[0]), sigmoid_v4(zv[1]), sigmoid_v4(zv[2]), softplus_v4(zv[3]));
        if (area_shad_pred_unc != nullptr) {
            area_shad_pred_unc[pix] = make_float4(sigmoid_v4(zv[4]), softplus_v4(zv[5]), sig_dh, 0.0f);
        }
    } else if (valid) {
        shad_pred_unc[pix] = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
        if (area_shad_pred_unc != nullptr) area_shad_pred_unc[pix] = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---- Kernel 2: Tail Bootstrapping + V4 Unbiased Dual-Target Backup ----
extern "C" __global__ void hash_nbsrf_v4_eval_tail_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    const float* gp = geom + idx * V4_QUERY_STRIDE;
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
    if (!blind_zero) lookup_spatial_f4_v4(params_ema, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], 0.0f, g20);

    float sf = fminf(fmaxf(gp[13], 0.0f), 0.96f);
    float wd = 1.0f - sf;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (wd > 0.02f) {
        float xd[48], zd[V4_OUT_DIM];
        pack_diff_48_v4(g20, gp, nxb, nyb, nzb, xd, blind_zero);
        eval_mlp_48x8_fp32_v4(xd, params_ema + V4_HEAD_DIFF_BASE, zd);
        r0 += wd * softplus_v4(zd[0]);
        r1 += wd * softplus_v4(zd[1]);
        r2 += wd * softplus_v4(zd[2]);
    }
    if (sf > 0.06f) {
        float g20_c[20];
        if (!blind_zero) {
            float r2 = gp[12] * gp[12];
            for (int lvl = 0; lvl < 5; ++lvl) {
                float cw = expf(-V4_CONE_K[lvl] * r2);
                g20_c[lvl * 4 + 0] = g20[lvl * 4 + 0] * cw;
                g20_c[lvl * 4 + 1] = g20[lvl * 4 + 1] * cw;
                g20_c[lvl * 4 + 2] = g20[lvl * 4 + 2] * cw;
                g20_c[lvl * 4 + 3] = g20[lvl * 4 + 3] * cw;
            }
        }
        float xs[48], zs[V4_OUT_DIM];
        pack_spec_48_v4(g20_c, gp, nxb, nyb, nzb, xs, blind_zero);
        eval_mlp_48x8_fp32_v4(xs, params_ema + V4_HEAD_SPEC_BASE, zs);
        r0 += sf * softplus_v4(zs[0]);
        r1 += sf * softplus_v4(zs[1]);
        r2 += sf * softplus_v4(zs[2]);
    }
    auto inv_sp = [](float y) -> float {
        float c = fmaxf(y, 1e-4f);
        return (c > 16.0f) ? c : logf(fmaxf(expm1f(c), 1e-5f));
    };
    tail_raw3[idx * 3 + 0] = inv_sp(r0);
    tail_raw3[idx * 3 + 1] = inv_sp(r1);
    tail_raw3[idx * 3 + 2] = inv_sp(r2);
}

extern "C" __global__ void hash_nbsrf_v4_backup_targets_kernel(
    const float* __restrict__ step_geom,
    const float* __restrict__ step_direct_w,
    const float* __restrict__ step_aux,     // M_rays * 3 * 4: [da_u32, sa_u32, hit_t, 0]
    const float* __restrict__ tail_geom,
    const float* __restrict__ tail_raw3,
    float* __restrict__ train_geom,
    float* __restrict__ train_target,
    float* __restrict__ train_aux,
    int*   __restrict__ train_count,
    int M_rays, int max_rows, int use_tail_bootstrap, int blind_zero
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    float G[3] = {0.0f, 0.0f, 0.0f};
    const float* tg = tail_geom + r * 16;
    if (use_tail_bootstrap && tg[15] > 0.5f) {
        const float* rz = tail_raw3 + r * 3;
        G[0] = softplus_v4(rz[0]) * (blind_zero ? 1.0f : tg[9]);
        G[1] = softplus_v4(rz[1]) * (blind_zero ? 1.0f : tg[10]);
        G[2] = softplus_v4(rz[2]) * (blind_zero ? 1.0f : tg[11]);
    }

    for (int k = 2; k >= 0; --k) {
        int sidx = r * 3 + k;
        const float* g = step_geom + sidx * 16;
        if (g[15] < 0.5f) continue;

        const float* dw = step_direct_w + sidx * 6;
        G[0] = dw[0] + dw[3] * G[0];
        G[1] = dw[1] + dw[4] * G[1];
        G[2] = dw[2] + dw[5] * G[2];

        int row = atomicAdd(train_count, 1);
        if (row < max_rows) {
            float* dst_g = train_geom + row * 16;
            for (int j = 0; j < 16; ++j) dst_g[j] = g[j];
            train_target[row * 3 + 0] = fminf(fmaxf(G[0], 0.0f), 80.0f);
            train_target[row * 3 + 1] = fminf(fmaxf(G[1], 0.0f), 80.0f);
            train_target[row * 3 + 2] = fminf(fmaxf(G[2], 0.0f), 80.0f);
            for (int j = 0; j < 4; ++j) train_aux[row * 4 + j] = step_aux[sidx * 4 + j];
        }
    }
}

// ---- Kernel 3: 256-Thread WMMA CV 2nd-Bounce Evaluation ----
extern "C" __global__ void hash_nbsrf_v4_eval_cv_bounce_kernel(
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
    __shared__ float s_b0[48], s_b1[48], s_w2[V4_OUT_DIM * 48], s_b2[V4_OUT_DIM];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int idx = blockIdx.x * 256 + tid;
    int n_act = min(*cv_count, max_q);

    bool valid = (idx < n_act);
    unsigned int pk = valid ? (unsigned int)cv_pix_kind[idx] : 0U;
    if (valid && (q_geom_soa[15 * max_q + idx] < 0.5f || (pk & 0x80000000U) == 0U)) valid = false;

    float geom[15], g20[20];
    float nxb = 0.0f, nyb = 0.0f, nzb = 0.0f, sf = 0.0f, wd = 0.0f;
    if (valid) {
        for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * max_q + idx];
        sf = fminf(fmaxf(geom[13], 0.0f), 0.96f);
        wd = 1.0f - sf;
        nxb = fminf(fmaxf((geom[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        nyb = fminf(fmaxf((geom[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        nzb = fminf(fmaxf((geom[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);
        if (!blind_zero) lookup_spatial_f4_v4(params_ema, max_levels, nxb, nyb, nzb, geom[6], geom[7], geom[8], 0.0f, g20);
    }

    half* my_a = s_a + wid * (32 * 48) + lane * 48;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;

    if (valid && wd > 0.02f) {
        float xd[48];
        pack_diff_48_v4(g20, geom, nxb, nyb, nzb, xd, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xd[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zd[V4_OUT_DIM];
    run_v4_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V4_HEAD_DIFF_BASE, mlp_ema_f16_t + 0 * V4_F16_PER_HEAD, tid, wid, lane, zd);
    if (valid && wd > 0.02f) {
        r0 += wd * softplus_v4(zd[0]);
        r1 += wd * softplus_v4(zd[1]);
        r2 += wd * softplus_v4(zd[2]);
    }

    if (valid && sf > 0.06f) {
        float g20c[20];
        if (!blind_zero) lookup_spatial_f4_v4(params_ema, max_levels, nxb, nyb, nzb, geom[6], geom[7], geom[8], geom[12], g20c);
        float xs[48];
        pack_spec_48_v4(g20c, geom, nxb, nyb, nzb, xs, blind_zero);
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(xs[k]);
    } else {
        for (int k = 0; k < 48; ++k) my_a[k] = __float2half(0.0f);
    }
    float zs[V4_OUT_DIM];
    run_v4_head_wmma_256(s_wt, s_a, s_b0, s_b1, s_w2, s_b2, params_ema + V4_HEAD_SPEC_BASE, mlp_ema_f16_t + 1 * V4_F16_PER_HEAD, tid, wid, lane, zs);
    if (valid && sf > 0.06f) {
        r0 += sf * softplus_v4(zs[0]);
        r1 += sf * softplus_v4(zs[1]);
        r2 += sf * softplus_v4(zs[2]);
    }

    if (valid) {
        int dst = (int)(pk & 0x1FFFFFFFU);
        bool is_spec = ((pk & 0x40000000U) != 0U);
        float a0 = blind_zero ? 1.0f : geom[9];
        float a1 = blind_zero ? 1.0f : geom[10];
        float a2 = blind_zero ? 1.0f : geom[11];
        float4* dst_buf = is_spec ? spec_irrad_buf : diff_irrad_buf;
        float4 cur = dst_buf[dst];
        dst_buf[dst] = make_float4(
            cur.x + q_thru_soa[0 * max_q + idx] * r0 * a0,
            cur.y + q_thru_soa[1 * max_q + idx] * r1 * a1,
            cur.z + q_thru_soa[2 * max_q + idx] * r2 * a2,
            cur.w
        );
    }
}

// ---- Kernel 4: Fused sm_86 FP16 WMMA Online Trainer (48->48->48->8) ----
extern "C" __global__ void hash_nbsrf_v4_train_head_wmma_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ train_target, // GI rows: [row*3], Shadow rows: [row*4: V_sun, d_occ, AO, V_area]
    const float* __restrict__ train_aux,    // GI rows: [da_u32, sa_u32, hit_t, 0] (nullptr for head 2)
    const int*   __restrict__ train_count,
    const float* __restrict__ params,
    const half*  __restrict__ mlp_f16_t,
    const half*  __restrict__ mlp_f16_nt,
    const float* __restrict__ world_box,
    const float* __restrict__ env,
    const float* __restrict__ cam_frustum,
    float* __restrict__ grads,
    float* __restrict__ loss_accum,
    int head_id, int max_rows, int blind_zero, int max_levels
) {
    __shared__ alignas(16) half  s_wt[2 * 2304];
    __shared__ alignas(16) half  s_a0[32 * 48];
    __shared__ alignas(16) half  s_a1[32 * 48];
    __shared__ alignas(16) half  s_a2[32 * 48];
    __shared__ alignas(16) half  s_gbuf[32 * 48];
    __shared__ alignas(16) float s_tmp[16 * 48];
    __shared__ alignas(16) float s_b0[48], s_b1[48], s_w2[V4_OUT_DIM * 48], s_b2[V4_OUT_DIM];

    const int head_base = (head_id == 0) ? V4_HEAD_DIFF_BASE : ((head_id == 1) ? V4_HEAD_SPEC_BASE : V4_HEAD_SHAD_BASE);
    const int f16_off = head_id * V4_F16_PER_HEAD;
    const float* g_mlp = params + head_base;
    int lane = threadIdx.x & 31;

    for (int i = lane; i < V4_F16_PER_HEAD; i += 32) s_wt[i] = mlp_f16_t[f16_off + i];
    s_b0[lane] = g_mlp[V4_OFF_B0 + lane];
    s_b1[lane] = g_mlp[V4_OFF_B1 + lane];
    if (lane < 16) {
        s_b0[lane + 32] = g_mlp[V4_OFF_B0 + lane + 32];
        s_b1[lane + 32] = g_mlp[V4_OFF_B1 + lane + 32];
    }
    for (int i = lane; i < V4_OUT_DIM * 48; i += 32) s_w2[i] = g_mlp[V4_OFF_W2 + i];
    if (lane < V4_OUT_DIM) s_b2[lane] = g_mlp[V4_OFF_B2 + lane];
    __syncwarp();

    int n_valid = min(*train_count, max_rows);
    if (n_valid <= 0) return;

    int row = blockIdx.x * 32 + lane;
    bool valid = (row < n_valid);
    if (__all_sync(0xFFFFFFFFU, !valid)) return;

    const float* gp = valid ? (train_geom + row * V4_QUERY_STRIDE) : nullptr;
    float alb[3] = {1.0f, 1.0f, 1.0f};
    float tgt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tgt_raw_out[3] = {0.0f, 0.0f, 0.0f};
    float row_w = 0.0f, r_s = 0.0f, rough_cone = 0.0f, hit_t_gt = -1.0f;
    bool has_dl_raw = false;

    if (valid && gp[15] >= 0.5f) {
        float sf = fminf(fmaxf(gp[13], 0.0f), 0.96f);
        r_s = fminf(fmaxf(gp[15] - 1.0f, 0.0f), 1.0f);
        float wd = 1.0f - sf;

        float nxb = fminf(fmaxf((gp[0] - world_box[0]) * world_box[3], 0.0f), 0.99999f);
        float nyb = fminf(fmaxf((gp[1] - world_box[1]) * world_box[4], 0.0f), 0.99999f);
        float nzb = fminf(fmaxf((gp[2] - world_box[2]) * world_box[5], 0.0f), 0.99999f);

        float xf[48];
        if (head_id < 2) {
            float3 da_ex = make_float3(gp[9], gp[10], gp[11]);
            float3 sa_ex = make_float3(gp[9], gp[10], gp[11]);
            float3 dl_raw = make_float3(0.0f, 0.0f, 0.0f);
            if (train_aux != nullptr) {
                da_ex = unpack_rgb8_v4(__float_as_uint(train_aux[row * 4 + 0]));
                sa_ex = unpack_rgb8_v4(__float_as_uint(train_aux[row * 4 + 1]));
                hit_t_gt = train_aux[row * 4 + 2];
                unsigned int dl_u = __float_as_uint(train_aux[row * 4 + 3]);
                has_dl_raw = ((dl_u & 0x01000000U) != 0U);
                if (has_dl_raw) dl_raw = unpack_logrgb8_v4(dl_u);
            }
            rough_cone = (head_id == 1) ? fminf(fmaxf(gp[12], 0.0f), 1.0f) : 0.0f;
            float g20[20];
            if (!blind_zero) lookup_spatial_f4_v4(params, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], rough_cone, g20);

            float g_local[15];
            for (int k = 0; k < 15; ++k) g_local[k] = gp[k];
            if (head_id == 0) {
                float ls = fmaxf(wd, 0.04f);
                if (!blind_zero) {
                    alb[0] = da_ex.x * ls; alb[1] = da_ex.y * ls; alb[2] = da_ex.z * ls;
                }
                g_local[9] = alb[0]; g_local[10] = alb[1]; g_local[11] = alb[2];
                float wt = 1.0f - r_s;
                tgt[0] = train_target[row * 3 + 0] * wt;
                tgt[1] = train_target[row * 3 + 1] * wt;
                tgt[2] = train_target[row * 3 + 2] * wt;
                tgt_raw_out[0] = train_target[row * 3 + 0] + dl_raw.x;
                tgt_raw_out[1] = train_target[row * 3 + 1] + dl_raw.y;
                tgt_raw_out[2] = train_target[row * 3 + 2] + dl_raw.z;
                row_w = (wd > 0.04f) ? 1.0f : 0.0f;
                pack_diff_48_v4(g20, g_local, nxb, nyb, nzb, xf, blind_zero);
            } else {
                float ls = fmaxf(sf, 0.04f);
                if (!blind_zero) {
                    alb[0] = sa_ex.x * ls; alb[1] = sa_ex.y * ls; alb[2] = sa_ex.z * ls;
                }
                g_local[9] = alb[0]; g_local[10] = alb[1]; g_local[11] = alb[2];
                tgt[0] = train_target[row * 3 + 0] * r_s;
                tgt[1] = train_target[row * 3 + 1] * r_s;
                tgt[2] = train_target[row * 3 + 2] * r_s;
                row_w = (sf > 0.04f) ? 1.0f : 0.0f;
                pack_spec_48_v4(g20, g_local, nxb, nyb, nzb, xf, blind_zero);
            }
        } else {
            float s8[8], f2[2];
            if (!blind_zero) {
                float has_sun = ((env[4] + env[5] + env[6]) > 1e-4f) ? 1.0f : 0.0f;
                lookup_shad_v4(params, max_levels, nxb, nyb, nzb, gp[6], gp[7], gp[8], env[0] * has_sun, env[1] * has_sun, env[2] * has_sun, gp[0], gp[1], gp[2], cam_frustum, s8, f2);
            }
            tgt[0] = train_target[row * 4 + 0];
            tgt[1] = train_target[row * 4 + 1];
            tgt[2] = train_target[row * 4 + 2];
            tgt[3] = train_target[row * 4 + 3];
            row_w = 1.0f;
            pack_shad_48_v4(s8, f2, gp, env, nxb, nyb, nzb, xf, blind_zero);
        }
        for (int k = 0; k < 48; ++k) s_a0[lane * 48 + k] = __float2half(xf[k]);
    } else {
        for (int k = 0; k < 48; ++k) s_a0[lane * 48 + k] = __float2half(0.0f);
    }
    __syncwarp();

    float z2[V4_OUT_DIM];
    eval_mlp_48x8_wmma_warp(s_a0, s_a1, s_a2, s_wt, s_b0, s_b1, s_w2, s_b2, s_tmp, lane, z2);

    float dz2[V4_OUT_DIM] = {0.0f};
    float row_loss = 0.0f;
    float inv_n = 1.0f / (float)max(n_valid, 1);

    if (valid && row_w > 1e-4f) {
        if (head_id == 0) {
            float abs_err_sum = 0.0f, tgt_sum = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float sp = softplus_v4(z2[c]);
                float pred = sp * alb[c];
                float diff = pred - tgt[c];
                float inv_d = 1.0f / (pred * pred + 0.01f);
                row_loss += row_w * diff * diff * inv_d * (1.0f / 3.0f);
                float gc = (2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sigmoid_v4(z2[c]);
                dz2[c] = row_w * fminf(fmaxf(gc, -14.0f), 14.0f);
                abs_err_sum += fabsf(diff);
                tgt_sum += tgt[c];
            }
            if (r_s < 0.80f) {
                float sig_p = softplus_v4(z2[3]);
                float u_tgt = fminf(fmaxf((abs_err_sum * 0.3333333f) / (tgt_sum * 0.3333333f + 0.14f) - 0.06f, 0.0f), 2.5f);
                float du = fminf(fmaxf(sig_p - u_tgt, -4.0f), 4.0f);
                row_loss += 0.5f * row_w * du * du;
                dz2[3] = row_w * du * sigmoid_v4(z2[3]);
            }
            // Train L_scene proxy ([4..6]) directly on textured outgoing radiance leaving surface x (rows with free NEE)
            if (has_dl_raw) {
                for (int c = 0; c < 3; ++c) {
                    float pr = softplus_v4(z2[4 + c]);
                    float diff = pr - tgt_raw_out[c];
                    float inv_d = 1.0f / (pr * pr + 0.02f);
                    row_loss += 0.35f * diff * diff * inv_d * (1.0f / 3.0f);
                    float gc = 0.35f * (2.0f * diff * inv_d) * (1.0f / 3.0f) * sigmoid_v4(z2[4 + c]);
                    dz2[4 + c] = fminf(fmaxf(gc, -12.0f), 12.0f);
                }
            }
        } else if (head_id == 1) {
            float abs_err_sum = 0.0f, tgt_sum = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float sp = softplus_v4(z2[c]);
                float pred = sp * alb[c];
                float diff = pred - tgt[c];
                float inv_d = 1.0f / (pred * pred + 0.01f);
                row_loss += row_w * diff * diff * inv_d * (1.0f / 3.0f);
                float gc = (2.0f * diff * inv_d) * (1.0f / 3.0f) * alb[c] * sigmoid_v4(z2[c]);
                dz2[c] = row_w * fminf(fmaxf(gc, -14.0f), 14.0f);
                abs_err_sum += fabsf(diff);
                tgt_sum += tgt[c];
            }
            if (r_s > 0.20f) {
                float sig_p = softplus_v4(z2[3]);
                float u_tgt = fminf(fmaxf((abs_err_sum * 0.3333333f) / (tgt_sum * 0.3333333f + 0.14f) - 0.05f, 0.0f), 2.5f);
                float du = fminf(fmaxf(sig_p - u_tgt, -4.0f), 4.0f);
                row_loss += 0.5f * row_w * du * du;
                dz2[3] = row_w * du * sigmoid_v4(z2[3]);
            }
            // Supervise neural mirror hit distance log1p(d_hit) + epistemic hit uncertainty sig_dhit
            if (hit_t_gt > 0.005f) {
                float ldh_gt = log1pf(fminf(hit_t_gt, 40.0f));
                float ldh_pr = softplus_v4(z2[4]);
                float edh = ldh_pr - ldh_gt;
                float sl1 = edh / sqrtf(edh * edh + 0.04f);
                row_loss += 0.65f * sqrtf(edh * edh + 0.04f);
                dz2[4] = 0.65f * sl1 * sigmoid_v4(z2[4]);

                float sig_dh = softplus_v4(z2[5]);
                float udh_t = fminf(fabsf(edh) * 1.5f, 3.0f);
                float dudh = fminf(fmaxf(sig_dh - udh_t, -3.0f), 3.0f);
                row_loss += 0.35f * dudh * dudh;
                dz2[5] = 0.70f * dudh * sigmoid_v4(z2[5]);
            }
        } else {
            // Head 2: [0]=V_sun, [1]=d_occ_norm, [2]=AO_contact, [3]=sig_shad, [4]=V_area, [5]=sig_area
            const float wts[3] = {2.4f, 1.2f, 1.2f};
            for (int c = 0; c < 3; ++c) {
                float p = sigmoid_v4(z2[c]);
                float y = fminf(fmaxf(tgt[c], 0.0f), 1.0f);
                dz2[c] = wts[c] * (p - y);
                float err = fabsf(p - y);
                row_loss += wts[c] * err * err;
            }
            float p_sun = sigmoid_v4(z2[0]);
            float y_sun = fminf(fmaxf(tgt[0], 0.0f), 1.0f);
            float sig_p = softplus_v4(z2[3]);
            float u_tgt = fminf(fabsf(p_sun - y_sun) * 2.2f, 2.2f);
            float du = fminf(fmaxf(sig_p - u_tgt, -3.0f), 3.0f);
            row_loss += 0.8f * du * du;
            dz2[3] = 1.6f * du * sigmoid_v4(z2[3]);

            float p_area = sigmoid_v4(z2[4]);
            float y_area = fminf(fmaxf(tgt[3], 0.0f), 1.0f);
            dz2[4] = 1.1f * (p_area - y_area);
            row_loss += 1.1f * fabsf(p_area - y_area) * fabsf(p_area - y_area);

            float sig_a = softplus_v4(z2[5]);
            float ua_t = fminf(fabsf(p_area - y_area) * 2.2f, 2.2f);
            float dua = fminf(fmaxf(sig_a - ua_t, -3.0f), 3.0f);
            row_loss += 0.4f * dua * dua;
            dz2[5] = 0.8f * dua * sigmoid_v4(z2[5]);
        }

        const half* row_a2 = s_a2 + lane * 48;
        for (int k = 0; k < 48; ++k) {
            float g = 0.0f;
            #pragma unroll
            for (int c = 0; c < V4_OUT_DIM; ++c) g = fmaf(dz2[c], s_w2[c * 48 + k], g);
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

    for (int c = 0; c < V4_OUT_DIM; ++c) {
        float sb = dz2[c];
        for (int sh = 16; sh > 0; sh >>= 1) sb += __shfl_down_sync(0xFFFFFFFFU, sb, sh);
        if (lane == 0 && sb != 0.0f) atomicAdd(&g_mlp_out[V4_OFF_B2 + c], sb * inv_n);
    }
    for (int c = 0; c < V4_OUT_DIM; ++c) {
        float gw0 = 0.0f, gw1 = 0.0f;
        for (int r = 0; r < 32; ++r) {
            float dz_r = __shfl_sync(0xFFFFFFFFU, dz2[c], r);
            gw0 = fmaf(dz_r, __half2float(s_a2[r * 48 + lane]), gw0);
            if (lane < 16) gw1 = fmaf(dz_r, __half2float(s_a2[r * 48 + lane + 32]), gw1);
        }
        if (gw0 != 0.0f) atomicAdd(&g_mlp_out[V4_OFF_W2 + c * 48 + lane], gw0 * inv_n);
        if (lane < 16 && gw1 != 0.0f) atomicAdd(&g_mlp_out[V4_OFF_W2 + c * 48 + lane + 32], gw1 * inv_n);
    }

    for (int i = lane; i < V4_F16_PER_HEAD; i += 32) s_wt[i] = mlp_f16_nt[f16_off + i];
    __syncwarp();

    for (int layer = 1; layer >= 0; --layer) {
        half* s_ap = (layer == 1) ? s_a1 : s_a0;
        int off_w = (layer == 1) ? V4_OFF_W1 : V4_OFF_W0;
        int off_b = (layer == 1) ? V4_OFF_B1 : V4_OFF_B0;
        int f_off = layer * V4_F16_PER_MAT;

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
                    int rr = elem >> 4, cc = elem & 15;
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
        int n_hf = (head_id < 2) ? (V4_SPATIAL_LVLS * V4_SPATIAL_F) : (V4_SHAD_LVLS * V4_SHAD_F);
        float gx[20];
        for (int k = 0; k < n_hf; ++k) gx[k] = __half2float(s_gbuf[lane * 48 + k]) * inv_n;
        float gf[2] = {0.0f, 0.0f};
        if (head_id == 2) {
            gf[0] = __half2float(s_gbuf[lane * 48 + 45]) * inv_n;
            gf[1] = __half2float(s_gbuf[lane * 48 + 46]) * inv_n;
        }
        hash_bwd_scatter_v4(gp, world_box, env, cam_frustum, gx, gf, grads, head_id, rough_cone, blind_zero, max_levels);
    }
}

// ---- Kernel 5: AdamW + EMA Update ----
extern "C" __global__ void hash_nbsrf_v4_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ adam_m,
    float* __restrict__ adam_v,
    const float* __restrict__ grads,
    float lr_grid, float lr_mlp, float ema_decay, int step_t
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V4_TOTAL_PARAMS) return;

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

    bool is_grid = (i < V4_GRID_END);
    float lr = is_grid ? lr_grid : lr_mlp;
    float wd = is_grid ? 2e-4f : 1e-4f;

    float p = params[i];
    p -= lr * (mhat / (sqrtf(vhat) + 1e-5f) + wd * p);
    if (!isfinite(p)) p = 0.0f;
    params[i] = p;

    float pe = params_ema[i];
    params_ema[i] = ema_decay * pe + (1.0f - ema_decay) * p;
}
