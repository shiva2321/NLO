// Online Neural Visibility Cache (NVC) shared definitions & inline query helper (exp_042 Path B).
// L2-resident (~656 KB FP32 params): 4-level spatial hash + 2-level dir/dist hash + 16->16->1 ReLU MLP.
// Zero offline data; trained exclusively online from traced HWRT shadow rays via unweighted BCE + AdamW.

#ifndef HASH_NVC_COMMON_CUH
#define HASH_NVC_COMMON_CUH

#define NVC_POS_LVLS 4
#define NVC_POS_T 16384
#define NVC_POS_MASK 16383
#define NVC_POS_F 2
#define NVC_POS_LVL_SZ (NVC_POS_T * NVC_POS_F)
#define NVC_POS_BASE 0
#define NVC_POS_TOTAL (NVC_POS_LVLS * NVC_POS_LVL_SZ) // 131072

#define NVC_DIR_LVLS 2
#define NVC_DIR_T 8192
#define NVC_DIR_MASK 8191
#define NVC_DIR_F 2
#define NVC_DIR_LVL_SZ (NVC_DIR_T * NVC_DIR_F)
#define NVC_DIR_BASE NVC_POS_TOTAL                    // 131072
#define NVC_DIR_TOTAL (NVC_DIR_LVLS * NVC_DIR_LVL_SZ) // 32768

#define NVC_MLP_BASE (NVC_DIR_BASE + NVC_DIR_TOTAL)   // 163840
#define NVC_IN_DIM 16
#define NVC_H_DIM 16
#define NVC_OFF_W0 0
#define NVC_OFF_B0 256
#define NVC_OFF_W1 272
#define NVC_OFF_B1 288
#define NVC_MLP_TOTAL 289
#define NVC_TOTAL_PARAMS (NVC_MLP_BASE + NVC_MLP_TOTAL) // 164129

#define NVC_EMA_TOTAL (NVC_DIR_LVLS * NVC_DIR_T)      // 16384 float2 entries for Null_NVC_HashOnly
#define NVC_TRAIN_CAP 16384
#define NVC_P_MIN 0.30f

__device__ __inline__ float nvc_sigmoid(float x) {
    if (x > 16.0f) return 1.0f;
    if (x < -16.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

__device__ __inline__ unsigned int nvc_hash3(int x, int y, int z, unsigned int mask) {
    unsigned int h = ((unsigned int)x) ^ ((unsigned int)y * 2654435761U) ^ ((unsigned int)z * 805459861U);
    return h & mask;
}

__device__ __inline__ unsigned int nvc_hash6(int x, int y, int z, int u, int v, int t, unsigned int mask) {
    unsigned int h = ((unsigned int)x)
                   ^ ((unsigned int)y * 2654435761U)
                   ^ ((unsigned int)z * 805459861U)
                   ^ ((unsigned int)u * 1597334677U)
                   ^ ((unsigned int)v * 3812015801U)
                   ^ ((unsigned int)t * 2798796415U);
    return h & mask;
}

__device__ __inline__ void nvc_oct_encode(float dx, float dy, float dz, float* ox, float* oy) {
    float inv_l1 = 1.0f / fmaxf(fabsf(dx) + fabsf(dy) + fabsf(dz), 1e-8f);
    float x = dx * inv_l1, y = dy * inv_l1, z = dz * inv_l1;
    if (z < 0.0f) {
        float nx = (1.0f - fabsf(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        float ny = (1.0f - fabsf(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = nx; y = ny;
    }
    *ox = fminf(fmaxf(x * 0.5f + 0.5f, 0.0f), 0.99999f);
    *oy = fminf(fmaxf(y * 0.5f + 0.5f, 0.0f), 0.99999f);
}

__device__ __inline__ void nvc_norm_pos(
    float px, float py, float pz, const float* __restrict__ wb,
    float* nx, float* ny, float* nz
) {
    float ex = fmaxf(wb[3] - wb[0], 1e-3f);
    float ey = fmaxf(wb[4] - wb[1], 1e-3f);
    float ez = fmaxf(wb[5] - wb[2], 1e-3f);
    *nx = fminf(fmaxf((px - wb[0]) / ex, 0.0f), 0.99999f);
    *ny = fminf(fmaxf((py - wb[1]) / ey, 0.0f), 0.99999f);
    *nz = fminf(fmaxf((pz - wb[2]) / ez, 0.0f), 0.99999f);
}

__device__ __inline__ void nvc_dir_keys(
    float nx, float ny, float nz, float dx, float dy, float dz, float dist,
    unsigned int* slot0, unsigned int* slot1
) {
    float ox, oy;
    nvc_oct_encode(dx, dy, dz, &ox, &oy);
    float dt = fminf(fmaxf(log1pf(fminf(dist, 50.0f)) * 0.25f, 0.0f), 0.99999f);
    *slot0 = nvc_hash6((int)(nx * 8.0f), (int)(ny * 8.0f), (int)(nz * 8.0f),
                       (int)(ox * 8.0f), (int)(oy * 8.0f), (int)(dt * 4.0f), NVC_DIR_MASK);
    *slot1 = nvc_hash6((int)(nx * 16.0f), (int)(ny * 16.0f), (int)(nz * 16.0f),
                       (int)(ox * 16.0f), (int)(oy * 16.0f), (int)(dt * 8.0f), NVC_DIR_MASK);
}

__device__ __inline__ void nvc_build_features(
    const float* __restrict__ params,
    const float* __restrict__ wb,
    float px, float py, float pz,
    float dx, float dy, float dz, float dist,
    float* x_out
) {
    const int pos_res[4] = {8, 16, 32, 64};
    float nx, ny, nz;
    nvc_norm_pos(px, py, pz, wb, &nx, &ny, &nz);

    for (int lvl = 0; lvl < NVC_POS_LVLS; ++lvl) {
        float res = (float)pos_res[lvl];
        float fx = nx * res, fy = ny * res, fz = nz * res;
        int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
        float tx = fx - (float)ix, ty = fy - (float)iy, tz = fz - (float)iz;
        const float* base = params + NVC_POS_BASE + lvl * NVC_POS_LVL_SZ;
        float f0 = 0.0f, f1 = 0.0f;
        for (int c = 0; c < 8; ++c) {
            int cx = c & 1, cy = (c >> 1) & 1, cz = (c >> 2) & 1;
            float w = (cx ? tx : (1.0f - tx)) * (cy ? ty : (1.0f - ty)) * (cz ? tz : (1.0f - tz));
            unsigned int slot = nvc_hash3(ix + cx, iy + cy, iz + cz, NVC_POS_MASK);
            f0 += w * __ldg(&base[slot * 2 + 0]);
            f1 += w * __ldg(&base[slot * 2 + 1]);
        }
        x_out[lvl * 2 + 0] = f0;
        x_out[lvl * 2 + 1] = f1;
    }
    unsigned int d0, d1;
    nvc_dir_keys(nx, ny, nz, dx, dy, dz, dist, &d0, &d1);
    const float* db0 = params + NVC_DIR_BASE;
    const float* db1 = params + NVC_DIR_BASE + NVC_DIR_LVL_SZ;
    x_out[8]  = __ldg(&db0[d0 * 2 + 0]);
    x_out[9]  = __ldg(&db0[d0 * 2 + 1]);
    x_out[10] = __ldg(&db1[d1 * 2 + 0]);
    x_out[11] = __ldg(&db1[d1 * 2 + 1]);
    x_out[12] = dx;
    x_out[13] = dy;
    x_out[14] = dz;
    x_out[15] = log1pf(fminf(dist, 50.0f)) * 0.25f;
}

__device__ __inline__ float nvc_predict_mlp(
    const float* __restrict__ params,
    const float* __restrict__ wb,
    float px, float py, float pz,
    float dx, float dy, float dz, float dist
) {
    float x[NVC_IN_DIM];
    nvc_build_features(params, wb, px, py, pz, dx, dy, dz, dist, x);
    const float* mlp = params + NVC_MLP_BASE;
    float acc = __ldg(&mlp[NVC_OFF_B1]);
    for (int j = 0; j < NVC_H_DIM; ++j) {
        float z = __ldg(&mlp[NVC_OFF_B0 + j]);
        const float* row = mlp + NVC_OFF_W0 + j * NVC_IN_DIM;
        #pragma unroll
        for (int i = 0; i < NVC_IN_DIM; ++i) {
            z = fmaf(__ldg(&row[i]), x[i], z);
        }
        float h = (z > 0.0f) ? z : 0.0f;
        acc = fmaf(__ldg(&mlp[NVC_OFF_W1 + j]), h, acc);
    }
    return nvc_sigmoid(acc);
}

__device__ __inline__ float nvc_predict_hash_only(
    const float2* __restrict__ ema_tab,
    const float* __restrict__ wb,
    float px, float py, float pz,
    float dx, float dy, float dz, float dist
) {
    float nx, ny, nz;
    nvc_norm_pos(px, py, pz, wb, &nx, &ny, &nz);
    unsigned int d0, d1;
    nvc_dir_keys(nx, ny, nz, dx, dy, dz, dist, &d0, &d1);
    float2 e0 = __ldg(&ema_tab[d0]);
    float2 e1 = __ldg(&ema_tab[NVC_DIR_T + d1]);
    // Combine fine/coarse with Beta(1,1) Laplace prior so cold-start = 0.50 -> p = 1.0!
    float v0 = (e0.x + 1.0f) / (e0.y + 2.0f);
    float v1 = (e1.x + 1.0f) / (e1.y + 2.0f);
    float w1 = fminf(e1.y * 0.25f, 1.0f);
    return (1.0f - w1) * v0 + w1 * v1;
}

__device__ __inline__ float nvc_keep_prob(float v_hat, float p_min) {
    float vc = fminf(fmaxf(v_hat, 0.0f), 1.0f);
    float u = 4.0f * vc * (1.0f - vc);
    return fminf(fmaxf(p_min + (1.0f - p_min) * u, p_min), 1.0f);
}

#endif // HASH_NVC_COMMON_CUH
