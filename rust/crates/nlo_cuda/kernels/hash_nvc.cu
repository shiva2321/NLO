// Online Neural Visibility Cache (NVC) training & EMA kernels (exp_042 Path B).

#include "hash_nvc_common.cuh"

// Each training record is 8 floats: [px, py, pz, dx, dy, dz, dist, v_ray (0 or 1)].
extern "C" __global__ void nvc_zero_grads_kernel(float* __restrict__ grads, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) grads[i] = 0.0f;
}

extern "C" __global__ void nvc_train_bce_kernel(
    const float* __restrict__ params,
    const float* __restrict__ wb,
    const float4* __restrict__ train_rec, // 2 float4s per record: (px,py,pz,dist), (dx,dy,dz,v_ray)
    const int*    __restrict__ train_cnt,
    float*        __restrict__ grads,
    int cap
) {
    __shared__ float s_mlp_g[NVC_MLP_TOTAL];
    int tid = threadIdx.x;
    for (int i = tid; i < NVC_MLP_TOTAL; i += blockDim.x) {
        s_mlp_g[i] = 0.0f;
    }
    __syncthreads();

    int n = min(train_cnt[4], cap);
    int r = blockIdx.x * blockDim.x + tid;
    if (r < n) {
        float4 a = __ldg(&train_rec[r * 2 + 0]);
        float4 b = __ldg(&train_rec[r * 2 + 1]);
        float px = a.x, py = a.y, pz = a.z, dist = a.w;
        float dx = b.x, dy = b.y, dz = b.z, v_ray = b.w;

        float x[NVC_IN_DIM];
        nvc_build_features(params, wb, px, py, pz, dx, dy, dz, dist, x);

        const float* mlp = params + NVC_MLP_BASE;
        float z0[NVC_H_DIM], h0[NVC_H_DIM];
        float logit = __ldg(&mlp[NVC_OFF_B1]);
        for (int j = 0; j < NVC_H_DIM; ++j) {
            float z = __ldg(&mlp[NVC_OFF_B0 + j]);
            const float* row = mlp + NVC_OFF_W0 + j * NVC_IN_DIM;
            #pragma unroll
            for (int i = 0; i < NVC_IN_DIM; ++i) {
                z = fmaf(__ldg(&row[i]), x[i], z);
            }
            z0[j] = z;
            float hv = (z > 0.0f) ? z : 0.0f;
            h0[j] = hv;
            logit = fmaf(__ldg(&mlp[NVC_OFF_W1 + j]), hv, logit);
        }
        float v_hat = nvc_sigmoid(logit);
        float inv_n = 1.0f / fmaxf((float)n, 1.0f);
        float g_logit = (v_hat - v_ray) * inv_n;

        atomicAdd(&s_mlp_g[NVC_OFF_B1], g_logit);
        float dx_g[NVC_IN_DIM];
        #pragma unroll
        for (int i = 0; i < NVC_IN_DIM; ++i) dx_g[i] = 0.0f;

        for (int j = 0; j < NVC_H_DIM; ++j) {
            atomicAdd(&s_mlp_g[NVC_OFF_W1 + j], g_logit * h0[j]);
            float dz0 = (z0[j] > 0.0f) ? (g_logit * __ldg(&mlp[NVC_OFF_W1 + j])) : 0.0f;
            if (dz0 != 0.0f) {
                atomicAdd(&s_mlp_g[NVC_OFF_B0 + j], dz0);
                const float* row = mlp + NVC_OFF_W0 + j * NVC_IN_DIM;
                #pragma unroll
                for (int i = 0; i < NVC_IN_DIM; ++i) {
                    atomicAdd(&s_mlp_g[NVC_OFF_W0 + j * NVC_IN_DIM + i], dz0 * x[i]);
                    dx_g[i] = fmaf(dz0, __ldg(&row[i]), dx_g[i]);
                }
            }
        }

        // Hash grid gradient scatter (spatial trilinear + directional cells)
        float nx, ny, nz;
        nvc_norm_pos(px, py, pz, wb, &nx, &ny, &nz);
        const int pos_res[4] = {8, 16, 32, 64};
        for (int lvl = 0; lvl < NVC_POS_LVLS; ++lvl) {
            float g0 = dx_g[lvl * 2 + 0], g1 = dx_g[lvl * 2 + 1];
            float res = (float)pos_res[lvl];
            float fx = nx * res, fy = ny * res, fz = nz * res;
            int ix = (int)floorf(fx), iy = (int)floorf(fy), iz = (int)floorf(fz);
            float tx = fx - (float)ix, ty = fy - (float)iy, tz = fz - (float)iz;
            float* gbase = grads + NVC_POS_BASE + lvl * NVC_POS_LVL_SZ;
            for (int c = 0; c < 8; ++c) {
                int cx = c & 1, cy = (c >> 1) & 1, cz = (c >> 2) & 1;
                float w = (cx ? tx : (1.0f - tx)) * (cy ? ty : (1.0f - ty)) * (cz ? tz : (1.0f - tz));
                unsigned int slot = nvc_hash3(ix + cx, iy + cy, iz + cz, NVC_POS_MASK);
                atomicAdd(&gbase[slot * 2 + 0], w * g0);
                atomicAdd(&gbase[slot * 2 + 1], w * g1);
            }
        }
        unsigned int d0, d1;
        nvc_dir_keys(nx, ny, nz, dx, dy, dz, dist, &d0, &d1);
        atomicAdd(&grads[NVC_DIR_BASE + d0 * 2 + 0], dx_g[8]);
        atomicAdd(&grads[NVC_DIR_BASE + d0 * 2 + 1], dx_g[9]);
        atomicAdd(&grads[NVC_DIR_BASE + NVC_DIR_LVL_SZ + d1 * 2 + 0], dx_g[10]);
        atomicAdd(&grads[NVC_DIR_BASE + NVC_DIR_LVL_SZ + d1 * 2 + 1], dx_g[11]);
    }
    __syncthreads();
    for (int i = tid; i < NVC_MLP_TOTAL; i += blockDim.x) {
        if (s_mlp_g[i] != 0.0f) {
            atomicAdd(&grads[NVC_MLP_BASE + i], s_mlp_g[i]);
        }
    }
}

extern "C" __global__ void nvc_adamw_step_kernel(
    float* __restrict__ params,
    float* __restrict__ grads,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int n, float lr, float bc1_inv, float bc2_inv
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Scale sparse hash grads gently so single-hit buckets still move briskly without exploding
    float g = grads[i];
    grads[i] = 0.0f;
    if (i < NVC_MLP_BASE) {
        if (g == 0.0f) return;
        g *= 32.0f;
    }
    float m = 0.9f * m_buf[i] + 0.1f * g;
    float v = 0.99f * v_buf[i] + 0.01f * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    float mh = m * bc1_inv;
    float vh = v * bc2_inv;
    float p = params[i];
    float wd = (i >= NVC_MLP_BASE) ? 1e-4f : 1e-5f;
    params[i] = p * (1.0f - lr * wd) - lr * (mh / (sqrtf(vh) + 1e-6f));
}

extern "C" __global__ void nvc_ema_decay_kernel(float2* __restrict__ ema_tab, int n, float decay) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 e = ema_tab[i];
    ema_tab[i] = make_float2(e.x * decay, e.y * decay);
}

extern "C" __global__ void nvc_ema_update_kernel(
    const float* __restrict__ wb,
    const float4* __restrict__ train_rec,
    const int*    __restrict__ train_cnt,
    float2*       __restrict__ ema_tab,
    int cap
) {
    int n = min(train_cnt[4], cap);
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    float4 a = __ldg(&train_rec[r * 2 + 0]);
    float4 b = __ldg(&train_rec[r * 2 + 1]);
    float nx, ny, nz;
    nvc_norm_pos(a.x, a.y, a.z, wb, &nx, &ny, &nz);
    unsigned int d0, d1;
    nvc_dir_keys(nx, ny, nz, b.x, b.y, b.z, a.w, &d0, &d1);
    atomicAdd(&ema_tab[d0].x, b.w);
    atomicAdd(&ema_tab[d0].y, 1.0f);
    atomicAdd(&ema_tab[NVC_DIR_T + d1].x, b.w);
    atomicAdd(&ema_tab[NVC_DIR_T + d1].y, 1.0f);
}
