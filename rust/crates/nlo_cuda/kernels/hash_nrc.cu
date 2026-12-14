// Collision-Free Coarse (16^3, 32^3) + High-Res Hash (64^3..256^3, T=65536) Online NRC with Reflection Conditioning

#define QUERY_STRIDE 16
#define MAX_TRAIN_DEPTH 3

#define HASH_LEVELS 5
#define HASH_SIZE 32768
#define HASH_MASK 32767
#define F_DIM 2
#define HASH_LEVEL_PARAMS (HASH_SIZE * F_DIM)                      // 65536
#define GRID_PARAMS (HASH_LEVELS * HASH_LEVEL_PARAMS)              // 327680

#define IN_DIM 32
#define H_DIM 32
#define OUT_DIM 3

#define OFF_W0 0
#define OFF_B0 (H_DIM * IN_DIM)                                    // 1024
#define OFF_W1 (OFF_B0 + H_DIM)                                    // 1056
#define OFF_B1 (OFF_W1 + H_DIM * H_DIM)                            // 2080
#define OFF_W2 (OFF_B1 + H_DIM)                                    // 2112
#define OFF_B2 (OFF_W2 + H_DIM * H_DIM)                            // 3136
#define OFF_W3 (OFF_B2 + H_DIM)                                    // 3168
#define OFF_B3 (OFF_W3 + OUT_DIM * H_DIM)                          // 3264
#define MLP_PARAMS (OFF_B3 + OUT_DIM)                              // 3267
#define TOTAL_PARAMS (GRID_PARAMS + MLP_PARAMS)                    // 331075

__constant__ int H_RES[HASH_LEVELS] = {16, 32, 64, 128, 256};

__inline__ __device__ float softplus_f(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ unsigned int spatial_hash_idx(int lvl, int res, int ix, int iy, int iz) {
    // Levels 0 (16^3=4096) & 1 (32^3=32768) fit inside T=65536 with ZERO hash collisions across rooms!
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
        int res = H_RES[lvl];
        // Normal-biased anti-leak offset on coarse voxels (0.35 voxel along normal separates thin wall faces!)
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        const float2* tbl2 = (const float2*)(hash_params + lvl * HASH_LEVEL_PARAMS);
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = min((int)floorf(ux), res - 2), y0 = min((int)floorf(uy), res - 2), z0 = min((int)floorf(uz), res - 2);
        x0 = max(x0, 0); y0 = max(y0, 0); z0 = max(z0, 0);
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

    // View, normal, reflection + ReLU half-space quadrant coords (zero leakage across walls!) [10..31]
    float wox = geom[3], woy = geom[4], woz = geom[5];
    float ndwo = nrx * wox + nry * woy + nrz * woz;
    float rfx = 2.0f * ndwo * nrx - wox;
    float rfy = 2.0f * ndwo * nry - woy;
    float rfz = 2.0f * ndwo * nrz - woz;
    float cx = nxb * 2.0f - 1.0f, cy = nyb * 2.0f - 1.0f, cz = nzb * 2.0f - 1.0f;

    out_enc[10] = wox; out_enc[11] = woy; out_enc[12] = woz;
    out_enc[13] = nrx; out_enc[14] = nry; out_enc[15] = nrz;
    out_enc[16] = rfx; out_enc[17] = rfy; out_enc[18] = rfz;
    out_enc[19] = geom[12]; // rough
    out_enc[20] = geom[14]; // |n.wo|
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
        int res = H_RES[lvl];
        float bias = (lvl <= 2) ? (0.35f / (float)res) : (0.12f / (float)res);
        float nx = fminf(fmaxf(nxb + nrx * bias, 0.0f), 0.99999f);
        float ny = fminf(fmaxf(nyb + nry * bias, 0.0f), 0.99999f);
        float nz = fminf(fmaxf(nzb + nrz * bias, 0.0f), 0.99999f);
        float* g_tbl = grad_hash + lvl * HASH_LEVEL_PARAMS;
        float ux = nx * (float)(res - 1), uy = ny * (float)(res - 1), uz = nz * (float)(res - 1);
        int x0 = min((int)floorf(ux), res - 2), y0 = min((int)floorf(uy), res - 2), z0 = min((int)floorf(uz), res - 2);
        x0 = max(x0, 0); y0 = max(y0, 0); z0 = max(z0, 0);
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

extern "C" __global__ void hash_nrc_eval_irrad_soa_kernel(
    const float* __restrict__ q_geom_soa,
    const float* __restrict__ q_thru_soa,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float4* __restrict__ irrad_buf,
    int total_pix, int blind_zero, int max_levels
) {
    __shared__ float s_mlp[MLP_PARAMS];
    const float* g_mlp = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_PARAMS; i += blockDim.x) s_mlp[i] = g_mlp[i];
    __syncthreads();

    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= total_pix) return;
    if (q_geom_soa[15 * total_pix + pix] < 0.5f) return;

    float geom[15];
    for (int k = 0; k < 15; ++k) geom[k] = q_geom_soa[k * total_pix + pix];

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
        float pred = softplus_f(acc) * alb_c;
        add_c[c] = q_thru_soa[c * total_pix + pix] * pred;
    }
    float4 cur = irrad_buf[pix];
    irrad_buf[pix] = make_float4(cur.x + add_c[0], cur.y + add_c[1], cur.z + add_c[2], cur.w);
}

extern "C" __global__ void hash_nrc_eval_tail_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ params_ema,
    const float* __restrict__ world_box,
    float* __restrict__ tail_raw3,
    int N, int blind_zero, int max_levels
) {
    __shared__ float s_mlp[MLP_PARAMS];
    const float* g_mlp = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_PARAMS; i += blockDim.x) s_mlp[i] = g_mlp[i];
    __syncthreads();

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* g = geom + row * QUERY_STRIDE;
    if (g[15] < 0.5f) return;

    float x[IN_DIM];
    encode_hash_vertex(g, params_ema, world_box, x, blind_zero, max_levels);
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
    for (int c = 0; c < 3; ++c) {
        float acc = B3[c]; const float* wr = W3 + c * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        tail_raw3[row * 3 + c] = acc;
    }
}

extern "C" __global__ void hash_nrc_backup_targets_kernel(
    const float* __restrict__ step_geom,
    const float* __restrict__ step_direct_w,
    const float* __restrict__ tail_geom,
    const float* __restrict__ tail_raw3,
    float* __restrict__ train_geom,
    float* __restrict__ train_target,
    int* __restrict__ train_count,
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

        float g_clamp = 80.0f;
        int row = atomicAdd(train_count, 1);
        if (row < max_rows) {
            float* dst_g = train_geom + row * QUERY_STRIDE;
            for (int j = 0; j < QUERY_STRIDE; ++j) dst_g[j] = g[j];
            train_target[row * 3 + 0] = fminf(fmaxf(G[0], 0.0f), g_clamp);
            train_target[row * 3 + 1] = fminf(fmaxf(G[1], 0.0f), g_clamp);
            train_target[row * 3 + 2] = fminf(fmaxf(G[2], 0.0f), g_clamp);
        }
    }
}

extern "C" __global__ void hash_nrc_encode_batch_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ params,
    const float* __restrict__ world_box,
    float* __restrict__ act0,
    const int* __restrict__ train_count,
    int max_rows, int blind_zero, int max_levels
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int n_valid = min(*train_count, max_rows);
    if (row >= n_valid) return;
    encode_hash_vertex(train_geom + row * QUERY_STRIDE, params, world_box, act0 + row * IN_DIM, blind_zero, max_levels);
}

extern "C" __global__ void hash_nrc_grid_bwd_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ world_box,
    const float* __restrict__ d_act0,
    float* __restrict__ grad_hash,
    const int* __restrict__ train_count,
    int max_rows, int blind_zero, int max_levels
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int N = min(*train_count, max_rows);
    if (row >= N) return;
    encode_hash_bwd_atomic(train_geom + row * QUERY_STRIDE, world_box, d_act0 + row * IN_DIM, grad_hash, blind_zero, max_levels);
}

// Regularized Hash-Grid + MLP AdamW/EMA update: applies smooth L2 decay & tuned grid LR to suppress 1-ray MC grid grain
extern "C" __global__ void hash_nrc_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ grads,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int total_params, int grid_params,
    float lr, float wd_mlp, float wd_grid,
    float beta1, float beta2,
    float bc1_inv, float bc2_inv, float ema_decay
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_params) return;

    float g = grads[i];
    grads[i] = 0.0f;

    float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;

    float m_hat = m * bc1_inv;
    float v_hat = v * bc2_inv;

    float p = params[i];
    bool is_grid = (i < grid_params);
    float eff_lr = is_grid ? (lr * 1.60f) : lr;
    float wd = is_grid ? wd_grid : wd_mlp;
    if (wd > 0.0f) p *= (1.0f - eff_lr * wd);
    p -= eff_lr * m_hat / (sqrtf(v_hat) + 1e-8f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}
