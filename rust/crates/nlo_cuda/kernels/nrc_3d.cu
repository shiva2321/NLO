// Online Self-Consistent Neural Radiance Cache (3-Level Trilinear Feature Grid + Fourier + 4-Layer MLP + AdamW/EMA)

#define QUERY_STRIDE 16
#define MAX_TRAIN_DEPTH 3

#define G0 6
#define G1 12
#define G2 24
#define F_DIM 4

#define OFF_G0 0
#define OFF_G1 (G0 * G0 * G0 * F_DIM)                                 // 864
#define OFF_G2 (OFF_G1 + G1 * G1 * G1 * F_DIM)                        // 7776
#define GRID_PARAMS (OFF_G2 + G2 * G2 * G2 * F_DIM)                   // 63072

#define IN_DIM 48
#define H_DIM 32
#define OUT_DIM 3

#define OFF_W0 0
#define OFF_B0 (H_DIM * IN_DIM)                                       // 1536
#define OFF_W1 (OFF_B0 + H_DIM)                                       // 1568
#define OFF_B1 (OFF_W1 + H_DIM * H_DIM)                               // 2592
#define OFF_W2 (OFF_B1 + H_DIM)                                       // 2624
#define OFF_B2 (OFF_W2 + H_DIM * H_DIM)                               // 3648
#define OFF_W3 (OFF_B2 + H_DIM)                                       // 3680
#define OFF_B3 (OFF_W3 + OUT_DIM * H_DIM)                             // 3776
#define MLP_PARAMS (OFF_B3 + OUT_DIM)                                 // 3779
#define TOTAL_PARAMS (GRID_PARAMS + MLP_PARAMS)                       // 66851

__inline__ __device__ float softplus_f(float x) {
    if (x > 16.0f) return x;
    if (x < -16.0f) return expf(x);
    return log1pf(expf(x));
}

__inline__ __device__ float sigmoid_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__inline__ __device__ void grid_trilinear_coords(float px, int g_res, int* i0, int* i1, float* t) {
    float u = fminf(fmaxf((px + 1.0f) * 0.5f, 0.0f), 1.0f) * (float)(g_res - 1);
    int lo = min((int)floorf(u), g_res - 2);
    lo = max(lo, 0);
    *i0 = lo;
    *i1 = lo + 1;
    *t = u - (float)lo;
}

__device__ void encode_vertex(
    const float* geom,       // [QUERY_STRIDE]
    const float* grid_params,
    float* out_enc,          // [IN_DIM]
    int blind_zero
) {
    if (blind_zero) {
        for (int i = 0; i < IN_DIM; ++i) out_enc[i] = 0.0f;
        return;
    }

    float px = geom[0], py = geom[1], pz = geom[2];
    const int ress[3] = {G0, G1, G2};
    const int offs[3] = {OFF_G0, OFF_G1, OFF_G2};

    for (int lvl = 0; lvl < 3; ++lvl) {
        int r = ress[lvl];
        int off = offs[lvl];
        int x0, x1, y0, y1, z0, z1;
        float tx, ty, tz;
        grid_trilinear_coords(px, r, &x0, &x1, &tx);
        grid_trilinear_coords(py, r, &y0, &y1, &ty);
        grid_trilinear_coords(pz, r, &z0, &z1, &tz);

        float wx0 = 1.0f - tx, wy0 = 1.0f - ty, wz0 = 1.0f - tz;
        int xs[2] = {x0, x1}, ys[2] = {y0, y1}, zs[2] = {z0, z1};
        float wx[2] = {wx0, tx}, wy[2] = {wy0, ty}, wz[2] = {wz0, tz};

        float acc[F_DIM] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wy[dy] * wz[dz];
                    int idx = off + ((zs[dz] * r + ys[dy]) * r + xs[dx]) * F_DIM;
                    for (int f = 0; f < F_DIM; ++f) {
                        acc[f] += w * grid_params[idx + f];
                    }
                }
            }
        }
        for (int f = 0; f < F_DIM; ++f) {
            out_enc[lvl * F_DIM + f] = acc[f];
        }
    }

    // Fourier frequency encoding k=0..3 for (px, py, pz) -> 24 features [12..35]
    float coords[3] = {px, py, pz};
    int e_idx = 12;
    const float pi_v = 3.14159265f;
    for (int k = 0; k < 4; ++k) {
        float freq = pi_v * (float)(1 << k);
        for (int c = 0; c < 3; ++c) {
            float s, cv;
            sincosf(freq * coords[c], &s, &cv);
            out_enc[e_idx++] = s;
            out_enc[e_idx++] = cv;
        }
    }

    // Conditioning [36..47]
    out_enc[36] = geom[3];  // wo.x
    out_enc[37] = geom[4];  // wo.y
    out_enc[38] = geom[5];  // wo.z
    out_enc[39] = geom[6];  // n.x
    out_enc[40] = geom[7];  // n.y
    out_enc[41] = geom[8];  // n.z
    out_enc[42] = geom[12]; // rough
    out_enc[43] = geom[13]; // is_med
    out_enc[44] = geom[14]; // |dot(n, wo)|
    out_enc[45] = px * 0.5f;
    out_enc[46] = py * 0.5f;
    out_enc[47] = 1.0f;
}

__device__ void encode_grid_bwd_atomic(
    const float* geom,
    const float* grad_enc, // only reads [0..11]
    float* grad_grid,
    int blind_zero
) {
    if (blind_zero) return;
    float px = geom[0], py = geom[1], pz = geom[2];
    const int ress[3] = {G0, G1, G2};
    const int offs[3] = {OFF_G0, OFF_G1, OFF_G2};

    for (int lvl = 0; lvl < 3; ++lvl) {
        int r = ress[lvl];
        int off = offs[lvl];
        int x0, x1, y0, y1, z0, z1;
        float tx, ty, tz;
        grid_trilinear_coords(px, r, &x0, &x1, &tx);
        grid_trilinear_coords(py, r, &y0, &y1, &ty);
        grid_trilinear_coords(pz, r, &z0, &z1, &tz);

        float wx[2] = {1.0f - tx, tx}, wy[2] = {1.0f - ty, ty}, wz[2] = {1.0f - tz, tz};
        int xs[2] = {x0, x1}, ys[2] = {y0, y1}, zs[2] = {z0, z1};
        const float* ge = grad_enc + lvl * F_DIM;

        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    float w = wx[dx] * wy[dy] * wz[dz];
                    if (w == 0.0f) continue;
                    int idx = off + ((zs[dz] * r + ys[dy]) * r + xs[dx]) * F_DIM;
                    for (int f = 0; f < F_DIM; ++f) {
                        float g = w * ge[f];
                        if (g != 0.0f) atomicAdd(&grad_grid[idx + f], g);
                    }
                }
            }
        }
    }
}

// Single-pass shared-memory weight-cached SoA inference + splat kernel (zero intermediate global allocs)
extern "C" __global__ void nrc_eval_and_splat_soa_kernel(
    const float* __restrict__ q_geom_soa, // (16, total_pix)
    const float* __restrict__ q_thru_soa, // (3, total_pix)
    const float* __restrict__ params_ema,
    float* __restrict__ hdr_out,
    int total_pix, int blind_zero
) {
    __shared__ float s_mlp[MLP_PARAMS];
    const float* g_mlp = params_ema + GRID_PARAMS;
    for (int i = threadIdx.x; i < MLP_PARAMS; i += blockDim.x) {
        s_mlp[i] = g_mlp[i];
    }
    __syncthreads();

    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= total_pix) return;
    if (q_geom_soa[15 * total_pix + pix] < 0.5f) return;

    float geom[15];
    geom[0]  = q_geom_soa[0  * total_pix + pix];
    geom[1]  = q_geom_soa[1  * total_pix + pix];
    geom[2]  = q_geom_soa[2  * total_pix + pix];
    geom[3]  = q_geom_soa[3  * total_pix + pix];
    geom[4]  = q_geom_soa[4  * total_pix + pix];
    geom[5]  = q_geom_soa[5  * total_pix + pix];
    geom[6]  = q_geom_soa[6  * total_pix + pix];
    geom[7]  = q_geom_soa[7  * total_pix + pix];
    geom[8]  = q_geom_soa[8  * total_pix + pix];
    geom[9]  = q_geom_soa[9  * total_pix + pix];
    geom[10] = q_geom_soa[10 * total_pix + pix];
    geom[11] = q_geom_soa[11 * total_pix + pix];
    geom[12] = q_geom_soa[12 * total_pix + pix];
    geom[13] = q_geom_soa[13 * total_pix + pix];
    geom[14] = q_geom_soa[14 * total_pix + pix];

    float x[IN_DIM];
    encode_vertex(geom, params_ema, x, blind_zero);

    float h_a[H_DIM];
    float h_b[H_DIM];

    const float* W0 = s_mlp + OFF_W0;
    const float* B0 = s_mlp + OFF_B0;
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B0[o];
        const float* wr = W0 + o * IN_DIM;
        for (int k = 0; k < IN_DIM; ++k) acc = fmaf(x[k], wr[k], acc);
        h_a[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }

    const float* W1 = s_mlp + OFF_W1;
    const float* B1 = s_mlp + OFF_B1;
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B1[o];
        const float* wr = W1 + o * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        h_b[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }

    const float* W2 = s_mlp + OFF_W2;
    const float* B2 = s_mlp + OFF_B2;
    for (int o = 0; o < H_DIM; ++o) {
        float acc = B2[o];
        const float* wr = W2 + o * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_b[k], wr[k], acc);
        h_a[o] = (acc > 0.0f) ? acc : (0.01f * acc);
    }

    const float* W3 = s_mlp + OFF_W3;
    const float* B3 = s_mlp + OFF_B3;
    for (int c = 0; c < 3; ++c) {
        float acc = B3[c];
        const float* wr = W3 + c * H_DIM;
        for (int k = 0; k < H_DIM; ++k) acc = fmaf(h_a[k], wr[k], acc);
        float alb_c = blind_zero ? 1.0f : geom[9 + c];
        float pred = softplus_f(acc) * alb_c;
        hdr_out[pix * 3 + c] += q_thru_soa[c * total_pix + pix] * pred;
    }
}

// Batched inference kernels (zero thread register spill)
extern "C" __global__ void nrc_encode_fixed_kernel(
    const float* __restrict__ geom,
    const float* __restrict__ params,
    float* __restrict__ out_enc,
    int N, int blind_zero
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const float* g = geom + row * QUERY_STRIDE;
    if (g[15] < 0.5f) return;
    encode_vertex(g, params, out_enc + row * IN_DIM, blind_zero);
}

extern "C" __global__ void nrc_linear_fwd_fixed_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    int N, int K, int O, int act_mode
) {
    __shared__ float tileX[16][16];
    __shared__ float tileW[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = (col < O) ? B[col] : 0.0f;
    int k_tiles = (K + 15) >> 4;
    for (int t = 0; t < k_tiles; ++t) {
        int kx = t * 16 + threadIdx.x;
        int kw = t * 16 + threadIdx.y;
        tileX[threadIdx.y][threadIdx.x] = (row < N && kx < K) ? X[row * K + kx] : 0.0f;
        tileW[threadIdx.y][threadIdx.x] = (col < O && kw < K) ? W[col * K + kw] : 0.0f;
        __syncthreads();
        for (int k = 0; k < 16; ++k) {
            acc = fmaf(tileX[threadIdx.y][k], tileW[k][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < N && col < O) {
        if (act_mode == 1 && acc < 0.0f) acc *= 0.01f;
        Y[row * O + col] = acc;
    }
}

extern "C" __global__ void nrc_splat_pred_kernel(
    const float* __restrict__ raw3,
    const float* __restrict__ q_geom,
    const float* __restrict__ q_thru,
    const int* __restrict__ q_pix,
    float* __restrict__ hdr_out,
    int q_offset, int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int qi = q_offset + i;
    const float* g = q_geom + qi * QUERY_STRIDE;
    if (g[15] < 0.5f) return;

    const float* rz = raw3 + i * 3;
    int pix = q_pix[qi];
    hdr_out[pix * 3 + 0] += q_thru[qi * 3 + 0] * softplus_f(rz[0]) * g[9];
    hdr_out[pix * 3 + 1] += q_thru[qi * 3 + 1] * softplus_f(rz[1]) * g[10];
    hdr_out[pix * 3 + 2] += q_thru[qi * 3 + 2] * softplus_f(rz[2]) * g[11];
}

// Backup self-consistent Bellman targets using precomputed batched tail_raw3
extern "C" __global__ void nrc_backup_targets_kernel(
    const float* __restrict__ step_geom,     // (M_rays * 3, 16)
    const float* __restrict__ step_direct_w, // (M_rays * 3, 6)
    const float* __restrict__ tail_geom,     // (M_rays, 16)
    const float* __restrict__ tail_raw3,     // (M_rays, 3)
    float* __restrict__ train_geom,          // (M_rays * 3, 16)
    float* __restrict__ train_target,        // (M_rays * 3, 3)
    int* __restrict__ train_count,           // (1)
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

        // Mild firefly guard on single-sample path backup stability
        float g_clamp = 50.0f;
        float t0 = fminf(fmaxf(G[0], 0.0f), g_clamp);
        float t1 = fminf(fmaxf(G[1], 0.0f), g_clamp);
        float t2 = fminf(fmaxf(G[2], 0.0f), g_clamp);

        int row = atomicAdd(train_count, 1);
        if (row < max_rows) {
            float* dst_g = train_geom + row * QUERY_STRIDE;
            for (int j = 0; j < QUERY_STRIDE; ++j) dst_g[j] = g[j];
            train_target[row * 3 + 0] = t0;
            train_target[row * 3 + 1] = t1;
            train_target[row * 3 + 2] = t2;
        }
    }
}

extern "C" __global__ void nrc_encode_batch_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ params,
    float* __restrict__ act0, // (max_rows, IN_DIM)
    const int* __restrict__ train_count,
    int max_rows, int blind_zero
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int n_valid = min(*train_count, max_rows);
    if (row >= n_valid) return;
    encode_vertex(train_geom + row * QUERY_STRIDE, params, act0 + row * IN_DIM, blind_zero);
}

// 16x16 shared-memory tiled linear forward: Y[N, O] = act(X[N, K] @ W[O, K]^T + B[O])
// act_mode: 0 = identity, 1 = LeakyReLU(0.01)
extern "C" __global__ void nrc_linear_fwd_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W, // (O, K)
    const float* __restrict__ B, // (O)
    float* __restrict__ Y,
    const int* __restrict__ train_count,
    int max_rows, int K, int O, int act_mode
) {
    __shared__ float tileX[16][16];
    __shared__ float tileW[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    int N = min(*train_count, max_rows);

    float acc = (col < O) ? B[col] : 0.0f;
    int k_tiles = (K + 15) >> 4;
    for (int t = 0; t < k_tiles; ++t) {
        int kx = t * 16 + threadIdx.x;
        int kw = t * 16 + threadIdx.y;
        tileX[threadIdx.y][threadIdx.x] = (row < N && kx < K) ? X[row * K + kx] : 0.0f;
        // tileW[ty][tx] holds W[col=bx*16+tx, k=t*16+ty]
        tileW[threadIdx.y][threadIdx.x] = (col < O && kw < K) ? W[col * K + kw] : 0.0f;
        __syncthreads();

        for (int k = 0; k < 16; ++k) {
            acc = fmaf(tileX[threadIdx.y][k], tileW[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < N && col < O) {
        if (act_mode == 1 && acc < 0.0f) acc *= 0.01f;
        Y[row * O + col] = acc;
    }
}

// Relative-L2 HDR Loss gradient at output layer (`raw3` -> `d_raw3`)
extern "C" __global__ void nrc_rel_l2_loss_bwd_kernel(
    const float* __restrict__ raw3,         // (N, 3)
    const float* __restrict__ train_geom,   // (N, 16)
    const float* __restrict__ train_target, // (N, 3)
    float* __restrict__ d_raw3,             // (N, 3)
    const int* __restrict__ train_count,
    int max_rows, int blind_zero
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int N = min(*train_count, max_rows);
    if (row >= N) return;

    float inv_n = 1.0f / (float)max(N, 1);
    const float* g = train_geom + row * QUERY_STRIDE;
    const float* tgt = train_target + row * 3;
    const float* rz = raw3 + row * 3;
    float* dz = d_raw3 + row * 3;

    float sp[3], sig[3], pred[3];
    for (int c = 0; c < 3; ++c) {
        float alb_c = blind_zero ? 1.0f : g[9 + c];
        sp[c] = softplus_f(rz[c]);
        sig[c] = sigmoid_fast(rz[c]);
        pred[c] = alb_c * sp[c];
    }

    float denom_base = 0.01f + (pred[0] * pred[0] + pred[1] * pred[1] + pred[2] * pred[2]) * (1.0f / 3.0f);
    float scale = (2.0f / 3.0f) * inv_n / denom_base;
    for (int c = 0; c < 3; ++c) {
        float alb_c = blind_zero ? 1.0f : g[9 + c];
        float diff = pred[c] - tgt[c];
        float grad = scale * diff * alb_c * sig[c];
        dz[c] = fminf(fmaxf(grad, -5.0f), 5.0f);
    }
}

// 16x16 tiled activation backward: dX[N, K] = (dY[N, O] @ W[O, K]) * dAct(X[N, K])
extern "C" __global__ void nrc_linear_bwd_act_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ W,     // (O, K)
    const float* __restrict__ X_act, // (N, K) post-activation (LeakyReLU sign preserved!)
    float* __restrict__ dX,
    const int* __restrict__ train_count,
    int max_rows, int K, int O, int apply_lrelu_bwd
) {
    __shared__ float tileDY[16][16];
    __shared__ float tileW[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x; // k in [0, K)
    int N = min(*train_count, max_rows);

    float acc = 0.0f;
    int o_tiles = (O + 15) >> 4;
    for (int t = 0; t < o_tiles; ++t) {
        int oy = t * 16 + threadIdx.x;
        int ow = t * 16 + threadIdx.y;
        tileDY[threadIdx.y][threadIdx.x] = (row < N && oy < O) ? dY[row * O + oy] : 0.0f;
        tileW[threadIdx.y][threadIdx.x]  = (ow < O && col < K) ? W[ow * K + col] : 0.0f;
        __syncthreads();

        for (int o = 0; o < 16; ++o) {
            acc = fmaf(tileDY[threadIdx.y][o], tileW[o][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < N && col < K) {
        if (apply_lrelu_bwd && X_act[row * K + col] < 0.0f) acc *= 0.01f;
        dX[row * K + col] = acc;
    }
}

// Parameter gradient accumulation: dW[O, K] = sum_{n < N} dY[n, O] * X[n, K], db[O] = sum_n dY[n, O]
// Grid: (div_ceil(K, 16), div_ceil(O, 16), split_n)
extern "C" __global__ void nrc_linear_bwd_w_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW,
    float* __restrict__ db,
    const int* __restrict__ train_count,
    int max_rows, int K, int O
) {
    __shared__ float tileDY[16][16];
    __shared__ float tileX[16][16];

    int col_k = blockIdx.x * 16 + threadIdx.x; // k in [0, K)
    int row_o = blockIdx.y * 16 + threadIdx.y; // o in [0, O)
    int N = min(*train_count, max_rows);
    int split_idx = blockIdx.z;
    int num_splits = gridDim.z;
    int chunk = (N + num_splits - 1) / num_splits;
    int n_start = split_idx * chunk;
    int n_end = min(n_start + chunk, N);

    float acc = 0.0f;
    for (int t = n_start; t < n_end; t += 16) {
        int ny_dy = t + threadIdx.x;
        int ny_x  = t + threadIdx.y;
        tileDY[threadIdx.y][threadIdx.x] = (row_o < O && ny_dy < n_end) ? dY[ny_dy * O + row_o] : 0.0f;
        tileX[threadIdx.y][threadIdx.x]  = (col_k < K && ny_x < n_end)  ? X[ny_x * K + col_k]   : 0.0f;
        __syncthreads();

        for (int i = 0; i < 16; ++i) {
            acc = fmaf(tileDY[threadIdx.y][i], tileX[i][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row_o < O && col_k < K && acc != 0.0f) {
        atomicAdd(&dW[row_o * K + col_k], acc);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && row_o < O && db != nullptr) {
        float b_acc = 0.0f;
        for (int n = n_start; n < n_end; ++n) {
            b_acc += dY[n * O + row_o];
        }
        if (b_acc != 0.0f) atomicAdd(&db[row_o], b_acc);
    }
}

extern "C" __global__ void nrc_grid_bwd_kernel(
    const float* __restrict__ train_geom,
    const float* __restrict__ d_act0,
    float* __restrict__ grad_grid,
    const int* __restrict__ train_count,
    int max_rows, int blind_zero
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int N = min(*train_count, max_rows);
    if (row >= N) return;
    encode_grid_bwd_atomic(train_geom + row * QUERY_STRIDE, d_act0 + row * IN_DIM, grad_grid, blind_zero);
}

// Fused AdamW + EMA update + gradient zeroing
extern "C" __global__ void nrc_adamw_ema_step_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ grads,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int total_params, int grid_params,
    float lr, float wd, float beta1, float beta2,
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
    float eff_lr = (i < grid_params) ? (lr * 2.0f) : lr;
    if (i >= grid_params && wd > 0.0f) {
        p *= (1.0f - eff_lr * wd);
    }
    p -= eff_lr * m_hat / (sqrtf(v_hat) + 1e-8f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}
