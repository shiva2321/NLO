// Zero-Offline-Data Online Nonlinear Noise2Noise Kernel-Predicting Filter + NRD-Style ReBLUR Invariants (exp_027)
//
// Zero pre-trained weights, zero offline dataset, zero unconstrained RGB generation:
//   - Always predicts convex / bounded filter parameters (temporal alphas, tangent-plane strictness,
//     tonemapped YCoCg luma+chroma bandwidths, spatial decay scales) applied strictly to real ray-traced samples.
//   - Trained live per frame on 2,048 statistically independent split-sample path-tracer targets (y_B)
//     via unbiased stop-gradient relative-HDR Noise2Noise loss.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define KPN_IN_DIM      20
#define KPN_H_DIM       32
#define KPN_OUT_DIM     8
#define KPN_HASH_BUCKETS 2048
#define KPN_HASH_LEVELS  2
#define KPN_HASH_DIM    4
#define KPN_HASH_PARAMS (KPN_HASH_BUCKETS * KPN_HASH_LEVELS * KPN_HASH_DIM) // 16384
#define KPN_W0_OFF      KPN_HASH_PARAMS
#define KPN_B0_OFF      (KPN_W0_OFF + KPN_H_DIM * KPN_IN_DIM)   // +640 = 17024
#define KPN_W1_OFF      (KPN_B0_OFF + KPN_H_DIM)                // +32  = 17056
#define KPN_B1_OFF      (KPN_W1_OFF + KPN_H_DIM * KPN_H_DIM)    // +1024 = 18080
#define KPN_W2_OFF      (KPN_B1_OFF + KPN_H_DIM)                // +32  = 18112
#define KPN_B2_OFF      (KPN_W2_OFF + KPN_OUT_DIM * KPN_H_DIM)  // +256 = 18368
#define KPN_TOTAL_PARAMS (KPN_B2_OFF + KPN_OUT_DIM)             // 18376

__inline__ __device__ float kpn_luma3(float3 v) {
    return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
}

__inline__ __device__ float kpn_luma4(float4 v) {
    return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
}

__inline__ __device__ float3 kpn_tonemap_karis(float3 c) {
    float l = fmaxf(kpn_luma3(c), 0.0f);
    float inv = 1.0f / (1.0f + l);
    return make_float3(fmaxf(c.x, 0.0f) * inv, fmaxf(c.y, 0.0f) * inv, fmaxf(c.z, 0.0f) * inv);
}

__inline__ __device__ float3 kpn_untonemap_karis(float3 c) {
    float l = fminf(fmaxf(kpn_luma3(c), 0.0f), 0.995f);
    float inv = 1.0f / fmaxf(1.0f - l, 0.005f);
    return make_float3(fmaxf(c.x, 0.0f) * inv, fmaxf(c.y, 0.0f) * inv, fmaxf(c.z, 0.0f) * inv);
}

__inline__ __device__ float3 kpn_rgb_to_ycocg(float3 c) {
    float co = c.x - c.z;
    float tmp = c.z + co * 0.5f;
    float cg = c.y - tmp;
    float y = tmp + cg * 0.5f;
    return make_float3(y, co, cg);
}

__inline__ __device__ float3 kpn_ycocg_to_rgb(float3 c) {
    float tmp = c.x - c.z * 0.5f;
    float g = c.z + tmp;
    float b = tmp - c.y * 0.5f;
    float r = b + c.y;
    return make_float3(fmaxf(r, 0.0f), fmaxf(g, 0.0f), fmaxf(b, 0.0f));
}

__inline__ __device__ float kpn_aces_tm(float x) {
    x = fmaxf(x, 0.0f);
    return fminf(fmaxf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f), 1.0f);
}

__inline__ __device__ unsigned int kpn_lin_to_srgb_u8(float x) {
    float t = kpn_aces_tm(x);
    float s = (t <= 0.0031308f) ? (12.92f * t) : (1.055f * powf(t, 1.0f / 2.4f) - 0.055f);
    int b = (int)(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f + 0.5f);
    return (unsigned int)b;
}

__inline__ __device__ unsigned int kpn_hash_grid3(int x, int y, int z, int lvl) {
    unsigned int ux = (unsigned int)x * 73856093U;
    unsigned int uy = (unsigned int)y * 19349663U;
    unsigned int uz = (unsigned int)z * 83492791U;
    unsigned int ul = (unsigned int)lvl * 2654435761U;
    return (ux ^ uy ^ uz ^ ul) & (KPN_HASH_BUCKETS - 1U);
}

__inline__ __device__ void kpn_lookup_hash_features(
    const float* __restrict__ params,
    float3 pos,
    const float* __restrict__ world_box,
    float* __restrict__ out4,
    unsigned int* __restrict__ out_buckets
) {
    float mn0 = world_box[0], mn1 = world_box[1], mn2 = world_box[2];
    float inv0 = world_box[3], inv1 = world_box[4], inv2 = world_box[5];
    float nx = fminf(fmaxf((pos.x - mn0) * inv0, 0.0f), 0.9999f);
    float ny = fminf(fmaxf((pos.y - mn1) * inv1, 0.0f), 0.9999f);
    float nz = fminf(fmaxf((pos.z - mn2) * inv2, 0.0f), 0.9999f);

    #pragma unroll
    for (int d = 0; d < KPN_HASH_DIM; ++d) out4[d] = 0.0f;

    const float res_tbl[2] = {12.0f, 36.0f};
    #pragma unroll
    for (int lvl = 0; lvl < KPN_HASH_LEVELS; ++lvl) {
        int gx = (int)floorf(nx * res_tbl[lvl]);
        int gy = (int)floorf(ny * res_tbl[lvl]);
        int gz = (int)floorf(nz * res_tbl[lvl]);
        unsigned int b = kpn_hash_grid3(gx, gy, gz, lvl);
        out_buckets[lvl] = b;
        int base = (lvl * KPN_HASH_BUCKETS + (int)b) * KPN_HASH_DIM;
        #pragma unroll
        for (int d = 0; d < KPN_HASH_DIM; ++d) {
            out4[d] += params[base + d];
        }
    }
}

__inline__ __device__ void kpn_build_pixel_features(
    int pix, int W, int H, int has_prev,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ g_spec_alb,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float*  __restrict__ spec_hit_t,
    const float*  __restrict__ diff_hist_prev,
    const float*  __restrict__ spec_hist_prev,
    const float*  __restrict__ kpn_params,
    const float*  __restrict__ world_box,
    float cx, float cy, float cz,
    float* __restrict__ feat20,
    unsigned int* __restrict__ out_buckets
) {
    float4 pt = __ldg(&g_pos_t[pix]);
    float4 nr = __ldg(&g_norm_r[pix]);
    float4 sa = __ldg(&g_spec_alb[pix]);
    float4 dr = __ldg(&diff_raw[pix]);
    float4 sr = __ldg(&spec_raw[pix]);
    float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;

    int x = pix % W, y = pix / W;
    float ld0 = fmaxf(kpn_luma4(dr), 0.0f);
    float ls0 = fmaxf(kpn_luma4(sr), 0.0f);
    float3 kc0 = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(dr.x, dr.y, dr.z)));
    float3 ks0 = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(sr.x, sr.y, sr.z)));

    float dm1 = ld0, dm2 = ld0 * ld0;
    float sm1 = ls0, sm2 = ls0 * ls0;
    float dl_grad = 0.0f, dc_grad = 0.0f, sl_grad = 0.0f;
    float plane_lap = 0.0f;
    float mat_edges = 0.0f;
    unsigned int mid_c = __ldg(&g_mat_id[pix]);

    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    float cnt = 1.0f;
    for (int k = 0; k < 4; ++k) {
        int qx = x + ox[k], qy = y + oy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) { mat_edges += 0.25f; continue; }
        int qp = qy * W + qx;
        float4 ptq = __ldg(&g_pos_t[qp]);
        if (ptq.w < 0.0f) { mat_edges += 0.25f; continue; }
        if (__ldg(&g_mat_id[qp]) != mid_c) mat_edges += 0.25f;
        float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
        plane_lap += dp / fmaxf(0.02f * pt.w, 0.008f);

        float4 drq = __ldg(&diff_raw[qp]);
        float4 srq = __ldg(&spec_raw[qp]);
        float ldq = fmaxf(kpn_luma4(drq), 0.0f);
        float lsq = fmaxf(kpn_luma4(srq), 0.0f);
        dm1 += ldq; dm2 += ldq * ldq;
        sm1 += lsq; sm2 += lsq * lsq;
        float3 kcq = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(drq.x, drq.y, drq.z)));
        float3 ksq = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(srq.x, srq.y, srq.z)));
        dl_grad += fabsf(kc0.x - kcq.x);
        dc_grad += fabsf(kc0.y - kcq.y) + fabsf(kc0.z - kcq.z);
        sl_grad += fabsf(ks0.x - ksq.x);
        cnt += 1.0f;
    }
    float inv_c = 1.0f / cnt;
    float d_mu = dm1 * inv_c, s_mu = sm1 * inv_c;
    float d_std = sqrtf(fmaxf(dm2 * inv_c - d_mu * d_mu, 0.0f));
    float s_std = sqrtf(fmaxf(sm2 * inv_c - s_mu * s_mu, 0.0f));

    float vx = cx - pt.x, vy = cy - pt.y, vz = cz - pt.z;
    float inv_v = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f));
    float ndv = fminf(fmaxf((vx * nr.x + vy * nr.y + vz * nr.z) * inv_v, 0.0f), 1.0f);

    float hd_p = 0.1f, hs_p = 0.1f;
    if (has_prev && diff_hist_prev != nullptr && spec_hist_prev != nullptr) {
        float2 mv = __ldg(&g_motion[pix]);
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qp = qy * W + qx;
            hd_p = fminf(__ldg(&diff_hist_prev[qp]) * 0.1f, 1.0f);
            hs_p = fminf(__ldg(&spec_hist_prev[qp]) * 0.1f, 1.0f);
        }
    }

    feat20[0] = log1pf(ld0) * 0.5f;
    feat20[1] = log1pf(ls0) * 0.5f;
    feat20[2] = fminf(d_std / (d_mu + 0.12f), 2.5f);
    feat20[3] = fminf(s_std / (s_mu + 0.12f), 2.5f);
    feat20[4] = nr.w;
    feat20[5] = sa.w;
    feat20[6] = (sht > 0.01f) ? fminf(log1pf(sht) * 0.35f, 1.5f) : 0.0f;
    feat20[7] = ndv;
    feat20[8] = fminf(plane_lap * 0.25f, 2.0f);
    feat20[9] = fminf(dl_grad, 2.0f);
    feat20[10] = fminf(dc_grad, 2.0f);
    feat20[11] = fminf(sl_grad, 2.0f);
    feat20[12] = hd_p;
    feat20[13] = hs_p;
    feat20[14] = fminf(log1pf(fmaxf(pt.w, 0.0f)) * 0.30f, 1.5f);
    feat20[15] = mat_edges;

    float h4[KPN_HASH_DIM];
    kpn_lookup_hash_features(kpn_params, make_float3(pt.x, pt.y, pt.z), world_box, h4, out_buckets);
    feat20[16] = h4[0];
    feat20[17] = h4[1];
    feat20[18] = h4[2];
    feat20[19] = h4[3];
}

__inline__ __device__ void kpn_mlp_forward(
    const float* __restrict__ params,
    const float* __restrict__ x20,
    float* __restrict__ h0_out,
    float* __restrict__ z0_out,
    float* __restrict__ h1_out,
    float* __restrict__ z1_out,
    float* __restrict__ ctrl8
) {
    for (int j = 0; j < KPN_H_DIM; ++j) {
        float acc = params[KPN_B0_OFF + j];
        const float* wrow = params + KPN_W0_OFF + j * KPN_IN_DIM;
        #pragma unroll
        for (int i = 0; i < KPN_IN_DIM; ++i) acc += wrow[i] * x20[i];
        z0_out[j] = acc;
        float s = 1.0f / (1.0f + expf(-fminf(fmaxf(acc, -16.0f), 16.0f)));
        h0_out[j] = acc * s;
    }
    for (int j = 0; j < KPN_H_DIM; ++j) {
        float acc = params[KPN_B1_OFF + j];
        const float* wrow = params + KPN_W1_OFF + j * KPN_H_DIM;
        #pragma unroll
        for (int i = 0; i < KPN_H_DIM; ++i) acc += wrow[i] * h0_out[i];
        z1_out[j] = acc;
        float s = 1.0f / (1.0f + expf(-fminf(fmaxf(acc, -16.0f), 16.0f)));
        h1_out[j] = acc * s;
    }
    // Parameterize multipliers strictly positively via exp(scale * tanh(z)) around 1.0
    const float scales[KPN_OUT_DIM] = {0.65f, 0.65f, 0.75f, 0.75f, 0.75f, 0.60f, 0.60f, 0.70f};
    for (int j = 0; j < KPN_OUT_DIM; ++j) {
        float acc = params[KPN_B2_OFF + j];
        const float* wrow = params + KPN_W2_OFF + j * KPN_H_DIM;
        #pragma unroll
        for (int i = 0; i < KPN_H_DIM; ++i) acc += wrow[i] * h1_out[i];
        ctrl8[j] = expf(scales[j] * tanhf(acc));
    }
}

// Pass 0: Predict per-pixel energy-conserving filter controls from online KPN MLP
extern "C" __global__ void kpn_predict_controls_kernel(
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ g_spec_alb,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float*  __restrict__ spec_hit_t,
    const float*  __restrict__ diff_hist_prev,
    const float*  __restrict__ spec_hist_prev,
    const float*  __restrict__ kpn_params_ema,
    const float*  __restrict__ world_box,
    float4* __restrict__ out_ctrl0,
    float4* __restrict__ out_ctrl1,
    float cx, float cy, float cz,
    int W, int H, int has_prev, int use_kpn
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f || use_kpn == 0) {
        out_ctrl0[pix] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        out_ctrl1[pix] = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        return;
    }

    float feat20[KPN_IN_DIM];
    unsigned int buckets[KPN_HASH_LEVELS];
    kpn_build_pixel_features(
        pix, W, H, has_prev,
        g_pos_t, g_norm_r, g_mat_id, g_spec_alb, g_motion,
        diff_raw, spec_raw, spec_hit_t, diff_hist_prev, spec_hist_prev,
        kpn_params_ema, world_box, cx, cy, cz, feat20, buckets
    );
    float h0[KPN_H_DIM], z0[KPN_H_DIM], h1[KPN_H_DIM], z1[KPN_H_DIM], ctrl[KPN_OUT_DIM];
    kpn_mlp_forward(kpn_params_ema, feat20, h0, z0, h1, z1, ctrl);
    out_ctrl0[pix] = make_float4(ctrl[0], ctrl[1], ctrl[2], ctrl[3]);
    out_ctrl1[pix] = make_float4(ctrl[4], ctrl[5], ctrl[6], ctrl[7]);
}

// Pass 1: Tangent-Plane + Anti-Firefly + Virtual-Hit Parallax Temporal Reprojection (Zero SVGF Depth Bug)
extern "C" __global__ void kpn_reblur_temporal_kernel(
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ diff_prev,
    const float2* __restrict__ diff_mom_prev,
    const float*  __restrict__ diff_hist_prev,
    const float4* __restrict__ spec_prev,
    const float2* __restrict__ spec_mom_prev,
    const float*  __restrict__ spec_hist_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ kpn_ctrl0,
    float4* __restrict__ diff_accum,
    float2* __restrict__ diff_mom_out,
    float*  __restrict__ diff_hist_out,
    float4* __restrict__ spec_accum,
    float2* __restrict__ spec_mom_out,
    float*  __restrict__ spec_hist_out,
    float cx, float cy, float cz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float pjx, float pjy,
    int W, int H, int has_prev, int ec_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    float4 cur_d = __ldg(&diff_raw[pix]);
    float4 cur_s = __ldg(&spec_raw[pix]);
    if (!isfinite(cur_d.x) || !isfinite(cur_d.y) || !isfinite(cur_d.z)) cur_d = make_float4(0, 0, 0, 0);
    if (!isfinite(cur_s.x) || !isfinite(cur_s.y) || !isfinite(cur_s.z)) cur_s = make_float4(0, 0, 0, 0);

    if (pt.w < 0.0f) {
        diff_accum[pix] = make_float4(0, 0, 0, 0);
        diff_mom_out[pix] = make_float2(0, 0);
        diff_hist_out[pix] = 0.0f;
        spec_accum[pix] = make_float4(0, 0, 0, 0);
        spec_mom_out[pix] = make_float2(0, 0);
        spec_hist_out[pix] = 0.0f;
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = __ldg(&g_norm_r[pix]);
    float rough = nr.w;
    unsigned int mid_c = __ldg(&g_mat_id[pix]);

    // Pre-temporal gentle anti-firefly clamping on rough specular (never softens sharp mirrors!)
    float lum_s = kpn_luma4(cur_s);
    if (rough >= 0.08f) {
        float ns_acc = 0.0f, ns_cnt = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy;
            if (py < 0 || py >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx;
                if (px < 0 || px >= W) continue;
                int qp = py * W + px;
                if (__ldg(&g_pos_t[qp]).w < 0.0f || __ldg(&g_mat_id[qp]) != mid_c) continue;
                ns_acc += fmaxf(kpn_luma4(__ldg(&spec_raw[qp])), 0.0f);
                ns_cnt += 1.0f;
            }
        }
        if (ns_cnt >= 2.0f) {
            float cap_l = 4.5f * (ns_acc / ns_cnt) + 0.60f;
            if (lum_s > cap_l) {
                float sc = cap_l / fmaxf(lum_s, 1e-6f);
                cur_s.x *= sc; cur_s.y *= sc; cur_s.z *= sc;
                lum_s = kpn_luma4(cur_s);
            }
        }
    }
    float lum_d = kpn_luma4(cur_d);

    if (!has_prev) {
        diff_accum[pix] = make_float4(cur_d.x, cur_d.y, cur_d.z, 1.0f);
        diff_mom_out[pix] = make_float2(lum_d, lum_d * lum_d);
        diff_hist_out[pix] = 1.0f;
        spec_accum[pix] = make_float4(cur_s.x, cur_s.y, cur_s.z, 1.0f);
        spec_mom_out[pix] = make_float2(lum_s, lum_s * lum_s);
        spec_hist_out[pix] = 1.0f;
        return;
    }

    float2 mv = __ldg(&g_motion[pix]);
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;

    float sum_wd = 0.0f;
    float3 acc_d = make_float3(0, 0, 0);
    float2 acc_md = make_float2(0, 0);
    float acc_hd = 0.0f;

    float sum_ws_surf = 0.0f;
    float3 acc_s_surf = make_float3(0, 0, 0);
    float2 acc_ms_surf = make_float2(0, 0);
    float acc_hs_surf = 0.0f;

    float plane_tol = fmaxf(0.045f * pt.w, 0.020f);

    if (fx >= -0.5f && fx <= (float)(W - 1) + 0.5f && fy >= -0.5f && fy <= (float)(H - 1) + 0.5f) {
        int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
        float tx = fx - (float)x0, ty = fy - (float)y0;
        const float bw[4] = {(1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty};
        const int ox[4] = {0, 1, 0, 1};
        const int oy[4] = {0, 0, 1, 1};

        for (int k = 0; k < 4; ++k) {
            int px = x0 + ox[k], py = y0 + oy[k];
            if (px < 0 || px >= W || py < 0 || py >= H) continue;
            int qpix = py * W + px;
            float4 pt_q = __ldg(&g_pos_t_prev[qpix]);
            if (pt_q.w < 0.0f || __ldg(&g_mat_id_prev[qpix]) != mid_c) continue;
            float4 nr_q = __ldg(&g_norm_r_prev[qpix]);
            float ndot = nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z;
            if (ndot < 0.88f) continue;
            float d_plane = fabsf((pt_q.x - pt.x) * nr.x + (pt_q.y - pt.y) * nr.y + (pt_q.z - pt.z) * nr.z);
            if (d_plane > plane_tol) continue;

            float w = bw[k];
            float4 dp = __ldg(&diff_prev[qpix]);
            float2 dmp = __ldg(&diff_mom_prev[qpix]);
            acc_d.x += w * dp.x; acc_d.y += w * dp.y; acc_d.z += w * dp.z;
            acc_md.x += w * dmp.x; acc_md.y += w * dmp.y;
            acc_hd += w * __ldg(&diff_hist_prev[qpix]);
            sum_wd += w;

            if (ndot > ((rough < 0.14f) ? 0.90f : 0.85f) && fabsf(rough - nr_q.w) < 0.07f) {
                float4 sp = __ldg(&spec_prev[qpix]);
                float2 smp = __ldg(&spec_mom_prev[qpix]);
                acc_s_surf.x += w * sp.x; acc_s_surf.y += w * sp.y; acc_s_surf.z += w * sp.z;
                acc_ms_surf.x += w * smp.x; acc_ms_surf.y += w * smp.y;
                acc_hs_surf += w * __ldg(&spec_hist_prev[qpix]);
                sum_ws_surf += w;
            }
        }
    }

    // Specular Virtual-Hit Parallax Reprojection blended smoothly by w_virt in rough < 0.32
    float w_virt = fminf(fmaxf((0.32f - rough) / 0.24f, 0.0f), 1.0f);
    float sum_ws_virt = 0.0f;
    float3 acc_s_virt = make_float3(0, 0, 0);
    float2 acc_ms_virt = make_float2(0, 0);
    float acc_hs_virt = 0.0f;
    float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;
    if (w_virt > 0.02f && sht > 0.01f) {
        float vx = cx - pt.x, vy = cy - pt.y, vz = cz - pt.z;
        float inv_v = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f));
        vx *= inv_v; vy *= inv_v; vz *= inv_v;
        float ndv = nr.x * vx + nr.y * vy + nr.z * vz;
        float rdx = 2.0f * ndv * nr.x - vx, rdy = 2.0f * ndv * nr.y - vy, rdz = 2.0f * ndv * nr.z - vz;
        float pxv = pt.x + rdx * sht - pcx, pyv = pt.y + rdy * sht - pcy, pzv = pt.z + rdz * sht - pcz;
        float pz = pxv * pfx_u + pyv * pfy_u + pzv * pfz_u;
        if (pz > 1e-4f) {
            float px_ndc = (pxv * prx_u + pyv * pry_u + pzv * prz_u) * prev_inv_half_w / pz;
            float py_ndc = (pxv * pux_u + pyv * puy_u + pzv * puz_u) * prev_inv_half_h / pz;
            float sfx = (px_ndc * 0.5f + 0.5f) * (float)W - 0.5f - pjx;
            float sfy = (1.0f - (py_ndc * 0.5f + 0.5f)) * (float)H - 0.5f - pjy;
            if (sfx >= -0.5f && sfx <= (float)(W - 1) + 0.5f && sfy >= -0.5f && sfy <= (float)(H - 1) + 0.5f) {
                int sx0 = (int)floorf(sfx), sy0 = (int)floorf(sfy);
                float tx = sfx - (float)sx0, ty = sfy - (float)sy0;
                const float bw[4] = {(1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty};
                const int ox[4] = {0, 1, 0, 1};
                const int oy[4] = {0, 0, 1, 1};
                for (int k = 0; k < 4; ++k) {
                    int px = sx0 + ox[k], py = sy0 + oy[k];
                    if (px < 0 || px >= W || py < 0 || py >= H) continue;
                    int qpix = py * W + px;
                    float4 pt_q = __ldg(&g_pos_t_prev[qpix]);
                    if (pt_q.w < 0.0f || __ldg(&g_mat_id_prev[qpix]) != mid_c) continue;
                    float4 nr_q = __ldg(&g_norm_r_prev[qpix]);
                    float ndot = nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z;
                    if (ndot > ((rough < 0.14f) ? 0.90f : 0.85f) && fabsf(rough - nr_q.w) < 0.07f) {
                        float w = bw[k];
                        float4 sp = __ldg(&spec_prev[qpix]);
                        float2 smp = __ldg(&spec_mom_prev[qpix]);
                        acc_s_virt.x += w * sp.x; acc_s_virt.y += w * sp.y; acc_s_virt.z += w * sp.z;
                        acc_ms_virt.x += w * smp.x; acc_ms_virt.y += w * smp.y;
                        acc_hs_virt += w * __ldg(&spec_hist_prev[qpix]);
                        sum_ws_virt += w;
                    }
                }
            }
        }
    }

    float4 c0 = __ldg(&kpn_ctrl0[pix]);
    float alpha_d_mult = c0.x;
    float alpha_s_mult = c0.y;

    if (sum_wd > 1e-4f) {
        float inv = 1.0f / sum_wd;
        float h_new = fminf(acc_hd * inv + 1.0f, 10.0f);
        float alpha = fminf(fmaxf((1.0f / h_new) * alpha_d_mult, 0.11f), 0.72f);
        float3 pd = make_float3(acc_d.x * inv, acc_d.y * inv, acc_d.z * inv);
        float2 pmd = make_float2(acc_md.x * inv, acc_md.y * inv);
        diff_accum[pix] = make_float4(pd.x + alpha * (cur_d.x - pd.x), pd.y + alpha * (cur_d.y - pd.y), pd.z + alpha * (cur_d.z - pd.z), 1.0f);
        diff_mom_out[pix] = make_float2(pmd.x + alpha * (lum_d - pmd.x), pmd.y + alpha * (lum_d * lum_d - pmd.y));
        diff_hist_out[pix] = h_new;
    } else {
        diff_accum[pix] = make_float4(cur_d.x, cur_d.y, cur_d.z, 1.0f);
        diff_mom_out[pix] = make_float2(lum_d, lum_d * lum_d);
        diff_hist_out[pix] = 1.0f;
    }

    bool have_v = (sum_ws_virt > 1e-4f);
    bool have_s = (sum_ws_surf > 1e-4f);
    if (have_v || have_s) {
        float3 ps; float2 pms; float hs;
        if (have_v && have_s) {
            float iv = 1.0f / sum_ws_virt, isf = 1.0f / sum_ws_surf;
            ps = make_float3(
                (1.0f - w_virt) * (acc_s_surf.x * isf) + w_virt * (acc_s_virt.x * iv),
                (1.0f - w_virt) * (acc_s_surf.y * isf) + w_virt * (acc_s_virt.y * iv),
                (1.0f - w_virt) * (acc_s_surf.z * isf) + w_virt * (acc_s_virt.z * iv)
            );
            pms = make_float2(
                (1.0f - w_virt) * (acc_ms_surf.x * isf) + w_virt * (acc_ms_virt.x * iv),
                (1.0f - w_virt) * (acc_ms_surf.y * isf) + w_virt * (acc_ms_virt.y * iv)
            );
            hs = (1.0f - w_virt) * (acc_hs_surf * isf) + w_virt * (acc_hs_virt * iv);
        } else if (have_v) {
            float iv = 1.0f / sum_ws_virt;
            ps = make_float3(acc_s_virt.x * iv, acc_s_virt.y * iv, acc_s_virt.z * iv);
            pms = make_float2(acc_ms_virt.x * iv, acc_ms_virt.y * iv);
            hs = acc_hs_virt * iv;
        } else {
            float isf = 1.0f / sum_ws_surf;
            ps = make_float3(acc_s_surf.x * isf, acc_s_surf.y * isf, acc_s_surf.z * isf);
            pms = make_float2(acc_ms_surf.x * isf, acc_ms_surf.y * isf);
            hs = acc_hs_surf * isf;
        }
        float max_hs = (rough < 0.14f) ? 8.0f : 12.0f;
        float min_as = (rough < 0.14f) ? 0.18f : 0.12f;
        float h_new = fminf(hs + 1.0f, max_hs);
        float alpha = fminf(fmaxf((1.0f / h_new) * alpha_s_mult, min_as), 0.85f);
        spec_accum[pix] = make_float4(ps.x + alpha * (cur_s.x - ps.x), ps.y + alpha * (cur_s.y - ps.y), ps.z + alpha * (cur_s.z - ps.z), 1.0f);
        spec_mom_out[pix] = make_float2(pms.x + alpha * (lum_s - pms.x), pms.y + alpha * (lum_s * lum_s - pms.y));
        spec_hist_out[pix] = h_new;
    } else {
        spec_accum[pix] = make_float4(cur_s.x, cur_s.y, cur_s.z, 1.0f);
        spec_mom_out[pix] = make_float2(lum_s, lum_s * lum_s);
        spec_hist_out[pix] = 1.0f;
    }
}

// Pass 2: Contiguous Cross-Bilateral ReBLUR Spatial Filter
//   - Tangent-plane distance |(p_q - p) . n| (ZERO vault/curtain bleeding, ZERO floor streaks!)
//   - Karis-tonemapped YCoCg luma + chrominance stopping (ZERO cyan/magenta neon smear!)
//   - Specular hitDist * rough footprint scaling (razor-sharp near wet reflections!)
//   - Driven by KPN-predicted multipliers (all weights convex >= 0 -> 100% energy conserving)
extern "C" __global__ void kpn_reblur_spatial_kernel(
    const float4* __restrict__ diff_in,
    const float2* __restrict__ diff_mom,
    const float*  __restrict__ diff_hist,
    const float4* __restrict__ spec_in,
    const float2* __restrict__ spec_mom,
    const float*  __restrict__ spec_hist,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ kpn_ctrl0,
    const float4* __restrict__ kpn_ctrl1,
    float4* __restrict__ diff_out,
    float4* __restrict__ spec_out,
    int W, int H, int step_size, int uniform_null, int ec_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    float4 cd = __ldg(&diff_in[pix]);
    float4 cs = __ldg(&spec_in[pix]);
    if (pt.w < 0.0f) {
        diff_out[pix] = make_float4(0, 0, 0, 0);
        spec_out[pix] = make_float4(0, 0, 0, 0);
        return;
    }

    int x = pix % W, y = pix / W;
    if (uniform_null != 0) {
        float3 ad = make_float3(cd.x, cd.y, cd.z);
        float3 as = make_float3(cs.x, cs.y, cs.z);
        float wd = 1.0f, ws = 1.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy * step_size;
            if (py < 0 || py >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx * step_size;
                if (px < 0 || px >= W) continue;
                int q = py * W + px;
                if (__ldg(&g_pos_t[q]).w < 0.0f) continue;
                float4 iqd = __ldg(&diff_in[q]);
                float4 iqs = __ldg(&spec_in[q]);
                ad.x += 0.65f * iqd.x; ad.y += 0.65f * iqd.y; ad.z += 0.65f * iqd.z; wd += 0.65f;
                as.x += 0.45f * iqs.x; as.y += 0.45f * iqs.y; as.z += 0.45f * iqs.z; ws += 0.45f;
            }
        }
        diff_out[pix] = make_float4(ad.x / wd, ad.y / wd, ad.z / wd, cd.w);
        spec_out[pix] = make_float4(as.x / ws, as.y / ws, as.z / ws, cs.w);
        return;
    }

    float4 nr = __ldg(&g_norm_r[pix]);
    float rough = nr.w;
    unsigned int mid_c = __ldg(&g_mat_id[pix]);
    float4 c0 = __ldg(&kpn_ctrl0[pix]);
    float4 c1 = __ldg(&kpn_ctrl1[pix]);
    float sig_ld_mult = c0.z;
    float norm_d_mult = c0.w;
    float sig_s_mult  = c1.x;
    float plane_mult  = c1.y;
    float rad_d_mult  = c1.z;
    float rad_s_mult  = c1.w;

    float vd = cd.w, vs = cs.w;
    if (step_size == 1) {
        if (__ldg(&diff_hist[pix]) >= 3.0f) {
            float2 md = __ldg(&diff_mom[pix]);
            vd = fmaxf(md.y - md.x * md.x, 0.0f);
        } else {
            float sw = 0.0f, m1 = 0.0f, m2 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = min(max(y + dy, 0), H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = min(max(x + dx, 0), W - 1);
                    int q = py * W + px;
                    if (__ldg(&g_pos_t[q]).w < 0.0f) continue;
                    float l = kpn_luma4(__ldg(&diff_in[q]));
                    sw += 1.0f; m1 += l; m2 += l * l;
                }
            }
            if (sw > 0.0f) { float mu = m1 / sw; vd = fmaxf(m2 / sw - mu * mu, 0.0f); }
        }
        if (__ldg(&spec_hist[pix]) >= 3.0f) {
            float2 ms = __ldg(&spec_mom[pix]);
            vs = fmaxf(ms.y - ms.x * ms.x, 0.0f);
        } else {
            float sw = 0.0f, m1 = 0.0f, m2 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = min(max(y + dy, 0), H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = min(max(x + dx, 0), W - 1);
                    int q = py * W + px;
                    if (__ldg(&g_pos_t[q]).w < 0.0f) continue;
                    float l = kpn_luma4(__ldg(&spec_in[q]));
                    sw += 1.0f; m1 += l; m2 += l * l;
                }
            }
            if (sw > 0.0f) { float mu = m1 / sw; vs = fmaxf(m2 / sw - mu * mu, 0.0f); }
        }
    }

    // Smooth mirrors below 0.055 are untouched past pass 0
    bool is_mirror = (rough < 0.055f);
    if (is_mirror && step_size > 1) {
        diff_out[pix] = make_float4(cd.x, cd.y, cd.z, vd);
        spec_out[pix] = make_float4(cs.x, cs.y, cs.z, vs);
        return;
    }

    float lcd = kpn_luma4(cd);
    float lcd_bar = lcd;
    float vd_sym = vd;
    if (ec_mode != 0) {
        // Pre-filtered 3x3 geometry-weighted diffuse guide luminance & pooled variance
        // eliminates asymmetric bilateral darkening on heavy-tailed 1-spp CV irradiance.
        float lw = 1.0f, lsum = lcd, vmax = vd;
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy * step_size;
            if (py < 0 || py >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx * step_size;
                if (px < 0 || px >= W) continue;
                int q = py * W + px;
                float4 ptq = __ldg(&g_pos_t[q]);
                if (ptq.w < 0.0f) continue;
                float4 nrq = __ldg(&g_norm_r[q]);
                float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
                if (nd < 0.85f) continue;
                float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
                if (d_plane > fmaxf(0.08f * pt.w, 0.03f) * (1.0f + 0.3f * (float)step_size)) continue;
                float wq = (__ldg(&g_mat_id[q]) == mid_c) ? 1.0f : 0.25f;
                float4 iqd = __ldg(&diff_in[q]);
                lsum += wq * kpn_luma4(iqd);
                lw += wq;
                if (step_size > 1) vmax = fmaxf(vmax, iqd.w);
            }
        }
        lcd_bar = lsum / fmaxf(lw, 1e-6f);
        vd_sym = vmax;
    }
    float3 ks_c = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(cs.x, cs.y, cs.z)));
    float lcs_pos = fmaxf(kpn_luma4(cs), 0.0f);

    float sigma_ld = (ec_mode != 0)
        ? fmaxf((5.2f * sqrtf(fmaxf(vd_sym, 1e-6f)) + 0.08f) * sig_ld_mult, 0.07f)
        : fmaxf((4.2f * sqrtf(fmaxf(vd, 1e-6f)) + 0.0625f) * sig_ld_mult, 0.05f);
    float rel_std_d = sqrtf(fmaxf(vd_sym, 0.0f)) / fmaxf(fabsf(lcd_bar) + 0.08f, 0.08f);
    float luma_trust_d = (ec_mode != 0) ? fminf(fmaxf(1.0f - 0.35f * rel_std_d, 0.45f), 1.0f) : 1.0f;
    float n_pow_d = 80.0f * fminf(fmaxf(norm_d_mult, 0.35f), 2.2f);

    float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;
    float foot = (sht > 0.01f)
        ? fminf(fmaxf((sht * rough * 18.0f) / fmaxf(pt.w, 0.40f), 0.04f), 1.0f)
        : fminf(fmaxf((rough - 0.03f) / 0.24f, 0.06f), 1.0f);
    if (step_size > 3 && rough < 0.14f && foot < 0.35f) {
        // Near-field sharp wet-floor reflections skip wide step-7 blur!
        foot = 0.0f;
    }

    float sigma_ls = fmaxf((2.2f * sqrtf(fmaxf(vs, 1e-6f)) / (1.0f + lcs_pos) + 0.035f) * sig_s_mult, 0.03f);
    float sigma_cs = fmaxf((0.09f + 0.11f * foot) * sig_s_mult, 0.025f);
    float n_pow_s = is_mirror ? 320.0f : fminf(128.0f / fmaxf(rough, 0.10f), 256.0f);
    float sigma_plane_d = fmaxf(0.055f * pt.w, 0.020f) * (1.0f + 0.35f * (float)step_size) / fmaxf(plane_mult, 0.25f);
    float sigma_plane_s = fmaxf(0.032f * pt.w, 0.012f) * (1.0f + 0.25f * (float)step_size) / fmaxf(plane_mult, 0.25f);

    float d_kw1 = fminf(0.68f * rad_d_mult, 0.92f);
    float s_kw1 = fminf(0.65f * foot * rad_s_mult, 0.90f);
    float s_firefly = fmaxf(4.5f * lcs_pos + 0.60f, 2.0f);

    float3 acc_d = make_float3(cd.x, cd.y, cd.z);
    float wsum_d = 1.0f;
    float vd_acc = vd, vd_w2 = 1.0f;

    float3 acc_s = make_float3(cs.x, cs.y, cs.z);
    float wsum_s = 1.0f;
    float vs_acc = vs, vs_w2 = 1.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = __ldg(&g_pos_t[q]);
            if (ptq.w < 0.0f) continue;

            float4 nrq = __ldg(&g_norm_r[q]);
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float wp_d = expf(-d_plane / sigma_plane_d);
            float wp_s = expf(-d_plane / sigma_plane_s);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            bool same_mat = (__ldg(&g_mat_id[q]) == mid_c);

            float kd_xy = ((dx != 0) ? d_kw1 : 1.0f) * ((dy != 0) ? d_kw1 : 1.0f);
            float4 iqd = __ldg(&diff_in[q]);
            float wnd = powf(nd, n_pow_d);
            float wld_raw = expf(-fabsf(lcd_bar - kpn_luma4(iqd)) / sigma_ld);
            float wld = (ec_mode != 0) ? ((1.0f - luma_trust_d) + luma_trust_d * wld_raw) : wld_raw;
            float wmd = same_mat ? 1.0f : 0.25f;
            float wd = kd_xy * wnd * wp_d * wld * wmd;
            acc_d.x += wd * iqd.x; acc_d.y += wd * iqd.y; acc_d.z += wd * iqd.z;
            wsum_d += wd;
            float vq = (step_size == 1) ? vd : iqd.w;
            vd_acc += wd * wd * vq;
            vd_w2 += wd * wd;

            float ks_xy = ((dx != 0) ? s_kw1 : 1.0f) * ((dy != 0) ? s_kw1 : 1.0f);
            if (same_mat && foot > 0.01f && ks_xy > 1e-4f) {
                float4 iqs = __ldg(&spec_in[q]);
                float lqs = kpn_luma4(iqs);
                if (lqs <= s_firefly) {
                    float3 ksq = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(iqs.x, iqs.y, iqs.z)));
                    float wr = expf(-fabsf(rough - nrq.w) / 0.045f);
                    float wns = powf(nd, n_pow_s);
                    float wls = expf(-fabsf(ks_c.x - ksq.x) / sigma_ls - 1.8f * (fabsf(ks_c.y - ksq.y) + fabsf(ks_c.z - ksq.z)) / sigma_cs);
                    float ws = ks_xy * wr * wns * wp_s * wls;
                    acc_s.x += ws * iqs.x; acc_s.y += ws * iqs.y; acc_s.z += ws * iqs.z;
                    wsum_s += ws;
                    float vsq = (step_size == 1) ? vs : iqs.w;
                    vs_acc += ws * ws * vsq;
                    vs_w2 += ws * ws;
                }
            }
        }
    }

    float inv_d = 1.0f / fmaxf(wsum_d, 1e-6f);
    float inv_s = 1.0f / fmaxf(wsum_s, 1e-6f);
    diff_out[pix] = make_float4(acc_d.x * inv_d, acc_d.y * inv_d, acc_d.z * inv_d, vd_acc / fmaxf(vd_w2, 1e-6f));
    spec_out[pix] = make_float4(acc_s.x * inv_s, acc_s.y * inv_s, acc_s.z * inv_s, vs_acc / fmaxf(vs_w2, 1e-6f));
}

// Pass 3: Tangent-Plane + YCoCg Chromatic Direct Shadow Filter
extern "C" __global__ void kpn_reblur_direct_kernel(
    const float4* __restrict__ direct_in,
    const float2* __restrict__ direct_mom,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ direct_out,
    int W, int H, int step_size
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    float4 c = __ldg(&direct_in[pix]);
    if (pt.w < 0.0f) {
        direct_out[pix] = make_float4(0, 0, 0, 0);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = __ldg(&g_norm_r[pix]);
    unsigned int mid_c = __ldg(&g_mat_id[pix]);
    float lc = kpn_luma4(c);
    float3 kc = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(c.x, c.y, c.z)));
    float t_blk = c.w;
    float2 mo = (direct_mom != nullptr) ? __ldg(&direct_mom[pix]) : make_float2(lc, lc * lc);
    float vf = fmaxf(mo.y - mo.x * mo.x, 0.0f);

    float pen = fminf(fmaxf(t_blk / 3.0f, 0.16f), 1.0f);
    float noisy_boost = fminf(sqrtf(vf) * 0.45f, 0.35f);
    float kw1 = (t_blk > 0.01f && t_blk < 0.38f && step_size > 1 && vf < 0.08f)
        ? 0.22f
        : fminf(((t_blk > 0.01f) ? (0.42f + 0.30f * pen) : 0.48f) + noisy_boost, 0.78f);

    float sigma_l = fmaxf(0.14f * fmaxf(lc, 0.0f) + 1.85f * sqrtf(vf) + 0.03f, 0.04f);
    float sigma_c = 0.16f;
    float sigma_plane = fmaxf(0.022f * pt.w, 0.010f) * (1.0f + 0.20f * (float)step_size);

    float3 acc = make_float3(c.x, c.y, c.z);
    float wsum = 1.0f;
    float max_blk = t_blk;

    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = __ldg(&g_pos_t[q]);
            if (ptq.w < 0.0f || __ldg(&g_mat_id[q]) != mid_c) continue;
            float4 nrq = __ldg(&g_norm_r[q]);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float4 iq = __ldg(&direct_in[q]);
            float3 kq = kpn_rgb_to_ycocg(kpn_tonemap_karis(make_float3(iq.x, iq.y, iq.z)));
            float kd = ((dx != 0) ? kw1 : 1.0f) * ((dy != 0) ? kw1 : 1.0f);
            float wl = expf(-fabsf(lc - kpn_luma4(iq)) / sigma_l - 0.25f * (fabsf(kc.y - kq.y) + fabsf(kc.z - kq.z)) / sigma_c);
            float w = kd * powf(nd, 80.0f) * expf(-dp / sigma_plane) * wl;
            acc.x += w * iq.x; acc.y += w * iq.y; acc.z += w * iq.z;
            wsum += w;
            if (w > 0.25f) max_blk = fmaxf(max_blk, iq.w);
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    direct_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, max_blk);
}

// Pass 4: Online Self-Supervised Nonlinear Noise2Noise Gradient Collector (runs only on KPN_TRAIN_COUNT=2048 split pixels!)
extern "C" __global__ void kpn_n2n_train_grads_kernel(
    const int*    __restrict__ split_pix,
    const float4* __restrict__ split_tgt_diff,
    const float4* __restrict__ split_tgt_spec,
    int n_split,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ diff_accum,
    const float4* __restrict__ spec_accum,
    const float4* __restrict__ diff_prev,
    const float4* __restrict__ spec_prev,
    const float*  __restrict__ diff_hist,
    const float*  __restrict__ spec_hist,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ g_pos_t_prev,
    const float*  __restrict__ kpn_params,
    const float*  __restrict__ world_box,
    float*        __restrict__ kpn_grads,
    float cx, float cy, float cz,
    int W, int H, int has_prev
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_split) return;
    int pix = split_pix[tid];
    if (pix < 0 || pix >= W * H) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    float4 td = split_tgt_diff[tid];
    float4 ts = split_tgt_spec[tid];
    if (!isfinite(td.x) || !isfinite(td.y) || !isfinite(td.z)) return;
    if (!isfinite(ts.x) || !isfinite(ts.y) || !isfinite(ts.z)) return;

    float feat20[KPN_IN_DIM];
    unsigned int buckets[KPN_HASH_LEVELS];
    kpn_build_pixel_features(
        pix, W, H, has_prev,
        g_pos_t, g_norm_r, g_mat_id, g_spec_alb, g_motion,
        diff_raw, spec_raw, spec_hit_t, diff_hist, spec_hist,
        kpn_params, world_box, cx, cy, cz, feat20, buckets
    );

    float h0[KPN_H_DIM], z0[KPN_H_DIM], h1[KPN_H_DIM], z1[KPN_H_DIM], ctrl[KPN_OUT_DIM];
    kpn_mlp_forward(kpn_params, feat20, h0, z0, h1, z1, ctrl);

    // Differentially blend temporal history & raw cur -> differentiable center, then 3x3 cross-bilateral filter!
    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    float rough = nr.w;
    unsigned int mid_c = g_mat_id[pix];

    float4 dr = diff_raw[pix], sr = spec_raw[pix];
    float4 dp = make_float4(dr.x, dr.y, dr.z, 0.0f);
    float4 sp = make_float4(sr.x, sr.y, sr.z, 0.0f);
    if (has_prev && g_pos_t_prev != nullptr) {
        float2 mv = g_motion[pix];
        int qx = min(max((int)llroundf((float)x + mv.x), 0), W - 1);
        int qy = min(max((int)llroundf((float)y + mv.y), 0), H - 1);
        int qp = qy * W + qx;
        if (g_pos_t_prev[qp].w > 0.0f) {
            dp = diff_prev[qp];
            sp = spec_prev[qp];
        }
    }
    float hd = fminf(fmaxf(diff_hist[pix], 1.0f), 12.0f);
    float hs = fminf(fmaxf(spec_hist[pix], 1.0f), 12.0f);
    float base_ad = 1.0f / hd;
    float base_as = 1.0f / hs;
    float alpha_d = fminf(fmaxf(base_ad * ctrl[0], 0.07f), 0.72f);
    float alpha_s = fminf(fmaxf(base_as * ctrl[1], 0.12f), 0.85f);

    float3 cd = make_float3(dp.x + alpha_d * (dr.x - dp.x), dp.y + alpha_d * (dr.y - dp.y), dp.z + alpha_d * (dr.z - dp.z));
    float3 cs = make_float3(sp.x + alpha_s * (sr.x - sp.x), sp.y + alpha_s * (sr.y - sp.y), sp.z + alpha_s * (sr.z - sp.z));

    float lcd = kpn_luma3(cd);
    float3 kcs = kpn_rgb_to_ycocg(kpn_tonemap_karis(cs));
    float sig_ld = fmaxf(0.18f * ctrl[2], 0.05f);
    float n_pow_d = 80.0f * fminf(fmaxf(ctrl[3], 0.35f), 2.2f);
    float sig_s  = fmaxf(0.10f * ctrl[4], 0.03f);
    float sig_p  = fmaxf(0.055f * pt.w, 0.020f) / fmaxf(ctrl[5], 0.25f);

    float sht = (spec_hit_t != nullptr) ? spec_hit_t[pix] : -1.0f;
    float foot = (sht > 0.01f)
        ? fminf(fmaxf((sht * rough * 18.0f) / fmaxf(pt.w, 0.40f), 0.04f), 1.0f)
        : fminf(fmaxf((rough - 0.03f) / 0.24f, 0.06f), 1.0f);

    float d_kw = fminf(0.68f * ctrl[6], 0.92f);
    float s_kw = fminf(0.65f * foot * ctrl[7], 0.90f);

    float3 qd_rgb[8], qs_rgb[8];
    float wd_arr[8], ws_arr[8], kpow_arr[8];
    float dld_arr[8], dnd_arr[8], dp_arr[8], dls_arr[8];
    int n_nb = 0;

    float3 acc_d = cd; float wsum_d = 1.0f;
    float3 acc_s = cs; float wsum_s = 1.0f;
    const int step_s = 2;

    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_s;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_s;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;

            float4 nrq = g_norm_r[q];
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float wp = expf(-d_plane / sig_p);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            bool same_mat = (g_mat_id[q] == mid_c);

            float4 iqd4 = diff_accum[q];
            float3 iqd = make_float3(fmaxf(iqd4.x, 0.0f), fmaxf(iqd4.y, 0.0f), fmaxf(iqd4.z, 0.0f));
            float dl = fabsf(lcd - kpn_luma3(iqd));
            float neg_log_nd = -logf(fmaxf(nd, 1e-4f));
            float kxy = ((dx != 0) ? d_kw : 1.0f) * ((dy != 0) ? d_kw : 1.0f);
            float wd = kxy * powf(nd, n_pow_d) * wp * expf(-dl / sig_ld) * (same_mat ? 1.0f : 0.25f);

            float4 iqs4 = spec_accum[q];
            float3 iqs = make_float3(fmaxf(iqs4.x, 0.0f), fmaxf(iqs4.y, 0.0f), fmaxf(iqs4.z, 0.0f));
            float3 ksq = kpn_rgb_to_ycocg(kpn_tonemap_karis(iqs));
            float dls = fabsf(kcs.x - ksq.x) + 1.8f * (fabsf(kcs.y - ksq.y) + fabsf(kcs.z - ksq.z));
            float kxys = ((dx != 0) ? s_kw : 1.0f) * ((dy != 0) ? s_kw : 1.0f);
            float ws = (same_mat && foot > 0.01f)
                ? (kxys * expf(-fabsf(rough - nrq.w) / 0.045f) * powf(nd, 96.0f) * wp * expf(-dls / sig_s))
                : 0.0f;

            qd_rgb[n_nb] = iqd;
            qs_rgb[n_nb] = iqs;
            wd_arr[n_nb] = wd;
            ws_arr[n_nb] = ws;
            kpow_arr[n_nb] = (dx != 0 && dy != 0) ? 2.0f : 1.0f;
            dld_arr[n_nb] = dl;
            dnd_arr[n_nb] = neg_log_nd;
            dp_arr[n_nb] = d_plane;
            dls_arr[n_nb] = dls;
            ++n_nb;

            acc_d.x += wd * iqd.x; acc_d.y += wd * iqd.y; acc_d.z += wd * iqd.z; wsum_d += wd;
            acc_s.x += ws * iqs.x; acc_s.y += ws * iqs.y; acc_s.z += ws * iqs.z; wsum_s += ws;
        }
    }

    float inv_wd = 1.0f / fmaxf(wsum_d, 1e-6f);
    float inv_ws = 1.0f / fmaxf(wsum_s, 1e-6f);
    float3 pred_d = make_float3(acc_d.x * inv_wd, acc_d.y * inv_wd, acc_d.z * inv_wd);
    float3 pred_s = make_float3(acc_s.x * inv_ws, acc_s.y * inv_ws, acc_s.z * inv_ws);

    // Unbiased Stop-Gradient Relative-HDR Noise2Noise loss (ZERO Jensen-gap bias!)
    float denom_d = (pred_d.x * pred_d.x + pred_d.y * pred_d.y + pred_d.z * pred_d.z) / 3.0f + 0.08f;
    float denom_s = (pred_s.x * pred_s.x + pred_s.y * pred_s.y + pred_s.z * pred_s.z) / 3.0f + 0.08f;

    float4 sa = g_spec_alb[pix];
    float sf = sa.w, wd_lobe = 1.0f - sf;
    float w_diff = (wd_lobe > 0.02f) ? 1.0f : 0.0f;
    float w_spec = (sf > 0.04f) ? 1.0f : 0.0f;

    auto clip_g = [](float v) { return fminf(fmaxf(v, -3.5f), 3.5f); };
    float3 g_pd = make_float3(
        w_diff * clip_g((2.0f / (3.0f * denom_d)) * (pred_d.x - td.x)),
        w_diff * clip_g((2.0f / (3.0f * denom_d)) * (pred_d.y - td.y)),
        w_diff * clip_g((2.0f / (3.0f * denom_d)) * (pred_d.z - td.z))
    );
    float3 g_ps = make_float3(
        w_spec * clip_g((2.0f / (3.0f * denom_s)) * (pred_s.x - ts.x)),
        w_spec * clip_g((2.0f / (3.0f * denom_s)) * (pred_s.y - ts.y)),
        w_spec * clip_g((2.0f / (3.0f * denom_s)) * (pred_s.z - ts.z))
    );

    float g_ctrl[KPN_OUT_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Gradient wrt alpha_d & alpha_s through center contribution (1.0 / wsum)
    float3 g_cd = make_float3(g_pd.x * inv_wd, g_pd.y * inv_wd, g_pd.z * inv_wd);
    float3 g_cs = make_float3(g_ps.x * inv_ws, g_ps.y * inv_ws, g_ps.z * inv_ws);
    g_ctrl[0] += (g_cd.x * (dr.x - dp.x) + g_cd.y * (dr.y - dp.y) + g_cd.z * (dr.z - dp.z)) * base_ad;
    g_ctrl[1] += (g_cs.x * (sr.x - sp.x) + g_cs.y * (sr.y - sp.y) + g_cs.z * (sr.z - sp.z)) * base_as;

    // Gradient wrt neighbor kernel controls
    for (int i = 0; i < n_nb; ++i) {
        float3 d_diff = make_float3(qd_rgb[i].x - pred_d.x, qd_rgb[i].y - pred_d.y, qd_rgb[i].z - pred_d.z);
        float dL_dw_d = (g_pd.x * d_diff.x + g_pd.y * d_diff.y + g_pd.z * d_diff.z) * inv_wd;
        float wd_i = wd_arr[i];

        float3 s_diff = make_float3(qs_rgb[i].x - pred_s.x, qs_rgb[i].y - pred_s.y, qs_rgb[i].z - pred_s.z);
        float dL_dw_s = (g_ps.x * s_diff.x + g_ps.y * s_diff.y + g_ps.z * s_diff.z) * inv_ws;
        float ws_i = ws_arr[i];

        g_ctrl[2] += dL_dw_d * wd_i * (dld_arr[i] / (sig_ld * ctrl[2]));
        g_ctrl[3] += dL_dw_d * wd_i * (-n_pow_d * dnd_arr[i]);
        g_ctrl[4] += dL_dw_s * ws_i * (dls_arr[i] / (sig_s  * ctrl[4]));
        g_ctrl[5] += (dL_dw_d * wd_i + dL_dw_s * ws_i) * (-dp_arr[i] / (sig_p * ctrl[5]));
        g_ctrl[6] += dL_dw_d * (wd_i * kpow_arr[i] / fmaxf(ctrl[6], 0.1f));
        g_ctrl[7] += dL_dw_s * (ws_i * kpow_arr[i] / fmaxf(ctrl[7], 0.1f));
    }

    const float scales[KPN_OUT_DIM] = {0.65f, 0.65f, 0.75f, 0.75f, 0.75f, 0.60f, 0.60f, 0.70f};
    float inv_n = 1.0f / 64.0f;
    float gh1[KPN_H_DIM];
    for (int i = 0; i < KPN_H_DIM; ++i) gh1[i] = 0.0f;

    for (int j = 0; j < KPN_OUT_DIM; ++j) {
        // ctrl[j] = exp(scale * tanh(z)), d(ctrl)/dz = ctrl[j] * scale * (1 - tanh(z)^2)
        float th = logf(fmaxf(ctrl[j], 1e-4f)) / scales[j];
        float dt = scales[j] * fmaxf(1.0f - th * th, 0.0f) * ctrl[j];
        float g_z = fminf(fmaxf(g_ctrl[j] * dt, -5.0f), 5.0f) * inv_n;
        atomicAdd(&kpn_grads[KPN_B2_OFF + j], g_z);
        const float* wrow = kpn_params + KPN_W2_OFF + j * KPN_H_DIM;
        for (int i = 0; i < KPN_H_DIM; ++i) {
            atomicAdd(&kpn_grads[KPN_W2_OFF + j * KPN_H_DIM + i], g_z * h1[i]);
            gh1[i] += g_z * wrow[i];
        }
    }

    float gh0[KPN_H_DIM];
    for (int i = 0; i < KPN_H_DIM; ++i) gh0[i] = 0.0f;
    for (int j = 0; j < KPN_H_DIM; ++j) {
        float sig = 1.0f / (1.0f + expf(-fminf(fmaxf(z1[j], -16.0f), 16.0f)));
        float dsilu = sig * (1.0f + z1[j] * (1.0f - sig));
        float g_z = gh1[j] * dsilu;
        atomicAdd(&kpn_grads[KPN_B1_OFF + j], g_z);
        const float* wrow = kpn_params + KPN_W1_OFF + j * KPN_H_DIM;
        for (int i = 0; i < KPN_H_DIM; ++i) {
            atomicAdd(&kpn_grads[KPN_W1_OFF + j * KPN_H_DIM + i], g_z * h0[i]);
            gh0[i] += g_z * wrow[i];
        }
    }

    float gx_hash[KPN_HASH_DIM] = {0, 0, 0, 0};
    for (int j = 0; j < KPN_H_DIM; ++j) {
        float sig = 1.0f / (1.0f + expf(-fminf(fmaxf(z0[j], -16.0f), 16.0f)));
        float dsilu = sig * (1.0f + z0[j] * (1.0f - sig));
        float g_z = gh0[j] * dsilu;
        atomicAdd(&kpn_grads[KPN_B0_OFF + j], g_z);
        const float* wrow = kpn_params + KPN_W0_OFF + j * KPN_IN_DIM;
        for (int i = 0; i < KPN_IN_DIM; ++i) {
            atomicAdd(&kpn_grads[KPN_W0_OFF + j * KPN_IN_DIM + i], g_z * feat20[i]);
            if (i >= 16) gx_hash[i - 16] += g_z * wrow[i];
        }
    }
    #pragma unroll
    for (int lvl = 0; lvl < KPN_HASH_LEVELS; ++lvl) {
        int base = (lvl * KPN_HASH_BUCKETS + (int)buckets[lvl]) * KPN_HASH_DIM;
        #pragma unroll
        for (int d = 0; d < KPN_HASH_DIM; ++d) {
            atomicAdd(&kpn_grads[base + d], gx_hash[d]);
        }
    }
}

extern "C" __global__ void kpn_adamw_ema_kernel(
    float* __restrict__ params,
    float* __restrict__ params_ema,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ grads,
    float lr, float ema_decay, int step_idx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= KPN_TOTAL_PARAMS) return;

    float g = grads[i];
    if (!isfinite(g)) g = 0.0f;
    g = fminf(fmaxf(g, -2.0f), 2.0f);

    float m = 0.9f * m_buf[i] + 0.1f * g;
    float v = 0.999f * v_buf[i] + 0.001f * g * g;
    m_buf[i] = m;
    v_buf[i] = v;

    float bc1 = 1.0f - powf(0.9f, (float)max(step_idx, 1));
    float bc2 = 1.0f - powf(0.999f, (float)max(step_idx, 1));
    float m_hat = m / fmaxf(bc1, 1e-6f);
    float v_hat = v / fmaxf(bc2, 1e-6f);

    float lr_eff = (i < KPN_HASH_PARAMS) ? (lr * 1.6f) : lr;
    float p = params[i] * (1.0f - lr_eff * 1e-4f) - lr_eff * m_hat / (sqrtf(v_hat) + 1e-8f);
    p = fminf(fmaxf(p, -2.5f), 2.5f);
    params[i] = p;
    params_ema[i] = ema_decay * params_ema[i] + (1.0f - ema_decay) * p;
}
