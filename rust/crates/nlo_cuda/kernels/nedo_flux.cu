// exp_037_nedo_flux_solver: Factorized Symmetric Bounded-Conductance NeDO Residual Solver (sm_86)
// Zero offline data, strictly noise-uncorrelated k=0 edge features, bitwise c_pq == c_qp symmetry,
// discrete maximum principle (sum_q c_pq <= 1), zero-sum energy conservation (Neumann BC),
// and unbiased cross-frame linear-L2 online training over jittered 32x32 tiles.
//
// Parameter layouts (stored in a shared 2251-float buffer):
//   node_mode 0 (per_iter_h16): 16 -> 32 -> 32 -> 16 (SiLU) + linear 40 -> 3 edge head = 2251 params
//   node_mode 1 (shared_h16):   16 -> 32 -> 32 -> 16 (SiLU) + linear 40 -> 3 edge head = 2251 params (1x/frame)
//   node_mode 2 (shared_h8):    16 -> 24 -> 24 ->  8 (SiLU) + linear 24 -> 3 edge head = 1283 params (1x/frame)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define NEDO_X_DIM        16
#define NEDO_E_DIM        8
#define NEDO_OUT_DIM      3
#define NEDO_MAX_H0       32
#define NEDO_MAX_H1       32
#define NEDO_MAX_HD       16
#define NEDO_MAX_PARAMS   2251
#define NEDO_MAX_TILES    8
#define NEDO_TILE_W       32
#define NEDO_TILE_HALO    12
#define NEDO_PAD_W        (NEDO_TILE_W + 2 * NEDO_TILE_HALO) // 56
#define NEDO_PAD_AREA     (NEDO_PAD_W * NEDO_PAD_W)          // 3136
#define NEDO_INT_AREA     (NEDO_TILE_W * NEDO_TILE_W)        // 1024

struct NedoLayout {
    int h0, h1, hd;
    int off_w0, off_b0, off_w1, off_b1, off_w2, off_b2;
    int edge_in, off_we, off_be, total;
};

__device__ __forceinline__ NedoLayout nedo_get_layout(int node_mode) {
    NedoLayout L;
    if (node_mode == 2) {
        L.h0 = 24; L.h1 = 24; L.hd = 8;
    } else {
        L.h0 = 32; L.h1 = 32; L.hd = 16;
    }
    L.off_w0 = 0;
    L.off_b0 = L.off_w0 + L.h0 * NEDO_X_DIM;
    L.off_w1 = L.off_b0 + L.h0;
    L.off_b1 = L.off_w1 + L.h1 * L.h0;
    L.off_w2 = L.off_b1 + L.h1;
    L.off_b2 = L.off_w2 + L.hd * L.h1;
    L.edge_in = 2 * L.hd + NEDO_E_DIM;
    L.off_we = L.off_b2 + L.hd;
    L.off_be = L.off_we + NEDO_OUT_DIM * L.edge_in;
    L.total = L.off_be + NEDO_OUT_DIM;
    return L;
}

__device__ __forceinline__ float nedo_luma3(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

__device__ __forceinline__ float nedo_sigmoid(float x) {
    float xc = fminf(fmaxf(x, -16.0f), 16.0f);
    return 1.0f / (1.0f + expf(-xc));
}

__device__ __forceinline__ float nedo_silu(float x) {
    return x * nedo_sigmoid(x);
}

__device__ __forceinline__ float nedo_dsilu(float x) {
    float s = nedo_sigmoid(x);
    float xc = fminf(fmaxf(x, -16.0f), 16.0f);
    return s * (1.0f + xc * (1.0f - s));
}

__device__ __forceinline__ float nedo_prob_to_logit(float w) {
    float u = fminf(fmaxf(w, 0.02f), 0.96f);
    return logf(u / (1.0f - u));
}

__device__ __forceinline__ float nedo_asinhf(float x) {
    float ax = fabsf(x);
    float v = logf(ax + sqrtf(ax * ax + 1.0f));
    return (x < 0.0f) ? -v : v;
}

__device__ __forceinline__ float nedo_dasinhf(float x) {
    return rsqrtf(x * x + 1.0f);
}

__device__ __forceinline__ float3 nedo_unpack_oct16(unsigned int p) {
    // Exact match to kpcn_pack_oct16 / kpcn_unpack_oct16 (uint16 SNORM, NOT FP16 half2!)
    float ox = ((float)(p & 0xFFFFU) - 32768.0f) * (1.0f / 32767.0f);
    float oy = ((float)(p >> 16) - 32768.0f) * (1.0f / 32767.0f);
    float oz = 1.0f - fabsf(ox) - fabsf(oy);
    if (oz < 0.0f) {
        float tx = (1.0f - fabsf(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float ty = (1.0f - fabsf(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx; oy = ty;
    }
    float il = rsqrtf(fmaxf(ox * ox + oy * oy + oz * oz, 1e-12f));
    return make_float3(ox * il, oy * il, oz * il);
}

__device__ __forceinline__ float3 nedo_reconstruct_rel_pos(
    int x, int y, float t, int W, int H, float jx, float jy,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz
) {
    // Exact match to kpcn_reconstruct_rel_pos (+jx, +jy!)
    float px = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
    float py = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
    float dx = fx + px * rx + py * ux;
    float dy = fy + px * ry + py * uy;
    float dz = fz + px * rz + py * uz;
    float il = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-12f)) * t;
    return make_float3(dx * il, dy * il, dz * il);
}

__device__ __forceinline__ unsigned int nedo_lin_to_srgb_u8(float x) {
    float v = fmaxf(x, 0.0f);
    float tm = (v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f);
    tm = fminf(fmaxf(tm, 0.0f), 1.0f);
    float s = (tm <= 0.0031308f) ? (12.92f * tm) : (1.055f * powf(tm, 1.0f / 2.4f) - 0.055f);
    int iv = (int)floorf(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f + 0.5f);
    return (unsigned int)iv;
}

__device__ __forceinline__ float nedo_hash01(unsigned long long s) {
    s ^= s >> 33;
    s *= 0xff51afd7ed558ccdULL;
    s ^= s >> 33;
    s *= 0xc4ceb9fe1a85ec53ULL;
    s ^= s >> 33;
    return (float)(s & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void nedo_edge_offsets(int e, int s, int* dx, int* dy, float* kd) {
    if (e == 0)      { *dx = s; *dy = 0;  *kd = 1.0f; }
    else if (e == 1) { *dx = 0; *dy = s;  *kd = 1.0f; }
    else if (e == 2) { *dx = s; *dy = s;  *kd = 0.49f; } // 0.70 * 0.70
    else             { *dx = s; *dy = -s; *kd = 0.49f; }
}

__device__ __forceinline__ void nedo_bwd_edge_offsets(int e, int s, int* dx, int* dy) {
    if (e == 0)      { *dx = -s; *dy = 0; }
    else if (e == 1) { *dx = 0;  *dy = -s; }
    else if (e == 2) { *dx = -s; *dy = -s; }
    else             { *dx = -s; *dy = s; }
}

// Compute strictly symmetric pairwise features e_pq[8] + analytical anchor logits z_ana + validity mask
__device__ __forceinline__ void nedo_edge_features_and_anchor(
    int xp, int yp, uint4 gbp, float4 metap, float2 varp,
    int xq, int yq, uint4 gbq, float4 metaq, float2 varq,
    int pass_k, int lobe, int stride, float kd,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy,
    float e_out[NEDO_E_DIM],
    float* z_ana_out,
    int* valid_out
) {
    *valid_out = 0;
    *z_ana_out = 0.0f;
    float tp = __uint_as_float(gbp.x);
    float tq = __uint_as_float(gbq.x);
    if (tp < 0.0f || tq < 0.0f) return;

    float3 np = nedo_unpack_oct16(gbp.y);
    float3 nq = nedo_unpack_oct16(gbq.y);
    float nd = fmaxf(fminf(np.x * nq.x + np.y * nq.y + np.z * nq.z, 1.0f), 0.0f);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
    float rp = rhp.x, htp = rhp.y;
    float rq = rhq.x, htq = rhq.y;
    bool same_m = (gbp.w == gbq.w);

    float3 ptp = nedo_reconstruct_rel_pos(xp, yp, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float3 ptq = nedo_reconstruct_rel_pos(xq, yq, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float vx = ptq.x - ptp.x, vy = ptq.y - ptp.y, vz = ptq.z - ptp.z;
    float dp_sym = fmaxf(fabsf(vx * np.x + vy * np.y + vz * np.z), fabsf(vx * nq.x + vy * nq.y + vz * nq.z));
    float t_sym = fmaxf(0.5f * (tp + tq), 0.0f);
    float r_mean = 0.5f * (rp + rq);
    float dr = fabsf(rp - rq);

    float pd_mul = (pass_k == 0) ? 1.25f : ((pass_k == 1) ? 1.75f : 2.75f);
    float sigma_pd = fmaxf(0.045f * t_sym, 0.018f) * pd_mul;
    float sigma_ps = fmaxf(0.030f * t_sym, 0.012f);
    float sigma_pr = fmaxf(0.022f * t_sym, 0.009f);

    if (lobe == 0) {
        if (nd >= 0.72f && dp_sym <= sigma_pd * 4.0f) {
            float k_mul = (pass_k == 2) ? 0.5f : 1.0f;
            float w0 = k_mul * kd * powf(nd, 64.0f) * expf(-dp_sym / sigma_pd) * (same_m ? 1.0f : 0.35f);
            *z_ana_out = nedo_prob_to_logit(w0);
            *valid_out = 1;
        }
    } else if (lobe == 1) {
        bool active = (pass_k == 0) || (pass_k == 1 && rp >= 0.12f && rq >= 0.12f) || (pass_k == 2 && rp >= 0.22f && rq >= 0.22f);
        if (active && same_m) {
            bool is_mir = (pass_k == 0) && (r_mean < 0.055f);
            bool bumpy = (pass_k == 2) ? true : (!is_mir && r_mean >= 0.14f);
            float nd_min = is_mir ? 0.96f : (bumpy ? 0.68f : 0.88f);
            float nd_exp = is_mir ? 128.0f : (bumpy ? 16.0f : 128.0f);
            float dr_tol = is_mir ? 0.02f : (bumpy ? (0.05f + 0.12f * r_mean) : 0.04f);
            float dr_sig = is_mir ? 0.015f : (bumpy ? 0.05f : 0.03f);
            float dp_tol = is_mir ? (sigma_ps * 2.0f) : (bumpy ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));
            bool ok_ht = true;
            if (is_mir && (htp > 0.02f || htq > 0.02f)) {
                ok_ht = (htp > 0.02f && htq > 0.02f && fabsf(htp - htq) <= fmaxf(0.18f * fmaxf(htp, htq), 0.20f));
            }
            if (nd >= nd_min && dp_sym <= dp_tol && dr <= dr_tol && ok_ht) {
                float k_mul = (pass_k == 0) ? 1.0f : ((pass_k == 1) ? 0.80f : 0.55f);
                float w0 = k_mul * kd * powf(nd, nd_exp) * expf(-dp_sym / sigma_ps - dr / dr_sig);
                *z_ana_out = nedo_prob_to_logit(w0);
                *valid_out = 1;
            }
        }
    } else {
        if (pass_k == 0 && same_m && nd >= 0.85f && dp_sym <= sigma_pr * 3.5f) {
            float w0 = 0.225f * powf(nd, 128.0f) * expf(-dp_sym / sigma_pr);
            *z_ana_out = nedo_prob_to_logit(w0);
            *valid_out = 1;
        }
    }

    if (*valid_out) {
        float sigma_ref = (lobe == 0) ? sigma_pd : ((lobe == 1) ? sigma_ps : sigma_pr);
        e_out[0] = nd;
        e_out[1] = fminf(dp_sym / fmaxf(sigma_ref, 1e-4f), 8.0f) * 0.25f;
        e_out[2] = same_m ? 1.0f : 0.0f;
        e_out[3] = r_mean;
        e_out[4] = dr;
        e_out[5] = log1pf(0.5f * (fabsf(metap.z - metaq.z) + fabsf(metap.w - metaq.w))) * 0.25f;
        e_out[6] = log1pf(0.25f * (fmaxf(varp.x, 0.0f) + fmaxf(varq.x, 0.0f) + fmaxf(varp.y, 0.0f) + fmaxf(varq.y, 0.0f))) * 0.25f;
        e_out[7] = (float)stride * (1.0f / 7.0f);
    }
}

__device__ __forceinline__ float nedo_eval_edge_dz(
    const float* __restrict__ params, const NedoLayout& L,
    const float* hp, const float* hq, const float e[NEDO_E_DIM], int lobe
) {
    const float* w = params + L.off_we + lobe * L.edge_in;
    float sum = params[L.off_be + lobe];
    int hd = L.hd;
    for (int i = 0; i < hd; ++i) {
        sum += w[i] * fabsf(hp[i] - hq[i]);
    }
    for (int i = 0; i < hd; ++i) {
        sum += w[hd + i] * 0.5f * (hp[i] + hq[i]);
    }
    for (int i = 0; i < NEDO_E_DIM; ++i) {
        sum += w[2 * hd + i] * e[i];
    }
    return fminf(fmaxf(sum, -6.0f), 6.0f);
}

__device__ __forceinline__ void nedo_build_node_x(
    uint4 gb, float4 meta, float2 var, int pass_k, int stride,
    float rbar_d, float rbar_s, int use_rbar, float x_out[NEDO_X_DIM]
) {
    float t = __uint_as_float(gb.x);
    if (t < 0.0f) {
        for (int i = 0; i < NEDO_X_DIM; ++i) x_out[i] = 0.0f;
        return;
    }
    float3 n = nedo_unpack_oct16(gb.y);
    float2 rh = __half22float2(*reinterpret_cast<const half2*>(&gb.z));
    x_out[0] = n.x;
    x_out[1] = n.y;
    x_out[2] = n.z;
    x_out[3] = log1pf(fmaxf(t, 0.0f)) * 0.25f;
    x_out[4] = rh.x;
    x_out[5] = log1pf(fmaxf(rh.y, 0.0f)) * 0.25f;
    x_out[6] = log1pf(fmaxf(meta.z, 0.0f)) * 0.25f;
    x_out[7] = log1pf(fmaxf(meta.w, 0.0f)) * 0.25f;
    x_out[8] = log1pf(fmaxf(var.x, 0.0f)) * 0.25f;
    x_out[9] = log1pf(fmaxf(var.y, 0.0f)) * 0.25f;
    x_out[10] = fminf(fmaxf(meta.x * (1.0f / 12.0f), 0.0f), 1.0f);
    x_out[11] = fminf(fmaxf(meta.y * (1.0f / 16.0f), 0.0f), 1.0f);
    x_out[12] = (float)stride * (1.0f / 7.0f);
    x_out[13] = (float)pass_k * 0.5f;
    if (use_rbar && pass_k >= 1) {
        x_out[14] = nedo_asinhf(rbar_d) * 0.25f;
        x_out[15] = nedo_asinhf(rbar_s) * 0.25f;
    } else {
        x_out[14] = 0.0f;
        x_out[15] = 0.0f;
    }
}

__device__ __forceinline__ void nedo_node_forward(
    const float* __restrict__ params, const NedoLayout& L,
    const float x[NEDO_X_DIM],
    float* z0_opt, float* a0_opt,
    float* z1_opt, float* a1_opt,
    float* h_out
) {
    float a0[NEDO_MAX_H0];
    float a1[NEDO_MAX_H1];
    for (int i = 0; i < L.h0; ++i) {
        float s = params[L.off_b0 + i];
        const float* wi = params + L.off_w0 + i * NEDO_X_DIM;
        for (int j = 0; j < NEDO_X_DIM; ++j) s += wi[j] * x[j];
        if (z0_opt) z0_opt[i] = s;
        float av = nedo_silu(s);
        a0[i] = av;
        if (a0_opt) a0_opt[i] = av;
    }
    for (int i = 0; i < L.h1; ++i) {
        float s = params[L.off_b1 + i];
        const float* wi = params + L.off_w1 + i * L.h0;
        for (int j = 0; j < L.h0; ++j) s += wi[j] * a0[j];
        if (z1_opt) z1_opt[i] = s;
        float av = nedo_silu(s);
        a1[i] = av;
        if (a1_opt) a1_opt[i] = av;
    }
    for (int i = 0; i < L.hd; ++i) {
        float s = params[L.off_b2 + i];
        const float* wi = params + L.off_w2 + i * L.h1;
        for (int j = 0; j < L.h1; ++j) s += wi[j] * a1[j];
        h_out[i] = s;
    }
}

__device__ __forceinline__ float nedo_compute_rbar_luma_3x3(
    int x, int y, int W, int H,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ r_buf
) {
    int pix = y * W + x;
    uint4 gbc = __ldg(&pack_gb[pix]);
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) return 0.0f;
    float3 nc = nedo_unpack_oct16(gbc.y);
    float acc = 0.0f, ws = 0.0f;
    float tol = fmaxf(0.08f * tc, 0.03f);
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int px = x + dx;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nq = nedo_unpack_oct16(gbq.y);
            if (nc.x * nq.x + nc.y * nq.y + nc.z * nq.z < 0.72f) continue;
            if (fabsf(tq - tc) > tol) continue;
            float w = (dx == 0 && dy == 0) ? 2.0f : 1.0f;
            float4 rv = __ldg(&r_buf[qp]);
            acc += w * nedo_luma3(rv.x, rv.y, rv.z);
            ws += w;
        }
    }
    return (ws > 0.0f) ? (acc / ws) : 0.0f;
}

// ====================================================================================================
// 1. Initialization & Prep Kernels
// ====================================================================================================

extern "C" __global__ void nedo_init_params_kernel(
    float* __restrict__ params, unsigned long long seed, int node_mode
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NEDO_MAX_PARAMS) return;
    NedoLayout L = nedo_get_layout(node_mode);
    float val = 0.0f;
    if (i < L.off_b0) {
        float lim = 0.5f * sqrtf(6.0f / (float)(NEDO_X_DIM + L.h0));
        val = (2.0f * nedo_hash01(seed * 2654435761ULL + (unsigned long long)i + 11ULL) - 1.0f) * lim;
    } else if (i >= L.off_w1 && i < L.off_b1) {
        float lim = 0.5f * sqrtf(6.0f / (float)(L.h0 + L.h1));
        val = (2.0f * nedo_hash01(seed * 40503ULL + (unsigned long long)i + 97ULL) - 1.0f) * lim;
    } else if (i >= L.off_w2 && i < L.off_b2) {
        float lim = 0.5f * sqrtf(6.0f / (float)(L.h1 + L.hd));
        val = (2.0f * nedo_hash01(seed * 12289ULL + (unsigned long long)i + 251ULL) - 1.0f) * lim;
    }
    // b0, b1, b2, We, be strictly ZERO -> frame 0 starts cleanly at delta_z === 0!
    params[i] = val;
}

// Extract R^(0) = hist - chat (float4, zero-mean residual) & update frame-t var_hist[cur] (NOT read on frame t!)
extern "C" __global__ void nedo_extract_r0_and_var_kernel(
    const float4* __restrict__ diff_hist,
    const float4* __restrict__ spec_hist,
    const float4* __restrict__ dir_hist,
    const float4* __restrict__ diff_cur,
    const float4* __restrict__ spec_cur,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ chat_d,
    const float4* __restrict__ chat_s,
    const uint4*  __restrict__ pack_gb,
    const half2*  __restrict__ var_hist_prev,
    half2* __restrict__ var_hist_cur,
    float4* __restrict__ r_d_out,
    float4* __restrict__ r_s_out,
    float4* __restrict__ r_r_out,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gb = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gb.x) < 0.0f) {
        float4 z = make_float4(0, 0, 0, 0);
        r_d_out[pix] = z; r_s_out[pix] = z; r_r_out[pix] = z;
        var_hist_cur[pix] = __floats2half2_rn(0.0f, 0.0f);
        return;
    }
    float4 dh = __ldg(&diff_hist[pix]);
    float4 sh = __ldg(&spec_hist[pix]);
    float4 rh = __ldg(&dir_hist[pix]);
    float4 cd = __ldg(&chat_d[pix]);
    float4 cs = __ldg(&chat_s[pix]);
    r_d_out[pix] = make_float4(dh.x - cd.x, dh.y - cd.y, dh.z - cd.z, 0.0f);
    r_s_out[pix] = make_float4(sh.x - cs.x, sh.y - cs.y, sh.z - cs.z, 0.0f);
    r_r_out[pix] = make_float4(rh.x, rh.y, rh.z, 0.0f);

    float4 dc = __ldg(&diff_cur[pix]);
    float4 sc = __ldg(&spec_cur[pix]);
    float4 dpw = __ldg(&diff_prev_w[pix]);
    float4 spw = __ldg(&spec_prev_w[pix]);
    float2 vp = __half22float2(__ldg(&var_hist_prev[pix]));
    float dd_l = nedo_luma3(dc.x - dpw.x, dc.y - dpw.y, dc.z - dpw.z);
    float ds_l = nedo_luma3(sc.x - spw.x, sc.y - spw.y, sc.z - spw.z);
    float vd_n = fminf(dd_l * dd_l, 100.0f);
    float vs_n = fminf(ds_l * ds_l, 100.0f);
    float vd_out = (dpw.w < 0.05f) ? vd_n : (0.85f * fmaxf(vp.x, 0.0f) + 0.15f * vd_n);
    float vs_out = (spw.w < 0.05f) ? vs_n : (0.85f * fmaxf(vp.y, 0.0f) + 0.15f * vs_n);
    var_hist_cur[pix] = __floats2half2_rn(fminf(vd_out, 100.0f), fminf(vs_out, 100.0f));
}

// Per-pixel Node MLP embedding (strictly reads var_hist_prev from frame t-1!)
extern "C" __global__ void nedo_node_embed_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    const float4* __restrict__ r_d_in,
    const float4* __restrict__ r_s_in,
    half* __restrict__ h_out,
    int W, int H, int pass_k, int stride, int node_mode, int use_rbar
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    NedoLayout L = nedo_get_layout(node_mode);
    uint4 gb = __ldg(&pack_gb[pix]);
    half* dst = h_out + (size_t)pix * L.hd;
    if (__uint_as_float(gb.x) < 0.0f) {
        for (int i = 0; i < L.hd; ++i) dst[i] = __float2half(0.0f);
        return;
    }
    float4 meta = __ldg(&meta_prev_w[pix]);
    float2 varp = __half22float2(__ldg(&var_hist_prev[pix]));
    float rb_d = 0.0f, rb_s = 0.0f;
    if (use_rbar && pass_k >= 1) {
        int x = pix % W, y = pix / W;
        rb_d = nedo_compute_rbar_luma_3x3(x, y, W, H, pack_gb, r_d_in);
        rb_s = nedo_compute_rbar_luma_3x3(x, y, W, H, pack_gb, r_s_in);
    }
    float x_in[NEDO_X_DIM];
    nedo_build_node_x(gb, meta, varp, pass_k, stride, rb_d, rb_s, use_rbar, x_in);
    float hv[NEDO_MAX_HD];
    nedo_node_forward(params, L, x_in, nullptr, nullptr, nullptr, nullptr, hv);
    for (int i = 0; i < L.hd; ++i) dst[i] = __float2half(hv[i]);
}

// ====================================================================================================
// 2. Runtime Bitwise-Symmetric Edge Conductance + Lock-Free Normalization + Exact Flux Step Kernels
// ====================================================================================================

// k = 0 (stride = 1): 18x18 shared-memory tile (25.9 KB max) computes 4 forward edges for D, S, R simultaneously!
extern "C" __global__ void nedo_edges_k0_smem_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    const half*   __restrict__ h_in,
    float4* __restrict__ c_d_out,
    float4* __restrict__ c_s_out,
    float4* __restrict__ c_r_out,
    int W, int H, int node_mode, int cap_mode, int frozen_null,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    // 18x18 tile for block (16x16), padded +/-1 on all sides to cover (+1,0),(0,+1),(+1,+1),(+1,-1)
    __shared__ uint4 s_gb[18 * 18];
    __shared__ ushort2 s_meta[18 * 18];
    __shared__ half2 s_var[18 * 18];
    __shared__ half  s_h[18 * 18 * NEDO_MAX_HD];

    NedoLayout L = nedo_get_layout(node_mode);
    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;
    int hd = L.hd;

    for (int i = tid; i < 18 * 18; i += 256) {
        int ty = i / 18;
        int tx = i - ty * 18;
        int gx = bx + tx - 1;
        int gy = by + ty - 1;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int p = gy * W + gx;
            uint4 gb = __ldg(&pack_gb[p]);
            s_gb[i] = gb;
            float4 m = __ldg(&meta_prev_w[p]);
            s_meta[i] = make_ushort2(__half_as_ushort(__float2half(m.z)), __half_as_ushort(__float2half(m.w)));
            s_var[i] = __ldg(&var_hist_prev[p]);
            const half* hp = h_in + (size_t)p * hd;
            half* sh = s_h + i * NEDO_MAX_HD;
            for (int k = 0; k < hd; ++k) sh[k] = __ldg(&hp[k]);
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
            s_meta[i] = make_ushort2(0, 0);
            s_var[i] = __floats2half2_rn(0.0f, 0.0f);
            half* sh = s_h + i * NEDO_MAX_HD;
            for (int k = 0; k < hd; ++k) sh[k] = __float2half(0.0f);
        }
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 1) * 18 + ((int)threadIdx.x + 1);
    uint4 gbp = s_gb[si];
    float gamma = (cap_mode == 1) ? 0.5f : 0.125f;

    float cd[4] = {0, 0, 0, 0};
    float cs[4] = {0, 0, 0, 0};
    float cr[4] = {0, 0, 0, 0};

    if (__uint_as_float(gbp.x) >= 0.0f) {
        float4 metap = make_float4(0, 0, __half2float(__ushort_as_half(s_meta[si].x)), __half2float(__ushort_as_half(s_meta[si].y)));
        float2 varp = __half22float2(s_var[si]);
        float hp[NEDO_MAX_HD];
        for (int k = 0; k < hd; ++k) hp[k] = __half2float(s_h[si * NEDO_MAX_HD + k]);

        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int dx, dy; float kd;
            nedo_edge_offsets(e, 1, &dx, &dy, &kd);
            int xq = x + dx, yq = y + dy;
            if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
            int qi = si + dy * 18 + dx;
            uint4 gbq = s_gb[qi];
            if (__uint_as_float(gbq.x) < 0.0f) continue;

            float4 metaq = make_float4(0, 0, __half2float(__ushort_as_half(s_meta[qi].x)), __half2float(__ushort_as_half(s_meta[qi].y)));
            float2 varq = __half22float2(s_var[qi]);
            float hq[NEDO_MAX_HD];
            if (!frozen_null) {
                for (int k = 0; k < hd; ++k) hq[k] = __half2float(s_h[qi * NEDO_MAX_HD + k]);
            }

            float epq[NEDO_E_DIM], z_ana; int val;
            nedo_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, 0, 0, 1, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                float dz = frozen_null ? 0.0f : nedo_eval_edge_dz(params, L, hp, hq, epq, 0);
                cd[e] = gamma * nedo_sigmoid(z_ana + dz);
            }
            nedo_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, 0, 1, 1, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                float dz = frozen_null ? 0.0f : nedo_eval_edge_dz(params, L, hp, hq, epq, 1);
                cs[e] = gamma * nedo_sigmoid(z_ana + dz);
            }
            nedo_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, 0, 2, 1, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                float dz = frozen_null ? 0.0f : nedo_eval_edge_dz(params, L, hp, hq, epq, 2);
                cr[e] = gamma * nedo_sigmoid(z_ana + dz);
            }
        }
    }
    c_d_out[pix] = make_float4(cd[0], cd[1], cd[2], cd[3]);
    c_s_out[pix] = make_float4(cs[0], cs[1], cs[2], cs[3]);
    c_r_out[pix] = make_float4(cr[0], cr[1], cr[2], cr[3]);
}

// k >= 1 (diffuse stride 3 or 7, specular stride 2 or 3): coalesced __ldg global reads
extern "C" __global__ void nedo_edges_k_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    const half*   __restrict__ h_in,
    float4* __restrict__ c_d_out,
    float4* __restrict__ c_s_out,
    int W, int H, int pass_k, int s_d, int s_s, int node_mode, int cap_mode, int frozen_null,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbp = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gbp.x) < 0.0f) {
        float4 z = make_float4(0, 0, 0, 0);
        c_d_out[pix] = z; c_s_out[pix] = z;
        return;
    }
    NedoLayout L = nedo_get_layout(node_mode);
    int hd = L.hd;
    int x = pix % W, y = pix / W;
    float4 metap = __ldg(&meta_prev_w[pix]);
    float2 varp = __half22float2(__ldg(&var_hist_prev[pix]));
    float gamma = (cap_mode == 1) ? 0.5f : 0.125f;
    float rp = __half2float((*reinterpret_cast<const half2*>(&gbp.z)).x);

    float hp[NEDO_MAX_HD];
    if (!frozen_null) {
        const half* ph = h_in + (size_t)pix * hd;
        for (int k = 0; k < hd; ++k) hp[k] = __half2float(__ldg(&ph[k]));
    }

    float cd[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int dx, dy; float kd;
        nedo_edge_offsets(e, s_d, &dx, &dy, &kd);
        int xq = x + dx, yq = y + dy;
        if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
        int qp = yq * W + xq;
        uint4 gbq = __ldg(&pack_gb[qp]);
        float4 metaq = __ldg(&meta_prev_w[qp]);
        float2 varq = __half22float2(__ldg(&var_hist_prev[qp]));
        float epq[NEDO_E_DIM], z_ana; int val;
        nedo_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, pass_k, 0, s_d, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
        if (val) {
            float dz = 0.0f;
            if (!frozen_null) {
                float hq[NEDO_MAX_HD];
                const half* qh = h_in + (size_t)qp * hd;
                for (int k = 0; k < hd; ++k) hq[k] = __half2float(__ldg(&qh[k]));
                dz = nedo_eval_edge_dz(params, L, hp, hq, epq, 0);
            }
            cd[e] = gamma * nedo_sigmoid(z_ana + dz);
        }
    }
    c_d_out[pix] = make_float4(cd[0], cd[1], cd[2], cd[3]);

    float cs[4] = {0, 0, 0, 0};
    float r_min_s = (pass_k == 1) ? 0.12f : 0.22f;
    if (rp >= r_min_s) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int dx, dy; float kd;
            nedo_edge_offsets(e, s_s, &dx, &dy, &kd);
            int xq = x + dx, yq = y + dy;
            if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
            int qp = yq * W + xq;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float4 metaq = __ldg(&meta_prev_w[qp]);
            float2 varq = __half22float2(__ldg(&var_hist_prev[qp]));
            float epq[NEDO_E_DIM], z_ana; int val;
            nedo_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, pass_k, 1, s_s, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                float dz = 0.0f;
                if (!frozen_null) {
                    float hq[NEDO_MAX_HD];
                    const half* qh = h_in + (size_t)qp * hd;
                    for (int k = 0; k < hd; ++k) hq[k] = __half2float(__ldg(&qh[k]));
                    dz = nedo_eval_edge_dz(params, L, hp, hq, epq, 1);
                }
                cs[e] = gamma * nedo_sigmoid(z_ana + dz);
            }
        }
    }
    c_s_out[pix] = make_float4(cs[0], cs[1], cs[2], cs[3]);
}

__device__ __forceinline__ float nedo_get_c_slot(float4 v, int e) {
    return (e == 0) ? v.x : ((e == 1) ? v.y : ((e == 2) ? v.z : v.w));
}

__device__ __forceinline__ float nedo_sum_8_edges(const float4* __restrict__ c_buf, int x, int y, int s, int W, int H) {
    float4 cf = __ldg(&c_buf[y * W + x]);
    float sum = cf.x + cf.y + cf.z + cf.w;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int bx, by;
        nedo_bwd_edge_offsets(e, s, &bx, &by);
        int xq = x + bx, yq = y + by;
        if (xq >= 0 && xq < W && yq >= 0 && yq < H) {
            sum += nedo_get_c_slot(__ldg(&c_buf[yq * W + xq]), e);
        }
    }
    return sum;
}

extern "C" __global__ void nedo_sum_s_k_kernel(
    const float4* __restrict__ c_d,
    const float4* __restrict__ c_s,
    const float4* __restrict__ c_r, // nullable when pass_k > 0
    float* __restrict__ s_d_out,
    float* __restrict__ s_s_out,
    float* __restrict__ s_r_out,    // nullable when pass_k > 0
    int W, int H, int s_d, int s_s, int do_dir
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    int x = pix % W, y = pix / W;
    s_d_out[pix] = nedo_sum_8_edges(c_d, x, y, s_d, W, H);
    s_s_out[pix] = nedo_sum_8_edges(c_s, x, y, s_s, W, H);
    if (do_dir && c_r != nullptr && s_r_out != nullptr) {
        s_r_out[pix] = nedo_sum_8_edges(c_r, x, y, 1, W, H);
    }
}

__device__ __forceinline__ float3 nedo_flux_update_pixel(
    int x, int y, int s, int W, int H,
    const float4* __restrict__ r_in,
    const float4* __restrict__ c_buf,
    const float*  __restrict__ s_buf, // nullptr for cap_fixed8
    int cap_mode
) {
    int pix = y * W + x;
    float4 rp = __ldg(&r_in[pix]);
    float4 cf = __ldg(&c_buf[pix]);
    float sp = (cap_mode == 1 && s_buf != nullptr) ? __ldg(&s_buf[pix]) : 0.0f;
    float3 acc = make_float3(rp.x, rp.y, rp.z);

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float c_raw = nedo_get_c_slot(cf, e);
        if (c_raw <= 0.0f) continue;
        int dx, dy; float kd;
        nedo_edge_offsets(e, s, &dx, &dy, &kd);
        int xq = x + dx, yq = y + dy;
        if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
        int qp = yq * W + xq;
        float c_pq = c_raw;
        if (cap_mode == 1 && s_buf != nullptr) {
            float sq = __ldg(&s_buf[qp]);
            c_pq = c_raw / fmaxf(1.0f, fmaxf(sp, sq));
        }
        float4 rq = __ldg(&r_in[qp]);
        acc.x += c_pq * (rq.x - rp.x);
        acc.y += c_pq * (rq.y - rp.y);
        acc.z += c_pq * (rq.z - rp.z);
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int bx, by;
        nedo_bwd_edge_offsets(e, s, &bx, &by);
        int xq = x + bx, yq = y + by;
        if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
        int qp = yq * W + xq;
        float c_raw = nedo_get_c_slot(__ldg(&c_buf[qp]), e);
        if (c_raw <= 0.0f) continue;
        float c_pq = c_raw;
        if (cap_mode == 1 && s_buf != nullptr) {
            float sq = __ldg(&s_buf[qp]);
            c_pq = c_raw / fmaxf(1.0f, fmaxf(sp, sq));
        }
        float4 rq = __ldg(&r_in[qp]);
        acc.x += c_pq * (rq.x - rp.x);
        acc.y += c_pq * (rq.y - rp.y);
        acc.z += c_pq * (rq.z - rp.z);
    }
    return acc;
}

extern "C" __global__ void nedo_flux_k_kernel(
    const float4* __restrict__ r_d_in,
    const float4* __restrict__ r_s_in,
    const float4* __restrict__ r_r_in, // nullable when do_dir == 0
    const float4* __restrict__ c_d,
    const float4* __restrict__ c_s,
    const float4* __restrict__ c_r,    // nullable
    const float*  __restrict__ s_d_sum,
    const float*  __restrict__ s_s_sum,
    const float*  __restrict__ s_r_sum,
    float4* __restrict__ r_d_out,
    float4* __restrict__ r_s_out,
    float4* __restrict__ r_r_out,      // nullable
    int W, int H, int s_d, int s_s, int do_dir, int cap_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    int x = pix % W, y = pix / W;
    float3 od = nedo_flux_update_pixel(x, y, s_d, W, H, r_d_in, c_d, s_d_sum, cap_mode);
    float3 os = nedo_flux_update_pixel(x, y, s_s, W, H, r_s_in, c_s, s_s_sum, cap_mode);
    r_d_out[pix] = make_float4(od.x, od.y, od.z, 0.0f);
    r_s_out[pix] = make_float4(os.x, os.y, os.z, 0.0f);
    if (do_dir && r_r_in != nullptr && c_r != nullptr && r_r_out != nullptr) {
        float3 or_ = nedo_flux_update_pixel(x, y, 1, W, H, r_r_in, c_r, s_r_sum, cap_mode);
        r_r_out[pix] = make_float4(or_.x, or_.y, or_.z, 0.0f);
    }
}

extern "C" __global__ void nedo_flux_k2_composite_kernel(
    const float4* __restrict__ r_d_in,
    const float4* __restrict__ r_s_in,
    const float4* __restrict__ r_r_in,
    const float4* __restrict__ c_d,
    const float4* __restrict__ c_s,
    const float*  __restrict__ s_d_sum,
    const float*  __restrict__ s_s_sum,
    const float4* __restrict__ vol_in,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, float exposure, int s_d, int s_s, int cap_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;

    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;
    uint4 gbc = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gbc.x) >= 0.0f) {
        int x = pix % W, y = pix / W;
        float3 di = nedo_flux_update_pixel(x, y, s_d, W, H, r_d_in, c_d, s_d_sum, cap_mode);
        float3 si = nedo_flux_update_pixel(x, y, s_s, W, H, r_s_in, c_s, s_s_sum, cap_mode);
        float4 dd = __ldg(&r_r_in[pix]);
        float4 cd = __ldg(&chat_d_in[pix]);
        float4 cs = __ldg(&chat_s_in[pix]);
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float dk0 = fmaxf(da.x * da.w, 0.03f), dk1 = fmaxf(da.y * da.w, 0.03f), dk2 = fmaxf(da.z * da.w, 0.03f);
        float sk0 = fmaxf(sa.x * sa.w, 0.03f), sk1 = fmaxf(sa.y * sa.w, 0.03f), sk2 = fmaxf(sa.z * sa.w, 0.03f);
        r += fmaxf(di.x + cd.x + dd.x, 0.0f) * dk0 + fmaxf(si.x + cs.x, 0.0f) * sk0;
        g += fmaxf(di.y + cd.y + dd.y, 0.0f) * dk1 + fmaxf(si.y + cs.y, 0.0f) * sk1;
        b += fmaxf(di.z + cd.z + dd.z, 0.0f) * dk2 + fmaxf(si.z + cs.z, 0.0f) * sk2;
        if (vol_in != nullptr) {
            float4 vv = __ldg(&vol_in[pix]);
            r += fmaxf(vv.x, 0.0f); g += fmaxf(vv.y, 0.0f); b += fmaxf(vv.z, 0.0f);
        }
    }
    r = (isfinite(r) && r > 0.0f) ? r : 0.0f;
    g = (isfinite(g) && g > 0.0f) ? g : 0.0f;
    b = (isfinite(b) && b > 0.0f) ? b : 0.0f;
    out_rgb[pix * 3 + 0] = r;
    out_rgb[pix * 3 + 1] = g;
    out_rgb[pix * 3 + 2] = b;
    if (out_rgba8 != nullptr) {
        unsigned int rb = nedo_lin_to_srgb_u8(r * exposure);
        unsigned int gb = nedo_lin_to_srgb_u8(g * exposure);
        unsigned int bb = nedo_lin_to_srgb_u8(b * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | 0xFF000000U;
    }
}

// ====================================================================================================
// 3. Unbiased Cross-Frame Linear-L2 Online Training Over Jittered 32x32 (+12 halo = 56x56) Prev Tiles
// ====================================================================================================

extern "C" __global__ void nedo_train_scatter_targets_kernel(
    const int*    __restrict__ tile_xy,      // [n_tiles * 2] top-left of 32x32 interior in frame t-1
    int n_tiles,
    const int*    __restrict__ warp_d,
    const int*    __restrict__ warp_s,
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ chat_d_cur,
    const float4* __restrict__ chat_s_cur,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ meta_prev_w,
    const uint4*  __restrict__ pack_gb_cur,
    const uint4*  __restrict__ pack_gb_prev,
    float4* __restrict__ tgt_d_sum,          // [n_tiles * 1024] (.xyz=sum, .w=count)
    float4* __restrict__ tgt_s_sum,
    float4* __restrict__ tgt_r_sum,
    float*  __restrict__ cg_d_sum,           // [n_tiles * 1024] stop-grad |chat_t|
    float*  __restrict__ cg_s_sum,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbc = __ldg(&pack_gb_cur[pix]);
    if (__uint_as_float(gbc.x) < 0.0f) return;

    float4 mp = __ldg(&meta_prev_w[pix]);
    float4 cdc = __ldg(&chat_d_cur[pix]);
    float4 csc = __ldg(&chat_s_cur[pix]);
    float3 nc = nedo_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));

    // Diffuse + Direct target scatter to frame t-1 coordinate q = warp_d[pix]
    int qd = __ldg(&warp_d[pix]);
    if (qd >= 0 && __ldg(&diff_prev_w[pix]).w >= 0.90f) {
        int qx = qd % W, qy = qd / W;
        int matched = -1;
        for (int t = 0; t < n_tiles; ++t) {
            int tx0 = __ldg(&tile_xy[t * 2 + 0]);
            int ty0 = __ldg(&tile_xy[t * 2 + 1]);
            if (qx >= tx0 && qx < tx0 + NEDO_TILE_W && qy >= ty0 && qy < ty0 + NEDO_TILE_W) {
                matched = t * NEDO_INT_AREA + (qy - ty0) * NEDO_TILE_W + (qx - tx0);
                break;
            }
        }
        if (matched >= 0) {
            uint4 gbp = __ldg(&pack_gb_prev[qd]);
            if (__uint_as_float(gbp.x) >= 0.0f && gbp.w == gbc.w) {
                float3 np = nedo_unpack_oct16(gbp.y);
                float g_cur_d = nedo_luma3(cdc.x, cdc.y, cdc.z);
                if (nc.x * np.x + nc.y * np.y + nc.z * np.z >= 0.95f &&
                    fabsf(log1pf(fmaxf(g_cur_d, 0.0f)) - log1pf(fmaxf(mp.z, 0.0f))) <= 0.35f) {
                    float4 dr = __ldg(&diff_raw[pix]);
                    float4 rr = __ldg(&direct_raw[pix]);
                    if (isfinite(dr.x) && isfinite(dr.y) && isfinite(dr.z) &&
                        isfinite(rr.x) && isfinite(rr.y) && isfinite(rr.z)) {
                        atomicAdd(&tgt_d_sum[matched].x, dr.x - cdc.x);
                        atomicAdd(&tgt_d_sum[matched].y, dr.y - cdc.y);
                        atomicAdd(&tgt_d_sum[matched].z, dr.z - cdc.z);
                        atomicAdd(&tgt_d_sum[matched].w, 1.0f);
                        atomicAdd(&tgt_r_sum[matched].x, rr.x);
                        atomicAdd(&tgt_r_sum[matched].y, rr.y);
                        atomicAdd(&tgt_r_sum[matched].z, rr.z);
                        atomicAdd(&tgt_r_sum[matched].w, 1.0f);
                        atomicAdd(&cg_d_sum[matched], fabsf(g_cur_d));
                    }
                }
            }
        }
    }

    // Specular target scatter to frame t-1 virtual-hit parallax coordinate qs = warp_s[pix]
    int qs = __ldg(&warp_s[pix]);
    if (qs >= 0 && __ldg(&spec_prev_w[pix]).w >= 0.90f) {
        int qx = qs % W, qy = qs / W;
        int matched = -1;
        for (int t = 0; t < n_tiles; ++t) {
            int tx0 = __ldg(&tile_xy[t * 2 + 0]);
            int ty0 = __ldg(&tile_xy[t * 2 + 1]);
            if (qx >= tx0 && qx < tx0 + NEDO_TILE_W && qy >= ty0 && qy < ty0 + NEDO_TILE_W) {
                matched = t * NEDO_INT_AREA + (qy - ty0) * NEDO_TILE_W + (qx - tx0);
                break;
            }
        }
        if (matched >= 0) {
            uint4 gbp = __ldg(&pack_gb_prev[qs]);
            if (__uint_as_float(gbp.x) >= 0.0f && gbp.w == gbc.w) {
                float3 np = nedo_unpack_oct16(gbp.y);
                float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
                float g_cur_s = nedo_luma3(csc.x, csc.y, csc.z);
                if (nc.x * np.x + nc.y * np.y + nc.z * np.z >= 0.95f &&
                    fabsf(rhc.x - rhp.x) <= 0.055f &&
                    fabsf(log1pf(fmaxf(g_cur_s, 0.0f)) - log1pf(fmaxf(mp.w, 0.0f))) <= 0.35f) {
                    float4 sr = __ldg(&spec_raw[pix]);
                    if (isfinite(sr.x) && isfinite(sr.y) && isfinite(sr.z)) {
                        atomicAdd(&tgt_s_sum[matched].x, sr.x - csc.x);
                        atomicAdd(&tgt_s_sum[matched].y, sr.y - csc.y);
                        atomicAdd(&tgt_s_sum[matched].z, sr.z - csc.z);
                        atomicAdd(&tgt_s_sum[matched].w, 1.0f);
                        atomicAdd(&cg_s_sum[matched], fabsf(g_cur_s));
                    }
                }
            }
        }
    }
}

extern "C" __global__ void nedo_train_load_prev_tiles_kernel(
    const int*    __restrict__ tile_xy,
    int n_tiles,
    const uint4*  __restrict__ pack_gb_prev,
    const float4* __restrict__ meta_hist_prev,
    const half2*  __restrict__ var_hist_prev,
    const float4* __restrict__ diff_hist_prev,
    const float4* __restrict__ spec_hist_prev,
    const float4* __restrict__ dir_hist_prev,
    const float4* __restrict__ chat_d_prev,
    const float4* __restrict__ chat_s_prev,
    uint4*  __restrict__ t_gb,
    float4* __restrict__ t_meta,
    half2*  __restrict__ t_var,
    float4* __restrict__ t_rd0,
    float4* __restrict__ t_rs0,
    float4* __restrict__ t_rr0,
    int W, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int gx = __ldg(&tile_xy[t * 2 + 0]) + lx - NEDO_TILE_HALO;
    int gy = __ldg(&tile_xy[t * 2 + 1]) + ly - NEDO_TILE_HALO;
    if (gx < 0 || gx >= W || gy < 0 || gy >= H) {
        t_gb[idx] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        t_meta[idx] = make_float4(0, 0, 0, 0);
        t_var[idx] = __floats2half2_rn(0, 0);
        float4 z = make_float4(0, 0, 0, 0);
        t_rd0[idx] = z; t_rs0[idx] = z; t_rr0[idx] = z;
        return;
    }
    int p = gy * W + gx;
    uint4 gb = __ldg(&pack_gb_prev[p]);
    t_gb[idx] = gb;
    if (__uint_as_float(gb.x) < 0.0f) {
        t_meta[idx] = make_float4(0, 0, 0, 0);
        t_var[idx] = __floats2half2_rn(0, 0);
        float4 z = make_float4(0, 0, 0, 0);
        t_rd0[idx] = z; t_rs0[idx] = z; t_rr0[idx] = z;
        return;
    }
    t_meta[idx] = __ldg(&meta_hist_prev[p]);
    t_var[idx] = __ldg(&var_hist_prev[p]);
    float4 dh = __ldg(&diff_hist_prev[p]);
    float4 sh = __ldg(&spec_hist_prev[p]);
    float4 rh = __ldg(&dir_hist_prev[p]);
    float4 cd = __ldg(&chat_d_prev[p]);
    float4 cs = __ldg(&chat_s_prev[p]);
    t_rd0[idx] = make_float4(dh.x - cd.x, dh.y - cd.y, dh.z - cd.z, 0.0f);
    t_rs0[idx] = make_float4(sh.x - cs.x, sh.y - cs.y, sh.z - cs.z, 0.0f);
    t_rr0[idx] = make_float4(rh.x, rh.y, rh.z, 0.0f);
}

// Tile-local node forward (saves x, z0, a0, z1, a1, h for exact reverse-mode backprop!)
// Plus r_bar_d/r_bar_s 3x3 smoothed luma when use_rbar && pass_k >= 1
extern "C" __global__ void nedo_train_fwd_node_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ t_gb,
    const float4* __restrict__ t_meta,
    const half2*  __restrict__ t_var,
    const float4* __restrict__ t_rd_k,
    const float4* __restrict__ t_rs_k,
    float* __restrict__ t_x,    // [n_tiles * PAD_AREA * 16]
    float* __restrict__ t_z0,   // [n_tiles * PAD_AREA * 32]
    float* __restrict__ t_a0,
    float* __restrict__ t_z1,
    float* __restrict__ t_a1,
    float* __restrict__ t_h,    // [n_tiles * PAD_AREA * 16]
    int n_tiles, int pass_k, int stride, int node_mode, int use_rbar
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    NedoLayout L = nedo_get_layout(node_mode);
    uint4 gb = __ldg(&t_gb[idx]);
    float* x_ptr = t_x + (size_t)idx * NEDO_X_DIM;
    float* z0_ptr = t_z0 + (size_t)idx * L.h0;
    float* a0_ptr = t_a0 + (size_t)idx * L.h0;
    float* z1_ptr = t_z1 + (size_t)idx * L.h1;
    float* a1_ptr = t_a1 + (size_t)idx * L.h1;
    float* h_ptr  = t_h  + (size_t)idx * L.hd;
    if (__uint_as_float(gb.x) < 0.0f) {
        for (int i = 0; i < NEDO_X_DIM; ++i) x_ptr[i] = 0.0f;
        for (int i = 0; i < L.hd; ++i) h_ptr[i] = 0.0f;
        return;
    }
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    float rb_d = 0.0f, rb_s = 0.0f;
    if (use_rbar && pass_k >= 1) {
        rb_d = nedo_compute_rbar_luma_3x3(lx, ly, NEDO_PAD_W, NEDO_PAD_W, t_gb + base, t_rd_k + base);
        rb_s = nedo_compute_rbar_luma_3x3(lx, ly, NEDO_PAD_W, NEDO_PAD_W, t_gb + base, t_rs_k + base);
    }
    float4 meta = __ldg(&t_meta[idx]);
    float2 varp = __half22float2(__ldg(&t_var[idx]));
    float x_loc[NEDO_X_DIM];
    nedo_build_node_x(gb, meta, varp, pass_k, stride, rb_d, rb_s, use_rbar, x_loc);
    for (int i = 0; i < NEDO_X_DIM; ++i) x_ptr[i] = x_loc[i];
    nedo_node_forward(params, L, x_loc, z0_ptr, a0_ptr, z1_ptr, a1_ptr, h_ptr);
}

// Tile-local forward edges (writes c_raw + active mask for backward)
extern "C" __global__ void nedo_train_fwd_edges_kernel(
    const float*  __restrict__ params,
    const int*    __restrict__ tile_xy,
    const uint4*  __restrict__ t_gb,
    const float4* __restrict__ t_meta,
    const half2*  __restrict__ t_var,
    const float*  __restrict__ t_h,
    float4* __restrict__ t_cd_raw,
    float4* __restrict__ t_cs_raw,
    float4* __restrict__ t_cr_raw, // nullable if pass_k > 0
    float4* __restrict__ t_dz_d,   // raw unclamped pre-clamp dz for exact clamp gate
    float4* __restrict__ t_dz_s,
    float4* __restrict__ t_dz_r,
    int n_tiles, int pass_k, int s_d, int s_s, int node_mode, int cap_mode,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    uint4 gbp = __ldg(&t_gb[idx]);
    float4 z = make_float4(0, 0, 0, 0);
    if (__uint_as_float(gbp.x) < 0.0f) {
        t_cd_raw[idx] = z; t_cs_raw[idx] = z;
        t_dz_d[idx] = z; t_dz_s[idx] = z;
        if (pass_k == 0 && t_cr_raw) { t_cr_raw[idx] = z; t_dz_r[idx] = z; }
        return;
    }
    NedoLayout L = nedo_get_layout(node_mode);
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    int tx0 = __ldg(&tile_xy[t * 2 + 0]) - NEDO_TILE_HALO;
    int ty0 = __ldg(&tile_xy[t * 2 + 1]) - NEDO_TILE_HALO;
    int gx = tx0 + lx, gy = ty0 + ly;
    float4 metap = __ldg(&t_meta[idx]);
    float2 varp = __half22float2(__ldg(&t_var[idx]));
    const float* hp = t_h + (size_t)idx * L.hd;
    float gamma = (cap_mode == 1) ? 0.5f : 0.125f;

    float cd[4] = {0,0,0,0}, dzd[4] = {0,0,0,0};
    float cs[4] = {0,0,0,0}, dzs[4] = {0,0,0,0};
    float cr[4] = {0,0,0,0}, dzr[4] = {0,0,0,0};

    for (int e = 0; e < 4; ++e) {
        int dx, dy; float kd;
        nedo_edge_offsets(e, s_d, &dx, &dy, &kd);
        int nlx = lx + dx, nly = ly + dy;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float epq[NEDO_E_DIM], z_ana; int val;
        nedo_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), pass_k, 0, s_d, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
        if (val) {
            const float* hq = t_h + (size_t)qidx * L.hd;
            float raw_dz = params[L.off_be + 0];
            const float* w = params + L.off_we + 0 * L.edge_in;
            for (int i = 0; i < L.hd; ++i) raw_dz += w[i] * fabsf(hp[i] - hq[i]) + w[L.hd + i] * 0.5f * (hp[i] + hq[i]);
            for (int i = 0; i < NEDO_E_DIM; ++i) raw_dz += w[2 * L.hd + i] * epq[i];
            dzd[e] = raw_dz;
            cd[e] = gamma * nedo_sigmoid(z_ana + fminf(fmaxf(raw_dz, -6.0f), 6.0f));
        }
    }
    t_cd_raw[idx] = make_float4(cd[0], cd[1], cd[2], cd[3]);
    t_dz_d[idx] = make_float4(dzd[0], dzd[1], dzd[2], dzd[3]);

    for (int e = 0; e < 4; ++e) {
        int dx, dy; float kd;
        nedo_edge_offsets(e, s_s, &dx, &dy, &kd);
        int nlx = lx + dx, nly = ly + dy;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float epq[NEDO_E_DIM], z_ana; int val;
        nedo_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), pass_k, 1, s_s, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
        if (val) {
            const float* hq = t_h + (size_t)qidx * L.hd;
            float raw_dz = params[L.off_be + 1];
            const float* w = params + L.off_we + 1 * L.edge_in;
            for (int i = 0; i < L.hd; ++i) raw_dz += w[i] * fabsf(hp[i] - hq[i]) + w[L.hd + i] * 0.5f * (hp[i] + hq[i]);
            for (int i = 0; i < NEDO_E_DIM; ++i) raw_dz += w[2 * L.hd + i] * epq[i];
            dzs[e] = raw_dz;
            cs[e] = gamma * nedo_sigmoid(z_ana + fminf(fmaxf(raw_dz, -6.0f), 6.0f));
        }
    }
    t_cs_raw[idx] = make_float4(cs[0], cs[1], cs[2], cs[3]);
    t_dz_s[idx] = make_float4(dzs[0], dzs[1], dzs[2], dzs[3]);

    if (pass_k == 0 && t_cr_raw && t_dz_r) {
        for (int e = 0; e < 4; ++e) {
            int dx, dy; float kd;
            nedo_edge_offsets(e, 1, &dx, &dy, &kd);
            int nlx = lx + dx, nly = ly + dy;
            if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
            int qidx = base + nly * NEDO_PAD_W + nlx;
            float epq[NEDO_E_DIM], z_ana; int val;
            nedo_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), 0, 2, 1, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                const float* hq = t_h + (size_t)qidx * L.hd;
                float raw_dz = params[L.off_be + 2];
                const float* w = params + L.off_we + 2 * L.edge_in;
                for (int i = 0; i < L.hd; ++i) raw_dz += w[i] * fabsf(hp[i] - hq[i]) + w[L.hd + i] * 0.5f * (hp[i] + hq[i]);
                for (int i = 0; i < NEDO_E_DIM; ++i) raw_dz += w[2 * L.hd + i] * epq[i];
                dzr[e] = raw_dz;
                cr[e] = gamma * nedo_sigmoid(z_ana + fminf(fmaxf(raw_dz, -6.0f), 6.0f));
            }
        }
        t_cr_raw[idx] = make_float4(cr[0], cr[1], cr[2], cr[3]);
        t_dz_r[idx] = make_float4(dzr[0], dzr[1], dzr[2], dzr[3]);
    }
}

extern "C" __global__ void nedo_train_sum_s_kernel(
    const float4* __restrict__ t_cd,
    const float4* __restrict__ t_cs,
    const float4* __restrict__ t_cr,
    float* __restrict__ t_sd,
    float* __restrict__ t_ss,
    float* __restrict__ t_sr,
    int n_tiles, int s_d, int s_s, int do_dir
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    t_sd[idx] = nedo_sum_8_edges(t_cd + base, lx, ly, s_d, NEDO_PAD_W, NEDO_PAD_W);
    t_ss[idx] = nedo_sum_8_edges(t_cs + base, lx, ly, s_s, NEDO_PAD_W, NEDO_PAD_W);
    if (do_dir && t_cr && t_sr) {
        t_sr[idx] = nedo_sum_8_edges(t_cr + base, lx, ly, 1, NEDO_PAD_W, NEDO_PAD_W);
    }
}

extern "C" __global__ void nedo_train_fwd_flux_kernel(
    const float4* __restrict__ t_rd_in,
    const float4* __restrict__ t_rs_in,
    const float4* __restrict__ t_rr_in,
    const float4* __restrict__ t_cd,
    const float4* __restrict__ t_cs,
    const float4* __restrict__ t_cr,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    float4* __restrict__ t_rd_out,
    float4* __restrict__ t_rs_out,
    float4* __restrict__ t_rr_out,
    int n_tiles, int s_d, int s_s, int do_dir, int cap_mode
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    float3 od = nedo_flux_update_pixel(lx, ly, s_d, NEDO_PAD_W, NEDO_PAD_W, t_rd_in + base, t_cd + base, t_sd ? (t_sd + base) : nullptr, cap_mode);
    float3 os = nedo_flux_update_pixel(lx, ly, s_s, NEDO_PAD_W, NEDO_PAD_W, t_rs_in + base, t_cs + base, t_ss ? (t_ss + base) : nullptr, cap_mode);
    t_rd_out[idx] = make_float4(od.x, od.y, od.z, 0.0f);
    t_rs_out[idx] = make_float4(os.x, os.y, os.z, 0.0f);
    if (do_dir && t_rr_in && t_cr && t_rr_out) {
        float3 or_ = nedo_flux_update_pixel(lx, ly, 1, NEDO_PAD_W, NEDO_PAD_W, t_rr_in + base, t_cr + base, t_sr ? (t_sr + base) : nullptr, cap_mode);
        t_rr_out[idx] = make_float4(or_.x, or_.y, or_.z, 0.0f);
    }
}

// Compute unbiased cross-frame linear-L2 risk gradients (denominator strictly stop-gradiented!)
extern "C" __global__ void nedo_train_loss_grad_kernel(
    const float4* __restrict__ t_rd_final,
    const float4* __restrict__ t_rs_final,
    const float4* __restrict__ t_rr_final,
    const float4* __restrict__ t_rd0,
    const float4* __restrict__ t_rs0,
    const float4* __restrict__ t_rr0,
    const float4* __restrict__ tgt_d_sum,
    const float4* __restrict__ tgt_s_sum,
    const float4* __restrict__ tgt_r_sum,
    const float*  __restrict__ cg_d_sum,
    const float*  __restrict__ cg_s_sum,
    float4* __restrict__ g_rd_out,
    float4* __restrict__ g_rs_out,
    float4* __restrict__ g_rr_out,
    float* __restrict__ loss_acc, // [2]: (total_loss, valid_count)
    int n_tiles, float eps
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tiles * NEDO_INT_AREA) return;
    int t = i / NEDO_INT_AREA;
    int rem = i - t * NEDO_INT_AREA;
    int iy = rem / NEDO_TILE_W;
    int ix = rem - iy * NEDO_TILE_W;
    int pidx = t * NEDO_PAD_AREA + (iy + NEDO_TILE_HALO) * NEDO_PAD_W + (ix + NEDO_TILE_HALO);
    float inv_n = 1.0f / (float)(n_tiles * NEDO_INT_AREA);
    float my_loss = 0.0f, my_cnt = 0.0f;

    float4 td = __ldg(&tgt_d_sum[i]);
    if (td.w > 0.0f) {
        float ic = 1.0f / td.w;
        float tx = td.x * ic, ty = td.y * ic, tz = td.z * ic;
        float4 pr = __ldg(&t_rd_final[pidx]);
        float4 r0 = __ldg(&t_rd0[pidx]);
        float cg = __ldg(&cg_d_sum[i]) * ic;
        float den = fmaxf(cg + fabsf(nedo_luma3(r0.x, r0.y, r0.z)) + eps, eps);
        float w = 2.0f * inv_n / (den * den);
        float ex = pr.x - tx, ey = pr.y - ty, ez = pr.z - tz;
        g_rd_out[pidx] = make_float4(w * ex, w * ey, w * ez, 0.0f);
        my_loss += (ex * ex + ey * ey + ez * ez) / (den * den);
        my_cnt += 1.0f;
    } else {
        g_rd_out[pidx] = make_float4(0, 0, 0, 0);
    }

    float4 ts = __ldg(&tgt_s_sum[i]);
    if (ts.w > 0.0f) {
        float ic = 1.0f / ts.w;
        float tx = ts.x * ic, ty = ts.y * ic, tz = ts.z * ic;
        float4 pr = __ldg(&t_rs_final[pidx]);
        float4 r0 = __ldg(&t_rs0[pidx]);
        float cg = __ldg(&cg_s_sum[i]) * ic;
        float den = fmaxf(cg + fabsf(nedo_luma3(r0.x, r0.y, r0.z)) + eps, eps);
        float w = 2.0f * inv_n / (den * den);
        float ex = pr.x - tx, ey = pr.y - ty, ez = pr.z - tz;
        g_rs_out[pidx] = make_float4(w * ex, w * ey, w * ez, 0.0f);
        my_loss += (ex * ex + ey * ey + ez * ez) / (den * den);
    } else {
        g_rs_out[pidx] = make_float4(0, 0, 0, 0);
    }

    float4 tr = __ldg(&tgt_r_sum[i]);
    if (tr.w > 0.0f) {
        float ic = 1.0f / tr.w;
        float tx = tr.x * ic, ty = tr.y * ic, tz = tr.z * ic;
        float4 pr = __ldg(&t_rr_final[pidx]);
        float4 r0 = __ldg(&t_rr0[pidx]);
        float den = fmaxf(fabsf(nedo_luma3(r0.x, r0.y, r0.z)) + eps, eps);
        float w = 2.0f * inv_n / (den * den);
        float ex = pr.x - tx, ey = pr.y - ty, ez = pr.z - tz;
        g_rr_out[pidx] = make_float4(w * ex, w * ey, w * ez, 0.0f);
        my_loss += (ex * ex + ey * ey + ez * ez) / (den * den);
    } else {
        g_rr_out[pidx] = make_float4(0, 0, 0, 0);
    }

    if (loss_acc && (my_loss > 0.0f || my_cnt > 0.0f)) {
        atomicAdd(&loss_acc[0], my_loss * inv_n);
        atomicAdd(&loss_acc[1], my_cnt);
    }
}

// Self-adjoint flux backward: g_R^(k) and exact dL/dc_pq^(k) = (g_R_p - g_R_q) . (R_q - R_p)
__device__ __forceinline__ void nedo_bwd_flux_lobe(
    int lx, int ly, int s, int base,
    const float4* __restrict__ r_in,
    const float4* __restrict__ g_r_out,
    const float4* __restrict__ c_raw,
    const float*  __restrict__ s_sum,
    float4* __restrict__ g_r_in_out,
    float4* __restrict__ g_c_out,
    int cap_mode
) {
    int idx = base + ly * NEDO_PAD_W + lx;
    float4 grp = __ldg(&g_r_out[idx]);
    float4 rp = __ldg(&r_in[idx]);
    float4 cf = __ldg(&c_raw[idx]);
    float sp = (cap_mode == 1 && s_sum) ? __ldg(&s_sum[idx]) : 0.0f;

    float3 gacc = make_float3(grp.x, grp.y, grp.z);
    float gc[4] = {0, 0, 0, 0};

    for (int e = 0; e < 4; ++e) {
        float cr = nedo_get_c_slot(cf, e);
        if (cr <= 0.0f) continue;
        int dx, dy; float kd;
        nedo_edge_offsets(e, s, &dx, &dy, &kd);
        int nlx = lx + dx, nly = ly + dy;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float cpq = cr;
        if (cap_mode == 1 && s_sum) {
            float sq = __ldg(&s_sum[qidx]);
            cpq = cr / fmaxf(1.0f, fmaxf(sp, sq));
        }
        float4 grq = __ldg(&g_r_out[qidx]);
        float4 rq = __ldg(&r_in[qidx]);
        gacc.x += cpq * (grq.x - grp.x);
        gacc.y += cpq * (grq.y - grp.y);
        gacc.z += cpq * (grq.z - grp.z);
        gc[e] = (grp.x - grq.x) * (rq.x - rp.x) + (grp.y - grq.y) * (rq.y - rp.y) + (grp.z - grq.z) * (rq.z - rp.z);
    }
    for (int e = 0; e < 4; ++e) {
        int bx, by;
        nedo_bwd_edge_offsets(e, s, &bx, &by);
        int nlx = lx + bx, nly = ly + by;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float cr = nedo_get_c_slot(__ldg(&c_raw[qidx]), e);
        if (cr <= 0.0f) continue;
        float cpq = cr;
        if (cap_mode == 1 && s_sum) {
            float sq = __ldg(&s_sum[qidx]);
            cpq = cr / fmaxf(1.0f, fmaxf(sp, sq));
        }
        float4 grq = __ldg(&g_r_out[qidx]);
        gacc.x += cpq * (grq.x - grp.x);
        gacc.y += cpq * (grq.y - grp.y);
        gacc.z += cpq * (grq.z - grp.z);
    }
    if (g_r_in_out) {
        atomicAdd(&g_r_in_out[idx].x, gacc.x);
        atomicAdd(&g_r_in_out[idx].y, gacc.y);
        atomicAdd(&g_r_in_out[idx].z, gacc.z);
    }
    g_c_out[idx] = make_float4(gc[0], gc[1], gc[2], gc[3]);
}

extern "C" __global__ void nedo_train_bwd_flux_kernel(
    const float4* __restrict__ t_rd_in,
    const float4* __restrict__ t_rs_in,
    const float4* __restrict__ t_rr_in,
    const float4* __restrict__ g_rd_out,
    const float4* __restrict__ g_rs_out,
    const float4* __restrict__ g_rr_out,
    const float4* __restrict__ t_cd_raw,
    const float4* __restrict__ t_cs_raw,
    const float4* __restrict__ t_cr_raw,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    float4* __restrict__ g_rd_in, // accumulated (must be zeroed before pass k!)
    float4* __restrict__ g_rs_in,
    float4* __restrict__ g_rr_in,
    float4* __restrict__ g_cd,
    float4* __restrict__ g_cs,
    float4* __restrict__ g_cr,
    int n_tiles, int s_d, int s_s, int do_dir, int cap_mode
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    nedo_bwd_flux_lobe(lx, ly, s_d, base, t_rd_in, g_rd_out, t_cd_raw, t_sd, g_rd_in, g_cd, cap_mode);
    nedo_bwd_flux_lobe(lx, ly, s_s, base, t_rs_in, g_rs_out, t_cs_raw, t_ss, g_rs_in, g_cs, cap_mode);
    if (do_dir && t_rr_in && g_rr_out && t_cr_raw && g_cr) {
        nedo_bwd_flux_lobe(lx, ly, 1, base, t_rr_in, g_rr_out, t_cr_raw, t_sr, g_rr_in, g_cr, cap_mode);
    }
}

// Cap-symnorm step 1: accumulate dL/dS_p into g_sd, g_ss, g_sr (when cap_mode == 1)
extern "C" __global__ void nedo_train_bwd_symnorm_s_kernel(
    const float4* __restrict__ g_cd,
    const float4* __restrict__ g_cs,
    const float4* __restrict__ g_cr,
    const float4* __restrict__ t_cd_raw,
    const float4* __restrict__ t_cs_raw,
    const float4* __restrict__ t_cr_raw,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    float* __restrict__ g_sd, // zeroed before launch
    float* __restrict__ g_ss,
    float* __restrict__ g_sr,
    int n_tiles, int s_d, int s_s, int do_dir
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;

    auto accum_lobe = [&](int s, const float4* gc, const float4* cr, const float* ss, float* gs) {
        float4 cf = __ldg(&cr[idx]);
        float4 gf = __ldg(&gc[idx]);
        float sp = __ldg(&ss[idx]);
        for (int e = 0; e < 4; ++e) {
            float c_raw = nedo_get_c_slot(cf, e);
            if (c_raw <= 0.0f) continue;
            int dx, dy; float kd;
            nedo_edge_offsets(e, s, &dx, &dy, &kd);
            int nlx = lx + dx, nly = ly + dy;
            if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
            int qidx = base + nly * NEDO_PAD_W + nlx;
            float sq = __ldg(&ss[qidx]);
            float mpq = fmaxf(1.0f, fmaxf(sp, sq));
            if (mpq <= 1.0f) continue;
            float g_c = nedo_get_c_slot(gf, e);
            float dgs = -g_c * c_raw / (mpq * mpq);
            if (sp >= sq) atomicAdd(&gs[idx], dgs);
            else atomicAdd(&gs[qidx], dgs);
        }
    };
    accum_lobe(s_d, g_cd, t_cd_raw, t_sd, g_sd);
    accum_lobe(s_s, g_cs, t_cs_raw, t_ss, g_ss);
    if (do_dir && g_cr && t_cr_raw && t_sr && g_sr) {
        accum_lobe(1, g_cr, t_cr_raw, t_sr, g_sr);
    }
}

// Backprop through c_raw + sigmoid + clamp + edge head (We, be) + node embeddings g_h!
extern "C" __global__ void nedo_train_bwd_edges_kernel(
    const float*  __restrict__ params,
    const int*    __restrict__ tile_xy,
    const uint4*  __restrict__ t_gb,
    const float4* __restrict__ t_meta,
    const half2*  __restrict__ t_var,
    const float*  __restrict__ t_h,
    const float4* __restrict__ t_cd_raw,
    const float4* __restrict__ t_cs_raw,
    const float4* __restrict__ t_cr_raw,
    const float4* __restrict__ t_dz_d,
    const float4* __restrict__ t_dz_s,
    const float4* __restrict__ t_dz_r,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    const float4* __restrict__ g_cd,
    const float4* __restrict__ g_cs,
    const float4* __restrict__ g_cr,
    const float*  __restrict__ g_sd,
    const float*  __restrict__ g_ss,
    const float*  __restrict__ g_sr,
    float* __restrict__ g_h,        // [n_tiles * PAD_AREA * hd] (accumulated!)
    float* __restrict__ g_params,   // [NEDO_MAX_PARAMS]
    int n_tiles, int pass_k, int s_d, int s_s, int node_mode, int cap_mode,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ float s_ge[NEDO_OUT_DIM * (2 * NEDO_MAX_HD + NEDO_E_DIM) + NEDO_OUT_DIM]; // max 123 floats
    NedoLayout L = nedo_get_layout(node_mode);
    int n_ge = NEDO_OUT_DIM * L.edge_in + NEDO_OUT_DIM;
    for (int i = threadIdx.x; i < n_ge; i += blockDim.x) s_ge[i] = 0.0f;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_tiles * NEDO_PAD_AREA) {
        uint4 gbp = __ldg(&t_gb[idx]);
        if (__uint_as_float(gbp.x) >= 0.0f) {
            int t = idx / NEDO_PAD_AREA;
            int rem = idx - t * NEDO_PAD_AREA;
            int ly = rem / NEDO_PAD_W;
            int lx = rem - ly * NEDO_PAD_W;
            int base = t * NEDO_PAD_AREA;
            int tx0 = __ldg(&tile_xy[t * 2 + 0]) - NEDO_TILE_HALO;
            int ty0 = __ldg(&tile_xy[t * 2 + 1]) - NEDO_TILE_HALO;
            int gx = tx0 + lx, gy = ty0 + ly;
            float4 metap = __ldg(&t_meta[idx]);
            float2 varp = __half22float2(__ldg(&t_var[idx]));
            const float* hp = t_h + (size_t)idx * L.hd;
            float gamma = (cap_mode == 1) ? 0.5f : 0.125f;

            auto bwd_lobe = [&](int lobe, int s, const float4* c_raw_b, const float4* dz_b, const float* s_b, const float4* gc_b, const float* gs_b) {
                float4 cf = __ldg(&c_raw_b[idx]);
                float4 dzf = __ldg(&dz_b[idx]);
                float4 gcf = __ldg(&gc_b[idx]);
                float sp = (cap_mode == 1 && s_b) ? __ldg(&s_b[idx]) : 0.0f;
                float gsp = (cap_mode == 1 && gs_b) ? __ldg(&gs_b[idx]) : 0.0f;
                const float* we = params + L.off_we + lobe * L.edge_in;
                float* s_we = s_ge + lobe * L.edge_in;
                float* s_be = s_ge + NEDO_OUT_DIM * L.edge_in + lobe;

                for (int e = 0; e < 4; ++e) {
                    float c_raw = nedo_get_c_slot(cf, e);
                    if (c_raw <= 0.0f) continue;
                    int dx, dy; float kd;
                    nedo_edge_offsets(e, s, &dx, &dy, &kd);
                    int nlx = lx + dx, nly = ly + dy;
                    if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
                    int qidx = base + nly * NEDO_PAD_W + nlx;
                    float g_cr = nedo_get_c_slot(gcf, e);
                    if (cap_mode == 1 && s_b && gs_b) {
                        float sq = __ldg(&s_b[qidx]);
                        float mpq = fmaxf(1.0f, fmaxf(sp, sq));
                        g_cr = g_cr / mpq + gsp + __ldg(&gs_b[qidx]);
                    }
                    float raw_dz = nedo_get_c_slot(dzf, e);
                    if (raw_dz <= -6.0f || raw_dz >= 6.0f) continue;
                    float g_dz = g_cr * c_raw * (1.0f - c_raw / gamma);
                    if (fabsf(g_dz) < 1e-18f) continue;

                    float epq[NEDO_E_DIM], z_ana; int val;
                    nedo_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), pass_k, lobe, s, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
                    if (!val) continue;
                    const float* hq = t_h + (size_t)qidx * L.hd;
                    atomicAdd(s_be, g_dz);
                    for (int i = 0; i < L.hd; ++i) {
                        float diff = hp[i] - hq[i];
                        float ad = fabsf(diff);
                        float av = 0.5f * (hp[i] + hq[i]);
                        atomicAdd(&s_we[i], g_dz * ad);
                        atomicAdd(&s_we[L.hd + i], g_dz * av);
                        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                        float gd_h = g_dz * (we[i] * sgn + we[L.hd + i] * 0.5f);
                        float gq_h = g_dz * (-we[i] * sgn + we[L.hd + i] * 0.5f);
                        atomicAdd(&g_h[(size_t)idx * L.hd + i], gd_h);
                        atomicAdd(&g_h[(size_t)qidx * L.hd + i], gq_h);
                    }
                    for (int i = 0; i < NEDO_E_DIM; ++i) {
                        atomicAdd(&s_we[2 * L.hd + i], g_dz * epq[i]);
                    }
                }
            };
            bwd_lobe(0, s_d, t_cd_raw, t_dz_d, t_sd, g_cd, g_sd);
            bwd_lobe(1, s_s, t_cs_raw, t_dz_s, t_ss, g_cs, g_ss);
            if (pass_k == 0 && t_cr_raw && t_dz_r && g_cr) {
                bwd_lobe(2, 1, t_cr_raw, t_dz_r, t_sr, g_cr, g_sr);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_ge; i += blockDim.x) {
        if (s_ge[i] != 0.0f) atomicAdd(&g_params[L.off_we + i], s_ge[i]);
    }
}

// Exact adjoint through r_bar 3x3 geometry-weighted luma summary when use_rbar && pass_k >= 1
extern "C" __global__ void nedo_train_bwd_rbar_to_r_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ t_gb,
    const float*  __restrict__ t_x,
    const float*  __restrict__ t_z0,
    const float*  __restrict__ t_a0,
    const float*  __restrict__ t_z1,
    const float*  __restrict__ t_a1,
    const float*  __restrict__ t_gh,
    const float4* __restrict__ t_rd_k,
    const float4* __restrict__ t_rs_k,
    float4* __restrict__ g_rd_k,
    float4* __restrict__ g_rs_k,
    int n_tiles, int node_mode
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    uint4 gbc = __ldg(&t_gb[idx]);
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) return;
    NedoLayout L = nedo_get_layout(node_mode);
    const float* gh = t_gh + (size_t)idx * L.hd;
    const float* z0 = t_z0 + (size_t)idx * L.h0;
    const float* z1 = t_z1 + (size_t)idx * L.h1;
    float ga1[NEDO_MAX_H1];
    for (int j = 0; j < L.h1; ++j) ga1[j] = 0.0f;
    for (int i = 0; i < L.hd; ++i) {
        float g = gh[i];
        const float* wi = params + L.off_w2 + i * L.h1;
        for (int j = 0; j < L.h1; ++j) ga1[j] += wi[j] * g;
    }
    float ga0[NEDO_MAX_H0];
    for (int j = 0; j < L.h0; ++j) ga0[j] = 0.0f;
    for (int i = 0; i < L.h1; ++i) {
        float gz = ga1[i] * nedo_dsilu(z1[i]);
        const float* wi = params + L.off_w1 + i * L.h0;
        for (int j = 0; j < L.h0; ++j) ga0[j] += wi[j] * gz;
    }
    float gx14 = 0.0f, gx15 = 0.0f;
    for (int i = 0; i < L.h0; ++i) {
        float gz = ga0[i] * nedo_dsilu(z0[i]);
        const float* wi = params + L.off_w0 + i * NEDO_X_DIM;
        gx14 += wi[14] * gz;
        gx15 += wi[15] * gz;
    }
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    float rb_d = nedo_compute_rbar_luma_3x3(lx, ly, NEDO_PAD_W, NEDO_PAD_W, t_gb + base, t_rd_k + base);
    float rb_s = nedo_compute_rbar_luma_3x3(lx, ly, NEDO_PAD_W, NEDO_PAD_W, t_gb + base, t_rs_k + base);
    float grb_d = gx14 * 0.25f * nedo_dasinhf(rb_d);
    float grb_s = gx15 * 0.25f * nedo_dasinhf(rb_s);
    if (fabsf(grb_d) < 1e-18f && fabsf(grb_s) < 1e-18f) return;

    float3 nc = nedo_unpack_oct16(gbc.y);
    float tol = fmaxf(0.08f * tc, 0.03f);
    float ws = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int py = ly + dy; if (py < 0 || py >= NEDO_PAD_W) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int px = lx + dx; if (px < 0 || px >= NEDO_PAD_W) continue;
            uint4 gbq = __ldg(&t_gb[base + py * NEDO_PAD_W + px]);
            float tq = __uint_as_float(gbq.x); if (tq < 0.0f) continue;
            float3 nq = nedo_unpack_oct16(gbq.y);
            if (nc.x * nq.x + nc.y * nq.y + nc.z * nq.z < 0.72f || fabsf(tq - tc) > tol) continue;
            ws += (dx == 0 && dy == 0) ? 2.0f : 1.0f;
        }
    }
    if (ws <= 0.0f) return;
    float inv_w = 1.0f / ws;
    for (int dy = -1; dy <= 1; ++dy) {
        int py = ly + dy; if (py < 0 || py >= NEDO_PAD_W) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            int px = lx + dx; if (px < 0 || px >= NEDO_PAD_W) continue;
            int qidx = base + py * NEDO_PAD_W + px;
            uint4 gbq = __ldg(&t_gb[qidx]);
            float tq = __uint_as_float(gbq.x); if (tq < 0.0f) continue;
            float3 nq = nedo_unpack_oct16(gbq.y);
            if (nc.x * nq.x + nc.y * nq.y + nc.z * nq.z < 0.72f || fabsf(tq - tc) > tol) continue;
            float sc = ((dx == 0 && dy == 0) ? 2.0f : 1.0f) * inv_w;
            float dd = sc * grb_d, ds = sc * grb_s;
            atomicAdd(&g_rd_k[qidx].x, dd * 0.2126f);
            atomicAdd(&g_rd_k[qidx].y, dd * 0.7152f);
            atomicAdd(&g_rd_k[qidx].z, dd * 0.0722f);
            atomicAdd(&g_rs_k[qidx].x, ds * 0.2126f);
            atomicAdd(&g_rs_k[qidx].y, ds * 0.7152f);
            atomicAdd(&g_rs_k[qidx].z, ds * 0.0722f);
        }
    }
}

// Tile-local node MLP backward with shared-memory gradient reduction (2128 floats = 8.5 KB SMEM)
extern "C" __global__ void nedo_train_bwd_node_kernel(
    const float* __restrict__ params,
    const uint4* __restrict__ t_gb,
    const float* __restrict__ t_x,
    const float* __restrict__ t_z0,
    const float* __restrict__ t_a0,
    const float* __restrict__ t_z1,
    const float* __restrict__ t_a1,
    const float* __restrict__ t_gh,
    float* __restrict__ g_params,
    int n_tiles, int node_mode
) {
    __shared__ float s_gn[2128];
    NedoLayout L = nedo_get_layout(node_mode);
    int n_node = L.off_we;
    for (int i = threadIdx.x; i < n_node; i += blockDim.x) s_gn[i] = 0.0f;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_tiles * NEDO_PAD_AREA && __uint_as_float(__ldg(&t_gb[idx].x)) >= 0.0f) {
        const float* x = t_x + (size_t)idx * NEDO_X_DIM;
        const float* z0 = t_z0 + (size_t)idx * L.h0;
        const float* a0 = t_a0 + (size_t)idx * L.h0;
        const float* z1 = t_z1 + (size_t)idx * L.h1;
        const float* a1 = t_a1 + (size_t)idx * L.h1;
        const float* gh = t_gh + (size_t)idx * L.hd;

        float ga1[NEDO_MAX_H1];
        for (int j = 0; j < L.h1; ++j) ga1[j] = 0.0f;
        for (int i = 0; i < L.hd; ++i) {
            float g = gh[i];
            if (g == 0.0f) continue;
            atomicAdd(&s_gn[L.off_b2 + i], g);
            const float* wi = params + L.off_w2 + i * L.h1;
            float* gwi = s_gn + L.off_w2 + i * L.h1;
            for (int j = 0; j < L.h1; ++j) {
                atomicAdd(&gwi[j], g * a1[j]);
                ga1[j] += wi[j] * g;
            }
        }
        float ga0[NEDO_MAX_H0];
        for (int j = 0; j < L.h0; ++j) ga0[j] = 0.0f;
        for (int i = 0; i < L.h1; ++i) {
            float gz = ga1[i] * nedo_dsilu(z1[i]);
            if (gz == 0.0f) continue;
            atomicAdd(&s_gn[L.off_b1 + i], gz);
            const float* wi = params + L.off_w1 + i * L.h0;
            float* gwi = s_gn + L.off_w1 + i * L.h0;
            for (int j = 0; j < L.h0; ++j) {
                atomicAdd(&gwi[j], gz * a0[j]);
                ga0[j] += wi[j] * gz;
            }
        }
        for (int i = 0; i < L.h0; ++i) {
            float gz = ga0[i] * nedo_dsilu(z0[i]);
            if (gz == 0.0f) continue;
            atomicAdd(&s_gn[L.off_b0 + i], gz);
            float* gwi = s_gn + L.off_w0 + i * NEDO_X_DIM;
            for (int j = 0; j < NEDO_X_DIM; ++j) {
                atomicAdd(&gwi[j], gz * x[j]);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_node; i += blockDim.x) {
        if (s_gn[i] != 0.0f) atomicAdd(&g_params[i], s_gn[i]);
    }
}

// Single-block Adam optimizer with global L2 grad-norm clipping + weight decay on We/be only
extern "C" __global__ void nedo_adam_step_kernel(
    float* __restrict__ params,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    const float* __restrict__ g_params,
    const float* __restrict__ loss_acc, // [1] = valid_count
    float lr, float wd_edge, float max_grad_norm, int step, int node_mode
) {
    __shared__ float s_sum[256];
    NedoLayout L = nedo_get_layout(node_mode);
    int n_p = L.total;
    float has_valid = (loss_acc == nullptr) ? 1.0f : __ldg(&loss_acc[1]);
    if (has_valid < 16.0f) return;

    float loc = 0.0f;
    for (int i = threadIdx.x; i < n_p; i += blockDim.x) {
        float g = __ldg(&g_params[i]);
        if (i >= L.off_we) g += wd_edge * __ldg(&params[i]);
        if (isfinite(g)) loc += g * g;
    }
    s_sum[threadIdx.x] = loc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) s_sum[threadIdx.x] += s_sum[threadIdx.x + off];
        __syncthreads();
    }
    float norm = sqrtf(fmaxf(s_sum[0], 1e-18f));
    float scale = (norm > max_grad_norm) ? (max_grad_norm / norm) : 1.0f;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-6f;
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);

    for (int i = threadIdx.x; i < n_p; i += blockDim.x) {
        float g = __ldg(&g_params[i]);
        float p = __ldg(&params[i]);
        if (i >= L.off_we) g += wd_edge * p;
        if (!isfinite(g)) continue;
        g *= scale;
        float m = b1 * m_buf[i] + (1.0f - b1) * g;
        float v = b2 * v_buf[i] + (1.0f - b2) * g * g;
        m_buf[i] = m;
        v_buf[i] = v;
        float mh = m / fmaxf(bc1, 1e-6f);
        float vh = v / fmaxf(bc2, 1e-6f);
        p -= lr * mh / (sqrtf(fmaxf(vh, 0.0f)) + eps);
        if (isfinite(p)) params[i] = fminf(fmaxf(p, -8.0f), 8.0f);
    }
}

// ====================================================================================================
// 4. sm_86 Fast Runtime Path: WMMA 16x16x16 Node Embed + Fused half4 Inline-Symmetric Flux Kernels
//    (Zero c_d/c_s/c_r DRAM buffers, compile-time unrolled registers, SMEM params, warp reductions!)
// ====================================================================================================

#include <mma.h>
using namespace nvcuda;

struct NedoHalf4 {
    half2 xy;
    half2 zw;
};

__device__ __forceinline__ NedoHalf4 nedo_f3_to_h4(float x, float y, float z) {
    NedoHalf4 o;
    o.xy = __floats2half2_rn(fminf(fmaxf(x, -60000.0f), 60000.0f), fminf(fmaxf(y, -60000.0f), 60000.0f));
    o.zw = __floats2half2_rn(fminf(fmaxf(z, -60000.0f), 60000.0f), 1.0f);
    return o;
}

__device__ __forceinline__ float3 nedo_h4_to_f3(NedoHalf4 v) {
    float2 a = __half22float2(v.xy);
    float2 b = __half22float2(v.zw);
    return make_float3(a.x, a.y, b.x);
}

__device__ __forceinline__ NedoHalf4 nedo_ldg_h4(const NedoHalf4* p) {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    NedoHalf4 o;
    o.xy = *reinterpret_cast<const half2*>(&u.x);
    o.zw = *reinterpret_cast<const half2*>(&u.y);
    return o;
}

// Keep transposed FP16 weight copy [C_in, C_out] in sync for WMMA node_mode in {0, 1} (16->32->32->16)
// Layout in w_f16: W0_t [16*32=512] @ 0, W1_t [32*32=1024] @ 512, W2_t [32*16=512] @ 1536 (total 2048 halfs)
extern "C" __global__ void nedo_sync_wmma_f16_kernel(
    const float* __restrict__ params,
    half* __restrict__ w_f16
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 512) {
        // W0 [32, 16] -> W0_t [16, 32]
        int r = i / 16, c = i - r * 16;
        w_f16[c * 32 + r] = __float2half(params[i]);
    } else if (i < 1536) {
        // W1 [32, 32] -> W1_t [32, 32]
        int j = i - 512;
        int r = j / 32, c = j - r * 32;
        w_f16[512 + c * 32 + r] = __float2half(params[544 + j]);
    } else if (i < 2048) {
        // W2 [16, 32] -> W2_t [32, 16]
        int j = i - 1536;
        int r = j / 32, c = j - r * 32;
        w_f16[1536 + c * 16 + r] = __float2half(params[1600 + j]);
    }
}

// WMMA 16x16x16 fused extract R0 + var_hist update + Node MLP (16->32->32->16) for 64 pixels/block (4 warps x 16 px)
extern "C" __global__ void nedo_wmma_prep_k0_kernel(
    const float*  __restrict__ params,
    const half*   __restrict__ w_f16,
    const float4* __restrict__ diff_hist,
    const float4* __restrict__ spec_hist,
    const float4* __restrict__ dir_hist,
    const float4* __restrict__ diff_cur,
    const float4* __restrict__ spec_cur,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ chat_d,
    const float4* __restrict__ chat_s,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    half2* __restrict__ var_hist_cur,
    NedoHalf4* __restrict__ r_d_out,
    NedoHalf4* __restrict__ r_s_out,
    NedoHalf4* __restrict__ r_r_out,
    half* __restrict__ h_out,
    int W, int H, int do_extract, int do_embed, int pass_k, int stride, int use_rbar,
    const NedoHalf4* __restrict__ r_d_in,
    const NedoHalf4* __restrict__ r_s_in
) {
    __shared__ half  s_w[2048];
    __shared__ float s_b[80]; // b0[32] + b1[32] + b2[16]
    __shared__ half  s_x[4][16 * 16];
    __shared__ half  s_a0[4][16 * 32];
    __shared__ half  s_a1[4][16 * 32];
    __shared__ float s_acc[4][16 * 16];

    int tid = threadIdx.x; // 128 threads = 4 warps
    int warp = tid >> 5;
    int lane = tid & 31;
    int total = W * H;
    int base_pix = (int)blockIdx.x * 64;

    if (do_embed) {
        for (int i = tid; i < 2048; i += 128) s_w[i] = __ldg(&w_f16[i]);
        if (tid < 32) s_b[tid] = __ldg(&params[512 + tid]);
        else if (tid < 64) s_b[tid] = __ldg(&params[1568 + (tid - 32)]);
        else if (tid < 80) s_b[tid] = __ldg(&params[2112 + (tid - 64)]);
        __syncthreads();
    }

    // 1. Extract R0 + update var_hist[cur] (1 pixel per thread? 128 threads, 64 pixels -> first 64 threads handle 64 px)
    if (tid < 64) {
        int pix = base_pix + tid;
        int w_id = tid >> 4;
        int row = tid & 15;
        if (pix < total) {
            uint4 gb = __ldg(&pack_gb[pix]);
            float tc = __uint_as_float(gb.x);
            if (do_extract) {
                if (tc < 0.0f) {
                    NedoHalf4 z = nedo_f3_to_h4(0.0f, 0.0f, 0.0f);
                    r_d_out[pix] = z; r_s_out[pix] = z; r_r_out[pix] = z;
                    var_hist_cur[pix] = __floats2half2_rn(0.0f, 0.0f);
                } else {
                    float4 dh = __ldg(&diff_hist[pix]);
                    float4 sh = __ldg(&spec_hist[pix]);
                    float4 rh = __ldg(&dir_hist[pix]);
                    float4 cd = __ldg(&chat_d[pix]);
                    float4 cs = __ldg(&chat_s[pix]);
                    r_d_out[pix] = nedo_f3_to_h4(dh.x - cd.x, dh.y - cd.y, dh.z - cd.z);
                    r_s_out[pix] = nedo_f3_to_h4(sh.x - cs.x, sh.y - cs.y, sh.z - cs.z);
                    r_r_out[pix] = nedo_f3_to_h4(rh.x, rh.y, rh.z);
                    float4 dc = __ldg(&diff_cur[pix]);
                    float4 sc = __ldg(&spec_cur[pix]);
                    float4 dpw = __ldg(&diff_prev_w[pix]);
                    float4 spw = __ldg(&spec_prev_w[pix]);
                    float2 vp = __half22float2(__ldg(&var_hist_prev[pix]));
                    float ddl = nedo_luma3(dc.x - dpw.x, dc.y - dpw.y, dc.z - dpw.z);
                    float dsl = nedo_luma3(sc.x - spw.x, sc.y - spw.y, sc.z - spw.z);
                    float vd_n = fminf(ddl * ddl, 100.0f);
                    float vs_n = fminf(dsl * dsl, 100.0f);
                    float vd_o = (dpw.w < 0.05f) ? vd_n : (0.85f * fmaxf(vp.x, 0.0f) + 0.15f * vd_n);
                    float vs_o = (spw.w < 0.05f) ? vs_n : (0.85f * fmaxf(vp.y, 0.0f) + 0.15f * vs_n);
                    var_hist_cur[pix] = __floats2half2_rn(fminf(vd_o, 100.0f), fminf(vs_o, 100.0f));
                }
            }
            if (do_embed) {
                half* dst = &s_x[w_id][row * 16];
                if (tc < 0.0f) {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) dst[k] = __float2half(0.0f);
                } else {
                    float4 meta = __ldg(&meta_prev_w[pix]);
                    float2 varp = __half22float2(__ldg(&var_hist_prev[pix]));
                    float rb_d = 0.0f, rb_s = 0.0f;
                    if (use_rbar && pass_k >= 1 && r_d_in && r_s_in) {
                        int x = pix % W, y = pix / W;
                        float3 nc = nedo_unpack_oct16(gb.y);
                        float tol = fmaxf(0.08f * tc, 0.03f);
                        float ad = 0.0f, as_ = 0.0f, ws = 0.0f;
                        #pragma unroll
                        for (int dy = -1; dy <= 1; ++dy) {
                            int py = y + dy; if (py < 0 || py >= H) continue;
                            #pragma unroll
                            for (int dx = -1; dx <= 1; ++dx) {
                                int px = x + dx; if (px < 0 || px >= W) continue;
                                int qp = py * W + px;
                                uint4 gbq = __ldg(&pack_gb[qp]);
                                float tq = __uint_as_float(gbq.x); if (tq < 0.0f) continue;
                                float3 nq = nedo_unpack_oct16(gbq.y);
                                if (nc.x * nq.x + nc.y * nq.y + nc.z * nq.z < 0.72f || fabsf(tq - tc) > tol) continue;
                                float ww = (dx == 0 && dy == 0) ? 2.0f : 1.0f;
                                float3 rd = nedo_h4_to_f3(nedo_ldg_h4(&r_d_in[qp]));
                                float3 rs = nedo_h4_to_f3(nedo_ldg_h4(&r_s_in[qp]));
                                ad += ww * nedo_luma3(rd.x, rd.y, rd.z);
                                as_ += ww * nedo_luma3(rs.x, rs.y, rs.z);
                                ws += ww;
                            }
                        }
                        if (ws > 0.0f) { rb_d = ad / ws; rb_s = as_ / ws; }
                    }
                    float x_loc[16];
                    nedo_build_node_x(gb, meta, varp, pass_k, stride, rb_d, rb_s, use_rbar, x_loc);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) dst[k] = __float2half(x_loc[k]);
                }
            }
        } else if (do_embed) {
            half* dst = &s_x[w_id][row * 16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) dst[k] = __float2half(0.0f);
        }
    }
    if (!do_embed) return;
    __syncthreads();

    // 2. WMMA Layer 0: [16, 16] x [16, 32] -> SiLU -> s_a0[warp][16, 32]
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
        wmma::load_matrix_sync(fa, &s_x[warp][0], 16);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            wmma::load_matrix_sync(fb, &s_w[n * 16], 32);
            wmma::mma_sync(fc, fa, fb, fc);
            wmma::store_matrix_sync(&s_acc[warp][0], fc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                float v = s_acc[warp][i] + s_b[n * 16 + c];
                s_a0[warp][r * 32 + n * 16 + c] = __float2half(nedo_silu(v));
            }
            __syncwarp();
        }
    }

    // 3. WMMA Layer 1: [16, 32] x [32, 32] -> SiLU -> s_a1[warp][16, 32]
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
        wmma::load_matrix_sync(fa0, &s_a0[warp][0], 32);
        wmma::load_matrix_sync(fa1, &s_a0[warp][16], 32);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
            wmma::fill_fragment(fc, 0.0f);
            wmma::load_matrix_sync(fb0, &s_w[512 + n * 16], 32);
            wmma::load_matrix_sync(fb1, &s_w[512 + 16 * 32 + n * 16], 32);
            wmma::mma_sync(fc, fa0, fb0, fc);
            wmma::mma_sync(fc, fa1, fb1, fc);
            wmma::store_matrix_sync(&s_acc[warp][0], fc, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int i = lane; i < 256; i += 32) {
                int r = i >> 4, c = i & 15;
                float v = s_acc[warp][i] + s_b[32 + n * 16 + c];
                s_a1[warp][r * 32 + n * 16 + c] = __float2half(nedo_silu(v));
            }
            __syncwarp();
        }
    }

    // 4. WMMA Layer 2: [16, 32] x [32, 16] -> store vectorized uint4 (8 halfs x 2 = 16 halfs/px)
    {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb0, fb1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
        wmma::fill_fragment(fc, 0.0f);
        wmma::load_matrix_sync(fa0, &s_a1[warp][0], 32);
        wmma::load_matrix_sync(fa1, &s_a1[warp][16], 32);
        wmma::load_matrix_sync(fb0, &s_w[1536], 16);
        wmma::load_matrix_sync(fb1, &s_w[1536 + 16 * 16], 16);
        wmma::mma_sync(fc, fa0, fb0, fc);
        wmma::mma_sync(fc, fa1, fb1, fc);
        wmma::store_matrix_sync(&s_acc[warp][0], fc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int i = lane; i < 256; i += 32) {
            int r = i >> 4, c = i & 15;
            int pix = base_pix + warp * 16 + r;
            if (pix < total) {
                h_out[(size_t)pix * 16 + c] = __float2half(s_acc[warp][i] + s_b[64 + c]);
            }
        }
    }
}

// Fast template-unrolled register-resident node embed for node_mode=2 (16->24->24->8, 1283 params)
extern "C" __global__ void nedo_fast_h8_embed_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    half* __restrict__ h_out,
    int W, int H
) {
    __shared__ float s_p[1208];
    for (int i = threadIdx.x; i < 1208; i += blockDim.x) s_p[i] = __ldg(&params[i]);
    __syncthreads();
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gb = __ldg(&pack_gb[pix]);
    half* dst = h_out + (size_t)pix * 8;
    if (__uint_as_float(gb.x) < 0.0f) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = __float2half(0.0f);
        return;
    }
    float4 meta = __ldg(&meta_prev_w[pix]);
    float2 varp = __half22float2(__ldg(&var_hist_prev[pix]));
    float x[16];
    nedo_build_node_x(gb, meta, varp, 0, 1, 0.0f, 0.0f, 0, x);
    float a0[24], a1[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        float s = s_p[384 + i];
        #pragma unroll
        for (int j = 0; j < 16; ++j) s += s_p[i * 16 + j] * x[j];
        a0[i] = nedo_silu(s);
    }
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        float s = s_p[984 + i];
        #pragma unroll
        for (int j = 0; j < 24; ++j) s += s_p[408 + i * 24 + j] * a0[j];
        a1[i] = nedo_silu(s);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float s = s_p[1200 + i];
        #pragma unroll
        for (int j = 0; j < 24; ++j) s += s_p[1008 + i * 24 + j] * a1[j];
        dst[i] = __float2half(s);
    }
}

__device__ __forceinline__ float nedo_pow16(float x) {
    float x2 = x * x; float x4 = x2 * x2; float x8 = x4 * x4; return x8 * x8;
}
__device__ __forceinline__ float nedo_pow64(float x) {
    float x16 = nedo_pow16(x); float x32 = x16 * x16; return x32 * x32;
}
__device__ __forceinline__ float nedo_pow128(float x) {
    float x64 = nedo_pow64(x); return x64 * x64;
}
// Algebraic identity: sigmoid(logit(u) + dz) === u / (u + (1 - u) * exp(-dz)) (zero logf!)
__device__ __forceinline__ float nedo_sig_logit_add(float w0, float dz) {
    float u = fminf(fmaxf(w0, 0.02f), 0.96f);
    float em = __expf(-fminf(fmaxf(dz, -6.0f), 6.0f));
    return u / (u + (1.0f - u) * em);
}

// Fast shared geometry computation per neighbor pair (p, q) — hoisted outside all 3 lobes!
template<int HD, int FROZEN>
__device__ __forceinline__ void nedo_inline_eval_pair_3lobes(
    int xp, int yp, float tp, float3 np, float rp, float htp, unsigned int midp, float3 ptp, float2 mp, float2 vp, const half* __restrict__ hp,
    int xq, int yq, uint4 gbq, float2 mq, float2 vq, const half* __restrict__ hq,
    int pass_k, int stride, float kd, float gamma,
    const float* __restrict__ s_we, const float* __restrict__ s_be,
    int W, int H, float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy,
    int do_d, int do_s, int do_r,
    float* c_d_out, float* c_s_out, float* c_r_out
) {
    *c_d_out = 0.0f; *c_s_out = 0.0f; *c_r_out = 0.0f;
    float tq = __uint_as_float(gbq.x);
    if (tq < 0.0f) return;
    float3 nq = nedo_unpack_oct16(gbq.y);
    float nd = fmaxf(fminf(np.x * nq.x + np.y * nq.y + np.z * nq.z, 1.0f), 0.0f);
    float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
    float rq = rhq.x, htq = rhq.y;
    bool same_m = (midp == gbq.w);
    float3 ptq = nedo_reconstruct_rel_pos(xq, yq, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float vx = ptq.x - ptp.x, vy = ptq.y - ptp.y, vz = ptq.z - ptp.z;
    float dp_sym = fmaxf(fabsf(vx * np.x + vy * np.y + vz * np.z), fabsf(vx * nq.x + vy * nq.y + vz * nq.z));
    float t_sym = fmaxf(0.5f * (tp + tq), 0.0f);
    float r_mean = 0.5f * (rp + rq);
    float dr = fabsf(rp - rq);

    float pd_mul = (pass_k == 0) ? 1.25f : ((pass_k == 1) ? 1.75f : 2.75f);
    float sigma_pd = fmaxf(0.045f * t_sym, 0.018f) * pd_mul;
    float sigma_ps = fmaxf(0.030f * t_sym, 0.012f);
    float sigma_pr = fmaxf(0.022f * t_sym, 0.009f);

    bool vd = do_d && (nd >= 0.72f) && (dp_sym <= sigma_pd * 4.0f);
    bool vs = false;
    bool is_mir = false, bumpy = true;
    if (do_s && same_m) {
        bool act = (pass_k == 0) || (pass_k == 1 && rp >= 0.12f && rq >= 0.12f) || (pass_k == 2 && rp >= 0.22f && rq >= 0.22f);
        if (act) {
            is_mir = (pass_k == 0) && (r_mean < 0.055f);
            bumpy = (pass_k == 2) ? true : (!is_mir && r_mean >= 0.14f);
            float nd_min = is_mir ? 0.96f : (bumpy ? 0.68f : 0.88f);
            float dr_tol = is_mir ? 0.02f : (bumpy ? (0.05f + 0.12f * r_mean) : 0.04f);
            float dp_tol = is_mir ? (sigma_ps * 2.0f) : (bumpy ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));
            bool ok_ht = true;
            if (is_mir && (htp > 0.02f || htq > 0.02f)) {
                ok_ht = (htp > 0.02f && htq > 0.02f && fabsf(htp - htq) <= fmaxf(0.18f * fmaxf(htp, htq), 0.20f));
            }
            vs = (nd >= nd_min && dp_sym <= dp_tol && dr <= dr_tol && ok_ht);
        }
    }
    bool vr = do_r && (pass_k == 0 && same_m && nd >= 0.85f && dp_sym <= sigma_pr * 3.5f);
    if (!vd && !vs && !vr) return;

    float h_part[3] = {0.0f, 0.0f, 0.0f};
    if (!FROZEN) {
        const int ein = 2 * HD + NEDO_E_DIM;
        float e_base[8];
        e_base[0] = nd;
        e_base[2] = same_m ? 1.0f : 0.0f;
        e_base[3] = r_mean;
        e_base[4] = dr;
        e_base[5] = log1pf(0.5f * (fabsf(mp.x - mq.x) + fabsf(mp.y - mq.y))) * 0.25f;
        e_base[6] = log1pf(0.25f * (fmaxf(vp.x, 0.0f) + fmaxf(vq.x, 0.0f) + fmaxf(vp.y, 0.0f) + fmaxf(vq.y, 0.0f))) * 0.25f;
        e_base[7] = (float)stride * (1.0f / 7.0f);
        // Compute node-embedding dot products once (shared |hp-hq| and 0.5*(hp+hq) reads!)
        const float* wd = s_we;
        const float* ws = s_we + ein;
        const float* wr = s_we + 2 * ein;
        float sd_h = vd ? s_be[0] : 0.0f;
        float ss_h = vs ? s_be[1] : 0.0f;
        float sr_h = vr ? s_be[2] : 0.0f;
        #pragma unroll
        for (int i = 0; i < HD; ++i) {
            float vh = __half2float(hp[i]);
            float wh = __half2float(hq[i]);
            float ad = fabsf(vh - wh);
            float av = 0.5f * (vh + wh);
            if (vd) sd_h += wd[i] * ad + wd[HD + i] * av;
            if (vs) ss_h += ws[i] * ad + ws[HD + i] * av;
            if (vr) sr_h += wr[i] * ad + wr[HD + i] * av;
        }
        if (vd) {
            float e1 = fminf(dp_sym / fmaxf(sigma_pd, 1e-4f), 8.0f) * 0.25f;
            sd_h += wd[2*HD+0]*e_base[0] + wd[2*HD+1]*e1 + wd[2*HD+2]*e_base[2] + wd[2*HD+3]*e_base[3]
                  + wd[2*HD+4]*e_base[4] + wd[2*HD+5]*e_base[5] + wd[2*HD+6]*e_base[6] + wd[2*HD+7]*e_base[7];
            h_part[0] = sd_h;
        }
        if (vs) {
            float e1 = fminf(dp_sym / fmaxf(sigma_ps, 1e-4f), 8.0f) * 0.25f;
            ss_h += ws[2*HD+0]*e_base[0] + ws[2*HD+1]*e1 + ws[2*HD+2]*e_base[2] + ws[2*HD+3]*e_base[3]
                  + ws[2*HD+4]*e_base[4] + ws[2*HD+5]*e_base[5] + ws[2*HD+6]*e_base[6] + ws[2*HD+7]*e_base[7];
            h_part[1] = ss_h;
        }
        if (vr) {
            float e1 = fminf(dp_sym / fmaxf(sigma_pr, 1e-4f), 8.0f) * 0.25f;
            sr_h += wr[2*HD+0]*e_base[0] + wr[2*HD+1]*e1 + wr[2*HD+2]*e_base[2] + wr[2*HD+3]*e_base[3]
                  + wr[2*HD+4]*e_base[4] + wr[2*HD+5]*e_base[5] + wr[2*HD+6]*e_base[6] + wr[2*HD+7]*e_base[7];
            h_part[2] = sr_h;
        }
    }
    if (vd) {
        float w0 = ((pass_k == 2) ? 0.5f : 1.0f) * kd * nedo_pow64(nd) * __expf(-dp_sym / sigma_pd) * (same_m ? 1.0f : 0.35f);
        *c_d_out = gamma * (FROZEN ? fminf(fmaxf(w0, 0.02f), 0.96f) : nedo_sig_logit_add(w0, h_part[0]));
    }
    if (vs) {
        float nd_p = is_mir ? nedo_pow128(nd) : (bumpy ? nedo_pow16(nd) : nedo_pow128(nd));
        float dr_sig = is_mir ? 0.015f : (bumpy ? 0.05f : 0.03f);
        float k_mul = (pass_k == 0) ? 1.0f : ((pass_k == 1) ? 0.80f : 0.55f);
        float w0 = k_mul * kd * nd_p * __expf(-dp_sym / sigma_ps - dr / dr_sig);
        *c_s_out = gamma * (FROZEN ? fminf(fmaxf(w0, 0.02f), 0.96f) : nedo_sig_logit_add(w0, h_part[1]));
    }
    if (vr) {
        float w0 = 0.225f * nedo_pow128(nd) * __expf(-dp_sym / sigma_pr);
        *c_r_out = gamma * (FROZEN ? fminf(fmaxf(w0, 0.02f), 0.96f) : nedo_sig_logit_add(w0, h_part[2]));
    }
}

// Canonicalized bitwise-symmetric inline edge conductance evaluation (c_pq === c_qp bit-for-bit!)
template<int HD, int FROZEN>
__device__ __forceinline__ float nedo_inline_sym_c_raw(
    int xp, int yp, uint4 gbp, float2 metp, float2 varp, const half* __restrict__ hp,
    int xq, int yq, uint4 gbq, float2 metq, float2 varq, const half* __restrict__ hq,
    int pass_k, int lobe, int stride, float kd, float gamma,
    const float* __restrict__ s_we, const float* __restrict__ s_be,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    // Canonical order ensures thread p and thread q compute identical IEEE FP32 operations!
    int ax = xp, ay = yp, bx = xq, by = yq;
    uint4 gba = gbp, gbb = gbq;
    float2 ma = metp, mb = metq, va = varp, vb = varq;
    const half* ha = hp; const half* hb = hq;
    if (by < ay || (by == ay && bx < ax)) {
        ax = xq; ay = yq; bx = xp; by = yp;
        gba = gbq; gbb = gbp;
        ma = metq; mb = metp; va = varq; vb = varp;
        ha = hq; hb = hp;
    }
    float4 m4a = make_float4(0, 0, ma.x, ma.y);
    float4 m4b = make_float4(0, 0, mb.x, mb.y);
    float epq[NEDO_E_DIM], z_ana; int val;
    nedo_edge_features_and_anchor(ax, ay, gba, m4a, va, bx, by, gbb, m4b, vb, pass_k, lobe, stride, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
    if (!val) return 0.0f;
    float dz = 0.0f;
    if (!FROZEN) {
        const int ein = 2 * HD + NEDO_E_DIM;
        const float* w = s_we + lobe * ein;
        dz = s_be[lobe];
        #pragma unroll
        for (int i = 0; i < HD; ++i) {
            float vh = __half2float(ha[i]);
            float wh = __half2float(hb[i]);
            dz += w[i] * fabsf(vh - wh) + w[HD + i] * 0.5f * (vh + wh);
        }
        #pragma unroll
        for (int i = 0; i < NEDO_E_DIM; ++i) {
            dz += w[2 * HD + i] * epq[i];
        }
        dz = fminf(fmaxf(dz, -6.0f), 6.0f);
    }
    return gamma * nedo_sigmoid(z_ana + dz);
}

// Fast fused k=0 (18x18 SMEM tile, 25.9 KB max) for cap_mode=0 (zero c buffers, zero extra pass!)
template<int HD, int FROZEN>
__device__ __forceinline__ void nedo_fused_k0_impl(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in,
    const NedoHalf4* __restrict__ rs_in,
    const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out,
    NedoHalf4* __restrict__ rs_out,
    NedoHalf4* __restrict__ rr_out,
    int W, int H, int cap_mode,
    const half* __restrict__ s_d_sum,
    const half* __restrict__ s_s_sum,
    const half* __restrict__ s_r_sum,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    const int ein = 2 * HD + NEDO_E_DIM;
    const int off_we = (HD == 8) ? 1208 : 2128;
    const int off_be = off_we + 3 * ein;
    __shared__ float s_we[3 * 40];
    __shared__ float s_be[3];
    __shared__ uint4 s_gb[18 * 18];
    __shared__ half2 s_met[18 * 18];
    __shared__ half2 s_var[18 * 18];
    __shared__ NedoHalf4 s_d[18 * 18];
    __shared__ NedoHalf4 s_s[18 * 18];
    __shared__ NedoHalf4 s_r[18 * 18];
    __shared__ half s_h[18 * 18 * HD];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;
    if (!FROZEN) {
        if (tid < 3 * ein) s_we[tid] = __ldg(&params[off_we + tid]);
        if (tid < 3) s_be[tid] = __ldg(&params[off_be + tid]);
    }
    for (int i = tid; i < 18 * 18; i += 256) {
        int ty = i / 18, tx = i - ty * 18;
        int gx = bx + tx - 1, gy = by + ty - 1;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int p = gy * W + gx;
            uint4 gb = __ldg(&pack_gb[p]);
            s_gb[i] = gb;
            if (__uint_as_float(gb.x) >= 0.0f) {
                float4 m = __ldg(&meta_prev_w[p]);
                s_met[i] = __floats2half2_rn(m.z, m.w);
                s_var[i] = __ldg(&var_hist_prev[p]);
                s_d[i] = nedo_ldg_h4(&rd_in[p]);
                s_s[i] = nedo_ldg_h4(&rs_in[p]);
                s_r[i] = nedo_ldg_h4(&rr_in[p]);
                if (!FROZEN) {
                    const half* hp = h_in + (size_t)p * HD;
                    half* sh = s_h + i * HD;
                    #pragma unroll
                    for (int k = 0; k < HD; ++k) sh[k] = __ldg(&hp[k]);
                }
            } else {
                NedoHalf4 z = nedo_f3_to_h4(0, 0, 0);
                s_d[i] = z; s_s[i] = z; s_r[i] = z;
                s_met[i] = __floats2half2_rn(0, 0); s_var[i] = __floats2half2_rn(0, 0);
            }
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        }
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 1) * 18 + ((int)threadIdx.x + 1);
    uint4 gbp = s_gb[si];
    if (__uint_as_float(gbp.x) < 0.0f) {
        NedoHalf4 z = nedo_f3_to_h4(0, 0, 0);
        rd_out[pix] = z; rs_out[pix] = z; rr_out[pix] = z;
        return;
    }
    float3 rp_d = nedo_h4_to_f3(s_d[si]);
    float3 rp_s = nedo_h4_to_f3(s_s[si]);
    float3 rp_r = nedo_h4_to_f3(s_r[si]);
    float3 ad = rp_d, as_ = rp_s, ar = rp_r;
    float tp = __uint_as_float(gbp.x);
    float3 np = nedo_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = nedo_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float2 mp = __half22float2(s_met[si]);
    float2 vp = __half22float2(s_var[si]);
    float gamma = (cap_mode == 1) ? 0.5f : 0.125f;
    float sp_d = (cap_mode == 1 && s_d_sum) ? __half2float(__ldg(&s_d_sum[pix])) : 0.0f;
    float sp_s = (cap_mode == 1 && s_s_sum) ? __half2float(__ldg(&s_s_sum[pix])) : 0.0f;
    float sp_r = (cap_mode == 1 && s_r_sum) ? __half2float(__ldg(&s_r_sum[pix])) : 0.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xq = x + dx, yq = y + dy;
            if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
            int qi = si + dy * 18 + dx;
            uint4 gbq = s_gb[qi];
            if (__uint_as_float(gbq.x) < 0.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float2 mq = __half22float2(s_met[qi]);
            float2 vq = __half22float2(s_var[qi]);
            int qp = yq * W + xq;
            float cd, cs, cr;
            nedo_inline_eval_pair_3lobes<HD, FROZEN>(
                x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, &s_h[si * HD],
                xq, yq, gbq, mq, vq, &s_h[qi * HD],
                0, 1, kd, gamma, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                1, 1, 1, &cd, &cs, &cr
            );
            if (cd > 0.0f) {
                if (cap_mode == 1 && s_d_sum) cd /= fmaxf(1.0f, fmaxf(sp_d, __half2float(__ldg(&s_d_sum[qp]))));
                float3 rq = nedo_h4_to_f3(s_d[qi]);
                ad.x += cd * (rq.x - rp_d.x); ad.y += cd * (rq.y - rp_d.y); ad.z += cd * (rq.z - rp_d.z);
            }
            if (cs > 0.0f) {
                if (cap_mode == 1 && s_s_sum) cs /= fmaxf(1.0f, fmaxf(sp_s, __half2float(__ldg(&s_s_sum[qp]))));
                float3 rq = nedo_h4_to_f3(s_s[qi]);
                as_.x += cs * (rq.x - rp_s.x); as_.y += cs * (rq.y - rp_s.y); as_.z += cs * (rq.z - rp_s.z);
            }
            if (cr > 0.0f) {
                if (cap_mode == 1 && s_r_sum) cr /= fmaxf(1.0f, fmaxf(sp_r, __half2float(__ldg(&s_r_sum[qp]))));
                float3 rq = nedo_h4_to_f3(s_r[qi]);
                ar.x += cr * (rq.x - rp_r.x); ar.y += cr * (rq.y - rp_r.y); ar.z += cr * (rq.z - rp_r.z);
            }
        }
    }
    rd_out[pix] = nedo_f3_to_h4(ad.x, ad.y, ad.z);
    rs_out[pix] = nedo_f3_to_h4(as_.x, as_.y, as_.z);
    rr_out[pix] = nedo_f3_to_h4(ar.x, ar.y, ar.z);
}

extern "C" __global__ void nedo_fast_fused_k0_h16_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in, const NedoHalf4* __restrict__ rs_in, const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out, NedoHalf4* __restrict__ rs_out, NedoHalf4* __restrict__ rr_out,
    int W, int H, int cap_mode,
    const half* __restrict__ s_d_sum, const half* __restrict__ s_s_sum, const half* __restrict__ s_r_sum,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    nedo_fused_k0_impl<16, 0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, rr_out, W, H, cap_mode, s_d_sum, s_s_sum, s_r_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
}

extern "C" __global__ void nedo_fast_fused_k0_h8_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in, const NedoHalf4* __restrict__ rs_in, const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out, NedoHalf4* __restrict__ rs_out, NedoHalf4* __restrict__ rr_out,
    int W, int H, int cap_mode,
    const half* __restrict__ s_d_sum, const half* __restrict__ s_s_sum, const half* __restrict__ s_r_sum,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    nedo_fused_k0_impl<8, 0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, rr_out, W, H, cap_mode, s_d_sum, s_s_sum, s_r_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
}

extern "C" __global__ void nedo_fast_fused_k0_frozen_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in, const NedoHalf4* __restrict__ rs_in, const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out, NedoHalf4* __restrict__ rs_out, NedoHalf4* __restrict__ rr_out,
    int W, int H, int cap_mode,
    const half* __restrict__ s_d_sum, const half* __restrict__ s_s_sum, const half* __restrict__ s_r_sum,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    nedo_fused_k0_impl<16, 1>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, rr_out, W, H, cap_mode, s_d_sum, s_s_sum, s_r_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
}

// Fast fused k=1/k=2 inline-symmetric flux (and optional composite at k=2)
template<int HD, int FROZEN>
__device__ __forceinline__ void nedo_fused_k_impl(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in,
    const NedoHalf4* __restrict__ rs_in,
    const NedoHalf4* __restrict__ rr_in, // used when do_comp==1
    NedoHalf4* __restrict__ rd_out,
    NedoHalf4* __restrict__ rs_out,
    const float4* __restrict__ vol_in,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    int W, int H, int pass_k, int s_d, int s_s, int cap_mode, int do_comp,
    const half* __restrict__ s_d_sum,
    const half* __restrict__ s_s_sum,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    const int ein = 2 * HD + NEDO_E_DIM;
    const int off_we = (HD == 8) ? 1208 : 2128;
    const int off_be = off_we + 3 * ein;
    __shared__ float s_we[3 * 40];
    __shared__ float s_be[3];
    if (!FROZEN) {
        if (threadIdx.x < 3 * ein) s_we[threadIdx.x] = __ldg(&params[off_we + threadIdx.x]);
        if (threadIdx.x < 3) s_be[threadIdx.x] = __ldg(&params[off_be + threadIdx.x]);
        __syncthreads();
    }
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbp = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gbp.x) < 0.0f) {
        if (!do_comp) {
            NedoHalf4 z = nedo_f3_to_h4(0, 0, 0);
            rd_out[pix] = z; rs_out[pix] = z;
        } else {
            float4 em = __ldg(&g_emit[pix]);
            out_rgb[pix * 3 + 0] = (isfinite(em.x) && em.x > 0.0f) ? em.x : 0.0f;
            out_rgb[pix * 3 + 1] = (isfinite(em.y) && em.y > 0.0f) ? em.y : 0.0f;
            out_rgb[pix * 3 + 2] = (isfinite(em.z) && em.z > 0.0f) ? em.z : 0.0f;
        }
        return;
    }
    int x = pix % W, y = pix / W;
    float4 m4 = !FROZEN ? __ldg(&meta_prev_w[pix]) : make_float4(0,0,0,0);
    float2 mp = make_float2(m4.z, m4.w);
    float2 vp = !FROZEN ? __half22float2(__ldg(&var_hist_prev[pix])) : make_float2(0,0);
    const half* hp = h_in + (size_t)pix * HD;
    float gamma = (cap_mode == 1) ? 0.5f : 0.125f;
    float sp_d = (cap_mode == 1 && s_d_sum) ? __half2float(__ldg(&s_d_sum[pix])) : 0.0f;
    float sp_s = (cap_mode == 1 && s_s_sum) ? __half2float(__ldg(&s_s_sum[pix])) : 0.0f;

    float3 rp_d = nedo_h4_to_f3(nedo_ldg_h4(&rd_in[pix]));
    float3 ad = rp_d;
    float tp = __uint_as_float(gbp.x);
    float3 np = nedo_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = nedo_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int yq = y + dy * s_d; if (yq < 0 || yq >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xq = x + dx * s_d; if (xq < 0 || xq >= W) continue;
            int qp = yq * W + xq;
            uint4 gbq = __ldg(&pack_gb[qp]);
            if (__uint_as_float(gbq.x) < 0.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float4 mq4 = __ldg(&meta_prev_w[qp]);
            float2 vq = __half22float2(__ldg(&var_hist_prev[qp]));
            float cd, cs_u, cr_u;
            nedo_inline_eval_pair_3lobes<HD, FROZEN>(
                x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * HD,
                pass_k, s_d, kd, gamma, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                1, 0, 0, &cd, &cs_u, &cr_u
            );
            if (cd > 0.0f) {
                if (cap_mode == 1 && s_d_sum) cd /= fmaxf(1.0f, fmaxf(sp_d, __half2float(__ldg(&s_d_sum[qp]))));
                float3 rq = nedo_h4_to_f3(nedo_ldg_h4(&rd_in[qp]));
                ad.x += cd * (rq.x - rp_d.x); ad.y += cd * (rq.y - rp_d.y); ad.z += cd * (rq.z - rp_d.z);
            }
        }
    }

    float3 rp_s = nedo_h4_to_f3(nedo_ldg_h4(&rs_in[pix]));
    float3 as_ = rp_s;
    float r_min = (pass_k == 1) ? 0.12f : 0.22f;
    if (rhp.x >= r_min) {
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yq = y + dy * s_s; if (yq < 0 || yq >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xq = x + dx * s_s; if (xq < 0 || xq >= W) continue;
                int qp = yq * W + xq;
                uint4 gbq = __ldg(&pack_gb[qp]);
                if (__uint_as_float(gbq.x) < 0.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float4 mq4 = __ldg(&meta_prev_w[qp]);
                float2 vq = __half22float2(__ldg(&var_hist_prev[qp]));
                float cd_u, cs, cr_u;
                nedo_inline_eval_pair_3lobes<HD, FROZEN>(
                    x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                    xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * HD,
                    pass_k, s_s, kd, gamma, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                    0, 1, 0, &cd_u, &cs, &cr_u
                );
                if (cs > 0.0f) {
                    if (cap_mode == 1 && s_s_sum) cs /= fmaxf(1.0f, fmaxf(sp_s, __half2float(__ldg(&s_s_sum[qp]))));
                    float3 rq = nedo_h4_to_f3(nedo_ldg_h4(&rs_in[qp]));
                    as_.x += cs * (rq.x - rp_s.x); as_.y += cs * (rq.y - rp_s.y); as_.z += cs * (rq.z - rp_s.z);
                }
            }
        }
    }

    if (!do_comp) {
        rd_out[pix] = nedo_f3_to_h4(ad.x, ad.y, ad.z);
        rs_out[pix] = nedo_f3_to_h4(as_.x, as_.y, as_.z);
    } else {
        float4 em = __ldg(&g_emit[pix]);
        float3 dd = nedo_h4_to_f3(nedo_ldg_h4(&rr_in[pix]));
        float4 cd = __ldg(&chat_d_in[pix]);
        float4 cs = __ldg(&chat_s_in[pix]);
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float dk0 = fmaxf(da.x * da.w, 0.03f), dk1 = fmaxf(da.y * da.w, 0.03f), dk2 = fmaxf(da.z * da.w, 0.03f);
        float sk0 = fmaxf(sa.x * sa.w, 0.03f), sk1 = fmaxf(sa.y * sa.w, 0.03f), sk2 = fmaxf(sa.z * sa.w, 0.03f);
        float r = em.x + fmaxf(ad.x + cd.x + dd.x, 0.0f) * dk0 + fmaxf(as_.x + cs.x, 0.0f) * sk0;
        float g = em.y + fmaxf(ad.y + cd.y + dd.y, 0.0f) * dk1 + fmaxf(as_.y + cs.y, 0.0f) * sk1;
        float b = em.z + fmaxf(ad.z + cd.z + dd.z, 0.0f) * dk2 + fmaxf(as_.z + cs.z, 0.0f) * sk2;
        if (vol_in != nullptr) {
            float4 vv = __ldg(&vol_in[pix]);
            r += fmaxf(vv.x, 0.0f); g += fmaxf(vv.y, 0.0f); b += fmaxf(vv.z, 0.0f);
        }
        out_rgb[pix * 3 + 0] = (isfinite(r) && r > 0.0f) ? r : 0.0f;
        out_rgb[pix * 3 + 1] = (isfinite(g) && g > 0.0f) ? g : 0.0f;
        out_rgb[pix * 3 + 2] = (isfinite(b) && b > 0.0f) ? b : 0.0f;
    }
}

extern "C" __global__ void nedo_fast_fused_k_kernel(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in,
    const NedoHalf4* __restrict__ rs_in,
    const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out,
    NedoHalf4* __restrict__ rs_out,
    const float4* __restrict__ vol_in,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    int W, int H, int pass_k, int s_d, int s_s, int node_mode, int cap_mode, int frozen_null, int do_comp,
    const half* __restrict__ s_d_sum,
    const half* __restrict__ s_s_sum,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    if (frozen_null) {
        nedo_fused_k_impl<16, 1>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, vol_in, g_diff_alb, g_spec_alb, g_emit, chat_d_in, chat_s_in, out_rgb, W, H, pass_k, s_d, s_s, cap_mode, do_comp, s_d_sum, s_s_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    } else if (node_mode == 2) {
        nedo_fused_k_impl<8, 0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, vol_in, g_diff_alb, g_spec_alb, g_emit, chat_d_in, chat_s_in, out_rgb, W, H, pass_k, s_d, s_s, cap_mode, do_comp, s_d_sum, s_s_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    } else {
        nedo_fused_k_impl<16, 0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, vol_in, g_diff_alb, g_spec_alb, g_emit, chat_d_in, chat_s_in, out_rgb, W, H, pass_k, s_d, s_s, cap_mode, do_comp, s_d_sum, s_s_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    }
}

// Lightweight inline half-precision S_p sum kernel for cap_mode == 1 (ZERO c_d/c_s/c_r global buffers!)
template<int HD, int FROZEN>
__device__ __forceinline__ void nedo_fast_sum_s_impl(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    half* __restrict__ sd_out,
    half* __restrict__ ss_out,
    half* __restrict__ sr_out,
    int W, int H, int pass_k, int s_d, int s_s, int do_dir,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    const int ein = 2 * HD + NEDO_E_DIM;
    const int off_we = (HD == 8) ? 1208 : 2128;
    const int off_be = off_we + 3 * ein;
    __shared__ float s_we[3 * 40];
    __shared__ float s_be[3];
    if (!FROZEN) {
        if (threadIdx.x < 3 * ein) s_we[threadIdx.x] = __ldg(&params[off_we + threadIdx.x]);
        if (threadIdx.x < 3) s_be[threadIdx.x] = __ldg(&params[off_be + threadIdx.x]);
        __syncthreads();
    }
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbp = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gbp.x) < 0.0f) {
        sd_out[pix] = __float2half(0.0f); ss_out[pix] = __float2half(0.0f);
        if (do_dir && sr_out) sr_out[pix] = __float2half(0.0f);
        return;
    }
    int x = pix % W, y = pix / W;
    float4 m4 = !FROZEN ? __ldg(&meta_prev_w[pix]) : make_float4(0,0,0,0);
    float2 mp = make_float2(m4.z, m4.w);
    float2 vp = !FROZEN ? __half22float2(__ldg(&var_hist_prev[pix])) : make_float2(0,0);
    const half* hp = h_in + (size_t)pix * HD;
    float tp = __uint_as_float(gbp.x);
    float3 np = nedo_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = nedo_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float sd = 0.0f, ss = 0.0f, sr = 0.0f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int yq = y + dy * s_d; if (yq < 0 || yq >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xq = x + dx * s_d; if (xq < 0 || xq >= W) continue;
            int qp = yq * W + xq;
            uint4 gbq = __ldg(&pack_gb[qp]); if (__uint_as_float(gbq.x) < 0.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float4 mq4 = __ldg(&meta_prev_w[qp]);
            float2 vq = __half22float2(__ldg(&var_hist_prev[qp]));
            float cd, cs, cr;
            nedo_inline_eval_pair_3lobes<HD, FROZEN>(
                x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * HD,
                pass_k, s_d, kd, 0.5f, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                1, do_dir, do_dir, &cd, &cs, &cr
            );
            sd += cd;
            if (do_dir) { ss += cs; sr += cr; }
        }
    }
    float r_min = (pass_k == 1) ? 0.12f : 0.22f;
    if (!do_dir && rhp.x >= r_min) {
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yq = y + dy * s_s; if (yq < 0 || yq >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xq = x + dx * s_s; if (xq < 0 || xq >= W) continue;
                int qp = yq * W + xq;
                uint4 gbq = __ldg(&pack_gb[qp]); if (__uint_as_float(gbq.x) < 0.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float4 mq4 = __ldg(&meta_prev_w[qp]);
                float2 vq = __half22float2(__ldg(&var_hist_prev[qp]));
                float cd_u, cs, cr_u;
                nedo_inline_eval_pair_3lobes<HD, FROZEN>(
                    x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                    xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * HD,
                    pass_k, s_s, kd, 0.5f, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                    0, 1, 0, &cd_u, &cs, &cr_u
                );
                ss += cs;
            }
        }
    }
    sd_out[pix] = __float2half(sd);
    ss_out[pix] = __float2half(ss);
    if (do_dir && sr_out) sr_out[pix] = __float2half(sr);
}

extern "C" __global__ void nedo_fast_sum_s_kernel(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    half* __restrict__ sd_out,
    half* __restrict__ ss_out,
    half* __restrict__ sr_out,
    int W, int H, int pass_k, int s_d, int s_s, int node_mode, int frozen_null, int do_dir,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    if (frozen_null) {
        nedo_fast_sum_s_impl<16, 1>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, sd_out, ss_out, sr_out, W, H, pass_k, s_d, s_s, do_dir, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    } else if (node_mode == 2) {
        nedo_fast_sum_s_impl<8, 0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, sd_out, ss_out, sr_out, W, H, pass_k, s_d, s_s, do_dir, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    } else {
        nedo_fast_sum_s_impl<16, 0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, sd_out, ss_out, sr_out, W, H, pass_k, s_d, s_s, do_dir, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    }
}

// Fast warp-reduced backward node MLP (32x fewer SMEM atomics, compile-time unrolled registers, SMEM weights!)
template<int H0, int H1, int HD>
__device__ __forceinline__ void nedo_bwd_node_fast_impl(
    const float* __restrict__ params,
    const uint4* __restrict__ t_gb,
    const float* __restrict__ t_x,
    const float* __restrict__ t_z0,
    const float* __restrict__ t_a0,
    const float* __restrict__ t_z1,
    const float* __restrict__ t_a1,
    const float* __restrict__ t_gh,
    float* __restrict__ g_params,
    int n_tiles
) {
    constexpr int off_b0 = H0 * 16;
    constexpr int off_w1 = off_b0 + H0;
    constexpr int off_b1 = off_w1 + H1 * H0;
    constexpr int off_w2 = off_b1 + H1;
    constexpr int off_b2 = off_w2 + HD * H1;
    constexpr int n_node = off_b2 + HD;
    __shared__ float s_p[n_node];
    __shared__ float s_gn[n_node];
    for (int i = threadIdx.x; i < n_node; i += blockDim.x) {
        s_p[i] = __ldg(&params[i]);
        s_gn[i] = 0.0f;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx < n_tiles * NEDO_PAD_AREA) && (__uint_as_float(__ldg(&t_gb[idx].x)) >= 0.0f);
    int lane = threadIdx.x & 31;
    const float* x = valid ? (t_x + (size_t)idx * 16) : nullptr;
    const float* z0 = valid ? (t_z0 + (size_t)idx * H0) : nullptr;
    const float* a0 = valid ? (t_a0 + (size_t)idx * H0) : nullptr;
    const float* z1 = valid ? (t_z1 + (size_t)idx * H1) : nullptr;
    const float* a1 = valid ? (t_a1 + (size_t)idx * H1) : nullptr;
    const float* gh = valid ? (t_gh + (size_t)idx * HD) : nullptr;

    float ga1[H1];
    #pragma unroll
    for (int j = 0; j < H1; ++j) ga1[j] = 0.0f;
    #pragma unroll
    for (int i = 0; i < HD; ++i) {
        float g = valid ? gh[i] : 0.0f;
        float r = g;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xFFFFFFFFU, r, off);
        if (lane == 0 && r != 0.0f) atomicAdd(&s_gn[off_b2 + i], r);
        #pragma unroll
        for (int j = 0; j < H1; ++j) {
            float av = valid ? a1[j] : 0.0f;
            float gw = g * av;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) gw += __shfl_down_sync(0xFFFFFFFFU, gw, off);
            if (lane == 0 && gw != 0.0f) atomicAdd(&s_gn[off_w2 + i * H1 + j], gw);
            ga1[j] += s_p[off_w2 + i * H1 + j] * g;
        }
    }
    float ga0[H0];
    #pragma unroll
    for (int j = 0; j < H0; ++j) ga0[j] = 0.0f;
    #pragma unroll
    for (int i = 0; i < H1; ++i) {
        float gz = valid ? (ga1[i] * nedo_dsilu(z1[i])) : 0.0f;
        float r = gz;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xFFFFFFFFU, r, off);
        if (lane == 0 && r != 0.0f) atomicAdd(&s_gn[off_b1 + i], r);
        #pragma unroll
        for (int j = 0; j < H0; ++j) {
            float av = valid ? a0[j] : 0.0f;
            float gw = gz * av;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) gw += __shfl_down_sync(0xFFFFFFFFU, gw, off);
            if (lane == 0 && gw != 0.0f) atomicAdd(&s_gn[off_w1 + i * H0 + j], gw);
            ga0[j] += s_p[off_w1 + i * H0 + j] * gz;
        }
    }
    #pragma unroll
    for (int i = 0; i < H0; ++i) {
        float gz = valid ? (ga0[i] * nedo_dsilu(z0[i])) : 0.0f;
        float r = gz;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) r += __shfl_down_sync(0xFFFFFFFFU, r, off);
        if (lane == 0 && r != 0.0f) atomicAdd(&s_gn[off_b0 + i], r);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float xv = valid ? x[j] : 0.0f;
            float gw = gz * xv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) gw += __shfl_down_sync(0xFFFFFFFFU, gw, off);
            if (lane == 0 && gw != 0.0f) atomicAdd(&s_gn[i * 16 + j], gw);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_node; i += blockDim.x) {
        if (s_gn[i] != 0.0f) atomicAdd(&g_params[i], s_gn[i]);
    }
}

extern "C" __global__ void nedo_fast_bwd_node_kernel(
    const float* __restrict__ params,
    const uint4* __restrict__ t_gb,
    const float* __restrict__ t_x,
    const float* __restrict__ t_z0,
    const float* __restrict__ t_a0,
    const float* __restrict__ t_z1,
    const float* __restrict__ t_a1,
    const float* __restrict__ t_gh,
    float* __restrict__ g_params,
    int n_tiles, int node_mode
) {
    if (node_mode == 2) {
        nedo_bwd_node_fast_impl<24, 24, 8>(params, t_gb, t_x, t_z0, t_a0, t_z1, t_a1, t_gh, g_params, n_tiles);
    } else {
        nedo_bwd_node_fast_impl<32, 32, 16>(params, t_gb, t_x, t_z0, t_a0, t_z1, t_a1, t_gh, g_params, n_tiles);
    }
}


// ====================================================================================================
// 5. exp_038_lobe_split_nedo_spec: Lazy-Symmetric Sinkhorn-1 (cap_mode=2) + Lobe-Split H9-D / NeDO-S
//    cap_mode 0: fixed8  (c_pq <= 1/8, gamma=0.125, mpq=1)
//    cap_mode 1: symnorm (gamma=0.5, mpq=max(1, Sp, Sq))
//    cap_mode 2: lazy_sym (gamma=1.0, mpq=1 + max(Sp, Sq)) -> exact H9 match on flat walls/flutes at dz=0!
//    lobe_mode 0: Full symmetric NeDO flux on D, S, R (cap_d on D/R, cap_s on S)
//    lobe_mode 1: Exact H9 row-normalized D/R inline + symmetric NeDO flux on S ONLY (cap_s on S)
// ====================================================================================================

__device__ __forceinline__ float nedo38_prob_to_logit(float w, int cap_mode) {
    float lo = (cap_mode == 2) ? 0.002f : 0.02f;
    float hi = (cap_mode == 2) ? 0.995f : 0.96f;
    float u = fminf(fmaxf(w, lo), hi);
    return logf(u / (1.0f - u));
}

__device__ __forceinline__ float nedo38_sig_logit_add(float w0, float dz, int cap_mode) {
    float lo = (cap_mode == 2) ? 0.002f : 0.02f;
    float hi = (cap_mode == 2) ? 0.995f : 0.96f;
    float u = fminf(fmaxf(w0, lo), hi);
    float em = __expf(-fminf(fmaxf(dz, -6.0f), 6.0f));
    return u / (u + (1.0f - u) * em);
}

__device__ __forceinline__ float nedo38_gamma(int cap_mode) {
    return (cap_mode == 1) ? 0.5f : ((cap_mode == 2) ? 1.0f : 0.125f);
}

__device__ __forceinline__ float nedo38_denom(float sp, float sq, int cap_mode) {
    if (cap_mode == 2) return 1.0f + fmaxf(sp, sq);
    if (cap_mode == 1) return fmaxf(1.0f, fmaxf(sp, sq));
    return 1.0f;
}

__device__ __forceinline__ void nedo38_edge_features_and_anchor(
    int xp, int yp, uint4 gbp, float4 metap, float2 varp,
    int xq, int yq, uint4 gbq, float4 metaq, float2 varq,
    int pass_k, int lobe, int stride, float kd, int cap_mode,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy,
    float e_out[NEDO_E_DIM],
    float* z_ana_out,
    int* valid_out
) {
    *valid_out = 0;
    *z_ana_out = 0.0f;
    float tp = __uint_as_float(gbp.x);
    float tq = __uint_as_float(gbq.x);
    if (tp < 0.0f || tq < 0.0f) return;

    float3 np = nedo_unpack_oct16(gbp.y);
    float3 nq = nedo_unpack_oct16(gbq.y);
    float nd = fmaxf(fminf(np.x * nq.x + np.y * nq.y + np.z * nq.z, 1.0f), 0.0f);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
    float rp = rhp.x, htp = rhp.y;
    float rq = rhq.x, htq = rhq.y;
    bool same_m = (gbp.w == gbq.w);

    float3 ptp = nedo_reconstruct_rel_pos(xp, yp, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float3 ptq = nedo_reconstruct_rel_pos(xq, yq, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float vx = ptq.x - ptp.x, vy = ptq.y - ptp.y, vz = ptq.z - ptp.z;
    float dp_sym = fmaxf(fabsf(vx * np.x + vy * np.y + vz * np.z), fabsf(vx * nq.x + vy * nq.y + vz * nq.z));
    float t_sym = fmaxf(0.5f * (tp + tq), 0.0f);
    float r_mean = 0.5f * (rp + rq);
    float dr = fabsf(rp - rq);

    float pd_mul = (pass_k == 0) ? 1.25f : ((pass_k == 1) ? 1.75f : 2.75f);
    float sigma_pd = fmaxf(0.045f * t_sym, 0.018f) * pd_mul;
    float sigma_ps = fmaxf(0.030f * t_sym, 0.012f);
    float sigma_pr = fmaxf(0.022f * t_sym, 0.009f);

    if (lobe == 0) {
        if (nd >= 0.72f && dp_sym <= sigma_pd * 4.0f) {
            float k_mul = (pass_k == 2) ? 0.5f : 1.0f;
            float w0 = k_mul * kd * powf(nd, 64.0f) * expf(-dp_sym / sigma_pd) * (same_m ? 1.0f : 0.35f);
            *z_ana_out = nedo38_prob_to_logit(w0, cap_mode);
            *valid_out = 1;
        }
    } else if (lobe == 1) {
        bool active = (pass_k == 0) || (pass_k == 1 && rp >= 0.12f && rq >= 0.12f) || (pass_k == 2 && rp >= 0.22f && rq >= 0.22f);
        if (active && same_m) {
            bool is_mir = (pass_k == 0) && (r_mean < 0.055f);
            bool bumpy = (pass_k == 2) ? true : (!is_mir && r_mean >= 0.14f);
            float nd_min = is_mir ? 0.96f : (bumpy ? 0.68f : 0.88f);
            float nd_exp = is_mir ? 128.0f : (bumpy ? 16.0f : 128.0f);
            float dr_tol = is_mir ? 0.02f : (bumpy ? (0.05f + 0.12f * r_mean) : 0.04f);
            float dr_sig = is_mir ? 0.015f : (bumpy ? 0.05f : 0.03f);
            float dp_tol = is_mir ? (sigma_ps * 2.0f) : (bumpy ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));
            bool ok_ht = true;
            if (is_mir && (htp > 0.02f || htq > 0.02f)) {
                ok_ht = (htp > 0.02f && htq > 0.02f && fabsf(htp - htq) <= fmaxf(0.18f * fmaxf(htp, htq), 0.20f));
            }
            if (nd >= nd_min && dp_sym <= dp_tol && dr <= dr_tol && ok_ht) {
                float k_mul = (pass_k == 0) ? 1.0f : ((pass_k == 1) ? 0.80f : 0.55f);
                float w0 = k_mul * kd * powf(nd, nd_exp) * expf(-dp_sym / sigma_ps - dr / dr_sig);
                *z_ana_out = nedo38_prob_to_logit(w0, cap_mode);
                *valid_out = 1;
            }
        }
    } else {
        if (pass_k == 0 && same_m && nd >= 0.85f && dp_sym <= sigma_pr * 3.5f) {
            float w0 = 0.225f * powf(nd, 128.0f) * expf(-dp_sym / sigma_pr);
            *z_ana_out = nedo38_prob_to_logit(w0, cap_mode);
            *valid_out = 1;
        }
    }
    if (*valid_out) {
        float sigma_ref = (lobe == 0) ? sigma_pd : ((lobe == 1) ? sigma_ps : sigma_pr);
        e_out[0] = nd;
        e_out[1] = fminf(dp_sym / fmaxf(sigma_ref, 1e-4f), 8.0f) * 0.25f;
        e_out[2] = same_m ? 1.0f : 0.0f;
        e_out[3] = r_mean;
        e_out[4] = dr;
        e_out[5] = log1pf(0.5f * (fabsf(metap.z - metaq.z) + fabsf(metap.w - metaq.w))) * 0.25f;
        e_out[6] = log1pf(0.25f * (fmaxf(varp.x, 0.0f) + fmaxf(varq.x, 0.0f) + fmaxf(varp.y, 0.0f) + fmaxf(varq.y, 0.0f))) * 0.25f;
        e_out[7] = (float)stride * (1.0f / 7.0f);
    }
}

__device__ __forceinline__ float3 nedo38_flux_update_pixel(
    int x, int y, int s, int W, int H,
    const float4* __restrict__ r_in,
    const float4* __restrict__ c_buf,
    const float*  __restrict__ s_buf,
    int cap_mode
) {
    int pix = y * W + x;
    float4 rp = __ldg(&r_in[pix]);
    float4 cf = __ldg(&c_buf[pix]);
    float sp = (cap_mode >= 1 && s_buf != nullptr) ? __ldg(&s_buf[pix]) : 0.0f;
    float3 acc = make_float3(rp.x, rp.y, rp.z);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        float c_raw = nedo_get_c_slot(cf, e);
        if (c_raw <= 0.0f) continue;
        int dx, dy; float kd;
        nedo_edge_offsets(e, s, &dx, &dy, &kd);
        int xq = x + dx, yq = y + dy;
        if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
        int qp = yq * W + xq;
        float sq = (cap_mode >= 1 && s_buf != nullptr) ? __ldg(&s_buf[qp]) : 0.0f;
        float c_pq = c_raw / nedo38_denom(sp, sq, cap_mode);
        float4 rq = __ldg(&r_in[qp]);
        acc.x += c_pq * (rq.x - rp.x);
        acc.y += c_pq * (rq.y - rp.y);
        acc.z += c_pq * (rq.z - rp.z);
    }
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        int bx, by;
        nedo_bwd_edge_offsets(e, s, &bx, &by);
        int xq = x + bx, yq = y + by;
        if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
        int qp = yq * W + xq;
        float c_raw = nedo_get_c_slot(__ldg(&c_buf[qp]), e);
        if (c_raw <= 0.0f) continue;
        float sq = (cap_mode >= 1 && s_buf != nullptr) ? __ldg(&s_buf[qp]) : 0.0f;
        float c_pq = c_raw / nedo38_denom(sp, sq, cap_mode);
        float4 rq = __ldg(&r_in[qp]);
        acc.x += c_pq * (rq.x - rp.x);
        acc.y += c_pq * (rq.y - rp.y);
        acc.z += c_pq * (rq.z - rp.z);
    }
    return acc;
}

// Reference edge/flux kernels supporting cap_d, cap_s (for strict invariant audit!)
extern "C" __global__ void nedo38_edges_k0_audit_kernel(
    const float*  __restrict__ params,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    const half*   __restrict__ h_in,
    float4* __restrict__ c_d_out,
    float4* __restrict__ c_s_out,
    float4* __restrict__ c_r_out,
    int W, int H, int node_mode, int cap_d, int cap_s, int frozen_null,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    int x = pix % W, y = pix / W;
    uint4 gbp = __ldg(&pack_gb[pix]);
    float cd[4] = {0,0,0,0}, cs[4] = {0,0,0,0}, cr[4] = {0,0,0,0};
    if (__uint_as_float(gbp.x) >= 0.0f) {
        NedoLayout L = nedo_get_layout(node_mode);
        int hd = L.hd;
        float4 metap = __ldg(&meta_prev_w[pix]);
        float2 varp = __half22float2(__ldg(&var_hist_prev[pix]));
        float hp[NEDO_MAX_HD], hq[NEDO_MAX_HD];
        if (!frozen_null) {
            const half* ph = h_in + (size_t)pix * hd;
            for (int k = 0; k < hd; ++k) hp[k] = __half2float(__ldg(&ph[k]));
        }
        float gd = nedo38_gamma(cap_d), gs = nedo38_gamma(cap_s);
        for (int e = 0; e < 4; ++e) {
            int dx, dy; float kd;
            nedo_edge_offsets(e, 1, &dx, &dy, &kd);
            int xq = x + dx, yq = y + dy;
            if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
            int qp = yq * W + xq;
            uint4 gbq = __ldg(&pack_gb[qp]);
            if (__uint_as_float(gbq.x) < 0.0f) continue;
            float4 metaq = __ldg(&meta_prev_w[qp]);
            float2 varq = __half22float2(__ldg(&var_hist_prev[qp]));
            if (!frozen_null) {
                const half* qh = h_in + (size_t)qp * hd;
                for (int k = 0; k < hd; ++k) hq[k] = __half2float(__ldg(&qh[k]));
            }
            float epq[NEDO_E_DIM], z_ana; int val;
            nedo38_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, 0, 0, 1, kd, cap_d, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) cd[e] = gd * nedo_sigmoid(z_ana + (frozen_null ? 0.0f : nedo_eval_edge_dz(params, L, hp, hq, epq, 0)));
            nedo38_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, 0, 1, 1, kd, cap_s, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) cs[e] = gs * nedo_sigmoid(z_ana + (frozen_null ? 0.0f : nedo_eval_edge_dz(params, L, hp, hq, epq, 1)));
            nedo38_edge_features_and_anchor(x, y, gbp, metap, varp, xq, yq, gbq, metaq, varq, 0, 2, 1, kd, cap_d, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) cr[e] = gd * nedo_sigmoid(z_ana + (frozen_null ? 0.0f : nedo_eval_edge_dz(params, L, hp, hq, epq, 2)));
        }
    }
    c_d_out[pix] = make_float4(cd[0], cd[1], cd[2], cd[3]);
    c_s_out[pix] = make_float4(cs[0], cs[1], cs[2], cs[3]);
    c_r_out[pix] = make_float4(cr[0], cr[1], cr[2], cr[3]);
}

extern "C" __global__ void nedo38_flux_k_audit_kernel(
    const float4* __restrict__ r_d_in,
    const float4* __restrict__ r_s_in,
    const float4* __restrict__ r_r_in,
    const float4* __restrict__ c_d,
    const float4* __restrict__ c_s,
    const float4* __restrict__ c_r,
    const float*  __restrict__ s_d_sum,
    const float*  __restrict__ s_s_sum,
    const float*  __restrict__ s_r_sum,
    float4* __restrict__ r_d_out,
    float4* __restrict__ r_s_out,
    float4* __restrict__ r_r_out,
    int W, int H, int s_d, int s_s, int do_dir, int cap_d, int cap_s
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    int x = pix % W, y = pix / W;
    float3 od = nedo38_flux_update_pixel(x, y, s_d, W, H, r_d_in, c_d, s_d_sum, cap_d);
    float3 os = nedo38_flux_update_pixel(x, y, s_s, W, H, r_s_in, c_s, s_s_sum, cap_s);
    r_d_out[pix] = make_float4(od.x, od.y, od.z, 0.0f);
    r_s_out[pix] = make_float4(os.x, os.y, os.z, 0.0f);
    if (do_dir && r_r_in && c_r && r_r_out) {
        float3 or_ = nedo38_flux_update_pixel(x, y, 1, W, H, r_r_in, c_r, s_r_sum, cap_d);
        r_r_out[pix] = make_float4(or_.x, or_.y, or_.z, 0.0f);
    }
}

// ---------- exp_038 Training Kernels (cap_d, cap_s in {0, 1, 2}, spec_only in {0, 1}) ----------

extern "C" __global__ void nedo38_train_scatter_targets_kernel(
    const int*    __restrict__ tile_xy,
    int n_tiles,
    const int*    __restrict__ warp_d,
    const int*    __restrict__ warp_s,
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ chat_d_cur,
    const float4* __restrict__ chat_s_cur,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ meta_prev_w,
    const uint4*  __restrict__ pack_gb_cur,
    const uint4*  __restrict__ pack_gb_prev,
    float4* __restrict__ tgt_d_sum,
    float4* __restrict__ tgt_s_sum,
    float4* __restrict__ tgt_r_sum,
    float*  __restrict__ cg_d_sum,
    float*  __restrict__ cg_s_sum,
    int W, int H, int spec_only
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbc = __ldg(&pack_gb_cur[pix]);
    if (__uint_as_float(gbc.x) < 0.0f) return;

    float4 mp = __ldg(&meta_prev_w[pix]);
    float3 nc = nedo_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));

    if (!spec_only) {
        int qd = __ldg(&warp_d[pix]);
        if (qd >= 0 && __ldg(&diff_prev_w[pix]).w >= 0.90f) {
            int qx = qd % W, qy = qd / W;
            int matched = -1;
            for (int t = 0; t < n_tiles; ++t) {
                int tx0 = __ldg(&tile_xy[t * 2 + 0]);
                int ty0 = __ldg(&tile_xy[t * 2 + 1]);
                if (qx >= tx0 && qx < tx0 + NEDO_TILE_W && qy >= ty0 && qy < ty0 + NEDO_TILE_W) {
                    matched = t * NEDO_INT_AREA + (qy - ty0) * NEDO_TILE_W + (qx - tx0);
                    break;
                }
            }
            if (matched >= 0) {
                uint4 gbp = __ldg(&pack_gb_prev[qd]);
                if (__uint_as_float(gbp.x) >= 0.0f && gbp.w == gbc.w) {
                    float3 np = nedo_unpack_oct16(gbp.y);
                    float4 cdc = __ldg(&chat_d_cur[pix]);
                    float g_cur_d = nedo_luma3(cdc.x, cdc.y, cdc.z);
                    if (nc.x * np.x + nc.y * np.y + nc.z * np.z >= 0.95f &&
                        fabsf(log1pf(fmaxf(g_cur_d, 0.0f)) - log1pf(fmaxf(mp.z, 0.0f))) <= 0.35f) {
                        float4 dr = __ldg(&diff_raw[pix]);
                        float4 rr = __ldg(&direct_raw[pix]);
                        if (isfinite(dr.x) && isfinite(dr.y) && isfinite(dr.z) &&
                            isfinite(rr.x) && isfinite(rr.y) && isfinite(rr.z)) {
                            atomicAdd(&tgt_d_sum[matched].x, dr.x - cdc.x);
                            atomicAdd(&tgt_d_sum[matched].y, dr.y - cdc.y);
                            atomicAdd(&tgt_d_sum[matched].z, dr.z - cdc.z);
                            atomicAdd(&tgt_d_sum[matched].w, 1.0f);
                            atomicAdd(&tgt_r_sum[matched].x, rr.x);
                            atomicAdd(&tgt_r_sum[matched].y, rr.y);
                            atomicAdd(&tgt_r_sum[matched].z, rr.z);
                            atomicAdd(&tgt_r_sum[matched].w, 1.0f);
                            atomicAdd(&cg_d_sum[matched], fabsf(g_cur_d));
                        }
                    }
                }
            }
        }
    }

    int qs = __ldg(&warp_s[pix]);
    if (qs >= 0 && __ldg(&spec_prev_w[pix]).w >= 0.90f) {
        int qx = qs % W, qy = qs / W;
        int matched = -1;
        for (int t = 0; t < n_tiles; ++t) {
            int tx0 = __ldg(&tile_xy[t * 2 + 0]);
            int ty0 = __ldg(&tile_xy[t * 2 + 1]);
            if (qx >= tx0 && qx < tx0 + NEDO_TILE_W && qy >= ty0 && qy < ty0 + NEDO_TILE_W) {
                matched = t * NEDO_INT_AREA + (qy - ty0) * NEDO_TILE_W + (qx - tx0);
                break;
            }
        }
        if (matched >= 0) {
            uint4 gbp = __ldg(&pack_gb_prev[qs]);
            if (__uint_as_float(gbp.x) >= 0.0f && gbp.w == gbc.w) {
                float3 np = nedo_unpack_oct16(gbp.y);
                float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
                float4 csc = __ldg(&chat_s_cur[pix]);
                float g_cur_s = nedo_luma3(csc.x, csc.y, csc.z);
                if (nc.x * np.x + nc.y * np.y + nc.z * np.z >= 0.95f &&
                    fabsf(rhc.x - rhp.x) <= 0.055f &&
                    fabsf(log1pf(fmaxf(g_cur_s, 0.0f)) - log1pf(fmaxf(mp.w, 0.0f))) <= 0.35f) {
                    float4 sr = __ldg(&spec_raw[pix]);
                    if (isfinite(sr.x) && isfinite(sr.y) && isfinite(sr.z)) {
                        atomicAdd(&tgt_s_sum[matched].x, sr.x - csc.x);
                        atomicAdd(&tgt_s_sum[matched].y, sr.y - csc.y);
                        atomicAdd(&tgt_s_sum[matched].z, sr.z - csc.z);
                        atomicAdd(&tgt_s_sum[matched].w, 1.0f);
                        atomicAdd(&cg_s_sum[matched], fabsf(g_cur_s));
                    }
                }
            }
        }
    }
}

extern "C" __global__ void nedo38_train_fwd_edges_kernel(
    const float*  __restrict__ params,
    const int*    __restrict__ tile_xy,
    const uint4*  __restrict__ t_gb,
    const float4* __restrict__ t_meta,
    const half2*  __restrict__ t_var,
    const float*  __restrict__ t_h,
    float4* __restrict__ t_cd_raw,
    float4* __restrict__ t_cs_raw,
    float4* __restrict__ t_cr_raw,
    float4* __restrict__ t_dz_d,
    float4* __restrict__ t_dz_s,
    float4* __restrict__ t_dz_r,
    int n_tiles, int pass_k, int s_d, int s_s, int node_mode, int cap_d, int cap_s, int spec_only,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    uint4 gbp = __ldg(&t_gb[idx]);
    float4 z = make_float4(0, 0, 0, 0);
    if (__uint_as_float(gbp.x) < 0.0f) {
        if (!spec_only) { t_cd_raw[idx] = z; t_dz_d[idx] = z; if (pass_k == 0 && t_cr_raw) { t_cr_raw[idx] = z; t_dz_r[idx] = z; } }
        t_cs_raw[idx] = z; t_dz_s[idx] = z;
        return;
    }
    NedoLayout L = nedo_get_layout(node_mode);
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    int tx0 = __ldg(&tile_xy[t * 2 + 0]) - NEDO_TILE_HALO;
    int ty0 = __ldg(&tile_xy[t * 2 + 1]) - NEDO_TILE_HALO;
    int gx = tx0 + lx, gy = ty0 + ly;
    float4 metap = __ldg(&t_meta[idx]);
    float2 varp = __half22float2(__ldg(&t_var[idx]));
    const float* hp = t_h + (size_t)idx * L.hd;
    float gd = nedo38_gamma(cap_d), gs = nedo38_gamma(cap_s);

    if (!spec_only) {
        float cd[4] = {0,0,0,0}, dzd[4] = {0,0,0,0};
        for (int e = 0; e < 4; ++e) {
            int dx, dy; float kd;
            nedo_edge_offsets(e, s_d, &dx, &dy, &kd);
            int nlx = lx + dx, nly = ly + dy;
            if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
            int qidx = base + nly * NEDO_PAD_W + nlx;
            float epq[NEDO_E_DIM], z_ana; int val;
            nedo38_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), pass_k, 0, s_d, kd, cap_d, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                const float* hq = t_h + (size_t)qidx * L.hd;
                float raw_dz = params[L.off_be + 0];
                const float* w = params + L.off_we + 0 * L.edge_in;
                for (int i = 0; i < L.hd; ++i) raw_dz += w[i] * fabsf(hp[i] - hq[i]) + w[L.hd + i] * 0.5f * (hp[i] + hq[i]);
                for (int i = 0; i < NEDO_E_DIM; ++i) raw_dz += w[2 * L.hd + i] * epq[i];
                dzd[e] = raw_dz;
                cd[e] = gd * nedo_sigmoid(z_ana + fminf(fmaxf(raw_dz, -6.0f), 6.0f));
            }
        }
        t_cd_raw[idx] = make_float4(cd[0], cd[1], cd[2], cd[3]);
        t_dz_d[idx] = make_float4(dzd[0], dzd[1], dzd[2], dzd[3]);
    }

    float cs[4] = {0,0,0,0}, dzs[4] = {0,0,0,0};
    for (int e = 0; e < 4; ++e) {
        int dx, dy; float kd;
        nedo_edge_offsets(e, s_s, &dx, &dy, &kd);
        int nlx = lx + dx, nly = ly + dy;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float epq[NEDO_E_DIM], z_ana; int val;
        nedo38_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), pass_k, 1, s_s, kd, cap_s, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
        if (val) {
            const float* hq = t_h + (size_t)qidx * L.hd;
            float raw_dz = params[L.off_be + 1];
            const float* w = params + L.off_we + 1 * L.edge_in;
            for (int i = 0; i < L.hd; ++i) raw_dz += w[i] * fabsf(hp[i] - hq[i]) + w[L.hd + i] * 0.5f * (hp[i] + hq[i]);
            for (int i = 0; i < NEDO_E_DIM; ++i) raw_dz += w[2 * L.hd + i] * epq[i];
            dzs[e] = raw_dz;
            cs[e] = gs * nedo_sigmoid(z_ana + fminf(fmaxf(raw_dz, -6.0f), 6.0f));
        }
    }
    t_cs_raw[idx] = make_float4(cs[0], cs[1], cs[2], cs[3]);
    t_dz_s[idx] = make_float4(dzs[0], dzs[1], dzs[2], dzs[3]);

    if (!spec_only && pass_k == 0 && t_cr_raw && t_dz_r) {
        float cr[4] = {0,0,0,0}, dzr[4] = {0,0,0,0};
        for (int e = 0; e < 4; ++e) {
            int dx, dy; float kd;
            nedo_edge_offsets(e, 1, &dx, &dy, &kd);
            int nlx = lx + dx, nly = ly + dy;
            if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
            int qidx = base + nly * NEDO_PAD_W + nlx;
            float epq[NEDO_E_DIM], z_ana; int val;
            nedo38_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), 0, 2, 1, kd, cap_d, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
            if (val) {
                const float* hq = t_h + (size_t)qidx * L.hd;
                float raw_dz = params[L.off_be + 2];
                const float* w = params + L.off_we + 2 * L.edge_in;
                for (int i = 0; i < L.hd; ++i) raw_dz += w[i] * fabsf(hp[i] - hq[i]) + w[L.hd + i] * 0.5f * (hp[i] + hq[i]);
                for (int i = 0; i < NEDO_E_DIM; ++i) raw_dz += w[2 * L.hd + i] * epq[i];
                dzr[e] = raw_dz;
                cr[e] = gd * nedo_sigmoid(z_ana + fminf(fmaxf(raw_dz, -6.0f), 6.0f));
            }
        }
        t_cr_raw[idx] = make_float4(cr[0], cr[1], cr[2], cr[3]);
        t_dz_r[idx] = make_float4(dzr[0], dzr[1], dzr[2], dzr[3]);
    }
}

extern "C" __global__ void nedo38_train_sum_s_kernel(
    const float4* __restrict__ t_cd,
    const float4* __restrict__ t_cs,
    const float4* __restrict__ t_cr,
    float* __restrict__ t_sd,
    float* __restrict__ t_ss,
    float* __restrict__ t_sr,
    int n_tiles, int s_d, int s_s, int do_dir, int spec_only, int cap_d, int cap_s
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    if (!spec_only && cap_d >= 1 && t_cd && t_sd) {
        t_sd[idx] = nedo_sum_8_edges(t_cd + base, lx, ly, s_d, NEDO_PAD_W, NEDO_PAD_W);
    }
    if (cap_s >= 1 && t_cs && t_ss) {
        t_ss[idx] = nedo_sum_8_edges(t_cs + base, lx, ly, s_s, NEDO_PAD_W, NEDO_PAD_W);
    }
    if (!spec_only && cap_d >= 1 && do_dir && t_cr && t_sr) {
        t_sr[idx] = nedo_sum_8_edges(t_cr + base, lx, ly, 1, NEDO_PAD_W, NEDO_PAD_W);
    }
}

extern "C" __global__ void nedo38_train_fwd_flux_kernel(
    const float4* __restrict__ t_rd_in,
    const float4* __restrict__ t_rs_in,
    const float4* __restrict__ t_rr_in,
    const float4* __restrict__ t_cd,
    const float4* __restrict__ t_cs,
    const float4* __restrict__ t_cr,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    float4* __restrict__ t_rd_out,
    float4* __restrict__ t_rs_out,
    float4* __restrict__ t_rr_out,
    int n_tiles, int s_d, int s_s, int do_dir, int cap_d, int cap_s, int spec_only
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    if (!spec_only) {
        float3 od = nedo38_flux_update_pixel(lx, ly, s_d, NEDO_PAD_W, NEDO_PAD_W, t_rd_in + base, t_cd + base, t_sd ? (t_sd + base) : nullptr, cap_d);
        t_rd_out[idx] = make_float4(od.x, od.y, od.z, 0.0f);
    }
    float3 os = nedo38_flux_update_pixel(lx, ly, s_s, NEDO_PAD_W, NEDO_PAD_W, t_rs_in + base, t_cs + base, t_ss ? (t_ss + base) : nullptr, cap_s);
    t_rs_out[idx] = make_float4(os.x, os.y, os.z, 0.0f);
    if (!spec_only && do_dir && t_rr_in && t_cr && t_rr_out) {
        float3 or_ = nedo38_flux_update_pixel(lx, ly, 1, NEDO_PAD_W, NEDO_PAD_W, t_rr_in + base, t_cr + base, t_sr ? (t_sr + base) : nullptr, cap_d);
        t_rr_out[idx] = make_float4(or_.x, or_.y, or_.z, 0.0f);
    }
}

extern "C" __global__ void nedo38_train_loss_grad_kernel(
    const float4* __restrict__ t_rd_final,
    const float4* __restrict__ t_rs_final,
    const float4* __restrict__ t_rr_final,
    const float4* __restrict__ t_rd0,
    const float4* __restrict__ t_rs0,
    const float4* __restrict__ t_rr0,
    const float4* __restrict__ tgt_d_sum,
    const float4* __restrict__ tgt_s_sum,
    const float4* __restrict__ tgt_r_sum,
    const float*  __restrict__ cg_d_sum,
    const float*  __restrict__ cg_s_sum,
    float4* __restrict__ g_rd_out,
    float4* __restrict__ g_rs_out,
    float4* __restrict__ g_rr_out,
    float* __restrict__ loss_acc,
    int n_tiles, float eps, int spec_only
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tiles * NEDO_INT_AREA) return;
    int t = i / NEDO_INT_AREA;
    int rem = i - t * NEDO_INT_AREA;
    int iy = rem / NEDO_TILE_W;
    int ix = rem - iy * NEDO_TILE_W;
    int pidx = t * NEDO_PAD_AREA + (iy + NEDO_TILE_HALO) * NEDO_PAD_W + (ix + NEDO_TILE_HALO);
    float inv_n = 1.0f / (float)(n_tiles * NEDO_INT_AREA);
    float my_loss = 0.0f, my_cnt = 0.0f;

    if (!spec_only) {
        float4 td = __ldg(&tgt_d_sum[i]);
        if (td.w > 0.0f) {
            float ic = 1.0f / td.w;
            float tx = td.x * ic, ty = td.y * ic, tz = td.z * ic;
            float4 pr = __ldg(&t_rd_final[pidx]);
            float4 r0 = __ldg(&t_rd0[pidx]);
            float cg = __ldg(&cg_d_sum[i]) * ic;
            float den = fmaxf(cg + fabsf(nedo_luma3(r0.x, r0.y, r0.z)) + eps, eps);
            float w = 2.0f * inv_n / (den * den);
            float ex = pr.x - tx, ey = pr.y - ty, ez = pr.z - tz;
            g_rd_out[pidx] = make_float4(w * ex, w * ey, w * ez, 0.0f);
            my_loss += (ex * ex + ey * ey + ez * ez) / (den * den);
            my_cnt += 1.0f;
        } else {
            g_rd_out[pidx] = make_float4(0, 0, 0, 0);
        }
        float4 tr = __ldg(&tgt_r_sum[i]);
        if (tr.w > 0.0f) {
            float ic = 1.0f / tr.w;
            float tx = tr.x * ic, ty = tr.y * ic, tz = tr.z * ic;
            float4 pr = __ldg(&t_rr_final[pidx]);
            float4 r0 = __ldg(&t_rr0[pidx]);
            float den = fmaxf(fabsf(nedo_luma3(r0.x, r0.y, r0.z)) + eps, eps);
            float w = 2.0f * inv_n / (den * den);
            float ex = pr.x - tx, ey = pr.y - ty, ez = pr.z - tz;
            g_rr_out[pidx] = make_float4(w * ex, w * ey, w * ez, 0.0f);
            my_loss += (ex * ex + ey * ey + ez * ez) / (den * den);
        } else {
            g_rr_out[pidx] = make_float4(0, 0, 0, 0);
        }
    }

    float4 ts = __ldg(&tgt_s_sum[i]);
    if (ts.w > 0.0f) {
        float ic = 1.0f / ts.w;
        float tx = ts.x * ic, ty = ts.y * ic, tz = ts.z * ic;
        float4 pr = __ldg(&t_rs_final[pidx]);
        float4 r0 = __ldg(&t_rs0[pidx]);
        float cg = __ldg(&cg_s_sum[i]) * ic;
        float den = fmaxf(cg + fabsf(nedo_luma3(r0.x, r0.y, r0.z)) + eps, eps);
        float w = 2.0f * inv_n / (den * den);
        float ex = pr.x - tx, ey = pr.y - ty, ez = pr.z - tz;
        g_rs_out[pidx] = make_float4(w * ex, w * ey, w * ez, 0.0f);
        my_loss += (ex * ex + ey * ey + ez * ez) / (den * den);
        if (spec_only) my_cnt += 1.0f;
    } else {
        g_rs_out[pidx] = make_float4(0, 0, 0, 0);
    }

    if (loss_acc && (my_loss > 0.0f || my_cnt > 0.0f)) {
        atomicAdd(&loss_acc[0], my_loss * inv_n);
        atomicAdd(&loss_acc[1], my_cnt);
    }
}

__device__ __forceinline__ void nedo38_bwd_flux_lobe(
    int lx, int ly, int s, int base,
    const float4* __restrict__ r_in,
    const float4* __restrict__ g_r_out,
    const float4* __restrict__ c_raw,
    const float*  __restrict__ s_sum,
    float4* __restrict__ g_r_in_out,
    float4* __restrict__ g_c_out,
    int cap_mode
) {
    int idx = base + ly * NEDO_PAD_W + lx;
    float4 grp = __ldg(&g_r_out[idx]);
    float4 rp = __ldg(&r_in[idx]);
    float4 cf = __ldg(&c_raw[idx]);
    float sp = (cap_mode >= 1 && s_sum) ? __ldg(&s_sum[idx]) : 0.0f;

    float3 gacc = make_float3(grp.x, grp.y, grp.z);
    float gc[4] = {0, 0, 0, 0};

    for (int e = 0; e < 4; ++e) {
        float cr = nedo_get_c_slot(cf, e);
        if (cr <= 0.0f) continue;
        int dx, dy; float kd;
        nedo_edge_offsets(e, s, &dx, &dy, &kd);
        int nlx = lx + dx, nly = ly + dy;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float sq = (cap_mode >= 1 && s_sum) ? __ldg(&s_sum[qidx]) : 0.0f;
        float cpq = cr / nedo38_denom(sp, sq, cap_mode);
        float4 grq = __ldg(&g_r_out[qidx]);
        float4 rq = __ldg(&r_in[qidx]);
        gacc.x += cpq * (grq.x - grp.x);
        gacc.y += cpq * (grq.y - grp.y);
        gacc.z += cpq * (grq.z - grp.z);
        gc[e] = (grp.x - grq.x) * (rq.x - rp.x) + (grp.y - grq.y) * (rq.y - rp.y) + (grp.z - grq.z) * (rq.z - rp.z);
    }
    for (int e = 0; e < 4; ++e) {
        int bx, by;
        nedo_bwd_edge_offsets(e, s, &bx, &by);
        int nlx = lx + bx, nly = ly + by;
        if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
        int qidx = base + nly * NEDO_PAD_W + nlx;
        float cr = nedo_get_c_slot(__ldg(&c_raw[qidx]), e);
        if (cr <= 0.0f) continue;
        float sq = (cap_mode >= 1 && s_sum) ? __ldg(&s_sum[qidx]) : 0.0f;
        float cpq = cr / nedo38_denom(sp, sq, cap_mode);
        float4 grq = __ldg(&g_r_out[qidx]);
        gacc.x += cpq * (grq.x - grp.x);
        gacc.y += cpq * (grq.y - grp.y);
        gacc.z += cpq * (grq.z - grp.z);
    }
    if (g_r_in_out) {
        atomicAdd(&g_r_in_out[idx].x, gacc.x);
        atomicAdd(&g_r_in_out[idx].y, gacc.y);
        atomicAdd(&g_r_in_out[idx].z, gacc.z);
    }
    g_c_out[idx] = make_float4(gc[0], gc[1], gc[2], gc[3]);
}

extern "C" __global__ void nedo38_train_bwd_flux_kernel(
    const float4* __restrict__ t_rd_in,
    const float4* __restrict__ t_rs_in,
    const float4* __restrict__ t_rr_in,
    const float4* __restrict__ g_rd_out,
    const float4* __restrict__ g_rs_out,
    const float4* __restrict__ g_rr_out,
    const float4* __restrict__ t_cd_raw,
    const float4* __restrict__ t_cs_raw,
    const float4* __restrict__ t_cr_raw,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    float4* __restrict__ g_rd_in,
    float4* __restrict__ g_rs_in,
    float4* __restrict__ g_rr_in,
    float4* __restrict__ g_cd,
    float4* __restrict__ g_cs,
    float4* __restrict__ g_cr,
    int n_tiles, int s_d, int s_s, int do_dir, int cap_d, int cap_s, int spec_only
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;
    if (!spec_only) {
        nedo38_bwd_flux_lobe(lx, ly, s_d, base, t_rd_in, g_rd_out, t_cd_raw, t_sd, g_rd_in, g_cd, cap_d);
    }
    nedo38_bwd_flux_lobe(lx, ly, s_s, base, t_rs_in, g_rs_out, t_cs_raw, t_ss, g_rs_in, g_cs, cap_s);
    if (!spec_only && do_dir && t_rr_in && g_rr_out && t_cr_raw && g_cr) {
        nedo38_bwd_flux_lobe(lx, ly, 1, base, t_rr_in, g_rr_out, t_cr_raw, t_sr, g_rr_in, g_cr, cap_d);
    }
}

extern "C" __global__ void nedo38_train_bwd_symnorm_s_kernel(
    const float4* __restrict__ g_cd,
    const float4* __restrict__ g_cs,
    const float4* __restrict__ g_cr,
    const float4* __restrict__ t_cd_raw,
    const float4* __restrict__ t_cs_raw,
    const float4* __restrict__ t_cr_raw,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    float* __restrict__ g_sd,
    float* __restrict__ g_ss,
    float* __restrict__ g_sr,
    int n_tiles, int s_d, int s_s, int do_dir, int cap_d, int cap_s, int spec_only
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tiles * NEDO_PAD_AREA) return;
    int t = idx / NEDO_PAD_AREA;
    int rem = idx - t * NEDO_PAD_AREA;
    int ly = rem / NEDO_PAD_W;
    int lx = rem - ly * NEDO_PAD_W;
    int base = t * NEDO_PAD_AREA;

    auto accum_lobe = [&](int s, int cm, const float4* gc, const float4* cr, const float* ss, float* gs) {
        if (cm == 0) return;
        float4 cf = __ldg(&cr[idx]);
        float4 gf = __ldg(&gc[idx]);
        float sp = __ldg(&ss[idx]);
        for (int e = 0; e < 4; ++e) {
            float c_raw = nedo_get_c_slot(cf, e);
            if (c_raw <= 0.0f) continue;
            int dx, dy; float kd;
            nedo_edge_offsets(e, s, &dx, &dy, &kd);
            int nlx = lx + dx, nly = ly + dy;
            if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
            int qidx = base + nly * NEDO_PAD_W + nlx;
            float sq = __ldg(&ss[qidx]);
            float mpq = nedo38_denom(sp, sq, cm);
            if (cm == 1 && mpq <= 1.0f) continue;
            float g_c = nedo_get_c_slot(gf, e);
            float dgs = -g_c * c_raw / (mpq * mpq);
            if (sp > sq) atomicAdd(&gs[idx], dgs);
            else if (sq > sp) atomicAdd(&gs[qidx], dgs);
            else { atomicAdd(&gs[idx], 0.5f * dgs); atomicAdd(&gs[qidx], 0.5f * dgs); }
        }
    };
    if (!spec_only) accum_lobe(s_d, cap_d, g_cd, t_cd_raw, t_sd, g_sd);
    accum_lobe(s_s, cap_s, g_cs, t_cs_raw, t_ss, g_ss);
    if (!spec_only && do_dir && g_cr && t_cr_raw && t_sr && g_sr) {
        accum_lobe(1, cap_d, g_cr, t_cr_raw, t_sr, g_sr);
    }
}

extern "C" __global__ void nedo38_train_bwd_edges_kernel(
    const float*  __restrict__ params,
    const int*    __restrict__ tile_xy,
    const uint4*  __restrict__ t_gb,
    const float4* __restrict__ t_meta,
    const half2*  __restrict__ t_var,
    const float*  __restrict__ t_h,
    const float4* __restrict__ t_cd_raw,
    const float4* __restrict__ t_cs_raw,
    const float4* __restrict__ t_cr_raw,
    const float4* __restrict__ t_dz_d,
    const float4* __restrict__ t_dz_s,
    const float4* __restrict__ t_dz_r,
    const float*  __restrict__ t_sd,
    const float*  __restrict__ t_ss,
    const float*  __restrict__ t_sr,
    const float4* __restrict__ g_cd,
    const float4* __restrict__ g_cs,
    const float4* __restrict__ g_cr,
    const float*  __restrict__ g_sd,
    const float*  __restrict__ g_ss,
    const float*  __restrict__ g_sr,
    float* __restrict__ g_h,
    float* __restrict__ g_params,
    int n_tiles, int pass_k, int s_d, int s_s, int node_mode, int cap_d, int cap_s, int spec_only,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ float s_ge[NEDO_OUT_DIM * (2 * NEDO_MAX_HD + NEDO_E_DIM) + NEDO_OUT_DIM];
    NedoLayout L = nedo_get_layout(node_mode);
    int n_ge = NEDO_OUT_DIM * L.edge_in + NEDO_OUT_DIM;
    for (int i = threadIdx.x; i < n_ge; i += blockDim.x) s_ge[i] = 0.0f;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_tiles * NEDO_PAD_AREA) {
        uint4 gbp = __ldg(&t_gb[idx]);
        if (__uint_as_float(gbp.x) >= 0.0f) {
            int t = idx / NEDO_PAD_AREA;
            int rem = idx - t * NEDO_PAD_AREA;
            int ly = rem / NEDO_PAD_W;
            int lx = rem - ly * NEDO_PAD_W;
            int base = t * NEDO_PAD_AREA;
            int tx0 = __ldg(&tile_xy[t * 2 + 0]) - NEDO_TILE_HALO;
            int ty0 = __ldg(&tile_xy[t * 2 + 1]) - NEDO_TILE_HALO;
            int gx = tx0 + lx, gy = ty0 + ly;
            float4 metap = __ldg(&t_meta[idx]);
            float2 varp = __half22float2(__ldg(&t_var[idx]));
            const float* hp = t_h + (size_t)idx * L.hd;

            auto bwd_lobe = [&](int lobe, int s, int cm, const float4* c_raw_b, const float4* dz_b, const float* s_b, const float4* gc_b, const float* gs_b) {
                float gamma = nedo38_gamma(cm);
                float4 cf = __ldg(&c_raw_b[idx]);
                float4 dzf = __ldg(&dz_b[idx]);
                float4 gcf = __ldg(&gc_b[idx]);
                float sp = (cm >= 1 && s_b) ? __ldg(&s_b[idx]) : 0.0f;
                float gsp = (cm >= 1 && gs_b) ? __ldg(&gs_b[idx]) : 0.0f;
                const float* we = params + L.off_we + lobe * L.edge_in;
                float* s_we = s_ge + lobe * L.edge_in;
                float* s_be = s_ge + NEDO_OUT_DIM * L.edge_in + lobe;

                for (int e = 0; e < 4; ++e) {
                    float c_raw = nedo_get_c_slot(cf, e);
                    if (c_raw <= 0.0f) continue;
                    int dx, dy; float kd;
                    nedo_edge_offsets(e, s, &dx, &dy, &kd);
                    int nlx = lx + dx, nly = ly + dy;
                    if (nlx < 0 || nlx >= NEDO_PAD_W || nly < 0 || nly >= NEDO_PAD_W) continue;
                    int qidx = base + nly * NEDO_PAD_W + nlx;
                    float g_cr = nedo_get_c_slot(gcf, e);
                    if (cm >= 1 && s_b && gs_b) {
                        float sq = __ldg(&s_b[qidx]);
                        float mpq = nedo38_denom(sp, sq, cm);
                        g_cr = g_cr / mpq + gsp + __ldg(&gs_b[qidx]);
                    }
                    float raw_dz = nedo_get_c_slot(dzf, e);
                    if (raw_dz <= -6.0f || raw_dz >= 6.0f) continue;
                    float g_dz = g_cr * c_raw * (1.0f - c_raw / gamma);
                    if (fabsf(g_dz) < 1e-18f) continue;

                    float epq[NEDO_E_DIM], z_ana; int val;
                    nedo38_edge_features_and_anchor(gx, gy, gbp, metap, varp, gx + dx, gy + dy, __ldg(&t_gb[qidx]), __ldg(&t_meta[qidx]), __half22float2(__ldg(&t_var[qidx])), pass_k, lobe, s, kd, cm, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy, epq, &z_ana, &val);
                    if (!val) continue;
                    const float* hq = t_h + (size_t)qidx * L.hd;
                    atomicAdd(s_be, g_dz);
                    for (int i = 0; i < L.hd; ++i) {
                        float diff = hp[i] - hq[i];
                        float ad = fabsf(diff);
                        float av = 0.5f * (hp[i] + hq[i]);
                        atomicAdd(&s_we[i], g_dz * ad);
                        atomicAdd(&s_we[L.hd + i], g_dz * av);
                        float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                        atomicAdd(&g_h[(size_t)idx * L.hd + i], g_dz * (we[i] * sgn + we[L.hd + i] * 0.5f));
                        atomicAdd(&g_h[(size_t)qidx * L.hd + i], g_dz * (-we[i] * sgn + we[L.hd + i] * 0.5f));
                    }
                    for (int i = 0; i < NEDO_E_DIM; ++i) {
                        atomicAdd(&s_we[2 * L.hd + i], g_dz * epq[i]);
                    }
                }
            };
            if (!spec_only) bwd_lobe(0, s_d, cap_d, t_cd_raw, t_dz_d, t_sd, g_cd, g_sd);
            bwd_lobe(1, s_s, cap_s, t_cs_raw, t_dz_s, t_ss, g_cs, g_ss);
            if (!spec_only && pass_k == 0 && t_cr_raw && t_dz_r && g_cr) {
                bwd_lobe(2, 1, cap_d, t_cr_raw, t_dz_r, t_sr, g_cr, g_sr);
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n_ge; i += blockDim.x) {
        if (s_ge[i] != 0.0f) atomicAdd(&g_params[L.off_we + i], s_ge[i]);
    }
}

__device__ __forceinline__ float nedo38_silu_fast(float x) {
    float xc = fminf(fmaxf(x, -16.0f), 16.0f);
    return x / (1.0f + __expf(-xc));
}

// Fused R^(0) extraction + var_hist[cur] update + optional vectorized H8 (16->24->24->8) node embed!
// Eliminates WMMA register/SMEM pressure and removes 1 full-screen 921K-px launch + 16MB redundant reads.
template<int DO_EMB>
__device__ __forceinline__ void nedo38_prep_embed_impl(
    const float*  __restrict__ params,
    const float4* __restrict__ diff_hist,
    const float4* __restrict__ spec_hist,
    const float4* __restrict__ dir_hist,
    const float4* __restrict__ diff_cur,
    const float4* __restrict__ spec_cur,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ chat_d,
    const float4* __restrict__ chat_s,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2*  __restrict__ var_hist_prev,
    half2* __restrict__ var_hist_cur,
    NedoHalf4* __restrict__ r_d_out,
    NedoHalf4* __restrict__ r_s_out,
    NedoHalf4* __restrict__ r_r_out,
    half* __restrict__ h_out,
    int W, int H
) {
    __shared__ float s_p[1208];
    if (DO_EMB) {
        for (int i = threadIdx.x; i < 1208; i += blockDim.x) s_p[i] = __ldg(&params[i]);
        __syncthreads();
    }
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gb = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gb.x) < 0.0f) {
        NedoHalf4 z = nedo_f3_to_h4(0.0f, 0.0f, 0.0f);
        r_d_out[pix] = z; r_s_out[pix] = z; r_r_out[pix] = z;
        var_hist_cur[pix] = __floats2half2_rn(0.0f, 0.0f);
        if (DO_EMB) {
            *reinterpret_cast<uint4*>(h_out + (size_t)pix * 8) = make_uint4(0U, 0U, 0U, 0U);
        }
        return;
    }
    float4 dh = __ldg(&diff_hist[pix]);
    float4 sh = __ldg(&spec_hist[pix]);
    float4 rh = __ldg(&dir_hist[pix]);
    float4 cd = __ldg(&chat_d[pix]);
    float4 cs = __ldg(&chat_s[pix]);
    r_d_out[pix] = nedo_f3_to_h4(dh.x - cd.x, dh.y - cd.y, dh.z - cd.z);
    r_s_out[pix] = nedo_f3_to_h4(sh.x - cs.x, sh.y - cs.y, sh.z - cs.z);
    r_r_out[pix] = nedo_f3_to_h4(rh.x, rh.y, rh.z);

    float4 dc = __ldg(&diff_cur[pix]);
    float4 sc = __ldg(&spec_cur[pix]);
    float4 dpw = __ldg(&diff_prev_w[pix]);
    float4 spw = __ldg(&spec_prev_w[pix]);
    half2 vh_p = __ldg(&var_hist_prev[pix]);
    float2 vp = __half22float2(vh_p);
    float dd_l = nedo_luma3(dc.x - dpw.x, dc.y - dpw.y, dc.z - dpw.z);
    float ds_l = nedo_luma3(sc.x - spw.x, sc.y - spw.y, sc.z - spw.z);
    float vd_n = fminf(dd_l * dd_l, 100.0f);
    float vs_n = fminf(ds_l * ds_l, 100.0f);
    float vd_out = (dpw.w < 0.05f) ? vd_n : (0.85f * fmaxf(vp.x, 0.0f) + 0.15f * vd_n);
    float vs_out = (spw.w < 0.05f) ? vs_n : (0.85f * fmaxf(vp.y, 0.0f) + 0.15f * vs_n);
    var_hist_cur[pix] = __floats2half2_rn(fminf(vd_out, 100.0f), fminf(vs_out, 100.0f));

    if (DO_EMB) {
        float4 meta = __ldg(&meta_prev_w[pix]);
        float3 n = nedo_unpack_oct16(gb.y);
        float2 rh2 = __half22float2(*reinterpret_cast<const half2*>(&gb.z));
        float x[16];
        x[0] = n.x; x[1] = n.y; x[2] = n.z;
        x[3] = __logf(1.0f + fmaxf(__uint_as_float(gb.x), 0.0f)) * 0.25f;
        x[4] = rh2.x;
        x[5] = __logf(1.0f + fmaxf(rh2.y, 0.0f)) * 0.25f;
        x[6] = __logf(1.0f + fmaxf(meta.z, 0.0f)) * 0.25f;
        x[7] = __logf(1.0f + fmaxf(meta.w, 0.0f)) * 0.25f;
        x[8] = __logf(1.0f + fmaxf(vp.x, 0.0f)) * 0.25f;
        x[9] = __logf(1.0f + fmaxf(vp.y, 0.0f)) * 0.25f;
        x[10] = fminf(fmaxf(meta.x * (1.0f / 12.0f), 0.0f), 1.0f);
        x[11] = fminf(fmaxf(meta.y * (1.0f / 16.0f), 0.0f), 1.0f);
        x[12] = 1.0f / 7.0f;
        x[13] = 0.0f; x[14] = 0.0f; x[15] = 0.0f;

        float a0[24], a1[24];
        #pragma unroll
        for (int i = 0; i < 24; ++i) {
            float s = s_p[384 + i];
            #pragma unroll
            for (int j = 0; j < 16; ++j) s += s_p[i * 16 + j] * x[j];
            a0[i] = nedo38_silu_fast(s);
        }
        #pragma unroll
        for (int i = 0; i < 24; ++i) {
            float s = s_p[984 + i];
            #pragma unroll
            for (int j = 0; j < 24; ++j) s += s_p[408 + i * 24 + j] * a0[j];
            a1[i] = nedo38_silu_fast(s);
        }
        half2 h2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float s0 = s_p[1200 + 2 * i];
            float s1 = s_p[1200 + 2 * i + 1];
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                float av = a1[j];
                s0 += s_p[1008 + (2 * i) * 24 + j] * av;
                s1 += s_p[1008 + (2 * i + 1) * 24 + j] * av;
            }
            h2[i] = __floats2half2_rn(s0, s1);
        }
        uint4 pack;
        pack.x = *reinterpret_cast<unsigned int*>(&h2[0]);
        pack.y = *reinterpret_cast<unsigned int*>(&h2[1]);
        pack.z = *reinterpret_cast<unsigned int*>(&h2[2]);
        pack.w = *reinterpret_cast<unsigned int*>(&h2[3]);
        *reinterpret_cast<uint4*>(h_out + (size_t)pix * 8) = pack;
    }
}

extern "C" __global__ void nedo38_prep_r0_only_kernel(
    const float* __restrict__ params,
    const float4* __restrict__ diff_hist, const float4* __restrict__ spec_hist, const float4* __restrict__ dir_hist,
    const float4* __restrict__ diff_cur, const float4* __restrict__ spec_cur,
    const float4* __restrict__ diff_prev_w, const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ chat_d, const float4* __restrict__ chat_s,
    const uint4* __restrict__ pack_gb, const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev, half2* __restrict__ var_hist_cur,
    NedoHalf4* __restrict__ r_d_out, NedoHalf4* __restrict__ r_s_out, NedoHalf4* __restrict__ r_r_out,
    half* __restrict__ h_out, int W, int H
) {
    nedo38_prep_embed_impl<0>(params, diff_hist, spec_hist, dir_hist, diff_cur, spec_cur, diff_prev_w, spec_prev_w, chat_d, chat_s, pack_gb, meta_prev_w, var_hist_prev, var_hist_cur, r_d_out, r_s_out, r_r_out, h_out, W, H);
}

extern "C" __global__ void nedo38_prep_and_h8_embed_kernel(
    const float* __restrict__ params,
    const float4* __restrict__ diff_hist, const float4* __restrict__ spec_hist, const float4* __restrict__ dir_hist,
    const float4* __restrict__ diff_cur, const float4* __restrict__ spec_cur,
    const float4* __restrict__ diff_prev_w, const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ chat_d, const float4* __restrict__ chat_s,
    const uint4* __restrict__ pack_gb, const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev, half2* __restrict__ var_hist_cur,
    NedoHalf4* __restrict__ r_d_out, NedoHalf4* __restrict__ r_s_out, NedoHalf4* __restrict__ r_r_out,
    half* __restrict__ h_out, int W, int H
) {
    nedo38_prep_embed_impl<1>(params, diff_hist, spec_hist, dir_hist, diff_cur, spec_cur, diff_prev_w, spec_prev_w, chat_d, chat_s, pack_gb, meta_prev_w, var_hist_prev, var_hist_cur, r_d_out, r_s_out, r_r_out, h_out, W, H);
}

// ---------- exp_038 Fast Runtime Kernels (HD=8 / node_mode=2, lobe_mode in {0, 1}, cap in {0, 2}) ----------

template<int FROZEN>
__device__ __forceinline__ void nedo38_inline_eval_lobe_h8(
    int xp, int yp, float tp, float3 np, float rp, float htp, unsigned int midp, float3 ptp, float2 mp, float2 vp, const half* __restrict__ hp,
    int xq, int yq, uint4 gbq, float2 mq, float2 vq, const half* __restrict__ hq,
    int pass_k, int stride, float kd, int lobe_mode, int cap_d, int cap_s,
    const float* __restrict__ s_we, const float* __restrict__ s_be,
    int W, int H, float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy,
    int do_d, int do_s, int do_r,
    float* w_d_out, float* c_s_out, float* w_r_out
) {
    *w_d_out = 0.0f; *c_s_out = 0.0f; *w_r_out = 0.0f;
    float tq = __uint_as_float(gbq.x);
    if (tq < 0.0f) return;
    float3 nq = nedo_unpack_oct16(gbq.y);
    float nd = fmaxf(fminf(np.x * nq.x + np.y * nq.y + np.z * nq.z, 1.0f), 0.0f);
    float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
    float rq = rhq.x, htq = rhq.y;
    bool same_m = (midp == gbq.w);
    float r_mean = 0.5f * (rp + rq);
    float dr = fabsf(rp - rq);

    // Early geometric rejection BEFORE reconstruct_rel_pos() (matches H9 speed!)
    bool cand_d = do_d && (nd >= 0.72f);
    bool cand_r = do_r && (pass_k == 0 && same_m && nd >= 0.85f);
    bool cand_s = false, is_mir = false, bumpy = true;
    if (do_s && same_m) {
        bool act = (pass_k == 0) || (pass_k == 1 && rp >= 0.12f && rq >= 0.12f) || (pass_k == 2 && rp >= 0.22f && rq >= 0.22f);
        if (act) {
            is_mir = (pass_k == 0) && (r_mean < 0.055f);
            bumpy = (pass_k == 2) ? true : (!is_mir && r_mean >= 0.14f);
            float nd_min = is_mir ? 0.96f : (bumpy ? 0.68f : 0.88f);
            float dr_tol = is_mir ? 0.02f : (bumpy ? (0.05f + 0.12f * r_mean) : 0.04f);
            bool ok_ht = true;
            if (is_mir && (htp > 0.02f || htq > 0.02f)) {
                ok_ht = (htp > 0.02f && htq > 0.02f && fabsf(htp - htq) <= fmaxf(0.18f * fmaxf(htp, htq), 0.20f));
            }
            cand_s = (nd >= nd_min && dr <= dr_tol && ok_ht);
        }
    }
    if (!cand_d && !cand_s && !cand_r) return;

    float3 ptq = nedo_reconstruct_rel_pos(xq, yq, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float vx = ptq.x - ptp.x, vy = ptq.y - ptp.y, vz = ptq.z - ptp.z;
    float dp_p = fabsf(vx * np.x + vy * np.y + vz * np.z);
    float dp_sym = (lobe_mode == 1 && !cand_s) ? dp_p : fmaxf(dp_p, fabsf(vx * nq.x + vy * nq.y + vz * nq.z));
    float t_ref_d = (lobe_mode == 1) ? tp : fmaxf(0.5f * (tp + tq), 0.0f);
    float t_sym = fmaxf(0.5f * (tp + tq), 0.0f);

    float pd_mul = (pass_k == 0) ? 1.25f : ((pass_k == 1) ? 1.75f : 2.75f);
    float sigma_pd = fmaxf(0.045f * t_ref_d, 0.018f) * pd_mul;
    float sigma_ps = fmaxf(0.030f * t_sym, 0.012f);
    float sigma_pr = fmaxf(0.022f * t_ref_d, 0.009f);

    float dp_d_chk = (lobe_mode == 1) ? dp_p : dp_sym;
    bool vd = cand_d && (dp_d_chk <= sigma_pd * 4.0f);
    bool vr = cand_r && (dp_d_chk <= sigma_pr * 3.5f);
    float dp_tol = is_mir ? (sigma_ps * 2.0f) : (bumpy ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));
    bool vs = cand_s && (dp_sym <= dp_tol);
    if (!vd && !vs && !vr) return;

    // Exact H9 row-normalized diffuse/direct shortcut when lobe_mode == 1 (ZERO h dot products!)
    if (lobe_mode == 1) {
        if (vd) {
            float k_mul = (pass_k == 2) ? 0.5f : 1.0f;
            *w_d_out = k_mul * kd * nedo_pow64(nd) * __expf(-dp_p / sigma_pd) * (same_m ? 1.0f : 0.35f);
        }
        if (vr) {
            *w_r_out = 0.225f * nedo_pow128(nd) * __expf(-dp_p / sigma_pr);
        }
        if (!vs) return;
    }

    bool need_nn = !FROZEN && (vs || (lobe_mode == 0 && (vd || vr)));
    float h_part[3] = {0.0f, 0.0f, 0.0f};
    if (need_nn) {
        const int ein = 24;
        float e0 = nd, e2 = same_m ? 1.0f : 0.0f, e3 = r_mean, e4 = dr;
        float e5 = __logf(1.0f + 0.5f * (fabsf(mp.x - mq.x) + fabsf(mp.y - mq.y))) * 0.25f;
        float e6 = __logf(1.0f + 0.25f * (fmaxf(vp.x, 0.0f) + fmaxf(vq.x, 0.0f) + fmaxf(vp.y, 0.0f) + fmaxf(vq.y, 0.0f))) * 0.25f;
        float e7 = (float)stride * (1.0f / 7.0f);
        bool nn_d = (lobe_mode == 0) && vd;
        bool nn_r = (lobe_mode == 0) && vr;
        const float* wd = s_we;
        const float* ws = s_we + ein;
        const float* wr = s_we + 2 * ein;
        float sd_h = nn_d ? s_be[0] : 0.0f;
        float ss_h = vs   ? s_be[1] : 0.0f;
        float sr_h = nn_r ? s_be[2] : 0.0f;
        // Vectorized half2 dot products (safe for both __shared__ and global memory!)
        const uint4 hpu = *reinterpret_cast<const uint4*>(hp);
        const uint4 hqu = *reinterpret_cast<const uint4*>(hq);
        const half2 hp2[4] = {
            *reinterpret_cast<const half2*>(&hpu.x),
            *reinterpret_cast<const half2*>(&hpu.y),
            *reinterpret_cast<const half2*>(&hpu.z),
            *reinterpret_cast<const half2*>(&hpu.w),
        };
        const half2 hq2[4] = {
            *reinterpret_cast<const half2*>(&hqu.x),
            *reinterpret_cast<const half2*>(&hqu.y),
            *reinterpret_cast<const half2*>(&hqu.z),
            *reinterpret_cast<const half2*>(&hqu.w),
        };
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float2 vf = __half22float2(hp2[g]);
            float2 wf = __half22float2(hq2[g]);
            float ad0 = fabsf(vf.x - wf.x), av0 = 0.5f * (vf.x + wf.x);
            float ad1 = fabsf(vf.y - wf.y), av1 = 0.5f * (vf.y + wf.y);
            int i0 = 2 * g, i1 = 2 * g + 1;
            if (nn_d) sd_h += wd[i0]*ad0 + wd[i1]*ad1 + wd[8+i0]*av0 + wd[8+i1]*av1;
            if (vs)   ss_h += ws[i0]*ad0 + ws[i1]*ad1 + ws[8+i0]*av0 + ws[8+i1]*av1;
            if (nn_r) sr_h += wr[i0]*ad0 + wr[i1]*ad1 + wr[8+i0]*av0 + wr[8+i1]*av1;
        }
        if (nn_d) {
            float e1 = fminf(dp_sym / fmaxf(sigma_pd, 1e-4f), 8.0f) * 0.25f;
            h_part[0] = sd_h + wd[16]*e0 + wd[17]*e1 + wd[18]*e2 + wd[19]*e3 + wd[20]*e4 + wd[21]*e5 + wd[22]*e6 + wd[23]*e7;
        }
        if (vs) {
            float e1 = fminf(dp_sym / fmaxf(sigma_ps, 1e-4f), 8.0f) * 0.25f;
            h_part[1] = ss_h + ws[16]*e0 + ws[17]*e1 + ws[18]*e2 + ws[19]*e3 + ws[20]*e4 + ws[21]*e5 + ws[22]*e6 + ws[23]*e7;
        }
        if (nn_r) {
            float e1 = fminf(dp_sym / fmaxf(sigma_pr, 1e-4f), 8.0f) * 0.25f;
            h_part[2] = sr_h + wr[16]*e0 + wr[17]*e1 + wr[18]*e2 + wr[19]*e3 + wr[20]*e4 + wr[21]*e5 + wr[22]*e6 + wr[23]*e7;
        }
    }
    if (lobe_mode == 0) {
        float gd = nedo38_gamma(cap_d);
        if (vd) {
            float w0 = ((pass_k == 2) ? 0.5f : 1.0f) * kd * nedo_pow64(nd) * __expf(-dp_sym / sigma_pd) * (same_m ? 1.0f : 0.35f);
            *w_d_out = gd * (FROZEN ? nedo38_sig_logit_add(w0, 0.0f, cap_d) : nedo38_sig_logit_add(w0, h_part[0], cap_d));
        }
        if (vr) {
            float w0 = 0.225f * nedo_pow128(nd) * __expf(-dp_sym / sigma_pr);
            *w_r_out = gd * (FROZEN ? nedo38_sig_logit_add(w0, 0.0f, cap_d) : nedo38_sig_logit_add(w0, h_part[2], cap_d));
        }
    }
    if (vs) {
        float gs = nedo38_gamma(cap_s);
        float nd_p = is_mir ? nedo_pow128(nd) : (bumpy ? nedo_pow16(nd) : nedo_pow128(nd));
        float dr_sig = is_mir ? 0.015f : (bumpy ? 0.05f : 0.03f);
        float k_mul = (pass_k == 0) ? 1.0f : ((pass_k == 1) ? 0.80f : 0.55f);
        float w0 = k_mul * kd * nd_p * __expf(-dp_sym / sigma_ps - dr / dr_sig);
        *c_s_out = gs * (FROZEN ? nedo38_sig_logit_add(w0, 0.0f, cap_s) : nedo38_sig_logit_add(w0, h_part[1], cap_s));
    }
}

template<int FROZEN>
__device__ __forceinline__ void nedo38_fused_k0_impl(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in,
    const NedoHalf4* __restrict__ rs_in,
    const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out,
    NedoHalf4* __restrict__ rs_out,
    NedoHalf4* __restrict__ rr_out,
    int W, int H, int lobe_mode, int cap_d, int cap_s,
    const half* __restrict__ s_d_sum,
    const half* __restrict__ s_s_sum,
    const half* __restrict__ s_r_sum,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ float s_we[72];
    __shared__ float s_be[3];
    __shared__ uint4 s_gb[18 * 18];
    __shared__ half2 s_met[18 * 18];
    __shared__ half2 s_var[18 * 18];
    __shared__ NedoHalf4 s_d[18 * 18];
    __shared__ NedoHalf4 s_s[18 * 18];
    __shared__ NedoHalf4 s_r[18 * 18];
    __shared__ half s_h[18 * 18 * 8];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;
    if (!FROZEN) {
        if (tid < 72) s_we[tid] = __ldg(&params[1208 + tid]);
        if (tid < 3) s_be[tid] = __ldg(&params[1280 + tid]);
    }
    for (int i = tid; i < 18 * 18; i += 256) {
        int ty = i / 18, tx = i - ty * 18;
        int gx = bx + tx - 1, gy = by + ty - 1;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int p = gy * W + gx;
            uint4 gb = __ldg(&pack_gb[p]);
            s_gb[i] = gb;
            if (__uint_as_float(gb.x) >= 0.0f) {
                s_d[i] = nedo_ldg_h4(&rd_in[p]);
                s_s[i] = nedo_ldg_h4(&rs_in[p]);
                s_r[i] = nedo_ldg_h4(&rr_in[p]);
                if (!FROZEN) {
                    float4 m = __ldg(&meta_prev_w[p]);
                    s_met[i] = __floats2half2_rn(m.z, m.w);
                    s_var[i] = __ldg(&var_hist_prev[p]);
                    uint4 hv = __ldg(reinterpret_cast<const uint4*>(h_in + (size_t)p * 8));
                    *reinterpret_cast<uint4*>(&s_h[i * 8]) = hv;
                }
            } else {
                NedoHalf4 z = nedo_f3_to_h4(0, 0, 0);
                s_d[i] = z; s_s[i] = z; s_r[i] = z;
                s_met[i] = __floats2half2_rn(0, 0); s_var[i] = __floats2half2_rn(0, 0);
            }
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        }
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 1) * 18 + ((int)threadIdx.x + 1);
    uint4 gbp = s_gb[si];
    if (__uint_as_float(gbp.x) < 0.0f) {
        NedoHalf4 z = nedo_f3_to_h4(0, 0, 0);
        rd_out[pix] = z; rs_out[pix] = z; rr_out[pix] = z;
        return;
    }
    float3 rp_d = nedo_h4_to_f3(s_d[si]);
    float3 rp_s = nedo_h4_to_f3(s_s[si]);
    float3 rp_r = nedo_h4_to_f3(s_r[si]);
    float3 ad = rp_d, as_ = rp_s, ar = rp_r;
    float d_ws = 1.0f, r_ws = 1.0f;
    float tp = __uint_as_float(gbp.x);
    float3 np = nedo_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = nedo_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float2 mp = !FROZEN ? __half22float2(s_met[si]) : make_float2(0.0f, 0.0f);
    float2 vp = !FROZEN ? __half22float2(s_var[si]) : make_float2(0.0f, 0.0f);
    float sp_d = (lobe_mode == 0 && cap_d >= 1 && s_d_sum) ? __half2float(__ldg(&s_d_sum[pix])) : 0.0f;
    float sp_s = (cap_s >= 1 && s_s_sum) ? __half2float(__ldg(&s_s_sum[pix])) : 0.0f;
    float sp_r = (lobe_mode == 0 && cap_d >= 1 && s_r_sum) ? __half2float(__ldg(&s_r_sum[pix])) : 0.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xq = x + dx, yq = y + dy;
            if (xq < 0 || xq >= W || yq < 0 || yq >= H) continue;
            int qi = si + dy * 18 + dx;
            uint4 gbq = s_gb[qi];
            if (__uint_as_float(gbq.x) < 0.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float2 mq = !FROZEN ? __half22float2(s_met[qi]) : make_float2(0.0f, 0.0f);
            float2 vq = !FROZEN ? __half22float2(s_var[qi]) : make_float2(0.0f, 0.0f);
            int qp = yq * W + xq;
            float wd, cs, wr;
            nedo38_inline_eval_lobe_h8<FROZEN>(
                x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, &s_h[si * 8],
                xq, yq, gbq, mq, vq, &s_h[qi * 8],
                0, 1, kd, lobe_mode, cap_d, cap_s, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                1, 1, 1, &wd, &cs, &wr
            );
            if (wd > 0.0f) {
                float3 rq = nedo_h4_to_f3(s_d[qi]);
                if (lobe_mode == 1) {
                    ad.x += wd * rq.x; ad.y += wd * rq.y; ad.z += wd * rq.z; d_ws += wd;
                } else {
                    float cd = (cap_d >= 1 && s_d_sum) ? (wd / nedo38_denom(sp_d, __half2float(__ldg(&s_d_sum[qp])), cap_d)) : wd;
                    ad.x += cd * (rq.x - rp_d.x); ad.y += cd * (rq.y - rp_d.y); ad.z += cd * (rq.z - rp_d.z);
                }
            }
            if (cs > 0.0f) {
                float cs_n = (cap_s >= 1 && s_s_sum) ? (cs / nedo38_denom(sp_s, __half2float(__ldg(&s_s_sum[qp])), cap_s)) : cs;
                float3 rq = nedo_h4_to_f3(s_s[qi]);
                as_.x += cs_n * (rq.x - rp_s.x); as_.y += cs_n * (rq.y - rp_s.y); as_.z += cs_n * (rq.z - rp_s.z);
            }
            if (wr > 0.0f) {
                float3 rq = nedo_h4_to_f3(s_r[qi]);
                if (lobe_mode == 1) {
                    ar.x += wr * rq.x; ar.y += wr * rq.y; ar.z += wr * rq.z; r_ws += wr;
                } else {
                    float cr = (cap_d >= 1 && s_r_sum) ? (wr / nedo38_denom(sp_r, __half2float(__ldg(&s_r_sum[qp])), cap_d)) : wr;
                    ar.x += cr * (rq.x - rp_r.x); ar.y += cr * (rq.y - rp_r.y); ar.z += cr * (rq.z - rp_r.z);
                }
            }
        }
    }
    if (lobe_mode == 1) {
        float idw = 1.0f / fmaxf(d_ws, 1e-8f);
        float irw = 1.0f / fmaxf(r_ws, 1e-8f);
        ad.x *= idw; ad.y *= idw; ad.z *= idw;
        ar.x *= irw; ar.y *= irw; ar.z *= irw;
    }
    rd_out[pix] = nedo_f3_to_h4(ad.x, ad.y, ad.z);
    rs_out[pix] = nedo_f3_to_h4(as_.x, as_.y, as_.z);
    rr_out[pix] = nedo_f3_to_h4(ar.x, ar.y, ar.z);
}

extern "C" __global__ void nedo38_fused_k0_h8_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in, const NedoHalf4* __restrict__ rs_in, const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out, NedoHalf4* __restrict__ rs_out, NedoHalf4* __restrict__ rr_out,
    int W, int H, int lobe_mode, int cap_d, int cap_s,
    const half* __restrict__ s_d_sum, const half* __restrict__ s_s_sum, const half* __restrict__ s_r_sum,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    nedo38_fused_k0_impl<0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, rr_out, W, H, lobe_mode, cap_d, cap_s, s_d_sum, s_s_sum, s_r_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
}

extern "C" __global__ void nedo38_fused_k0_frozen_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in, const NedoHalf4* __restrict__ rs_in, const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out, NedoHalf4* __restrict__ rs_out, NedoHalf4* __restrict__ rr_out,
    int W, int H, int lobe_mode, int cap_d, int cap_s,
    const half* __restrict__ s_d_sum, const half* __restrict__ s_s_sum, const half* __restrict__ s_r_sum,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    nedo38_fused_k0_impl<1>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, rr_out, W, H, lobe_mode, cap_d, cap_s, s_d_sum, s_s_sum, s_r_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
}

template<int FROZEN>
__device__ __forceinline__ void nedo38_fused_k_impl(
    const float* __restrict__ params,
    const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w,
    const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in,
    const NedoHalf4* __restrict__ rs_in,
    const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out,
    NedoHalf4* __restrict__ rs_out,
    const float4* __restrict__ vol_in,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    int W, int H, int pass_k, int s_d, int s_s, int lobe_mode, int cap_d, int cap_s, int do_comp,
    const half* __restrict__ s_d_sum,
    const half* __restrict__ s_s_sum,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ float s_we[72];
    __shared__ float s_be[3];
    if (!FROZEN) {
        if (threadIdx.x < 72) s_we[threadIdx.x] = __ldg(&params[1208 + threadIdx.x]);
        if (threadIdx.x < 3) s_be[threadIdx.x] = __ldg(&params[1280 + threadIdx.x]);
        __syncthreads();
    }
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbp = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gbp.x) < 0.0f) {
        if (!do_comp) {
            NedoHalf4 z = nedo_f3_to_h4(0, 0, 0);
            rd_out[pix] = z; rs_out[pix] = z;
        } else {
            float4 em = __ldg(&g_emit[pix]);
            out_rgb[pix * 3 + 0] = (isfinite(em.x) && em.x > 0.0f) ? em.x : 0.0f;
            out_rgb[pix * 3 + 1] = (isfinite(em.y) && em.y > 0.0f) ? em.y : 0.0f;
            out_rgb[pix * 3 + 2] = (isfinite(em.z) && em.z > 0.0f) ? em.z : 0.0f;
        }
        return;
    }
    int x = pix % W, y = pix / W;
    float4 m4 = !FROZEN ? __ldg(&meta_prev_w[pix]) : make_float4(0,0,0,0);
    float2 mp = make_float2(m4.z, m4.w);
    float2 vp = !FROZEN ? __half22float2(__ldg(&var_hist_prev[pix])) : make_float2(0,0);
    const half* hp = h_in + (size_t)pix * 8;
    float sp_d = (lobe_mode == 0 && cap_d >= 1 && s_d_sum) ? __half2float(__ldg(&s_d_sum[pix])) : 0.0f;
    float sp_s = (cap_s >= 1 && s_s_sum) ? __half2float(__ldg(&s_s_sum[pix])) : 0.0f;

    float3 rp_d = nedo_h4_to_f3(nedo_ldg_h4(&rd_in[pix]));
    float3 ad = rp_d;
    float d_ws = 1.0f;
    float tp = __uint_as_float(gbp.x);
    float3 np = nedo_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = nedo_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int yq = y + dy * s_d; if (yq < 0 || yq >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int xq = x + dx * s_d; if (xq < 0 || xq >= W) continue;
            int qp = yq * W + xq;
            uint4 gbq = __ldg(&pack_gb[qp]);
            if (__uint_as_float(gbq.x) < 0.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float4 mq4 = (lobe_mode == 0 && !FROZEN) ? __ldg(&meta_prev_w[qp]) : make_float4(0,0,0,0);
            float2 vq = (lobe_mode == 0 && !FROZEN) ? __half22float2(__ldg(&var_hist_prev[qp])) : make_float2(0,0);
            float wd, cs_u, wr_u;
            nedo38_inline_eval_lobe_h8<FROZEN>(
                x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * 8,
                pass_k, s_d, kd, lobe_mode, cap_d, cap_s, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                1, 0, 0, &wd, &cs_u, &wr_u
            );
            if (wd > 0.0f) {
                float3 rq = nedo_h4_to_f3(nedo_ldg_h4(&rd_in[qp]));
                if (lobe_mode == 1) {
                    ad.x += wd * rq.x; ad.y += wd * rq.y; ad.z += wd * rq.z; d_ws += wd;
                } else {
                    float cd = (cap_d >= 1 && s_d_sum) ? (wd / nedo38_denom(sp_d, __half2float(__ldg(&s_d_sum[qp])), cap_d)) : wd;
                    ad.x += cd * (rq.x - rp_d.x); ad.y += cd * (rq.y - rp_d.y); ad.z += cd * (rq.z - rp_d.z);
                }
            }
        }
    }
    if (lobe_mode == 1) {
        float idw = 1.0f / fmaxf(d_ws, 1e-8f);
        ad.x *= idw; ad.y *= idw; ad.z *= idw;
    }

    float3 rp_s = nedo_h4_to_f3(nedo_ldg_h4(&rs_in[pix]));
    float3 as_ = rp_s;
    float r_min = (pass_k == 1) ? 0.12f : 0.22f;
    if (rhp.x >= r_min) {
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yq = y + dy * s_s; if (yq < 0 || yq >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xq = x + dx * s_s; if (xq < 0 || xq >= W) continue;
                int qp = yq * W + xq;
                uint4 gbq = __ldg(&pack_gb[qp]);
                if (__uint_as_float(gbq.x) < 0.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float4 mq4 = !FROZEN ? __ldg(&meta_prev_w[qp]) : make_float4(0,0,0,0);
                float2 vq = !FROZEN ? __half22float2(__ldg(&var_hist_prev[qp])) : make_float2(0,0);
                float wd_u, cs, wr_u;
                nedo38_inline_eval_lobe_h8<FROZEN>(
                    x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                    xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * 8,
                    pass_k, s_s, kd, lobe_mode, cap_d, cap_s, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                    0, 1, 0, &wd_u, &cs, &wr_u
                );
                if (cs > 0.0f) {
                    float cs_n = (cap_s >= 1 && s_s_sum) ? (cs / nedo38_denom(sp_s, __half2float(__ldg(&s_s_sum[qp])), cap_s)) : cs;
                    float3 rq = nedo_h4_to_f3(nedo_ldg_h4(&rs_in[qp]));
                    as_.x += cs_n * (rq.x - rp_s.x); as_.y += cs_n * (rq.y - rp_s.y); as_.z += cs_n * (rq.z - rp_s.z);
                }
            }
        }
    }

    if (!do_comp) {
        rd_out[pix] = nedo_f3_to_h4(ad.x, ad.y, ad.z);
        rs_out[pix] = nedo_f3_to_h4(as_.x, as_.y, as_.z);
    } else {
        float4 em = __ldg(&g_emit[pix]);
        float3 dd = nedo_h4_to_f3(nedo_ldg_h4(&rr_in[pix]));
        float4 cd = __ldg(&chat_d_in[pix]);
        float4 cs = __ldg(&chat_s_in[pix]);
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float dk0 = fmaxf(da.x * da.w, 0.03f), dk1 = fmaxf(da.y * da.w, 0.03f), dk2 = fmaxf(da.z * da.w, 0.03f);
        float sk0 = fmaxf(sa.x * sa.w, 0.03f), sk1 = fmaxf(sa.y * sa.w, 0.03f), sk2 = fmaxf(sa.z * sa.w, 0.03f);
        float r = em.x + fmaxf(ad.x + cd.x + dd.x, 0.0f) * dk0 + fmaxf(as_.x + cs.x, 0.0f) * sk0;
        float g = em.y + fmaxf(ad.y + cd.y + dd.y, 0.0f) * dk1 + fmaxf(as_.y + cs.y, 0.0f) * sk1;
        float b = em.z + fmaxf(ad.z + cd.z + dd.z, 0.0f) * dk2 + fmaxf(as_.z + cs.z, 0.0f) * sk2;
        if (vol_in != nullptr) {
            float4 vv = __ldg(&vol_in[pix]);
            r += fmaxf(vv.x, 0.0f); g += fmaxf(vv.y, 0.0f); b += fmaxf(vv.z, 0.0f);
        }
        out_rgb[pix * 3 + 0] = (isfinite(r) && r > 0.0f) ? r : 0.0f;
        out_rgb[pix * 3 + 1] = (isfinite(g) && g > 0.0f) ? g : 0.0f;
        out_rgb[pix * 3 + 2] = (isfinite(b) && b > 0.0f) ? b : 0.0f;
    }
}

extern "C" __global__ void nedo38_fused_k_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    const NedoHalf4* __restrict__ rd_in, const NedoHalf4* __restrict__ rs_in, const NedoHalf4* __restrict__ rr_in,
    NedoHalf4* __restrict__ rd_out, NedoHalf4* __restrict__ rs_out,
    const float4* __restrict__ vol_in, const float4* __restrict__ g_diff_alb, const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit, const float4* __restrict__ chat_d_in, const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    int W, int H, int pass_k, int s_d, int s_s, int lobe_mode, int cap_d, int cap_s, int frozen_null, int do_comp,
    const half* __restrict__ s_d_sum, const half* __restrict__ s_s_sum,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    if (frozen_null) {
        nedo38_fused_k_impl<1>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, vol_in, g_diff_alb, g_spec_alb, g_emit, chat_d_in, chat_s_in, out_rgb, W, H, pass_k, s_d, s_s, lobe_mode, cap_d, cap_s, do_comp, s_d_sum, s_s_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    } else {
        nedo38_fused_k_impl<0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, rd_in, rs_in, rr_in, rd_out, rs_out, vol_in, g_diff_alb, g_spec_alb, g_emit, chat_d_in, chat_s_in, out_rgb, W, H, pass_k, s_d, s_s, lobe_mode, cap_d, cap_s, do_comp, s_d_sum, s_s_sum, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    }
}

template<int FROZEN>
__device__ __forceinline__ void nedo38_sum_s_impl(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    half* __restrict__ sd_out, half* __restrict__ ss_out, half* __restrict__ sr_out,
    int W, int H, int pass_k, int s_d, int s_s, int lobe_mode, int cap_d, int cap_s, int do_dir,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    __shared__ float s_we[72];
    __shared__ float s_be[3];
    if (!FROZEN) {
        if (threadIdx.x < 72) s_we[threadIdx.x] = __ldg(&params[1208 + threadIdx.x]);
        if (threadIdx.x < 3) s_be[threadIdx.x] = __ldg(&params[1280 + threadIdx.x]);
        __syncthreads();
    }
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    bool need_d = (lobe_mode == 0 && cap_d >= 1);
    bool need_s = (cap_s >= 1);
    bool need_r = (lobe_mode == 0 && cap_d >= 1 && do_dir);
    uint4 gbp = __ldg(&pack_gb[pix]);
    if (__uint_as_float(gbp.x) < 0.0f) {
        if (need_d && sd_out) sd_out[pix] = __float2half(0.0f);
        if (need_s && ss_out) ss_out[pix] = __float2half(0.0f);
        if (need_r && sr_out) sr_out[pix] = __float2half(0.0f);
        return;
    }
    int x = pix % W, y = pix / W;
    float4 m4 = !FROZEN ? __ldg(&meta_prev_w[pix]) : make_float4(0,0,0,0);
    float2 mp = make_float2(m4.z, m4.w);
    float2 vp = !FROZEN ? __half22float2(__ldg(&var_hist_prev[pix])) : make_float2(0,0);
    const half* hp = h_in + (size_t)pix * 8;
    float tp = __uint_as_float(gbp.x);
    float3 np = nedo_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = nedo_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float sd = 0.0f, ss = 0.0f, sr = 0.0f;

    if (need_d || (need_s && do_dir)) {
        int do_s_here = (need_s && do_dir) ? 1 : 0;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yq = y + dy * s_d; if (yq < 0 || yq >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xq = x + dx * s_d; if (xq < 0 || xq >= W) continue;
                int qp = yq * W + xq;
                uint4 gbq = __ldg(&pack_gb[qp]); if (__uint_as_float(gbq.x) < 0.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float4 mq4 = !FROZEN ? __ldg(&meta_prev_w[qp]) : make_float4(0,0,0,0);
                float2 vq = !FROZEN ? __half22float2(__ldg(&var_hist_prev[qp])) : make_float2(0,0);
                float wd, cs, wr;
                nedo38_inline_eval_lobe_h8<FROZEN>(
                    x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                    xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * 8,
                    pass_k, s_d, kd, lobe_mode, cap_d, cap_s, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                    need_d ? 1 : 0, do_s_here, need_r ? 1 : 0, &wd, &cs, &wr
                );
                sd += wd; ss += cs; sr += wr;
            }
        }
    }
    float r_min = (pass_k == 1) ? 0.12f : 0.22f;
    if (need_s && !do_dir && rhp.x >= r_min) {
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int yq = y + dy * s_s; if (yq < 0 || yq >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int xq = x + dx * s_s; if (xq < 0 || xq >= W) continue;
                int qp = yq * W + xq;
                uint4 gbq = __ldg(&pack_gb[qp]); if (__uint_as_float(gbq.x) < 0.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float4 mq4 = !FROZEN ? __ldg(&meta_prev_w[qp]) : make_float4(0,0,0,0);
                float2 vq = !FROZEN ? __half22float2(__ldg(&var_hist_prev[qp])) : make_float2(0,0);
                float wd_u, cs, wr_u;
                nedo38_inline_eval_lobe_h8<FROZEN>(
                    x, y, tp, np, rhp.x, rhp.y, gbp.w, ptp, mp, vp, hp,
                    xq, yq, gbq, make_float2(mq4.z, mq4.w), vq, h_in + (size_t)qp * 8,
                    pass_k, s_s, kd, lobe_mode, cap_d, cap_s, s_we, s_be, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy,
                    0, 1, 0, &wd_u, &cs, &wr_u
                );
                ss += cs;
            }
        }
    }
    if (need_d && sd_out) sd_out[pix] = __float2half(sd);
    if (need_s && ss_out) ss_out[pix] = __float2half(ss);
    if (need_r && sr_out) sr_out[pix] = __float2half(sr);
}

extern "C" __global__ void nedo38_sum_s_kernel(
    const float* __restrict__ params, const uint4* __restrict__ pack_gb,
    const float4* __restrict__ meta_prev_w, const half2* __restrict__ var_hist_prev,
    const half* __restrict__ h_in,
    half* __restrict__ sd_out, half* __restrict__ ss_out, half* __restrict__ sr_out,
    int W, int H, int pass_k, int s_d, int s_s, int lobe_mode, int cap_d, int cap_s, int frozen_null, int do_dir,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz, float jx, float jy
) {
    if (frozen_null) {
        nedo38_sum_s_impl<1>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, sd_out, ss_out, sr_out, W, H, pass_k, s_d, s_s, lobe_mode, cap_d, cap_s, do_dir, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    } else {
        nedo38_sum_s_impl<0>(params, pack_gb, meta_prev_w, var_hist_prev, h_in, sd_out, ss_out, sr_out, W, H, pass_k, s_d, s_s, lobe_mode, cap_d, cap_s, do_dir, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
    }
}
