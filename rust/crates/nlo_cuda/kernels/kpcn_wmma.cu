// KPCN-WMMA (`gi_mode = 19`): Pre-trained Convex Spatiotemporal Kernel-Predicting
// Tensor-Core Reconstructor for real-time neural path-tracing denoising.
//
// Reuses `nrw_pw_wmma_nhwc_kernel`, `nrw_dw3x3_nhwc_kernel`, `nrw_avgpool2x2_nhwc_kernel`,
// `nrw_up2x_concat_nhwc_kernel`, and `nrw_transpose_pw_to_f16_kernel` from `neural_recon_wmma.cu`.
// Total params: 65,648 FP32 (head_pw: 48 -> 128 = 28 full-res PixelShuffle(2) channels + 16 h_curr).
// ZERO additive RGB residuals: 100% convex softmax spatial weights + learned temporal blends.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define KPCN_TOTAL_PARAMS 65648
#define KPCN_IN_PIX_CH 24
#define KPCN_H_CH 16
#define KPCN_IN0_CH 112   // 24*4 + 16
#define KPCN_OUT_CH 28
#define KPCN_HEAD_CH 128  // 28*4 + 16

__device__ __forceinline__ float kpcn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(x, -16.0f), 16.0f)));
}

__device__ __forceinline__ float kpcn_luma3(float r, float g, float b) {
    return 0.2126f * r + 0.7152f * g + 0.0722f * b;
}

__device__ __forceinline__ float kpcn_slog1p(float x) {
    float ax = fabsf(x);
    float y = (ax > 1e-6f) ? __logf(1.0f + ax) : 0.0f;
    return (x >= 0.0f) ? y : -y;
}

__device__ __forceinline__ float kpcn_plog1p(float x) {
    return (x > 1e-6f) ? __logf(1.0f + x) : 0.0f;
}

// ---- exp_036 Packed 16 B/px G-buffer & half4 helpers for 18x18 shared-memory tiled filter ----
struct __align__(8) KpcnHalf4 {
    half2 xy;
    half2 zw;
};

__device__ __forceinline__ KpcnHalf4 kpcn_f3_to_h4(float x, float y, float z) {
    KpcnHalf4 o;
    o.xy = __floats2half2_rn(fminf(fmaxf(x, -60000.0f), 60000.0f), fminf(fmaxf(y, -60000.0f), 60000.0f));
    o.zw = __floats2half2_rn(fminf(fmaxf(z, -60000.0f), 60000.0f), 1.0f);
    return o;
}

__device__ __forceinline__ float3 kpcn_h4_to_f3(KpcnHalf4 v) {
    float2 a = __half22float2(v.xy);
    return make_float3(a.x, a.y, __low2float(v.zw));
}

__device__ __forceinline__ KpcnHalf4 kpcn_ldg_h4(const KpcnHalf4* ptr) {
    uint2 u = __ldg(reinterpret_cast<const uint2*>(ptr));
    return *reinterpret_cast<const KpcnHalf4*>(&u);
}

__device__ __forceinline__ unsigned int kpcn_pack_oct16(float nx, float ny, float nz) {
    float inv_l1 = 1.0f / fmaxf(fabsf(nx) + fabsf(ny) + fabsf(nz), 1e-8f);
    float ox = nx * inv_l1, oy = ny * inv_l1;
    if (nz < 0.0f) {
        float tx = (1.0f - fabsf(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        float ty = (1.0f - fabsf(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
        ox = tx; oy = ty;
    }
    int ix = (int)llroundf(fminf(fmaxf(ox, -1.0f), 1.0f) * 32767.0f) + 32768;
    int iy = (int)llroundf(fminf(fmaxf(oy, -1.0f), 1.0f) * 32767.0f) + 32768;
    return ((unsigned int)(max(0, min(ix, 65535)))) | (((unsigned int)(max(0, min(iy, 65535)))) << 16);
}

__device__ __forceinline__ float3 kpcn_unpack_oct16(unsigned int p) {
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

__device__ __forceinline__ float3 kpcn_reconstruct_rel_pos(
    int x, int y, float t_hit, int W, int H, float jx, float jy,
    float fx, float fy, float fz, float rx, float ry, float rz, float ux, float uy, float uz
) {
    float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
    float dx = fx + rx * u + ux * v;
    float dy = fy + ry * u + uy * v;
    float dz = fz + rz * u + uz * v;
    float il = rsqrtf(fmaxf(dx * dx + dy * dy + dz * dz, 1e-12f)) * t_hit;
    return make_float3(dx * il, dy * il, dz * il);
}

// Exact match to Karis (2013) UE4 EnvBRDFApprox + Turquin MS-GGX factor (exp_035b parity with tlas_trace.cu)
__device__ __forceinline__ void kpcn_env_brdf_sk(
    float3 sa_xyz, float sf, float rough, float ndotv,
    float* sk0, float* sk1, float* sk2
) {
    float nv = fminf(fmaxf(ndotv, 1e-3f), 1.0f);
    float r = fminf(fmaxf(rough, 0.03f), 0.98f);
    float rx = -r + 1.0f;
    float ry = -0.0275f * r + 0.0425f;
    float rz = -0.572f * r + 1.04f;
    float rw =  0.022f * r - 0.04f;
    float a004 = fminf(rx * rx, exp2f(-9.28f * nv)) * rx + ry;
    float brdf_s = fmaxf(-1.04f * a004 + rz, 0.0f);
    float brdf_b = fmaxf( 1.04f * a004 + rw, 0.0f);
    float e_ss = fminf(fmaxf(1.0f - 0.36f * r * (1.0f - 0.45f * nv), 0.38f), 1.0f);
    float ms_k = (1.0f - e_ss) / e_ss;
    float m0 = fminf(1.0f + sa_xyz.x * ms_k, 1.85f);
    float m1 = fminf(1.0f + sa_xyz.y * ms_k, 1.85f);
    float m2 = fminf(1.0f + sa_xyz.z * ms_k, 1.85f);
    *sk0 = fmaxf(sf * (sa_xyz.x * brdf_s + brdf_b) * m0, 0.025f);
    *sk1 = fmaxf(sf * (sa_xyz.y * brdf_s + brdf_b) * m1, 0.025f);
    *sk2 = fmaxf(sf * (sa_xyz.z * brdf_s + brdf_b) * m2, 0.025f);
}

// Exact match to tlas_v5_gi_emit_rays_kernel (C_hat_d, C_hat_s) without duplicating buffers.
__device__ __forceinline__ void kpcn_eval_v5_chat(
    int pix, float t_hit, float rough, float ndotv, int use_envbrdf,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v5_diff_pred_unc,
    const float4* __restrict__ v5_spec_pred_unc,
    const float*  __restrict__ env,
    float3* chat_d_out, float3* chat_s_out
) {
    float fog_t = (env != nullptr) ? __ldg(&env[7]) : 0.0f;
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * t_hit) : 1.0f;
    float4 da = __ldg(&g_diff_alb[pix]);
    float4 sa = __ldg(&g_spec_alb[pix]);
    float wd = da.w, sf = sa.w;
    float3 cd = make_float3(0.0f, 0.0f, 0.0f);
    if (wd > 0.02f && v5_diff_pred_unc != nullptr) {
        float4 pd = __ldg(&v5_diff_pred_unc[pix]);
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        cd = make_float3((pd.x * t_cam) / dk0, (pd.y * t_cam) / dk1, (pd.z * t_cam) / dk2);
    }
    float3 cs = make_float3(0.0f, 0.0f, 0.0f);
    bool is_mirror = (sf > 0.20f && rough < 0.14f);
    if (sf > 0.04f && !is_mirror && v5_spec_pred_unc != nullptr) {
        float4 ps = __ldg(&v5_spec_pred_unc[pix]);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);
        if (use_envbrdf != 0) {
            kpcn_env_brdf_sk(make_float3(sa.x, sa.y, sa.z), sf, rough, ndotv, &sk0, &sk1, &sk2);
        }
        cs = make_float3((ps.x * t_cam) / sk0, (ps.y * t_cam) / sk1, (ps.z * t_cam) / sk2);
    }
    *chat_d_out = cd;
    *chat_s_out = cs;
}

__device__ __forceinline__ float kpcn_read_head_ch(const half* __restrict__ head_nhwc, int W2, int x, int y, int c) {
    int tok = (y >> 1) * W2 + (x >> 1);
    int sub = ((y & 1) << 1) | (x & 1);
    return __half2float(__ldg(&head_nhwc[(size_t)tok * KPCN_HEAD_CH + (c << 2) + sub]));
}

__device__ __forceinline__ unsigned int kpcn_lin_to_srgb_u8(float x) {
    float c = fminf(fmaxf(x, 0.0f), 100.0f);
    float tm = (c * (2.51f * c + 0.03f)) / (c * (2.43f * c + 0.59f) + 0.14f);
    tm = fminf(fmaxf(tm, 0.0f), 1.0f);
    float s = (tm <= 0.0031308f) ? (12.92f * tm) : (1.055f * powf(tm, 1.0f / 2.4f) - 0.055f);
    int q = (int)llroundf(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f);
    return (unsigned int)max(0, min(q, 255));
}

extern "C" __global__ void kpcn_init_random_weights_kernel(float* __restrict__ w, unsigned long long seed) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= KPCN_TOTAL_PARAMS) return;
    unsigned long long z = seed ^ ((unsigned long long)idx * 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    float u = (float)((z >> 40) & 0xFFFFFF) / 16777216.0f;
    w[idx] = (u * 2.0f - 1.0f) * 0.04f;
}

// Pass 1: Temporal reprojection (motion-vector diffuse/direct + virtual-hit specular parallax)
// and anti-firefly rough-spec pre-clamp. Writes warped previous values for BOTH pack & blend.
extern "C" __global__ void kpcn_temporal_reproject_kernel(
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ diff_hist_prev,
    const float4* __restrict__ spec_hist_prev,
    const float4* __restrict__ dir_hist_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float4* __restrict__ diff_cur_clean,
    float4* __restrict__ spec_cur_clean,
    float4* __restrict__ diff_prev_w,    // .w = validity in [0,1]
    float4* __restrict__ spec_prev_w,    // .w = validity in [0,1]
    float4* __restrict__ dir_prev_w,     // .w = validity in [0,1]
    int*    __restrict__ out_warp_d,     // nullable [W*H] nearest prev pix for PyTorch BPTT
    int*    __restrict__ out_warp_s,     // nullable [W*H] nearest prev pix for PyTorch BPTT
    float cx, float cy, float cz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float pjx, float pjy,
    int W, int H, int has_prev,
    const float4* __restrict__ v5_diff_pred_unc,
    const float4* __restrict__ v5_spec_pred_unc,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float*  __restrict__ env,
    const float4* __restrict__ meta_hist_prev, // (.x=h_len_d, .y=h_len_s, .z=g_ema_d, .w=g_ema_s)
    float4* __restrict__ meta_prev_w,
    float4* __restrict__ chat_d_out,
    float4* __restrict__ chat_s_out,
    uint4*  __restrict__ pack_gb_out,
    int split_mode,
    int use_envbrdf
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
        diff_cur_clean[pix] = make_float4(0, 0, 0, 0);
        spec_cur_clean[pix] = make_float4(0, 0, 0, 0);
        diff_prev_w[pix] = make_float4(0, 0, 0, 0);
        spec_prev_w[pix] = make_float4(0, 0, 0, 0);
        dir_prev_w[pix] = make_float4(0, 0, 0, 0);
        if (meta_prev_w != nullptr) meta_prev_w[pix] = make_float4(0, 0, 0, 0);
        if (chat_d_out != nullptr) chat_d_out[pix] = make_float4(0, 0, 0, 0);
        if (chat_s_out != nullptr) chat_s_out[pix] = make_float4(0, 0, 0, 0);
        if (pack_gb_out != nullptr) pack_gb_out[pix] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        if (out_warp_d != nullptr) out_warp_d[pix] = -1;
        if (out_warp_s != nullptr) out_warp_s[pix] = -1;
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = __ldg(&g_norm_r[pix]);
    float rough = nr.w;
    unsigned int mid_c = __ldg(&g_mat_id[pix]);

    // Gentle rough-specular anti-firefly clamp (same safety guard as m17; smooth mirrors untouched!)
    if (rough >= 0.08f) {
        float lum_s = kpcn_luma3(cur_s.x, cur_s.y, cur_s.z);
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
                float4 sq = __ldg(&spec_raw[qp]);
                if (isfinite(sq.x) && isfinite(sq.y) && isfinite(sq.z)) {
                    ns_acc += fmaxf(kpcn_luma3(sq.x, sq.y, sq.z), 0.0f);
                    ns_cnt += 1.0f;
                }
            }
        }
        if (ns_cnt >= 2.0f) {
            // Wide outlier-only cap so sparse p_s < 1 glossy hits are not systematically crushed (exp_034a).
            float cap_l = 16.0f * (ns_acc / ns_cnt) + 6.0f;
            if (lum_s > cap_l) {
                float sc = cap_l / fmaxf(lum_s, 1e-6f);
                cur_s.x *= sc; cur_s.y *= sc; cur_s.z *= sc;
            }
        }
    }
    // No diffuse neighbor-ratio clamp in demodulated irradiance space (exp_034c2):
    // sparse p_d=0.28 hits on dark-albedo pixels (1/dk) get crushed by cap_d=16*mean+6
    // (CrytekSponza e_ratio fell to 0.658 in task-10270). (1,3,7) + N_max=24 handle variance
    // without energy bias; ray coverage raises cleanly in exp_036.
    float3 chat_d = make_float3(0.0f, 0.0f, 0.0f), chat_s = make_float3(0.0f, 0.0f, 0.0f);
    if (split_mode != 0) {
        float vx_c = cx - pt.x, vy_c = cy - pt.y, vz_c = cz - pt.z;
        float il_c = rsqrtf(fmaxf(vx_c * vx_c + vy_c * vy_c + vz_c * vz_c, 1e-12f));
        float ndotv_c = fmaxf((vx_c * nr.x + vy_c * nr.y + vz_c * nr.z) * il_c, 1e-3f);
        kpcn_eval_v5_chat(pix, pt.w, rough, ndotv_c, use_envbrdf, g_diff_alb, g_spec_alb, v5_diff_pred_unc, v5_spec_pred_unc, env, &chat_d, &chat_s);
    }
    if (chat_d_out != nullptr) chat_d_out[pix] = make_float4(chat_d.x, chat_d.y, chat_d.z, 0.0f);
    if (chat_s_out != nullptr) chat_s_out[pix] = make_float4(chat_s.x, chat_s.y, chat_s.z, 0.0f);
    float g_cur_d = kpcn_luma3(chat_d.x, chat_d.y, chat_d.z);
    float g_cur_s = kpcn_luma3(chat_s.x, chat_s.y, chat_s.z);
    // Keep temporal EMA buffers in stationary TOTAL radiance space (C_hat + R_ind) so online
    // N-BSRF ramp-up never double-counts stale residuals! Split subtraction happens at spatial pass 0.
    diff_cur_clean[pix] = make_float4(cur_d.x, cur_d.y, cur_d.z, 1.0f);
    spec_cur_clean[pix] = make_float4(cur_s.x, cur_s.y, cur_s.z, 1.0f);

    if (!has_prev) {
        diff_prev_w[pix] = make_float4(0, 0, 0, 0);
        spec_prev_w[pix] = make_float4(0, 0, 0, 0);
        dir_prev_w[pix] = make_float4(0, 0, 0, 0);
        if (meta_prev_w != nullptr) meta_prev_w[pix] = make_float4(0.0f, 0.0f, g_cur_d, g_cur_s);
        if (out_warp_d != nullptr) out_warp_d[pix] = -1;
        if (out_warp_s != nullptr) out_warp_s[pix] = -1;
        return;
    }

    float2 mv = __ldg(&g_motion[pix]);
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;
    int ix0 = (int)floorf(fx), iy0 = (int)floorf(fy);
    float wx = fx - (float)ix0, wy = fy - (float)iy0;
    float plane_tol = fmaxf(0.055f * pt.w, 0.024f);

    float wd_sum = 0.0f;
    float3 acc_d = make_float3(0, 0, 0);
    float3 acc_dir = make_float3(0, 0, 0);
    float3 acc_s_surf = make_float3(0, 0, 0);
    float acc_hd = 0.0f, acc_gd = 0.0f;
    float acc_hs_surf = 0.0f, acc_gs_surf = 0.0f;
    float ws_surf = 0.0f;
    int best_wd = -1;
    float best_wd_w = -1.0f;

    for (int dy = 0; dy <= 1; ++dy) {
        int py = iy0 + dy;
        if (py < 0 || py >= H) continue;
        float wy_k = (dy == 0) ? (1.0f - wy) : wy;
        for (int dx = 0; dx <= 1; ++dx) {
            int px = ix0 + dx;
            if (px < 0 || px >= W) continue;
            float bw = ((dx == 0) ? (1.0f - wx) : wx) * wy_k;
            if (bw < 1e-4f) continue;
            int qp = py * W + px;
            float4 ptq = __ldg(&g_pos_t_prev[qp]);
            if (ptq.w < 0.0f) continue;
            if (__ldg(&g_mat_id_prev[qp]) != mid_c) continue;
            float4 nrq = __ldg(&g_norm_r_prev[qp]);
            float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (nd < 0.72f) continue;
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            if (d_plane > plane_tol) continue;

            float4 dh = __ldg(&diff_hist_prev[qp]);
            float4 rh = __ldg(&dir_hist_prev[qp]);
            acc_d.x += bw * dh.x; acc_d.y += bw * dh.y; acc_d.z += bw * dh.z;
            acc_dir.x += bw * rh.x; acc_dir.y += bw * rh.y; acc_dir.z += bw * rh.z;
            if (meta_hist_prev != nullptr) {
                float4 mh = __ldg(&meta_hist_prev[qp]);
                acc_hd += bw * mh.x;
                acc_gd += bw * mh.z;
            }
            wd_sum += bw;
            if (bw > best_wd_w) { best_wd_w = bw; best_wd = qp; }

            if (fabsf(rough - nrq.w) < 0.06f) {
                float4 sh = __ldg(&spec_hist_prev[qp]);
                acc_s_surf.x += bw * sh.x; acc_s_surf.y += bw * sh.y; acc_s_surf.z += bw * sh.z;
                if (meta_hist_prev != nullptr) {
                    float4 mh = __ldg(&meta_hist_prev[qp]);
                    acc_hs_surf += bw * mh.y;
                    acc_gs_surf += bw * mh.w;
                }
                ws_surf += bw;
            }
        }
    }

    float out_hd = 0.0f, out_gd = g_cur_d;
    if (wd_sum > 1e-4f) {
        float inv = 1.0f / wd_sum;
        diff_prev_w[pix] = make_float4(acc_d.x * inv, acc_d.y * inv, acc_d.z * inv, fminf(wd_sum, 1.0f));
        dir_prev_w[pix] = make_float4(acc_dir.x * inv, acc_dir.y * inv, acc_dir.z * inv, fminf(wd_sum, 1.0f));
        if (meta_hist_prev != nullptr) {
            out_hd = acc_hd * inv;
            out_gd = acc_gd * inv;
        }
    } else {
        diff_prev_w[pix] = make_float4(0, 0, 0, 0);
        dir_prev_w[pix] = make_float4(0, 0, 0, 0);
    }
    if (out_warp_d != nullptr) out_warp_d[pix] = best_wd;

    // Virtual-hit specular parallax reprojection for smooth/glossy surfaces (rough < 0.32)
    float3 acc_s = acc_s_surf;
    float ws_sum = ws_surf;
    float out_hs = (ws_surf > 1e-4f && meta_hist_prev != nullptr) ? (acc_hs_surf / ws_surf) : 0.0f;
    float out_gs = (ws_surf > 1e-4f && meta_hist_prev != nullptr) ? (acc_gs_surf / ws_surf) : g_cur_s;
    int best_ws = (ws_surf > 1e-4f) ? best_wd : -1;
    float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;
    if (pack_gb_out != nullptr) {
        half2 rh = __floats2half2_rn(rough, fminf(fmaxf(sht, -1.0f), 65000.0f));
        pack_gb_out[pix] = make_uint4(__float_as_uint(pt.w), kpcn_pack_oct16(nr.x, nr.y, nr.z), *reinterpret_cast<unsigned int*>(&rh), mid_c);
    }
    if (rough < 0.32f && sht > 0.02f) {
        float vx = pt.x - cx, vy = pt.y - cy, vz = pt.z - cz;
        float inv_v = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f));
        float dxv = vx * inv_v, dyv = vy * inv_v, dzv = vz * inv_v;
        float dvn = dxv * nr.x + dyv * nr.y + dzv * nr.z;
        float rvx = dxv - 2.0f * dvn * nr.x;
        float rvy = dyv - 2.0f * dvn * nr.y;
        float rvz = dzv - 2.0f * dvn * nr.z;
        float vp_x = pt.x + rvx * sht;
        float vp_y = pt.y + rvy * sht;
        float vp_z = pt.z + rvz * sht;
        float qpx = vp_x - pcx, qpy = vp_y - pcy, qpz = vp_z - pcz;
        float z_cam = qpx * pfx_u + qpy * pfy_u + qpz * pfz_u;
        if (z_cam > 0.05f) {
            float sx_n = (qpx * prx_u + qpy * pry_u + qpz * prz_u) / (z_cam * prev_inv_half_w);
            float sy_n = (qpx * pux_u + qpy * puy_u + qpz * puz_u) / (z_cam * prev_inv_half_h);
            float u = (sx_n * 0.5f + 0.5f) * (float)W - 0.5f + pjx;
            float v = (0.5f - sy_n * 0.5f) * (float)H - 0.5f + pjy;
            int px0 = (int)floorf(u), py0 = (int)floorf(v);
            float fux = u - (float)px0, fvy = v - (float)py0;
            float3 acc_pv = make_float3(0, 0, 0);
            float acc_hs_pv = 0.0f, acc_gs_pv = 0.0f;
            float w_pv = 0.0f;
            int pv_best = -1; float pv_best_w = -1.0f;
            for (int dy = 0; dy <= 1; ++dy) {
                int py = py0 + dy;
                if (py < 0 || py >= H) continue;
                float wy_k = (dy == 0) ? (1.0f - fvy) : fvy;
                for (int dx = 0; dx <= 1; ++dx) {
                    int px = px0 + dx;
                    if (px < 0 || px >= W) continue;
                    float bw = ((dx == 0) ? (1.0f - fux) : fux) * wy_k;
                    if (bw < 1e-4f) continue;
                    int qp = py * W + px;
                    float4 ptq = __ldg(&g_pos_t_prev[qp]);
                    if (ptq.w < 0.0f || __ldg(&g_mat_id_prev[qp]) != mid_c) continue;
                    float4 nrq = __ldg(&g_norm_r_prev[qp]);
                    if (nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z < 0.85f) continue;
                    if (fabsf(rough - nrq.w) > 0.055f) continue;
                    float4 sh = __ldg(&spec_hist_prev[qp]);
                    acc_pv.x += bw * sh.x; acc_pv.y += bw * sh.y; acc_pv.z += bw * sh.z;
                    if (meta_hist_prev != nullptr) {
                        float4 mh = __ldg(&meta_hist_prev[qp]);
                        acc_hs_pv += bw * mh.y;
                        acc_gs_pv += bw * mh.w;
                    }
                    w_pv += bw;
                    if (bw > pv_best_w) { pv_best_w = bw; pv_best = qp; }
                }
            }
            if (w_pv > 0.25f) {
                float blend_pv = (rough < 0.14f) ? 1.0f : (1.0f - (rough - 0.14f) / 0.18f);
                if (ws_surf > 1e-4f && blend_pv < 1.0f) {
                    float is = 1.0f / ws_surf, ip = 1.0f / w_pv;
                    acc_s.x = (1.0f - blend_pv) * (acc_s_surf.x * is) + blend_pv * (acc_pv.x * ip);
                    acc_s.y = (1.0f - blend_pv) * (acc_s_surf.y * is) + blend_pv * (acc_pv.y * ip);
                    acc_s.z = (1.0f - blend_pv) * (acc_s_surf.z * is) + blend_pv * (acc_pv.z * ip);
                    if (meta_hist_prev != nullptr) {
                        out_hs = (1.0f - blend_pv) * (acc_hs_surf * is) + blend_pv * (acc_hs_pv * ip);
                        out_gs = (1.0f - blend_pv) * (acc_gs_surf * is) + blend_pv * (acc_gs_pv * ip);
                    }
                    ws_sum = (1.0f - blend_pv) * fminf(ws_surf, 1.0f) + blend_pv * fminf(w_pv, 1.0f);
                } else {
                    float ip = 1.0f / w_pv;
                    acc_s = make_float3(acc_pv.x * ip, acc_pv.y * ip, acc_pv.z * ip);
                    if (meta_hist_prev != nullptr) {
                        out_hs = acc_hs_pv * ip;
                        out_gs = acc_gs_pv * ip;
                    }
                    ws_sum = fminf(w_pv, 1.0f);
                    best_ws = pv_best;
                }
                if (blend_pv >= 0.5f) best_ws = pv_best;
            }
        }
    }
    if (ws_sum > 1e-4f) {
        if (ws_sum == ws_surf) {
            float inv = 1.0f / ws_surf;
            spec_prev_w[pix] = make_float4(acc_s.x * inv, acc_s.y * inv, acc_s.z * inv, fminf(ws_sum, 1.0f));
        } else {
            spec_prev_w[pix] = make_float4(acc_s.x, acc_s.y, acc_s.z, fminf(ws_sum, 1.0f));
        }
    } else {
        spec_prev_w[pix] = make_float4(0, 0, 0, 0);
    }
    if (meta_prev_w != nullptr) meta_prev_w[pix] = make_float4(out_hd, out_hs, out_gd, out_gs);
    if (out_warp_s != nullptr) out_warp_s[pix] = best_ws;
}

// Pass 2: Pack 24-ch pixel features -> PixelUnshuffle(2) + warped 16-ch h_prev -> NHWC half [H2*W2, 112]
// Matches PyTorch `F.pixel_unshuffle(pix24, 2)` channel layout: ch * 4 + dy * 2 + dx!
extern "C" __global__ void kpcn_pack_unshuffle_nhwc_kernel(
    const float4* __restrict__ diff_cur,
    const float4* __restrict__ spec_cur,
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ dir_prev_w,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const half*   __restrict__ h_prev_nhwc,   // [H2*W2, 16]
    half* __restrict__ out_nhwc,              // [H2*W2, 112]
    int*  __restrict__ out_warp_h2,           // nullable [H2*W2]
    int W, int H, int has_prev, int blind_zero
) {
    int W2 = W >> 1;
    int H2 = H >> 1;
    int x2 = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int y2 = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
    if (x2 >= W2 || y2 >= H2) return;
    int tok = y2 * W2 + x2;
    half* dst = out_nhwc + (size_t)tok * KPCN_IN0_CH;

    if (blind_zero) {
        #pragma unroll
        for (int u = 0; u < 14; ++u) *(uint4*)(dst + u * 8) = make_uint4(0, 0, 0, 0);
        if (out_warp_h2 != nullptr) out_warp_h2[tok] = -1;
        return;
    }

    float acc_mvx = 0.0f, acc_mvy = 0.0f, valid_cnt = 0.0f;
    half feat_buf[KPCN_IN0_CH];
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        int y = y2 * 2 + dy;
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            int x = x2 * 2 + dx;
            int pix = y * W + x;
            int sub = (dy << 1) | dx;
            float4 pt = __ldg(&g_pos_t[pix]);
            float4 nr = __ldg(&g_norm_r[pix]);
            float f[KPCN_IN_PIX_CH];
            if (pt.w < 0.0f) {
                #pragma unroll
                for (int c = 0; c < KPCN_IN_PIX_CH; ++c) f[c] = 0.0f;
            } else {
                float2 mv = __ldg(&g_motion[pix]);
                acc_mvx += mv.x; acc_mvy += mv.y; valid_cnt += 1.0f;
                unsigned int mid_c = __ldg(&g_mat_id[pix]);
                float4 dc = __ldg(&diff_cur[pix]);
                float4 sc = __ldg(&spec_cur[pix]);
                float4 dd = __ldg(&direct_raw[pix]);
                float4 dp = __ldg(&diff_prev_w[pix]);
                float4 sp = __ldg(&spec_prev_w[pix]);
                float4 rp = __ldg(&dir_prev_w[pix]);
                float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;

                // 3x3 same-plane local noise std for diffuse and specular (no spike self-bias!)
                float dm1 = 0.0f, dm2 = 0.0f, dcnt = 0.0f;
                float sm1 = 0.0f, sm2 = 0.0f, scnt = 0.0f;
                float ptol = fmaxf(0.12f * pt.w, 0.04f);
                for (int ny = -1; ny <= 1; ++ny) {
                    int qy = y + ny;
                    if (qy < 0 || qy >= H) continue;
                    for (int nx = -1; nx <= 1; ++nx) {
                        int qx = x + nx;
                        if (qx < 0 || qx >= W) continue;
                        int qp = qy * W + qx;
                        float4 ptq = __ldg(&g_pos_t[qp]);
                        if (ptq.w < 0.0f) continue;
                        float4 nrq = __ldg(&g_norm_r[qp]);
                        if (nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z < 0.65f) continue;
                        if (fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z) > ptol) continue;
                        float4 dq = __ldg(&diff_cur[qp]);
                        float ldq = kpcn_luma3(dq.x, dq.y, dq.z);
                        dm1 += ldq; dm2 += ldq * ldq; dcnt += 1.0f;
                        if (__ldg(&g_mat_id[qp]) == mid_c) {
                            float4 sq = __ldg(&spec_cur[qp]);
                            float lsq = kpcn_luma3(sq.x, sq.y, sq.z);
                            sm1 += lsq; sm2 += lsq * lsq; scnt += 1.0f;
                        }
                    }
                }
                float d_std = (dcnt > 1.0f) ? sqrtf(fmaxf(dm2 / dcnt - (dm1 / dcnt) * (dm1 / dcnt), 0.0f)) : 0.0f;
                float s_std = (scnt > 1.0f) ? sqrtf(fmaxf(sm2 / scnt - (sm1 / scnt) * (sm1 / scnt), 0.0f)) : 0.0f;

                f[0] = kpcn_slog1p(dc.x);
                f[1] = kpcn_slog1p(dc.y);
                f[2] = kpcn_slog1p(dc.z);
                f[3] = kpcn_plog1p(sc.x);
                f[4] = kpcn_plog1p(sc.y);
                f[5] = kpcn_plog1p(sc.z);
                f[6] = kpcn_plog1p(fmaxf(kpcn_luma3(dd.x, dd.y, dd.z), 0.0f));
                f[7] = kpcn_plog1p(d_std);
                f[8] = kpcn_plog1p(s_std);
                f[9] = kpcn_slog1p(dp.x);
                f[10] = kpcn_slog1p(dp.y);
                f[11] = kpcn_slog1p(dp.z);
                f[12] = kpcn_plog1p(sp.x);
                f[13] = kpcn_plog1p(sp.y);
                f[14] = kpcn_plog1p(sp.z);
                f[15] = kpcn_plog1p(fmaxf(kpcn_luma3(rp.x, rp.y, rp.z), 0.0f));
                f[16] = dp.w;
                f[17] = sp.w;
                f[18] = nr.x;
                f[19] = nr.y;
                f[20] = nr.z;
                f[21] = nr.w;
                f[22] = kpcn_plog1p(fmaxf(pt.w, 0.0f)) * 0.25f;
                f[23] = (sht > 0.0f) ? (kpcn_plog1p(sht) * 0.25f) : 0.0f;
            }
            #pragma unroll
            for (int c = 0; c < KPCN_IN_PIX_CH; ++c) {
                float v = isfinite(f[c]) ? fminf(fmaxf(f[c], -12.0f), 12.0f) : 0.0f;
                feat_buf[(c << 2) + sub] = __float2half(v);
            }
        }
    }

    int warp_tok = -1;
    if (has_prev && valid_cnt > 0.0f) {
        float inv = 1.0f / valid_cnt;
        int px2 = (int)llroundf((float)x2 + acc_mvx * inv * 0.5f);
        int py2 = (int)llroundf((float)y2 + acc_mvy * inv * 0.5f);
        if (px2 >= 0 && px2 < W2 && py2 >= 0 && py2 < H2) {
            int p_pix = (y2 * 2) * W + (x2 * 2);
            int q_pix = (py2 * 2) * W + (px2 * 2);
            float4 pt_c = __ldg(&g_pos_t[p_pix]);
            float4 pt_p = __ldg(&g_pos_t_prev[q_pix]);
            float4 nr_c = __ldg(&g_norm_r[p_pix]);
            float4 nr_p = __ldg(&g_norm_r_prev[q_pix]);
            if (pt_c.w >= 0.0f && pt_p.w >= 0.0f &&
                __ldg(&g_mat_id[p_pix]) == __ldg(&g_mat_id_prev[q_pix]) &&
                (nr_c.x * nr_p.x + nr_c.y * nr_p.y + nr_c.z * nr_p.z) > 0.65f &&
                fabsf(pt_c.w - pt_p.w) / fmaxf(pt_c.w, 0.25f) < 0.14f) {
                warp_tok = py2 * W2 + px2;
            }
        }
    }
    if (out_warp_h2 != nullptr) out_warp_h2[tok] = warp_tok;

    if (warp_tok >= 0) {
        const half* hp = h_prev_nhwc + (size_t)warp_tok * KPCN_H_CH;
        #pragma unroll
        for (int k = 0; k < KPCN_H_CH; ++k) feat_buf[96 + k] = __ldg(&hp[k]);
    } else {
        #pragma unroll
        for (int k = 0; k < KPCN_H_CH; ++k) feat_buf[96 + k] = __float2half(0.0f);
    }

    #pragma unroll
    for (int u = 0; u < 14; ++u) *(uint4*)(dst + u * 8) = *(const uint4*)(feat_buf + u * 8);
}

// Pass 3: Update 16-ch recurrent hidden state + apply learned temporal blend gates (alpha_d/alpha_s/alpha_dir)
extern "C" __global__ void kpcn_update_state_and_blend_kernel(
    const half*   __restrict__ head_nhwc,   // [H2*W2, 128]
    half*         __restrict__ h_curr_nhwc, // [H2*W2, 16]
    const float4* __restrict__ diff_cur,
    const float4* __restrict__ spec_cur,
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ diff_prev_w,
    const float4* __restrict__ spec_prev_w,
    const float4* __restrict__ dir_prev_w,
    const float4* __restrict__ g_pos_t,
    float4* __restrict__ diff_hist_out,
    float4* __restrict__ spec_hist_out,
    float4* __restrict__ dir_hist_out,
    int W, int H, int uniform_null,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v5_diff_pred_unc,
    const float4* __restrict__ v5_spec_pred_unc,
    const float*  __restrict__ env,
    const float4* __restrict__ meta_prev_w,
    float4* __restrict__ meta_hist_out,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    int split_mode,
    int resp_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;
    int W2 = W >> 1;
    int x = pix % W, y = pix / W;

    // One thread per 2x2 block updates the 16-ch recurrent hidden state
    if ((x & 1) == 0 && (y & 1) == 0) {
        int tok = (y >> 1) * W2 + (x >> 1);
        const half* src = head_nhwc + (size_t)tok * KPCN_HEAD_CH + 112;
        half* dst = h_curr_nhwc + (size_t)tok * KPCN_H_CH;
        #pragma unroll
        for (int k = 0; k < KPCN_H_CH; ++k) {
            float v = uniform_null ? 0.0f : tanhf(fminf(fmaxf(__half2float(__ldg(&src[k])), -10.0f), 10.0f));
            dst[k] = __float2half(v);
        }
    }

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f) {
        diff_hist_out[pix] = make_float4(0, 0, 0, 0);
        spec_hist_out[pix] = make_float4(0, 0, 0, 0);
        dir_hist_out[pix] = make_float4(0, 0, 0, 0);
        if (meta_hist_out != nullptr) meta_hist_out[pix] = make_float4(0, 0, 0, 0);
        return;
    }

    float4 dc = __ldg(&diff_cur[pix]);
    float4 sc = __ldg(&spec_cur[pix]);
    float4 rc = __ldg(&direct_raw[pix]);
    float4 dp = __ldg(&diff_prev_w[pix]);
    float4 sp = __ldg(&spec_prev_w[pix]);
    float4 rp = __ldg(&dir_prev_w[pix]);

    float alpha_d, alpha_s, alpha_r;
    if (split_mode != 0 && meta_prev_w != nullptr && meta_hist_out != nullptr) {
        float rough = __ldg(&g_norm_r[pix]).w;
        float4 cd4 = (chat_d_in != nullptr) ? __ldg(&chat_d_in[pix]) : make_float4(0, 0, 0, 0);
        float4 cs4 = (chat_s_in != nullptr) ? __ldg(&chat_s_in[pix]) : make_float4(0, 0, 0, 0);
        float g_cur_d = kpcn_luma3(cd4.x, cd4.y, cd4.z);
        float g_cur_s = kpcn_luma3(cs4.x, cs4.y, cs4.z);
        float4 mp = __ldg(&meta_prev_w[pix]);
        float n_d_cap = (resp_mode != 0) ? 12.0f : 24.0f;
        float n_d = fminf(mp.x * dp.w + 1.0f, n_d_cap);
        float dg_d = fabsf(log1pf(fmaxf(g_cur_d, 0.0f)) - log1pf(fmaxf(mp.z, 0.0f)));
        if (dp.w >= 0.05f && dg_d > 0.55f) {
            n_d = fmaxf(n_d * expf(-2.5f * (dg_d - 0.55f)), 2.0f);
        }
        alpha_d = (dp.w < 0.05f) ? 1.0f : fmaxf(1.0f / fmaxf(n_d, 1.0f), 1.0f / n_d_cap);
        alpha_r = alpha_d;

        float n_s_cap = (resp_mode != 0)
            ? ((rough < 0.14f) ? 8.0f : fminf(8.0f + 24.0f * rough, 16.0f))
            : ((rough < 0.06f) ? 16.0f : fminf(10.0f + 48.0f * rough, 24.0f));
        float n_s = fminf(mp.y * sp.w + 1.0f, n_s_cap);
        float dg_s = fabsf(log1pf(fmaxf(g_cur_s, 0.0f)) - log1pf(fmaxf(mp.w, 0.0f)));
        if (sp.w >= 0.05f && (resp_mode != 0 || rough >= 0.14f) && dg_s > 0.60f) {
            n_s = fmaxf(n_s * expf(-2.5f * (dg_s - 0.60f)), 2.0f);
        }
        alpha_s = (sp.w < 0.05f) ? 1.0f : fmaxf(1.0f / fmaxf(n_s, 1.0f), 1.0f / n_s_cap);

        float g_ema_d = (dp.w < 0.05f) ? g_cur_d : (0.85f * mp.z + 0.15f * g_cur_d);
        float g_ema_s = (sp.w < 0.05f) ? g_cur_s : (0.85f * mp.w + 0.15f * g_cur_s);
        meta_hist_out[pix] = make_float4(n_d, n_s, g_ema_d, g_ema_s);
    } else {
        alpha_d = uniform_null ? 0.15f : (0.04f + 0.96f * kpcn_sigmoid(kpcn_read_head_ch(head_nhwc, W2, x, y, 23)));
        alpha_s = uniform_null ? 0.25f : (0.06f + 0.94f * kpcn_sigmoid(kpcn_read_head_ch(head_nhwc, W2, x, y, 24)));
        alpha_r = uniform_null ? 0.20f : (0.06f + 0.94f * kpcn_sigmoid(kpcn_read_head_ch(head_nhwc, W2, x, y, 25)));
        if (dp.w < 0.05f) { alpha_d = 1.0f; alpha_r = 1.0f; }
        if (sp.w < 0.05f) { alpha_s = 1.0f; }
        if (meta_hist_out != nullptr) meta_hist_out[pix] = make_float4(1.0f, 1.0f, 0.0f, 0.0f);
    }

    diff_hist_out[pix] = make_float4(
        (1.0f - alpha_d) * dp.x + alpha_d * dc.x,
        (1.0f - alpha_d) * dp.y + alpha_d * dc.y,
        (1.0f - alpha_d) * dp.z + alpha_d * dc.z,
        1.0f
    );
    spec_hist_out[pix] = make_float4(
        (1.0f - alpha_s) * sp.x + alpha_s * sc.x,
        (1.0f - alpha_s) * sp.y + alpha_s * sc.y,
        (1.0f - alpha_s) * sp.z + alpha_s * sc.z,
        1.0f
    );
    dir_hist_out[pix] = make_float4(
        fmaxf((1.0f - alpha_r) * rp.x + alpha_r * rc.x, 0.0f),
        fmaxf((1.0f - alpha_r) * rp.y + alpha_r * rc.y, 0.0f),
        fmaxf((1.0f - alpha_r) * rp.z + alpha_r * rc.z, 0.0f),
        1.0f
    );
}

// Pass 4: Strictly Convex Softmax Cascaded Spatial Filter (zero color hallucination, zero HDR blowout!)
// pass_id = 0 (step=1): Diff 3x3 (ch 0..8), Spec 5-tap axis cross (ch 18..22), Direct 3x3 (ch 27 gate)
// pass_id = 1 (step=3): Diff 3x3 (ch 9..17), Spec 5-tap diag cross (ch 18..22, rough>=0.12), Direct pass-through
// pass_id = 2 (step=7): Diff 3x3 (ch 9..17, gated by beta_d7 ch 26), Spec/Direct pass-through
extern "C" __global__ void kpcn_convex_spatial_kernel(
    const half*   __restrict__ head_nhwc,
    const float4* __restrict__ diff_in,
    const float4* __restrict__ spec_in,
    const float4* __restrict__ dir_in,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ diff_out,
    float4* __restrict__ spec_out,
    float4* __restrict__ dir_out,
    int W, int H, int pass_id, int uniform_null,
    const float4* __restrict__ meta_prev_w,    // lagged frame t-1 EMA neural guide (.z=d, .w=s)
    const float4* __restrict__ diff_raw_noisy, // guide_mode==2 null control
    const float4* __restrict__ spec_raw_noisy, // guide_mode==2 null control
    const float4* __restrict__ g_diff_alb,     // split_mode==1 pass 0 C_hat subtraction
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ v5_diff_pred_unc,
    const float4* __restrict__ v5_spec_pred_unc,
    const float*  __restrict__ env,
    const float4* __restrict__ chat_d_in,      // exp_034c cached per-pixel C_hat
    const float4* __restrict__ chat_s_in,
    const float*  __restrict__ spec_hit_t,     // hit-distance edge stop for rough<0.055 mirror filter
    int split_mode, int guide_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    float4 cd = __ldg(&diff_in[pix]);
    float4 cs = __ldg(&spec_in[pix]);
    float4 cr = __ldg(&dir_in[pix]);
    if (pt.w < 0.0f) {
        diff_out[pix] = make_float4(0, 0, 0, 0);
        spec_out[pix] = make_float4(0, 0, 0, 0);
        dir_out[pix] = make_float4(0, 0, 0, 0);
        return;
    }

    int W2 = W >> 1;
    int x = pix % W, y = pix / W;
    float4 nr = __ldg(&g_norm_r[pix]);
    float rough = nr.w;
    unsigned int mid_c = __ldg(&g_mat_id[pix]);
    // Restore (1, 3, 7) diffuse a-trous dilation (exp_034c: recovers +-11 px smoothing radius).
    int step = (pass_id == 0) ? 1 : ((pass_id == 1) ? 3 : 7);
    bool do_split_sub = (split_mode == 1 && pass_id == 0);
    if (do_split_sub) {
        float4 cd4 = __ldg(&chat_d_in[pix]);
        float4 cs4 = __ldg(&chat_s_in[pix]);
        cd = make_float4(cd.x - cd4.x, cd.y - cd4.y, cd.z - cd4.z, cd.w);
        cs = make_float4(cs.x - cs4.x, cs.y - cs4.y, cs.z - cs4.z, cs.w);
    }
    int d_ch_off = (pass_id == 0) ? 0 : 9;
    float d_nbr_scale = (pass_id == 2)
        ? (uniform_null ? 0.5f : kpcn_sigmoid(kpcn_read_head_ch(head_nhwc, W2, x, y, 26)))
        : 1.0f;

    // Decoupled noise-free guide (guide_mode==1: lagged frame t-1 EMA N-BSRF 5.0 prediction)
    // vs noisy-luma null control (guide_mode==2: current-frame MC luma).
    float gc_d = 0.0f, gc_s = 0.0f;
    if (guide_mode == 1 && meta_prev_w != nullptr) {
        float4 mp = __ldg(&meta_prev_w[pix]);
        gc_d = log1pf(fmaxf(mp.z, 0.0f));
        gc_s = log1pf(fmaxf(mp.w, 0.0f));
    } else if (guide_mode == 2 && diff_raw_noisy != nullptr && spec_raw_noisy != nullptr) {
        float4 drn = __ldg(&diff_raw_noisy[pix]);
        float4 srn = __ldg(&spec_raw_noisy[pix]);
        gc_d = log1pf(fmaxf(kpcn_luma3(drn.x, drn.y, drn.z), 0.0f));
        gc_s = log1pf(fmaxf(kpcn_luma3(srn.x, srn.y, srn.z), 0.0f));
    }

    // 1. Diffuse 3x3 convex softmax over geometry-valid neighbors (exact non-negativity & sum = 1!)
    float d_logits[9];
    float d_max = -1e20f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        float lv = uniform_null ? 0.0f : fminf(fmaxf(kpcn_read_head_ch(head_nhwc, W2, x, y, d_ch_off + k), -8.0f), 8.0f);
        d_logits[k] = lv;
        if (lv > d_max) d_max = lv;
    }

    float3 d_acc = make_float3(0, 0, 0);
    float d_wsum = 0.0f;
    float3 r_acc = make_float3(cr.x, cr.y, cr.z);
    float r_wsum = 1.0f;
    float beta_dir = (pass_id == 0)
        ? (uniform_null ? 0.5f : kpcn_sigmoid(kpcn_read_head_ch(head_nhwc, W2, x, y, 27)))
        : 0.0f;

    int idx = 0;
    float sigma_pd = fmaxf(0.045f * pt.w, 0.018f) * (1.0f + 0.25f * (float)step);
    float sigma_ps = fmaxf(0.030f * pt.w, 0.012f);
    float sigma_pr = fmaxf(0.022f * pt.w, 0.009f);
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step;
        for (int dx = -1; dx <= 1; ++dx, ++idx) {
            int px = x + dx * step;
            if (px < 0 || px >= W || py < 0 || py >= H) continue;
            int qp = py * W + px;
            bool is_ctr = (dx == 0 && dy == 0);
            float4 iq = is_ctr ? cd : __ldg(&diff_in[qp]);
            if (is_ctr) {
                float w = expf(d_logits[idx] - d_max);
                d_acc.x += w * iq.x; d_acc.y += w * iq.y; d_acc.z += w * iq.z;
                d_wsum += w;
                continue;
            }
            float4 ptq = __ldg(&g_pos_t[qp]);
            if (ptq.w < 0.0f) continue;
            float4 nrq = __ldg(&g_norm_r[qp]);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            bool same_m = (__ldg(&g_mat_id[qp]) == mid_c);
            if (nd >= 0.72f && dp <= sigma_pd * 4.0f) {
                if (do_split_sub) {
                    float4 qcd = __ldg(&chat_d_in[qp]);
                    iq.x -= qcd.x; iq.y -= qcd.y; iq.z -= qcd.z;
                }
                float w_gd = 1.0f;
                if (guide_mode == 1 && meta_prev_w != nullptr) {
                    float gq = log1pf(fmaxf(__ldg(&meta_prev_w[qp]).z, 0.0f));
                    w_gd = expf(-fabsf(gq - gc_d) / 0.22f);
                } else if (guide_mode == 2 && diff_raw_noisy != nullptr) {
                    float4 dqn = __ldg(&diff_raw_noisy[qp]);
                    float gq = log1pf(fmaxf(kpcn_luma3(dqn.x, dqn.y, dqn.z), 0.0f));
                    w_gd = expf(-fabsf(gq - gc_d) / 0.22f);
                }
                float wg = powf(nd, 64.0f) * expf(-dp / sigma_pd) * (same_m ? 1.0f : 0.35f) * w_gd;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float w = d_nbr_scale * kd * wg * expf(d_logits[idx] - d_max);
                d_acc.x += w * iq.x; d_acc.y += w * iq.y; d_acc.z += w * iq.z;
                d_wsum += w;
            }
            if (pass_id == 0 && beta_dir > 0.01f && same_m && nd >= 0.85f && dp <= sigma_pr * 3.5f) {
                float4 rq = __ldg(&dir_in[qp]);
                float wr = beta_dir * 0.45f * powf(nd, 128.0f) * expf(-dp / sigma_pr);
                r_acc.x += wr * rq.x; r_acc.y += wr * rq.y; r_acc.z += wr * rq.z;
                r_wsum += wr;
            }
        }
    }
    float idw = 1.0f / fmaxf(d_wsum, 1e-8f);
    diff_out[pix] = make_float4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw, 1.0f);
    if (pass_id == 0) {
        float irw = 1.0f / fmaxf(r_wsum, 1e-8f);
        dir_out[pix] = make_float4(r_acc.x * irw, r_acc.y * irw, r_acc.z * irw, 1.0f);
    } else {
        dir_out[pix] = cr;
    }

    // 2. Specular convex filter
    if (split_mode != 0) {
        // Roughness-adaptive 3x3 cascaded specular residual filter (exp_034b)
        // + hit-distance-gated 3x3 pass-0 mirror anti-confetti filter (exp_034c: fixes CathedralVault rough=0.03!).
        bool is_smooth_mir = (rough < 0.055f);
        bool do_sp = (is_smooth_mir && pass_id == 0) ||
            (!is_smooth_mir && ((pass_id == 0) || (pass_id == 1 && rough >= 0.12f) || (pass_id == 2 && rough >= 0.22f)));
        if (!do_sp) {
            spec_out[pix] = cs;
        } else {
            int sp_step = (pass_id == 0) ? 1 : ((pass_id == 1) ? 2 : 3);
            float sp_scale = (pass_id == 0) ? 1.0f : ((pass_id == 1) ? 0.80f : 0.55f);
            bool bumpy_gloss = (!is_smooth_mir && rough >= 0.14f);
            float nd_min = is_smooth_mir ? 0.96f : (bumpy_gloss ? 0.68f : 0.88f);
            float nd_exp = is_smooth_mir ? 128.0f : (bumpy_gloss ? 16.0f : 128.0f);
            float dr_tol = is_smooth_mir ? 0.02f : (bumpy_gloss ? (0.05f + 0.12f * rough) : 0.04f);
            float dr_sig = is_smooth_mir ? 0.015f : (bumpy_gloss ? 0.05f : 0.03f);
            float dp_tol = is_smooth_mir ? (sigma_ps * 2.0f) : (bumpy_gloss ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));
            float ht_c = (is_smooth_mir && spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;
            float3 s_acc = make_float3(cs.x, cs.y, cs.z);
            float s_wsum = 1.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = y + dy * sp_step;
                if (py < 0 || py >= H) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int px = x + dx * sp_step;
                    if (px < 0 || px >= W) continue;
                    int qp = py * W + px;
                    float4 ptq = __ldg(&g_pos_t[qp]);
                    if (ptq.w < 0.0f || __ldg(&g_mat_id[qp]) != mid_c) continue;
                    float4 nrq = __ldg(&g_norm_r[qp]);
                    float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
                    float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
                    float dr = fabsf(rough - nrq.w);
                    if (nd >= nd_min && dp <= dp_tol && dr <= dr_tol) {
                        if (is_smooth_mir && spec_hit_t != nullptr && ht_c > 0.02f) {
                            float ht_q = __ldg(&spec_hit_t[qp]);
                            if (ht_q <= 0.02f || fabsf(ht_q - ht_c) > fmaxf(0.18f * ht_c, 0.20f)) continue;
                        }
                        float w_gs = 1.0f;
                        if (guide_mode == 1 && meta_prev_w != nullptr) {
                            float gq = log1pf(fmaxf(__ldg(&meta_prev_w[qp]).w, 0.0f));
                            w_gs = expf(-fabsf(gq - gc_s) / 0.30f);
                        } else if (guide_mode == 2 && spec_raw_noisy != nullptr) {
                            float4 sqn = __ldg(&spec_raw_noisy[qp]);
                            float gq = log1pf(fmaxf(kpcn_luma3(sqn.x, sqn.y, sqn.z), 0.0f));
                            w_gs = expf(-fabsf(gq - gc_s) / 0.30f);
                        }
                        float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                        float w = sp_scale * kd * powf(nd, nd_exp) * expf(-dp / sigma_ps - dr / dr_sig) * w_gs;
                        float4 sq = __ldg(&spec_in[qp]);
                        if (do_split_sub) {
                            float4 qcs = __ldg(&chat_s_in[qp]);
                            sq.x -= qcs.x; sq.y -= qcs.y; sq.z -= qcs.z;
                        }
                        s_acc.x += w * sq.x; s_acc.y += w * sq.y; s_acc.z += w * sq.z;
                        s_wsum += w;
                    }
                }
            }
            float isw = 1.0f / fmaxf(s_wsum, 1e-8f);
            spec_out[pix] = make_float4(s_acc.x * isw, s_acc.y * isw, s_acc.z * isw, 1.0f);
        }
        return;
    }

    // Legacy 5-tap convex softmax (unc_mode == 0 KPCN-WMMA path)
    bool do_spec = (rough >= 0.055f) && ((pass_id == 0) || (pass_id == 1 && rough >= 0.12f));
    if (!do_spec) {
        spec_out[pix] = cs;
    } else {
        float sl[5];
        float s_max = -1e20f;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            float lv = uniform_null ? 0.0f : fminf(fmaxf(kpcn_read_head_ch(head_nhwc, W2, x, y, 18 + k), -8.0f), 8.0f);
            sl[k] = lv;
            if (lv > s_max) s_max = lv;
        }
        const int ox0[5] = {0, -1, 1, 0, 0};
        const int oy0[5] = {0, 0, 0, -1, 1};
        const int ox1[5] = {0, -1, 1, -1, 1};
        const int oy1[5] = {0, -1, -1, 1, 1};
        float3 s_acc = make_float3(0, 0, 0);
        float s_wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            int ox = (pass_id == 0) ? ox0[k] : ox1[k];
            int oy = (pass_id == 0) ? oy0[k] : oy1[k];
            int px = x + ox, py = y + oy;
            if (px < 0 || px >= W || py < 0 || py >= H) continue;
            if (k == 0) {
                float w = expf(sl[0] - s_max);
                s_acc.x += w * cs.x; s_acc.y += w * cs.y; s_acc.z += w * cs.z;
                s_wsum += w;
                continue;
            }
            int qp = py * W + px;
            float4 ptq = __ldg(&g_pos_t[qp]);
            if (ptq.w < 0.0f || __ldg(&g_mat_id[qp]) != mid_c) continue;
            float4 nrq = __ldg(&g_norm_r[qp]);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            float dr = fabsf(rough - nrq.w);
            if (nd >= 0.85f && dp <= sigma_ps * 4.0f && dr <= 0.06f) {
                float4 sq = __ldg(&spec_in[qp]);
                float wgs = powf(nd, 128.0f) * expf(-dp / sigma_ps - dr / 0.03f);
                float w = wgs * expf(sl[k] - s_max);
                s_acc.x += w * sq.x; s_acc.y += w * sq.y; s_acc.z += w * sq.z;
                s_wsum += w;
            }
        }
        float isw = 1.0f / fmaxf(s_wsum, 1e-8f);
        spec_out[pix] = make_float4(s_acc.x * isw, s_acc.y * isw, s_acc.z * isw, 1.0f);
    }
}

// Pass 5: Exact albedo remodulation + direct + volumetric + emit composite (matches svgf_dual_composite_kernel!)
extern "C" __global__ void kpcn_composite_kernel(
    const float4* __restrict__ diff_denoised,
    const float4* __restrict__ spec_denoised,
    const float4* __restrict__ dir_denoised,
    const float4* __restrict__ vol_in,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    float* __restrict__ out_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, float exposure,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    int split_mode
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = __ldg(&g_pos_t[pix]);
    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;
    if (pt.w >= 0.0f) {
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float4 di = __ldg(&diff_denoised[pix]);
        float4 si = __ldg(&spec_denoised[pix]);
        float4 dd = __ldg(&dir_denoised[pix]);
        float3 chat_d = make_float3(0.0f, 0.0f, 0.0f), chat_s = make_float3(0.0f, 0.0f, 0.0f);
        if (split_mode == 1) {
            float4 cd4 = __ldg(&chat_d_in[pix]);
            float4 cs4 = __ldg(&chat_s_in[pix]);
            chat_d = make_float3(cd4.x, cd4.y, cd4.z);
            chat_s = make_float3(cs4.x, cs4.y, cs4.z);
        }
        float wd = da.w, sf = sa.w;
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);
        r += fmaxf(di.x + chat_d.x + dd.x, 0.0f) * dk0 + fmaxf(si.x + chat_s.x, 0.0f) * sk0;
        g += fmaxf(di.y + chat_d.y + dd.y, 0.0f) * dk1 + fmaxf(si.y + chat_s.y, 0.0f) * sk1;
        b += fmaxf(di.z + chat_d.z + dd.z, 0.0f) * dk2 + fmaxf(si.z + chat_s.z, 0.0f) * sk2;
        if (vol_in != nullptr) {
            float4 vv = __ldg(&vol_in[pix]);
            r += fmaxf(vv.x, 0.0f);
            g += fmaxf(vv.y, 0.0f);
            b += fmaxf(vv.z, 0.0f);
        }
    }
    r = (isfinite(r) && r > 0.0f) ? r : 0.0f;
    g = (isfinite(g) && g > 0.0f) ? g : 0.0f;
    b = (isfinite(b) && b > 0.0f) ? b : 0.0f;
    out_rgb[pix * 3 + 0] = r;
    out_rgb[pix * 3 + 1] = g;
    out_rgb[pix * 3 + 2] = b;
    if (out_rgba8 != nullptr) {
        unsigned int rb = kpcn_lin_to_srgb_u8(r * exposure);
        unsigned int gb = kpcn_lin_to_srgb_u8(g * exposure);
        unsigned int bb = kpcn_lin_to_srgb_u8(b * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | 0xFF000000U;
    }
}

// ====================================================================================================
// exp_036 Fast Packed Tiled Spatial Filter (16 B/px uint4 G-buf + half4 ping-pong + 18x18 smem + fused P2+Comp)
// ====================================================================================================

extern "C" __global__ void kpcn_spatial_p0_tiled_kernel(
    const float4* __restrict__ diff_hist,
    const float4* __restrict__ spec_hist,
    const float4* __restrict__ dir_hist,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    const uint4*  __restrict__ pack_gb,
    KpcnHalf4* __restrict__ diff_out,
    KpcnHalf4* __restrict__ spec_out,
    KpcnHalf4* __restrict__ dir_out,
    int W, int H, int split_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ uint4     s_gb[18 * 18];
    __shared__ KpcnHalf4 s_d[18 * 18];
    __shared__ KpcnHalf4 s_s[18 * 18];
    __shared__ KpcnHalf4 s_r[18 * 18];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;

    for (int i = tid; i < 18 * 18; i += 256) {
        int ty = i / 18;
        int tx = i - ty * 18;
        int gx = bx + tx - 1;
        int gy = by + ty - 1;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int p = gy * W + gx;
            uint4 gb = __ldg(&pack_gb[p]);
            s_gb[i] = gb;
            if (__uint_as_float(gb.x) >= 0.0f) {
                float4 dv = __ldg(&diff_hist[p]);
                float4 sv = __ldg(&spec_hist[p]);
                float4 rv = __ldg(&dir_hist[p]);
                if (split_mode == 1) {
                    float4 cd = __ldg(&chat_d_in[p]);
                    float4 cs = __ldg(&chat_s_in[p]);
                    dv.x -= cd.x; dv.y -= cd.y; dv.z -= cd.z;
                    sv.x -= cs.x; sv.y -= cs.y; sv.z -= cs.z;
                }
                s_d[i] = kpcn_f3_to_h4(dv.x, dv.y, dv.z);
                s_s[i] = kpcn_f3_to_h4(sv.x, sv.y, sv.z);
                s_r[i] = kpcn_f3_to_h4(rv.x, rv.y, rv.z);
            } else {
                KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
                s_d[i] = z; s_s[i] = z; s_r[i] = z;
            }
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
            KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
            s_d[i] = z; s_s[i] = z; s_r[i] = z;
        }
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 1) * 18 + ((int)threadIdx.x + 1);
    uint4 gbc = s_gb[si];
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) {
        KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
        diff_out[pix] = z; spec_out[pix] = z; dir_out[pix] = z;
        return;
    }

    float3 nr = kpcn_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
    float rough = rhc.x, ht_c = rhc.y;
    unsigned int mid_c = gbc.w;
    float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

    float3 cd = kpcn_h4_to_f3(s_d[si]);
    float3 cs = kpcn_h4_to_f3(s_s[si]);
    float3 cr = kpcn_h4_to_f3(s_r[si]);

    float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 1.25f;
    float sigma_ps = fmaxf(0.030f * tc, 0.012f);
    float sigma_pr = fmaxf(0.022f * tc, 0.009f);

    bool is_smooth_mir = (rough < 0.055f);
    bool bumpy_gloss = (!is_smooth_mir && rough >= 0.14f);
    float nd_min_s = is_smooth_mir ? 0.96f : (bumpy_gloss ? 0.68f : 0.88f);
    float nd_exp_s = is_smooth_mir ? 128.0f : (bumpy_gloss ? 16.0f : 128.0f);
    float dr_tol_s = is_smooth_mir ? 0.02f : (bumpy_gloss ? (0.05f + 0.12f * rough) : 0.04f);
    float dr_sig_s = is_smooth_mir ? 0.015f : (bumpy_gloss ? 0.05f : 0.03f);
    float dp_tol_s = is_smooth_mir ? (sigma_ps * 2.0f) : (bumpy_gloss ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));

    float3 d_acc = cd, r_acc = cr, s_acc = cs;
    float d_ws = 1.0f, r_ws = 1.0f, s_ws = 1.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int qi = si + dy * 18 + dx;
            uint4 gbq = s_gb[qi];
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float3 ptq = kpcn_reconstruct_rel_pos(x + dx, y + dy, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            bool same_m = (gbq.w == mid_c);
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);

            if (nd >= 0.72f && dp <= sigma_pd * 4.0f) {
                float3 dq = kpcn_h4_to_f3(s_d[qi]);
                float w = kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * (same_m ? 1.0f : 0.35f);
                d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
                d_ws += w;
            }
            if (same_m && nd >= 0.85f && dp <= sigma_pr * 3.5f) {
                float3 rq = kpcn_h4_to_f3(s_r[qi]);
                float wr = 0.225f * powf(nd, 128.0f) * expf(-dp / sigma_pr);
                r_acc.x += wr * rq.x; r_acc.y += wr * rq.y; r_acc.z += wr * rq.z;
                r_ws += wr;
            }
            if (same_m && nd >= nd_min_s && dp <= dp_tol_s) {
                float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
                float dr = fabsf(rough - rhq.x);
                if (dr <= dr_tol_s) {
                    bool ok_ht = true;
                    if (is_smooth_mir && ht_c > 0.02f) {
                        ok_ht = (rhq.y > 0.02f && fabsf(rhq.y - ht_c) <= fmaxf(0.18f * ht_c, 0.20f));
                    }
                    if (ok_ht) {
                        float3 sq = kpcn_h4_to_f3(s_s[qi]);
                        float ws = kd * powf(nd, nd_exp_s) * expf(-dp / sigma_ps - dr / dr_sig_s);
                        s_acc.x += ws * sq.x; s_acc.y += ws * sq.y; s_acc.z += ws * sq.z;
                        s_ws += ws;
                    }
                }
            }
        }
    }

    float idw = 1.0f / fmaxf(d_ws, 1e-8f);
    float irw = 1.0f / fmaxf(r_ws, 1e-8f);
    float isw = 1.0f / fmaxf(s_ws, 1e-8f);
    diff_out[pix] = kpcn_f3_to_h4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);
    dir_out[pix]  = kpcn_f3_to_h4(r_acc.x * irw, r_acc.y * irw, r_acc.z * irw);
    spec_out[pix] = kpcn_f3_to_h4(s_acc.x * isw, s_acc.y * isw, s_acc.z * isw);
}

extern "C" __global__ void kpcn_spatial_p1_packed_kernel(
    const KpcnHalf4* __restrict__ diff_in,
    const KpcnHalf4* __restrict__ spec_in,
    const uint4*     __restrict__ pack_gb,
    KpcnHalf4* __restrict__ diff_out,
    KpcnHalf4* __restrict__ spec_out,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbc = __ldg(&pack_gb[pix]);
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) {
        KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
        diff_out[pix] = z; spec_out[pix] = z;
        return;
    }

    int x = pix % W, y = pix / W;
    float3 nr = kpcn_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
    float rough = rhc.x;
    unsigned int mid_c = gbc.w;
    float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

    float3 cd = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[pix]));
    float3 cs = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[pix]));
    float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 1.75f;
    float3 d_acc = cd;
    float d_ws = 1.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * 3;
        if (py < 0 || py >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * 3;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            if (nd < 0.72f) continue;
            float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            if (dp > sigma_pd * 4.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float w = kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * ((gbq.w == mid_c) ? 1.0f : 0.35f);
            float3 dq = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[qp]));
            d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
            d_ws += w;
        }
    }
    float idw = 1.0f / fmaxf(d_ws, 1e-8f);
    diff_out[pix] = kpcn_f3_to_h4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);

    if (rough < 0.12f) {
        spec_out[pix] = kpcn_f3_to_h4(cs.x, cs.y, cs.z);
        return;
    }
    float sigma_ps = fmaxf(0.030f * tc, 0.012f);
    bool bumpy_gloss = (rough >= 0.14f);
    float nd_min = bumpy_gloss ? 0.68f : 0.88f;
    float nd_exp = bumpy_gloss ? 16.0f : 128.0f;
    float dr_tol = bumpy_gloss ? (0.05f + 0.12f * rough) : 0.04f;
    float dr_sig = bumpy_gloss ? 0.05f : 0.03f;
    float dp_tol = bumpy_gloss ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f);
    float3 s_acc = cs;
    float s_ws = 1.0f;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * 2;
        if (py < 0 || py >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * 2;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f || gbq.w != mid_c) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            if (nd < nd_min) continue;
            float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
            float dr = fabsf(rough - rhq.x);
            if (dr > dr_tol) continue;
            float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            if (dp > dp_tol) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float w = 0.80f * kd * powf(nd, nd_exp) * expf(-dp / sigma_ps - dr / dr_sig);
            float3 sq = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[qp]));
            s_acc.x += w * sq.x; s_acc.y += w * sq.y; s_acc.z += w * sq.z;
            s_ws += w;
        }
    }
    float isw = 1.0f / fmaxf(s_ws, 1e-8f);
    spec_out[pix] = kpcn_f3_to_h4(s_acc.x * isw, s_acc.y * isw, s_acc.z * isw);
}

extern "C" __global__ void kpcn_spatial_p2_composite_kernel(
    const KpcnHalf4* __restrict__ diff_in,
    const KpcnHalf4* __restrict__ spec_in,
    const KpcnHalf4* __restrict__ dir_in,
    const float4* __restrict__ vol_in,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, float exposure, int split_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy,
    int use_envbrdf
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;

    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;
    uint4 gbc = __ldg(&pack_gb[pix]);
    float tc = __uint_as_float(gbc.x);
    if (tc >= 0.0f) {
        int x = pix % W, y = pix / W;
        float3 nr = kpcn_unpack_oct16(gbc.y);
        float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
        float rough = rhc.x;
        unsigned int mid_c = gbc.w;
        float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

        float3 cd = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[pix]));
        float3 cs = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[pix]));
        float3 dd = kpcn_h4_to_f3(kpcn_ldg_h4(&dir_in[pix]));
        float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 2.75f;
        float3 d_acc = cd;
        float d_ws = 1.0f;

        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy * 7;
            if (py < 0 || py >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx * 7;
                if (px < 0 || px >= W) continue;
                int qp = py * W + px;
                uint4 gbq = __ldg(&pack_gb[qp]);
                float tq = __uint_as_float(gbq.x);
                if (tq < 0.0f) continue;
                float3 nrq = kpcn_unpack_oct16(gbq.y);
                float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
                if (nd < 0.72f) continue;
                float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
                float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
                if (dp > sigma_pd * 4.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float w = 0.5f * kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * ((gbq.w == mid_c) ? 1.0f : 0.35f);
                float3 dq = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[qp]));
                d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
                d_ws += w;
            }
        }
        float idw = 1.0f / fmaxf(d_ws, 1e-8f);
        float3 di = make_float3(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);

        float3 si = cs;
        if (rough >= 0.22f) {
            float sigma_ps = fmaxf(0.030f * tc, 0.012f);
            float dr_tol = 0.05f + 0.12f * rough;
            float3 s_acc = cs;
            float s_ws = 1.0f;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                int py = y + dy * 3;
                if (py < 0 || py >= H) continue;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int px = x + dx * 3;
                    if (px < 0 || px >= W) continue;
                    int qp = py * W + px;
                    uint4 gbq = __ldg(&pack_gb[qp]);
                    float tq = __uint_as_float(gbq.x);
                    if (tq < 0.0f || gbq.w != mid_c) continue;
                    float3 nrq = kpcn_unpack_oct16(gbq.y);
                    float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
                    if (nd < 0.68f) continue;
                    float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
                    float dr = fabsf(rough - rhq.x);
                    if (dr > dr_tol) continue;
                    float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
                    float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
                    if (dp > sigma_ps * 4.0f) continue;
                    float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                    float w = 0.55f * kd * powf(nd, 16.0f) * expf(-dp / sigma_ps - dr / 0.05f);
                    float3 sq = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[qp]));
                    s_acc.x += w * sq.x; s_acc.y += w * sq.y; s_acc.z += w * sq.z;
                    s_ws += w;
                }
            }
            float isw = 1.0f / fmaxf(s_ws, 1e-8f);
            si = make_float3(s_acc.x * isw, s_acc.y * isw, s_acc.z * isw);
        }

        float3 chat_d = make_float3(0.0f, 0.0f, 0.0f), chat_s = make_float3(0.0f, 0.0f, 0.0f);
        if (split_mode == 1) {
            float4 cd4 = __ldg(&chat_d_in[pix]);
            float4 cs4 = __ldg(&chat_s_in[pix]);
            chat_d = make_float3(cd4.x, cd4.y, cd4.z);
            chat_s = make_float3(cs4.x, cs4.y, cs4.z);
        }
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float wd = da.w, sf = sa.w;
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);
        if (use_envbrdf != 0) {
            float il_p = rsqrtf(fmaxf(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z, 1e-12f));
            float ndotv_p = fmaxf(-(pt.x * nr.x + pt.y * nr.y + pt.z * nr.z) * il_p, 1e-3f);
            kpcn_env_brdf_sk(make_float3(sa.x, sa.y, sa.z), sf, rough, ndotv_p, &sk0, &sk1, &sk2);
        }
        r += fmaxf(di.x + chat_d.x + dd.x, 0.0f) * dk0 + fmaxf(si.x + chat_s.x, 0.0f) * sk0;
        g += fmaxf(di.y + chat_d.y + dd.y, 0.0f) * dk1 + fmaxf(si.y + chat_s.y, 0.0f) * sk1;
        b += fmaxf(di.z + chat_d.z + dd.z, 0.0f) * dk2 + fmaxf(si.z + chat_s.z, 0.0f) * sk2;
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
        unsigned int rb = kpcn_lin_to_srgb_u8(r * exposure);
        unsigned int gb = kpcn_lin_to_srgb_u8(g * exposure);
        unsigned int bb = kpcn_lin_to_srgb_u8(b * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | 0xFF000000U;
    }
}

// ====================================================================================================
// exp_039a Lean Pure-SMEM Symmetric Conservative Specular Flux (dz == 0, zero h8, zero MLP, zero train)
// Diffuse & direct stay bit-for-bit identical to H9 (`kpcn_spatial_p0/p1/p2`), while specular runs
// strictly symmetric conservative flux: CAP=0 (fixed8: c_pq <= 1/8), CAP=2 (lazy_sym: w/(1+max(Sp,Sq))).
// ====================================================================================================

__device__ __forceinline__ float kpcn_pow16(float x) {
    float x2 = x * x; float x4 = x2 * x2; float x8 = x4 * x4; return x8 * x8;
}
__device__ __forceinline__ float kpcn_pow64(float x) {
    float x16 = kpcn_pow16(x); float x32 = x16 * x16; return x32 * x32;
}
__device__ __forceinline__ float kpcn_pow128(float x) {
    float x64 = kpcn_pow64(x); return x64 * x64;
}

template<int CAP>
__device__ __forceinline__ float kpcn_sym_spec_w_raw(
    float tp, float3 np, float rp, float htp, unsigned int midp, float3 ptp,
    int xq, int yq, uint4 gbq,
    int pass_k, float kd,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    float tq = __uint_as_float(gbq.x);
    if (tq < 0.0f || gbq.w != midp) return 0.0f;
    float2 rhq = __half22float2(*reinterpret_cast<const half2*>(&gbq.z));
    float rq = rhq.x, htq = rhq.y;
    if (pass_k == 1 && (rp < 0.12f || rq < 0.12f)) return 0.0f;
    if (pass_k == 2 && (rp < 0.22f || rq < 0.22f)) return 0.0f;
    float3 nq = kpcn_unpack_oct16(gbq.y);
    float nd = fmaxf(fminf(np.x * nq.x + np.y * nq.y + np.z * nq.z, 1.0f), 0.0f);
    float r_mean = 0.5f * (rp + rq);
    float dr = fabsf(rp - rq);
    bool is_mir = (pass_k == 0) && (r_mean < 0.055f);
    bool bumpy = (pass_k == 2) ? true : (!is_mir && r_mean >= 0.14f);
    float nd_min = is_mir ? 0.96f : (bumpy ? 0.68f : 0.88f);
    float dr_tol = is_mir ? 0.02f : (bumpy ? (0.05f + 0.12f * r_mean) : 0.04f);
    if (nd < nd_min || dr > dr_tol) return 0.0f;
    if (is_mir && (htp > 0.02f || htq > 0.02f)) {
        if (!(htp > 0.02f && htq > 0.02f && fabsf(htp - htq) <= fmaxf(0.18f * fmaxf(htp, htq), 0.20f))) {
            return 0.0f;
        }
    }
    float3 ptq = kpcn_reconstruct_rel_pos(xq, yq, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float vx = ptq.x - ptp.x, vy = ptq.y - ptp.y, vz = ptq.z - ptp.z;
    float dp_sym = fmaxf(fabsf(vx * np.x + vy * np.y + vz * np.z), fabsf(vx * nq.x + vy * nq.y + vz * nq.z));
    float t_sym = fmaxf(0.5f * (tp + tq), 0.0f);
    float sigma_ps = fmaxf(0.030f * t_sym, 0.012f);
    float dp_tol = is_mir ? (sigma_ps * 2.0f) : (bumpy ? (sigma_ps * 4.0f) : (sigma_ps * 3.5f));
    if (dp_sym > dp_tol) return 0.0f;
    float nd_p = is_mir ? kpcn_pow128(nd) : (bumpy ? kpcn_pow16(nd) : kpcn_pow128(nd));
    float dr_sig = is_mir ? 0.015f : (bumpy ? 0.05f : 0.03f);
    float k_mul = (pass_k == 0) ? 1.0f : ((pass_k == 1) ? 0.80f : 0.55f);
    float w0 = k_mul * kd * nd_p * __expf(-dp_sym / sigma_ps - dr / dr_sig);
    float lo = (CAP == 2) ? 0.002f : 0.02f;
    float hi = (CAP == 2) ? 0.995f : 0.96f;
    float u = fminf(fmaxf(w0, lo), hi);
    return (CAP == 2) ? u : (0.125f * u);
}

// Pass 0: Fixed8 (18x18 SMEM, zero extra bytes, zero extra barriers vs H9)
extern "C" __global__ void kpcn_sym_spec_p0_fixed8_kernel(
    const float4* __restrict__ diff_hist,
    const float4* __restrict__ spec_hist,
    const float4* __restrict__ dir_hist,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    const uint4*  __restrict__ pack_gb,
    KpcnHalf4* __restrict__ diff_out,
    KpcnHalf4* __restrict__ spec_out,
    KpcnHalf4* __restrict__ dir_out,
    int W, int H, int split_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ uint4     s_gb[18 * 18];
    __shared__ KpcnHalf4 s_d[18 * 18];
    __shared__ KpcnHalf4 s_s[18 * 18];
    __shared__ KpcnHalf4 s_r[18 * 18];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;

    for (int i = tid; i < 18 * 18; i += 256) {
        int ty = i / 18;
        int tx = i - ty * 18;
        int gx = bx + tx - 1;
        int gy = by + ty - 1;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int p = gy * W + gx;
            uint4 gb = __ldg(&pack_gb[p]);
            s_gb[i] = gb;
            if (__uint_as_float(gb.x) >= 0.0f) {
                float4 dv = __ldg(&diff_hist[p]);
                float4 sv = __ldg(&spec_hist[p]);
                float4 rv = __ldg(&dir_hist[p]);
                if (split_mode == 1) {
                    float4 cd = __ldg(&chat_d_in[p]);
                    float4 cs = __ldg(&chat_s_in[p]);
                    dv.x -= cd.x; dv.y -= cd.y; dv.z -= cd.z;
                    sv.x -= cs.x; sv.y -= cs.y; sv.z -= cs.z;
                }
                s_d[i] = kpcn_f3_to_h4(dv.x, dv.y, dv.z);
                s_s[i] = kpcn_f3_to_h4(sv.x, sv.y, sv.z);
                s_r[i] = kpcn_f3_to_h4(rv.x, rv.y, rv.z);
            } else {
                KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
                s_d[i] = z; s_s[i] = z; s_r[i] = z;
            }
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
            KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
            s_d[i] = z; s_s[i] = z; s_r[i] = z;
        }
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 1) * 18 + ((int)threadIdx.x + 1);
    uint4 gbc = s_gb[si];
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) {
        KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
        diff_out[pix] = z; spec_out[pix] = z; dir_out[pix] = z;
        return;
    }

    float3 nr = kpcn_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
    float rough = rhc.x, ht_c = rhc.y;
    unsigned int mid_c = gbc.w;
    float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

    float3 cd = kpcn_h4_to_f3(s_d[si]);
    float3 cs = kpcn_h4_to_f3(s_s[si]);
    float3 cr = kpcn_h4_to_f3(s_r[si]);

    float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 1.25f;
    float sigma_pr = fmaxf(0.022f * tc, 0.009f);
    float3 d_acc = cd, r_acc = cr, s_acc = cs;
    float d_ws = 1.0f, r_ws = 1.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int qi = si + dy * 18 + dx;
            uint4 gbq = s_gb[qi];
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float3 ptq = kpcn_reconstruct_rel_pos(x + dx, y + dy, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            bool same_m = (gbq.w == mid_c);
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);

            if (nd >= 0.72f && dp <= sigma_pd * 4.0f) {
                float3 dq = kpcn_h4_to_f3(s_d[qi]);
                float w = kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * (same_m ? 1.0f : 0.35f);
                d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
                d_ws += w;
            }
            if (same_m && nd >= 0.85f && dp <= sigma_pr * 3.5f) {
                float3 rq = kpcn_h4_to_f3(s_r[qi]);
                float wr = 0.225f * powf(nd, 128.0f) * expf(-dp / sigma_pr);
                r_acc.x += wr * rq.x; r_acc.y += wr * rq.y; r_acc.z += wr * rq.z;
                r_ws += wr;
            }
            float cs_pq = kpcn_sym_spec_w_raw<0>(
                tc, nr, rough, ht_c, mid_c, pt, x + dx, y + dy, gbq, 0, kd,
                W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
            );
            if (cs_pq > 0.0f) {
                float3 sq = kpcn_h4_to_f3(s_s[qi]);
                s_acc.x += cs_pq * (sq.x - cs.x);
                s_acc.y += cs_pq * (sq.y - cs.y);
                s_acc.z += cs_pq * (sq.z - cs.z);
            }
        }
    }

    float idw = 1.0f / fmaxf(d_ws, 1e-8f);
    float irw = 1.0f / fmaxf(r_ws, 1e-8f);
    diff_out[pix] = kpcn_f3_to_h4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);
    dir_out[pix]  = kpcn_f3_to_h4(r_acc.x * irw, r_acc.y * irw, r_acc.z * irw);
    spec_out[pix] = kpcn_f3_to_h4(s_acc.x, s_acc.y, s_acc.z);
}

// Pass 0: LazySym (20x20 s_gb + 18x18 s_S in SMEM, zero extra DRAM/launch)
extern "C" __global__ void kpcn_sym_spec_p0_lazy_kernel(
    const float4* __restrict__ diff_hist,
    const float4* __restrict__ spec_hist,
    const float4* __restrict__ dir_hist,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    const uint4*  __restrict__ pack_gb,
    KpcnHalf4* __restrict__ diff_out,
    KpcnHalf4* __restrict__ spec_out,
    KpcnHalf4* __restrict__ dir_out,
    int W, int H, int split_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ uint4     s_gb[20 * 20];
    __shared__ KpcnHalf4 s_d[18 * 18];
    __shared__ KpcnHalf4 s_s[18 * 18];
    __shared__ KpcnHalf4 s_r[18 * 18];
    __shared__ float     s_S[18 * 18];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;

    for (int i = tid; i < 20 * 20; i += 256) {
        int ty = i / 20;
        int tx = i - ty * 20;
        int gx = bx + tx - 2;
        int gy = by + ty - 2;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            s_gb[i] = __ldg(&pack_gb[gy * W + gx]);
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        }
    }
    for (int i = tid; i < 18 * 18; i += 256) {
        int ty = i / 18;
        int tx = i - ty * 18;
        int gx = bx + tx - 1;
        int gy = by + ty - 1;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int p = gy * W + gx;
            float4 dv = __ldg(&diff_hist[p]);
            float4 sv = __ldg(&spec_hist[p]);
            float4 rv = __ldg(&dir_hist[p]);
            if (split_mode == 1) {
                float4 cd = __ldg(&chat_d_in[p]);
                float4 cs = __ldg(&chat_s_in[p]);
                dv.x -= cd.x; dv.y -= cd.y; dv.z -= cd.z;
                sv.x -= cs.x; sv.y -= cs.y; sv.z -= cs.z;
            }
            s_d[i] = kpcn_f3_to_h4(dv.x, dv.y, dv.z);
            s_s[i] = kpcn_f3_to_h4(sv.x, sv.y, sv.z);
            s_r[i] = kpcn_f3_to_h4(rv.x, rv.y, rv.z);
        } else {
            KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
            s_d[i] = z; s_s[i] = z; s_r[i] = z;
        }
    }
    __syncthreads();

    // Compute exact S_p for all 18x18 sites in SMEM using the 20x20 s_gb halo
    for (int i = tid; i < 18 * 18; i += 256) {
        int ly = i / 18;
        int lx = i - ly * 18;
        int gi = (ly + 1) * 20 + (lx + 1);
        uint4 gbp = s_gb[gi];
        float tp = __uint_as_float(gbp.x);
        if (tp < 0.0f) {
            s_S[i] = 0.0f;
            continue;
        }
        int gx = bx + lx - 1;
        int gy = by + ly - 1;
        float3 np = kpcn_unpack_oct16(gbp.y);
        float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
        float3 ptp = kpcn_reconstruct_rel_pos(gx, gy, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
        float sp = 0.0f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                sp += kpcn_sym_spec_w_raw<2>(
                    tp, np, rhp.x, rhp.y, gbp.w, ptp, gx + dx, gy + dy, s_gb[gi + dy * 20 + dx],
                    0, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
                );
            }
        }
        s_S[i] = sp;
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 1) * 18 + ((int)threadIdx.x + 1);
    int gi = ((int)threadIdx.y + 2) * 20 + ((int)threadIdx.x + 2);
    uint4 gbc = s_gb[gi];
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) {
        KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
        diff_out[pix] = z; spec_out[pix] = z; dir_out[pix] = z;
        return;
    }

    float3 nr = kpcn_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
    float rough = rhc.x, ht_c = rhc.y;
    unsigned int mid_c = gbc.w;
    float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    float sp_c = s_S[si];

    float3 cd = kpcn_h4_to_f3(s_d[si]);
    float3 cs = kpcn_h4_to_f3(s_s[si]);
    float3 cr = kpcn_h4_to_f3(s_r[si]);

    float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 1.25f;
    float sigma_pr = fmaxf(0.022f * tc, 0.009f);
    float3 d_acc = cd, r_acc = cr, s_acc = cs;
    float d_ws = 1.0f, r_ws = 1.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int qi = si + dy * 18 + dx;
            uint4 gbq = s_gb[gi + dy * 20 + dx];
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float3 ptq = kpcn_reconstruct_rel_pos(x + dx, y + dy, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            bool same_m = (gbq.w == mid_c);
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);

            if (nd >= 0.72f && dp <= sigma_pd * 4.0f) {
                float3 dq = kpcn_h4_to_f3(s_d[qi]);
                float w = kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * (same_m ? 1.0f : 0.35f);
                d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
                d_ws += w;
            }
            if (same_m && nd >= 0.85f && dp <= sigma_pr * 3.5f) {
                float3 rq = kpcn_h4_to_f3(s_r[qi]);
                float wr = 0.225f * powf(nd, 128.0f) * expf(-dp / sigma_pr);
                r_acc.x += wr * rq.x; r_acc.y += wr * rq.y; r_acc.z += wr * rq.z;
                r_ws += wr;
            }
            float w_raw = kpcn_sym_spec_w_raw<2>(
                tc, nr, rough, ht_c, mid_c, pt, x + dx, y + dy, gbq, 0, kd,
                W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
            );
            if (w_raw > 0.0f) {
                float cs_pq = w_raw / (1.0f + fmaxf(sp_c, s_S[qi]));
                float3 sq = kpcn_h4_to_f3(s_s[qi]);
                s_acc.x += cs_pq * (sq.x - cs.x);
                s_acc.y += cs_pq * (sq.y - cs.y);
                s_acc.z += cs_pq * (sq.z - cs.z);
            }
        }
    }

    float idw = 1.0f / fmaxf(d_ws, 1e-8f);
    float irw = 1.0f / fmaxf(r_ws, 1e-8f);
    diff_out[pix] = kpcn_f3_to_h4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);
    dir_out[pix]  = kpcn_f3_to_h4(r_acc.x * irw, r_acc.y * irw, r_acc.z * irw);
    spec_out[pix] = kpcn_f3_to_h4(s_acc.x, s_acc.y, s_acc.z);
}

// Pass 1: Fixed8 (matches H9 __ldg layout, symmetric fixed8 specular)
extern "C" __global__ void kpcn_sym_spec_p1_fixed8_kernel(
    const KpcnHalf4* __restrict__ diff_in,
    const KpcnHalf4* __restrict__ spec_in,
    const uint4*     __restrict__ pack_gb,
    KpcnHalf4* __restrict__ diff_out,
    KpcnHalf4* __restrict__ spec_out,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    uint4 gbc = __ldg(&pack_gb[pix]);
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) {
        KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
        diff_out[pix] = z; spec_out[pix] = z;
        return;
    }

    int x = pix % W, y = pix / W;
    float3 nr = kpcn_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
    float rough = rhc.x, ht_c = rhc.y;
    unsigned int mid_c = gbc.w;
    float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

    float3 cd = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[pix]));
    float3 cs = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[pix]));
    float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 1.75f;
    float3 d_acc = cd;
    float d_ws = 1.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * 3;
        if (py < 0 || py >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * 3;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            if (nd < 0.72f) continue;
            float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            if (dp > sigma_pd * 4.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float w = kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * ((gbq.w == mid_c) ? 1.0f : 0.35f);
            float3 dq = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[qp]));
            d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
            d_ws += w;
        }
    }
    float idw = 1.0f / fmaxf(d_ws, 1e-8f);
    diff_out[pix] = kpcn_f3_to_h4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);

    if (rough < 0.12f) {
        spec_out[pix] = kpcn_f3_to_h4(cs.x, cs.y, cs.z);
        return;
    }
    float3 s_acc = cs;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * 2;
        if (py < 0 || py >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * 2;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float cs_pq = kpcn_sym_spec_w_raw<0>(
                tc, nr, rough, ht_c, mid_c, pt, px, py, gbq, 1, kd,
                W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
            );
            if (cs_pq > 0.0f) {
                float3 sq = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[qp]));
                s_acc.x += cs_pq * (sq.x - cs.x);
                s_acc.y += cs_pq * (sq.y - cs.y);
                s_acc.z += cs_pq * (sq.z - cs.z);
            }
        }
    }
    spec_out[pix] = kpcn_f3_to_h4(s_acc.x, s_acc.y, s_acc.z);
}

// Pass 1: LazySym (24x24 s_gb + 20x20 s_S in SMEM for stride=2 specular; diffuse stride=3 stays __ldg)
extern "C" __global__ void kpcn_sym_spec_p1_lazy_kernel(
    const KpcnHalf4* __restrict__ diff_in,
    const KpcnHalf4* __restrict__ spec_in,
    const uint4*     __restrict__ pack_gb,
    KpcnHalf4* __restrict__ diff_out,
    KpcnHalf4* __restrict__ spec_out,
    int W, int H,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    __shared__ uint4 s_gb[24 * 24];
    __shared__ float s_S[20 * 20];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;

    for (int i = tid; i < 24 * 24; i += 256) {
        int uy = i / 24;
        int ux_ = i - uy * 24;
        int gx = bx + ux_ - 4;
        int gy = by + uy - 4;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            s_gb[i] = __ldg(&pack_gb[gy * W + gx]);
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        }
    }
    __syncthreads();

    for (int i = tid; i < 20 * 20; i += 256) {
        int sy = i / 20;
        int sx = i - sy * 20;
        int gi = (sy + 2) * 24 + (sx + 2);
        uint4 gbp = s_gb[gi];
        float tp = __uint_as_float(gbp.x);
        if (tp < 0.0f) { s_S[i] = 0.0f; continue; }
        float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
        if (rhp.x < 0.12f) { s_S[i] = 0.0f; continue; }
        int gx = bx + sx - 2;
        int gy = by + sy - 2;
        float3 np = kpcn_unpack_oct16(gbp.y);
        float3 ptp = kpcn_reconstruct_rel_pos(gx, gy, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
        float sp = 0.0f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                sp += kpcn_sym_spec_w_raw<2>(
                    tp, np, rhp.x, rhp.y, gbp.w, ptp, gx + dx * 2, gy + dy * 2,
                    s_gb[gi + (dy * 2) * 24 + (dx * 2)], 1, kd,
                    W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
                );
            }
        }
        s_S[i] = sp;
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int si = ((int)threadIdx.y + 2) * 20 + ((int)threadIdx.x + 2);
    int gi = ((int)threadIdx.y + 4) * 24 + ((int)threadIdx.x + 4);
    uint4 gbc = s_gb[gi];
    float tc = __uint_as_float(gbc.x);
    if (tc < 0.0f) {
        KpcnHalf4 z = kpcn_f3_to_h4(0.0f, 0.0f, 0.0f);
        diff_out[pix] = z; spec_out[pix] = z;
        return;
    }

    float3 nr = kpcn_unpack_oct16(gbc.y);
    float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
    float rough = rhc.x, ht_c = rhc.y;
    unsigned int mid_c = gbc.w;
    float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

    float3 cd = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[pix]));
    float3 cs = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[pix]));
    float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 1.75f;
    float3 d_acc = cd;
    float d_ws = 1.0f;

    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * 3;
        if (py < 0 || py >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * 3;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            uint4 gbq = __ldg(&pack_gb[qp]);
            float tq = __uint_as_float(gbq.x);
            if (tq < 0.0f) continue;
            float3 nrq = kpcn_unpack_oct16(gbq.y);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            if (nd < 0.72f) continue;
            float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
            float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            if (dp > sigma_pd * 4.0f) continue;
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float w = kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * ((gbq.w == mid_c) ? 1.0f : 0.35f);
            float3 dq = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[qp]));
            d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
            d_ws += w;
        }
    }
    float idw = 1.0f / fmaxf(d_ws, 1e-8f);
    diff_out[pix] = kpcn_f3_to_h4(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);

    if (rough < 0.12f) {
        spec_out[pix] = kpcn_f3_to_h4(cs.x, cs.y, cs.z);
        return;
    }
    float sp_c = s_S[si];
    float3 s_acc = cs;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * 2;
        if (py < 0 || py >= H) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * 2;
            if (px < 0 || px >= W) continue;
            uint4 gbq = s_gb[gi + (dy * 2) * 24 + (dx * 2)];
            float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
            float w_raw = kpcn_sym_spec_w_raw<2>(
                tc, nr, rough, ht_c, mid_c, pt, px, py, gbq, 1, kd,
                W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
            );
            if (w_raw > 0.0f) {
                float cs_pq = w_raw / (1.0f + fmaxf(sp_c, s_S[si + (dy * 2) * 20 + (dx * 2)]));
                float3 sq = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[py * W + px]));
                s_acc.x += cs_pq * (sq.x - cs.x);
                s_acc.y += cs_pq * (sq.y - cs.y);
                s_acc.z += cs_pq * (sq.z - cs.z);
            }
        }
    }
    spec_out[pix] = kpcn_f3_to_h4(s_acc.x, s_acc.y, s_acc.z);
}

// Pass 2 + Composite: Fixed8 (matches H9 __ldg layout, symmetric fixed8 specular)
extern "C" __global__ void kpcn_sym_spec_p2_comp_fixed8_kernel(
    const KpcnHalf4* __restrict__ diff_in,
    const KpcnHalf4* __restrict__ spec_in,
    const KpcnHalf4* __restrict__ dir_in,
    const float4* __restrict__ vol_in,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, float exposure, int split_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy,
    int use_envbrdf
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;

    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;
    uint4 gbc = __ldg(&pack_gb[pix]);
    float tc = __uint_as_float(gbc.x);
    if (tc >= 0.0f) {
        int x = pix % W, y = pix / W;
        float3 nr = kpcn_unpack_oct16(gbc.y);
        float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
        float rough = rhc.x, ht_c = rhc.y;
        unsigned int mid_c = gbc.w;
        float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

        float3 cd = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[pix]));
        float3 cs = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[pix]));
        float3 dd = kpcn_h4_to_f3(kpcn_ldg_h4(&dir_in[pix]));
        float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 2.75f;
        float3 d_acc = cd;
        float d_ws = 1.0f;

        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy * 7;
            if (py < 0 || py >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx * 7;
                if (px < 0 || px >= W) continue;
                int qp = py * W + px;
                uint4 gbq = __ldg(&pack_gb[qp]);
                float tq = __uint_as_float(gbq.x);
                if (tq < 0.0f) continue;
                float3 nrq = kpcn_unpack_oct16(gbq.y);
                float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
                if (nd < 0.72f) continue;
                float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
                float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
                if (dp > sigma_pd * 4.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float w = 0.5f * kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * ((gbq.w == mid_c) ? 1.0f : 0.35f);
                float3 dq = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[qp]));
                d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
                d_ws += w;
            }
        }
        float idw = 1.0f / fmaxf(d_ws, 1e-8f);
        float3 di = make_float3(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);

        float3 si = cs;
        if (rough >= 0.22f) {
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                int py = y + dy * 3;
                if (py < 0 || py >= H) continue;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int px = x + dx * 3;
                    if (px < 0 || px >= W) continue;
                    int qp = py * W + px;
                    uint4 gbq = __ldg(&pack_gb[qp]);
                    float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                    float cs_pq = kpcn_sym_spec_w_raw<0>(
                        tc, nr, rough, ht_c, mid_c, pt, px, py, gbq, 2, kd,
                        W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
                    );
                    if (cs_pq > 0.0f) {
                        float3 sq = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[qp]));
                        si.x += cs_pq * (sq.x - cs.x);
                        si.y += cs_pq * (sq.y - cs.y);
                        si.z += cs_pq * (sq.z - cs.z);
                    }
                }
            }
        }

        float3 chat_d = make_float3(0.0f, 0.0f, 0.0f), chat_s = make_float3(0.0f, 0.0f, 0.0f);
        if (split_mode == 1) {
            float4 cd4 = __ldg(&chat_d_in[pix]);
            float4 cs4 = __ldg(&chat_s_in[pix]);
            chat_d = make_float3(cd4.x, cd4.y, cd4.z);
            chat_s = make_float3(cs4.x, cs4.y, cs4.z);
        }
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float wd = da.w, sf = sa.w;
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);
        if (use_envbrdf != 0) {
            float il_p = rsqrtf(fmaxf(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z, 1e-12f));
            float ndotv_p = fmaxf(-(pt.x * nr.x + pt.y * nr.y + pt.z * nr.z) * il_p, 1e-3f);
            kpcn_env_brdf_sk(make_float3(sa.x, sa.y, sa.z), sf, rough, ndotv_p, &sk0, &sk1, &sk2);
        }
        r += fmaxf(di.x + chat_d.x + dd.x, 0.0f) * dk0 + fmaxf(si.x + chat_s.x, 0.0f) * sk0;
        g += fmaxf(di.y + chat_d.y + dd.y, 0.0f) * dk1 + fmaxf(si.y + chat_s.y, 0.0f) * sk1;
        b += fmaxf(di.z + chat_d.z + dd.z, 0.0f) * dk2 + fmaxf(si.z + chat_s.z, 0.0f) * sk2;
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
        unsigned int rb = kpcn_lin_to_srgb_u8(r * exposure);
        unsigned int gb = kpcn_lin_to_srgb_u8(g * exposure);
        unsigned int bb = kpcn_lin_to_srgb_u8(b * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | 0xFF000000U;
    }
}

// Pass 2 + Composite: LazySym (28x28 s_gb + 22x22 s_S in SMEM for stride=3 specular; diffuse stride=7 stays __ldg)
extern "C" __global__ void kpcn_sym_spec_p2_comp_lazy_kernel(
    const KpcnHalf4* __restrict__ diff_in,
    const KpcnHalf4* __restrict__ spec_in,
    const KpcnHalf4* __restrict__ dir_in,
    const float4* __restrict__ vol_in,
    const uint4*  __restrict__ pack_gb,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float4* __restrict__ chat_d_in,
    const float4* __restrict__ chat_s_in,
    float* __restrict__ out_rgb,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, float exposure, int split_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy,
    int use_envbrdf
) {
    __shared__ uint4 s_gb[28 * 28];
    __shared__ float s_S[22 * 22];

    int bx = (int)blockIdx.x * 16;
    int by = (int)blockIdx.y * 16;
    int tid = (int)threadIdx.y * 16 + (int)threadIdx.x;

    for (int i = tid; i < 28 * 28; i += 256) {
        int uy = i / 28;
        int ux_ = i - uy * 28;
        int gx = bx + ux_ - 6;
        int gy = by + uy - 6;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            s_gb[i] = __ldg(&pack_gb[gy * W + gx]);
        } else {
            s_gb[i] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        }
    }
    __syncthreads();

    for (int i = tid; i < 22 * 22; i += 256) {
        int sy = i / 22;
        int sx = i - sy * 22;
        int gi = (sy + 3) * 28 + (sx + 3);
        uint4 gbp = s_gb[gi];
        float tp = __uint_as_float(gbp.x);
        if (tp < 0.0f) { s_S[i] = 0.0f; continue; }
        float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
        if (rhp.x < 0.22f) { s_S[i] = 0.0f; continue; }
        int gx = bx + sx - 3;
        int gy = by + sy - 3;
        float3 np = kpcn_unpack_oct16(gbp.y);
        float3 ptp = kpcn_reconstruct_rel_pos(gx, gy, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
        float sp = 0.0f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                sp += kpcn_sym_spec_w_raw<2>(
                    tp, np, rhp.x, rhp.y, gbp.w, ptp, gx + dx * 3, gy + dy * 3,
                    s_gb[gi + (dy * 3) * 28 + (dx * 3)], 2, kd,
                    W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
                );
            }
        }
        s_S[i] = sp;
    }
    __syncthreads();

    int x = bx + (int)threadIdx.x;
    int y = by + (int)threadIdx.y;
    if (x >= W || y >= H) return;
    int pix = y * W + x;
    int s_idx = ((int)threadIdx.y + 3) * 22 + ((int)threadIdx.x + 3);
    int gi = ((int)threadIdx.y + 6) * 28 + ((int)threadIdx.x + 6);

    float4 em = __ldg(&g_emit[pix]);
    float r = em.x, g = em.y, b = em.z;
    uint4 gbc = s_gb[gi];
    float tc = __uint_as_float(gbc.x);
    if (tc >= 0.0f) {
        float3 nr = kpcn_unpack_oct16(gbc.y);
        float2 rhc = __half22float2(*reinterpret_cast<const half2*>(&gbc.z));
        float rough = rhc.x, ht_c = rhc.y;
        unsigned int mid_c = gbc.w;
        float3 pt = kpcn_reconstruct_rel_pos(x, y, tc, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);

        float3 cd = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[pix]));
        float3 cs = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[pix]));
        float3 dd = kpcn_h4_to_f3(kpcn_ldg_h4(&dir_in[pix]));
        float sigma_pd = fmaxf(0.045f * tc, 0.018f) * 2.75f;
        float3 d_acc = cd;
        float d_ws = 1.0f;

        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy * 7;
            if (py < 0 || py >= H) continue;
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx * 7;
                if (px < 0 || px >= W) continue;
                int qp = py * W + px;
                uint4 gbq = __ldg(&pack_gb[qp]);
                float tq = __uint_as_float(gbq.x);
                if (tq < 0.0f) continue;
                float3 nrq = kpcn_unpack_oct16(gbq.y);
                float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
                if (nd < 0.72f) continue;
                float3 ptq = kpcn_reconstruct_rel_pos(px, py, tq, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
                float dp = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
                if (dp > sigma_pd * 4.0f) continue;
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                float w = 0.5f * kd * powf(nd, 64.0f) * expf(-dp / sigma_pd) * ((gbq.w == mid_c) ? 1.0f : 0.35f);
                float3 dq = kpcn_h4_to_f3(kpcn_ldg_h4(&diff_in[qp]));
                d_acc.x += w * dq.x; d_acc.y += w * dq.y; d_acc.z += w * dq.z;
                d_ws += w;
            }
        }
        float idw = 1.0f / fmaxf(d_ws, 1e-8f);
        float3 di = make_float3(d_acc.x * idw, d_acc.y * idw, d_acc.z * idw);

        float3 si = cs;
        if (rough >= 0.22f) {
            float sp_c = s_S[s_idx];
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                int py = y + dy * 3;
                if (py < 0 || py >= H) continue;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int px = x + dx * 3;
                    if (px < 0 || px >= W) continue;
                    uint4 gbq = s_gb[gi + (dy * 3) * 28 + (dx * 3)];
                    float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                    float w_raw = kpcn_sym_spec_w_raw<2>(
                        tc, nr, rough, ht_c, mid_c, pt, px, py, gbq, 2, kd,
                        W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy
                    );
                    if (w_raw > 0.0f) {
                        float cs_pq = w_raw / (1.0f + fmaxf(sp_c, s_S[s_idx + (dy * 3) * 22 + (dx * 3)]));
                        float3 sq = kpcn_h4_to_f3(kpcn_ldg_h4(&spec_in[py * W + px]));
                        si.x += cs_pq * (sq.x - cs.x);
                        si.y += cs_pq * (sq.y - cs.y);
                        si.z += cs_pq * (sq.z - cs.z);
                    }
                }
            }
        }

        float3 chat_d = make_float3(0.0f, 0.0f, 0.0f), chat_s = make_float3(0.0f, 0.0f, 0.0f);
        if (split_mode == 1) {
            float4 cd4 = __ldg(&chat_d_in[pix]);
            float4 cs4 = __ldg(&chat_s_in[pix]);
            chat_d = make_float3(cd4.x, cd4.y, cd4.z);
            chat_s = make_float3(cs4.x, cs4.y, cs4.z);
        }
        float4 da = __ldg(&g_diff_alb[pix]);
        float4 sa = __ldg(&g_spec_alb[pix]);
        float wd = da.w, sf = sa.w;
        float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
        float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);
        if (use_envbrdf != 0) {
            float il_p = rsqrtf(fmaxf(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z, 1e-12f));
            float ndotv_p = fmaxf(-(pt.x * nr.x + pt.y * nr.y + pt.z * nr.z) * il_p, 1e-3f);
            kpcn_env_brdf_sk(make_float3(sa.x, sa.y, sa.z), sf, rough, ndotv_p, &sk0, &sk1, &sk2);
        }
        r += fmaxf(di.x + chat_d.x + dd.x, 0.0f) * dk0 + fmaxf(si.x + chat_s.x, 0.0f) * sk0;
        g += fmaxf(di.y + chat_d.y + dd.y, 0.0f) * dk1 + fmaxf(si.y + chat_s.y, 0.0f) * sk1;
        b += fmaxf(di.z + chat_d.z + dd.z, 0.0f) * dk2 + fmaxf(si.z + chat_s.z, 0.0f) * sk2;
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
        unsigned int rb = kpcn_lin_to_srgb_u8(r * exposure);
        unsigned int gb = kpcn_lin_to_srgb_u8(g * exposure);
        unsigned int bb = kpcn_lin_to_srgb_u8(b * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | 0xFF000000U;
    }
}

// Audit kernel: emits exact raw weights (8 slots per pixel) + S_p from the identical device helper
// so host checks sym_err == 0, max_prin_viol == 0, and FP64 cons_err < 1e-8 directly against GPU output.
extern "C" __global__ void kpcn_sym_spec_audit_edges_kernel(
    const uint4* __restrict__ pack_gb,
    float* __restrict__ w_out, // [W*H*8] row-major dy,dx skipping (0,0)
    float* __restrict__ s_out, // [W*H]
    int W, int H, int pass_k, int cap_mode,
    float fx, float fy, float fz,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float jx, float jy
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= W * H) return;
    int x = pix % W, y = pix / W;
    int stride = (pass_k == 0) ? 1 : ((pass_k == 1) ? 2 : 3);
    uint4 gbp = __ldg(&pack_gb[pix]);
    float tp = __uint_as_float(gbp.x);
    float sp = 0.0f;
    if (tp < 0.0f) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) w_out[pix * 8 + s] = 0.0f;
        s_out[pix] = 0.0f;
        return;
    }
    float3 np = kpcn_unpack_oct16(gbp.y);
    float2 rhp = __half22float2(*reinterpret_cast<const half2*>(&gbp.z));
    float3 ptp = kpcn_reconstruct_rel_pos(x, y, tp, W, H, jx, jy, fx, fy, fz, rx, ry, rz, ux, uy, uz);
    int slot = 0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * stride, py = y + dy * stride;
            float w = 0.0f;
            if (px >= 0 && px < W && py >= 0 && py < H) {
                uint4 gbq = __ldg(&pack_gb[py * W + px]);
                float kd = ((dx != 0) ? 0.70f : 1.0f) * ((dy != 0) ? 0.70f : 1.0f);
                if (cap_mode == 2) {
                    w = kpcn_sym_spec_w_raw<2>(tp, np, rhp.x, rhp.y, gbp.w, ptp, px, py, gbq, pass_k, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
                } else {
                    w = kpcn_sym_spec_w_raw<0>(tp, np, rhp.x, rhp.y, gbp.w, ptp, px, py, gbq, pass_k, kd, W, H, fx, fy, fz, rx, ry, rz, ux, uy, uz, jx, jy);
                }
            }
            w_out[pix * 8 + slot] = w;
            sp += w;
            slot++;
        }
    }
    s_out[pix] = sp;
}

// =================================================================================================
// exp_040 OPT-2: Fused 16x16 SMEM-tiled temporal reproject + blend for NoSplitFixedEMA (u18/u19/T9/T19)
// Eliminates 152 B/px dead intermediate writes + 144 B/px dead reads + 8x global DRAM cap_l gathers!
// Exact mathematical parity with kpcn_temporal_reproject_kernel + kpcn_update_state_and_blend_kernel
// when uniform_null == 1 && split_mode == 0.
// =================================================================================================
extern "C" __global__ void kpcn_reproject_blend_nosplit_kernel(
    const float4* __restrict__ diff_raw,
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float*  __restrict__ spec_hit_t,
    const float4* __restrict__ diff_hist_prev,
    const float4* __restrict__ spec_hist_prev,
    const float4* __restrict__ dir_hist_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float4* __restrict__ diff_hist_out,
    float4* __restrict__ spec_hist_out,
    float4* __restrict__ dir_hist_out,
    uint4*  __restrict__ pack_gb_out,
    float cx, float cy, float cz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float pjx, float pjy,
    int W, int H, int has_prev
) {
    __shared__ float s_slum[18 * 18];
    __shared__ unsigned int s_mid[18 * 18];

    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 16, by = blockIdx.y * 16;
    int tid = ty * 16 + tx;
    for (int i = tid; i < 18 * 18; i += 256) {
        int lx = i % 18, ly = i / 18;
        int gx = bx + lx - 1, gy = by + ly - 1;
        float sl = -1.0f;
        unsigned int md = 0xFFFFFFFFU;
        if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
            int qp = gy * W + gx;
            if (__ldg(&g_pos_t[qp]).w >= 0.0f) {
                md = __ldg(&g_mat_id[qp]);
                float4 sq = __ldg(&spec_raw[qp]);
                if (isfinite(sq.x) && isfinite(sq.y) && isfinite(sq.z)) {
                    sl = fmaxf(kpcn_luma3(sq.x, sq.y, sq.z), 0.0f);
                }
            }
        }
        s_slum[i] = sl;
        s_mid[i] = md;
    }
    __syncthreads();

    int x = bx + tx, y = by + ty;
    if (x >= W || y >= H) return;
    int pix = y * W + x;

    float4 pt = __ldg(&g_pos_t[pix]);
    if (pt.w < 0.0f) {
        diff_hist_out[pix] = make_float4(0, 0, 0, 0);
        spec_hist_out[pix] = make_float4(0, 0, 0, 0);
        dir_hist_out[pix] = make_float4(0, 0, 0, 0);
        pack_gb_out[pix] = make_uint4(__float_as_uint(-1.0f), 0U, 0U, 0U);
        return;
    }

    float4 cur_d = __ldg(&diff_raw[pix]);
    float4 cur_s = __ldg(&spec_raw[pix]);
    float4 rc = __ldg(&direct_raw[pix]);
    if (!isfinite(cur_d.x) || !isfinite(cur_d.y) || !isfinite(cur_d.z)) cur_d = make_float4(0, 0, 0, 0);
    if (!isfinite(cur_s.x) || !isfinite(cur_s.y) || !isfinite(cur_s.z)) cur_s = make_float4(0, 0, 0, 0);

    float4 nr = __ldg(&g_norm_r[pix]);
    float rough = nr.w;
    unsigned int mid_c = s_mid[(ty + 1) * 18 + (tx + 1)];

    if (rough >= 0.08f) {
        float lum_s = kpcn_luma3(cur_s.x, cur_s.y, cur_s.z);
        float ns_acc = 0.0f, ns_cnt = 0.0f;
        #pragma unroll
        for (int dy = 0; dy <= 2; ++dy) {
            #pragma unroll
            for (int dx = 0; dx <= 2; ++dx) {
                if (dx == 1 && dy == 1) continue;
                int si = (ty + dy) * 18 + (tx + dx);
                float sl = s_slum[si];
                if (sl >= 0.0f && s_mid[si] == mid_c) {
                    ns_acc += sl;
                    ns_cnt += 1.0f;
                }
            }
        }
        if (ns_cnt >= 2.0f) {
            float cap_l = 16.0f * (ns_acc / ns_cnt) + 6.0f;
            if (lum_s > cap_l) {
                float sc = cap_l / fmaxf(lum_s, 1e-6f);
                cur_s.x *= sc; cur_s.y *= sc; cur_s.z *= sc;
            }
        }
    }

    float sht = (spec_hit_t != nullptr) ? __ldg(&spec_hit_t[pix]) : -1.0f;
    half2 rh_pk = __floats2half2_rn(rough, fminf(fmaxf(sht, -1.0f), 65000.0f));
    pack_gb_out[pix] = make_uint4(__float_as_uint(pt.w), kpcn_pack_oct16(nr.x, nr.y, nr.z), *reinterpret_cast<unsigned int*>(&rh_pk), mid_c);

    if (!has_prev) {
        diff_hist_out[pix] = make_float4(cur_d.x, cur_d.y, cur_d.z, 1.0f);
        spec_hist_out[pix] = make_float4(cur_s.x, cur_s.y, cur_s.z, 1.0f);
        dir_hist_out[pix] = make_float4(fmaxf(rc.x, 0.0f), fmaxf(rc.y, 0.0f), fmaxf(rc.z, 0.0f), 1.0f);
        return;
    }

    float2 mv = __ldg(&g_motion[pix]);
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;
    int ix0 = (int)floorf(fx), iy0 = (int)floorf(fy);
    float wx = fx - (float)ix0, wy = fy - (float)iy0;
    float plane_tol = fmaxf(0.055f * pt.w, 0.024f);

    float wd_sum = 0.0f, ws_surf = 0.0f;
    float3 acc_d = make_float3(0, 0, 0);
    float3 acc_dir = make_float3(0, 0, 0);
    float3 acc_s_surf = make_float3(0, 0, 0);

    #pragma unroll
    for (int dy = 0; dy <= 1; ++dy) {
        int py = iy0 + dy;
        if (py < 0 || py >= H) continue;
        float wy_k = (dy == 0) ? (1.0f - wy) : wy;
        #pragma unroll
        for (int dx = 0; dx <= 1; ++dx) {
            int px = ix0 + dx;
            if (px < 0 || px >= W) continue;
            float bw = ((dx == 0) ? (1.0f - wx) : wx) * wy_k;
            if (bw < 1e-4f) continue;
            int qp = py * W + px;
            float4 ptq = __ldg(&g_pos_t_prev[qp]);
            if (ptq.w < 0.0f) continue;
            if (__ldg(&g_mat_id_prev[qp]) != mid_c) continue;
            float4 nrq = __ldg(&g_norm_r_prev[qp]);
            float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (nd < 0.72f) continue;
            float d_plane = fabsf((ptq.x - pt.x) * nr.x + (ptq.y - pt.y) * nr.y + (ptq.z - pt.z) * nr.z);
            if (d_plane > plane_tol) continue;

            float4 dh = __ldg(&diff_hist_prev[qp]);
            float4 rh = __ldg(&dir_hist_prev[qp]);
            acc_d.x += bw * dh.x; acc_d.y += bw * dh.y; acc_d.z += bw * dh.z;
            acc_dir.x += bw * rh.x; acc_dir.y += bw * rh.y; acc_dir.z += bw * rh.z;
            wd_sum += bw;

            if (fabsf(rough - nrq.w) < 0.06f) {
                float4 sh = __ldg(&spec_hist_prev[qp]);
                acc_s_surf.x += bw * sh.x; acc_s_surf.y += bw * sh.y; acc_s_surf.z += bw * sh.z;
                ws_surf += bw;
            }
        }
    }

    float3 dp = make_float3(0, 0, 0), rp = make_float3(0, 0, 0);
    float dpw = 0.0f;
    if (wd_sum > 1e-4f) {
        float inv = 1.0f / wd_sum;
        dp = make_float3(acc_d.x * inv, acc_d.y * inv, acc_d.z * inv);
        rp = make_float3(acc_dir.x * inv, acc_dir.y * inv, acc_dir.z * inv);
        dpw = fminf(wd_sum, 1.0f);
    }

    float3 acc_s = acc_s_surf;
    float ws_sum = ws_surf;
    if (rough < 0.32f && sht > 0.02f) {
        float vx = pt.x - cx, vy = pt.y - cy, vz = pt.z - cz;
        float inv_v = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-12f));
        float dxv = vx * inv_v, dyv = vy * inv_v, dzv = vz * inv_v;
        float dvn = dxv * nr.x + dyv * nr.y + dzv * nr.z;
        float vp_x = pt.x + (dxv - 2.0f * dvn * nr.x) * sht;
        float vp_y = pt.y + (dyv - 2.0f * dvn * nr.y) * sht;
        float vp_z = pt.z + (dzv - 2.0f * dvn * nr.z) * sht;
        float qpx = vp_x - pcx, qpy = vp_y - pcy, qpz = vp_z - pcz;
        float z_cam = qpx * pfx_u + qpy * pfy_u + qpz * pfz_u;
        if (z_cam > 0.05f) {
            float sx_n = (qpx * prx_u + qpy * pry_u + qpz * prz_u) / (z_cam * prev_inv_half_w);
            float sy_n = (qpx * pux_u + qpy * puy_u + qpz * puz_u) / (z_cam * prev_inv_half_h);
            float u = (sx_n * 0.5f + 0.5f) * (float)W - 0.5f + pjx;
            float v = (0.5f - sy_n * 0.5f) * (float)H - 0.5f + pjy;
            int px0 = (int)floorf(u), py0 = (int)floorf(v);
            float fux = u - (float)px0, fvy = v - (float)py0;
            float3 acc_pv = make_float3(0, 0, 0);
            float w_pv = 0.0f;
            #pragma unroll
            for (int dy = 0; dy <= 1; ++dy) {
                int py = py0 + dy;
                if (py < 0 || py >= H) continue;
                float wy_k = (dy == 0) ? (1.0f - fvy) : fvy;
                #pragma unroll
                for (int dx = 0; dx <= 1; ++dx) {
                    int px = px0 + dx;
                    if (px < 0 || px >= W) continue;
                    float bw = ((dx == 0) ? (1.0f - fux) : fux) * wy_k;
                    if (bw < 1e-4f) continue;
                    int qp = py * W + px;
                    float4 ptq = __ldg(&g_pos_t_prev[qp]);
                    if (ptq.w < 0.0f || __ldg(&g_mat_id_prev[qp]) != mid_c) continue;
                    float4 nrq = __ldg(&g_norm_r_prev[qp]);
                    if (nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z < 0.85f) continue;
                    if (fabsf(rough - nrq.w) > 0.055f) continue;
                    float4 sh = __ldg(&spec_hist_prev[qp]);
                    acc_pv.x += bw * sh.x; acc_pv.y += bw * sh.y; acc_pv.z += bw * sh.z;
                    w_pv += bw;
                }
            }
            if (w_pv > 0.25f) {
                float blend_pv = (rough < 0.14f) ? 1.0f : (1.0f - (rough - 0.14f) / 0.18f);
                if (ws_surf > 1e-4f && blend_pv < 1.0f) {
                    float is = 1.0f / ws_surf, ip = 1.0f / w_pv;
                    acc_s.x = (1.0f - blend_pv) * (acc_s_surf.x * is) + blend_pv * (acc_pv.x * ip);
                    acc_s.y = (1.0f - blend_pv) * (acc_s_surf.y * is) + blend_pv * (acc_pv.y * ip);
                    acc_s.z = (1.0f - blend_pv) * (acc_s_surf.z * is) + blend_pv * (acc_pv.z * ip);
                    ws_sum = (1.0f - blend_pv) * fminf(ws_surf, 1.0f) + blend_pv * fminf(w_pv, 1.0f);
                } else {
                    float ip = 1.0f / w_pv;
                    acc_s = make_float3(acc_pv.x * ip, acc_pv.y * ip, acc_pv.z * ip);
                    ws_sum = fminf(w_pv, 1.0f);
                }
            }
        }
    }

    float3 sp = make_float3(0, 0, 0);
    float spw = 0.0f;
    if (ws_sum > 1e-4f) {
        if (ws_sum == ws_surf) {
            float inv = 1.0f / ws_surf;
            sp = make_float3(acc_s.x * inv, acc_s.y * inv, acc_s.z * inv);
        } else {
            sp = acc_s;
        }
        spw = fminf(ws_sum, 1.0f);
    }

    float alpha_d = (dpw < 0.05f) ? 1.0f : 0.15f;
    float alpha_r = (dpw < 0.05f) ? 1.0f : 0.20f;
    float alpha_s = (spw < 0.05f) ? 1.0f : 0.25f;

    diff_hist_out[pix] = make_float4(
        (1.0f - alpha_d) * dp.x + alpha_d * cur_d.x,
        (1.0f - alpha_d) * dp.y + alpha_d * cur_d.y,
        (1.0f - alpha_d) * dp.z + alpha_d * cur_d.z,
        1.0f
    );
    spec_hist_out[pix] = make_float4(
        (1.0f - alpha_s) * sp.x + alpha_s * cur_s.x,
        (1.0f - alpha_s) * sp.y + alpha_s * cur_s.y,
        (1.0f - alpha_s) * sp.z + alpha_s * cur_s.z,
        1.0f
    );
    dir_hist_out[pix] = make_float4(
        fmaxf((1.0f - alpha_r) * rp.x + alpha_r * rc.x, 0.0f),
        fmaxf((1.0f - alpha_r) * rp.y + alpha_r * rc.y, 0.0f),
        fmaxf((1.0f - alpha_r) * rp.z + alpha_r * rc.z, 0.0f),
        1.0f
    );
}
