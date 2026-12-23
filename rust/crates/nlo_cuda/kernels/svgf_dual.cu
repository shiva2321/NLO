// Dual Diffuse + Roughness-Adaptive Specular SVGF + Checkerboard Glossy Reconstructor
// + ACES Filmic Composite (with optional direct RGBA8 write into zero-copy Vulkan shared VRAM!)

__inline__ __device__ float luma4(float4 v) {
    return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
}

// Pass 0: Checkerboard Specular Reconstructor (fills inactive checkerboard glossy pixels where spec.w < 0.5)
extern "C" __global__ void svgf_spec_cb_reconstruct_kernel(
    const float4* __restrict__ spec_raw,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ spec_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float4* __restrict__ spec_filled,
    int W, int H, int has_prev
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 s = spec_raw[pix];
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f || s.w > 0.5f) {
        spec_filled[pix] = s;
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];

    // 1. Try 4-cardinal roughness/normal/depth-guided bilateral interpolation of active checkerboard neighbors
    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);
    float wsum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        int qx = x + dx[k], qy = y + dy[k];
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qpix = qy * W + qx;
        float4 sq = spec_raw[qpix];
        if (sq.w < 0.5f) continue;
        float4 ptq = g_pos_t[qpix];
        if (ptq.w < 0.0f) continue;
        float4 nrq = g_norm_r[qpix];
        float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
        float wn = powf(nd, 64.0f);
        float wz = expf(-fabsf(pt.w - ptq.w) / fmaxf(0.04f * pt.w, 0.02f));
        float wr = expf(-fabsf(nr.w - nrq.w) / 0.06f);
        float wm = (g_mat_id[qpix] == mid_c) ? 1.0f : 0.15f;
        float w = wn * wz * wr * wm;
        acc.x += w * sq.x; acc.y += w * sq.y; acc.z += w * sq.z;
        wsum += w;
    }

    float3 spatial_est = (wsum > 1e-5f) ? make_float3(acc.x / wsum, acc.y / wsum, acc.z / wsum) : make_float3(s.x, s.y, s.z);

    // 2. If mirror-sharp (rough < 0.25) and previous frame history matches tightly, blend in exact temporal pixel
    // (which WAS active on the previous frame's opposite checkerboard parity -> razor-sharp 1-pixel mirror edges!)
    if (has_prev) {
        float2 mv = g_motion[pix];
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 ptq = g_pos_t_prev[qpix];
            float4 nrq = g_norm_r_prev[qpix];
            float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (ptq.w > 0.0f && g_mat_id_prev[qpix] == mid_c && nd > 0.94f &&
                fabsf(pt.w - ptq.w) / fmaxf(pt.w, 0.25f) < 0.04f && fabsf(nr.w - nrq.w) < 0.06f) {
                float4 sp = spec_prev[qpix];
                float t_blend = (nr.w < 0.18f) ? 0.72f : 0.45f;
                spatial_est.x = spatial_est.x * (1.0f - t_blend) + sp.x * t_blend;
                spatial_est.y = spatial_est.y * (1.0f - t_blend) + sp.y * t_blend;
                spatial_est.z = spatial_est.z * (1.0f - t_blend) + sp.z * t_blend;
            }
        }
    }

    spec_filled[pix] = make_float4(spatial_est.x, spatial_est.y, spatial_est.z, 1.0f);
}

// Pass 1: Dual Diffuse + Roughness-Adaptive Specular Temporal Accumulation
extern "C" __global__ void svgf_dual_temporal_kernel(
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
    float4* __restrict__ diff_accum,
    float2* __restrict__ diff_mom_out,
    float*  __restrict__ diff_hist_out,
    float4* __restrict__ spec_accum,
    float2* __restrict__ spec_mom_out,
    float*  __restrict__ spec_hist_out,
    int W, int H, int has_prev, int dual_lobe,
    const float* __restrict__ spec_hit_t = nullptr,
    float cx = 0.0f, float cy = 0.0f, float cz = 0.0f,
    float pcx = 0.0f, float pcy = 0.0f, float pcz = 0.0f,
    float pfx_u = 0.0f, float pfy_u = 0.0f, float pfz_u = 1.0f,
    float prx_u = 1.0f, float pry_u = 0.0f, float prz_u = 0.0f,
    float pux_u = 0.0f, float puy_u = 1.0f, float puz_u = 0.0f,
    float prev_inv_half_w = 1.0f, float prev_inv_half_h = 1.0f,
    float pjx = 0.0f, float pjy = 0.0f
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 cur_d = diff_raw[pix];
    float4 cur_s = spec_raw[pix];
    float lum_d = luma4(cur_d);
    float lum_s = luma4(cur_s);

    if (pt.w < 0.0f) {
        diff_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        diff_mom_out[pix] = make_float2(0.0f, 0.0f);
        diff_hist_out[pix] = 0.0f;
        spec_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        spec_mom_out[pix] = make_float2(0.0f, 0.0f);
        spec_hist_out[pix] = 0.0f;
        return;
    }

    if (!has_prev) {
        diff_accum[pix] = make_float4(cur_d.x, cur_d.y, cur_d.z, 1.0f);
        diff_mom_out[pix] = make_float2(lum_d, lum_d * lum_d);
        diff_hist_out[pix] = 1.0f;
        spec_accum[pix] = make_float4(cur_s.x, cur_s.y, cur_s.z, 1.0f);
        spec_mom_out[pix] = make_float2(lum_s, lum_s * lum_s);
        spec_hist_out[pix] = 1.0f;
        return;
    }

    int x = pix % W, y = pix / W;
    float2 mv = g_motion[pix];
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;

    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float t_c = pt.w;
    float rough = nr.w;

    // 3x3 neighbor firefly clamp for glossy/wet-floor specular NEE spikes (keeps crisp mirrors untouched)
    if (dual_lobe && rough >= 0.055f) {
        float ns_acc = 0.0f, ns_cnt = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
            int py = y + dy;
            if (py < 0 || py >= H) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int px = x + dx;
                if (px < 0 || px >= W) continue;
                int qp = py * W + px;
                if (g_pos_t[qp].w < 0.0f || g_mat_id[qp] != mid_c) continue;
                ns_acc += fmaxf(luma4(spec_raw[qp]), 0.0f);
                ns_cnt += 1.0f;
            }
        }
        if (ns_cnt >= 2.0f) {
            float cap_l = 3.2f * (ns_acc / ns_cnt) + 0.35f;
            if (lum_s > cap_l) {
                float s_cl = cap_l / fmaxf(lum_s, 1e-6f);
                cur_s.x *= s_cl; cur_s.y *= s_cl; cur_s.z *= s_cl;
                lum_s = luma4(cur_s);
            }
        }
    }

    float sum_wd = 0.0f, sum_ws = 0.0f;
    float3 acc_d = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_md = make_float2(0.0f, 0.0f);
    float acc_hd = 0.0f;
    float3 acc_s = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_ms = make_float2(0.0f, 0.0f);
    float acc_hs = 0.0f;
    float sum_ws_surf = 0.0f;
    float3 acc_s_surf = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_ms_surf = make_float2(0.0f, 0.0f);
    float acc_hs_surf = 0.0f;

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
            float4 pt_q = g_pos_t_prev[qpix];
            if (pt_q.w < 0.0f) continue;
            if (g_mat_id_prev[qpix] != mid_c) continue;
            float4 nr_q = g_norm_r_prev[qpix];
            float ndot = nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z;
            if (ndot < 0.88f) continue;
            float rel_z = fabsf(t_c - pt_q.w) / fmaxf(t_c, 0.25f);
            if (rel_z > 0.05f) continue;

            float w = bw[k];
            float4 dp = diff_prev[qpix];
            float2 dmp = diff_mom_prev[qpix];
            acc_d.x += w * dp.x; acc_d.y += w * dp.y; acc_d.z += w * dp.z;
            acc_md.x += w * dmp.x; acc_md.y += w * dmp.y;
            acc_hd += w * diff_hist_prev[qpix];
            sum_wd += w;

            // Surface-motion specular history (used directly when spec_hit_t==nullptr, or as fallback for curved mirrors)
            if (dual_lobe && ndot > ((rough < 0.12f) ? 0.90f : 0.85f) && fabsf(rough - nr_q.w) < 0.08f) {
                float4 sp = spec_prev[qpix];
                float2 smp = spec_mom_prev[qpix];
                if (spec_hit_t == nullptr) {
                    acc_s.x += w * sp.x; acc_s.y += w * sp.y; acc_s.z += w * sp.z;
                    acc_ms.x += w * smp.x; acc_ms.y += w * smp.y;
                    acc_hs += w * spec_hist_prev[qpix];
                    sum_ws += w;
                } else {
                    acc_s_surf.x += w * sp.x; acc_s_surf.y += w * sp.y; acc_s_surf.z += w * sp.z;
                    acc_ms_surf.x += w * smp.x; acc_ms_surf.y += w * smp.y;
                    acc_hs_surf += w * spec_hist_prev[qpix];
                    sum_ws_surf += w;
                }
            }
        }
    }

    // Virtual-hit parallax reprojection for specular reflections (prevents moving-camera floor smears!)
    if (dual_lobe && spec_hit_t != nullptr) {
        float sht = spec_hit_t[pix];
        float sfx = fx, sfy = fy;
        if (sht > 0.01f && rough < 0.22f) {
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
                sfx = (px_ndc * 0.5f + 0.5f) * (float)W - 0.5f - pjx;
                sfy = (1.0f - (py_ndc * 0.5f + 0.5f)) * (float)H - 0.5f - pjy;
            }
        }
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
                float4 pt_q = g_pos_t_prev[qpix];
                if (pt_q.w < 0.0f || g_mat_id_prev[qpix] != mid_c) continue;
                float4 nr_q = g_norm_r_prev[qpix];
                float ndot = nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z;
                if (ndot > ((rough < 0.14f) ? 0.90f : 0.85f) && fabsf(rough - nr_q.w) < 0.08f) {
                    float w = bw[k];
                    float4 sp = spec_prev[qpix];
                    float2 smp = spec_mom_prev[qpix];
                    acc_s.x += w * sp.x; acc_s.y += w * sp.y; acc_s.z += w * sp.z;
                    acc_ms.x += w * smp.x; acc_ms.y += w * smp.y;
                    acc_hs += w * spec_hist_prev[qpix];
                    sum_ws += w;
                }
            }
        }
        // Fallback to surface motion when virtual parallax misses curved convex surfaces
        if (sum_ws < 1e-4f && sum_ws_surf > 1e-4f) {
            acc_s = acc_s_surf;
            acc_ms = acc_ms_surf;
            acc_hs = acc_hs_surf;
            sum_ws = sum_ws_surf;
        }
    }

    if (sum_wd > 1e-4f) {
        float inv = 1.0f / sum_wd;
        float h_new = fminf(acc_hd * inv + 1.0f, 10.0f);
        float alpha = fmaxf(1.0f / h_new, 0.14f);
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

    if (dual_lobe && sum_ws > 1e-4f) {
        float inv = 1.0f / sum_ws;
        float max_hs = (rough < 0.12f) ? 8.0f : 10.0f;
        float min_as = (rough < 0.12f) ? 0.16f : 0.14f;
        float h_new = fminf(acc_hs * inv + 1.0f, max_hs);
        float alpha = fmaxf(1.0f / h_new, min_as);
        float3 ps = make_float3(acc_s.x * inv, acc_s.y * inv, acc_s.z * inv);
        float2 pms = make_float2(acc_ms.x * inv, acc_ms.y * inv);
        spec_accum[pix] = make_float4(ps.x + alpha * (cur_s.x - ps.x), ps.y + alpha * (cur_s.y - ps.y), ps.z + alpha * (cur_s.z - ps.z), 1.0f);
        spec_mom_out[pix] = make_float2(pms.x + alpha * (lum_s - pms.x), pms.y + alpha * (lum_s * lum_s - pms.y));
        spec_hist_out[pix] = h_new;
    } else {
        spec_accum[pix] = make_float4(cur_s.x, cur_s.y, cur_s.z, 1.0f);
        spec_mom_out[pix] = make_float2(lum_s, lum_s * lum_s);
        spec_hist_out[pix] = 1.0f;
    }
}

// Pass 2: Variance Estimation (works for both diffuse and specular buffers)
extern "C" __global__ void svgf_dual_variance_kernel(
    const float4* __restrict__ irrad_accum,
    const float2* __restrict__ moments_accum,
    const float*  __restrict__ hist_buf,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    float4* __restrict__ irrad_var_out,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 cur = irrad_accum[pix];
    if (pt.w < 0.0f) {
        irrad_var_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float h = hist_buf[pix];
    if (h >= 4.0f) {
        float2 m = moments_accum[pix];
        float var = fmaxf(m.y - m.x * m.x, 0.0f);
        irrad_var_out[pix] = make_float4(cur.x, cur.y, cur.z, var);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    float sum_w = 0.0f, m1 = 0.0f, m2 = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        int py = y + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            int px = x + dx;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;
            float4 nrq = g_norm_r[q];
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wn = powf(nd, 64.0f);
            float wz = expf(-fabsf(pt.w - ptq.w) / fmaxf(0.05f * pt.w, 0.02f));
            float w = wn * wz;
            float l = luma4(irrad_accum[q]);
            m1 += w * l; m2 += w * l * l; sum_w += w;
        }
    }
    float var = 0.0f;
    if (sum_w > 1e-4f) {
        m1 /= sum_w; m2 /= sum_w;
        var = fmaxf(m2 - m1 * m1, 0.0f) * (4.0f / fmaxf(h, 1.0f));
    }
    irrad_var_out[pix] = make_float4(cur.x, cur.y, cur.z, var);
}

// Pass 3A: Diffuse Edge-Stopping À-Trous Wavelet Filter
extern "C" __global__ void svgf_diff_atrous_kernel(
    const float4* __restrict__ irrad_in,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ irrad_out,
    int W, int H, int step_size
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 c = irrad_in[pix];
    if (pt.w < 0.0f) {
        irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float lc = luma4(c);

    // 3x3 filtered variance
    float vf = 0.0f;
    const float gv[3] = {0.25f, 0.5f, 0.25f};
    for (int dy = -1; dy <= 1; ++dy) {
        int py = min(max(y + dy, 0), H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int px = min(max(x + dx, 0), W - 1);
            vf += gv[dy + 1] * gv[dx + 1] * irrad_in[py * W + px].w;
        }
    }
    float sigma_l = 4.0f * sqrtf(fmaxf(vf, 1e-6f)) + 0.04f;
    float sigma_z = fmaxf(0.035f * pt.w * (float)step_size, 0.02f);

    const float kw[3] = {1.0f, 2.0f / 3.0f, 1.0f / 6.0f};
    float3 acc = make_float3(c.x, c.y, c.z);
    float acc_v = c.w;
    float wsum = 1.0f;
    float w2sum = 1.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;
            float4 nrq = g_norm_r[q];
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wn = powf(nd, 96.0f);
            float wz = expf(-fabsf(pt.w - ptq.w) / sigma_z);
            float4 iq = irrad_in[q];
            float wl = expf(-fabsf(lc - luma4(iq)) / sigma_l);
            float wm = (g_mat_id[q] == mid_c) ? 1.0f : 0.25f;
            float w = kw[abs(dx)] * kw[abs(dy)] * wn * wz * wl * wm;
            acc.x += w * iq.x; acc.y += w * iq.y; acc.z += w * iq.z;
            acc_v += w * w * iq.w;
            wsum += w; w2sum += w * w;
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    irrad_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc_v / fmaxf(w2sum, 1e-6f));
}

// Pass 3B: Roughness-Adaptive Specular Edge-Stopping À-Trous Filter
// Mirrors (rough < 0.08) skip spatial blur entirely -> razor-sharp 1-pixel mirror reflections!
extern "C" __global__ void svgf_spec_atrous_kernel(
    const float4* __restrict__ spec_in,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ spec_out,
    int W, int H, int step_size
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 c = spec_in[pix];
    if (pt.w < 0.0f) {
        spec_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float4 nr = g_norm_r[pix];
    float rough = nr.w;
    if (rough < 0.06f && step_size > 1) {
        spec_out[pix] = c;
        return;
    }

    int x = pix % W, y = pix / W;
    unsigned int mid_c = g_mat_id[pix];
    float lc = luma4(c);
    float lc_pos = fmaxf(lc, 0.0f);

    // Edge-stopping scaled by roughness & 3x3 filtered variance; wet/satin tiles (rough >= 0.055) get full firefly/grain suppression
    float vf = 0.0f;
    const float gv[3] = {0.25f, 0.5f, 0.25f};
    for (int dy = -1; dy <= 1; ++dy) {
        int py = min(max(y + dy, 0), H - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int px = min(max(x + dx, 0), W - 1);
            vf += gv[dy + 1] * gv[dx + 1] * spec_in[py * W + px].w;
        }
    }
    float r_scale = (rough < 0.055f) ? 0.24f : fminf(fmaxf((rough - 0.04f) / 0.22f, 0.55f), 1.0f);
    float sigma_raw = (rough < 0.055f)
        ? (1.6f * sqrtf(fmaxf(vf, 1e-6f)) + 0.03f)
        : (2.0f * sqrtf(fmaxf(vf, 1e-6f)) + 0.05f * lc_pos + 0.03f);
    float sigma_cap = (rough < 0.055f)
        ? (0.18f * lc_pos + 0.06f)
        : ((0.55f * lc_pos + 0.14f) * r_scale + 0.04f);
    float sigma_l = fmaxf(fminf(sigma_raw, sigma_cap), 0.04f);
    float sigma_z = fmaxf(0.025f * pt.w * (float)step_size, 0.015f);
    float n_pow = (rough < 0.055f) ? 320.0f : fminf(128.0f / fmaxf(rough, 0.12f), 256.0f);

    const float kw[2] = {1.0f, 0.62f * r_scale};
    float3 acc = make_float3(c.x, c.y, c.z);
    float acc_v = c.w;
    float wsum = 1.0f;
    float w2sum = 1.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;
            if (g_mat_id[q] != mid_c) continue;
            float4 nrq = g_norm_r[q];
            float wr = expf(-fabsf(rough - nrq.w) / 0.05f);
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wn = powf(nd, n_pow);
            float wz = expf(-fabsf(pt.w - ptq.w) / sigma_z);
            float4 iq = spec_in[q];
            float lq = luma4(iq);
            float wl = (lq > fmaxf(3.5f * lc_pos + 0.45f, 1.5f)) ? 0.0f : expf(-fabsf(lc - lq) / sigma_l);
            float w = kw[abs(dx)] * kw[abs(dy)] * wr * wn * wz * wl;
            acc.x += w * iq.x; acc.y += w * iq.y; acc.z += w * iq.z;
            acc_v += w * w * iq.w;
            wsum += w; w2sum += w * w;
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    spec_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc_v / fmaxf(w2sum, 1e-6f));
}

// Pass 3C-0: Temporal Reprojection + Anti-Ghosting Neighborhood Clamping for Scalar Sun Visibility (vis_sun, t_blk)
extern "C" __global__ void svgf_sun_vis_temporal_kernel(
    const float4* __restrict__ sun_vis_cur,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ sun_hist_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float4* __restrict__ sun_hist_out,
    float4* __restrict__ sun_filtered_out,
    int W, int H, int has_prev
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 cur = sun_vis_cur[pix];
    if (pt.w < 0.0f) {
        sun_hist_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        sun_filtered_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    if (!has_prev) {
        sun_hist_out[pix] = make_float4(cur.x, cur.y, 1.0f, 0.0f);
        sun_filtered_out[pix] = cur;
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float t_c = pt.w;

    // 3x3 geometry-consistent spatial bounds of current 1-spp vis_sun to clamp moving shadows cleanly
    float v_min = cur.x, v_max = cur.x;
    float blk_acc_n = cur.y;
    float blk_w = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            float4 ptq = g_pos_t[qp];
            if (ptq.w < 0.0f || g_mat_id[qp] != mid_c) continue;
            float4 nrq = g_norm_r[qp];
            float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (nd < 0.88f || fabsf(t_c - ptq.w) / fmaxf(t_c, 0.25f) > 0.04f) continue;
            float4 svq = sun_vis_cur[qp];
            v_min = fminf(v_min, svq.x);
            v_max = fmaxf(v_max, svq.x);
            blk_acc_n += svq.y;
            blk_w += 1.0f;
        }
    }
    float cur_blk = blk_acc_n / blk_w;

    float2 mv = g_motion[pix];
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;
    float sum_w = 0.0f, acc_v = 0.0f, acc_b = 0.0f, acc_h = 0.0f;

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
            float4 pt_q = g_pos_t_prev[qpix];
            if (pt_q.w < 0.0f || g_mat_id_prev[qpix] != mid_c) continue;
            float4 nr_q = g_norm_r_prev[qpix];
            float ndot = nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z;
            if (ndot < 0.90f || fabsf(t_c - pt_q.w) / fmaxf(t_c, 0.25f) > 0.045f) continue;
            float w = bw[k];
            float4 hp = sun_hist_prev[qpix];
            acc_v += w * hp.x;
            acc_b += w * hp.y;
            acc_h += w * hp.z;
            sum_w += w;
        }
    }

    if (sum_w > 1e-4f) {
        float inv = 1.0f / sum_w;
        float pv = fminf(fmaxf(acc_v * inv, fmaxf(v_min - 0.14f, 0.0f)), fminf(v_max + 0.14f, 1.0f));
        float pb = acc_b * inv;
        float h_new = fminf(acc_h * inv + 1.0f, 14.0f);
        float alpha = fmaxf(1.0f / h_new, 0.10f);
        float nv = pv + alpha * (cur.x - pv);
        float nb = pb + alpha * (cur_blk - pb);
        sun_hist_out[pix] = make_float4(nv, nb, h_new, 0.0f);
        sun_filtered_out[pix] = make_float4(nv, nb, cur.z, cur.w);
    } else {
        sun_hist_out[pix] = make_float4(cur.x, cur.y, 1.0f, 0.0f);
        sun_filtered_out[pix] = make_float4(cur.x, cur.y, cur.z, cur.w);
    }
}

// Pass 3C-1: Temporal Reprojection + 3x3 Neighborhood Variance-Box Clamping for Direct Lighting + ReSTIR Shadows
extern "C" __global__ void svgf_direct_temporal_kernel(
    const float4* __restrict__ direct_raw,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ direct_prev,
    const float2* __restrict__ direct_mom_prev,
    const float*  __restrict__ direct_hist_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float4* __restrict__ direct_accum,
    float2* __restrict__ direct_mom_out,
    float*  __restrict__ direct_hist_out,
    int W, int H, int has_prev
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 cur = direct_raw[pix];
    float lum = luma4(cur);

    if (pt.w < 0.0f) {
        direct_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        direct_mom_out[pix] = make_float2(0.0f, 0.0f);
        direct_hist_out[pix] = 0.0f;
        return;
    }

    if (!has_prev) {
        direct_accum[pix] = cur;
        direct_mom_out[pix] = make_float2(lum, lum * lum);
        direct_hist_out[pix] = 1.0f;
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float t_c = pt.w;

    // 3x3 geometry-guided spatial mean & std of current direct lighting for anti-ghosting box clamp
    float3 m1_rgb = make_float3(cur.x, cur.y, cur.z);
    float3 m2_rgb = make_float3(cur.x * cur.x, cur.y * cur.y, cur.z * cur.z);
    float cnt = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx;
            if (px < 0 || px >= W) continue;
            int qp = py * W + px;
            float4 ptq = g_pos_t[qp];
            if (ptq.w < 0.0f || g_mat_id[qp] != mid_c) continue;
            float4 nrq = g_norm_r[qp];
            float nd = nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z;
            if (nd < 0.88f || fabsf(t_c - ptq.w) / fmaxf(t_c, 0.25f) > 0.045f) continue;
            float4 dq = direct_raw[qp];
            m1_rgb.x += dq.x; m1_rgb.y += dq.y; m1_rgb.z += dq.z;
            m2_rgb.x += dq.x * dq.x; m2_rgb.y += dq.y * dq.y; m2_rgb.z += dq.z * dq.z;
            cnt += 1.0f;
        }
    }
    float inv_c = 1.0f / cnt;
    float3 mu = make_float3(m1_rgb.x * inv_c, m1_rgb.y * inv_c, m1_rgb.z * inv_c);
    float3 sig = make_float3(
        sqrtf(fmaxf(m2_rgb.x * inv_c - mu.x * mu.x, 0.0f)),
        sqrtf(fmaxf(m2_rgb.y * inv_c - mu.y * mu.y, 0.0f)),
        sqrtf(fmaxf(m2_rgb.z * inv_c - mu.z * mu.z, 0.0f))
    );

    float2 mv = g_motion[pix];
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;
    float sum_w = 0.0f;
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_m = make_float2(0.0f, 0.0f);
    float acc_h = 0.0f;
    float acc_blk = 0.0f;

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
            float4 pt_q = g_pos_t_prev[qpix];
            if (pt_q.w < 0.0f || g_mat_id_prev[qpix] != mid_c) continue;
            float4 nr_q = g_norm_r_prev[qpix];
            float ndot = nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z;
            if (ndot < 0.90f || fabsf(t_c - pt_q.w) / fmaxf(t_c, 0.25f) > 0.045f) continue;
            float w = bw[k];
            float4 dp = direct_prev[qpix];
            float2 dmp = direct_mom_prev[qpix];
            acc.x += w * dp.x; acc.y += w * dp.y; acc.z += w * dp.z;
            acc_blk += w * dp.w;
            acc_m.x += w * dmp.x; acc_m.y += w * dmp.y;
            acc_h += w * direct_hist_prev[qpix];
            sum_w += w;
        }
    }

    if (sum_w > 1e-4f) {
        float inv = 1.0f / sum_w;
        float box_pad = 0.06f;
        float3 pd = make_float3(
            fminf(fmaxf(acc.x * inv, fmaxf(mu.x - 2.4f * sig.x - box_pad, 0.0f)), mu.x + 2.4f * sig.x + box_pad),
            fminf(fmaxf(acc.y * inv, fmaxf(mu.y - 2.4f * sig.y - box_pad, 0.0f)), mu.y + 2.4f * sig.y + box_pad),
            fminf(fmaxf(acc.z * inv, fmaxf(mu.z - 2.4f * sig.z - box_pad, 0.0f)), mu.z + 2.4f * sig.z + box_pad)
        );
        float p_blk = acc_blk * inv;
        float2 pm = make_float2(acc_m.x * inv, acc_m.y * inv);
        float h_new = fminf(acc_h * inv + 1.0f, 12.0f);
        float alpha = fmaxf(1.0f / h_new, 0.12f);
        direct_accum[pix] = make_float4(
            pd.x + alpha * (cur.x - pd.x),
            pd.y + alpha * (cur.y - pd.y),
            pd.z + alpha * (cur.z - pd.z),
            p_blk + alpha * (cur.w - p_blk)
        );
        direct_mom_out[pix] = make_float2(
            pm.x + alpha * (lum - pm.x),
            pm.y + alpha * (lum * lum - pm.y)
        );
        direct_hist_out[pix] = h_new;
    } else {
        direct_accum[pix] = cur;
        direct_mom_out[pix] = make_float2(lum, lum * lum);
        direct_hist_out[pix] = 1.0f;
    }
}

// Pass 3C-2: Variance + PCSS Blocker-Penumbra-Aware Direct Shadow À-Trous Filter
// Input/output `.w` carries sun blocker distance `t_blk` (> 0 when in sun shadow -> larger blur radius!).
extern "C" __global__ void svgf_direct_shadow_atrous_kernel(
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

    float4 pt = g_pos_t[pix];
    float4 c = direct_in[pix];
    if (pt.w < 0.0f) {
        direct_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float lc = luma4(c);
    float t_blk = c.w;
    float2 mo = (direct_mom != nullptr) ? direct_mom[pix] : make_float2(lc, lc * lc);
    float vf = fmaxf(mo.y - mo.x * mo.x, 0.0f);

    // Tighter contact shadows when t_blk is small & temporally converged; wider smooth denoising when vf is high or penumbra is wide
    float pen = fminf(fmaxf(t_blk / 3.0f, 0.16f), 1.0f);
    float noisy_boost = fminf(sqrtf(vf) * 0.45f, 0.35f);
    float kw1 = (t_blk > 0.01f && t_blk < 0.38f && step_size > 1 && vf < 0.08f)
        ? 0.18f
        : fminf(((t_blk > 0.01f) ? (0.34f + 0.32f * pen) : 0.42f) + noisy_boost, 0.72f);
    float sigma_l = fmaxf(0.14f * lc + 1.85f * sqrtf(vf) + 0.03f, 0.035f);
    float sigma_z = fmaxf(0.025f * pt.w * (float)step_size, 0.015f);

    const float kw[2] = {1.0f, kw1};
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
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;
            float4 nrq = g_norm_r[q];
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wn = powf(nd, 128.0f);
            float wz = expf(-fabsf(pt.w - ptq.w) / sigma_z);
            float wm = (g_mat_id[q] == mid_c) ? 1.0f : 0.15f;
            float4 iq = direct_in[q];
            float wl = expf(-fabsf(lc - luma4(iq)) / sigma_l);
            float w = kw[abs(dx)] * kw[abs(dy)] * wn * wz * wm * wl;
            acc.x += w * iq.x; acc.y += w * iq.y; acc.z += w * iq.z;
            max_blk = fmaxf(max_blk, iq.w);
            wsum += w;
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    direct_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, max_blk * 0.85f);
}

// Pass 3D: Clean Depth-Aware Volumetric Sun Shaft Filter (no albedo division artifacts!)
extern "C" __global__ void svgf_vol_smooth_kernel(
    const float4* __restrict__ vol_in,
    const float4* __restrict__ g_pos_t,
    float4* __restrict__ vol_out,
    int W, int H, int step_size
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;
    float4 pt = g_pos_t[pix];
    float4 c = vol_in[pix];
    if (pt.w < 0.0f) {
        vol_out[pix] = c;
        return;
    }
    int x = pix % W, y = pix / W;
    float sigma_z = fmaxf(0.08f * pt.w * (float)step_size, 0.05f);
    float3 acc = make_float3(c.x, c.y, c.z);
    float wsum = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;
            float wz = expf(-fabsf(pt.w - ptq.w) / sigma_z);
            float4 vq = vol_in[q];
            acc.x += wz * vq.x; acc.y += wz * vq.y; acc.z += wz * vq.z;
            wsum += wz;
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    vol_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, 1.0f);
}

// Pass 4: Dual PBR Albedo Remodulation + Optional Direct Shadow / Volumetric Add -> Linear RGB (+ ACES RGBA8)
__inline__ __device__ float aces_tm(float x) {
    x = fmaxf(x, 0.0f);
    return fminf(fmaxf((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f), 1.0f);
}
__inline__ __device__ unsigned int lin_to_srgb_u8(float x) {
    float t = aces_tm(x);
    float s = (t <= 0.0031308f) ? (12.92f * t) : (1.055f * powf(t, 1.0f / 2.4f) - 0.055f);
    int b = (int)(fminf(fmaxf(s, 0.0f), 1.0f) * 255.0f + 0.5f);
    return (unsigned int)b;
}

extern "C" __global__ void svgf_dual_composite_kernel(
    const float4* __restrict__ diff_denoised,
    const float4* __restrict__ spec_denoised,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const float4* __restrict__ g_emit,
    const float*  __restrict__ env,
    float* __restrict__ out_rgb,            // W*H*3 linear HDR RGB
    unsigned int* __restrict__ out_rgba8,   // optional (nullptr to skip): packed sRGB RGBA8 for zero-copy Vulkan!
    int W, int H, int dual_lobe, float exposure,
    const float4* __restrict__ direct_diff_denoised, // optional (nullptr in modes 0..5)
    const float4* __restrict__ vol_denoised,         // optional (nullptr in modes 0..5)
    const float4* __restrict__ shad_pred_unc = nullptr // optional V3 neural Contact-AO (.y)
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 em = g_emit[pix];
    float r = em.x, g = em.y, b = em.z;

    if (pt.w >= 0.0f) {
        float4 da = g_diff_alb[pix];
        float4 sa = g_spec_alb[pix];
        float4 di = diff_denoised[pix];
        float4 dd = (direct_diff_denoised != nullptr) ? direct_diff_denoised[pix] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dual_lobe) {
            float wd = da.w;
            float sf = sa.w;
            float dk0 = fmaxf(da.x * wd, 0.03f), dk1 = fmaxf(da.y * wd, 0.03f), dk2 = fmaxf(da.z * wd, 0.03f);
            float sk0 = fmaxf(sa.x * sf, 0.03f), sk1 = fmaxf(sa.y * sf, 0.03f), sk2 = fmaxf(sa.z * sf, 0.03f);
            float4 si = spec_denoised[pix];
            float ao = (shad_pred_unc != nullptr) ? fminf(fmaxf(shad_pred_unc[pix].y, 0.0f), 1.0f) : 1.0f;
            float ao_ind = 0.86f + 0.14f * ao; // Micro-contact crevice grounding without biasing direct sunlight
            float d0 = fmaxf(di.x * ao_ind + dd.x, 0.0f);
            float d1 = fmaxf(di.y * ao_ind + dd.y, 0.0f);
            float d2 = fmaxf(di.z * ao_ind + dd.z, 0.0f);
            float s0 = fmaxf(si.x, 0.0f);
            float s1 = fmaxf(si.y, 0.0f);
            float s2 = fmaxf(si.z, 0.0f);
            r += d0 * dk0 + s0 * sk0;
            g += d1 * dk1 + s1 * sk1;
            b += d2 * dk2 + s2 * sk2;
        } else {
            float wd = da.w, sf = sa.w;
            float e0 = fmaxf(wd * da.x + sf * sa.x, 0.05f);
            float e1 = fmaxf(wd * da.y + sf * sa.y, 0.05f);
            float e2 = fmaxf(wd * da.z + sf * sa.z, 0.05f);
            r += fmaxf(di.x + dd.x, 0.0f) * e0;
            g += fmaxf(di.y + dd.y, 0.0f) * e1;
            b += fmaxf(di.z + dd.z, 0.0f) * e2;
        }
        if (vol_denoised != nullptr) {
            float4 vv = vol_denoised[pix];
            r += fmaxf(vv.x, 0.0f);
            g += fmaxf(vv.y, 0.0f);
            b += fmaxf(vv.z, 0.0f);
        }
    }

    r = fmaxf(r, 0.0f); g = fmaxf(g, 0.0f); b = fmaxf(b, 0.0f);
    if (!isfinite(r)) r = 0.0f;
    if (!isfinite(g)) g = 0.0f;
    if (!isfinite(b)) b = 0.0f;

    out_rgb[pix * 3 + 0] = r;
    out_rgb[pix * 3 + 1] = g;
    out_rgb[pix * 3 + 2] = b;

    if (out_rgba8 != nullptr) {
        unsigned int rb = lin_to_srgb_u8(r * exposure);
        unsigned int gb = lin_to_srgb_u8(g * exposure);
        unsigned int bb = lin_to_srgb_u8(b * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | (0xFFU << 24);
    }
}

// Pass 5: Lightweight HDR YCoCg Neighborhood-Clamped TAA Resolve (eliminates Halton jitter flicker + staircase edges)
__inline__ __device__ float3 rgb_to_ycocg(float3 c) {
    float co = c.x - c.z;
    float tmp = c.z + co * 0.5f;
    float cg = c.y - tmp;
    float y = tmp + cg * 0.5f;
    return make_float3(y, co, cg);
}
__inline__ __device__ float3 ycocg_to_rgb(float3 c) {
    float tmp = c.x - c.z * 0.5f;
    float g = c.z + tmp;
    float b = tmp - c.y * 0.5f;
    float r = b + c.y;
    return make_float3(fmaxf(r, 0.0f), fmaxf(g, 0.0f), fmaxf(b, 0.0f));
}
__inline__ __device__ float3 tonemap_karis(float3 c) {
    float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
    float inv = 1.0f / (1.0f + fmaxf(l, 0.0f));
    return make_float3(c.x * inv, c.y * inv, c.z * inv);
}
__inline__ __device__ float3 untonemap_karis(float3 c) {
    float l = fminf(0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z, 0.995f);
    float inv = 1.0f / fmaxf(1.0f - l, 0.005f);
    return make_float3(c.x * inv, c.y * inv, c.z * inv);
}

extern "C" __global__ void svgf_taa_resolve_kernel(
    const float* __restrict__ hdr_cur,
    const float* __restrict__ hdr_prev,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t,
    float* __restrict__ taa_hist_out,
    float* __restrict__ hdr_out,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, int has_prev, float exposure,
    const float4* __restrict__ g_norm_r = nullptr,
    const float4* __restrict__ g_spec_alb = nullptr
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float3 cur = make_float3(
        fmaxf(hdr_cur[pix * 3 + 0], 0.0f),
        fmaxf(hdr_cur[pix * 3 + 1], 0.0f),
        fmaxf(hdr_cur[pix * 3 + 2], 0.0f)
    );
    if (!isfinite(cur.x) || !isfinite(cur.y) || !isfinite(cur.z)) {
        cur = make_float3(0.0f, 0.0f, 0.0f);
    }

    float3 resolved = cur;
    if (has_prev) {
        int x = pix % W, y = pix / W;
        float2 mv = g_motion[pix];
        float fx = (float)x + mv.x;
        float fy = (float)y + mv.y;

        if (fx >= 0.0f && fx <= (float)(W - 1) && fy >= 0.0f && fy <= (float)(H - 1) && fabsf(mv.x) < 1e4f) {
            // 3x3 Karis-tonemapped YCoCg moments for firefly-proof anti-ghosting clamp
            float3 m1 = make_float3(0.0f, 0.0f, 0.0f);
            float3 m2 = make_float3(0.0f, 0.0f, 0.0f);
            float cnt = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = min(max(y + dy, 0), H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = min(max(x + dx, 0), W - 1);
                    int qp = py * W + px;
                    float3 q = make_float3(
                        fmaxf(hdr_cur[qp * 3 + 0], 0.0f),
                        fmaxf(hdr_cur[qp * 3 + 1], 0.0f),
                        fmaxf(hdr_cur[qp * 3 + 2], 0.0f)
                    );
                    float3 ycc = rgb_to_ycocg(tonemap_karis(q));
                    m1.x += ycc.x; m1.y += ycc.y; m1.z += ycc.z;
                    m2.x += ycc.x * ycc.x; m2.y += ycc.y * ycc.y; m2.z += ycc.z * ycc.z;
                    cnt += 1.0f;
                }
            }
            float inv_c = 1.0f / cnt;
            float3 mu = make_float3(m1.x * inv_c, m1.y * inv_c, m1.z * inv_c);
            float3 sig = make_float3(
                sqrtf(fmaxf(m2.x * inv_c - mu.x * mu.x, 0.0f)),
                sqrtf(fmaxf(m2.y * inv_c - mu.y * mu.y, 0.0f)),
                sqrtf(fmaxf(m2.z * inv_c - mu.z * mu.z, 0.0f))
            );
            float3 bmin = make_float3(mu.x - 1.35f * sig.x, mu.y - 1.35f * sig.y, mu.z - 1.35f * sig.z);
            float3 bmax = make_float3(mu.x + 1.35f * sig.x, mu.y + 1.35f * sig.y, mu.z + 1.35f * sig.z);

            int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
            int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
            float tx = fx - (float)x0, ty = fy - (float)y0;
            int idx00 = y0 * W + x0, idx10 = y0 * W + x1, idx01 = y1 * W + x0, idx11 = y1 * W + x1;
            float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty), w01 = (1.0f - tx) * ty, w11 = tx * ty;
            auto load_k = [&](int id) {
                return tonemap_karis(make_float3(
                    fmaxf(hdr_prev[id * 3 + 0], 0.0f),
                    fmaxf(hdr_prev[id * 3 + 1], 0.0f),
                    fmaxf(hdr_prev[id * 3 + 2], 0.0f)
                ));
            };
            float3 k00 = load_k(idx00), k10 = load_k(idx10), k01 = load_k(idx01), k11 = load_k(idx11);
            float3 pk = make_float3(
                w00 * k00.x + w10 * k10.x + w01 * k01.x + w11 * k11.x,
                w00 * k00.y + w10 * k10.y + w01 * k01.y + w11 * k11.y,
                w00 * k00.z + w10 * k10.z + w01 * k01.z + w11 * k11.z
            );
            float3 pycc = rgb_to_ycocg(pk);
            float3 clipped = make_float3(
                fminf(fmaxf(pycc.x, bmin.x), bmax.x),
                fminf(fmaxf(pycc.y, bmin.y), bmax.y),
                fminf(fmaxf(pycc.z, bmin.z), bmax.z)
            );
            float3 p_clamp = ycocg_to_rgb(clipped);
            float3 cur_k = tonemap_karis(cur);
            float speed = sqrtf(mv.x * mv.x + mv.y * mv.y);
            float alpha = fminf(fmaxf(0.14f + 0.04f * speed, 0.14f), 0.70f);
            if (g_norm_r != nullptr && g_spec_alb != nullptr) {
                float4 nr_c = g_norm_r[pix];
                float4 sa_c = g_spec_alb[pix];
                if (sa_c.w > 0.25f && nr_c.w < 0.055f) {
                    alpha = fmaxf(alpha, 0.34f);
                }
            }
            float3 res_k = make_float3(
                p_clamp.x + alpha * (cur_k.x - p_clamp.x),
                p_clamp.y + alpha * (cur_k.y - p_clamp.y),
                p_clamp.z + alpha * (cur_k.z - p_clamp.z)
            );
            resolved = untonemap_karis(res_k);
        }
    }

    taa_hist_out[pix * 3 + 0] = resolved.x;
    taa_hist_out[pix * 3 + 1] = resolved.y;
    taa_hist_out[pix * 3 + 2] = resolved.z;
    hdr_out[pix * 3 + 0] = resolved.x;
    hdr_out[pix * 3 + 1] = resolved.y;
    hdr_out[pix * 3 + 2] = resolved.z;

    if (out_rgba8 != nullptr) {
        unsigned int rb = lin_to_srgb_u8(resolved.x * exposure);
        unsigned int gb = lin_to_srgb_u8(resolved.y * exposure);
        unsigned int bb = lin_to_srgb_u8(resolved.z * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | (0xFFU << 24);
    }
}

// exp_035b: Unbiased Linear-HDR TAA (eliminates Karis concave Jensen highlight crush!).
// Bilinear fetch + 3x3 YCoCg variance clip + blend ALL execute in linear HDR.
extern "C" __global__ void kpcn_taa_unbiased_kernel(
    const float* __restrict__ hdr_cur,
    const float* __restrict__ hdr_prev,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t,
    float* __restrict__ taa_hist_out,
    float* __restrict__ hdr_out,
    unsigned int* __restrict__ out_rgba8,
    int W, int H, int has_prev, float exposure,
    const float4* __restrict__ g_norm_r = nullptr,
    const float4* __restrict__ g_spec_alb = nullptr
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float3 cur = make_float3(
        fmaxf(hdr_cur[pix * 3 + 0], 0.0f),
        fmaxf(hdr_cur[pix * 3 + 1], 0.0f),
        fmaxf(hdr_cur[pix * 3 + 2], 0.0f)
    );
    if (!isfinite(cur.x) || !isfinite(cur.y) || !isfinite(cur.z)) {
        cur = make_float3(0.0f, 0.0f, 0.0f);
    }

    float3 resolved = cur;
    if (has_prev) {
        int x = pix % W, y = pix / W;
        float2 mv = g_motion[pix];
        float fx = (float)x + mv.x;
        float fy = (float)y + mv.y;

        if (fx >= 0.0f && fx <= (float)(W - 1) && fy >= 0.0f && fy <= (float)(H - 1) && fabsf(mv.x) < 1e4f) {
            float3 m1 = make_float3(0.0f, 0.0f, 0.0f);
            float3 m2 = make_float3(0.0f, 0.0f, 0.0f);
            float cnt = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = min(max(y + dy, 0), H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = min(max(x + dx, 0), W - 1);
                    int qp = py * W + px;
                    float3 q = make_float3(
                        fmaxf(hdr_cur[qp * 3 + 0], 0.0f),
                        fmaxf(hdr_cur[qp * 3 + 1], 0.0f),
                        fmaxf(hdr_cur[qp * 3 + 2], 0.0f)
                    );
                    if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z)) continue;
                    float3 ycc = rgb_to_ycocg(q);
                    m1.x += ycc.x; m1.y += ycc.y; m1.z += ycc.z;
                    m2.x += ycc.x * ycc.x; m2.y += ycc.y * ycc.y; m2.z += ycc.z * ycc.z;
                    cnt += 1.0f;
                }
            }
            if (cnt >= 1.0f) {
                float inv_c = 1.0f / cnt;
                float3 mu = make_float3(m1.x * inv_c, m1.y * inv_c, m1.z * inv_c);
                float3 sig = make_float3(
                    sqrtf(fmaxf(m2.x * inv_c - mu.x * mu.x, 0.0f)),
                    sqrtf(fmaxf(m2.y * inv_c - mu.y * mu.y, 0.0f)),
                    sqrtf(fmaxf(m2.z * inv_c - mu.z * mu.z, 0.0f))
                );
                float3 bmin = make_float3(mu.x - 1.65f * sig.x, mu.y - 1.65f * sig.y, mu.z - 1.65f * sig.z);
                float3 bmax = make_float3(mu.x + 1.65f * sig.x, mu.y + 1.65f * sig.y, mu.z + 1.65f * sig.z);

                int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
                int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
                float tx = fx - (float)x0, ty = fy - (float)y0;
                int idx00 = y0 * W + x0, idx10 = y0 * W + x1, idx01 = y1 * W + x0, idx11 = y1 * W + x1;
                float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty), w01 = (1.0f - tx) * ty, w11 = tx * ty;
                auto load_l = [&](int id) {
                    float lx = fmaxf(hdr_prev[id * 3 + 0], 0.0f);
                    float ly = fmaxf(hdr_prev[id * 3 + 1], 0.0f);
                    float lz = fmaxf(hdr_prev[id * 3 + 2], 0.0f);
                    if (!isfinite(lx) || !isfinite(ly) || !isfinite(lz)) return make_float3(0.0f, 0.0f, 0.0f);
                    return make_float3(lx, ly, lz);
                };
                float3 l00 = load_l(idx00), l10 = load_l(idx10), l01 = load_l(idx01), l11 = load_l(idx11);
                float3 p_lin = make_float3(
                    w00 * l00.x + w10 * l10.x + w01 * l01.x + w11 * l11.x,
                    w00 * l00.y + w10 * l10.y + w01 * l01.y + w11 * l11.y,
                    w00 * l00.z + w10 * l10.z + w01 * l01.z + w11 * l11.z
                );
                float3 pycc = rgb_to_ycocg(p_lin);
                float3 clipped = make_float3(
                    fminf(fmaxf(pycc.x, bmin.x), bmax.x),
                    fminf(fmaxf(pycc.y, bmin.y), bmax.y),
                    fminf(fmaxf(pycc.z, bmin.z), bmax.z)
                );
                float3 p_clamp = ycocg_to_rgb(clipped);
                float speed = sqrtf(mv.x * mv.x + mv.y * mv.y);
                float alpha = fminf(fmaxf(0.14f + 0.04f * speed, 0.14f), 0.70f);
                if (g_norm_r != nullptr && g_spec_alb != nullptr) {
                    float4 nr_c = g_norm_r[pix];
                    float4 sa_c = g_spec_alb[pix];
                    if (sa_c.w > 0.25f && nr_c.w < 0.055f) {
                        alpha = fmaxf(alpha, 0.34f);
                    }
                }
                resolved = make_float3(
                    fmaxf(p_clamp.x + alpha * (cur.x - p_clamp.x), 0.0f),
                    fmaxf(p_clamp.y + alpha * (cur.y - p_clamp.y), 0.0f),
                    fmaxf(p_clamp.z + alpha * (cur.z - p_clamp.z), 0.0f)
                );
            }
        }
    }

    taa_hist_out[pix * 3 + 0] = resolved.x;
    taa_hist_out[pix * 3 + 1] = resolved.y;
    taa_hist_out[pix * 3 + 2] = resolved.z;
    hdr_out[pix * 3 + 0] = resolved.x;
    hdr_out[pix * 3 + 1] = resolved.y;
    hdr_out[pix * 3 + 2] = resolved.z;

    if (out_rgba8 != nullptr) {
        unsigned int rb = lin_to_srgb_u8(resolved.x * exposure);
        unsigned int gb = lin_to_srgb_u8(resolved.y * exposure);
        unsigned int bb = lin_to_srgb_u8(resolved.z * exposure);
        out_rgba8[pix] = rb | (gb << 8) | (bb << 16) | (0xFFU << 24);
    }
}

// =====================================================================
// N-BSRF 4.0 Dual-Channel Contiguous Cross-Bilateral SVGF Reconstruction
// Runs 2 lightweight contiguous 3x3 passes (step=1, step=3 -> 16 taps total)
// instead of 8 separate À-Trous/Variance launches -> zero checkerboard holes!
// =====================================================================
extern "C" __global__ void svgf_v4_fused_recon_kernel(
    const float4* __restrict__ diff_in,
    const float2* __restrict__ diff_mom,
    const float*  __restrict__ diff_hist,
    const float4* __restrict__ spec_in,
    const float2* __restrict__ spec_mom,
    const float*  __restrict__ spec_hist,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ v4_diff_pred_unc,
    const float4* __restrict__ v4_spec_pred_unc,
    float4* __restrict__ diff_out,
    float4* __restrict__ spec_out,
    int W, int H, int dual_lobe, int step_size
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 cd = diff_in[pix];
    float4 cs = (dual_lobe != 0) ? spec_in[pix] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (pt.w < 0.0f) {
        diff_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (dual_lobe != 0) spec_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    float rough = nr.w;
    unsigned int mid_c = g_mat_id[pix];

    float lcd = luma4(cd);
    float lcd_pos = fmaxf(lcd, 0.0f);
    float lcs = luma4(cs);
    float lcs_pos = fmaxf(lcs, 0.0f);

    float hd = diff_hist[pix];
    float vd = cd.w;
    if (step_size == 1) {
        if (hd >= 3.5f) {
            float2 md = diff_mom[pix];
            vd = fmaxf(md.y - md.x * md.x, 0.0f);
        } else {
            float sw = 0.0f, m1 = 0.0f, m2 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = min(max(y + dy, 0), H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = min(max(x + dx, 0), W - 1);
                    int q = py * W + px;
                    if (g_pos_t[q].w < 0.0f) continue;
                    float l = luma4(diff_in[q]);
                    sw += 1.0f; m1 += l; m2 += l * l;
                }
            }
            if (sw > 0.0f) {
                float mu = m1 / sw;
                vd = fmaxf(m2 / sw - mu * mu, 0.0f);
            }
        }
    }

    float ud_unc = (v4_diff_pred_unc != nullptr) ? fminf(fmaxf(v4_diff_pred_unc[pix].w, 0.0f), 1.5f) : 0.25f;
    // Uncapped unbiased diffuse luminance edge-stopper so positive & negative CV fluctuations cancel symmetrically
    float sigma_ld = fmaxf(4.2f * sqrtf(fmaxf(vd, 1e-6f)) + 0.05f * ud_unc + 0.05f, 0.05f);

    float hs = (dual_lobe != 0) ? spec_hist[pix] : 8.0f;
    float vs = cs.w;
    if (dual_lobe != 0 && step_size == 1) {
        if (hs >= 3.5f) {
            float2 ms = spec_mom[pix];
            vs = fmaxf(ms.y - ms.x * ms.x, 0.0f);
        } else {
            float sw = 0.0f, m1 = 0.0f, m2 = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                int py = min(max(y + dy, 0), H - 1);
                for (int dx = -1; dx <= 1; ++dx) {
                    int px = min(max(x + dx, 0), W - 1);
                    int q = py * W + px;
                    if (g_pos_t[q].w < 0.0f) continue;
                    float l = luma4(spec_in[q]);
                    sw += 1.0f; m1 += l; m2 += l * l;
                }
            }
            if (sw > 0.0f) {
                float mu = m1 / sw;
                vs = fmaxf(m2 / sw - mu * mu, 0.0f);
            }
        }
    }
    bool is_mirror = (rough < 0.055f);
    if (is_mirror && step_size > 1) {
        diff_out[pix] = cd;
        if (dual_lobe != 0) spec_out[pix] = cs;
        return;
    }
    float r_scale = is_mirror ? 0.16f : fminf(fmaxf((rough - 0.04f) / 0.22f, 0.55f), 1.0f);
    float sigma_ls_raw = is_mirror
        ? (1.2f * sqrtf(fmaxf(vs, 1e-6f)) + 0.025f)
        : (2.4f * sqrtf(fmaxf(vs, 1e-6f)) + 0.05f * lcs_pos + 0.03f);
    float sigma_ls_cap = is_mirror
        ? (0.14f * lcs_pos + 0.05f)
        : ((0.60f * lcs_pos + 0.16f) * r_scale + 0.04f);
    float sigma_ls = fmaxf(fminf(sigma_ls_raw, sigma_ls_cap), 0.04f);
    float n_pow_s = is_mirror ? 320.0f : fminf(128.0f / fmaxf(rough, 0.12f), 256.0f);

    float d_kw1 = 0.666667f;
    float s_kw1 = is_mirror ? 0.24f : (0.64f * r_scale);
    float sigma_z = fmaxf(0.035f * pt.w * (float)step_size, 0.02f);

    float3 acc_d = make_float3(cd.x, cd.y, cd.z);
    float wsum_d = 1.0f;
    float vd_acc = vd, vd_w2 = 1.0f;
    float3 acc_s = make_float3(cs.x, cs.y, cs.z);
    float wsum_s = 1.0f;
    float vs_acc = vs, vs_w2 = 1.0f;

    float s_firefly = fmaxf(3.5f * lcs_pos + 0.45f, 1.5f);

    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;

            float4 nrq = g_norm_r[q];
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wz = expf(-fabsf(pt.w - ptq.w) / sigma_z);
            bool same_mat = (g_mat_id[q] == mid_c);

            float kd_xy = ((dx != 0) ? d_kw1 : 1.0f) * ((dy != 0) ? d_kw1 : 1.0f);
            float4 iqd = diff_in[q];
            float lqd = luma4(iqd);
            float wnd = powf(nd, 80.0f);
            float wld = expf(-fabsf(lcd - lqd) / sigma_ld);
            float wmd = same_mat ? 1.0f : 0.25f;
            float wd = kd_xy * wnd * wz * wld * wmd;
            acc_d.x += wd * iqd.x; acc_d.y += wd * iqd.y; acc_d.z += wd * iqd.z;
            wsum_d += wd;
            float vq = (step_size == 1) ? vd : iqd.w;
            vd_acc += wd * wd * vq;
            vd_w2 += wd * wd;

            float ks_xy = ((dx != 0) ? s_kw1 : 1.0f) * ((dy != 0) ? s_kw1 : 1.0f);
            if (dual_lobe != 0 && same_mat && ks_xy > 1e-4f) {
                float4 iqs = spec_in[q];
                float lqs = luma4(iqs);
                if (lqs <= s_firefly) {
                    float wr = expf(-fabsf(rough - nrq.w) / 0.05f);
                    float wns = powf(nd, n_pow_s);
                    float wls = expf(-fabsf(lcs - lqs) / sigma_ls);
                    float ws = ks_xy * wr * wns * wz * wls;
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
    diff_out[pix] = make_float4(acc_d.x * inv_d, acc_d.y * inv_d, acc_d.z * inv_d, vd_acc / fmaxf(vd_w2, 1e-6f));
    if (dual_lobe != 0) {
        float inv_s = 1.0f / fmaxf(wsum_s, 1e-6f);
        spec_out[pix] = make_float4(acc_s.x * inv_s, acc_s.y * inv_s, acc_s.z * inv_s, vs_acc / fmaxf(vs_w2, 1e-6f));
    }
}

// Contiguous Blocker-Penumbra Direct Shadow Filter (step=1, step=3)
extern "C" __global__ void svgf_v4_direct_recon_kernel(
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

    float4 pt = g_pos_t[pix];
    float4 c = direct_in[pix];
    if (pt.w < 0.0f) {
        direct_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float lc = luma4(c);
    float lc_pos = fmaxf(lc, 0.0f);
    float t_blk = c.w;
    float2 mo = (direct_mom != nullptr) ? direct_mom[pix] : make_float2(lc, lc * lc);
    float vf = fmaxf(mo.y - mo.x * mo.x, 0.0f);

    float pen = fminf(fmaxf(t_blk / 3.0f, 0.16f), 1.0f);
    float noisy_boost = fminf(sqrtf(vf) * 0.45f, 0.35f);
    float kw1 = (t_blk > 0.01f && t_blk < 0.38f && step_size > 1 && vf < 0.08f)
        ? 0.22f
        : fminf(((t_blk > 0.01f) ? (0.42f + 0.30f * pen) : 0.48f) + noisy_boost, 0.78f);
    float sigma_l = fmaxf(0.14f * lc_pos + 1.85f * sqrtf(vf) + 0.03f, 0.04f);
    float sigma_z = fmaxf(0.025f * pt.w * (float)step_size, 0.015f);

    float3 acc = make_float3(c.x, c.y, c.z);
    float wsum = 1.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        int py = y + dy * step_size;
        if (py < 0 || py >= H) continue;
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int px = x + dx * step_size;
            if (px < 0 || px >= W) continue;
            int q = py * W + px;
            float4 ptq = g_pos_t[q];
            if (ptq.w < 0.0f) continue;
            float4 nrq = g_norm_r[q];
            float nd = fmaxf(nr.x * nrq.x + nr.y * nrq.y + nr.z * nrq.z, 0.0f);
            float wn = powf(nd, 128.0f);
            float wz = expf(-fabsf(pt.w - ptq.w) / sigma_z);
            float wm = (g_mat_id[q] == mid_c) ? 1.0f : 0.15f;
            float4 iq = direct_in[q];
            float wl = expf(-fabsf(lc - luma4(iq)) / sigma_l);
            float kxy = ((dx != 0) ? kw1 : 1.0f) * ((dy != 0) ? kw1 : 1.0f);
            float w = kxy * wn * wz * wl * wm;
            acc.x += w * iq.x; acc.y += w * iq.y; acc.z += w * iq.z;
            wsum += w;
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    direct_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, t_blk);
}

