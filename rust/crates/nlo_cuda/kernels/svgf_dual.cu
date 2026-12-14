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
    int W, int H, int has_prev, int dual_lobe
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

    float sum_wd = 0.0f, sum_ws = 0.0f;
    float3 acc_d = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_md = make_float2(0.0f, 0.0f);
    float acc_hd = 0.0f;
    float3 acc_s = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_ms = make_float2(0.0f, 0.0f);
    float acc_hs = 0.0f;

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

            // Stricter specular history acceptance on near-mirrors, curved-mesh tolerance on satin metals
            if (dual_lobe && ndot > ((rough < 0.12f) ? 0.94f : 0.86f) && fabsf(rough - nr_q.w) < 0.08f) {
                float4 sp = spec_prev[qpix];
                float2 smp = spec_mom_prev[qpix];
                acc_s.x += w * sp.x; acc_s.y += w * sp.y; acc_s.z += w * sp.z;
                acc_ms.x += w * smp.x; acc_ms.y += w * smp.y;
                acc_hs += w * spec_hist_prev[qpix];
                sum_ws += w;
            }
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
    // Near-mirror surfaces (chrome spheres, mirror panels, glassy wet puddles): ZERO spatial blur!
    if (rough < 0.08f) {
        spec_out[pix] = c;
        return;
    }

    int x = pix % W, y = pix / W;
    unsigned int mid_c = g_mat_id[pix];
    float lc = luma4(c);

    // Narrower edge-stopping scaled by roughness so semi-glossy reflections stay crisp while suppressing 1-spp fireflies!
    float r_scale = fminf(fmaxf((rough - 0.06f) / 0.42f, 0.24f), 1.0f);
    float sigma_l = (2.2f * sqrtf(fmaxf(c.w, 1e-6f)) + 0.025f) * r_scale;
    float sigma_z = fmaxf(0.025f * pt.w * (float)step_size, 0.015f);
    float n_pow = 160.0f / fmaxf(rough, 0.12f);
    n_pow = fminf(n_pow, 320.0f);

    const float kw[2] = {1.0f, 0.55f * r_scale};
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
            float wl = expf(-fabsf(lc - luma4(iq)) / sigma_l);
            float w = kw[abs(dx)] * kw[abs(dy)] * wr * wn * wz * wl;
            acc.x += w * iq.x; acc.y += w * iq.y; acc.z += w * iq.z;
            acc_v += w * w * iq.w;
            wsum += w; w2sum += w * w;
        }
    }
    float inv = 1.0f / fmaxf(wsum, 1e-6f);
    spec_out[pix] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc_v / fmaxf(w2sum, 1e-6f));
}

// Pass 3C: PCSS Blocker-Penumbra-Aware Direct Shadow À-Trous Filter (keeps contact shadows sharp, smooths soft penumbras!)
// Input/output `.w` carries sun blocker distance `t_blk` (> 0 when in sun shadow -> larger blur radius!).
extern "C" __global__ void svgf_direct_shadow_atrous_kernel(
    const float4* __restrict__ direct_in,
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

    // Penumbra scale from blocker distance: contact shadow (< 0.45m) keeps tight 1-px edge; far penumbra smooths softly!
    float pen = fminf(fmaxf(t_blk / 3.5f, 0.18f), 1.0f);
    // Notice when unoccluded (t_blk <= 0) but adjacent to soft penumbra, allow luma-stopping neighbor influence
    float kw1 = (t_blk > 0.01f) ? (0.35f + 0.35f * pen) : 0.45f;
    float sigma_l = fmaxf(0.18f * lc + 0.06f, 0.06f);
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
    const float4* __restrict__ vol_denoised          // optional (nullptr in modes 0..5)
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
            // Clamp indirect + direct after SVGF to ensure CV signed residuals never leave negative color!
            float d0 = fmaxf(di.x + dd.x, 0.0f);
            float d1 = fmaxf(di.y + dd.y, 0.0f);
            float d2 = fmaxf(di.z + dd.z, 0.0f);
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
