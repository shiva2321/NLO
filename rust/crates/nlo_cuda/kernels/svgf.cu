// Albedo-Demodulated Spatiotemporal Variance-Guided Filtering (SVGF) + ACES Filmic Remodulation

__inline__ __device__ float luma4(float4 v) {
    return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
}

// Pass 1: Motion-Vector Bilinear Reprojection + Geometry/Instance History Validation + Moment Accumulation
extern "C" __global__ void svgf_temporal_kernel(
    const float4* __restrict__ irrad_raw,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ irrad_prev,
    const float2* __restrict__ moments_prev,
    const float*  __restrict__ hist_prev,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    float4* __restrict__ irrad_accum,
    float2* __restrict__ moments_accum,
    float*  __restrict__ hist_out,
    int W, int H, int has_prev
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 cur_ir = irrad_raw[pix];
    float lum = luma4(cur_ir);

    if (pt.w < 0.0f) {
        irrad_accum[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        moments_accum[pix] = make_float2(0.0f, 0.0f);
        hist_out[pix] = 0.0f;
        return;
    }

    if (!has_prev) {
        irrad_accum[pix] = make_float4(cur_ir.x, cur_ir.y, cur_ir.z, 1.0f);
        moments_accum[pix] = make_float2(lum, lum * lum);
        hist_out[pix] = 1.0f;
        return;
    }

    int x = pix % W, y = pix / W;
    float2 mv = g_motion[pix];
    float fx = (float)x + mv.x;
    float fy = (float)y + mv.y;

    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float t_c = pt.w;

    float sum_w = 0.0f;
    float3 acc_ir = make_float3(0.0f, 0.0f, 0.0f);
    float2 acc_m = make_float2(0.0f, 0.0f);
    float acc_h = 0.0f;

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
            if (ndot < 0.90f) continue;
            float rel_z = fabsf(t_c - pt_q.w) / fmaxf(t_c, 0.25f);
            if (rel_z > 0.05f) continue;

            float w = bw[k];
            float4 ip = irrad_prev[qpix];
            float2 mp = moments_prev[qpix];
            acc_ir.x += w * ip.x; acc_ir.y += w * ip.y; acc_ir.z += w * ip.z;
            acc_m.x += w * mp.x; acc_m.y += w * mp.y;
            acc_h += w * hist_prev[qpix];
            sum_w += w;
        }
    }

    if (sum_w > 1e-4f) {
        float inv_w = 1.0f / sum_w;
        float prev_h = acc_h * inv_w;
        float h_new = fminf(prev_h + 1.0f, 10.0f);
        float alpha = fmaxf(1.0f / h_new, 0.14f);
        float3 prev_i = make_float3(acc_ir.x * inv_w, acc_ir.y * inv_w, acc_ir.z * inv_w);
        float2 prev_m = make_float2(acc_m.x * inv_w, acc_m.y * inv_w);

        irrad_accum[pix] = make_float4(
            prev_i.x + alpha * (cur_ir.x - prev_i.x),
            prev_i.y + alpha * (cur_ir.y - prev_i.y),
            prev_i.z + alpha * (cur_ir.z - prev_i.z),
            1.0f
        );
        moments_accum[pix] = make_float2(
            prev_m.x + alpha * (lum - prev_m.x),
            prev_m.y + alpha * (lum * lum - prev_m.y)
        );
        hist_out[pix] = h_new;
    } else {
        irrad_accum[pix] = make_float4(cur_ir.x, cur_ir.y, cur_ir.z, 1.0f);
        moments_accum[pix] = make_float2(lum, lum * lum);
        hist_out[pix] = 1.0f;
    }
}

// Pass 2: Spatial Variance Estimate for Disoccluded / Newly Exposed Pixels (history < 4)
extern "C" __global__ void svgf_variance_kernel(
    const float4* __restrict__ irrad_accum,
    const float2* __restrict__ moments_accum,
    const float*  __restrict__ hist_len,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ filt_out, // rgb + var in w
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 ic = irrad_accum[pix];
    if (pt.w < 0.0f) {
        filt_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float h = hist_len[pix];
    float2 mc = moments_accum[pix];
    if (h >= 4.0f) {
        float var = fmaxf(mc.y - mc.x * mc.x, 0.0f);
        filt_out[pix] = make_float4(ic.x, ic.y, ic.z, var);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float sum_w = 0.0f;
    float3 sum_i = make_float3(0.0f, 0.0f, 0.0f);
    float2 sum_m = make_float2(0.0f, 0.0f);

    for (int dy = -2; dy <= 2; ++dy) {
        int qy = y + dy;
        if (qy < 0 || qy >= H) continue;
        for (int dx = -2; dx <= 2; ++dx) {
            int qx = x + dx;
            if (qx < 0 || qx >= W) continue;
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t[qpix];
            if (pt_q.w < 0.0f || g_mat_id[qpix] != mid_c) continue;
            float4 nr_q = g_norm_r[qpix];
            float ndot = fmaxf(0.0f, nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z);
            float n2 = ndot * ndot, n4 = n2 * n2, n8 = n4 * n4, n16 = n8 * n8, n32 = n16 * n16;
            float wn = n32 * n32;
            float pdist = fabsf((pt_q.x - pt.x) * nr.x + (pt_q.y - pt.y) * nr.y + (pt_q.z - pt.z) * nr.z);
            float wz = expf(-pdist / fmaxf(0.03f * pt.w + 0.01f, 1e-4f));
            float w = wn * wz;
            if (w <= 1e-5f) continue;

            float4 iq = irrad_accum[qpix];
            float lum_q = luma4(iq);
            float lum_c = luma4(ic);
            float w_out = 1.0f / (1.0f + 0.25f * fabsf(lum_q - lum_c) / fmaxf(lum_c, 0.35f));
            w *= w_out;
            float2 mq = moments_accum[qpix];
            sum_i.x += w * iq.x; sum_i.y += w * iq.y; sum_i.z += w * iq.z;
            sum_m.x += w * mq.x; sum_m.y += w * mq.y;
            sum_w += w;
        }
    }
    if (sum_w > 1e-5f) {
        float inv_w = 1.0f / sum_w;
        float2 mf = make_float2(sum_m.x * inv_w, sum_m.y * inv_w);
        float var = fmaxf(mf.y - mf.x * mf.x, 0.0f) * (4.0f / h);
        filt_out[pix] = make_float4(sum_i.x * inv_w, sum_i.y * inv_w, sum_i.z * inv_w, var);
    } else {
        filt_out[pix] = make_float4(ic.x, ic.y, ic.z, fmaxf(mc.y - mc.x * mc.x, 0.0f));
    }
}

// Pass 3: Edge-Stopping A-Trous Wavelet Iteration (step = 1, 2, 4, 8)
extern "C" __global__ void svgf_atrous_kernel(
    const float4* __restrict__ filt_in,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ filt_out,
    int W, int H, int step_sz
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    float4 vc = filt_in[pix];
    if (pt.w < 0.0f) {
        filt_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int x = pix % W, y = pix / W;
    float4 nr = g_norm_r[pix];
    unsigned int mid_c = g_mat_id[pix];
    float lum_c = luma4(vc);

    // 3x3 variance smoothing inside center
    float var_filt = vc.w;
    float inv_sig_l = 1.0f / (1.4f * sqrtf(fmaxf(var_filt, 1e-6f)) + 0.025f);
    float inv_sig_z = 1.0f / fmaxf(0.025f * pt.w + 0.008f, 1e-4f);

    const float kw[3] = {3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f};
    float sum_w = 0.0f;
    float3 sum_rgb = make_float3(0.0f, 0.0f, 0.0f);
    float sum_w2v = 0.0f;

    for (int dy = -2; dy <= 2; ++dy) {
        int qy = y + dy * step_sz;
        if (qy < 0 || qy >= H) continue;
        float wy = kw[abs(dy)];
        for (int dx = -2; dx <= 2; ++dx) {
            int qx = x + dx * step_sz;
            if (qx < 0 || qx >= W) continue;
            float wk = wy * kw[abs(dx)];
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t[qpix];
            if (pt_q.w < 0.0f) continue;

            float w_mat = ((g_mat_id[qpix] & 0xFFFFU) == (mid_c & 0xFFFFU)) ? 1.0f : 0.0f;
            if (w_mat == 0.0f) continue;

            float4 nr_q = g_norm_r[qpix];
            float ndot = fmaxf(0.0f, nr.x * nr_q.x + nr.y * nr_q.y + nr.z * nr_q.z);
            float n2 = ndot * ndot, n4 = n2 * n2, n8 = n4 * n4, n16 = n8 * n8, n32 = n16 * n16;
            float w_n = n32 * n32;
            float pdist = fabsf((pt_q.x - pt.x) * nr.x + (pt_q.y - pt.y) * nr.y + (pt_q.z - pt.z) * nr.z);
            float w_z = expf(-pdist * inv_sig_z);

            float4 vq = filt_in[qpix];
            float lum_q = luma4(vq);
            float w_l = expf(-fabsf(lum_q - lum_c) * inv_sig_l);

            float w = wk * w_n * w_z * w_l;
            sum_rgb.x += w * vq.x; sum_rgb.y += w * vq.y; sum_rgb.z += w * vq.z;
            sum_w += w;
            sum_w2v += w * w * vq.w;
        }
    }

    if (sum_w > 1e-6f) {
        float inv_w = 1.0f / sum_w;
        filt_out[pix] = make_float4(sum_rgb.x * inv_w, sum_rgb.y * inv_w, sum_rgb.z * inv_w, sum_w2v * inv_w * inv_w);
    } else {
        filt_out[pix] = vc;
    }
}

// Pass 4: Crisp Albedo Remodulation + Emissive/Sky Recomposition -> Linear HDR Output
extern "C" __global__ void svgf_remod_hdr_kernel(
    const float4* __restrict__ irrad_denoised,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_alb_sf,
    const float4* __restrict__ g_emit,
    float* __restrict__ hdr_out,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 em = g_emit[pix];
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        hdr_out[pix * 3 + 0] = em.x;
        hdr_out[pix * 3 + 1] = em.y;
        hdr_out[pix * 3 + 2] = em.z;
        return;
    }

    float4 ir = irrad_denoised[pix];
    float4 a = g_alb_sf[pix];
    float d0 = fmaxf(a.x, 0.05f), d1 = fmaxf(a.y, 0.05f), d2 = fmaxf(a.z, 0.05f);
    hdr_out[pix * 3 + 0] = em.x + fmaxf(ir.x, 0.0f) * d0;
    hdr_out[pix * 3 + 1] = em.y + fmaxf(ir.y, 0.0f) * d1;
    hdr_out[pix * 3 + 2] = em.z + fmaxf(ir.z, 0.0f) * d2;
}
