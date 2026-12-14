// Native CUDA 3D Discrete-Ordinates Radiative Transfer Kernels (Coalesced X-Major Voxels)

#define MAX_C 4

extern "C" __global__ void precompute_scene_3d_k_kernel(
    const float* __restrict__ solid,      // (Z, Y, X)
    const float* __restrict__ albedo,     // (C, Z, Y, X)
    const float* __restrict__ sigma_a,    // (C, Z, Y, X)
    const float* __restrict__ sigma_s,    // (C, Z, Y, X)
    const float* __restrict__ dirs,       // (D, 3)
    float* __restrict__ trans_cell,       // (C, Z, Y, X)
    float* __restrict__ beta_cell,        // (C, Z, Y, X)
    float* __restrict__ sig_s_open,       // (C, Z, Y, X)
    float* __restrict__ opt4_bc,          // (C, 4, Z, Y, X)
    float* __restrict__ exposed_dvox,     // (D, Z, Y, X)
    float* __restrict__ hn_inv_vox,       // (Z, Y, X)
    float* __restrict__ hemi_norm_w,      // (C, D, Z, Y, X)
    int C, int D, int Z, int H, int W, float step_size
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int vox = Z * HW;
    if (p >= vox) return;

    int z = p / HW;
    int rem = p % HW;
    int y = rem / W;
    int x = rem % W;

    float sol = solid[p];
    float open = 1.0f - sol;
    float w_dir = 1.0f / (float)D;
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;
    float fz = (float)z + 0.5f;

    float hn = 0.0f;
    for (int d = 0; d < D; ++d) {
        float dx = dirs[d * 3 + 0];
        float dy = dirs[d * 3 + 1];
        float dz = dirs[d * 3 + 2];
        int sx = (int)floorf(__fsub_rn(fx, __fmul_rn(step_size, dx)));
        int sy = (int)floorf(__fsub_rn(fy, __fmul_rn(step_size, dy)));
        int sz = (int)floorf(__fsub_rn(fz, __fmul_rn(step_size, dz)));
        float exp_val = 1.0f;
        if (sx >= 0 && sx < W && sy >= 0 && sy < H && sz >= 0 && sz < Z) {
            exp_val = 1.0f - solid[(sz * H + sy) * W + sx];
        }
        exposed_dvox[d * vox + p] = exp_val;
        hn += w_dir * exp_val;
    }

    // Edge/corner solid fallback: if 1-step misses open cavity, probe 1.8*step_size
    if (sol > 0.5f && hn < 1e-6f) {
        float reach = 1.8f * step_size;
        hn = 0.0f;
        for (int d = 0; d < D; ++d) {
            float dx = dirs[d * 3 + 0];
            float dy = dirs[d * 3 + 1];
            float dz = dirs[d * 3 + 2];
            int sx = (int)floorf(__fsub_rn(fx, __fmul_rn(reach, dx)));
            int sy = (int)floorf(__fsub_rn(fy, __fmul_rn(reach, dy)));
            int sz = (int)floorf(__fsub_rn(fz, __fmul_rn(reach, dz)));
            float exp_val = 0.0f;
            if (sx >= 0 && sx < W && sy >= 0 && sy < H && sz >= 0 && sz < Z) {
                exp_val = 1.0f - solid[(sz * H + sy) * W + sx];
            }
            exposed_dvox[d * vox + p] = exp_val;
            hn += w_dir * exp_val;
        }
    }

    float inv_hn = 1.0f / fmaxf(hn, 1e-6f);
    hn_inv_vox[p] = inv_hn;

    for (int c = 0; c < C; ++c) {
        int idx = c * vox + p;
        float alb = albedo[idx] * sol;
        float sa = sigma_a[idx] * open;
        float ss = sigma_s[idx] * open;
        float st = sa + ss;
        float tau = st * step_size;
        float tr = expf(-tau);
        float beta = (tau < 1e-4f)
            ? step_size * (1.0f - 0.5f * tau + (1.0f / 6.0f) * tau * tau)
            : (1.0f - tr) / st;

        trans_cell[idx] = tr * open;
        beta_cell[idx] = beta * open;
        sig_s_open[idx] = ss;

        int ob = (c * 4) * vox + p;
        opt4_bc[ob + 0 * vox] = sol;
        opt4_bc[ob + 1 * vox] = alb;
        opt4_bc[ob + 2 * vox] = 1.0f - expf(-st);
        opt4_bc[ob + 3 * vox] = (ss / (st + 1e-4f)) * open;

        for (int d = 0; d < D; ++d) {
            float we = w_dir * exposed_dvox[d * vox + p] * inv_hn;
            hemi_norm_w[(c * D + d) * vox + p] = we * alb;
        }
    }
}

extern "C" __global__ void compute_k_sources_3d_iso_kernel(
    const float* __restrict__ rad,          // (D, C, vox)
    const float* __restrict__ solid,        // (vox)
    const float* __restrict__ albedo,       // (C, vox)
    const float* __restrict__ wall_emit,    // (C, vox)
    const float* __restrict__ vol_emit,     // (C, vox)
    const float* __restrict__ sig_s_open,   // (C, vox)
    const float* __restrict__ beta_cell,    // (C, vox)
    const float* __restrict__ exposed_dvox, // (D, vox)
    const float* __restrict__ hn_inv_vox,   // (vox)
    float* __restrict__ out_wall,           // (C, vox)
    float* __restrict__ out_vol_beta,       // (C, vox)
    int C, int D, int vox, float emit_scale
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (p >= vox || c >= C) return;

    float sol = solid[p];
    float w_dir = 1.0f / (float)D;
    float inv_hn = hn_inv_vox[p];

    float sum_rad = 0.0f;
    float sum_wall = 0.0f;
    for (int d = 0; d < D; ++d) {
        float r = rad[(d * C + c) * vox + p];
        sum_rad += r;
        sum_wall += exposed_dvox[d * vox + p] * r;
    }

    int idx = c * vox + p;
    float mean_r = sum_rad * w_dir;
    float in_hemi = sum_wall * w_dir * inv_hn;

    out_wall[idx] = sol * (emit_scale * wall_emit[idx] + albedo[idx] * in_hemi);
    out_vol_beta[idx] = (1.0f - sol) * (emit_scale * vol_emit[idx] + sig_s_open[idx] * mean_r) * beta_cell[idx];
}

extern "C" __global__ void compute_k_sources_3d_aniso_kernel(
    const float* __restrict__ rad,          // (D, C, vox)
    const float* __restrict__ solid,        // (vox)
    const float* __restrict__ albedo,       // (C, vox)
    const float* __restrict__ wall_emit,    // (C, vox)
    const float* __restrict__ vol_emit,     // (C, vox)
    const float* __restrict__ sig_s_open,   // (C, vox)
    const float* __restrict__ beta_cell,    // (C, vox)
    const float* __restrict__ exposed_dvox, // (D, vox)
    const float* __restrict__ hn_inv_vox,   // (vox)
    const float* __restrict__ phase_mat,    // (D, D)
    float* __restrict__ out_wall,           // (C, vox)
    float* __restrict__ out_vol_beta,       // (D, C, vox)
    int C, int D, int vox, float emit_scale
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int dc = blockIdx.y;
    if (p >= vox || dc >= D * C) return;

    int d = dc / C;
    int c = dc % C;
    int idx = c * vox + p;
    float sol = solid[p];
    float w_dir = 1.0f / (float)D;

    if (d == 0) {
        float sum_wall = 0.0f;
        for (int dj = 0; dj < D; ++dj) {
            sum_wall += exposed_dvox[dj * vox + p] * rad[(dj * C + c) * vox + p];
        }
        float in_hemi = sum_wall * w_dir * hn_inv_vox[p];
        out_wall[idx] = sol * (emit_scale * wall_emit[idx] + albedo[idx] * in_hemi);
    }

    float scat = 0.0f;
    const float* p_row = phase_mat + d * D;
    for (int dj = 0; dj < D; ++dj) {
        scat += p_row[dj] * rad[(dj * C + c) * vox + p];
    }
    scat *= w_dir;
    out_vol_beta[(d * C + c) * vox + p] =
        (1.0f - sol) * (emit_scale * vol_emit[idx] + sig_s_open[idx] * scat) * beta_cell[idx];
}

// Unified 3D forward ray sweep:
//   mode == 0: out = T(wall, vol)
//   mode == 1: out = z_in - T(wall, vol)
//   mode == 2: out = T(wall, vol) - z_in
extern "C" __global__ void ray_sweep_3d_unified_kernel(
    const float* __restrict__ solid,         // (Z, Y, X)
    const float* __restrict__ trans,         // (C, Z, Y, X)
    const float* __restrict__ wall_emit_tot, // (C, Z, Y, X)
    const float* __restrict__ vol_emit_tot,  // (D_src, C, Z, Y, X)
    const float* __restrict__ dirs,          // (D, 3)
    const float* __restrict__ z_in,          // (D, C, Z, Y, X) when mode != 0
    float* __restrict__ out,                 // (D, C, Z, Y, X)
    int D, int D_src, int C, int Z, int H, int W,
    float step_size, int max_steps, int mode
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int d = blockIdx.y;
    int HW = H * W;
    int vox = Z * HW;
    if (p >= vox || d >= D) return;

    int z = p / HW;
    int rem = p % HW;
    int y = rem / W;
    int x = rem % W;

    int d_src = (D_src == 1) ? 0 : d;
    float dx = dirs[d * 3 + 0];
    float dy = dirs[d * 3 + 1];
    float dz = dirs[d * 3 + 2];
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;
    float fz = (float)z + 0.5f;

    float acc[MAX_C];
    const float* vol_d = vol_emit_tot + (d_src * C) * vox;

    if (C == 3) {
        float t0 = 1.0f, t1 = 1.0f, t2 = 1.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        const float* v0 = vol_d;
        const float* v1 = vol_d + vox;
        const float* v2 = vol_d + 2 * vox;
        const float* w0 = wall_emit_tot;
        const float* w1 = wall_emit_tot + vox;
        const float* w2 = wall_emit_tot + 2 * vox;
        const float* tr0 = trans;
        const float* tr1 = trans + vox;
        const float* tr2 = trans + 2 * vox;
        for (int m = 1; m <= max_steps; ++m) {
            float dist = (float)m * step_size;
            int sx = (int)floorf(__fsub_rn(fx, __fmul_rn(dist, dx)));
            int sy = (int)floorf(__fsub_rn(fy, __fmul_rn(dist, dy)));
            int sz = (int)floorf(__fsub_rn(fz, __fmul_rn(dist, dz)));
            if (sx < 0 || sx >= W || sy < 0 || sy >= H || sz < 0 || sz >= Z) break;
            int q = sz * HW + sy * W + sx;
            if (solid[q] > 0.5f) {
                a0 = fmaf(t0, w0[q], a0);
                a1 = fmaf(t1, w1[q], a1);
                a2 = fmaf(t2, w2[q], a2);
                break;
            } else {
                a0 = fmaf(t0, v0[q], a0);
                a1 = fmaf(t1, v1[q], a1);
                a2 = fmaf(t2, v2[q], a2);
                t0 *= tr0[q];
                t1 *= tr1[q];
                t2 *= tr2[q];
                if (fmaxf(t0, fmaxf(t1, t2)) < 1e-7f) break;
            }
        }
        acc[0] = a0; acc[1] = a1; acc[2] = a2;
    } else {
        float T[MAX_C];
        #pragma unroll
        for (int c = 0; c < MAX_C; ++c) {
            T[c] = 1.0f;
            acc[c] = 0.0f;
        }
        for (int m = 1; m <= max_steps; ++m) {
            float dist = (float)m * step_size;
            int sx = (int)floorf(__fsub_rn(fx, __fmul_rn(dist, dx)));
            int sy = (int)floorf(__fsub_rn(fy, __fmul_rn(dist, dy)));
            int sz = (int)floorf(__fsub_rn(fz, __fmul_rn(dist, dz)));
            if (sx < 0 || sx >= W || sy < 0 || sy >= H || sz < 0 || sz >= Z) break;
            int q = sz * HW + sy * W + sx;
            if (solid[q] > 0.5f) {
                for (int c = 0; c < C; ++c) {
                    acc[c] += T[c] * wall_emit_tot[c * vox + q];
                }
                break;
            } else {
                float tmax = 0.0f;
                for (int c = 0; c < C; ++c) {
                    int idx = c * vox + q;
                    acc[c] += T[c] * vol_d[idx];
                    T[c] *= trans[idx];
                    if (T[c] > tmax) tmax = T[c];
                }
                if (tmax < 1e-7f) break;
            }
        }
    }

    int base_out = (d * C) * vox + p;
    for (int c = 0; c < C; ++c) {
        int out_idx = base_out + c * vox;
        if (mode == 0) {
            out[out_idx] = acc[c];
        } else if (mode == 1) {
            out[out_idx] = z_in[out_idx] - acc[c];
        } else {
            out[out_idx] = acc[c] - z_in[out_idx];
        }
    }
}
