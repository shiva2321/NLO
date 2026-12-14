// Fused CUDA Radiative Transfer + Optical Precomputation + Adjoint Kernels

#define MAX_C 4

extern "C" __global__ void precompute_scene_k_kernel(
    const float* __restrict__ solid,      // (H, W)
    const float* __restrict__ albedo,     // (C, H, W)
    const float* __restrict__ sigma_a,    // (C, H, W)
    const float* __restrict__ sigma_s,    // (C, H, W)
    const float* __restrict__ dirs,       // (D, 2)
    float* __restrict__ trans_cell,       // (C, H, W)
    float* __restrict__ beta_cell,        // (C, H, W)
    float* __restrict__ sig_s_open,       // (C, H, W)
    float* __restrict__ opt4_bc,          // (C, 4, H, W)
    float* __restrict__ exposed_dhw,      // (D, H, W)
    float* __restrict__ hn_inv_hw,        // (H, W)
    float* __restrict__ hemi_norm_w,      // (C, D, H, W)
    int C, int D, int H, int W, float step_size
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int HW = H * W;
    int p = y * W + x;
    float sol = solid[p];
    float open = 1.0f - sol;
    float w_dir = 1.0f / (float)D;

    float hn = 0.0f;
    for (int d = 0; d < D; ++d) {
        float dx = dirs[d * 2 + 0];
        float dy = dirs[d * 2 + 1];
        int sx = (int)floorf((float)x + 0.5f - step_size * dx);
        int sy = (int)floorf((float)y + 0.5f - step_size * dy);
        float exp_val = 1.0f;
        if (sx >= 0 && sx < W && sy >= 0 && sy < H) {
            exp_val = 1.0f - solid[sy * W + sx];
        }
        exposed_dhw[d * HW + p] = exp_val;
        hn += w_dir * exp_val;
    }
    float inv_hn = 1.0f / fmaxf(hn, 1e-6f);
    hn_inv_hw[p] = inv_hn;

    for (int c = 0; c < C; ++c) {
        int idx = c * HW + p;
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

        int ob = (c * 4) * HW + p;
        opt4_bc[ob + 0 * HW] = sol;
        opt4_bc[ob + 1 * HW] = alb;
        opt4_bc[ob + 2 * HW] = 1.0f - expf(-st);
        opt4_bc[ob + 3 * HW] = (ss / (st + 1e-4f)) * open;

        for (int d = 0; d < D; ++d) {
            float we = w_dir * exposed_dhw[d * HW + p] * inv_hn;
            hemi_norm_w[(c * D + d) * HW + p] = we * alb;
        }
    }
}

extern "C" __global__ void compute_k_sources_iso_kernel(
    const float* __restrict__ rad,         // (D, C, H, W)
    const float* __restrict__ solid,       // (H, W)
    const float* __restrict__ albedo,      // (C, H, W)
    const float* __restrict__ wall_emit,   // (C, H, W) or nullptr-flag via emit_scale
    const float* __restrict__ vol_emit,    // (C, H, W)
    const float* __restrict__ sig_s_open,  // (C, H, W)
    const float* __restrict__ beta_cell,   // (C, H, W)
    const float* __restrict__ exposed_dhw, // (D, H, W)
    const float* __restrict__ hn_inv_hw,   // (H, W)
    float* __restrict__ out_wall,          // (C, H, W)  -> solid * wall_radiosity
    float* __restrict__ out_vol_beta,      // (C, H, W)  -> (1-solid) * vol_source * beta_cell
    int C, int D, int H, int W, float emit_scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    if (x >= W || y >= H || c >= C) return;

    int HW = H * W;
    int p = y * W + x;
    float sol = solid[p];
    float w_dir = 1.0f / (float)D;
    float inv_hn = hn_inv_hw[p];

    float sum_rad = 0.0f;
    float sum_wall = 0.0f;
    for (int d = 0; d < D; ++d) {
        float r = rad[(d * C + c) * HW + p];
        sum_rad += r;
        sum_wall += exposed_dhw[d * HW + p] * r;
    }

    int idx = c * HW + p;
    float mean_r = sum_rad * w_dir;
    float in_hemi = sum_wall * w_dir * inv_hn;

    float w_e = emit_scale * wall_emit[idx];
    float v_e = emit_scale * vol_emit[idx];

    out_wall[idx] = sol * (w_e + albedo[idx] * in_hemi);
    out_vol_beta[idx] = (1.0f - sol) * (v_e + sig_s_open[idx] * mean_r) * beta_cell[idx];
}

extern "C" __global__ void compute_k_sources_aniso_kernel(
    const float* __restrict__ rad,         // (D, C, H, W)
    const float* __restrict__ solid,       // (H, W)
    const float* __restrict__ albedo,      // (C, H, W)
    const float* __restrict__ wall_emit,   // (C, H, W)
    const float* __restrict__ vol_emit,    // (C, H, W)
    const float* __restrict__ sig_s_open,  // (C, H, W)
    const float* __restrict__ beta_cell,   // (C, H, W)
    const float* __restrict__ exposed_dhw, // (D, H, W)
    const float* __restrict__ hn_inv_hw,   // (H, W)
    const float* __restrict__ phase_mat,   // (D, D)
    float* __restrict__ out_wall,          // (C, H, W)
    float* __restrict__ out_vol_beta,      // (D, C, H, W)
    int C, int D, int H, int W, float emit_scale
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int dc = blockIdx.z;
    if (x >= W || y >= H || dc >= D * C) return;

    int d = dc / C;
    int c = dc % C;
    int HW = H * W;
    int p = y * W + x;
    int idx = c * HW + p;
    float sol = solid[p];
    float w_dir = 1.0f / (float)D;

    if (d == 0) {
        float sum_wall = 0.0f;
        for (int dj = 0; dj < D; ++dj) {
            sum_wall += exposed_dhw[dj * HW + p] * rad[(dj * C + c) * HW + p];
        }
        float in_hemi = sum_wall * w_dir * hn_inv_hw[p];
        out_wall[idx] = sol * (emit_scale * wall_emit[idx] + albedo[idx] * in_hemi);
    }

    float scat = 0.0f;
    const float* p_row = phase_mat + d * D;
    for (int dj = 0; dj < D; ++dj) {
        scat += p_row[dj] * rad[(dj * C + c) * HW + p];
    }
    scat *= w_dir;
    float v_e = emit_scale * vol_emit[idx];
    out_vol_beta[(d * C + c) * HW + p] = (1.0f - sol) * (v_e + sig_s_open[idx] * scat) * beta_cell[idx];
}

// Unified forward ray sweep:
//   mode == 0: out = T(wall, vol)
//   mode == 1: out = z_in - T(wall, vol)   (single-pass Krylov matvec A(z) = z - T(K(z))!)
//   mode == 2: out = T(wall, vol) - z_in   (residual r = T(Q+K(I)) - I!)
extern "C" __global__ void ray_sweep_unified_kernel(
    const float* __restrict__ solid,        // (H, W)
    const float* __restrict__ trans,        // (C, H, W)
    const float* __restrict__ wall_emit_tot,// (C, H, W)
    const float* __restrict__ vol_emit_tot, // (D_src, C, H, W)
    const float* __restrict__ dirs,         // (D, 2)
    const float* __restrict__ z_in,         // (D, C, H, W) when mode != 0
    float* __restrict__ out,                // (D, C, H, W)
    int D, int D_src, int C, int H, int W,
    float step_size, int max_steps, int mode
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.z;
    if (x >= W || y >= H || d >= D) return;

    int HW = H * W;
    int d_src = (D_src == 1) ? 0 : d;
    float dx = dirs[d * 2 + 0];
    float dy = dirs[d * 2 + 1];
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;

    float T[MAX_C];
    float acc[MAX_C];
    #pragma unroll
    for (int c = 0; c < MAX_C; ++c) {
        T[c] = 1.0f;
        acc[c] = 0.0f;
    }

    const float* vol_d = vol_emit_tot + (d_src * C) * HW;

    if (C == 3) {
        float t0 = 1.0f, t1 = 1.0f, t2 = 1.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        const float* v0 = vol_d;
        const float* v1 = vol_d + HW;
        const float* v2 = vol_d + 2 * HW;
        const float* w0 = wall_emit_tot;
        const float* w1 = wall_emit_tot + HW;
        const float* w2 = wall_emit_tot + 2 * HW;
        const float* tr0 = trans;
        const float* tr1 = trans + HW;
        const float* tr2 = trans + 2 * HW;
        for (int m = 1; m <= max_steps; ++m) {
            float dist = (float)m * step_size;
            int sx = (int)floorf(fx - dist * dx);
            int sy = (int)floorf(fy - dist * dy);
            if (sx < 0 || sx >= W || sy < 0 || sy >= H) break;
            int p = sy * W + sx;
            if (solid[p] > 0.5f) {
                a0 = fmaf(t0, w0[p], a0);
                a1 = fmaf(t1, w1[p], a1);
                a2 = fmaf(t2, w2[p], a2);
                break;
            } else {
                a0 = fmaf(t0, v0[p], a0);
                a1 = fmaf(t1, v1[p], a1);
                a2 = fmaf(t2, v2[p], a2);
                t0 *= tr0[p];
                t1 *= tr1[p];
                t2 *= tr2[p];
                if (fmaxf(t0, fmaxf(t1, t2)) < 1e-7f) break;
            }
        }
        acc[0] = a0; acc[1] = a1; acc[2] = a2;
    } else {
        for (int m = 1; m <= max_steps; ++m) {
            float dist = (float)m * step_size;
            int sx = (int)floorf(fx - dist * dx);
            int sy = (int)floorf(fy - dist * dy);
            if (sx < 0 || sx >= W || sy < 0 || sy >= H) break;

            int p = sy * W + sx;
            if (solid[p] > 0.5f) {
                for (int c = 0; c < C; ++c) {
                    acc[c] += T[c] * wall_emit_tot[c * HW + p];
                }
                break;
            } else {
                float tmax = 0.0f;
                for (int c = 0; c < C; ++c) {
                    int idx = c * HW + p;
                    acc[c] += T[c] * vol_d[idx];
                    T[c] *= trans[idx];
                    if (T[c] > tmax) tmax = T[c];
                }
                if (tmax < 1e-7f) break;
            }
        }
    }

    int base_out = (d * C) * HW + (y * W + x);
    for (int c = 0; c < C; ++c) {
        int out_idx = base_out + c * HW;
        if (mode == 0) {
            out[out_idx] = acc[c];
        } else if (mode == 1) {
            out[out_idx] = z_in[out_idx] - acc[c];
        } else {
            out[out_idx] = acc[c] - z_in[out_idx];
        }
    }
}

extern "C" __global__ void ray_sweep_bwd_kernel(
    const float* __restrict__ grad_out,   // (D, C, H, W)
    const float* __restrict__ solid,      // (H, W)
    const float* __restrict__ trans,      // (C, H, W)
    const float* __restrict__ beta_cell,  // (C, H, W)
    const float* __restrict__ dirs,       // (D, 2)
    float* __restrict__ g_wall,           // (C, H, W)
    float* __restrict__ g_vol,            // (D_src, C, H, W)
    int D, int D_src, int C, int H, int W,
    float step_size, int max_steps
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.z;
    if (x >= W || y >= H || d >= D) return;

    int HW = H * W;
    int d_src = (D_src == 1) ? 0 : d;
    int p_in = y * W + x;

    float go[MAX_C];
    float T[MAX_C];
    float gmax = 0.0f;
    for (int c = 0; c < C; ++c) {
        go[c] = grad_out[(d * C + c) * HW + p_in];
        T[c] = 1.0f;
        float a = fabsf(go[c]);
        if (a > gmax) gmax = a;
    }
    if (gmax == 0.0f) return;

    float dx = dirs[d * 2 + 0];
    float dy = dirs[d * 2 + 1];
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;
    float* gvol_d = g_vol + (d_src * C) * HW;

    for (int m = 1; m <= max_steps; ++m) {
        float dist = (float)m * step_size;
        int sx = (int)floorf(fx - dist * dx);
        int sy = (int)floorf(fy - dist * dy);
        if (sx < 0 || sx >= W || sy < 0 || sy >= H) break;

        int p = sy * W + sx;
        if (solid[p] > 0.5f) {
            for (int c = 0; c < C; ++c) {
                atomicAdd(&g_wall[c * HW + p], go[c] * T[c]);
            }
            break;
        } else {
            float tmax = 0.0f;
            for (int c = 0; c < C; ++c) {
                int idx = c * HW + p;
                atomicAdd(&gvol_d[idx], go[c] * T[c] * beta_cell[idx]);
                T[c] *= trans[idx];
                if (T[c] > tmax) tmax = T[c];
            }
            if (tmax < 1e-7f) break;
        }
    }
}

extern "C" __global__ void adjoint_k_prop_kernel(
    const float* __restrict__ solid,       // (H, W)
    const float* __restrict__ albedo,      // (C, H, W)
    const float* __restrict__ sig_s_open,  // (C, H, W)
    const float* __restrict__ exposed_dhw, // (D, H, W)
    const float* __restrict__ hn_inv_hw,   // (H, W)
    const float* __restrict__ phase_mat,   // (D, D) or nullptr when iso
    const float* __restrict__ g_wall,      // (C, H, W)
    const float* __restrict__ g_vol,       // (D_src, C, H, W)
    float* __restrict__ grad_emit,         // (C, H, W) accumulator
    float* __restrict__ g_rad_next,        // (D, C, H, W)
    int D, int D_src, int C, int H, int W
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int dc = blockIdx.z;
    if (x >= W || y >= H || dc >= D * C) return;

    int d = dc / C;
    int c = dc % C;
    int HW = H * W;
    int p = y * W + x;
    int idx = c * HW + p;
    float sol = solid[p];
    float w_dir = 1.0f / (float)D;

    if (d == 0) {
        float gv_sum = 0.0f;
        if (D_src == 1) {
            gv_sum = g_vol[idx];
        } else {
            for (int di = 0; di < D; ++di) {
                gv_sum += g_vol[(di * C + c) * HW + p];
            }
        }
        grad_emit[idx] += sol * g_wall[idx] + (1.0f - sol) * gv_sum;
    }

    float we = w_dir * exposed_dhw[d * HW + p] * hn_inv_hw[p];
    float w_part = sol * albedo[idx] * we * g_wall[idx];
    float v_part = 0.0f;
    if (D_src == 1) {
        v_part = (1.0f - sol) * sig_s_open[idx] * w_dir * g_vol[idx];
    } else {
        float s = 0.0f;
        for (int dj = 0; dj < D; ++dj) {
            s += phase_mat[dj * D + d] * g_vol[(dj * C + c) * HW + p];
        }
        v_part = (1.0f - sol) * sig_s_open[idx] * w_dir * s;
    }
    g_rad_next[(d * C + c) * HW + p] = w_part + v_part;
}

extern "C" __global__ void compose_lamps_kernel(
    const float* __restrict__ base_wall,  // (C, HW)
    const float* __restrict__ base_vol,   // (C, HW)
    const float* __restrict__ solid,      // (HW)
    const float* __restrict__ lamp_masks, // (M, HW)
    const float* __restrict__ powers,     // (M, C)
    float* __restrict__ out_wall,         // (C, HW)
    float* __restrict__ out_vol,          // (C, HW)
    int M, int C, int HW
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y;
    if (p >= HW || c >= C) return;

    float e = 0.0f;
    for (int m = 0; m < M; ++m) {
        e = fmaf(lamp_masks[m * HW + p], fmaxf(powers[m * C + c], 0.0f), e);
    }
    float sol = solid[p];
    int idx = c * HW + p;
    out_wall[idx] = base_wall[idx] + e * sol;
    out_vol[idx] = base_vol[idx] + e * (1.0f - sol);
}

extern "C" __global__ void fluence_loss_seed_kernel(
    const float* __restrict__ rad,         // (D, C, HW)
    const float* __restrict__ target_phi,  // (C, HW)
    const float* __restrict__ target_mask, // (HW)
    float* __restrict__ g_rad,             // (D, C, HW)
    double* __restrict__ out_loss_sum,     // (1) zeroed
    int D, int C, int HW, float denom
) {
    __shared__ double smem[32];
    int tid = threadIdx.x;
    int p = blockIdx.x * blockDim.x + tid;
    int c = blockIdx.y;
    float sq_val = 0.0f;
    if (p < HW && c < C) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) {
            acc += rad[(d * C + c) * HW + p];
        }
        float phi = acc / (float)D;
        float m = target_mask[p];
        float diff = (phi - target_phi[c * HW + p]) * m;
        sq_val = diff * diff;
        float g = (2.0f / ((float)D * denom)) * diff * m;
        for (int d = 0; d < D; ++d) {
            g_rad[(d * C + c) * HW + p] = g;
        }
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sq_val += __shfl_down_sync(0xffffffff, sq_val, off);
    }
    if (lane == 0) smem[wid] = (double)sq_val;
    __syncthreads();
    double dsum = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            dsum += __shfl_down_sync(0xffffffff, dsum, off);
        }
        if (tid == 0 && dsum != 0.0) atomicAdd(out_loss_sum, dsum);
    }
}

extern "C" __global__ void accum_lamp_grad_kernel(
    const float* __restrict__ grad_emit,  // (C, HW)
    const float* __restrict__ lamp_masks, // (M, HW)
    double* __restrict__ grad_powers,     // (M * C) zeroed
    int M, int C, int HW
) {
    __shared__ double smem[32];
    int tid = threadIdx.x;
    int mc = blockIdx.y;
    if (mc >= M * C) return;
    int m = mc / C;
    int c = mc % C;
    float val = 0.0f;
    for (int p = blockIdx.x * blockDim.x + tid; p < HW; p += blockDim.x * gridDim.x) {
        val = fmaf(grad_emit[c * HW + p], lamp_masks[m * HW + p], val);
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    if (lane == 0) smem[wid] = (double)val;
    __syncthreads();
    double dsum = (tid < (blockDim.x >> 5)) ? smem[lane] : 0.0;
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            dsum += __shfl_down_sync(0xffffffff, dsum, off);
        }
        if (tid == 0 && dsum != 0.0) atomicAdd(&grad_powers[mc], dsum);
    }
}
