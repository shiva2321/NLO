// SAH BVH2 Ray-Triangle Traversal, Primary G-Buffer + Motion Vectors, ReSTIR DI, and Sparse NRC Path Collector

#define FLT_BIG 1e20f
#define QUERY_STRIDE 16
#define MAX_TRAIN_DEPTH 3

struct f3 { float x, y, z; };

__inline__ __device__ f3 mk3(float x, float y, float z) { f3 v = {x, y, z}; return v; }
__inline__ __device__ f3 add3(f3 a, f3 b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
__inline__ __device__ f3 sub3(f3 a, f3 b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
__inline__ __device__ f3 mul3(f3 a, float s) { return mk3(a.x * s, a.y * s, a.z * s); }
__inline__ __device__ f3 had3(f3 a, f3 b) { return mk3(a.x * b.x, a.y * b.y, a.z * b.z); }
__inline__ __device__ float dot3(f3 a, f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__inline__ __device__ f3 cross3(f3 a, f3 b) {
    return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__inline__ __device__ f3 norm3(f3 v) {
    float l2 = dot3(v, v);
    if (l2 < 1e-16f) return mk3(0.0f, 1.0f, 0.0f);
    return mul3(v, rsqrtf(l2));
}
__inline__ __device__ float lum3(f3 v) {
    return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z;
}

__inline__ __device__ void pcg_init(unsigned long long seed, unsigned long long seq, unsigned long long* st) {
    *st = 0ULL;
    unsigned long long inc = (seq << 1ULL) | 1ULL;
    *st = (*st) * 6364136223846793005ULL + inc;
    *st += seed;
    *st = (*st) * 6364136223846793005ULL + inc;
}
__inline__ __device__ float rng_f32(unsigned long long* st) {
    unsigned long long old = *st;
    *st = old * 6364136223846793005ULL + 1442695040888963407ULL;
    unsigned int xr = (unsigned int)(((old >> 18ULL) ^ old) >> 27ULL);
    unsigned int rot = (unsigned int)(old >> 59ULL);
    unsigned int r = (xr >> rot) | (xr << ((-rot) & 31U));
    return (float)(r & 0x00FFFFFFU) * (1.0f / 16777216.0f);
}

__inline__ __device__ void onb_f(f3 n, f3* t, f3* b) {
    if (n.z < -0.99999f) {
        *t = mk3(0.0f, -1.0f, 0.0f);
        *b = mk3(-1.0f, 0.0f, 0.0f);
        return;
    }
    float a = 1.0f / (1.0f + n.z);
    float bx = -n.x * n.y * a;
    *t = mk3(1.0f - n.x * n.x * a, bx, -n.x);
    *b = mk3(bx, 1.0f - n.y * n.y * a, -n.y);
}

struct BvhMat {
    f3 alb, spec_alb, emit;
    float rough, spec_frac, flags;
};

__inline__ __device__ BvhMat load_bvh_mat(const float* mats, unsigned int mid) {
    const float4* mp = (const float4*)(mats + mid * 16);
    float4 a = mp[0], b = mp[1], c = mp[2];
    BvhMat m;
    m.alb = mk3(a.x, a.y, a.z);
    m.rough = fminf(fmaxf(a.w, 0.05f), 1.0f);
    m.spec_alb = mk3(b.x, b.y, b.z);
    m.spec_frac = b.w;
    m.emit = mk3(c.x, c.y, c.z);
    m.flags = c.w;
    return m;
}

__inline__ __device__ f3 eval_env_sky(f3 d, const float* env) {
    // env[0..3]: sun_dir(3), sun_cos_half
    // env[4..7]: sun_rad(3), fog_sigma_t
    // env[8..11]: sky_hor(3), fog_g
    // env[12..15]: sky_zen(3), sun_cone_pdf_scale
    // env[16..19]: fog_sigma_s(3), world_scale
    f3 sd = mk3(env[0], env[1], env[2]);
    float cos_h = env[3];
    float t_up = fminf(fmaxf(d.y * 0.5f + 0.5f, 0.0f), 1.0f);
    f3 sky = mk3(
        env[8]  + (env[12] - env[8])  * t_up,
        env[9]  + (env[13] - env[9])  * t_up,
        env[10] + (env[14] - env[10]) * t_up
    );
    if (dot3(d, sd) >= cos_h) {
        sky.x += env[4];
        sky.y += env[5];
        sky.z += env[6];
    }
    return sky;
}

__inline__ __device__ bool aabb_hit_f(f3 o, f3 inv_d, const float* bmin, const float* bmax, float tmax, float* t_near) {
    float t0x = (bmin[0] - o.x) * inv_d.x, t1x = (bmax[0] - o.x) * inv_d.x;
    float t0y = (bmin[1] - o.y) * inv_d.y, t1y = (bmax[1] - o.y) * inv_d.y;
    float t0z = (bmin[2] - o.z) * inv_d.z, t1z = (bmax[2] - o.z) * inv_d.z;
    float tmin = fmaxf(0.0f, fmaxf(fminf(t0x, t1x), fmaxf(fminf(t0y, t1y), fminf(t0z, t1z))));
    float tbax = fminf(tmax, fminf(fmaxf(t0x, t1x), fminf(fmaxf(t0y, t1y), fmaxf(t0z, t1z))));
    *t_near = tmin;
    return tbax >= tmin && tbax >= 0.0f;
}

__inline__ __device__ bool tri_hit_mt(f3 o, f3 d, f3 v0, f3 e1, f3 e2, float tmax, float* t_out, float* u_out, float* v_out) {
    f3 pv = cross3(d, e2);
    float det = dot3(e1, pv);
    if (fabsf(det) < 1e-9f) return false;
    float inv_det = 1.0f / det;
    f3 tv = sub3(o, v0);
    float u = dot3(tv, pv) * inv_det;
    if (u < 0.0f || u > 1.0f) return false;
    f3 qv = cross3(tv, e1);
    float v = dot3(d, qv) * inv_det;
    if (v < 0.0f || (u + v) > 1.0f) return false;
    float t = dot3(e2, qv) * inv_det;
    if (t > 2e-4f && t < tmax) {
        *t_out = t; *u_out = u; *v_out = v;
        return true;
    }
    return false;
}

struct BvhHit {
    bool found;
    float t, u, v, area, p_sel;
    unsigned int tri_idx, mat_id, inst_id;
    f3 pos, geom_n, shade_n;
};

__device__ BvhHit bvh_intersect_closest(
    f3 o, f3 d, float tmax,
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ tri_shade
) {
    BvhHit best;
    best.found = false;
    best.t = tmax;
    best.u = 0.0f; best.v = 0.0f;
    best.tri_idx = 0; best.mat_id = 0; best.inst_id = 0;

    f3 inv_d = mk3(
        fabsf(d.x) > 1e-8f ? 1.0f / d.x : (d.x >= 0.0f ? 1e8f : -1e8f),
        fabsf(d.y) > 1e-8f ? 1.0f / d.y : (d.y >= 0.0f ? 1e8f : -1e8f),
        fabsf(d.z) > 1e-8f ? 1.0f / d.z : (d.z >= 0.0f ? 1e8f : -1e8f)
    );

    unsigned int stk_ref[32];
    unsigned int stk_cnt[32];
    int sp = 0;
    stk_ref[sp] = 0U;
    stk_cnt[sp] = 0U;
    sp++;

    while (sp > 0) {
        sp--;
        unsigned int ref_id = stk_ref[sp];
        unsigned int cnt = stk_cnt[sp];
        if (cnt > 0U) {
            for (unsigned int k = 0U; k < cnt; ++k) {
                unsigned int ti = ref_id + k;
                const float4* tp = (const float4*)(tri_isect + ti * 12);
                float4 a = tp[0], b = tp[1], c = tp[2];
                f3 v0 = mk3(a.x, a.y, a.z);
                f3 e1 = mk3(b.x, b.y, b.z);
                f3 e2 = mk3(c.x, c.y, c.z);
                float ht, hu, hv;
                if (tri_hit_mt(o, d, v0, e1, e2, best.t, &ht, &hu, &hv)) {
                    best.found = true;
                    best.t = ht; best.u = hu; best.v = hv;
                    best.tri_idx = ti;
                    best.mat_id = __float_as_uint(a.w);
                    best.inst_id = __float_as_uint(b.w);
                }
            }
            continue;
        }

        const float* nd = bvh_nodes + ref_id * 16;
        float tl, tr;
        bool hl = aabb_hit_f(o, inv_d, nd + 0, nd + 3, best.t, &tl);
        bool hr = aabb_hit_f(o, inv_d, nd + 6, nd + 9, best.t, &tr);
        unsigned int lr = __float_as_uint(nd[12]);
        unsigned int lc = __float_as_uint(nd[13]);
        unsigned int rr = __float_as_uint(nd[14]);
        unsigned int rc = __float_as_uint(nd[15]);
        if (hr && tr > -1.0f && nd[6] > nd[9]) hr = false; // empty right guard

        if (hl && hr) {
            if (tl <= tr) {
                if (sp < 30) { stk_ref[sp] = rr; stk_cnt[sp] = rc; sp++; stk_ref[sp] = lr; stk_cnt[sp] = lc; sp++; }
            } else {
                if (sp < 30) { stk_ref[sp] = lr; stk_cnt[sp] = lc; sp++; stk_ref[sp] = rr; stk_cnt[sp] = rc; sp++; }
            }
        } else if (hl) {
            if (sp < 31) { stk_ref[sp] = lr; stk_cnt[sp] = lc; sp++; }
        } else if (hr) {
            if (sp < 31) { stk_ref[sp] = rr; stk_cnt[sp] = rc; sp++; }
        }
    }

    if (best.found) {
        best.pos = add3(o, mul3(d, best.t));
        const float4* ip = (const float4*)(tri_isect + best.tri_idx * 12);
        f3 e1 = mk3(ip[1].x, ip[1].y, ip[1].z);
        f3 e2 = mk3(ip[2].x, ip[2].y, ip[2].z);
        best.geom_n = norm3(cross3(e1, e2));
        if (dot3(best.geom_n, d) > 0.0f) best.geom_n = mul3(best.geom_n, -1.0f);

        const float4* sp_arr = (const float4*)(tri_shade + best.tri_idx * 12);
        f3 n0 = mk3(sp_arr[0].x, sp_arr[0].y, sp_arr[0].z);
        best.area = sp_arr[0].w;
        f3 n1 = mk3(sp_arr[1].x, sp_arr[1].y, sp_arr[1].z);
        best.p_sel = sp_arr[1].w;
        f3 n2 = mk3(sp_arr[2].x, sp_arr[2].y, sp_arr[2].z);
        float w0 = 1.0f - best.u - best.v;
        f3 sn = norm3(add3(mul3(n0, w0), add3(mul3(n1, best.u), mul3(n2, best.v))));
        if (dot3(sn, d) > 0.0f) sn = mul3(sn, -1.0f);
        best.shade_n = sn;
    }
    return best;
}

__device__ bool bvh_occluded(
    f3 o, f3 d, float tmax,
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect
) {
    f3 inv_d = mk3(
        fabsf(d.x) > 1e-8f ? 1.0f / d.x : (d.x >= 0.0f ? 1e8f : -1e8f),
        fabsf(d.y) > 1e-8f ? 1.0f / d.y : (d.y >= 0.0f ? 1e8f : -1e8f),
        fabsf(d.z) > 1e-8f ? 1.0f / d.z : (d.z >= 0.0f ? 1e8f : -1e8f)
    );
    unsigned int stk_ref[32];
    unsigned int stk_cnt[32];
    int sp = 0;
    stk_ref[sp] = 0U; stk_cnt[sp] = 0U; sp++;

    while (sp > 0) {
        sp--;
        unsigned int ref_id = stk_ref[sp];
        unsigned int cnt = stk_cnt[sp];
        if (cnt > 0U) {
            for (unsigned int k = 0U; k < cnt; ++k) {
                unsigned int ti = ref_id + k;
                const float4* tp = (const float4*)(tri_isect + ti * 12);
                float4 a = tp[0], b = tp[1], c = tp[2];
                float ht, hu, hv;
                if (tri_hit_mt(o, d, mk3(a.x, a.y, a.z), mk3(b.x, b.y, b.z), mk3(c.x, c.y, c.z), tmax, &ht, &hu, &hv)) {
                    return true;
                }
            }
            continue;
        }
        const float* nd = bvh_nodes + ref_id * 16;
        float tl, tr;
        bool hl = aabb_hit_f(o, inv_d, nd + 0, nd + 3, tmax, &tl);
        bool hr = aabb_hit_f(o, inv_d, nd + 6, nd + 9, tmax, &tr);
        if (hr && nd[6] > nd[9]) hr = false;
        unsigned int lr = __float_as_uint(nd[12]), lc = __float_as_uint(nd[13]);
        unsigned int rr = __float_as_uint(nd[14]), rc = __float_as_uint(nd[15]);
        if (hl && hr) {
            if (sp < 30) { stk_ref[sp] = rr; stk_cnt[sp] = rc; sp++; stk_ref[sp] = lr; stk_cnt[sp] = lc; sp++; }
        } else if (hl) {
            if (sp < 31) { stk_ref[sp] = lr; stk_cnt[sp] = lc; sp++; }
        } else if (hr) {
            if (sp < 31) { stk_ref[sp] = rr; stk_cnt[sp] = rc; sp++; }
        }
    }
    return false;
}

// GGX + Lambertian BSDF
__inline__ __device__ float ggx_d_f(float ndoth, float alpha2) {
    float d = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    return alpha2 / fmaxf(3.14159265f * d * d, 1e-8f);
}
__inline__ __device__ float ggx_g1_f(float ndotv, float alpha2) {
    float s = sqrtf(fmaxf(alpha2 + (1.0f - alpha2) * ndotv * ndotv, 1e-8f));
    return (2.0f * ndotv) / fmaxf(ndotv + s, 1e-6f);
}

__device__ void eval_bsdf_bvh(
    const BvhMat* mat, f3 n, f3 wo, f3 wi, f3* fc_out, float* pdf_out
) {
    float ndotwi = fmaxf(dot3(n, wi), 0.0f);
    float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
    if (ndotwi <= 0.0f) { *fc_out = mk3(0.0f, 0.0f, 0.0f); *pdf_out = 0.0f; return; }
    float w_d = 1.0f - mat->spec_frac;
    float w_s = mat->spec_frac;
    float inv_pi = 0.318309886f;
    float pdf_diff = ndotwi * inv_pi;
    f3 fc = mul3(mat->alb, w_d * pdf_diff);
    float pdf = w_d * pdf_diff;
    if (w_s > 1e-5f) {
        f3 h = norm3(add3(wo, wi));
        float ndoth = fmaxf(dot3(n, h), 0.0f);
        float wodoth = fmaxf(dot3(wo, h), 1e-4f);
        float widoth = fmaxf(dot3(wi, h), 0.0f);
        float alpha = fminf(fmaxf(mat->rough * mat->rough, 0.015f), 1.0f);
        float alpha2 = alpha * alpha;
        float dv = ggx_d_f(ndoth, alpha2);
        float gv = ggx_g1_f(ndotwo, alpha2) * ggx_g1_f(ndotwi, alpha2);
        float om = 1.0f - widoth;
        float f_sch = om * om * om * om * om;
        float sc = (w_s * dv * gv) / fmaxf(4.0f * ndotwo, 1e-5f);
        fc.x += sc * (mat->spec_alb.x + (1.0f - mat->spec_alb.x) * f_sch);
        fc.y += sc * (mat->spec_alb.y + (1.0f - mat->spec_alb.y) * f_sch);
        fc.z += sc * (mat->spec_alb.z + (1.0f - mat->spec_alb.z) * f_sch);
        float pdf_spec = (dv * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
        pdf += w_s * pdf_spec;
    }
    *fc_out = fc;
    *pdf_out = pdf;
}

__device__ bool sample_bsdf_bvh(
    const BvhMat* mat, f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_out, f3* weight_out
) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float u0 = rng_f32(rng), u1 = rng_f32(rng), u2 = rng_f32(rng);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    f3 wi;
    if (u0 < mat->spec_frac) {
        float alpha = fminf(fmaxf(mat->rough * mat->rough, 0.015f), 1.0f);
        float alpha2 = alpha * alpha;
        float cos2 = (1.0f - u1) / fmaxf(1.0f + (alpha2 - 1.0f) * u1, 1e-6f);
        float cos_t = sqrtf(fmaxf(cos2, 0.0f));
        float sin_t = sqrtf(fmaxf(1.0f - cos2, 0.0f));
        f3 h = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(n, cos_t)));
        wi = sub3(mul3(h, 2.0f * dot3(wo, h)), wo);
    } else {
        float r = sqrtf(u1);
        float z = sqrtf(fmaxf(1.0f - u1, 0.0f));
        wi = add3(add3(mul3(tx, r * cp), mul3(bx, r * sp)), mul3(n, z));
    }
    if (dot3(n, wi) <= 1e-5f) return false;
    f3 fc;
    float pdf;
    eval_bsdf_bvh(mat, n, wo, wi, &fc, &pdf);
    if (pdf <= 1e-7f) return false;
    *wi_out = wi; *pdf_out = pdf; *weight_out = mul3(fc, 1.0f / pdf);
    return true;
}

__device__ int sample_emissive_cdf(const float* emissives, int num_emit, float u, float* pdf_tri_out) {
    if (num_emit <= 1) { *pdf_tri_out = 1.0f; return 0; }
    int lo = 0, hi = num_emit - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (emissives[mid * 16 + 7] < u) lo = mid + 1;
        else hi = mid;
    }
    float c_hi = emissives[lo * 16 + 7];
    float c_lo = (lo > 0) ? emissives[(lo - 1) * 16 + 7] : 0.0f;
    *pdf_tri_out = fmaxf(c_hi - c_lo, 1e-7f);
    return lo;
}

__inline__ __device__ void sample_tri_bary(float u1, float u2, float* bu_out, float* bv_out) {
    float su = sqrtf(u1);
    *bu_out = 1.0f - su;
    *bv_out = u2 * su;
}

__device__ f3 sample_sun_dir(f3 sun_dir, float cos_half, float u1, float u2) {
    f3 tx, bx;
    onb_f(sun_dir, &tx, &bx);
    float cos_t = (1.0f - u1) + u1 * cos_half;
    float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    return norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(sun_dir, cos_t)));
}

// Unified direct-light candidate evaluation (type: 1=emissive tri, 2=sun) returning unshadowed radiance & p_pdf
__device__ f3 eval_light_candidate(
    f3 x, f3 n, f3 wo, const BvhMat* mat,
    int ltype, int tri_idx, float lu, float lv,
    const float* __restrict__ emissives, int num_emit, const float* __restrict__ env,
    f3* wi_out, float* dist_out, float* area_pdf_out
) {
    if (ltype == 2) {
        f3 s_dir = mk3(env[0], env[1], env[2]);
        float cos_h = env[3];
        f3 wi = sample_sun_dir(s_dir, cos_h, lu, lv);
        *wi_out = wi;
        *dist_out = 1e6f;
        float sun_sa = 6.283185307f * fmaxf(1.0f - cos_h, 1e-5f);
        *area_pdf_out = 1.0f / sun_sa;
        if (dot3(n, wi) <= 1e-5f) return mk3(0.0f, 0.0f, 0.0f);
        f3 fc; float bpdf;
        eval_bsdf_bvh(mat, n, wo, wi, &fc, &bpdf);
        f3 srad = mk3(env[4], env[5], env[6]);
        return had3(fc, srad);
    }
    const float* ep = emissives + tri_idx * 16;
    f3 v0 = mk3(ep[0], ep[1], ep[2]);
    float area = ep[3];
    f3 e1 = mk3(ep[4], ep[5], ep[6]);
    f3 e2 = mk3(ep[8], ep[9], ep[10]);
    f3 emit = mk3(ep[12], ep[13], ep[14]);
    f3 ln = norm3(cross3(e1, e2));

    f3 y = add3(v0, add3(mul3(e1, lu), mul3(e2, lv)));
    f3 tol = sub3(y, x);
    float d2 = fmaxf(dot3(tol, tol), 1e-6f);
    float dist = sqrtf(d2);
    f3 wi = mul3(tol, 1.0f / dist);
    *wi_out = wi;
    *dist_out = dist;
    float cos_l = fabsf(dot3(ln, wi));
    if (cos_l <= 1e-5f || dot3(n, wi) <= 1e-5f) {
        *area_pdf_out = 1e8f;
        return mk3(0.0f, 0.0f, 0.0f);
    }
    float c_hi = ep[7];
    float c_lo = (tri_idx > 0) ? emissives[(tri_idx - 1) * 16 + 7] : 0.0f;
    float p_sel = fmaxf(c_hi - c_lo, 1e-7f);
    *area_pdf_out = (p_sel * d2) / fmaxf(area * cos_l, 1e-8f);
    f3 fc; float bpdf;
    eval_bsdf_bvh(mat, n, wo, wi, &fc, &bpdf);
    return had3(fc, emit);
}

__inline__ __device__ f3 eff_albedo_bvh(const BvhMat* m) {
    float wd = 1.0f - m->spec_frac;
    return mk3(
        wd * m->alb.x + m->spec_frac * m->spec_alb.x,
        wd * m->alb.y + m->spec_frac * m->spec_alb.y,
        wd * m->alb.z + m->spec_frac * m->spec_alb.z
    );
}

__inline__ __device__ void write_soa_q(
    float* q_geom, float* q_thru, int stride, int pix,
    f3 pos, f3 wo, f3 n, f3 alb, float rough, f3 thru
) {
    q_geom[0 * stride + pix] = pos.x; q_geom[1 * stride + pix] = pos.y; q_geom[2 * stride + pix] = pos.z;
    q_geom[3 * stride + pix] = wo.x;  q_geom[4 * stride + pix] = wo.y;  q_geom[5 * stride + pix] = wo.z;
    q_geom[6 * stride + pix] = n.x;   q_geom[7 * stride + pix] = n.y;   q_geom[8 * stride + pix] = n.z;
    q_geom[9 * stride + pix] = alb.x; q_geom[10 * stride + pix] = alb.y; q_geom[11 * stride + pix] = alb.z;
    q_geom[12 * stride + pix] = rough;
    q_geom[13 * stride + pix] = 0.0f;
    q_geom[14 * stride + pix] = fabsf(dot3(n, wo));
    q_geom[15 * stride + pix] = 1.0f;
    q_thru[0 * stride + pix] = thru.x;
    q_thru[1 * stride + pix] = thru.y;
    q_thru[2 * stride + pix] = thru.z;
}

// 1. Primary G-Buffer + Exact Screen-Space Reprojected Motion Vectors
extern "C" __global__ void bvh_gbuffer_kernel(
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ tri_shade,
    const float* __restrict__ mats,
    const float* __restrict__ env,
    // Current camera + Prev camera (inv_proj via basis)
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u, // prev unit fwd
    float prx_u, float pry_u, float prz_u, // prev unit right
    float pux_u, float puy_u, float puz_u, // prev unit up
    float prev_inv_half_w, float prev_inv_half_h,
    float jx, float jy, float pjx, float pjy,
    float4* __restrict__ g_pos_t,
    float4* __restrict__ g_norm_r,
    float4* __restrict__ g_alb_sf,
    float4* __restrict__ g_emit,
    unsigned int* __restrict__ g_mat_id,
    float2* __restrict__ g_motion,
    int W, int H
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W;
    int y = pix / W;
    float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    BvhHit hit = bvh_intersect_closest(o, d, FLT_BIG, bvh_nodes, tri_isect, tri_shade);
    if (!hit.found) {
        f3 sky = eval_env_sky(d, env);
        g_pos_t[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        g_norm_r[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        g_alb_sf[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_emit[pix] = make_float4(sky.x, sky.y, sky.z, 0.0f);
        g_mat_id[pix] = 0xFFFFFFFFU;
        g_motion[pix] = make_float2(0.0f, 0.0f);
        return;
    }

    BvhMat mat = load_bvh_mat(mats, hit.mat_id);
    f3 eff_alb = eff_albedo_bvh(&mat);
    float fog_t = env[7];
    float t_vis = (fog_t > 1e-6f) ? expf(-fog_t * hit.t) : 1.0f;

    g_pos_t[pix] = make_float4(hit.pos.x, hit.pos.y, hit.pos.z, hit.t);
    g_norm_r[pix] = make_float4(hit.shade_n.x, hit.shade_n.y, hit.shade_n.z, mat.rough);
    g_alb_sf[pix] = make_float4(eff_alb.x, eff_alb.y, eff_alb.z, mat.spec_frac);
    g_emit[pix] = make_float4(mat.emit.x * t_vis, mat.emit.y * t_vis, mat.emit.z * t_vis, (float)hit.mat_id);
    g_mat_id[pix] = ((hit.inst_id & 0xFFFFU) << 16) | (hit.mat_id & 0xFFFFU);

    // Analytic projection into previous frame screen space
    f3 rel = sub3(hit.pos, mk3(pcx, pcy, pcz));
    float pz = dot3(rel, mk3(pfx_u, pfy_u, pfz_u));
    if (pz > 1e-4f) {
        float px_ndc = dot3(rel, mk3(prx_u, pry_u, prz_u)) * prev_inv_half_w / pz;
        float py_ndc = dot3(rel, mk3(pux_u, puy_u, puz_u)) * prev_inv_half_h / pz;
        float prev_px = (px_ndc * 0.5f + 0.5f) * (float)W - 0.5f - pjx;
        float prev_py = (1.0f - (py_ndc * 0.5f + 0.5f)) * (float)H - 0.5f - pjy;
        g_motion[pix] = make_float2(prev_px - (float)x, prev_py - (float)y);
    } else {
        g_motion[pix] = make_float2(1e6f, 1e6f);
    }
}

// 2A. ReSTIR DI Pass 1: M=8 Candidate RIS + Visibility Check + Temporal Reuse
extern "C" __global__ void restir_di_initial_kernel(
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ mats,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_alb_sf,
    const unsigned int* __restrict__ g_mat_id,
    const float2* __restrict__ g_motion,
    const float4* __restrict__ g_pos_t_prev,
    const float4* __restrict__ g_norm_r_prev,
    const unsigned int* __restrict__ g_mat_id_prev,
    const float4* __restrict__ res_a_prev,
    const float4* __restrict__ res_b_prev,
    float4* __restrict__ res_a_mid,
    float4* __restrict__ res_b_mid,
    float cx, float cy, float cz,
    int W, int H, int has_prev, int use_restir, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        res_a_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && !has_sun) {
        res_a_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_mid[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 1ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    unsigned int mid_full = g_mat_id[pix];
    BvhMat mat = load_bvh_mat(mats, mid_full & 0xFFFFU);

    // Reservoir state
    unsigned int r_code = 0U; // (ltype << 24) | tri_idx
    float r_u = 0.0f, r_v = 0.0f, r_w_sum = 0.0f, r_phat = 0.0f, r_M = 0.0f;

    float p_sun_prob = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    const int M_CAND = use_restir ? 4 : 1;
    for (int k = 0; k < M_CAND; ++k) {
        int ltype = (rng_f32(&rng) < p_sun_prob) ? 2 : 1;
        int tid = 0;
        float cu, cv, p_tri;
        if (ltype == 1) {
            tid = sample_emissive_cdf(emissives, num_emit, rng_f32(&rng), &p_tri);
            sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &cu, &cv);
        } else {
            cu = rng_f32(&rng); cv = rng_f32(&rng);
        }

        f3 wi; float dist, apdf;
        f3 rad = eval_light_candidate(pos, norm, wo, &mat, ltype, tid, cu, cv, emissives, num_emit, env, &wi, &dist, &apdf);
        float p_mix_pdf = (ltype == 2) ? (fmaxf(p_sun_prob, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun_prob, 1e-4f) * apdf);
        float phat = lum3(rad);
        float w_cand = (p_mix_pdf > 1e-8f) ? (phat / p_mix_pdf) : 0.0f;

        r_w_sum += w_cand;
        r_M += 1.0f;
        if (r_w_sum > 0.0f && rng_f32(&rng) * r_w_sum < w_cand) {
            r_code = ((unsigned int)ltype << 24) | ((unsigned int)tid & 0x00FFFFFFU);
            r_u = cu; r_v = cv; r_phat = phat;
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (r_w_sum / (r_phat * r_M)) : 0.0f;

    // Shadow visibility test for current candidate
    if (W_fin > 0.0f) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 wi; float dist, apdf;
        eval_light_candidate(pos, norm, wo, &mat, lt, tid, r_u, r_v, emissives, num_emit, env, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 3e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 5e-4f);
        if (tmax > 2e-4f && bvh_occluded(orig, wi, tmax, bvh_nodes, tri_isect)) {
            W_fin = 0.0f;
            r_w_sum = 0.0f;
            r_phat = 0.0f;
        }
    }

    // Temporal reservoir reuse via motion vectors (enabled when use_restir == 1 || use_restir == 2)
    float from_temporal = 0.0f;
    if ((use_restir == 1 || use_restir == 2) && has_prev) {
        float2 mv = g_motion[pix];
        int x = pix % W, y = pix / W;
        int qx = (int)llroundf((float)x + mv.x);
        int qy = (int)llroundf((float)y + mv.y);
        if (qx >= 0 && qx < W && qy >= 0 && qy < H) {
            int qpix = qy * W + qx;
            float4 pt_q = g_pos_t_prev[qpix];
            float4 nr_q = g_norm_r_prev[qpix];
            unsigned int m_q = g_mat_id_prev[qpix];
            if (pt_q.w > 0.0f && m_q == mid_full && dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) > 0.90f &&
                fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) < 0.05f) {
                float4 pa = res_a_prev[qpix];
                float4 pb = res_b_prev[qpix];
                unsigned int p_code = __float_as_uint(pa.x);
                float pW = pa.w;
                float pM = fminf(pb.y, 16.0f);
                if (pM > 0.0f) {
                    float w_prev = 0.0f, ph_cur = 0.0f;
                    if (pW > 0.0f && p_code != 0U) {
                        int lt = (int)(p_code >> 24);
                        int tid = (int)(p_code & 0x00FFFFFFU);
                        if (lt == 2 || tid < num_emit) {
                            f3 wi; float dist, apdf;
                            f3 rad = eval_light_candidate(pos, norm, wo, &mat, lt, tid, pa.y, pa.z, emissives, num_emit, env, &wi, &dist, &apdf);
                            ph_cur = lum3(rad);
                            w_prev = ph_cur * pW * pM;
                        }
                    }
                    float w_comb = r_phat * W_fin * r_M + w_prev;
                    r_M += pM;
                    if (w_comb > 0.0f && rng_f32(&rng) * w_comb < w_prev) {
                        r_code = p_code; r_u = pa.y; r_v = pa.z; r_phat = ph_cur;
                        from_temporal = 1.0f;
                    }
                    W_fin = (r_phat > 1e-8f) ? (w_comb / (r_phat * r_M)) : 0.0f;
                }
            }
        }
    }

    res_a_mid[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_mid[pix] = make_float4(r_phat, r_M, g_alb_sf[pix].w, from_temporal);
}

// 2B. ReSTIR DI Pass 2: Spatial Reuse (4 neighbors) + Visibility Verify + Demodulated Direct Output
extern "C" __global__ void restir_di_spatial_kernel(
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ mats,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_alb_sf,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ res_a_mid,
    const float4* __restrict__ res_b_mid,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ irrad_out,
    float cx, float cy, float cz,
    int W, int H, int use_restir, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        res_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 7919ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    unsigned int mid_full = g_mat_id[pix];
    BvhMat mat = load_bvh_mat(mats, mid_full & 0xFFFFU);

    float4 ca = res_a_mid[pix];
    float4 cb = res_b_mid[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, r_W = ca.w;
    float r_phat = cb.x, r_M = cb.y;
    float w_sum = r_phat * r_W * r_M;
    bool from_neighbor = (cb.w > 0.5f);

    int x = pix % W, y = pix / W;
    const float rad_sp = 10.0f;
    if (use_restir == 1 || use_restir == 3) for (int k = 0; k < 3; ++k) {
        float ang = 6.283185307f * rng_f32(&rng);
        float rr = rad_sp * sqrtf(rng_f32(&rng));
        int qx = x + (int)llroundf(rr * cosf(ang));
        int qy = y + (int)llroundf(rr * sinf(ang));
        if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
        int qpix = qy * W + qx;
        float4 pt_q = g_pos_t[qpix];
        float4 nr_q = g_norm_r[qpix];
        if (pt_q.w < 0.0f) continue;
        if (g_mat_id[qpix] != mid_full) continue;
        if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < 0.90f) continue;
        if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > 0.06f) continue;

        float4 na = res_a_mid[qpix];
        float4 nb = res_b_mid[qpix];
        unsigned int n_code = __float_as_uint(na.x);
        float nW = na.w, nM = fminf(nb.y, 16.0f);
        if (nM <= 0.0f) continue;
        r_M += nM;
        if (nW <= 0.0f || n_code == 0U) continue;
        int lt = (int)(n_code >> 24);
        int tid = (int)(n_code & 0x00FFFFFFU);
        f3 wi; float dist, apdf;
        f3 rad = eval_light_candidate(pos, norm, wo, &mat, lt, tid, na.y, na.z, emissives, num_emit, env, &wi, &dist, &apdf);
        float ph_here = lum3(rad);
        float wn = ph_here * nW * nM;
        w_sum += wn;
        if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
            r_code = n_code; r_u = na.y; r_v = na.z; r_phat = ph_here;
            from_neighbor = true;
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (w_sum / (r_phat * r_M)) : 0.0f;
    f3 direct_rad = mk3(0.0f, 0.0f, 0.0f);

    if (W_fin > 0.0f && r_code != 0U) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 wi; float dist, apdf;
        f3 rad = eval_light_candidate(pos, norm, wo, &mat, lt, tid, r_u, r_v, emissives, num_emit, env, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 3e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 5e-4f);
        bool occ = from_neighbor ? bvh_occluded(orig, wi, tmax, bvh_nodes, tri_isect) : false;
        if (occ) {
            W_fin = 0.0f;
        } else {
            float fog_t = env[7];
            float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            direct_rad = mul3(rad, W_fin * t_med * t_cam);
        }
    }

    res_a_out[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_out[pix] = make_float4(r_phat, fminf(r_M, 20.0f), 0.0f, 0.0f);

    float4 alb4 = g_alb_sf[pix];
    float d0 = fmaxf(alb4.x, 0.05f), d1 = fmaxf(alb4.y, 0.05f), d2 = fmaxf(alb4.z, 0.05f);
    irrad_out[pix] = make_float4(direct_rad.x / d0, direct_rad.y / d1, direct_rad.z / d2, 1.0f);
}

// Direct light NEE helper for secondary hits & pure MC reference
__device__ f3 sample_nee_bvh(
    f3 x, f3 n, f3 wo, const BvhMat* mat, unsigned long long* rng,
    const float* bvh_nodes, const float* tri_isect, const float* emissives, int num_emit, const float* env
) {
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && !has_sun) return mk3(0.0f, 0.0f, 0.0f);
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    int lt = (rng_f32(rng) < p_sun) ? 2 : 1;
    int tid = 0;
    float lu, lv, p_tri;
    if (lt == 1) {
        tid = sample_emissive_cdf(emissives, num_emit, rng_f32(rng), &p_tri);
        sample_tri_bary(rng_f32(rng), rng_f32(rng), &lu, &lv);
    } else {
        lu = rng_f32(rng); lv = rng_f32(rng);
    }
    f3 wi; float dist, apdf;
    f3 rad = eval_light_candidate(x, n, wo, mat, lt, tid, lu, lv, emissives, num_emit, env, &wi, &dist, &apdf);
    if (lum3(rad) <= 1e-8f) return mk3(0.0f, 0.0f, 0.0f);
    f3 orig = add3(x, mul3(n, 3e-4f));
    float tmax = (lt == 2) ? FLT_BIG : (dist - 5e-4f);
    if (bvh_occluded(orig, wi, tmax, bvh_nodes, tri_isect)) return mk3(0.0f, 0.0f, 0.0f);
    float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
    f3 fc; float bpdf;
    eval_bsdf_bvh(mat, n, wo, wi, &fc, &bpdf);
    float w_mis = (p_mix * p_mix) / fmaxf(p_mix * p_mix + bpdf * bpdf, 1e-12f);
    float fog_t = env[7];
    float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
    return mul3(rad, (w_mis * t_med) / fmaxf(p_mix, 1e-7f));
}

// 3. Emit Hash-NRC GI queries (gi_mode=0: ZERO indirect screen rays; gi_mode=1: 1 bounce BRDF ray + cache)
extern "C" __global__ void bvh_gi_query_kernel(
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ tri_shade,
    const float* __restrict__ mats,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_alb_sf,
    const unsigned int* __restrict__ g_mat_id,
    float4* __restrict__ irrad_buf, // add secondary bounce NEE * exp(-t) / demod_k here when gi_mode == 1
    float* __restrict__ q_geom_soa,
    float* __restrict__ q_thru_soa,
    float cx, float cy, float cz,
    int W, int H, int gi_mode, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    q_geom_soa[15 * total + pix] = 0.0f;
    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 alb4 = g_alb_sf[pix];
    f3 d_alb = mk3(fmaxf(alb4.x, 0.05f), fmaxf(alb4.y, 0.05f), fmaxf(alb4.z, 0.05f));
    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    f3 inv_demod = mk3(t_cam / d_alb.x, t_cam / d_alb.y, t_cam / d_alb.z);

    if (gi_mode == 0) {
        // ZERO indirect BVH rays per pixel! Cache evaluates indirect radiance at primary G-buffer vertex
        write_soa_q(q_geom_soa, q_thru_soa, total, pix, pos, wo, norm, mk3(alb4.x, alb4.y, alb4.z), nr.w, inv_demod);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 31337ULL, &rng);
    unsigned int mid_full = g_mat_id[pix];
    BvhMat mat = load_bvh_mat(mats, mid_full & 0xFFFFU);

    f3 wi, bw; float pdf_b;
    if (!sample_bsdf_bvh(&mat, norm, wo, &rng, &wi, &pdf_b, &bw)) return;
    f3 o1 = add3(pos, mul3(norm, 3e-4f));
    BvhHit h1 = bvh_intersect_closest(o1, wi, FLT_BIG, bvh_nodes, tri_isect, tri_shade);
    if (!h1.found) {
        f3 sky = eval_env_sky(wi, env);
        if (dot3(wi, mk3(env[0], env[1], env[2])) >= env[3] && (env[4] + env[5] + env[6]) > 1e-4f) {
            float p_sun = (num_emit > 0) ? 0.35f : 1.0f;
            float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
            float p_mix_s = p_sun / sun_sa;
            float w_mis = (pdf_b * pdf_b) / fmaxf(pdf_b * pdf_b + p_mix_s * p_mix_s, 1e-12f);
            float t_up = fminf(fmaxf(wi.y * 0.5f + 0.5f, 0.0f), 1.0f);
            sky = mk3(
                env[8]  + (env[12] - env[8])  * t_up + env[4] * w_mis,
                env[9]  + (env[13] - env[9])  * t_up + env[5] * w_mis,
                env[10] + (env[14] - env[10]) * t_up + env[6] * w_mis
            );
        }
        f3 add_rad = had3(had3(bw, sky), inv_demod);
        float4 cur = irrad_buf[pix];
        irrad_buf[pix] = make_float4(cur.x + add_rad.x, cur.y + add_rad.y, cur.z + add_rad.z, cur.w);
        return;
    }

    float t_seg = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
    f3 thru = mul3(had3(bw, inv_demod), t_seg);
    BvhMat m1 = load_bvh_mat(mats, h1.mat_id);
    if (lum3(m1.emit) > 1e-5f) {
        bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
        float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
        float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
        float p_mix_l = (1.0f - p_sun) * h1.p_sel * (h1.t * h1.t) / fmaxf(h1.area * cos_l, 1e-8f);
        float w_mis = (pdf_b * pdf_b) / fmaxf(pdf_b * pdf_b + p_mix_l * p_mix_l, 1e-12f);
        f3 add_e = had3(thru, mul3(m1.emit, w_mis));
        float4 cur = irrad_buf[pix];
        irrad_buf[pix] = make_float4(cur.x + add_e.x, cur.y + add_e.y, cur.z + add_e.z, cur.w);
        return;
    }

    f3 wo1 = mul3(wi, -1.0f);
    f3 dl1 = sample_nee_bvh(h1.pos, h1.shade_n, wo1, &m1, &rng, bvh_nodes, tri_isect, emissives, num_emit, env);
    f3 add_d = had3(thru, dl1);
    float4 cur = irrad_buf[pix];
    irrad_buf[pix] = make_float4(cur.x + add_d.x, cur.y + add_d.y, cur.z + add_d.z, cur.w);
    write_soa_q(q_geom_soa, q_thru_soa, total, pix, h1.pos, wo1, h1.shade_n, eff_albedo_bvh(&m1), m1.rough, thru);
}

// 4. Online Self-Consistent 3-Bounce Suffix Training Path Collector
extern "C" __global__ void bvh_collect_train_paths_kernel(
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ tri_shade,
    const float* __restrict__ mats,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,
    float* __restrict__ step_direct_w,
    float* __restrict__ tail_geom,
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        step_geom[(r * MAX_TRAIN_DEPTH + k) * QUERY_STRIDE + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[(r * MAX_TRAIN_DEPTH + k) * 6 + j] = 0.0f;
    }
    tail_geom[r * QUERY_STRIDE + 15] = 0.0f;

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)r + 1ULL, &rng);
    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float fog_t = env[7];

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        BvhHit hit = bvh_intersect_closest(o, d, FLT_BIG, bvh_nodes, tri_isect, tri_shade);
        if (!hit.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky(d, env);
                if (dot3(d, mk3(env[0], env[1], env[2])) >= env[3] && (env[4] + env[5] + env[6]) > 1e-4f) {
                    float p_sun = (num_emit > 0) ? 0.35f : 1.0f;
                    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
                    float p_mix_s = p_sun / sun_sa;
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_mix_s * p_mix_s, 1e-12f);
                    float t_up = fminf(fmaxf(d.y * 0.5f + 0.5f, 0.0f), 1.0f);
                    sky = mk3(
                        env[8]  + (env[12] - env[8])  * t_up + env[4] * w_mis,
                        env[9]  + (env[13] - env[9])  * t_up + env[5] * w_mis,
                        env[10] + (env[14] - env[10]) * t_up + env[6] * w_mis
                    );
                }
                int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[prev_idx * 6 + 0] += step_direct_w[prev_idx * 6 + 3] * sky.x;
                step_direct_w[prev_idx * 6 + 1] += step_direct_w[prev_idx * 6 + 4] * sky.y;
                step_direct_w[prev_idx * 6 + 2] += step_direct_w[prev_idx * 6 + 5] * sky.z;
                step_direct_w[prev_idx * 6 + 3] = 0.0f;
                step_direct_w[prev_idx * 6 + 4] = 0.0f;
                step_direct_w[prev_idx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * hit.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[prev_idx * 6 + 3] *= seg_t;
            step_direct_w[prev_idx * 6 + 4] *= seg_t;
            step_direct_w[prev_idx * 6 + 5] *= seg_t;
        }

        BvhMat mat = load_bvh_mat(mats, hit.mat_id);
        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
                float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
                float cos_l = fmaxf(fabsf(dot3(hit.geom_n, d)), 1e-5f);
                float p_mix_l = (1.0f - p_sun) * hit.p_sel * (hit.t * hit.t) / fmaxf(hit.area * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_mix_l * p_mix_l, 1e-12f);
                step_direct_w[prev_idx * 6 + 0] += step_direct_w[prev_idx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[prev_idx * 6 + 1] += step_direct_w[prev_idx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[prev_idx * 6 + 2] += step_direct_w[prev_idx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[prev_idx * 6 + 3] = 0.0f;
                step_direct_w[prev_idx * 6 + 4] = 0.0f;
                step_direct_w[prev_idx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 dl = sample_nee_bvh(hit.pos, hit.shade_n, wo, &mat, &rng, bvh_nodes, tri_isect, emissives, num_emit, env);
        if (rec_k > 0) {
            int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[prev_idx * 6 + 0] += step_direct_w[prev_idx * 6 + 3] * dl.x;
            step_direct_w[prev_idx * 6 + 1] += step_direct_w[prev_idx * 6 + 4] * dl.y;
            step_direct_w[prev_idx * 6 + 2] += step_direct_w[prev_idx * 6 + 5] * dl.z;
        }

        f3 next_d, step_w; float next_pdf;
        bool cont = sample_bsdf_bvh(&mat, hit.shade_n, wo, &rng, &next_d, &next_pdf, &step_w);
        f3 eff_a = eff_albedo_bvh(&mat);
        if (bounce >= start_off) {
            if (rec_k < MAX_TRAIN_DEPTH) {
                int idx = r * MAX_TRAIN_DEPTH + rec_k;
                float* g = step_geom + idx * QUERY_STRIDE;
                g[0] = hit.pos.x; g[1] = hit.pos.y; g[2] = hit.pos.z;
                g[3] = wo.x; g[4] = wo.y; g[5] = wo.z;
                g[6] = hit.shade_n.x; g[7] = hit.shade_n.y; g[8] = hit.shade_n.z;
                g[9] = eff_a.x; g[10] = eff_a.y; g[11] = eff_a.z;
                g[12] = mat.rough; g[13] = 0.0f;
                g[14] = fabsf(dot3(hit.shade_n, wo)); g[15] = 1.0f;
                step_direct_w[idx * 6 + 0] = 0.0f;
                step_direct_w[idx * 6 + 1] = 0.0f;
                step_direct_w[idx * 6 + 2] = 0.0f;
                step_direct_w[idx * 6 + 3] = cont ? step_w.x : 0.0f;
                step_direct_w[idx * 6 + 4] = cont ? step_w.y : 0.0f;
                step_direct_w[idx * 6 + 5] = cont ? step_w.z : 0.0f;
                rec_k += 1;
            } else {
                float* g = tail_geom + r * QUERY_STRIDE;
                g[0] = hit.pos.x; g[1] = hit.pos.y; g[2] = hit.pos.z;
                g[3] = wo.x; g[4] = wo.y; g[5] = wo.z;
                g[6] = hit.shade_n.x; g[7] = hit.shade_n.y; g[8] = hit.shade_n.z;
                g[9] = eff_a.x; g[10] = eff_a.y; g[11] = eff_a.z;
                g[12] = mat.rough; g[13] = 0.0f;
                g[14] = fabsf(dot3(hit.shade_n, wo)); g[15] = 1.0f;
                break;
            }
        }
        if (!cont) break;
        o = add3(hit.pos, mul3(hit.shade_n, 3e-4f));
        d = next_d; prev_pdf = next_pdf;
        (void)prev_pdf;
    }
}

// 5. Pure Unbiased Multi-Bounce BVH Reference Path Tracer (for ground truth & equal-wall-clock baseline)
extern "C" __global__ void bvh_pure_mc_kernel(
    const float* __restrict__ bvh_nodes,
    const float* __restrict__ tri_isect,
    const float* __restrict__ tri_shade,
    const float* __restrict__ mats,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ hdr_out,
    int W, int H, int spp, int max_bounces, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 1ULL, &rng);
    f3 acc = mk3(0.0f, 0.0f, 0.0f);
    float fog_t = env[7];

    for (int s = 0; s < spp; ++s) {
        float u = (((float)x + rng_f32(&rng)) / (float)W) * 2.0f - 1.0f;
        float v = 1.0f - (((float)y + rng_f32(&rng)) / (float)H) * 2.0f;
        f3 o = mk3(cx, cy, cz);
        f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));
        f3 thru = mk3(1.0f, 1.0f, 1.0f);
        float prev_pdf = 0.0f;

        for (int b = 0; b < max_bounces; ++b) {
            BvhHit hit = bvh_intersect_closest(o, d, FLT_BIG, bvh_nodes, tri_isect, tri_shade);
            if (!hit.found) {
                f3 sky = eval_env_sky(d, env);
                if (b > 0 && dot3(d, mk3(env[0], env[1], env[2])) >= env[3] && (env[4] + env[5] + env[6]) > 1e-4f) {
                    float p_sun = (num_emit > 0) ? 0.35f : 1.0f;
                    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
                    float p_mix_s = p_sun / sun_sa;
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_mix_s * p_mix_s, 1e-12f);
                    float t_up = fminf(fmaxf(d.y * 0.5f + 0.5f, 0.0f), 1.0f);
                    f3 sky_bg = mk3(
                        env[8] + (env[12] - env[8]) * t_up + env[4] * w_mis,
                        env[9] + (env[13] - env[9]) * t_up + env[5] * w_mis,
                        env[10] + (env[14] - env[10]) * t_up + env[6] * w_mis
                    );
                    acc = add3(acc, had3(thru, sky_bg));
                } else {
                    acc = add3(acc, had3(thru, sky));
                }
                break;
            }
            if (fog_t > 1e-6f) thru = mul3(thru, expf(-fog_t * hit.t));
            BvhMat mat = load_bvh_mat(mats, hit.mat_id);
            if (lum3(mat.emit) > 1e-5f) {
                if (b == 0) {
                    acc = add3(acc, had3(thru, mat.emit));
                } else {
                    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
                    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
                    float cos_l = fmaxf(fabsf(dot3(hit.geom_n, d)), 1e-5f);
                    float p_mix_l = (1.0f - p_sun) * hit.p_sel * (hit.t * hit.t) / fmaxf(hit.area * cos_l, 1e-8f);
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_mix_l * p_mix_l, 1e-12f);
                    acc = add3(acc, had3(thru, mul3(mat.emit, w_mis)));
                }
                break;
            }
            f3 wo = mul3(d, -1.0f);
            f3 dl = sample_nee_bvh(hit.pos, hit.shade_n, wo, &mat, &rng, bvh_nodes, tri_isect, emissives, num_emit, env);
            acc = add3(acc, had3(thru, dl));
            f3 wi, bw; float pdf_b;
            if (!sample_bsdf_bvh(&mat, hit.shade_n, wo, &rng, &wi, &pdf_b, &bw)) break;
            thru = had3(thru, bw);
            o = add3(hit.pos, mul3(hit.shade_n, 3e-4f));
            d = wi;
            prev_pdf = pdf_b;
            if (b >= 3) {
                float ps = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.05f), 0.96f);
                if (rng_f32(&rng) > ps) break;
                thru = mul3(thru, 1.0f / ps);
            }
        }
    }
    float inv_s = 1.0f / (float)max(spp, 1);
    hdr_out[pix * 3 + 0] = acc.x * inv_s;
    hdr_out[pix * 3 + 1] = acc.y * inv_s;
    hdr_out[pix * 3 + 2] = acc.z * inv_s;
}
