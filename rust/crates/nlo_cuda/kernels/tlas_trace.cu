// AAA Two-Level TLAS/BLAS Ray Tracer, Bilinear PBR Texture + Normal-Map Atlas,
// Dynamic Object Motion Vectors, O(1) Walker Alias Table ReSTIR DI (Split Diff/Spec),
// Split-Lobe Half-Res Checkerboard Glossy GI, and Unbiased Multi-Bounce Pure MC Reference.

#define FLT_BIG 1e20f
#define MAX_TRAIN_DEPTH 3
#define NO_TEX_ID 0xFFFFFFFFU
#define NO_MAT_OVR 0xFFFFFFFFU
#define TEX_SIZE 256

struct f3 { float x, y, z; };

__inline__ __device__ f3 mk3(float x, float y, float z) { f3 r = {x, y, z}; return r; }
__inline__ __device__ f3 add3(f3 a, f3 b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
__inline__ __device__ f3 sub3(f3 a, f3 b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
__inline__ __device__ f3 mul3(f3 a, float s) { return mk3(a.x * s, a.y * s, a.z * s); }
__inline__ __device__ f3 had3(f3 a, f3 b) { return mk3(a.x * b.x, a.y * b.y, a.z * b.z); }
__inline__ __device__ float dot3(f3 a, f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__inline__ __device__ f3 cross3(f3 a, f3 b) {
    return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__inline__ __device__ float len3(f3 a) { return sqrtf(fmaxf(dot3(a, a), 1e-16f)); }
__inline__ __device__ f3 norm3(f3 a) {
    float l = sqrtf(dot3(a, a));
    return (l > 1e-10f) ? mul3(a, 1.0f / l) : mk3(0.0f, 1.0f, 0.0f);
}
__inline__ __device__ float lum3(f3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

__inline__ __device__ f3 affine_pt(const float* m, f3 p) {
    return mk3(
        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]
    );
}
__inline__ __device__ f3 affine_vec(const float* m, f3 v) {
    return mk3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[4] * v.x + m[5] * v.y + m[6] * v.z,
        m[8] * v.x + m[9] * v.y + m[10] * v.z
    );
}
__inline__ __device__ f3 affine_norm_inv(const float* inv, f3 n) {
    return norm3(mk3(
        inv[0] * n.x + inv[4] * n.y + inv[8] * n.z,
        inv[1] * n.x + inv[5] * n.y + inv[9] * n.z,
        inv[2] * n.x + inv[6] * n.y + inv[10] * n.z
    ));
}

// PCG32 deterministic RNG
__inline__ __device__ unsigned int pcg_next(unsigned long long* state) {
    unsigned long long old = *state;
    *state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    unsigned int xsh = (unsigned int)(((old >> 18u) ^ old) >> 27u);
    unsigned int rot = (unsigned int)(old >> 59u);
    return (xsh >> rot) | (xsh << ((-rot) & 31u));
}
__inline__ __device__ void pcg_init(unsigned long long seed, unsigned long long seq, unsigned long long* st) {
    *st = 0ULL;
    pcg_next(st);
    *st += seed ^ (seq * 0x9E3779B97F4A7C15ULL);
    pcg_next(st);
}
__inline__ __device__ float rng_f32(unsigned long long* st) {
    return (float)(pcg_next(st) >> 8) * (1.0f / 16777216.0f);
}

__inline__ __device__ void onb_f(f3 n, f3* t, f3* b) {
    float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    *t = mk3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    *b = mk3(bb, s + n.y * n.y * a, -n.y);
}

// ---- PBR Texture Atlas Bilinear Sampling ----

__inline__ __device__ float4 unpack_rgba8(unsigned int p) {
    const float inv255 = 1.0f / 255.0f;
    return make_float4(
        (float)(p & 0xFFU) * inv255,
        (float)((p >> 8) & 0xFFU) * inv255,
        (float)((p >> 16) & 0xFFU) * inv255,
        (float)((p >> 24) & 0xFFU) * inv255
    );
}

__device__ void sample_pbr_atlas(
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    unsigned int tex_id, float u, float v,
    f3* alb_out, float* rough_out, f3* n_ts_out, float* metal_out
) {
    int tid = min((int)tex_id, max(num_textures - 1, 0));
    int base = tid * (TEX_SIZE * TEX_SIZE);
    float uu = u - floorf(u);
    float vv = v - floorf(v);
    float fu = uu * (float)TEX_SIZE - 0.5f;
    float fv = vv * (float)TEX_SIZE - 0.5f;
    int ix0 = (int)floorf(fu);
    int iy0 = (int)floorf(fv);
    float tx = fu - (float)ix0;
    float ty = fv - (float)iy0;
    int x0 = ix0 & (TEX_SIZE - 1);
    int y0 = iy0 & (TEX_SIZE - 1);
    int x1 = (x0 + 1) & (TEX_SIZE - 1);
    int y1 = (y0 + 1) & (TEX_SIZE - 1);

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    float4 a00 = unpack_rgba8(__ldg(&atlas_ar[base + y0 * TEX_SIZE + x0]));
    float4 a10 = unpack_rgba8(__ldg(&atlas_ar[base + y0 * TEX_SIZE + x1]));
    float4 a01 = unpack_rgba8(__ldg(&atlas_ar[base + y1 * TEX_SIZE + x0]));
    float4 a11 = unpack_rgba8(__ldg(&atlas_ar[base + y1 * TEX_SIZE + x1]));

    *alb_out = mk3(
        a00.x * w00 + a10.x * w10 + a01.x * w01 + a11.x * w11,
        a00.y * w00 + a10.y * w10 + a01.y * w01 + a11.y * w11,
        a00.z * w00 + a10.z * w10 + a01.z * w01 + a11.z * w11
    );
    float r_enc = a00.w * w00 + a10.w * w10 + a01.w * w01 + a11.w * w11;
    *rough_out = 0.02f + 0.98f * r_enc;

    float4 n00 = unpack_rgba8(__ldg(&atlas_nm[base + y0 * TEX_SIZE + x0]));
    float4 n10 = unpack_rgba8(__ldg(&atlas_nm[base + y0 * TEX_SIZE + x1]));
    float4 n01 = unpack_rgba8(__ldg(&atlas_nm[base + y1 * TEX_SIZE + x0]));
    float4 n11 = unpack_rgba8(__ldg(&atlas_nm[base + y1 * TEX_SIZE + x1]));

    float nx = (n00.x * w00 + n10.x * w10 + n01.x * w01 + n11.x * w11) * 2.0f - 1.0f;
    float ny = (n00.y * w00 + n10.y * w10 + n01.y * w01 + n11.y * w11) * 2.0f - 1.0f;
    float nz = fmaxf(n00.z * w00 + n10.z * w10 + n01.z * w01 + n11.z * w11, 0.05f);
    *n_ts_out = norm3(mk3(nx, ny, nz));
    *metal_out = n00.w * w00 + n10.w * w10 + n01.w * w01 + n11.w * w11;
}

// ---- Material & Environment ----

struct PbrMat {
    f3 alb;
    f3 spec_alb;
    f3 emit;
    float rough;
    float spec_frac;
    float metallic;
    unsigned int tex_id;
    float uv_scale;
    float normal_strength;
};

__inline__ __device__ PbrMat load_raw_mat(const float* __restrict__ mats, unsigned int mat_id) {
    const float4* mp = (const float4*)(mats + mat_id * 16);
    float4 m0 = __ldg(&mp[0]);
    float4 m1 = __ldg(&mp[1]);
    float4 m2 = __ldg(&mp[2]);
    float4 m3 = __ldg(&mp[3]);
    PbrMat m;
    m.alb = mk3(m0.x, m0.y, m0.z);
    m.rough = fminf(fmaxf(m0.w, 0.02f), 1.0f);
    m.emit = mk3(m1.x, m1.y, m1.z);
    m.metallic = fminf(fmaxf(m1.w, 0.0f), 1.0f);
    m.spec_alb = mk3(m2.x, m2.y, m2.z);
    m.spec_frac = fminf(fmaxf(m2.w, 0.0f), 0.96f);
    m.tex_id = __float_as_uint(m3.x);
    m.uv_scale = m3.y;
    m.normal_strength = m3.z;
    return m;
}

__device__ void resolve_textured_pbr(
    PbrMat* mat, f3* shade_n, f3 geom_n, f3 tang_w, float tang_sign, float u, float v, f3 ray_d,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures
) {
    if (mat->tex_id == NO_TEX_ID || num_textures <= 0) return;
    f3 t_alb, n_ts;
    float t_rough, t_metal;
    sample_pbr_atlas(
        atlas_ar, atlas_nm, num_textures, mat->tex_id,
        u * mat->uv_scale, v * mat->uv_scale,
        &t_alb, &t_rough, &n_ts, &t_metal
    );
    f3 base_col = had3(mat->alb, t_alb);
    float metal = fminf(fmaxf(fmaxf(mat->metallic, t_metal), 0.0f), 1.0f);
    float rough = fminf(fmaxf(t_rough * mat->rough, 0.03f), 0.98f);
    // Physically-based dielectric/metal F0 & diffuse/specular split
    f3 f0 = mk3(
        0.04f * (1.0f - metal) + base_col.x * metal,
        0.04f * (1.0f - metal) + base_col.y * metal,
        0.04f * (1.0f - metal) + base_col.z * metal
    );
    // For wet/glossy dielectric tiles (low roughness), boost specular Fresnel share smoothly
    float sf_auto = fmaxf(mat->spec_frac, metal * 0.92f + (1.0f - metal) * (0.04f + 0.50f * fmaxf(0.0f, 0.35f - rough) / 0.35f));
    sf_auto = fminf(fmaxf(sf_auto, 0.04f), 0.96f);
    mat->alb = mk3(
        base_col.x * (1.0f - 0.85f * metal),
        base_col.y * (1.0f - 0.85f * metal),
        base_col.z * (1.0f - 0.85f * metal)
    );
    mat->spec_alb = mk3(
        fmaxf(f0.x, (1.0f - metal) * 0.85f + metal * base_col.x),
        fmaxf(f0.y, (1.0f - metal) * 0.85f + metal * base_col.y),
        fmaxf(f0.z, (1.0f - metal) * 0.85f + metal * base_col.z)
    );
    mat->rough = rough;
    mat->metallic = metal;
    mat->spec_frac = sf_auto;

    if (mat->normal_strength > 1e-4f) {
        f3 n = *shade_n;
        f3 t = norm3(sub3(tang_w, mul3(n, dot3(n, tang_w))));
        f3 b = mul3(cross3(n, t), tang_sign);
        float str = mat->normal_strength;
        f3 np = norm3(add3(add3(mul3(t, n_ts.x * str), mul3(b, n_ts.y * str)), mul3(n, fmaxf(n_ts.z, 0.2f))));
        // Guard against grazing black silhouettes by keeping perturbed normal in front hemisphere
        if (dot3(np, geom_n) > 0.08f && dot3(np, ray_d) < -0.02f) {
            *shade_n = np;
        }
    }
}

__inline__ __device__ f3 eval_env_sky_base(f3 d, const float* __restrict__ env) {
    float t = fminf(fmaxf(d.y * 0.5f + 0.5f, 0.0f), 1.0f);
    t = powf(t, 0.65f);
    f3 hor = mk3(env[8], env[9], env[10]);
    f3 zen = mk3(env[11], env[12], env[13]);
    return mk3(
        hor.x + (zen.x - hor.x) * t,
        hor.y + (zen.y - hor.y) * t,
        hor.z + (zen.z - hor.z) * t
    );
}

__inline__ __device__ f3 eval_env_sky_full(f3 d, const float* __restrict__ env) {
    f3 col = eval_env_sky_base(d, env);
    f3 sdir = mk3(env[0], env[1], env[2]);
    if (dot3(d, sdir) >= env[3]) {
        col = add3(col, mk3(env[4], env[5], env[6]));
    }
    return col;
}

// ---- Two-Level TLAS/BLAS Ray Intersection ----

__inline__ __device__ bool aabb_hit_f(f3 o, f3 inv_d, float3 bmin, float3 bmax, float tmax, float* t_near_out) {
    if (bmin.x > bmax.x) return false;
    float t0 = 0.0f, t1 = tmax;
    float x0 = (bmin.x - o.x) * inv_d.x, x1 = (bmax.x - o.x) * inv_d.x;
    t0 = fmaxf(t0, fminf(x0, x1)); t1 = fminf(t1, fmaxf(x0, x1));
    float y0 = (bmin.y - o.y) * inv_d.y, y1 = (bmax.y - o.y) * inv_d.y;
    t0 = fmaxf(t0, fminf(y0, y1)); t1 = fminf(t1, fmaxf(y0, y1));
    float z0 = (bmin.z - o.z) * inv_d.z, z1 = (bmax.z - o.z) * inv_d.z;
    t0 = fmaxf(t0, fminf(z0, z1)); t1 = fminf(t1, fmaxf(z0, z1));
    *t_near_out = t0;
    return (t1 >= t0 && t1 >= 0.0f);
}

__inline__ __device__ bool tri_hit_mt(
    f3 o, f3 d, f3 v0, f3 e1, f3 e2, float tmax, float* t_out, float* u_out, float* v_out
) {
    f3 p = cross3(d, e2);
    float det = dot3(e1, p);
    if (fabsf(det) < 1e-10f) return false;
    float inv_det = 1.0f / det;
    f3 tvec = sub3(o, v0);
    float u = dot3(tvec, p) * inv_det;
    if (u < 0.0f || u > 1.0f) return false;
    f3 q = cross3(tvec, e1);
    float v = dot3(d, q) * inv_det;
    if (v < 0.0f || u + v > 1.0f) return false;
    float t = dot3(e2, q) * inv_det;
    if (t > 1e-5f && t < tmax) {
        *t_out = t; *u_out = u; *v_out = v;
        return true;
    }
    return false;
}

struct TlasHit {
    bool found;
    float t, u, v;
    unsigned int inst_slot;
    unsigned int inst_id;
    unsigned int tri_idx;
    unsigned int mat_id;
    f3 pos;
    f3 prev_pos;
    f3 geom_n;
    f3 shade_n;
    f3 tang_w;
    float tang_sign;
    float uv_u, uv_v;
    float area;
};

__device__ TlasHit tlas_intersect_closest(
    f3 ro, f3 rd, float tmax,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade
) {
    TlasHit best;
    best.found = false;
    best.t = tmax;
    best.u = 0.0f; best.v = 0.0f;
    best.inst_slot = 0U; best.inst_id = 0U; best.tri_idx = 0U; best.mat_id = 0U;

    f3 inv_d = mk3(
        fabsf(rd.x) > 1e-8f ? 1.0f / rd.x : (rd.x >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.y) > 1e-8f ? 1.0f / rd.y : (rd.y >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.z) > 1e-8f ? 1.0f / rd.z : (rd.z >= 0.0f ? 1e8f : -1e8f)
    );

    unsigned int t_stk_ref[32];
    unsigned int t_stk_cnt[32];
    int t_sp = 0;
    t_stk_ref[t_sp] = 0U; t_stk_cnt[t_sp] = 0U; t_sp++;
    f3 best_local_p = mk3(0.0f, 0.0f, 0.0f);

    while (t_sp > 0) {
        t_sp--;
        unsigned int ref_id = t_stk_ref[t_sp];
        unsigned int cnt = t_stk_cnt[t_sp];
        if (cnt > 0U) {
            for (unsigned int k = 0U; k < cnt; ++k) {
                unsigned int islot = ref_id + k;
                const float* inst = tlas_instances + islot * 40;
                f3 lo = affine_pt(inst, ro);
                f3 ld = affine_vec(inst, rd);
                f3 linv = mk3(
                    fabsf(ld.x) > 1e-8f ? 1.0f / ld.x : (ld.x >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.y) > 1e-8f ? 1.0f / ld.y : (ld.y >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.z) > 1e-8f ? 1.0f / ld.z : (ld.z >= 0.0f ? 1e8f : -1e8f)
                );
                unsigned int blas_root = __float_as_uint(inst[36]);
                unsigned int mat_ovr = __float_as_uint(inst[38]);
                unsigned int iid = __float_as_uint(inst[39]);

                unsigned int b_stk_ref[32];
                unsigned int b_stk_cnt[32];
                int b_sp = 0;
                b_stk_ref[b_sp] = blas_root; b_stk_cnt[b_sp] = 0U; b_sp++;
                while (b_sp > 0) {
                    b_sp--;
                    unsigned int bref = b_stk_ref[b_sp];
                    unsigned int bcnt = b_stk_cnt[b_sp];
                    if (bcnt > 0U) {
                        for (unsigned int tk = 0U; tk < bcnt; ++tk) {
                            unsigned int ti = bref + tk;
                            const float4* tp = (const float4*)(blas_tri_isect + ti * 12);
                            float4 a = __ldg(&tp[0]), b = __ldg(&tp[1]), c = __ldg(&tp[2]);
                            float ht, hu, hv;
                            if (tri_hit_mt(lo, ld, mk3(a.x, a.y, a.z), mk3(b.x, b.y, b.z), mk3(c.x, c.y, c.z), best.t, &ht, &hu, &hv)) {
                                best.found = true;
                                best.t = ht; best.u = hu; best.v = hv;
                                best.inst_slot = islot;
                                best.inst_id = iid;
                                best.tri_idx = ti;
                                best.mat_id = (mat_ovr != NO_MAT_OVR) ? mat_ovr : __float_as_uint(a.w);
                                best_local_p = add3(lo, mul3(ld, ht));
                            }
                        }
                        continue;
                    }
                    const float4* bnp = (const float4*)(blas_nodes + bref * 16);
                    float4 n0 = __ldg(&bnp[0]), n1 = __ldg(&bnp[1]), n2 = __ldg(&bnp[2]), n3 = __ldg(&bnp[3]);
                    float btl, btr;
                    bool bhl = aabb_hit_f(lo, linv, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), best.t, &btl);
                    bool bhr = aabb_hit_f(lo, linv, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), best.t, &btr);
                    unsigned int blr = __float_as_uint(n0.w), blc = __float_as_uint(n1.w);
                    unsigned int brr = __float_as_uint(n2.w), brc = __float_as_uint(n3.w);
                    if (blr == 0xFFFFFFFFU) bhl = false;
                    if (brr == 0xFFFFFFFFU) bhr = false;
                    if (bhl && bhr) {
                        if (btl <= btr) {
                            if (b_sp < 30) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                        } else {
                            if (b_sp < 30) { b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; }
                        }
                    } else if (bhl) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                    } else if (bhr) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; }
                    }
                }
            }
            continue;
        }

        const float4* tnp = (const float4*)(tlas_nodes + ref_id * 16);
        float4 n0 = __ldg(&tnp[0]), n1 = __ldg(&tnp[1]), n2 = __ldg(&tnp[2]), n3 = __ldg(&tnp[3]);
        float tl, tr;
        bool hl = aabb_hit_f(ro, inv_d, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), best.t, &tl);
        bool hr = aabb_hit_f(ro, inv_d, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), best.t, &tr);
        unsigned int lr = __float_as_uint(n0.w), lc = __float_as_uint(n1.w);
        unsigned int rr = __float_as_uint(n2.w), rc = __float_as_uint(n3.w);
        if (lr == 0xFFFFFFFFU) hl = false;
        if (rr == 0xFFFFFFFFU) hr = false;
        if (hl && hr) {
            if (tl <= tr) {
                if (t_sp < 30) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
            } else {
                if (t_sp < 30) { t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; }
            }
        } else if (hl) {
            if (t_sp < 31) { t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
        } else if (hr) {
            if (t_sp < 31) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; }
        }
    }

    if (best.found) {
        best.pos = add3(ro, mul3(rd, best.t));
        const float* inst = tlas_instances + best.inst_slot * 40;
        const float* w2o = inst + 0;
        const float* o2w = inst + 12;
        const float* prev_o2w = inst + 24;
        best.prev_pos = affine_pt(prev_o2w, best_local_p);

        const float4* ip = (const float4*)(blas_tri_isect + best.tri_idx * 12);
        f3 e1_l = mk3(ip[1].x, ip[1].y, ip[1].z);
        f3 e2_l = mk3(ip[2].x, ip[2].y, ip[2].z);
        f3 gn = affine_norm_inv(w2o, cross3(e1_l, e2_l));
        if (dot3(gn, rd) > 0.0f) gn = mul3(gn, -1.0f);
        best.geom_n = gn;

        const float4* sp = (const float4*)(blas_tri_shade + best.tri_idx * 20);
        float4 s0 = __ldg(&sp[0]), s1 = __ldg(&sp[1]), s2 = __ldg(&sp[2]), s3 = __ldg(&sp[3]), s4 = __ldg(&sp[4]);
        float w0 = 1.0f - best.u - best.v;
        f3 sn_l = add3(mul3(mk3(s0.x, s0.y, s0.z), w0), add3(mul3(mk3(s1.x, s1.y, s1.z), best.u), mul3(mk3(s2.x, s2.y, s2.z), best.v)));
        f3 sn = affine_norm_inv(w2o, sn_l);
        if (dot3(sn, rd) > 0.0f) sn = mul3(sn, -1.0f);
        best.shade_n = sn;

        best.uv_u = s0.w * w0 + s2.w * best.u + s4.x * best.v;
        best.uv_v = s1.w * w0 + s3.w * best.u + s4.y * best.v;
        best.tang_w = norm3(affine_vec(o2w, mk3(s3.x, s3.y, s3.z)));
        best.tang_sign = s4.z;
        best.area = s4.w;
    }
    return best;
}

__device__ bool tlas_occluded(
    f3 ro, f3 rd, float tmax,
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect
) {
    f3 inv_d = mk3(
        fabsf(rd.x) > 1e-8f ? 1.0f / rd.x : (rd.x >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.y) > 1e-8f ? 1.0f / rd.y : (rd.y >= 0.0f ? 1e8f : -1e8f),
        fabsf(rd.z) > 1e-8f ? 1.0f / rd.z : (rd.z >= 0.0f ? 1e8f : -1e8f)
    );
    unsigned int t_stk_ref[32];
    unsigned int t_stk_cnt[32];
    int t_sp = 0;
    t_stk_ref[t_sp] = 0U; t_stk_cnt[t_sp] = 0U; t_sp++;

    while (t_sp > 0) {
        t_sp--;
        unsigned int ref_id = t_stk_ref[t_sp];
        unsigned int cnt = t_stk_cnt[t_sp];
        if (cnt > 0U) {
            for (unsigned int k = 0U; k < cnt; ++k) {
                const float* inst = tlas_instances + (ref_id + k) * 40;
                f3 lo = affine_pt(inst, ro);
                f3 ld = affine_vec(inst, rd);
                f3 linv = mk3(
                    fabsf(ld.x) > 1e-8f ? 1.0f / ld.x : (ld.x >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.y) > 1e-8f ? 1.0f / ld.y : (ld.y >= 0.0f ? 1e8f : -1e8f),
                    fabsf(ld.z) > 1e-8f ? 1.0f / ld.z : (ld.z >= 0.0f ? 1e8f : -1e8f)
                );
                unsigned int blas_root = __float_as_uint(inst[36]);
                unsigned int b_stk_ref[32];
                unsigned int b_stk_cnt[32];
                int b_sp = 0;
                b_stk_ref[b_sp] = blas_root; b_stk_cnt[b_sp] = 0U; b_sp++;
                while (b_sp > 0) {
                    b_sp--;
                    unsigned int bref = b_stk_ref[b_sp];
                    unsigned int bcnt = b_stk_cnt[b_sp];
                    if (bcnt > 0U) {
                        for (unsigned int tk = 0U; tk < bcnt; ++tk) {
                            const float4* tp = (const float4*)(blas_tri_isect + (bref + tk) * 12);
                            float4 a = __ldg(&tp[0]), b = __ldg(&tp[1]), c = __ldg(&tp[2]);
                            float ht, hu, hv;
                            if (tri_hit_mt(lo, ld, mk3(a.x, a.y, a.z), mk3(b.x, b.y, b.z), mk3(c.x, c.y, c.z), tmax, &ht, &hu, &hv)) {
                                return true;
                            }
                        }
                        continue;
                    }
                    const float4* bnp = (const float4*)(blas_nodes + bref * 16);
                    float4 n0 = __ldg(&bnp[0]), n1 = __ldg(&bnp[1]), n2 = __ldg(&bnp[2]), n3 = __ldg(&bnp[3]);
                    float btl, btr;
                    bool bhl = aabb_hit_f(lo, linv, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), tmax, &btl);
                    bool bhr = aabb_hit_f(lo, linv, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), tmax, &btr);
                    unsigned int blr = __float_as_uint(n0.w), blc = __float_as_uint(n1.w);
                    unsigned int brr = __float_as_uint(n2.w), brc = __float_as_uint(n3.w);
                    if (blr == 0xFFFFFFFFU) bhl = false;
                    if (brr == 0xFFFFFFFFU) bhr = false;
                    if (bhl && bhr) {
                        if (b_sp < 30) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                    } else if (bhl) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = blr; b_stk_cnt[b_sp] = blc; b_sp++; }
                    } else if (bhr) {
                        if (b_sp < 31) { b_stk_ref[b_sp] = brr; b_stk_cnt[b_sp] = brc; b_sp++; }
                    }
                }
            }
            continue;
        }
        const float4* tnp = (const float4*)(tlas_nodes + ref_id * 16);
        float4 n0 = __ldg(&tnp[0]), n1 = __ldg(&tnp[1]), n2 = __ldg(&tnp[2]), n3 = __ldg(&tnp[3]);
        float tl, tr;
        bool hl = aabb_hit_f(ro, inv_d, make_float3(n0.x, n0.y, n0.z), make_float3(n1.x, n1.y, n1.z), tmax, &tl);
        bool hr = aabb_hit_f(ro, inv_d, make_float3(n2.x, n2.y, n2.z), make_float3(n3.x, n3.y, n3.z), tmax, &tr);
        unsigned int lr = __float_as_uint(n0.w), lc = __float_as_uint(n1.w);
        unsigned int rr = __float_as_uint(n2.w), rc = __float_as_uint(n3.w);
        if (lr == 0xFFFFFFFFU) hl = false;
        if (rr == 0xFFFFFFFFU) hr = false;
        if (hl && hr) {
            if (t_sp < 30) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
        } else if (hl) {
            if (t_sp < 31) { t_stk_ref[t_sp] = lr; t_stk_cnt[t_sp] = lc; t_sp++; }
        } else if (hr) {
            if (t_sp < 31) { t_stk_ref[t_sp] = rr; t_stk_cnt[t_sp] = rc; t_sp++; }
        }
    }
    return false;
}

// ---- Split Diffuse + GGX Specular BSDF ----

__inline__ __device__ float ggx_d_f(float ndoth, float alpha2) {
    float d = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    return alpha2 / fmaxf(3.14159265f * d * d, 1e-8f);
}
__inline__ __device__ float ggx_g1_f(float ndotv, float alpha2) {
    float s = sqrtf(fmaxf(alpha2 + (1.0f - alpha2) * ndotv * ndotv, 1e-8f));
    return (2.0f * ndotv) / fmaxf(ndotv + s, 1e-6f);
}

__device__ void eval_bsdf_split(
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, f3 wi,
    f3* fc_diff_out, f3* fc_spec_out, float* pdf_out
) {
    float ndotwi = fmaxf(dot3(n, wi), 0.0f);
    float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
    if (ndotwi <= 0.0f) {
        *fc_diff_out = mk3(0.0f, 0.0f, 0.0f);
        *fc_spec_out = mk3(0.0f, 0.0f, 0.0f);
        *pdf_out = 0.0f;
        return;
    }
    float w_d = 1.0f - spec_frac;
    float w_s = spec_frac;
    float pdf_diff = ndotwi * 0.318309886f;
    *fc_diff_out = mul3(alb, w_d * pdf_diff);
    float pdf = w_d * pdf_diff;
    f3 fcs = mk3(0.0f, 0.0f, 0.0f);
    if (w_s > 1e-5f) {
        f3 h = norm3(add3(wo, wi));
        float ndoth = fmaxf(dot3(n, h), 0.0f);
        float wodoth = fmaxf(dot3(wo, h), 1e-4f);
        float widoth = fmaxf(dot3(wi, h), 0.0f);
        float alpha = fminf(fmaxf(rough * rough, 0.012f), 1.0f);
        float alpha2 = alpha * alpha;
        float dv = ggx_d_f(ndoth, alpha2);
        float gv = ggx_g1_f(ndotwo, alpha2) * ggx_g1_f(ndotwi, alpha2);
        float om = 1.0f - widoth;
        float f_sch = om * om * om * om * om;
        float sc = (w_s * dv * gv) / fmaxf(4.0f * ndotwo, 1e-5f);
        fcs.x = sc * (spec_alb.x + (1.0f - spec_alb.x) * f_sch);
        fcs.y = sc * (spec_alb.y + (1.0f - spec_alb.y) * f_sch);
        fcs.z = sc * (spec_alb.z + (1.0f - spec_alb.z) * f_sch);
        float pdf_spec = (dv * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
        pdf += w_s * pdf_spec;
    }
    *fc_spec_out = fcs;
    *pdf_out = pdf;
}

__device__ bool sample_bsdf_full(
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_out, f3* weight_out
) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float u0 = rng_f32(rng), u1 = rng_f32(rng), u2 = rng_f32(rng);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    f3 wi;
    if (u0 < spec_frac) {
        float alpha = fminf(fmaxf(rough * rough, 0.012f), 1.0f);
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
    f3 fcd, fcs; float pdf;
    eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &pdf);
    if (pdf <= 1e-7f) return false;
    *wi_out = wi; *pdf_out = pdf; *weight_out = mul3(add3(fcd, fcs), 1.0f / pdf);
    return true;
}

// Pure GGX Specular Lobe sampler (used in gi_mode = 2 SplitLobe!)
__device__ bool sample_ggx_spec_only(
    f3 spec_alb, float rough, float spec_frac,
    f3 n, f3 wo, unsigned long long* rng,
    f3* wi_out, float* pdf_spec_out, f3* spec_weight_out
) {
    f3 tx, bx;
    onb_f(n, &tx, &bx);
    float u1 = rng_f32(rng), u2 = rng_f32(rng);
    float sp, cp;
    sincosf(6.283185307f * u2, &sp, &cp);
    float alpha = fminf(fmaxf(rough * rough, 0.012f), 1.0f);
    float alpha2 = alpha * alpha;
    float cos2 = (1.0f - u1) / fmaxf(1.0f + (alpha2 - 1.0f) * u1, 1e-6f);
    float cos_t = sqrtf(fmaxf(cos2, 0.0f));
    float sin_t = sqrtf(fmaxf(1.0f - cos2, 0.0f));
    f3 h = norm3(add3(add3(mul3(tx, sin_t * cp), mul3(bx, sin_t * sp)), mul3(n, cos_t)));
    f3 wi = sub3(mul3(h, 2.0f * dot3(wo, h)), wo);
    float ndotwi = dot3(n, wi);
    if (ndotwi <= 1e-5f) return false;

    float ndotwo = fmaxf(dot3(n, wo), 1e-4f);
    float ndoth = fmaxf(dot3(n, h), 1e-5f);
    float wodoth = fmaxf(dot3(wo, h), 1e-4f);
    float widoth = fmaxf(dot3(wi, h), 0.0f);
    float dv = ggx_d_f(ndoth, alpha2);
    float gv = ggx_g1_f(ndotwo, alpha2) * ggx_g1_f(ndotwi, alpha2);
    float pdf_spec = (dv * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
    if (pdf_spec <= 1e-7f) return false;
    float om = 1.0f - widoth;
    float f_sch = om * om * om * om * om;
    // Exact fc_spec / pdf_spec = spec_frac * F * G * (wo.h) / (n.wo * n.h)
    float sc = fminf((spec_frac * gv * wodoth) / fmaxf(ndotwo * ndoth, 1e-5f), 4.0f);
    *wi_out = wi;
    *pdf_spec_out = pdf_spec;
    *spec_weight_out = mk3(
        sc * (spec_alb.x + (1.0f - spec_alb.x) * f_sch),
        sc * (spec_alb.y + (1.0f - spec_alb.y) * f_sch),
        sc * (spec_alb.z + (1.0f - spec_alb.z) * f_sch)
    );
    return true;
}

// ---- O(1) Walker's Alias Table vs O(log N) Binary Search Emissive Sampling ----

__inline__ __device__ int sample_emissive_o1_or_cdf(
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias, float u
) {
    if (num_emit <= 1) return 0;
    if (use_alias) {
        float f = fminf(fmaxf(u, 0.0f), 0.9999998f) * (float)num_emit;
        int idx = min((int)f, num_emit - 1);
        float rem = f - (float)idx;
        float2 al = __ldg(&emissive_alias[idx]);
        return (rem < al.x) ? idx : (int)__float_as_uint(al.y);
    }
    int lo = 0, hi = num_emit - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (__ldg(&emissives[mid * 16 + 7]) < u) lo = mid + 1;
        else hi = mid;
    }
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

__device__ void eval_light_candidate_split(
    f3 x, f3 n, f3 wo,
    f3 alb, f3 spec_alb, float rough, float spec_frac,
    int ltype, int tri_idx, float lu, float lv,
    const float* __restrict__ emissives, int num_emit, const float* __restrict__ env,
    f3* rad_diff_out, f3* rad_spec_out, f3* wi_out, float* dist_out, float* area_pdf_out
) {
    if (ltype == 2) {
        f3 s_dir = mk3(env[0], env[1], env[2]);
        float cos_h = env[3];
        f3 wi = sample_sun_dir(s_dir, cos_h, lu, lv);
        *wi_out = wi;
        *dist_out = 1e6f;
        float sun_sa = 6.283185307f * fmaxf(1.0f - cos_h, 1e-5f);
        *area_pdf_out = 1.0f / sun_sa;
        if (dot3(n, wi) <= 1e-5f) {
            *rad_diff_out = mk3(0.0f, 0.0f, 0.0f);
            *rad_spec_out = mk3(0.0f, 0.0f, 0.0f);
            return;
        }
        f3 fcd, fcs; float bpdf;
        eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &bpdf);
        f3 srad = mk3(env[4], env[5], env[6]);
        *rad_diff_out = had3(fcd, srad);
        *rad_spec_out = had3(fcs, srad);
        return;
    }
    const float4* ep = (const float4*)(emissives + tri_idx * 16);
    float4 e0 = __ldg(&ep[0]), e1p = __ldg(&ep[1]), e2p = __ldg(&ep[2]), e3p = __ldg(&ep[3]);
    f3 v0 = mk3(e0.x, e0.y, e0.z);
    float area = e0.w;
    f3 e1 = mk3(e1p.x, e1p.y, e1p.z);
    f3 e2 = mk3(e2p.x, e2p.y, e2p.z);
    float p_sel = fmaxf(e2p.w, 1e-7f);
    f3 emit = mk3(e3p.x, e3p.y, e3p.z);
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
        *rad_diff_out = mk3(0.0f, 0.0f, 0.0f);
        *rad_spec_out = mk3(0.0f, 0.0f, 0.0f);
        return;
    }
    *area_pdf_out = (p_sel * d2) / fmaxf(area * cos_l, 1e-8f);
    f3 fcd, fcs; float bpdf;
    eval_bsdf_split(alb, spec_alb, rough, spec_frac, n, wo, wi, &fcd, &fcs, &bpdf);
    *rad_diff_out = had3(fcd, emit);
    *rad_spec_out = had3(fcs, emit);
}

__inline__ __device__ f3 eff_albedo_pbr(f3 alb, f3 spec_alb, float sf) {
    float wd = 1.0f - sf;
    return mk3(
        wd * alb.x + sf * spec_alb.x,
        wd * alb.y + sf * spec_alb.y,
        wd * alb.z + sf * spec_alb.z
    );
}

__inline__ __device__ void write_soa_q(
    float* q_geom, float* q_thru, int stride, int idx,
    f3 pos, f3 wo, f3 n, f3 alb, float rough, f3 thru
) {
    q_geom[0 * stride + idx] = pos.x; q_geom[1 * stride + idx] = pos.y; q_geom[2 * stride + idx] = pos.z;
    q_geom[3 * stride + idx] = wo.x;  q_geom[4 * stride + idx] = wo.y;  q_geom[5 * stride + idx] = wo.z;
    q_geom[6 * stride + idx] = n.x;   q_geom[7 * stride + idx] = n.y;   q_geom[8 * stride + idx] = n.z;
    q_geom[9 * stride + idx] = alb.x; q_geom[10 * stride + idx] = alb.y; q_geom[11 * stride + idx] = alb.z;
    q_geom[12 * stride + idx] = rough;
    q_geom[13 * stride + idx] = 0.0f;
    q_geom[14 * stride + idx] = fabsf(dot3(n, wo));
    q_geom[15 * stride + idx] = 1.0f;
    q_thru[0 * stride + idx] = thru.x;
    q_thru[1 * stride + idx] = thru.y;
    q_thru[2 * stride + idx] = thru.z;
}

// ---- Kernel 1: Primary G-Buffer (TLAS/BLAS + PBR Texture Atlas + Exact Dynamic Object Motion Vectors) ----

extern "C" __global__ void tlas_gbuffer_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float pcx, float pcy, float pcz,
    float pfx_u, float pfy_u, float pfz_u,
    float prx_u, float pry_u, float prz_u,
    float pux_u, float puy_u, float puz_u,
    float prev_inv_half_w, float prev_inv_half_h,
    float jx, float jy, float pjx, float pjy,
    float4* __restrict__ g_pos_t,
    float4* __restrict__ g_norm_r,
    float4* __restrict__ g_diff_alb,
    float4* __restrict__ g_spec_alb,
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

    TlasHit hit = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    if (!hit.found) {
        f3 sky = eval_env_sky_full(d, env);
        g_pos_t[pix] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        g_norm_r[pix] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        g_diff_alb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_spec_alb[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        g_emit[pix] = make_float4(sky.x, sky.y, sky.z, 1.0f);
        g_mat_id[pix] = 0xFFFFFFFFU;
        g_motion[pix] = make_float2(0.0f, 0.0f);
        return;
    }

    PbrMat mat = load_raw_mat(mats, hit.mat_id);
    f3 shade_n = hit.shade_n;
    resolve_textured_pbr(&mat, &shade_n, hit.geom_n, hit.tang_w, hit.tang_sign, hit.uv_u, hit.uv_v, d, atlas_ar, atlas_nm, num_textures);

    float fog_t = env[7];
    float t_vis = (fog_t > 1e-6f) ? expf(-fog_t * hit.t) : 1.0f;

    g_pos_t[pix] = make_float4(hit.pos.x, hit.pos.y, hit.pos.z, hit.t);
    g_norm_r[pix] = make_float4(shade_n.x, shade_n.y, shade_n.z, mat.rough);
    g_diff_alb[pix] = make_float4(mat.alb.x, mat.alb.y, mat.alb.z, 1.0f - mat.spec_frac);
    g_spec_alb[pix] = make_float4(mat.spec_alb.x, mat.spec_alb.y, mat.spec_alb.z, mat.spec_frac);
    g_emit[pix] = make_float4(mat.emit.x * t_vis, mat.emit.y * t_vis, mat.emit.z * t_vis, t_vis);
    g_mat_id[pix] = ((hit.inst_id & 0xFFFFU) << 16) | (hit.mat_id & 0xFFFFU);

    // Exact dynamic object + camera motion vector using prev_obj_to_world * local_hit!
    f3 rel = sub3(hit.prev_pos, mk3(pcx, pcy, pcz));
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

// ---- Kernel 2A: ReSTIR DI Pass 1 (O(1) Alias Table RIS + Visibility + Temporal Reuse) ----

extern "C" __global__ void tlas_restir_initial_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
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
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = g_mat_id[pix];

    unsigned int r_code = 0U;
    float r_u = 0.0f, r_v = 0.0f, r_w_sum = 0.0f, r_phat = 0.0f, r_M = 0.0f;

    float p_sun_prob = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    const int M_CAND = use_restir ? 8 : 1;
    for (int k = 0; k < M_CAND; ++k) {
        int ltype = (rng_f32(&rng) < p_sun_prob) ? 2 : 1;
        int tid = 0;
        float cu, cv;
        if (ltype == 1) {
            tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(&rng));
            sample_tri_bary(rng_f32(&rng), rng_f32(&rng), &cu, &cv);
        } else {
            cu = rng_f32(&rng); cv = rng_f32(&rng);
        }
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, ltype, tid, cu, cv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        float p_mix_pdf = (ltype == 2) ? (fmaxf(p_sun_prob, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun_prob, 1e-4f) * apdf);
        float phat = lum3(add3(rd_c, rs_c));
        float w_cand = (p_mix_pdf > 1e-8f) ? (phat / p_mix_pdf) : 0.0f;
        r_w_sum += w_cand;
        r_M += 1.0f;
        if (r_w_sum > 0.0f && rng_f32(&rng) * r_w_sum < w_cand) {
            r_code = ((unsigned int)ltype << 24) | ((unsigned int)tid & 0x00FFFFFFU);
            r_u = cu; r_v = cv; r_phat = phat;
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (r_w_sum / (r_phat * r_M)) : 0.0f;

    // Shadow visibility test
    if (W_fin > 0.0f) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        if (tmax > 2e-4f && tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) {
            W_fin = 0.0f;
            r_w_sum = 0.0f;
            r_phat = 0.0f;
        }
    }

    // Temporal reservoir reuse via dynamic motion vectors (unbiased zero-weight r_M += pM!)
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
            if (pt_q.w > 0.0f && m_q == mid_full && dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) > 0.88f &&
                fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) < 0.06f) {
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
                            f3 rd_c, rs_c, wi; float dist, apdf;
                            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, pa.y, pa.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
                            ph_cur = lum3(add3(rd_c, rs_c));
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
    res_b_mid[pix] = make_float4(r_phat, r_M, sf, from_temporal);
}

// ---- Kernel 2B: ReSTIR DI Spatial Reuse + Separate Diffuse & Specular Direct Demodulation ----

extern "C" __global__ void tlas_restir_spatial_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ emissives, int num_emit,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    const unsigned int* __restrict__ g_mat_id,
    const float4* __restrict__ res_a_mid,
    const float4* __restrict__ res_b_mid,
    float4* __restrict__ res_a_out,
    float4* __restrict__ res_b_out,
    float4* __restrict__ diff_irrad_out,
    float4* __restrict__ spec_irrad_out,
    float cx, float cy, float cz,
    int W, int H, int use_restir, int dual_lobe, int gi_mode, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) {
        res_a_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        res_b_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        diff_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 7919ULL, &rng);

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    unsigned int mid_full = g_mat_id[pix];

    float4 ca = res_a_mid[pix];
    float4 cb = res_b_mid[pix];
    unsigned int r_code = __float_as_uint(ca.x);
    float r_u = ca.y, r_v = ca.z, r_W = ca.w;
    float r_phat = cb.x, r_M = cb.y;
    float w_sum = r_phat * r_W * r_M;
    bool from_neighbor = (cb.w > 0.5f);

    int x = pix % W, y = pix / W;
    const float rad_sp = 10.0f;
    if (use_restir == 1 || use_restir == 3) {
        for (int k = 0; k < 3; ++k) {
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
            if (dot3(norm, mk3(nr_q.x, nr_q.y, nr_q.z)) < 0.88f) continue;
            if (fabsf(pt.w - pt_q.w) / fmaxf(pt.w, 0.25f) > 0.06f) continue;

            float4 na = res_a_mid[qpix];
            float4 nb = res_b_mid[qpix];
            unsigned int n_code = __float_as_uint(na.x);
            float nW = na.w, nM = fminf(nb.y, 16.0f);
            if (nM <= 0.0f) continue;
            // CRITICAL UNBIASED FIX: always accumulate r_M for geometrically valid neighbors even if nW == 0
            r_M += nM;
            if (nW <= 0.0f || n_code == 0U) continue;
            int lt = (int)(n_code >> 24);
            int tid = (int)(n_code & 0x00FFFFFFU);
            f3 rd_c, rs_c, wi; float dist, apdf;
            eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, na.y, na.z, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
            float ph_here = lum3(add3(rd_c, rs_c));
            float wn = ph_here * nW * nM;
            w_sum += wn;
            if (w_sum > 0.0f && rng_f32(&rng) * w_sum < wn) {
                r_code = n_code; r_u = na.y; r_v = na.z; r_phat = ph_here;
                from_neighbor = true;
            }
        }
    }

    float W_fin = (r_phat > 1e-8f && r_M > 0.0f) ? (w_sum / (r_phat * r_M)) : 0.0f;
    f3 direct_diff = mk3(0.0f, 0.0f, 0.0f);
    f3 direct_spec = mk3(0.0f, 0.0f, 0.0f);

    if (W_fin > 0.0f && r_code != 0U) {
        int lt = (int)(r_code >> 24);
        int tid = (int)(r_code & 0x00FFFFFFU);
        f3 rd_c, rs_c, wi; float dist, apdf;
        eval_light_candidate_split(pos, norm, wo, alb, spec_alb, rough, sf, lt, tid, r_u, r_v, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
        f3 orig = add3(pos, mul3(norm, 4e-4f));
        float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
        bool occ = from_neighbor ? tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect) : false;
        if (occ) {
            W_fin = 0.0f;
        } else {
            float fog_t = env[7];
            float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
            float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
            float sc = W_fin * t_med * t_cam;
            direct_diff = mul3(rd_c, sc);
            float w_mis_s = 1.0f;
            if (gi_mode == 2 && sf > 0.15f && rough < 0.48f) {
                bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
                float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
                float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
                f3 h = norm3(add3(wo, wi));
                float ndoth = fmaxf(dot3(norm, h), 0.0f);
                float wodoth = fmaxf(dot3(wo, h), 1e-4f);
                float alpha = fminf(fmaxf(rough * rough, 0.012f), 1.0f);
                float pdf_sp = (ggx_d_f(ndoth, alpha * alpha) * ndoth) / fmaxf(4.0f * wodoth, 1e-6f);
                w_mis_s = (p_mix * p_mix) / fmaxf(p_mix * p_mix + pdf_sp * pdf_sp, 1e-12f);
            }
            direct_spec = mul3(rs_c, sc * w_mis_s);
        }
    }

    res_a_out[pix] = make_float4(__uint_as_float(r_code), r_u, r_v, W_fin);
    res_b_out[pix] = make_float4(r_phat, fminf(r_M, 20.0f), 0.0f, 0.0f);

    if (dual_lobe) {
        float wd = 1.0f - sf;
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);
        diff_irrad_out[pix] = make_float4(direct_diff.x / dk0, direct_diff.y / dk1, direct_diff.z / dk2, 1.0f);
        spec_irrad_out[pix] = make_float4(direct_spec.x / sk0, direct_spec.y / sk1, direct_spec.z / sk2, 1.0f);
    } else {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
        f3 tot = add3(direct_diff, direct_spec);
        diff_irrad_out[pix] = make_float4(tot.x / d0, tot.y / d1, tot.z / d2, 1.0f);
        spec_irrad_out[pix] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---- Secondary-hit NEE helper using O(1) Alias Table + Exact MIS ----

__device__ f3 sample_nee_tlas(
    f3 x, f3 n, f3 wo,
    f3 alb, f3 spec_alb, float rough, float sf,
    unsigned long long* rng,
    const float* tlas_nodes, const float* tlas_instances,
    const float* blas_nodes, const float* blas_tri_isect,
    const float* emissives, const float2* emissive_alias, int num_emit, int use_alias,
    const float* env
) {
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    if (num_emit <= 0 && !has_sun) return mk3(0.0f, 0.0f, 0.0f);
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    int lt = (rng_f32(rng) < p_sun) ? 2 : 1;
    int tid = 0;
    float lu, lv;
    if (lt == 1) {
        tid = sample_emissive_o1_or_cdf(emissives, emissive_alias, num_emit, use_alias, rng_f32(rng));
        sample_tri_bary(rng_f32(rng), rng_f32(rng), &lu, &lv);
    } else {
        lu = rng_f32(rng); lv = rng_f32(rng);
    }
    f3 rd_c, rs_c, wi; float dist, apdf;
    eval_light_candidate_split(x, n, wo, alb, spec_alb, rough, sf, lt, tid, lu, lv, emissives, num_emit, env, &rd_c, &rs_c, &wi, &dist, &apdf);
    f3 rad = add3(rd_c, rs_c);
    if (lum3(rad) <= 1e-8f) return mk3(0.0f, 0.0f, 0.0f);
    f3 orig = add3(x, mul3(n, 4e-4f));
    float tmax = (lt == 2) ? FLT_BIG : (dist - 6e-4f);
    if (tlas_occluded(orig, wi, tmax, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect)) return mk3(0.0f, 0.0f, 0.0f);
    float p_mix = (lt == 2) ? (fmaxf(p_sun, 1e-4f) * apdf) : (fmaxf(1.0f - p_sun, 1e-4f) * apdf);
    f3 fcd, fcs; float bpdf;
    eval_bsdf_split(alb, spec_alb, rough, sf, n, wo, wi, &fcd, &fcs, &bpdf);
    float w_mis = (p_mix * p_mix) / fmaxf(p_mix * p_mix + bpdf * bpdf, 1e-12f);
    float fog_t = env[7];
    float t_med = (fog_t > 1e-6f && dist < 1e5f) ? expf(-fog_t * dist) : 1.0f;
    return mul3(rad, (w_mis * t_med) / fmaxf(p_mix, 1e-7f));
}

// ---- Kernel 3: GI Query Generator (gi_mode=0 ZeroInd, gi_mode=1 Hyb1B, gi_mode=2 SplitLobe Half-Res Glossy) ----

extern "C" __global__ void tlas_gi_query_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    const float4* __restrict__ g_pos_t,
    const float4* __restrict__ g_norm_r,
    const float4* __restrict__ g_diff_alb,
    const float4* __restrict__ g_spec_alb,
    float4* __restrict__ diff_irrad_buf,
    float4* __restrict__ spec_irrad_buf,
    float* __restrict__ q_diff_geom,
    float* __restrict__ q_diff_thru,
    float* __restrict__ q_spec_geom,      // compact half-res stride = H * ((W+1)/2)
    float* __restrict__ q_spec_thru,
    int*   __restrict__ q_spec_pix_map,   // maps half_idx -> full pix
    float cx, float cy, float cz,
    int W, int H, int gi_mode, int dual_lobe, int frame_parity, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    int half_w = (W + 1) >> 1;
    int half_total = H * half_w;
    bool is_cb_active = (((x + y + frame_parity) & 1) == 0);
    int hidx = y * half_w + (x >> 1);

    q_diff_geom[15 * total + pix] = 0.0f;
    if (is_cb_active && hidx < half_total) {
        q_spec_geom[15 * half_total + hidx] = 0.0f;
        q_spec_pix_map[hidx] = pix;
    }

    float4 pt = g_pos_t[pix];
    if (pt.w < 0.0f) return;

    f3 pos = mk3(pt.x, pt.y, pt.z);
    float4 nr = g_norm_r[pix];
    f3 norm = mk3(nr.x, nr.y, nr.z);
    float rough = nr.w;
    f3 wo = norm3(sub3(mk3(cx, cy, cz), pos));
    float4 da = g_diff_alb[pix];
    float4 sa = g_spec_alb[pix];
    f3 alb = mk3(da.x, da.y, da.z);
    f3 spec_alb = mk3(sa.x, sa.y, sa.z);
    float sf = sa.w;
    float wd = 1.0f - sf;

    float fog_t = env[7];
    float t_cam = (fog_t > 1e-6f) ? expf(-fog_t * pt.w) : 1.0f;
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    // Mode 0: ZeroInd (0 indirect screen rays!)
    if (gi_mode == 0) {
        f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
        if (dual_lobe) {
            float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
            f3 thru = mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2);
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, thru);
        } else {
            float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
            f3 thru = mk3(t_cam / d0, t_cam / d1, t_cam / d2);
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, thru);
        }
        return;
    }

    unsigned long long rng;
    pcg_init(seed ^ 0xA5A55A5AULL, (unsigned long long)pix + 31ULL, &rng);

    // Mode 2: SplitLobe — ZERO diffuse indirect rays + Half-Res Checkerboard Glossy Ray on glossy surfaces!
    if (gi_mode == 2) {
        bool is_glossy = (sf > 0.15f && rough < 0.48f);
        float dk0 = fmaxf(alb.x * wd, 0.03f), dk1 = fmaxf(alb.y * wd, 0.03f), dk2 = fmaxf(alb.z * wd, 0.03f);
        float sk0 = fmaxf(spec_alb.x * sf, 0.03f), sk1 = fmaxf(spec_alb.y * sf, 0.03f), sk2 = fmaxf(spec_alb.z * sf, 0.03f);

        // Diffuse indirect: ALWAYS 0 screen rays via Hash-NRC!
        if (!is_glossy) {
            f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
            f3 thru = dual_lobe
                ? mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2)
                : mk3(t_cam / fmaxf(eff.x, 0.05f), t_cam / fmaxf(eff.y, 0.05f), t_cam / fmaxf(eff.z, 0.05f));
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, eff, rough, thru);
            if (dual_lobe) {
                float4 sp_cur = spec_irrad_buf[pix];
                spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 1.0f);
            }
            return;
        }

        // Glossy surface: diffuse lobe still 0 rays (geom[9..11] = alb * wd so NRC outputs diffuse L_ind directly)
        if (wd > 0.02f) {
            f3 diff_refl = mul3(alb, wd);
            f3 thru_d = mk3(t_cam / dk0, t_cam / dk1, t_cam / dk2);
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, pos, wo, norm, diff_refl, 0.85f, thru_d);
        }

        // Specular lobe: Half-Res Checkerboard Glossy Ray!
        if (!is_cb_active) {
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 0.0f);
            return;
        }

        // Active checkerboard glossy pixel: trace 1 GGX specular bounce ray
        f3 wi, spec_w; float pdf_spec;
        if (!sample_ggx_spec_only(spec_alb, rough, sf, norm, wo, &rng, &wi, &pdf_spec, &spec_w)) {
            float4 sp_cur = spec_irrad_buf[pix];
            spec_irrad_buf[pix] = make_float4(sp_cur.x, sp_cur.y, sp_cur.z, 1.0f);
            return;
        }

        f3 ro1 = add3(pos, mul3(norm, 5e-4f));
        TlasHit h1 = tlas_intersect_closest(ro1, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        f3 add_spec = mk3(0.0f, 0.0f, 0.0f);
        if (!h1.found) {
            f3 sky = eval_env_sky_base(wi, env);
            if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
                float w_mis = (pdf_spec * pdf_spec) / fmaxf(pdf_spec * pdf_spec + p_sun_dir * p_sun_dir, 1e-12f);
                sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
            }
            add_spec = mul3(had3(spec_w, sky), t_cam);
        } else {
            PbrMat m1 = load_raw_mat(mats, h1.mat_id);
            f3 n1 = h1.shade_n;
            resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
            float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
            f3 w_tot = mul3(spec_w, t_cam * t_b1);

            if (lum3(m1.emit) > 1e-5f) {
                float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (pdf_spec * pdf_spec) / fmaxf(pdf_spec * pdf_spec + p_em * p_em, 1e-12f);
                add_spec = add3(add_spec, mul3(had3(w_tot, m1.emit), w_mis));
            } else {
                f3 wo1 = mul3(wi, -1.0f);
                f3 nee1 = sample_nee_tlas(
                    h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                    tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                    emissives, emissive_alias, num_emit, use_alias, env
                );
                add_spec = add3(add_spec, had3(w_tot, nee1));

                // Multi-bounce indirect tail at h1 via compact half-res Hash-NRC query (pred already includes eff1!)
                f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
                f3 q_th = mk3(
                    fminf(w_tot.x / sk0, 8.0f),
                    fminf(w_tot.y / sk1, 8.0f),
                    fminf(w_tot.z / sk2, 8.0f)
                );
                if (hidx < half_total) {
                    write_soa_q(q_spec_geom, q_spec_thru, half_total, hidx, h1.pos, wo1, n1, eff1, m1.rough, q_th);
                }
            }
        }
        float4 sp_cur = spec_irrad_buf[pix];
        spec_irrad_buf[pix] = make_float4(
            sp_cur.x + add_spec.x / sk0,
            sp_cur.y + add_spec.y / sk1,
            sp_cur.z + add_spec.z / sk2,
            1.0f
        );
        return;
    }

    // Mode 1: Hyb1B — Full-res 1-bounce BRDF ray + Hash-NRC multi-bounce tail
    f3 wi, bw; float bpdf;
    if (!sample_bsdf_full(alb, spec_alb, rough, sf, norm, wo, &rng, &wi, &bpdf, &bw)) return;
    f3 ro1 = add3(pos, mul3(norm, 5e-4f));
    TlasHit h1 = tlas_intersect_closest(ro1, wi, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
    f3 eff = eff_albedo_pbr(alb, spec_alb, sf);
    float d0 = fmaxf(eff.x, 0.05f), d1 = fmaxf(eff.y, 0.05f), d2 = fmaxf(eff.z, 0.05f);
    if (dual_lobe) {
        d0 = fmaxf(alb.x * wd, 0.03f); d1 = fmaxf(alb.y * wd, 0.03f); d2 = fmaxf(alb.z * wd, 0.03f);
    }

    f3 add_rad = mk3(0.0f, 0.0f, 0.0f);
    if (!h1.found) {
        f3 sky = eval_env_sky_base(wi, env);
        if (has_sun && dot3(wi, mk3(env[0], env[1], env[2])) >= env[3]) {
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_sun_dir * p_sun_dir, 1e-12f);
            sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
        }
        add_rad = mul3(had3(bw, sky), t_cam);
    } else {
        PbrMat m1 = load_raw_mat(mats, h1.mat_id);
        f3 n1 = h1.shade_n;
        resolve_textured_pbr(&m1, &n1, h1.geom_n, h1.tang_w, h1.tang_sign, h1.uv_u, h1.uv_v, wi, atlas_ar, atlas_nm, num_textures);
        float t_b1 = (fog_t > 1e-6f) ? expf(-fog_t * h1.t) : 1.0f;
        f3 w_tot = mul3(bw, t_cam * t_b1);
        if (lum3(m1.emit) > 1e-5f) {
            float cos_l = fmaxf(fabsf(dot3(h1.geom_n, wi)), 1e-5f);
            float p_em = (1.0f - p_sun) * (h1.t * h1.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h1.area, 1e-6f) * cos_l, 1e-8f);
            float w_mis = (bpdf * bpdf) / fmaxf(bpdf * bpdf + p_em * p_em, 1e-12f);
            add_rad = add3(add_rad, mul3(had3(w_tot, m1.emit), w_mis));
        } else {
            f3 wo1 = mul3(wi, -1.0f);
            f3 nee1 = sample_nee_tlas(
                h1.pos, n1, wo1, m1.alb, m1.spec_alb, m1.rough, m1.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            add_rad = add3(add_rad, had3(w_tot, nee1));
            f3 eff1 = eff_albedo_pbr(m1.alb, m1.spec_alb, m1.spec_frac);
            f3 q_th = mk3(
                fminf(w_tot.x / d0, 8.0f),
                fminf(w_tot.y / d1, 8.0f),
                fminf(w_tot.z / d2, 8.0f)
            );
            write_soa_q(q_diff_geom, q_diff_thru, total, pix, h1.pos, wo1, n1, eff1, m1.rough, q_th);
        }
    }
    float4 cur = diff_irrad_buf[pix];
    diff_irrad_buf[pix] = make_float4(cur.x + add_rad.x / d0, cur.y + add_rad.y / d1, cur.z + add_rad.z / d2, cur.w);
}

// ---- Kernel 4: Online Self-Consistent 3-Bounce Suffix Training Path Collector (with Infinite-Bounce Tail!) ----

extern "C" __global__ void tlas_collect_train_paths_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ step_geom,      // M_rays * MAX_TRAIN_DEPTH * 16
    float* __restrict__ step_direct_w,  // M_rays * MAX_TRAIN_DEPTH * 6
    float* __restrict__ tail_geom,      // M_rays * 16
    int M_rays, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        step_geom[(r * MAX_TRAIN_DEPTH + k) * 16 + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[(r * MAX_TRAIN_DEPTH + k) * 6 + j] = 0.0f;
    }
    tail_geom[r * 16 + 15] = 0.0f;

    unsigned long long rng;
    pcg_init(seed ^ 0x1337BEEFULL, (unsigned long long)r + 17ULL, &rng);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    f3 o = mk3(cx, cy, cz);
    f3 d = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));

    int start_off = (r & 1);
    int rec_k = 0;
    float prev_pdf = 0.0f;
    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    for (int bounce = 0; bounce < start_off + MAX_TRAIN_DEPTH + 1; ++bounce) {
        TlasHit h = tlas_intersect_closest(o, d, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
        if (!h.found) {
            if (rec_k > 0) {
                f3 sky = eval_env_sky_base(d, env);
                if (has_sun && dot3(d, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * sky.x;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * sky.y;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * sky.z;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }
        float seg_t = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
        if (rec_k > 0 && seg_t != 1.0f) {
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 3] *= seg_t;
            step_direct_w[pidx * 6 + 4] *= seg_t;
            step_direct_w[pidx * 6 + 5] *= seg_t;
        }

        PbrMat mat = load_raw_mat(mats, h.mat_id);
        f3 n = h.shade_n;
        resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, d, atlas_ar, atlas_nm, num_textures);

        if (lum3(mat.emit) > 1e-5f) {
            if (rec_k > 0) {
                int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float cos_l = fmaxf(fabsf(dot3(h.geom_n, d)), 1e-5f);
                float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * cos_l, 1e-8f);
                float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + p_em * p_em, 1e-12f);
                step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * mat.emit.x * w_mis;
                step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * mat.emit.y * w_mis;
                step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * mat.emit.z * w_mis;
                step_direct_w[pidx * 6 + 3] = 0.0f;
                step_direct_w[pidx * 6 + 4] = 0.0f;
                step_direct_w[pidx * 6 + 5] = 0.0f;
            }
            break;
        }

        f3 wo = mul3(d, -1.0f);
        f3 eff = eff_albedo_pbr(mat.alb, mat.spec_alb, mat.spec_frac);

        if (rec_k > 0) {
            f3 dl = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            int pidx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
            step_direct_w[pidx * 6 + 0] += step_direct_w[pidx * 6 + 3] * dl.x;
            step_direct_w[pidx * 6 + 1] += step_direct_w[pidx * 6 + 4] * dl.y;
            step_direct_w[pidx * 6 + 2] += step_direct_w[pidx * 6 + 5] * dl.z;
        }

        if (bounce >= start_off) {
            if (rec_k == MAX_TRAIN_DEPTH) {
                float* tg = tail_geom + r * 16;
                tg[0] = h.pos.x; tg[1] = h.pos.y; tg[2] = h.pos.z;
                tg[3] = wo.x;    tg[4] = wo.y;    tg[5] = wo.z;
                tg[6] = n.x;     tg[7] = n.y;     tg[8] = n.z;
                tg[9] = eff.x;   tg[10] = eff.y;  tg[11] = eff.z;
                tg[12] = mat.rough; tg[13] = 0.0f; tg[14] = fabsf(dot3(n, wo)); tg[15] = 1.0f;
                break;
            }
            float* gp = step_geom + (r * MAX_TRAIN_DEPTH + rec_k) * 16;
            gp[0] = h.pos.x; gp[1] = h.pos.y; gp[2] = h.pos.z;
            gp[3] = wo.x;    gp[4] = wo.y;    gp[5] = wo.z;
            gp[6] = n.x;     gp[7] = n.y;     gp[8] = n.z;
            gp[9] = eff.x;   gp[10] = eff.y;  gp[11] = eff.z;
            gp[12] = mat.rough; gp[13] = 0.0f; gp[14] = fabsf(dot3(n, wo)); gp[15] = 1.0f;

            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            int cidx = r * MAX_TRAIN_DEPTH + rec_k;
            step_direct_w[cidx * 6 + 3] = bw.x;
            step_direct_w[cidx * 6 + 4] = bw.y;
            step_direct_w[cidx * 6 + 5] = bw.z;
            rec_k++;
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        } else {
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) {
                break;
            }
            o = add3(h.pos, mul3(n, 5e-4f));
            d = wi;
            prev_pdf = bpdf;
        }
    }
}

// ---- Kernel 5: Unbiased Multi-Bounce Pure MC Path Tracer (512-spp Reference & Equal-Time Baseline) ----

extern "C" __global__ void tlas_pure_mc_kernel(
    const float* __restrict__ tlas_nodes,
    const float* __restrict__ tlas_instances,
    const float* __restrict__ blas_nodes,
    const float* __restrict__ blas_tri_isect,
    const float* __restrict__ blas_tri_shade,
    const float* __restrict__ mats,
    const unsigned int* __restrict__ atlas_ar,
    const unsigned int* __restrict__ atlas_nm,
    int num_textures,
    const float* __restrict__ emissives,
    const float2* __restrict__ emissive_alias,
    int num_emit, int use_alias,
    const float* __restrict__ env,
    float cx, float cy, float cz, float fx, float fy, float fz,
    float rx, float ry, float rz, float ux, float uy, float uz,
    float* __restrict__ out_rgb,
    int W, int H, int spp, int max_bounces, int accum_mode, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H;
    if (pix >= total) return;

    int x = pix % W, y = pix / W;
    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 997ULL, &rng);

    float fog_t = env[7];
    bool has_sun = (env[4] + env[5] + env[6]) > 1e-4f;
    float p_sun = (has_sun && num_emit > 0) ? 0.35f : (has_sun ? 1.0f : 0.0f);
    float sun_sa = 6.283185307f * fmaxf(1.0f - env[3], 1e-5f);
    float p_sun_dir = (has_sun ? p_sun : 0.0f) / sun_sa;

    f3 sum = mk3(0.0f, 0.0f, 0.0f);
    for (int s = 0; s < spp; ++s) {
        float jx = rng_f32(&rng) - 0.5f;
        float jy = rng_f32(&rng) - 0.5f;
        float u = (((float)x + 0.5f + jx) / (float)W) * 2.0f - 1.0f;
        float v = 1.0f - (((float)y + 0.5f + jy) / (float)H) * 2.0f;
        f3 ro = mk3(cx, cy, cz);
        f3 rd = norm3(add3(mk3(fx, fy, fz), add3(mul3(mk3(rx, ry, rz), u), mul3(mk3(ux, uy, uz), v))));
        f3 thru = mk3(1.0f, 1.0f, 1.0f);
        f3 rad = mk3(0.0f, 0.0f, 0.0f);
        float prev_bpdf = 1e6f;

        for (int b = 0; b <= max_bounces; ++b) {
            TlasHit h = tlas_intersect_closest(ro, rd, FLT_BIG, tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect, blas_tri_shade);
            if (!h.found) {
                f3 sky = eval_env_sky_base(rd, env);
                if (has_sun && dot3(rd, mk3(env[0], env[1], env[2])) >= env[3]) {
                    float w_mis = (b == 0) ? 1.0f
                        : (prev_bpdf * prev_bpdf) / fmaxf(prev_bpdf * prev_bpdf + p_sun_dir * p_sun_dir, 1e-12f);
                    sky = add3(sky, mul3(mk3(env[4], env[5], env[6]), w_mis));
                }
                rad = add3(rad, had3(thru, sky));
                break;
            }
            float t_med = (fog_t > 1e-6f) ? expf(-fog_t * h.t) : 1.0f;
            thru = mul3(thru, t_med);

            PbrMat mat = load_raw_mat(mats, h.mat_id);
            f3 n = h.shade_n;
            resolve_textured_pbr(&mat, &n, h.geom_n, h.tang_w, h.tang_sign, h.uv_u, h.uv_v, rd, atlas_ar, atlas_nm, num_textures);
            f3 wo = mul3(rd, -1.0f);

            if (lum3(mat.emit) > 1e-5f) {
                if (b == 0) {
                    rad = add3(rad, had3(thru, mat.emit));
                } else {
                    // MIS against NEE on emissive hit
                    float cos_l = fabsf(dot3(h.geom_n, rd));
                    float p_em = (1.0f - p_sun) * (h.t * h.t) / fmaxf((float)max(num_emit, 1) * fmaxf(h.area, 1e-6f) * fmaxf(cos_l, 1e-5f), 1e-8f);
                    float w_mis = (prev_bpdf * prev_bpdf) / fmaxf(prev_bpdf * prev_bpdf + p_em * p_em, 1e-12f);
                    rad = add3(rad, mul3(had3(thru, mat.emit), w_mis));
                }
                break;
            }

            f3 nee = sample_nee_tlas(
                h.pos, n, wo, mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, &rng,
                tlas_nodes, tlas_instances, blas_nodes, blas_tri_isect,
                emissives, emissive_alias, num_emit, use_alias, env
            );
            rad = add3(rad, had3(thru, nee));

            if (b == max_bounces) break;
            f3 wi, bw; float bpdf;
            if (!sample_bsdf_full(mat.alb, mat.spec_alb, mat.rough, mat.spec_frac, n, wo, &rng, &wi, &bpdf, &bw)) break;
            thru = had3(thru, bw);

            // Russian roulette from bounce 2+
            if (b >= 2) {
                float p_rr = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.05f), 0.95f);
                if (rng_f32(&rng) > p_rr) break;
                thru = mul3(thru, 1.0f / p_rr);
            }
            ro = add3(h.pos, mul3(n, 5e-4f));
            rd = wi;
            prev_bpdf = bpdf;
        }
        sum = add3(sum, rad);
    }

    float inv_s = 1.0f / (float)max(spp, 1);
    if (accum_mode) {
        out_rgb[pix * 3 + 0] += sum.x;
        out_rgb[pix * 3 + 1] += sum.y;
        out_rgb[pix * 3 + 2] += sum.z;
    } else {
        out_rgb[pix * 3 + 0] = sum.x * inv_s;
        out_rgb[pix * 3 + 1] = sum.y * inv_s;
        out_rgb[pix * 3 + 2] = sum.z * inv_s;
    }
}
