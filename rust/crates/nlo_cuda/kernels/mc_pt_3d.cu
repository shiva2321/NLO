// Continuous 3D Monte Carlo Path Tracer (Boxes, Spheres, Area Lights, GGX+Diffuse, HG Fog)

#define QUERY_STRIDE 16
#define MAX_TRAIN_DEPTH 3

__inline__ __device__ float3 make_f3(float x, float y, float z) {
    return make_float3(x, y, z);
}

__inline__ __device__ float3 f3_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__inline__ __device__ float3 f3_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__inline__ __device__ float3 f3_mul(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__inline__ __device__ float3 f3_had(float3 a, float3 b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__inline__ __device__ float f3_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__inline__ __device__ float3 f3_cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

__inline__ __device__ float3 f3_norm(float3 a) {
    float l = sqrtf(f3_dot(a, a));
    float inv = (l > 1e-8f) ? (1.0f / l) : 1.0f;
    return f3_mul(a, inv);
}

__inline__ __device__ void pcg_init(unsigned long long seed, unsigned long long stream, unsigned long long* st) {
    *st = seed * 6364136223846793005ULL + ((stream << 1) | 1ULL);
    unsigned long long old = *st;
    *st = old * 6364136223846793005ULL + 1442695040888963407ULL;
}

__inline__ __device__ unsigned int pcg_u32(unsigned long long* st) {
    unsigned long long old = *st;
    *st = old * 6364136223846793005ULL + 1442695040888963407ULL;
    unsigned int xorshifted = (unsigned int)(((old >> 18) ^ old) >> 27);
    unsigned int rot = (unsigned int)(old >> 59);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31U));
}

__inline__ __device__ float rng_f32(unsigned long long* st) {
    return (float)(pcg_u32(st) >> 8) * (1.0f / 16777216.0f);
}

struct GpuMat {
    float3 alb;
    float3 spec_alb;
    float rough;
    float spec_frac;
    float3 emit;
};

__inline__ __device__ GpuMat load_mat(const float* p) {
    GpuMat m;
    m.alb = make_f3(p[0], p[1], p[2]);
    m.spec_alb = make_f3(p[3], p[4], p[5]);
    m.rough = p[6];
    m.spec_frac = p[7];
    m.emit = make_f3(p[8], p[9], p[10]);
    return m;
}

__inline__ __device__ void onb_n(float3 n, float3* t_ax, float3* b_ax) {
    float3 up = (fabsf(n.z) < 0.999f) ? make_f3(0.0f, 0.0f, 1.0f) : make_f3(1.0f, 0.0f, 0.0f);
    *t_ax = f3_norm(f3_cross(up, n));
    *b_ax = f3_cross(n, *t_ax);
}

__inline__ __device__ bool intersect_aabb_f(float3 o, float3 d, float3 bmin, float3 bmax, float* t0_out, float* t1_out) {
    float tmin = 0.0f;
    float tmax = 1e30f;
    float o_arr[3] = {o.x, o.y, o.z};
    float d_arr[3] = {d.x, d.y, d.z};
    float mn[3] = {bmin.x, bmin.y, bmin.z};
    float mx[3] = {bmax.x, bmax.y, bmax.z};
    for (int k = 0; k < 3; ++k) {
        float inv = (fabsf(d_arr[k]) > 1e-8f) ? (1.0f / d_arr[k]) : 1e8f;
        float a = (mn[k] - o_arr[k]) * inv;
        float b = (mx[k] - o_arr[k]) * inv;
        float lo = fminf(a, b);
        float hi = fmaxf(a, b);
        tmin = fmaxf(tmin, lo);
        tmax = fminf(tmax, hi);
        if (tmax <= tmin) return false;
    }
    *t0_out = tmin;
    *t1_out = tmax;
    return true;
}

struct GpuHit {
    float t;
    float3 pos;
    float3 normal;
    GpuMat mat;
    int light_idx;
    bool found;
};

__device__ GpuHit intersect_scene_gpu(
    float3 o, float3 d, float t_max_in,
    const float* walls,   // 6 * 11
    const float* boxes,   // num_boxes * 19
    int num_boxes,
    const float* spheres, // num_spheres * 15
    int num_spheres,
    const float* lights,  // num_lights * 16
    int num_lights
) {
    GpuHit hit;
    hit.t = t_max_in;
    hit.light_idx = -1;
    hit.found = false;

    const float wn[6][3] = {
        { 1.0f,  0.0f,  0.0f}, {-1.0f,  0.0f,  0.0f},
        { 0.0f,  1.0f,  0.0f}, { 0.0f, -1.0f,  0.0f},
        { 0.0f,  0.0f,  1.0f}, { 0.0f,  0.0f, -1.0f}
    };
    float o_a[3] = {o.x, o.y, o.z};
    float d_a[3] = {d.x, d.y, d.z};

    // 1. Walls [-1, 1]^3
    for (int wi = 0; wi < 6; ++wi) {
        int axis = wi >> 1;
        float bound = (wi & 1) ? 1.0f : -1.0f;
        if (fabsf(d_a[axis]) < 1e-7f) continue;
        float t = (bound - o_a[axis]) / d_a[axis];
        if (t > 1e-4f && t < hit.t) {
            float3 p = f3_add(o, f3_mul(d, t));
            float p_a[3] = {p.x, p.y, p.z};
            if (fabsf(p_a[(axis + 1) % 3]) <= 1.0005f && fabsf(p_a[(axis + 2) % 3]) <= 1.0005f) {
                hit.t = t;
                hit.normal = make_f3(wn[wi][0], wn[wi][1], wn[wi][2]);
                hit.mat = load_mat(walls + wi * 11);
                hit.light_idx = -1;
                hit.found = true;
            }
        }
    }

    // 2. Oriented boxes (yaw around Y)
    for (int bi = 0; bi < num_boxes; ++bi) {
        const float* bp = boxes + bi * 19;
        float3 ctr = make_f3(bp[0], bp[1], bp[2]);
        float hlf[3] = {bp[3], bp[4], bp[5]};
        float cy = bp[6], sy = bp[7];
        float3 rel = f3_sub(o, ctr);
        float ol[3] = {rel.x * cy + rel.z * sy, rel.y, -rel.x * sy + rel.z * cy};
        float dl[3] = {d.x * cy + d.z * sy, d.y, -d.x * sy + d.z * cy};

        float t0 = 1e-4f, t1 = hit.t;
        int ha = 0;
        float hs = 1.0f;
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            float inv = (fabsf(dl[k]) > 1e-8f) ? (1.0f / dl[k]) : 1e8f;
            float a = (-hlf[k] - ol[k]) * inv;
            float z = ( hlf[k] - ol[k]) * inv;
            float lo = (a < z) ? a : z;
            float hi = (a < z) ? z : a;
            float sk = (a < z) ? -1.0f : 1.0f;
            if (lo > t0) { t0 = lo; ha = k; hs = sk; }
            if (hi < t1) { t1 = hi; }
            if (t0 >= t1) { ok = false; break; }
        }
        if (ok && t0 > 1e-4f && t0 < hit.t) {
            float nl[3] = {0.0f, 0.0f, 0.0f};
            nl[ha] = hs;
            hit.t = t0;
            hit.normal = make_f3(nl[0] * cy - nl[2] * sy, nl[1], nl[0] * sy + nl[2] * cy);
            hit.mat = load_mat(bp + 8);
            hit.light_idx = -1;
            hit.found = true;
        }
    }

    // 3. Spheres
    for (int si = 0; si < num_spheres; ++si) {
        const float* sp = spheres + si * 15;
        float3 ctr = make_f3(sp[0], sp[1], sp[2]);
        float rad = sp[3];
        float3 oc = f3_sub(o, ctr);
        float b = f3_dot(oc, d);
        float c = f3_dot(oc, oc) - rad * rad;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float sd = sqrtf(disc);
            float t = -b - sd;
            if (t <= 1e-4f) t = -b + sd;
            if (t > 1e-4f && t < hit.t) {
                hit.t = t;
                float3 p = f3_add(o, f3_mul(d, t));
                hit.normal = f3_norm(f3_sub(p, ctr));
                hit.mat = load_mat(sp + 4);
                hit.light_idx = -1;
                hit.found = true;
            }
        }
    }

    // 4. Rectangular Area Lights
    for (int li = 0; li < num_lights; ++li) {
        const float* lp = lights + li * 16;
        float3 crn = make_f3(lp[0], lp[1], lp[2]);
        float3 u = make_f3(lp[3], lp[4], lp[5]);
        float3 v = make_f3(lp[6], lp[7], lp[8]);
        float3 ln = make_f3(lp[9], lp[10], lp[11]);
        float denom = f3_dot(ln, d);
        if (fabsf(denom) < 1e-7f) continue;
        float t = f3_dot(f3_sub(crn, o), ln) / denom;
        if (t > 1e-4f && t < hit.t) {
            float3 p = f3_add(o, f3_mul(d, t));
            float3 rel = f3_sub(p, crn);
            float s = f3_dot(rel, u) / fmaxf(f3_dot(u, u), 1e-8f);
            float q = f3_dot(rel, v) / fmaxf(f3_dot(v, v), 1e-8f);
            if (s >= 0.0f && s <= 1.0f && q >= 0.0f && q <= 1.0f) {
                hit.t = t;
                hit.normal = (denom < 0.0f) ? ln : f3_mul(ln, -1.0f);
                hit.mat.alb = make_f3(0.0f, 0.0f, 0.0f);
                hit.mat.spec_alb = make_f3(0.0f, 0.0f, 0.0f);
                hit.mat.rough = 1.0f;
                hit.mat.spec_frac = 0.0f;
                hit.mat.emit = (denom < 0.0f) ? make_f3(lp[13], lp[14], lp[15]) : make_f3(0.0f, 0.0f, 0.0f);
                hit.light_idx = (denom < 0.0f) ? li : -1;
                hit.found = true;
            }
        }
    }

    if (hit.found) {
        hit.pos = f3_add(o, f3_mul(d, hit.t));
        if (f3_dot(hit.normal, d) > 0.0f) {
            hit.normal = f3_mul(hit.normal, -1.0f);
        }
    }
    return hit;
}

__device__ float medium_trans_gpu(float3 o, float3 d, float max_t, const float* med) {
    if (med[0] < 0.5f || med[10] <= 1e-7f) return 1.0f;
    float3 bmin = make_f3(med[1], med[2], med[3]);
    float3 bmax = make_f3(med[4], med[5], med[6]);
    float t0, t1;
    if (intersect_aabb_f(o, d, bmin, bmax, &t0, &t1)) {
        float a = fmaxf(t0, 0.0f);
        float b = fminf(t1, max_t);
        if (b > a) return expf(-med[10] * (b - a));
    }
    return 1.0f;
}

__inline__ __device__ float ggx_d_f(float ndoth, float alpha2) {
    float d = ndoth * ndoth * (alpha2 - 1.0f) + 1.0f;
    return alpha2 / fmaxf(3.14159265f * d * d, 1e-8f);
}

__inline__ __device__ float ggx_g1_f(float ndotv, float alpha2) {
    float s = sqrtf(fmaxf(alpha2 + (1.0f - alpha2) * ndotv * ndotv, 1e-8f));
    return (2.0f * ndotv) / fmaxf(ndotv + s, 1e-6f);
}

__device__ void eval_bsdf_cos_pdf_gpu(
    const GpuMat* mat, float3 n, float3 wo, float3 wi,
    float3* fc_out, float* pdf_out
) {
    float ndotwi = fmaxf(f3_dot(n, wi), 0.0f);
    float ndotwo = fmaxf(f3_dot(n, wo), 1e-4f);
    if (ndotwi <= 0.0f) {
        *fc_out = make_f3(0.0f, 0.0f, 0.0f);
        *pdf_out = 0.0f;
        return;
    }
    float w_d = 1.0f - mat->spec_frac;
    float w_s = mat->spec_frac;
    float inv_pi = 0.318309886f;
    float pdf_diff = ndotwi * inv_pi;
    float3 fc = f3_mul(mat->alb, w_d * pdf_diff);
    float pdf = w_d * pdf_diff;

    if (w_s > 1e-5f) {
        float3 h = f3_norm(f3_add(wo, wi));
        float ndoth = fmaxf(f3_dot(n, h), 0.0f);
        float wodoth = fmaxf(f3_dot(wo, h), 1e-4f);
        float widoth = fmaxf(f3_dot(wi, h), 0.0f);
        float alpha = fminf(fmaxf(mat->rough * mat->rough, 0.02f), 1.0f);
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

__device__ bool sample_bsdf_gpu(
    const GpuMat* mat, float3 n, float3 wo, unsigned long long* rng,
    float3* wi_out, float* pdf_out, float3* weight_out
) {
    float3 tx, bx;
    onb_n(n, &tx, &bx);
    float u0 = rng_f32(rng);
    float u1 = rng_f32(rng);
    float u2 = rng_f32(rng);
    float phi = 6.283185307f * u2;
    float sp, cp;
    sincosf(phi, &sp, &cp);

    float3 wi;
    if (u0 < mat->spec_frac) {
        float alpha = fminf(fmaxf(mat->rough * mat->rough, 0.02f), 1.0f);
        float alpha2 = alpha * alpha;
        float cos2 = (1.0f - u1) / fmaxf(1.0f + (alpha2 - 1.0f) * u1, 1e-6f);
        float cos_t = sqrtf(fmaxf(cos2, 0.0f));
        float sin_t = sqrtf(fmaxf(1.0f - cos2, 0.0f));
        float3 h = f3_norm(f3_add(f3_add(f3_mul(tx, sin_t * cp), f3_mul(bx, sin_t * sp)), f3_mul(n, cos_t)));
        wi = f3_sub(f3_mul(h, 2.0f * f3_dot(wo, h)), wo);
    } else {
        float r = sqrtf(u1);
        float z = sqrtf(fmaxf(1.0f - u1, 0.0f));
        wi = f3_add(f3_add(f3_mul(tx, r * cp), f3_mul(bx, r * sp)), f3_mul(n, z));
    }
    if (f3_dot(n, wi) <= 1e-5f) return false;

    float3 fc;
    float pdf;
    eval_bsdf_cos_pdf_gpu(mat, n, wo, wi, &fc, &pdf);
    if (pdf <= 1e-7f) return false;
    *wi_out = wi;
    *pdf_out = pdf;
    *weight_out = f3_mul(fc, 1.0f / pdf);
    return true;
}

__inline__ __device__ float hg_phase_f(float cos_t, float g) {
    if (fabsf(g) < 1e-5f) return 0.07957747f;
    float g2 = g * g;
    float den = fmaxf(1.0f + g2 - 2.0f * g * cos_t, 1e-5f);
    return 0.07957747f * (1.0f - g2) / (den * sqrtf(den));
}

__device__ void sample_hg_gpu(float3 dir_in, float g, unsigned long long* rng, float3* wi_out, float* pdf_out) {
    float u1 = rng_f32(rng);
    float u2 = rng_f32(rng);
    float cos_t;
    if (fabsf(g) < 1e-4f) {
        cos_t = 1.0f - 2.0f * u1;
    } else {
        float sq = (1.0f - g * g) / (1.0f - g + 2.0f * g * u1);
        cos_t = fminf(fmaxf((1.0f + g * g - sq * sq) / (2.0f * g), -1.0f), 1.0f);
    }
    float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
    float phi = 6.283185307f * u2;
    float sp, cp;
    sincosf(phi, &sp, &cp);
    float3 tx, bx;
    onb_n(dir_in, &tx, &bx);
    *wi_out = f3_norm(f3_add(f3_add(f3_mul(tx, sin_t * cp), f3_mul(bx, sin_t * sp)), f3_mul(dir_in, cos_t)));
    *pdf_out = hg_phase_f(cos_t, g);
}

__device__ float3 sample_nee_gpu(
    float3 x, bool is_surf, float3 n, float3 wo, const GpuMat* mat,
    unsigned long long* rng,
    const float* walls, const float* boxes, int num_boxes,
    const float* spheres, int num_spheres,
    const float* lights, int num_lights, const float* med
) {
    if (num_lights <= 0) return make_f3(0.0f, 0.0f, 0.0f);
    int li = min((int)(rng_f32(rng) * (float)num_lights), num_lights - 1);
    const float* lp = lights + li * 16;
    float3 crn = make_f3(lp[0], lp[1], lp[2]);
    float3 u = make_f3(lp[3], lp[4], lp[5]);
    float3 v = make_f3(lp[6], lp[7], lp[8]);
    float3 ln = make_f3(lp[9], lp[10], lp[11]);
    float area = lp[12];
    float3 lemit = make_f3(lp[13], lp[14], lp[15]);

    float3 y = f3_add(crn, f3_add(f3_mul(u, rng_f32(rng)), f3_mul(v, rng_f32(rng))));
    float3 tol = f3_sub(y, x);
    float dist2 = fmaxf(f3_dot(tol, tol), 1e-8f);
    float dist = sqrtf(dist2);
    float3 wi = f3_mul(tol, 1.0f / dist);
    float cos_l = f3_dot(ln, f3_mul(wi, -1.0f));
    if (cos_l <= 1e-5f) return make_f3(0.0f, 0.0f, 0.0f);
    if (is_surf && f3_dot(n, wi) <= 1e-5f) return make_f3(0.0f, 0.0f, 0.0f);

    float pdf_l = fmaxf(dist2 / ((float)num_lights * area * cos_l), 1e-7f);
    float3 orig = is_surf ? f3_add(x, f3_mul(n, 2e-4f)) : f3_add(x, f3_mul(wi, 2e-4f));

    GpuHit sh = intersect_scene_gpu(orig, wi, dist, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights);
    if (sh.found && sh.light_idx != li && sh.t < dist - 2e-4f) {
        return make_f3(0.0f, 0.0f, 0.0f);
    }

    float t_med = medium_trans_gpu(orig, wi, dist, med);
    float3 bsdf_val;
    float pdf_bsdf;
    if (is_surf) {
        eval_bsdf_cos_pdf_gpu(mat, n, wo, wi, &bsdf_val, &pdf_bsdf);
    } else {
        float ph = hg_phase_f(f3_dot(f3_mul(wo, -1.0f), wi), med[11]);
        float inv_st = 1.0f / fmaxf(med[10], 1e-6f);
        bsdf_val = make_f3(med[7] * inv_st * ph, med[8] * inv_st * ph, med[9] * inv_st * ph);
        pdf_bsdf = ph;
    }
    if (pdf_bsdf <= 0.0f) return make_f3(0.0f, 0.0f, 0.0f);
    float w_mis = (pdf_l * pdf_l) / (pdf_l * pdf_l + pdf_bsdf * pdf_bsdf);
    return f3_mul(f3_had(bsdf_val, lemit), (w_mis * t_med) / pdf_l);
}

__inline__ __device__ void write_query_soa(
    float* q_geom, float* q_thru, int q_stride, int pix,
    float3 pos, float3 wo, float3 normal, float3 alb, float rough, float is_med, float3 thru
) {
    q_geom[0  * q_stride + pix] = pos.x;
    q_geom[1  * q_stride + pix] = pos.y;
    q_geom[2  * q_stride + pix] = pos.z;
    q_geom[3  * q_stride + pix] = wo.x;
    q_geom[4  * q_stride + pix] = wo.y;
    q_geom[5  * q_stride + pix] = wo.z;
    q_geom[6  * q_stride + pix] = normal.x;
    q_geom[7  * q_stride + pix] = normal.y;
    q_geom[8  * q_stride + pix] = normal.z;
    q_geom[9  * q_stride + pix] = alb.x;
    q_geom[10 * q_stride + pix] = alb.y;
    q_geom[11 * q_stride + pix] = alb.z;
    q_geom[12 * q_stride + pix] = rough;
    q_geom[13 * q_stride + pix] = is_med;
    q_geom[14 * q_stride + pix] = (is_med > 0.5f) ? 0.5f : fabsf(f3_dot(normal, wo));
    q_geom[15 * q_stride + pix] = 1.0f;
    q_thru[0 * q_stride + pix] = thru.x;
    q_thru[1 * q_stride + pix] = thru.y;
    q_thru[2 * q_stride + pix] = thru.z;
}

__inline__ __device__ float3 eff_cache_albedo(const GpuMat* mat) {
    float wd = 1.0f - mat->spec_frac;
    float ws = mat->spec_frac;
    return make_f3(
        wd * mat->alb.x + ws * mat->spec_alb.x,
        wd * mat->alb.y + ws * mat->spec_alb.y,
        wd * mat->alb.z + ws * mat->spec_alb.z
    );
}

// Pure multi-bounce unbiased Monte Carlo path tracer
extern "C" __global__ void mc_pure_render_kernel(
    const float* __restrict__ walls,
    const float* __restrict__ boxes, int num_boxes,
    const float* __restrict__ spheres, int num_spheres,
    const float* __restrict__ lights, int num_lights,
    const float* __restrict__ med,
    float cam_px, float cam_py, float cam_pz,
    float fwd_x, float fwd_y, float fwd_z,
    float right_x, float right_y, float right_z,
    float up_x, float up_y, float up_z,
    float* __restrict__ hdr_out,
    int W, int H, int spp, int max_bounces, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pix = W * H;
    if (pix >= total_pix) return;

    int x = pix % W;
    int y = pix / W;
    unsigned long long rng;
    pcg_init(seed, (unsigned long long)pix + 1ULL, &rng);

    float3 c_pos = make_f3(cam_px, cam_py, cam_pz);
    float3 c_fwd = make_f3(fwd_x, fwd_y, fwd_z);
    float3 c_rgt = make_f3(right_x, right_y, right_z);
    float3 c_up  = make_f3(up_x, up_y, up_z);
    float3 acc = make_f3(0.0f, 0.0f, 0.0f);

    for (int s = 0; s < spp; ++s) {
        float u = (((float)x + rng_f32(&rng)) / (float)W) * 2.0f - 1.0f;
        float v = 1.0f - (((float)y + rng_f32(&rng)) / (float)H) * 2.0f;
        float3 o = c_pos;
        float3 d = f3_norm(f3_add(c_fwd, f3_add(f3_mul(c_rgt, u), f3_mul(c_up, v))));
        float3 thru = make_f3(1.0f, 1.0f, 1.0f);
        float prev_pdf = 0.0f;
        bool prev_spec_only = true;

        for (int bounce = 0; bounce < max_bounces; ++bounce) {
            GpuHit hit = intersect_scene_gpu(o, d, 1e20f, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights);
            float t_surf = hit.found ? hit.t : 1e20f;

            bool scat_med = false;
            if (med[0] > 0.5f && med[10] > 1e-6f) {
                float m0, m1;
                float3 bmin = make_f3(med[1], med[2], med[3]);
                float3 bmax = make_f3(med[4], med[5], med[6]);
                if (intersect_aabb_f(o, d, bmin, bmax, &m0, &m1)) {
                    float a = fmaxf(m0, 0.0f);
                    float b = fminf(m1, t_surf);
                    if (b > a) {
                        float span = b - a;
                        float t_free = -logf(fmaxf(rng_f32(&rng), 1e-7f)) / med[10];
                        if (t_free < span) {
                            float3 ps = f3_add(o, f3_mul(d, a + t_free));
                            float3 wo = f3_mul(d, -1.0f);
                            if (num_lights > 0) {
                                float3 dl = sample_nee_gpu(ps, false, wo, wo, nullptr, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med);
                                acc = f3_add(acc, f3_had(thru, dl));
                            }
                            float inv_st = 1.0f / med[10];
                            thru = f3_had(thru, make_f3(med[7] * inv_st, med[8] * inv_st, med[9] * inv_st));
                            float3 nd;
                            float ph;
                            sample_hg_gpu(d, med[11], &rng, &nd, &ph);
                            o = ps; d = nd; prev_pdf = ph; prev_spec_only = false; scat_med = true;
                        } else {
                            thru = f3_mul(thru, expf(-med[10] * span));
                        }
                    }
                }
            }

            if (!scat_med) {
                if (!hit.found) break;
                float ems = hit.mat.emit.x + hit.mat.emit.y + hit.mat.emit.z;
                if (ems > 0.0f) {
                    float w_mis = 1.0f;
                    if (bounce > 0 && num_lights > 0 && !prev_spec_only && hit.light_idx >= 0) {
                        const float* lp = lights + hit.light_idx * 16;
                        float3 ln = make_f3(lp[9], lp[10], lp[11]);
                        float cos_l = fmaxf(f3_dot(ln, f3_mul(d, -1.0f)), 1e-5f);
                        float pdf_l = (hit.t * hit.t) / ((float)num_lights * lp[12] * cos_l);
                        w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + pdf_l * pdf_l, 1e-12f);
                    }
                    acc = f3_add(acc, f3_had(thru, f3_mul(hit.mat.emit, w_mis)));
                    if (hit.light_idx >= 0) break;
                }

                float3 wo = f3_mul(d, -1.0f);
                if (num_lights > 0) {
                    float3 dl = sample_nee_gpu(hit.pos, true, hit.normal, wo, &hit.mat, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med);
                    acc = f3_add(acc, f3_had(thru, dl));
                }

                float3 wi, bw;
                float pdf_b;
                if (!sample_bsdf_gpu(&hit.mat, hit.normal, wo, &rng, &wi, &pdf_b, &bw)) break;
                thru = f3_had(thru, bw);
                o = f3_add(hit.pos, f3_mul(hit.normal, 2e-4f));
                d = wi; prev_pdf = pdf_b; prev_spec_only = false;
            }

            if (bounce >= 2) {
                float ps = fminf(fmaxf(fmaxf(thru.x, fmaxf(thru.y, thru.z)), 0.05f), 0.96f);
                if (rng_f32(&rng) > ps) break;
                thru = f3_mul(thru, 1.0f / ps);
            }
        }
    }

    float inv_s = 1.0f / (float)max(spp, 1);
    hdr_out[pix * 3 + 0] = acc.x * inv_s;
    hdr_out[pix * 3 + 1] = acc.y * inv_s;
    hdr_out[pix * 3 + 2] = acc.z * inv_s;
}

// Short primary + 1-bounce trace emitting termination vertex for coalesced NRC inference.
// If `accumulate_pass == 0`, overwrites hdr_out; otherwise adds `acc / spp_total` cleanly!
extern "C" __global__ void mc_nrc_short_trace_kernel(
    const float* __restrict__ walls,
    const float* __restrict__ boxes, int num_boxes,
    const float* __restrict__ spheres, int num_spheres,
    const float* __restrict__ lights, int num_lights,
    const float* __restrict__ med,
    float cam_px, float cam_py, float cam_pz,
    float fwd_x, float fwd_y, float fwd_z,
    float right_x, float right_y, float right_z,
    float up_x, float up_y, float up_z,
    float* __restrict__ hdr_out,
    float* __restrict__ q_geom,   // (QUERY_STRIDE, total_pix) SoA
    float* __restrict__ q_thru,   // (3, total_pix) SoA
    int W, int H, int pass_idx, int spp_total, int max_short_bounces, int cache_indirect, unsigned long long seed
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pix = W * H;
    if (pix >= total_pix) return;

    q_geom[15 * total_pix + pix] = 0.0f;

    unsigned long long rng;
    pcg_init(seed + (unsigned long long)pass_idx * 977777ULL, (unsigned long long)pix + 1ULL, &rng);

    int x = pix % W;
    int y = pix / W;
    float3 c_pos = make_f3(cam_px, cam_py, cam_pz);
    float3 c_fwd = make_f3(fwd_x, fwd_y, fwd_z);
    float3 c_rgt = make_f3(right_x, right_y, right_z);
    float3 c_up  = make_f3(up_x, up_y, up_z);

    float u = (((float)x + rng_f32(&rng)) / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - (((float)y + rng_f32(&rng)) / (float)H) * 2.0f;
    float3 o = c_pos;
    float3 d = f3_norm(f3_add(c_fwd, f3_add(f3_mul(c_rgt, u), f3_mul(c_up, v))));

    float3 acc = make_f3(0.0f, 0.0f, 0.0f);
    float3 thru = make_f3(1.0f, 1.0f, 1.0f);
    float prev_pdf = 0.0f;
    bool prev_spec_only = true;
    float inv_s = 1.0f / (float)max(spp_total, 1);

    for (int bounce = 0; bounce <= max_short_bounces + 1; ++bounce) {
        GpuHit hit = intersect_scene_gpu(o, d, 1e20f, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights);
        float t_surf = hit.found ? hit.t : 1e20f;

        bool scat_med = false;
        if (med[0] > 0.5f && med[10] > 1e-6f) {
            float m0, m1;
            float3 bmin = make_f3(med[1], med[2], med[3]);
            float3 bmax = make_f3(med[4], med[5], med[6]);
            if (intersect_aabb_f(o, d, bmin, bmax, &m0, &m1)) {
                float a = fmaxf(m0, 0.0f);
                float b = fminf(m1, t_surf);
                if (b > a) {
                    float span = b - a;
                    float t_free = -logf(fmaxf(rng_f32(&rng), 1e-7f)) / med[10];
                    if (t_free < span) {
                        float3 ps = f3_add(o, f3_mul(d, a + t_free));
                        float3 wo = f3_mul(d, -1.0f);
                        float inv_st = 1.0f / med[10];
                        float3 med_alb = make_f3(med[7] * inv_st, med[8] * inv_st, med[9] * inv_st);
                        if (bounce >= max_short_bounces) {
                            if (cache_indirect && num_lights > 0) {
                                float3 dl = sample_nee_gpu(ps, false, wo, wo, nullptr, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med);
                                acc = f3_add(acc, f3_had(thru, dl));
                            }
                            write_query_soa(q_geom, q_thru, total_pix, pix, ps, wo, make_f3(0.0f, 0.0f, 0.0f), med_alb, 1.0f - fabsf(med[11]), 1.0f, f3_mul(thru, inv_s));
                            break;
                        }
                        if (num_lights > 0) {
                            float3 dl = sample_nee_gpu(ps, false, wo, wo, nullptr, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med);
                            acc = f3_add(acc, f3_had(thru, dl));
                        }
                        thru = f3_had(thru, med_alb);
                        float3 nd;
                        float ph;
                        sample_hg_gpu(d, med[11], &rng, &nd, &ph);
                        o = ps; d = nd; prev_pdf = ph; prev_spec_only = false; scat_med = true;
                    } else {
                        thru = f3_mul(thru, expf(-med[10] * span));
                    }
                }
            }
        }

        if (!scat_med) {
            if (!hit.found) break;
            float ems = hit.mat.emit.x + hit.mat.emit.y + hit.mat.emit.z;
            if (ems > 0.0f) {
                float w_mis = 1.0f;
                if (bounce > 0 && num_lights > 0 && !prev_spec_only && hit.light_idx >= 0) {
                    const float* lp = lights + hit.light_idx * 16;
                    float3 ln = make_f3(lp[9], lp[10], lp[11]);
                    float cos_l = fmaxf(f3_dot(ln, f3_mul(d, -1.0f)), 1e-5f);
                    float pdf_l = (hit.t * hit.t) / ((float)num_lights * lp[12] * cos_l);
                    w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + pdf_l * pdf_l, 1e-12f);
                }
                acc = f3_add(acc, f3_had(thru, f3_mul(hit.mat.emit, w_mis)));
                if (hit.light_idx >= 0) break;
            }

            float3 wo = f3_mul(d, -1.0f);
            bool is_mirror_glossy = (hit.mat.spec_frac > 0.30f && hit.mat.rough < 0.30f);
            bool terminate_here = (bounce >= max_short_bounces);
            if (is_mirror_glossy && bounce <= max_short_bounces) {
                terminate_here = false;
            }
            if (terminate_here || bounce >= max_short_bounces + 1) {
                if (cache_indirect && num_lights > 0) {
                    float3 dl = sample_nee_gpu(hit.pos, true, hit.normal, wo, &hit.mat, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med);
                    acc = f3_add(acc, f3_had(thru, dl));
                }
                float3 eff_alb = eff_cache_albedo(&hit.mat);
                write_query_soa(q_geom, q_thru, total_pix, pix, hit.pos, wo, hit.normal, eff_alb, hit.mat.rough, 0.0f, f3_mul(thru, inv_s));
                break;
            }

            if (num_lights > 0) {
                float3 dl = sample_nee_gpu(hit.pos, true, hit.normal, wo, &hit.mat, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med);
                acc = f3_add(acc, f3_had(thru, dl));
            }
            float3 wi, bw;
            float pdf_b;
            if (!sample_bsdf_gpu(&hit.mat, hit.normal, wo, &rng, &wi, &pdf_b, &bw)) break;
            thru = f3_had(thru, bw);
            o = f3_add(hit.pos, f3_mul(hit.normal, 2e-4f));
            d = wi; prev_pdf = pdf_b; prev_spec_only = false;
        }
    }

    if (pass_idx == 0) {
        hdr_out[pix * 3 + 0] = acc.x * inv_s;
        hdr_out[pix * 3 + 1] = acc.y * inv_s;
        hdr_out[pix * 3 + 2] = acc.z * inv_s;
    } else {
        hdr_out[pix * 3 + 0] += acc.x * inv_s;
        hdr_out[pix * 3 + 1] += acc.y * inv_s;
        hdr_out[pix * 3 + 2] += acc.z * inv_s;
    }
}

// Trace online self-training 3-bounce suffix trajectories starting from screen-distributed + secondary hits.
extern "C" __global__ void mc_collect_train_paths_kernel(
    const float* __restrict__ walls,
    const float* __restrict__ boxes, int num_boxes,
    const float* __restrict__ spheres, int num_spheres,
    const float* __restrict__ lights, int num_lights,
    const float* __restrict__ med,
    float cam_px, float cam_py, float cam_pz,
    float fwd_x, float fwd_y, float fwd_z,
    float right_x, float right_y, float right_z,
    float up_x, float up_y, float up_z,
    float* __restrict__ step_geom,     // (M_rays * MAX_TRAIN_DEPTH, QUERY_STRIDE)
    float* __restrict__ step_direct_w, // (M_rays * MAX_TRAIN_DEPTH, 6) -> direct(3), step_w(3)
    float* __restrict__ tail_geom,     // (M_rays, QUERY_STRIDE)
    int M_rays, int cache_indirect, unsigned long long seed
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M_rays) return;

    unsigned long long rng;
    pcg_init(seed, (unsigned long long)r + 1ULL, &rng);

    for (int k = 0; k < MAX_TRAIN_DEPTH; ++k) {
        step_geom[(r * MAX_TRAIN_DEPTH + k) * QUERY_STRIDE + 15] = 0.0f;
        for (int j = 0; j < 6; ++j) step_direct_w[(r * MAX_TRAIN_DEPTH + k) * 6 + j] = 0.0f;
    }
    tail_geom[r * QUERY_STRIDE + 15] = 0.0f;

    float3 c_pos = make_f3(cam_px, cam_py, cam_pz);
    float3 c_fwd = make_f3(fwd_x, fwd_y, fwd_z);
    float3 c_rgt = make_f3(right_x, right_y, right_z);
    float3 c_up  = make_f3(up_x, up_y, up_z);

    float u = rng_f32(&rng) * 2.0f - 1.0f;
    float v = 1.0f - rng_f32(&rng) * 2.0f;
    float3 o = c_pos;
    float3 d = f3_norm(f3_add(c_fwd, f3_add(f3_mul(c_rgt, u), f3_mul(c_up, v))));

    // Skip bounce 0 half the time (start at secondary hit) so training covers deep indirect distribution
    int start_offset = (r & 1);
    float prev_pdf = 0.0f;
    float prev_seg_t = 1.0f;
    int rec_k = 0;

    for (int bounce = 0; bounce < start_offset + MAX_TRAIN_DEPTH + 1; ++bounce) {
        GpuHit hit = intersect_scene_gpu(o, d, 1e20f, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights);
        float t_surf = hit.found ? hit.t : 1e20f;

        bool scat_med = false;
        float seg_trans = 1.0f;
        float3 v_pos, v_wo, v_n, v_alb, step_w, direct_k;
        float v_rough = 1.0f, v_is_med = 0.0f;
        bool valid_v = false;
        float3 next_o, next_d;
        float next_pdf = 0.0f;
        bool can_continue = false;

        if (med[0] > 0.5f && med[10] > 1e-6f) {
            float m0, m1;
            float3 bmin = make_f3(med[1], med[2], med[3]);
            float3 bmax = make_f3(med[4], med[5], med[6]);
            if (intersect_aabb_f(o, d, bmin, bmax, &m0, &m1)) {
                float a = fmaxf(m0, 0.0f);
                float b = fminf(m1, t_surf);
                if (b > a) {
                    float span = b - a;
                    float t_free = -logf(fmaxf(rng_f32(&rng), 1e-7f)) / med[10];
                    if (t_free < span) {
                        v_pos = f3_add(o, f3_mul(d, a + t_free));
                        v_wo = f3_mul(d, -1.0f);
                        v_n = make_f3(0.0f, 0.0f, 0.0f);
                        float inv_st = 1.0f / med[10];
                        v_alb = make_f3(med[7] * inv_st, med[8] * inv_st, med[9] * inv_st);
                        v_rough = 1.0f - fabsf(med[11]);
                        v_is_med = 1.0f;
                        valid_v = true;
                        direct_k = (num_lights > 0)
                            ? sample_nee_gpu(v_pos, false, v_wo, v_wo, nullptr, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med)
                            : make_f3(0.0f, 0.0f, 0.0f);
                        if (cache_indirect && rec_k > 0) {
                            int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                            float3 sw = make_f3(step_direct_w[prev_idx * 6 + 3], step_direct_w[prev_idx * 6 + 4], step_direct_w[prev_idx * 6 + 5]);
                            float3 c_ind = f3_had(sw, direct_k);
                            step_direct_w[prev_idx * 6 + 0] += c_ind.x;
                            step_direct_w[prev_idx * 6 + 1] += c_ind.y;
                            step_direct_w[prev_idx * 6 + 2] += c_ind.z;
                            direct_k = make_f3(0.0f, 0.0f, 0.0f);
                        }
                        step_w = v_alb;
                        sample_hg_gpu(d, med[11], &rng, &next_d, &next_pdf);
                        next_o = v_pos;
                        can_continue = true;
                        scat_med = true;
                    } else {
                        seg_trans = expf(-med[10] * span);
                    }
                }
            }
        }

        if (!scat_med) {
            if (rec_k > 0 && seg_trans != 1.0f) {
                int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                step_direct_w[prev_idx * 6 + 3] *= seg_trans;
                step_direct_w[prev_idx * 6 + 4] *= seg_trans;
                step_direct_w[prev_idx * 6 + 5] *= seg_trans;
            }
            if (!hit.found) break;
            if (hit.light_idx >= 0) {
                if (rec_k > 0) {
                    int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                    const float* lp = lights + hit.light_idx * 16;
                    float3 ln = make_f3(lp[9], lp[10], lp[11]);
                    float cos_l = fmaxf(f3_dot(ln, f3_mul(d, -1.0f)), 1e-5f);
                    float pdf_l = (hit.t * hit.t) / ((float)num_lights * lp[12] * cos_l);
                    float w_mis = (prev_pdf * prev_pdf) / fmaxf(prev_pdf * prev_pdf + pdf_l * pdf_l, 1e-12f);
                    float3 sw = make_f3(step_direct_w[prev_idx * 6 + 3], step_direct_w[prev_idx * 6 + 4], step_direct_w[prev_idx * 6 + 5]);
                    float3 contrib = f3_had(sw, f3_mul(hit.mat.emit, w_mis));
                    step_direct_w[prev_idx * 6 + 0] += contrib.x;
                    step_direct_w[prev_idx * 6 + 1] += contrib.y;
                    step_direct_w[prev_idx * 6 + 2] += contrib.z;
                    step_direct_w[prev_idx * 6 + 3] = 0.0f;
                    step_direct_w[prev_idx * 6 + 4] = 0.0f;
                    step_direct_w[prev_idx * 6 + 5] = 0.0f;
                }
                break;
            }
            if (rec_k > 0) {
                float ems = hit.mat.emit.x + hit.mat.emit.y + hit.mat.emit.z;
                if (ems > 0.0f) {
                    int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                    float3 sw = make_f3(step_direct_w[prev_idx * 6 + 3], step_direct_w[prev_idx * 6 + 4], step_direct_w[prev_idx * 6 + 5]);
                    float3 contrib = f3_had(sw, hit.mat.emit);
                    step_direct_w[prev_idx * 6 + 0] += contrib.x;
                    step_direct_w[prev_idx * 6 + 1] += contrib.y;
                    step_direct_w[prev_idx * 6 + 2] += contrib.z;
                }
            }

            v_pos = hit.pos;
            v_wo = f3_mul(d, -1.0f);
            v_n = hit.normal;
            v_alb = eff_cache_albedo(&hit.mat);
            v_rough = hit.mat.rough;
            v_is_med = 0.0f;
            valid_v = true;

            direct_k = (num_lights > 0)
                ? sample_nee_gpu(hit.pos, true, hit.normal, v_wo, &hit.mat, &rng, walls, boxes, num_boxes, spheres, num_spheres, lights, num_lights, med)
                : make_f3(0.0f, 0.0f, 0.0f);
            if (cache_indirect && rec_k > 0) {
                int prev_idx = r * MAX_TRAIN_DEPTH + (rec_k - 1);
                float3 sw = make_f3(step_direct_w[prev_idx * 6 + 3], step_direct_w[prev_idx * 6 + 4], step_direct_w[prev_idx * 6 + 5]);
                float3 c_ind = f3_had(sw, direct_k);
                step_direct_w[prev_idx * 6 + 0] += c_ind.x;
                step_direct_w[prev_idx * 6 + 1] += c_ind.y;
                step_direct_w[prev_idx * 6 + 2] += c_ind.z;
                direct_k = make_f3(0.0f, 0.0f, 0.0f);
            }
            can_continue = sample_bsdf_gpu(&hit.mat, hit.normal, v_wo, &rng, &next_d, &next_pdf, &step_w);
            next_o = f3_add(hit.pos, f3_mul(hit.normal, 2e-4f));
        }
        (void)prev_seg_t;

        if (!valid_v) break;

        if (bounce >= start_offset) {
            if (rec_k < MAX_TRAIN_DEPTH) {
                int idx = r * MAX_TRAIN_DEPTH + rec_k;
                float* g = step_geom + idx * QUERY_STRIDE;
                g[0] = v_pos.x; g[1] = v_pos.y; g[2] = v_pos.z;
                g[3] = v_wo.x;  g[4] = v_wo.y;  g[5] = v_wo.z;
                g[6] = v_n.x;   g[7] = v_n.y;   g[8] = v_n.z;
                g[9] = v_alb.x; g[10] = v_alb.y; g[11] = v_alb.z;
                g[12] = v_rough; g[13] = v_is_med;
                g[14] = v_is_med > 0.5f ? 0.5f : fabsf(f3_dot(v_n, v_wo));
                g[15] = 1.0f;
                float3 d_write = cache_indirect ? make_f3(0.0f, 0.0f, 0.0f) : direct_k;
                step_direct_w[idx * 6 + 0] = d_write.x;
                step_direct_w[idx * 6 + 1] = d_write.y;
                step_direct_w[idx * 6 + 2] = d_write.z;
                step_direct_w[idx * 6 + 3] = can_continue ? step_w.x : 0.0f;
                step_direct_w[idx * 6 + 4] = can_continue ? step_w.y : 0.0f;
                step_direct_w[idx * 6 + 5] = can_continue ? step_w.z : 0.0f;
                rec_k += 1;
            } else {
                // Tail bootstrap vertex (exclude tail's direct NEE if not light; C_ema predicts L_scat)
                float* g = tail_geom + r * QUERY_STRIDE;
                g[0] = v_pos.x; g[1] = v_pos.y; g[2] = v_pos.z;
                g[3] = v_wo.x;  g[4] = v_wo.y;  g[5] = v_wo.z;
                g[6] = v_n.x;   g[7] = v_n.y;   g[8] = v_n.z;
                g[9] = v_alb.x; g[10] = v_alb.y; g[11] = v_alb.z;
                g[12] = v_rough; g[13] = v_is_med;
                g[14] = v_is_med > 0.5f ? 0.5f : fabsf(f3_dot(v_n, v_wo));
                g[15] = 1.0f;
                break;
            }
        }

        if (!can_continue) break;
        o = next_o;
        d = next_d;
        prev_pdf = next_pdf;
    }
}
