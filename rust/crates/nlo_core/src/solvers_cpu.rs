//! From-scratch CPU radiative transfer solvers: SI, OverRelaxed, Anderson(m=5), BiCGSTAB, GMRES, FGMRES.

use crate::nlom::UfnoWeights;
use crate::scene::SceneFields;
use crate::transport_cpu::CpuTransport;
use crate::ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct SolveResult {
    pub radiance: Vec<f32>,
    pub sweeps: usize,
    pub rel_residual: f32,
    pub elapsed_ms: f64,
    pub history_rel_res: Vec<f32>,
}

#[inline]
pub fn vec_norm(x: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for &v in x {
        let f = v as f64;
        sum += f * f;
    }
    sum.sqrt() as f32
}

#[inline]
pub fn vec_dot(a: &[f32], b: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += (x as f64) * (y as f64);
    }
    sum
}

pub fn compute_rel_residual(
    engine: &CpuTransport,
    rad: &[f32],
    scene: &SceneFields,
    q_norm: Option<f32>,
) -> (f32, Vec<f32>) {
    let qn = q_norm.unwrap_or_else(|| vec_norm(&engine.primary_emission(scene)) + 1e-8);
    let mut g = vec![0.0f32; rad.len()];
    engine.step_source_iteration(rad, scene, &mut g);
    let mut res = vec![0.0f32; rad.len()];
    for i in 0..rad.len() {
        res[i] = g[i] - rad[i];
    }
    (vec_norm(&res) / qn, res)
}

pub fn solve_source_iteration(
    engine: &CpuTransport,
    scene: &SceneFields,
    max_sweeps: usize,
    tol: Option<f32>,
) -> SolveResult {
    let n = engine.num_dirs * scene.channels * scene.height * scene.width;
    let mut rad = vec![0.0f32; n];
    let mut nxt = vec![0.0f32; n];
    let mut history = Vec::with_capacity(max_sweeps);
    let mut norm_ref: Option<f32> = None;
    let t0 = Instant::now();
    let mut sweeps = 0usize;

    for _ in 0..max_sweeps {
        engine.step_source_iteration(&rad, scene, &mut nxt);
        sweeps += 1;
        let qn = *norm_ref.get_or_insert_with(|| vec_norm(&nxt) + 1e-8);
        let mut diff_sq = 0.0f64;
        for i in 0..n {
            let d = (nxt[i] - rad[i]) as f64;
            diff_sq += d * d;
        }
        let rel = (diff_sq.sqrt() as f32) / qn;
        history.push(rel);
        core::mem::swap(&mut rad, &mut nxt);
        if let Some(t) = tol {
            if rel < t {
                break;
            }
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (final_rel, _) = compute_rel_residual(engine, &rad, scene, norm_ref);
    SolveResult { radiance: rad, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: history }
}

/// Small linear system solve via Gaussian elimination with partial pivoting (f64).
fn solve_linear_f64(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let m = b.len();
    for i in 0..m {
        let mut piv = i;
        let mut best = a[i][i].abs();
        for r in (i + 1)..m {
            if a[r][i].abs() > best {
                best = a[r][i].abs();
                piv = r;
            }
        }
        if piv != i {
            a.swap(i, piv);
            b.swap(i, piv);
        }
        let diag = if a[i][i].abs() < 1e-18 { 1e-18 } else { a[i][i] };
        for r in (i + 1)..m {
            let f = a[r][i] / diag;
            for c in i..m {
                a[r][c] -= f * a[i][c];
            }
            b[r] -= f * b[i];
        }
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut s = b[i];
        for c in (i + 1)..m {
            s -= a[i][c] * x[c];
        }
        let diag = if a[i][i].abs() < 1e-18 { 1e-18 } else { a[i][i] };
        x[i] = s / diag;
    }
    x
}

pub fn solve_anderson(
    engine: &CpuTransport,
    scene: &SceneFields,
    history_m: usize,
    max_sweeps: usize,
    tol: Option<f32>,
) -> SolveResult {
    let n = engine.num_dirs * scene.channels * scene.height * scene.width;
    let mut rad = vec![0.0f32; n];
    let mut g = vec![0.0f32; n];
    let mut history_res = Vec::with_capacity(max_sweeps);
    let mut x_hist: Vec<Vec<f32>> = Vec::with_capacity(history_m);
    let mut f_hist: Vec<Vec<f32>> = Vec::with_capacity(history_m);
    let mut norm_ref: Option<f32> = None;
    let t0 = Instant::now();
    let mut sweeps = 0usize;

    for _ in 0..max_sweeps {
        engine.step_source_iteration(&rad, scene, &mut g);
        sweeps += 1;
        let qn = *norm_ref.get_or_insert_with(|| vec_norm(&g) + 1e-8);
        let mut f_curr = vec![0.0f32; n];
        for i in 0..n {
            f_curr[i] = g[i] - rad[i];
        }
        let rel = vec_norm(&f_curr) / qn;
        history_res.push(rel);
        if let Some(t) = tol {
            if rel < t {
                rad.copy_from_slice(&g);
                break;
            }
        }
        x_hist.push(rad.clone());
        f_hist.push(f_curr);
        if x_hist.len() > history_m {
            x_hist.remove(0);
            f_hist.remove(0);
        }
        let k_len = x_hist.len();
        if k_len == 1 {
            rad.copy_from_slice(&g);
        } else {
            let m_c = k_len - 1;
            let mut df = Vec::with_capacity(m_c);
            let mut dx = Vec::with_capacity(m_c);
            for i in 0..m_c {
                let mut dfi = vec![0.0f32; n];
                let mut dxi = vec![0.0f32; n];
                for p in 0..n {
                    dfi[p] = f_hist[i + 1][p] - f_hist[i][p];
                    dxi[p] = x_hist[i + 1][p] - x_hist[i][p];
                }
                df.push(dfi);
                dx.push(dxi);
            }
            let mut gram = vec![vec![0.0f64; m_c]; m_c];
            let mut rhs = vec![0.0f64; m_c];
            let last_f = &f_hist[k_len - 1];
            for i in 0..m_c {
                rhs[i] = vec_dot(&df[i], last_f);
                for j in i..m_c {
                    let v = vec_dot(&df[i], &df[j]);
                    gram[i][j] = v + if i == j { 1e-6 } else { 0.0 };
                    gram[j][i] = gram[i][j];
                }
            }
            let gamma = solve_linear_f64(gram, rhs);
            rad.copy_from_slice(&x_hist[k_len - 1]);
            for p in 0..n {
                rad[p] += last_f[p];
            }
            for i in 0..m_c {
                let g_i = gamma[i] as f32;
                for p in 0..n {
                    rad[p] -= g_i * (dx[i][p] + df[i][p]);
                }
            }
            for v in &mut rad {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (final_rel, _) = compute_rel_residual(engine, &rad, scene, norm_ref);
    SolveResult { radiance: rad, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: history_res }
}

pub trait TransportOp {
    fn vec_len(&self) -> usize;
    fn primary_emission(&self) -> Vec<f32>;
    fn apply_t_zero(&self, x: &[f32], out: &mut [f32]);
    fn rel_residual_full(&self, rad: &[f32], q_norm: f32) -> f32;
}

pub struct CpuTransportOp2D<'a> {
    pub engine: &'a CpuTransport,
    pub scene: &'a SceneFields,
    pub zero_scene: SceneFields,
}

impl<'a> CpuTransportOp2D<'a> {
    pub fn new(engine: &'a CpuTransport, scene: &'a SceneFields) -> Self {
        Self { engine, scene, zero_scene: scene.zero_emission_clone() }
    }
}

impl<'a> TransportOp for CpuTransportOp2D<'a> {
    fn vec_len(&self) -> usize {
        self.engine.num_dirs * self.scene.channels * self.scene.height * self.scene.width
    }
    fn primary_emission(&self) -> Vec<f32> {
        self.engine.primary_emission(self.scene)
    }
    fn apply_t_zero(&self, x: &[f32], out: &mut [f32]) {
        self.engine.step_source_iteration(x, &self.zero_scene, out);
    }
    fn rel_residual_full(&self, rad: &[f32], q_norm: f32) -> f32 {
        compute_rel_residual(self.engine, rad, self.scene, Some(q_norm)).0
    }
}

pub fn solve_bicgstab(
    engine: &CpuTransport,
    scene: &SceneFields,
    max_sweeps: usize,
    tol: Option<f32>,
) -> SolveResult {
    solve_bicgstab_op(&CpuTransportOp2D::new(engine, scene), max_sweeps, tol)
}

pub fn solve_bicgstab_op<O: TransportOp>(op: &O, max_sweeps: usize, tol: Option<f32>) -> SolveResult {
    let n = op.vec_len();
    let t0 = Instant::now();

    let b = op.primary_emission();
    let mut sweeps = 1usize;
    let qn = vec_norm(&b) + 1e-8;
    let mut x = b.clone();
    if sweeps >= max_sweeps {
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let final_rel = op.rel_residual_full(&x, qn);
        return SolveResult { radiance: x, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: vec![1.0] };
    }

    let mut tk = vec![0.0f32; n];
    op.apply_t_zero(&x, &mut tk);
    sweeps += 1;
    let mut r = vec![0.0f32; n];
    for i in 0..n {
        r[i] = b[i] - (x[i] - tk[i]);
    }
    let r_hat = r.clone();
    let mut rel = vec_norm(&r) / qn;
    let mut rel_hist = vec![rel];
    if let Some(t_val) = tol {
        if rel < t_val {
            for v in &mut x { *v = v.max(0.0); }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return SolveResult { radiance: x, sweeps, rel_residual: rel, elapsed_ms, history_rel_res: rel_hist };
        }
    }

    let mut rho_prev = 1.0f64;
    let mut alpha = 1.0f64;
    let mut omega = 1.0f64;
    let mut v = vec![0.0f32; n];
    let mut p = vec![0.0f32; n];
    let mut s = vec![0.0f32; n];
    let mut t_vec = vec![0.0f32; n];

    while sweeps + 1 <= max_sweeps {
        let rho = vec_dot(&r_hat, &r);
        if rho.abs() < 1e-30 {
            break;
        }
        if rho_prev == 1.0 && p.iter().all(|&q| q == 0.0) {
            p.copy_from_slice(&r);
        } else {
            let beta = ((rho / rho_prev) * (alpha / omega)) as f32;
            let om = omega as f32;
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - om * v[i]);
            }
        }
        op.apply_t_zero(&p, &mut tk);
        sweeps += 1;
        for i in 0..n {
            v[i] = p[i] - tk[i];
        }
        let denom = vec_dot(&r_hat, &v);
        if denom.abs() < 1e-30 {
            break;
        }
        alpha = rho / denom;
        let al = alpha as f32;
        for i in 0..n {
            s[i] = r[i] - al * v[i];
        }
        let rel_s = vec_norm(&s) / qn;
        if let Some(t_val) = tol {
            if rel_s < t_val {
                for i in 0..n { x[i] += al * p[i]; }
                rel_hist.push(rel_s);
                break;
            }
        }
        if sweeps + 1 > max_sweeps {
            for i in 0..n { x[i] += al * p[i]; }
            rel_hist.push(rel_s);
            break;
        }

        op.apply_t_zero(&s, &mut tk);
        sweeps += 1;
        for i in 0..n {
            t_vec[i] = s[i] - tk[i];
        }
        let tt = vec_dot(&t_vec, &t_vec);
        if tt < 1e-30 {
            for i in 0..n { x[i] += al * p[i]; }
            break;
        }
        omega = vec_dot(&t_vec, &s) / tt;
        let om = omega as f32;
        for i in 0..n {
            x[i] += al * p[i] + om * s[i];
            r[i] = s[i] - om * t_vec[i];
        }
        rel = vec_norm(&r) / qn;
        rel_hist.push(rel);
        if let Some(t_val) = tol {
            if rel < t_val {
                break;
            }
        }
        if omega.abs() < 1e-30 {
            break;
        }
        rho_prev = rho;
    }

    for val in &mut x { *val = val.max(0.0); }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let final_rel = op.rel_residual_full(&x, qn);
    SolveResult { radiance: x, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: rel_hist }
}

pub fn solve_fgmres_cpu(
    engine: &CpuTransport,
    scene: &SceneFields,
    weights: Option<&UfnoWeights>,
    max_sweeps: usize,
    tol: Option<f32>,
    restart: usize,
) -> SolveResult {
    let op = CpuTransportOp2D::new(engine, scene);
    let mut cache_ws = weights.map(|w| {
        (
            w,
            CpuUfnoCache::prepare(engine, scene, w),
            CpuUfnoWorkspace::new(scene.height, scene.width, engine.num_dirs, w),
        )
    });
    let mut precond_fn = |v_in: &[f32], out: &mut [f32]| {
        if let Some((wts, ref c_ref, ref mut ws_ref)) = cache_ws {
            ufno_forward_cpu(wts, v_in, c_ref, ws_ref, out);
        }
    };
    let has_precond = weights.is_some();
    solve_fgmres_op(
        &op,
        if has_precond { Some(&mut precond_fn as &mut dyn FnMut(&[f32], &mut [f32])) } else { None },
        None,
        max_sweeps,
        tol,
        restart,
    )
}

pub fn solve_fgmres_op<O: TransportOp>(
    op: &O,
    mut precond: Option<&mut dyn FnMut(&[f32], &mut [f32])>,
    precond_steps: Option<usize>,
    max_sweeps: usize,
    tol: Option<f32>,
    restart: usize,
) -> SolveResult {
    let n = op.vec_len();
    let t0 = Instant::now();

    let b = op.primary_emission();
    let mut sweeps = 1usize;
    let qn = vec_norm(&b) + 1e-8;
    if max_sweeps <= 1 {
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let final_rel = op.rel_residual_full(&b, qn);
        return SolveResult { radiance: b, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: vec![final_rel] };
    }

    let mut x = vec![0.0f32; n];
    let mut r = b.clone();
    let mut history = Vec::new();
    let mut v_basis = vec![vec![0.0f32; n]; restart + 1];
    let mut z_basis = vec![vec![0.0f32; n]; restart];
    let mut tk = vec![0.0f32; n];
    let mut w_vec = vec![0.0f32; n];
    let mut precond_out = vec![0.0f32; n];
    let mut precond_calls = 0usize;
    let max_precond = precond_steps.unwrap_or(usize::MAX);

    while sweeps < max_sweeps {
        let beta = vec_norm(&r) as f64;
        if (beta as f32) / qn < tol.unwrap_or(0.0) {
            break;
        }
        let inv_b = 1.0 / ((beta as f32) + 1e-30);
        for i in 0..n {
            v_basis[0][i] = r[i] * inv_b;
        }

        let mut r_tri = vec![vec![0.0f64; restart]; restart];
        let mut cs = vec![0.0f64; restart];
        let mut sn = vec![0.0f64; restart];
        let mut g_rhs = vec![0.0f64; restart + 1];
        g_rhs[0] = beta;

        let mut m_done = 0usize;
        let mut converged = false;

        for j in 0..restart {
            if sweeps >= max_sweeps {
                break;
            }
            if precond_calls < max_precond {
                if let Some(ref mut pf) = precond {
                    pf(&v_basis[j], &mut precond_out);
                    precond_calls += 1;
                    for i in 0..n {
                        z_basis[j][i] = v_basis[j][i] + precond_out[i];
                    }
                } else {
                    z_basis[j].copy_from_slice(&v_basis[j]);
                }
            } else {
                z_basis[j].copy_from_slice(&v_basis[j]);
            }

            op.apply_t_zero(&z_basis[j], &mut tk);
            sweeps += 1;
            for i in 0..n {
                w_vec[i] = z_basis[j][i] - tk[i];
            }

            let w_pre = vec_norm(&w_vec) as f64;
            let mut col = vec![0.0f64; j + 2];
            for i in 0..=j {
                let h = vec_dot(&v_basis[i], &w_vec);
                col[i] = h;
                let hf = h as f32;
                for p in 0..n {
                    w_vec[p] -= hf * v_basis[i][p];
                }
            }
            let mut h_next = vec_norm(&w_vec) as f64;
            if h_next < 0.7 * w_pre && h_next > 1e-30 {
                for i in 0..=j {
                    let hc = vec_dot(&v_basis[i], &w_vec);
                    col[i] += hc;
                    let hf = hc as f32;
                    for p in 0..n {
                        w_vec[p] -= hf * v_basis[i][p];
                    }
                }
                h_next = vec_norm(&w_vec) as f64;
            }
            col[j + 1] = h_next;
            if h_next > 1e-12 {
                let inv_h = 1.0 / (h_next as f32);
                for p in 0..n {
                    v_basis[j + 1][p] = w_vec[p] * inv_h;
                }
            }

            for i in 0..j {
                let tmp = cs[i] * col[i] + sn[i] * col[i + 1];
                col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1];
                col[i] = tmp;
            }
            let denom = col[j].hypot(col[j + 1]);
            let (cs_j, sn_j) = if denom < 1e-30 { (1.0, 0.0) } else { (col[j] / denom, col[j + 1] / denom) };
            cs[j] = cs_j;
            sn[j] = sn_j;
            col[j] = cs_j * col[j] + sn_j * col[j + 1];
            for i in 0..=j {
                r_tri[i][j] = col[i];
            }
            g_rhs[j + 1] = -sn_j * g_rhs[j];
            g_rhs[j] *= cs_j;
            m_done = j + 1;

            let res_est = (g_rhs[j + 1].abs() as f32) / qn;
            history.push(res_est);
            if let Some(t_val) = tol {
                if res_est < t_val {
                    converged = true;
                    break;
                }
            }
            if h_next <= 1e-12 {
                converged = true;
                break;
            }
        }

        if m_done == 0 {
            break;
        }
        let mut y = vec![0.0f64; m_done];
        for i in (0..m_done).rev() {
            let mut s = g_rhs[i];
            for k in (i + 1)..m_done {
                s -= r_tri[i][k] * y[k];
            }
            let diag = if r_tri[i][i].abs() < 1e-30 { 1e-30 } else { r_tri[i][i] };
            y[i] = s / diag;
        }
        for i in 0..m_done {
            let yf = y[i] as f32;
            for p in 0..n {
                x[p] += yf * z_basis[i][p];
            }
        }
        if converged || sweeps >= max_sweeps {
            break;
        }
        op.apply_t_zero(&x, &mut tk);
        sweeps += 1;
        for p in 0..n {
            r[p] = b[p] - (x[p] - tk[p]);
        }
    }

    for val in &mut x { *val = val.max(0.0); }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let final_rel = op.rel_residual_full(&x, qn);
    SolveResult { radiance: x, sweeps, rel_residual: final_rel, elapsed_ms, history_rel_res: history }
}
