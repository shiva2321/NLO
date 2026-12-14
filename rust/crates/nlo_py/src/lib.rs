//! Python PyO3 + NumPy bridge (`import nlo_rs`) to zero-allocation Rust CPU & CUDA solvers.

use nlo_core::inverse_3d::optimize_lamp_powers_3d_cpu;
use nlo_core::mc_3d::{McBox, McCamera3D, McMaterial, McMedium, McRectLight, McScene3D, McSphere, render_mc_3d_cpu};
use nlo_core::nlom::UfnoWeights;
use nlo_core::nlom3::Ufno3dWeights;
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::{
    solve_anderson as cpu_anderson, solve_bicgstab as cpu_bicgstab, solve_fgmres_cpu,
    solve_source_iteration as cpu_si, SolveResult,
};
use nlo_core::transport_3d::{solve_source_iter_3d_cpu, CpuTransport3D, SceneFields3D};
use nlo_core::transport_cpu::CpuTransport;
use nlo_core::ufno_3d_cpu::{
    solve_bicgstab_3d_cpu, solve_fgmres_3d_cpu, solve_gmres_3d_cpu, solve_oneshot_gmres_3d_cpu,
    ufno3d_forward_cpu, CpuUfno3dCache, CpuUfno3dWorkspace,
};
use nlo_core::ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
use nlo_cuda::cuda_3d::{
    Cuda3dKernels, CudaKrylov3dWorkspace, CudaScene3dCache, CudaUfno3dCache, CudaUfno3dWeights,
    CudaUfno3dWorkspace,
};
use nlo_cuda::cuda_mc::{CudaMcNrcKernels, CudaMcScene, CudaNrcWorkspace, TOTAL_NRC_PARAMS};
use nlo_cuda::{
    optimize_lamp_powers_cuda, CudaEngine, CudaKrylovWorkspace, CudaSceneCache, CudaUfnoCache, CudaUfnoWeights,
    CudaUfnoWorkspace,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyArray5, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArray5, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::HashMap;

fn make_scene(
    solid: PyReadonlyArray2<'_, f32>,
    albedo: PyReadonlyArray3<'_, f32>,
    wall_emission: PyReadonlyArray3<'_, f32>,
    sigma_a: PyReadonlyArray3<'_, f32>,
    sigma_s: PyReadonlyArray3<'_, f32>,
    vol_emission: PyReadonlyArray3<'_, f32>,
    phase_g: f32,
) -> PyResult<SceneFields> {
    let sh = solid.shape();
    let (h, w) = (sh[0], sh[1]);
    let ash = albedo.shape();
    let c = ash[0];
    let err = |msg: &str| PyRuntimeError::new_err(msg.to_string());
    Ok(SceneFields {
        height: h,
        width: w,
        channels: c,
        solid: solid.as_slice().map_err(|_| err("solid must be C-contiguous f32"))?.to_vec(),
        albedo: albedo.as_slice().map_err(|_| err("albedo must be C-contiguous f32"))?.to_vec(),
        wall_emission: wall_emission.as_slice().map_err(|_| err("wall_emission must be C-contiguous f32"))?.to_vec(),
        sigma_a: sigma_a.as_slice().map_err(|_| err("sigma_a must be C-contiguous f32"))?.to_vec(),
        sigma_s: sigma_s.as_slice().map_err(|_| err("sigma_s must be C-contiguous f32"))?.to_vec(),
        vol_emission: vol_emission.as_slice().map_err(|_| err("vol_emission must be C-contiguous f32"))?.to_vec(),
        phase_g,
    })
}

fn pack_result<'py>(
    py: Python<'py>,
    res: SolveResult,
    d: usize,
    c: usize,
    h: usize,
    w: usize,
) -> PyResult<(Bound<'py, PyArray4<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
    let rad_arr = res
        .radiance
        .into_pyarray(py)
        .reshape([d, c, h, w])
        .map_err(|e| PyRuntimeError::new_err(format!("reshape failed: {e}")))?;
    let hist_arr = res.history_rel_res.into_pyarray(py);
    Ok((rad_arr, res.sweeps, res.rel_residual, res.elapsed_ms, hist_arr))
}

#[pyclass]
pub struct RustCpuSolver {
    weights: Option<UfnoWeights>,
}

#[pymethods]
impl RustCpuSolver {
    #[new]
    #[pyo3(signature = (nlom_path=None))]
    pub fn new(nlom_path: Option<&str>) -> PyResult<Self> {
        let weights = match nlom_path {
            Some(p) => Some(UfnoWeights::from_file(p).map_err(PyRuntimeError::new_err)?),
            None => None,
        };
        Ok(Self { weights })
    }

    pub fn num_params(&self) -> usize {
        self.weights.as_ref().map_or(0, |w| w.num_params())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (method, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, max_sweeps, tol=None, theta_offset=0.0))]
    pub fn solve<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        solid: PyReadonlyArray2<'py, f32>,
        albedo: PyReadonlyArray3<'py, f32>,
        wall_emission: PyReadonlyArray3<'py, f32>,
        sigma_a: PyReadonlyArray3<'py, f32>,
        sigma_s: PyReadonlyArray3<'py, f32>,
        vol_emission: PyReadonlyArray3<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        max_sweeps: usize,
        tol: Option<f32>,
        theta_offset: f32,
    ) -> PyResult<(Bound<'py, PyArray4<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
        let sc = make_scene(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (h, w, c) = (sc.height, sc.width, sc.channels);
        let mut eng = CpuTransport::new(h, w, num_dirs, 1.0);
        if theta_offset.abs() > 0.0 {
            eng.set_angle_offset(theta_offset);
        }
        let res = match method {
            "source_iter" => cpu_si(&eng, &sc, max_sweeps, tol),
            "anderson" => cpu_anderson(&eng, &sc, 5, max_sweeps, tol),
            "bicgstab" => cpu_bicgstab(&eng, &sc, max_sweeps, tol),
            "gmres" => solve_fgmres_cpu(&eng, &sc, None, max_sweeps, tol, 30),
            "ufno_fgmres" => {
                let wts = self.weights.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom weights loaded"))?;
                solve_fgmres_cpu(&eng, &sc, Some(wts), max_sweeps, tol, 30)
            }
            other => return Err(PyRuntimeError::new_err(format!("Unknown solver method: {other}"))),
        };
        pack_result(py, res, num_dirs, c, h, w)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ufno_forward<'py>(
        &self,
        py: Python<'py>,
        v: PyReadonlyArray4<'py, f32>,
        solid: PyReadonlyArray2<'py, f32>,
        albedo: PyReadonlyArray3<'py, f32>,
        wall_emission: PyReadonlyArray3<'py, f32>,
        sigma_a: PyReadonlyArray3<'py, f32>,
        sigma_s: PyReadonlyArray3<'py, f32>,
        vol_emission: PyReadonlyArray3<'py, f32>,
        phase_g: f32,
    ) -> PyResult<Bound<'py, PyArray4<f32>>> {
        let wts = self.weights.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom weights loaded"))?;
        let sc = make_scene(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let sh = v.shape();
        let (d, c, h, w) = (sh[0], sh[1], sh[2], sh[3]);
        let eng = CpuTransport::new(h, w, d, 1.0);
        let cache = CpuUfnoCache::prepare(&eng, &sc, wts);
        let mut ws = CpuUfnoWorkspace::new(h, w, d, wts);
        let v_slice = v.as_slice().map_err(|_| PyRuntimeError::new_err("v must be C-contiguous"))?;
        let mut out = vec![0.0f32; v_slice.len()];
        ufno_forward_cpu(wts, v_slice, &cache, &mut ws, &mut out);
        out.into_pyarray(py)
            .reshape([d, c, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape failed: {e}")))
    }
}

#[pyclass]
pub struct RustCudaSolver {
    eng: CudaEngine,
    cu_wts: Option<CudaUfnoWeights>,
    kry_cache: HashMap<(usize, usize, usize, usize), CudaKrylovWorkspace>,
    ufno_ws_cache: HashMap<(usize, usize, usize), CudaUfnoWorkspace>,
}

#[pymethods]
impl RustCudaSolver {
    #[new]
    #[pyo3(signature = (nlom_path=None, device_ordinal=0))]
    pub fn new(nlom_path: Option<&str>, device_ordinal: usize) -> PyResult<Self> {
        let eng = CudaEngine::new(device_ordinal).map_err(|e| PyRuntimeError::new_err(format!("CUDA init failed: {e:?}")))?;
        let cu_wts = match nlom_path {
            Some(p) => {
                let wts = UfnoWeights::from_file(p).map_err(PyRuntimeError::new_err)?;
                Some(CudaUfnoWeights::upload(&eng, &wts).map_err(|e| PyRuntimeError::new_err(format!("CUDA upload failed: {e:?}")))?)
            }
            None => None,
        };
        Ok(Self {
            eng,
            cu_wts,
            kry_cache: HashMap::new(),
            ufno_ws_cache: HashMap::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (method, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, max_sweeps, tol=None, theta_offset=0.0, init_rad=None))]
    pub fn solve<'py>(
        &mut self,
        py: Python<'py>,
        method: &str,
        solid: PyReadonlyArray2<'py, f32>,
        albedo: PyReadonlyArray3<'py, f32>,
        wall_emission: PyReadonlyArray3<'py, f32>,
        sigma_a: PyReadonlyArray3<'py, f32>,
        sigma_s: PyReadonlyArray3<'py, f32>,
        vol_emission: PyReadonlyArray3<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        max_sweeps: usize,
        tol: Option<f32>,
        theta_offset: f32,
        init_rad: Option<PyReadonlyArray4<'py, f32>>,
    ) -> PyResult<(Bound<'py, PyArray4<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
        let sc = make_scene(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (h, w, c) = (sc.height, sc.width, sc.channels);
        let init_slice = match &init_rad {
            Some(arr) => Some(arr.as_slice().map_err(|_| PyRuntimeError::new_err("init_rad must be C-contiguous f32"))?),
            None => None,
        };
        let cu_sc = CudaSceneCache::upload(&self.eng, &sc, num_dirs, 1.0, theta_offset)
            .map_err(|e| PyRuntimeError::new_err(format!("CUDA scene upload failed: {e:?}")))?;

        let kkey = (num_dirs, c, h, w);
        if !self.kry_cache.contains_key(&kkey) {
            let kw = CudaKrylovWorkspace::new(&self.eng, num_dirs, c, h, w, 30)
                .map_err(|e| PyRuntimeError::new_err(format!("CUDA workspace alloc failed: {e:?}")))?;
            self.kry_cache.insert(kkey, kw);
        }
        let kw = self.kry_cache.get_mut(&kkey).unwrap();

        let res = match method {
            "source_iter" => kw.solve_source_iter(&self.eng, &cu_sc, max_sweeps, tol),
            "anderson" => kw.solve_anderson(&self.eng, &cu_sc, 5, max_sweeps, tol),
            "bicgstab" => kw.solve_bicgstab_ext(&self.eng, &cu_sc, None, max_sweeps, tol, init_slice, None),
            "gmres" => kw.solve_fgmres_ext(&self.eng, &cu_sc, None, max_sweeps, tol, false, init_slice, false, None, None),
            "ufno_fgmres" | "blind_zero" | "oneshot_gmres" | "oneshot_bicgstab" | "fgmres_k1" | "fgmres_k2" | "fgmres_k4" => {
                let cw = self.cu_wts.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom weights loaded"))?;
                let u_cache = CudaUfnoCache::prepare(&self.eng, &cu_sc, cw)
                    .map_err(|e| PyRuntimeError::new_err(format!("CUDA ufno cache failed: {e:?}")))?;
                let ukey = (c, h, w);
                if !self.ufno_ws_cache.contains_key(&ukey) {
                    let uws = CudaUfnoWorkspace::new(&self.eng, h, w, c, cw)
                        .map_err(|e| PyRuntimeError::new_err(format!("CUDA ufno ws failed: {e:?}")))?;
                    self.ufno_ws_cache.insert(ukey, uws);
                }
                let uws = self.ufno_ws_cache.get_mut(&ukey).unwrap();
                match method {
                    "oneshot_bicgstab" => kw.solve_bicgstab_ext(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, init_slice, None),
                    "oneshot_gmres" => kw.solve_fgmres_ext(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, false, init_slice, true, None, None),
                    "fgmres_k1" => kw.solve_fgmres_ext(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, false, init_slice, false, Some(1), None),
                    "fgmres_k2" => kw.solve_fgmres_ext(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, false, init_slice, false, Some(2), None),
                    "fgmres_k4" => kw.solve_fgmres_ext(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, false, init_slice, false, Some(4), None),
                    _ => kw.solve_fgmres_ext(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, method == "blind_zero", init_slice, false, None, None),
                }
            }
            other => return Err(PyRuntimeError::new_err(format!("Unknown solver method: {other}"))),
        }
        .map_err(|e| PyRuntimeError::new_err(format!("CUDA solve error: {e:?}")))?;

        pack_result(py, res, num_dirs, c, h, w)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, lamp_masks, init_powers, target_fluence, target_mask, steps=28, lr=0.28, neumann_steps=12, use_precond=true))]
    pub fn optimize_lamps<'py>(
        &mut self,
        py: Python<'py>,
        solid: PyReadonlyArray2<'py, f32>,
        albedo: PyReadonlyArray3<'py, f32>,
        wall_emission: PyReadonlyArray3<'py, f32>,
        sigma_a: PyReadonlyArray3<'py, f32>,
        sigma_s: PyReadonlyArray3<'py, f32>,
        vol_emission: PyReadonlyArray3<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        lamp_masks: PyReadonlyArray3<'py, f32>,
        init_powers: PyReadonlyArray2<'py, f32>,
        target_fluence: PyReadonlyArray3<'py, f32>,
        target_mask: PyReadonlyArray2<'py, f32>,
        steps: usize,
        lr: f32,
        neumann_steps: usize,
        use_precond: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray4<f32>>, Bound<'py, PyArray1<f32>>, f64)> {
        let sc = make_scene(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (h, w, c) = (sc.height, sc.width, sc.channels);
        let num_lamps = lamp_masks.shape()[0];
        let masks_sl = lamp_masks.as_slice().map_err(|_| PyRuntimeError::new_err("lamp_masks must be C-contiguous"))?;
        let init_sl = init_powers.as_slice().map_err(|_| PyRuntimeError::new_err("init_powers must be C-contiguous"))?;
        let tgt_phi = target_fluence.as_slice().map_err(|_| PyRuntimeError::new_err("target_fluence must be C-contiguous"))?;
        let tgt_msk = target_mask.as_slice().map_err(|_| PyRuntimeError::new_err("target_mask must be C-contiguous"))?;

        let precond = if use_precond {
            if let Some(ref cw) = self.cu_wts {
                let ukey = (c, h, w);
                if !self.ufno_ws_cache.contains_key(&ukey) {
                    let uws = CudaUfnoWorkspace::new(&self.eng, h, w, c, cw)
                        .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                    self.ufno_ws_cache.insert(ukey, uws);
                }
                Some((cw, self.ufno_ws_cache.get_mut(&ukey).unwrap()))
            } else {
                None
            }
        } else {
            None
        };

        let res = optimize_lamp_powers_cuda(
            &self.eng, &sc, num_dirs, masks_sl, num_lamps, init_sl, tgt_phi, tgt_msk, steps, lr, neumann_steps, precond,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("CUDA inverse error: {e:?}")))?;

        let p_arr = res
            .powers
            .into_pyarray(py)
            .reshape([num_lamps, c])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape powers failed: {e}")))?;
        let rad_arr = res
            .radiance
            .into_pyarray(py)
            .reshape([num_dirs, c, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape rad failed: {e}")))?;
        let loss_arr = res.loss_history.into_pyarray(py);
        Ok((p_arr, rad_arr, loss_arr, res.elapsed_ms))
    }

    #[pyo3(signature = (height, width, num_dirs, iters=100, phase_g=0.0))]
    pub fn profile_ops(&mut self, height: usize, width: usize, num_dirs: usize, iters: usize, phase_g: f32) -> PyResult<(f64, f64)> {
        let mut sc = SceneFields::preset("Cornell Box + Fog", height, width).map_err(PyRuntimeError::new_err)?;
        sc.phase_g = phase_g;
        let cu_sc = CudaSceneCache::upload(&self.eng, &sc, num_dirs, 1.0, 0.0)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let cw = self.cu_wts.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom weights loaded"))?;
        let u_cache = CudaUfnoCache::prepare(&self.eng, &cu_sc, cw)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let kkey = (num_dirs, sc.channels, height, width);
        if !self.kry_cache.contains_key(&kkey) {
            let kw = CudaKrylovWorkspace::new(&self.eng, num_dirs, sc.channels, height, width, 30)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            self.kry_cache.insert(kkey, kw);
        }
        let ukey = (sc.channels, height, width);
        if !self.ufno_ws_cache.contains_key(&ukey) {
            let uws = CudaUfnoWorkspace::new(&self.eng, height, width, sc.channels, cw)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            self.ufno_ws_cache.insert(ukey, uws);
        }
        let uws = self.ufno_ws_cache.get_mut(&ukey).unwrap();
        let kw = self.kry_cache.get_mut(&kkey).unwrap();
        kw.benchmark_ops(&self.eng, &cu_sc, cw, &u_cache, uws, iters)
            .map_err(|e| PyRuntimeError::new_err(format!("CUDA profile failed: {e:?}")))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ufno_forward<'py>(
        &mut self,
        py: Python<'py>,
        v: PyReadonlyArray4<'py, f32>,
        solid: PyReadonlyArray2<'py, f32>,
        albedo: PyReadonlyArray3<'py, f32>,
        wall_emission: PyReadonlyArray3<'py, f32>,
        sigma_a: PyReadonlyArray3<'py, f32>,
        sigma_s: PyReadonlyArray3<'py, f32>,
        vol_emission: PyReadonlyArray3<'py, f32>,
        phase_g: f32,
    ) -> PyResult<Bound<'py, PyArray4<f32>>> {
        let cw = self.cu_wts.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom weights loaded"))?;
        let sc = make_scene(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let sh = v.shape();
        let (d, c, h, w) = (sh[0], sh[1], sh[2], sh[3]);
        let cu_sc = CudaSceneCache::upload(&self.eng, &sc, d, 1.0, 0.0)
            .map_err(|e| PyRuntimeError::new_err(format!("CUDA scene upload failed: {e:?}")))?;
        let u_cache = CudaUfnoCache::prepare(&self.eng, &cu_sc, cw)
            .map_err(|e| PyRuntimeError::new_err(format!("CUDA ufno cache failed: {e:?}")))?;
        let ukey = (c, h, w);
        if !self.ufno_ws_cache.contains_key(&ukey) {
            let uws = CudaUfnoWorkspace::new(&self.eng, h, w, c, cw)
                .map_err(|e| PyRuntimeError::new_err(format!("CUDA ufno ws failed: {e:?}")))?;
            self.ufno_ws_cache.insert(ukey, uws);
        }
        let uws = self.ufno_ws_cache.get_mut(&ukey).unwrap();

        let v_slice = v.as_slice().map_err(|_| PyRuntimeError::new_err("v must be C-contiguous"))?;
        let v_dev = self.eng.stream.clone_htod(v_slice).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let mut z_dev = self.eng.stream.alloc_zeros::<f32>(v_slice.len()).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        uws.forward_view(&self.eng, &cu_sc, &u_cache, cw, v_dev.slice(..), z_dev.slice_mut(..), false)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        self.eng.sync().map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let out = self.eng.stream.clone_dtoh(&z_dev).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        out.into_pyarray(py)
            .reshape([d, c, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape failed: {e}")))
    }
}

fn make_scene_3d(
    solid: PyReadonlyArray3<'_, f32>,
    albedo: PyReadonlyArray4<'_, f32>,
    wall_emission: PyReadonlyArray4<'_, f32>,
    sigma_a: PyReadonlyArray4<'_, f32>,
    sigma_s: PyReadonlyArray4<'_, f32>,
    vol_emission: PyReadonlyArray4<'_, f32>,
    phase_g: f32,
) -> PyResult<SceneFields3D> {
    let sh = solid.shape();
    let (dz, h, w) = (sh[0], sh[1], sh[2]);
    let ash = albedo.shape();
    let c = ash[0];
    let err = |msg: &str| PyRuntimeError::new_err(msg.to_string());
    Ok(SceneFields3D {
        depth: dz,
        height: h,
        width: w,
        channels: c,
        solid: solid.as_slice().map_err(|_| err("solid 3d must be C-contiguous f32"))?.to_vec(),
        albedo: albedo.as_slice().map_err(|_| err("albedo 3d must be C-contiguous f32"))?.to_vec(),
        wall_emission: wall_emission.as_slice().map_err(|_| err("wall_emission 3d must be C-contiguous f32"))?.to_vec(),
        sigma_a: sigma_a.as_slice().map_err(|_| err("sigma_a 3d must be C-contiguous f32"))?.to_vec(),
        sigma_s: sigma_s.as_slice().map_err(|_| err("sigma_s 3d must be C-contiguous f32"))?.to_vec(),
        vol_emission: vol_emission.as_slice().map_err(|_| err("vol_emission 3d must be C-contiguous f32"))?.to_vec(),
        phase_g,
    })
}

fn pack_result_3d<'py>(
    py: Python<'py>,
    res: SolveResult,
    d: usize,
    c: usize,
    dz: usize,
    h: usize,
    w: usize,
) -> PyResult<(Bound<'py, PyArray5<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
    let rad_arr = res
        .radiance
        .into_pyarray(py)
        .reshape([d, c, dz, h, w])
        .map_err(|e| PyRuntimeError::new_err(format!("3D reshape failed: {e}")))?;
    let hist_arr = res.history_rel_res.into_pyarray(py);
    Ok((rad_arr, res.sweeps, res.rel_residual, res.elapsed_ms, hist_arr))
}

#[pyclass]
pub struct RustCpuSolver3D {
    weights: Option<Ufno3dWeights>,
}

#[pymethods]
impl RustCpuSolver3D {
    #[new]
    #[pyo3(signature = (nlom3_path=None))]
    pub fn new(nlom3_path: Option<&str>) -> PyResult<Self> {
        let weights = match nlom3_path {
            Some(p) => Some(Ufno3dWeights::from_file(p).map_err(PyRuntimeError::new_err)?),
            None => None,
        };
        Ok(Self { weights })
    }

    pub fn num_params(&self) -> usize {
        self.weights.as_ref().map_or(0, |w| w.num_params())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (method, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, max_sweeps, tol=None, theta_offset=0.0))]
    pub fn solve<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        solid: PyReadonlyArray3<'py, f32>,
        albedo: PyReadonlyArray4<'py, f32>,
        wall_emission: PyReadonlyArray4<'py, f32>,
        sigma_a: PyReadonlyArray4<'py, f32>,
        sigma_s: PyReadonlyArray4<'py, f32>,
        vol_emission: PyReadonlyArray4<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        max_sweeps: usize,
        tol: Option<f32>,
        theta_offset: f32,
    ) -> PyResult<(Bound<'py, PyArray5<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
        let sc = make_scene_3d(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (dz, h, w, c) = (sc.depth, sc.height, sc.width, sc.channels);
        let mut eng = CpuTransport3D::new(dz, h, w, num_dirs, 1.0);
        if theta_offset.abs() > 0.0 {
            eng.set_angle_offset(theta_offset);
        }
        let res = match method {
            "source_iter" | "si" => solve_source_iter_3d_cpu(&eng, &sc, max_sweeps, tol),
            "bicgstab" => solve_bicgstab_3d_cpu(&eng, &sc, max_sweeps, tol),
            "gmres" => solve_gmres_3d_cpu(&eng, &sc, max_sweeps, tol, 24),
            "ufno_fgmres" | "fgmres" => {
                let wts = self.weights.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom3 loaded"))?;
                solve_fgmres_3d_cpu(&eng, &sc, Some(wts), max_sweeps, tol, 24)
            }
            "oneshot_gmres" => {
                let wts = self.weights.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom3 loaded"))?;
                solve_oneshot_gmres_3d_cpu(&eng, &sc, Some(wts), max_sweeps, tol, 24)
            }
            other => return Err(PyRuntimeError::new_err(format!("Unknown 3D CPU solver method: {other}"))),
        };
        pack_result_3d(py, res, num_dirs, c, dz, h, w)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (v, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, theta_offset=0.0))]
    pub fn ufno_forward<'py>(
        &self,
        py: Python<'py>,
        v: PyReadonlyArray5<'py, f32>,
        solid: PyReadonlyArray3<'py, f32>,
        albedo: PyReadonlyArray4<'py, f32>,
        wall_emission: PyReadonlyArray4<'py, f32>,
        sigma_a: PyReadonlyArray4<'py, f32>,
        sigma_s: PyReadonlyArray4<'py, f32>,
        vol_emission: PyReadonlyArray4<'py, f32>,
        phase_g: f32,
        theta_offset: f32,
    ) -> PyResult<Bound<'py, PyArray5<f32>>> {
        let wts = self.weights.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom3 loaded"))?;
        let sc = make_scene_3d(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let sh = v.shape();
        let (d, c, dz, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let mut eng = CpuTransport3D::new(dz, h, w, d, 1.0);
        if theta_offset.abs() > 0.0 {
            eng.set_angle_offset(theta_offset);
        }
        let cache = CpuUfno3dCache::prepare(&eng, &sc, wts);
        let mut ws = CpuUfno3dWorkspace::new(dz, h, w, d, wts);
        let v_slice = v.as_slice().map_err(|_| PyRuntimeError::new_err("v must be C-contiguous"))?;
        let mut out = vec![0.0f32; v_slice.len()];
        ufno3d_forward_cpu(wts, v_slice, &cache, &mut ws, &mut out);
        out.into_pyarray(py)
            .reshape([d, c, dz, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape 3d failed: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, lamp_masks, init_powers, target_fluence, target_mask, steps=40, lr=1.0, neumann_steps=10, use_precond=true))]
    pub fn optimize_lamps<'py>(
        &self,
        py: Python<'py>,
        solid: PyReadonlyArray3<'py, f32>,
        albedo: PyReadonlyArray4<'py, f32>,
        wall_emission: PyReadonlyArray4<'py, f32>,
        sigma_a: PyReadonlyArray4<'py, f32>,
        sigma_s: PyReadonlyArray4<'py, f32>,
        vol_emission: PyReadonlyArray4<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        lamp_masks: PyReadonlyArray4<'py, f32>,
        init_powers: PyReadonlyArray2<'py, f32>,
        target_fluence: PyReadonlyArray4<'py, f32>,
        target_mask: PyReadonlyArray3<'py, f32>,
        steps: usize,
        lr: f32,
        neumann_steps: usize,
        use_precond: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray5<f32>>, Bound<'py, PyArray1<f32>>, f64)> {
        let sc = make_scene_3d(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (dz, h, w, c) = (sc.depth, sc.height, sc.width, sc.channels);
        let num_lamps = lamp_masks.shape()[0];
        let masks_sl = lamp_masks.as_slice().map_err(|_| PyRuntimeError::new_err("lamp_masks must be C-contiguous"))?;
        let init_sl = init_powers.as_slice().map_err(|_| PyRuntimeError::new_err("init_powers must be C-contiguous"))?;
        let tgt_phi = target_fluence.as_slice().map_err(|_| PyRuntimeError::new_err("target_fluence must be C-contiguous"))?;
        let tgt_msk = target_mask.as_slice().map_err(|_| PyRuntimeError::new_err("target_mask must be C-contiguous"))?;
        let eng = CpuTransport3D::new(dz, h, w, num_dirs, 1.0);
        let wts = if use_precond { self.weights.as_ref() } else { None };
        let res = nlo_core::inverse_3d::optimize_lamp_powers_3d_cpu(
            &eng, &sc, masks_sl, num_lamps, init_sl, tgt_phi, tgt_msk, steps, lr, neumann_steps, wts,
        );
        let p_arr = res.powers.into_pyarray(py).reshape([num_lamps, c]).map_err(|e| PyRuntimeError::new_err(format!("{e}")))?;
        let rad_arr = res.radiance.into_pyarray(py).reshape([num_dirs, c, dz, h, w]).map_err(|e| PyRuntimeError::new_err(format!("{e}")))?;
        let loss_arr = res.loss_history.into_pyarray(py);
        Ok((p_arr, rad_arr, loss_arr, res.elapsed_ms))
    }
}

#[pyclass]
pub struct RustCudaSolver3D {
    eng: CudaEngine,
    k3d: Cuda3dKernels,
    kinv3d: nlo_cuda::cuda_inv3d::CudaInv3dKernels,
    cu_wts: Option<CudaUfno3dWeights>,
    kry_cache: HashMap<(usize, usize, usize, usize, usize), CudaKrylov3dWorkspace>,
    ufno_ws_cache: HashMap<(usize, usize, usize, usize), CudaUfno3dWorkspace>,
    ucache_map: HashMap<(usize, usize, usize, usize), CudaUfno3dCache>,
}

#[pymethods]
impl RustCudaSolver3D {
    #[new]
    #[pyo3(signature = (nlom3_path=None, device_ordinal=0))]
    pub fn new(nlom3_path: Option<&str>, device_ordinal: usize) -> PyResult<Self> {
        let eng = CudaEngine::new(device_ordinal).map_err(|e| PyRuntimeError::new_err(format!("CUDA init failed: {e:?}")))?;
        let k3d = Cuda3dKernels::new(&eng).map_err(|e| PyRuntimeError::new_err(format!("3D CUBIN load failed: {e:?}")))?;
        let kinv3d = nlo_cuda::cuda_inv3d::CudaInv3dKernels::new(&eng)
            .map_err(|e| PyRuntimeError::new_err(format!("3D Inv CUBIN load failed: {e:?}")))?;
        let cu_wts = match nlom3_path {
            Some(p) => {
                let wts = Ufno3dWeights::from_file(p).map_err(PyRuntimeError::new_err)?;
                Some(CudaUfno3dWeights::upload(&eng, &wts).map_err(|e| PyRuntimeError::new_err(format!("3D upload failed: {e:?}")))?)
            }
            None => None,
        };
        Ok(Self {
            eng,
            k3d,
            kinv3d,
            cu_wts,
            kry_cache: HashMap::new(),
            ufno_ws_cache: HashMap::new(),
            ucache_map: HashMap::new(),
        })
    }

    pub fn load_nlom3(&mut self, nlom3_path: &str) -> PyResult<()> {
        let wts = Ufno3dWeights::from_file(nlom3_path).map_err(PyRuntimeError::new_err)?;
        self.cu_wts = Some(
            CudaUfno3dWeights::upload(&self.eng, &wts)
                .map_err(|e| PyRuntimeError::new_err(format!("3D upload failed: {e:?}")))?,
        );
        self.ucache_map.clear();
        self.ufno_ws_cache.clear();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (method, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, max_sweeps, tol=None, theta_offset=0.0, init_rad=None))]
    pub fn solve<'py>(
        &mut self,
        py: Python<'py>,
        method: &str,
        solid: PyReadonlyArray3<'py, f32>,
        albedo: PyReadonlyArray4<'py, f32>,
        wall_emission: PyReadonlyArray4<'py, f32>,
        sigma_a: PyReadonlyArray4<'py, f32>,
        sigma_s: PyReadonlyArray4<'py, f32>,
        vol_emission: PyReadonlyArray4<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        max_sweeps: usize,
        tol: Option<f32>,
        theta_offset: f32,
        init_rad: Option<PyReadonlyArray5<'py, f32>>,
    ) -> PyResult<(Bound<'py, PyArray5<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
        let sc = make_scene_3d(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (dz, h, w, c) = (sc.depth, sc.height, sc.width, sc.channels);
        let init_sl = match &init_rad {
            Some(arr) => Some(arr.as_slice().map_err(|_| PyRuntimeError::new_err("init_rad must be C-contiguous"))?),
            None => None,
        };
        let cu_sc = CudaScene3dCache::upload(&self.eng, &self.k3d, &sc, num_dirs, 1.0, theta_offset)
            .map_err(|e| PyRuntimeError::new_err(format!("CUDA 3D upload failed: {e:?}")))?;

        let kkey = (num_dirs, c, dz, h, w);
        if !self.kry_cache.contains_key(&kkey) {
            let kw = CudaKrylov3dWorkspace::new(&self.eng, num_dirs, c, dz, h, w, 30)
                .map_err(|e| PyRuntimeError::new_err(format!("CUDA 3D ws alloc failed: {e:?}")))?;
            self.kry_cache.insert(kkey, kw);
        }
        let kw = self.kry_cache.get_mut(&kkey).unwrap();

        let ucache_ref = &mut self.ucache_map;
        let uws_ref = &mut self.ufno_ws_cache;
        let mut run_fgmres = |precond_steps: Option<usize>, kw_ref: &mut CudaKrylov3dWorkspace| -> PyResult<SolveResult> {
            let cw = self.cu_wts.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom3 weights loaded"))?;
            let ukey = (c, dz, h, w);
            if !ucache_ref.contains_key(&ukey) {
                let uc = CudaUfno3dCache::new(&self.eng, dz, h, w, c, cw)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                ucache_ref.insert(ukey, uc);
            }
            let u_cache = ucache_ref.get_mut(&ukey).unwrap();
            u_cache
                .prepare_into(&self.eng, &self.k3d, &cu_sc, cw)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            if !uws_ref.contains_key(&ukey) {
                let uws = CudaUfno3dWorkspace::new(&self.eng, dz, h, w, c, cw)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                uws_ref.insert(ukey, uws);
            }
            let uws = uws_ref.get_mut(&ukey).unwrap();
            kw_ref
                .solve_fgmres_ext(&self.eng, &self.k3d, &cu_sc, Some((cw, u_cache, uws)), precond_steps, max_sweeps, tol, init_sl)
                .map_err(|e| PyRuntimeError::new_err(format!("CUDA 3D FGMRES failed: {e:?}")))
        };

        let res = match method {
            "source_iter" | "si" => kw
                .solve_source_iter(&self.eng, &self.k3d, &cu_sc, max_sweeps, tol)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?,
            "bicgstab" => kw
                .solve_bicgstab_ext(&self.eng, &self.k3d, &cu_sc, None, max_sweeps, tol, init_sl)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?,
            "oneshot_bicgstab" => {
                let cw = self.cu_wts.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom3 weights loaded"))?;
                let ukey = (c, dz, h, w);
                if !ucache_ref.contains_key(&ukey) {
                    let uc = CudaUfno3dCache::new(&self.eng, dz, h, w, c, cw)
                        .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                    ucache_ref.insert(ukey, uc);
                }
                let u_cache = ucache_ref.get_mut(&ukey).unwrap();
                u_cache
                    .prepare_into(&self.eng, &self.k3d, &cu_sc, cw)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                if !uws_ref.contains_key(&ukey) {
                    let uws = CudaUfno3dWorkspace::new(&self.eng, dz, h, w, c, cw)
                        .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                    uws_ref.insert(ukey, uws);
                }
                let uws = uws_ref.get_mut(&ukey).unwrap();
                kw.solve_bicgstab_ext(&self.eng, &self.k3d, &cu_sc, Some((cw, u_cache, uws)), max_sweeps, tol, init_sl)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
            }
            "gmres" => kw
                .solve_fgmres_ext(&self.eng, &self.k3d, &cu_sc, None, None, max_sweeps, tol, init_sl)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?,
            "ufno_fgmres" | "fgmres" => run_fgmres(None, kw)?,
            "oneshot_gmres" => run_fgmres(Some(1), kw)?,
            "fgmres_k2" => run_fgmres(Some(2), kw)?,
            "fgmres_k4" => run_fgmres(Some(4), kw)?,
            other => return Err(PyRuntimeError::new_err(format!("Unknown 3D CUDA method: {other}"))),
        };
        pack_result_3d(py, res, num_dirs, c, dz, h, w)
    }

    #[pyo3(signature = (depth, height, width, num_dirs, iters=60, phase_g=0.0))]
    pub fn profile_ops(&mut self, depth: usize, height: usize, width: usize, num_dirs: usize, iters: usize, phase_g: f32) -> PyResult<(f64, Option<f64>)> {
        let mut sc = SceneFields3D::preset_cornell_3d(depth, height, width);
        sc.phase_g = phase_g;
        let cu_sc = CudaScene3dCache::upload(&self.eng, &self.k3d, &sc, num_dirs, 1.0, 0.0)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let kkey = (num_dirs, sc.channels, depth, height, width);
        if !self.kry_cache.contains_key(&kkey) {
            let kw = CudaKrylov3dWorkspace::new(&self.eng, num_dirs, sc.channels, depth, height, width, 24)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            self.kry_cache.insert(kkey, kw);
        }
        let kw = self.kry_cache.get_mut(&kkey).unwrap();
        if let Some(ref cw) = self.cu_wts {
            let uc = CudaUfno3dCache::prepare(&self.eng, &self.k3d, &cu_sc, cw)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            let ukey = (sc.channels, depth, height, width);
            if !self.ufno_ws_cache.contains_key(&ukey) {
                let uws = CudaUfno3dWorkspace::new(&self.eng, depth, height, width, sc.channels, cw)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                self.ufno_ws_cache.insert(ukey, uws);
            }
            let uws = self.ufno_ws_cache.get_mut(&ukey).unwrap();
            kw.profile_ops_3d(&self.eng, &self.k3d, &cu_sc, Some((cw, &uc, uws)), iters)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))
        } else {
            kw.profile_ops_3d(&self.eng, &self.k3d, &cu_sc, None, iters)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (v, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, theta_offset=0.0))]
    pub fn ufno_forward<'py>(
        &mut self,
        py: Python<'py>,
        v: PyReadonlyArray5<'py, f32>,
        solid: PyReadonlyArray3<'py, f32>,
        albedo: PyReadonlyArray4<'py, f32>,
        wall_emission: PyReadonlyArray4<'py, f32>,
        sigma_a: PyReadonlyArray4<'py, f32>,
        sigma_s: PyReadonlyArray4<'py, f32>,
        vol_emission: PyReadonlyArray4<'py, f32>,
        phase_g: f32,
        theta_offset: f32,
    ) -> PyResult<Bound<'py, PyArray5<f32>>> {
        let cw = self.cu_wts.as_ref().ok_or_else(|| PyRuntimeError::new_err("No .nlom3 weights loaded"))?;
        let sc = make_scene_3d(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let sh = v.shape();
        let (d, c, dz, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let cu_sc = CudaScene3dCache::upload(&self.eng, &self.k3d, &sc, d, 1.0, theta_offset)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let u_cache = CudaUfno3dCache::prepare(&self.eng, &self.k3d, &cu_sc, cw)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let ukey = (c, dz, h, w);
        if !self.ufno_ws_cache.contains_key(&ukey) {
            let uws = CudaUfno3dWorkspace::new(&self.eng, dz, h, w, c, cw)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            self.ufno_ws_cache.insert(ukey, uws);
        }
        let uws = self.ufno_ws_cache.get_mut(&ukey).unwrap();
        let v_slice = v.as_slice().map_err(|_| PyRuntimeError::new_err("v must be C-contiguous"))?;
        let v_dev = self.eng.stream.clone_htod(v_slice).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let mut z_dev = self.eng.stream.alloc_zeros::<f32>(v_slice.len()).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        uws.forward_view(&self.eng, &self.k3d, &cu_sc, &u_cache, cw, v_dev.slice(..), z_dev.slice_mut(..), false)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        self.eng.sync().map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let out = self.eng.stream.clone_dtoh(&z_dev).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        out.into_pyarray(py)
            .reshape([d, c, dz, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape 3d failed: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, lamp_masks, init_powers, target_fluence, target_mask, steps=40, lr=1.0, neumann_steps=10, use_precond=true))]
    pub fn optimize_lamps<'py>(
        &mut self,
        py: Python<'py>,
        solid: PyReadonlyArray3<'py, f32>,
        albedo: PyReadonlyArray4<'py, f32>,
        wall_emission: PyReadonlyArray4<'py, f32>,
        sigma_a: PyReadonlyArray4<'py, f32>,
        sigma_s: PyReadonlyArray4<'py, f32>,
        vol_emission: PyReadonlyArray4<'py, f32>,
        phase_g: f32,
        num_dirs: usize,
        lamp_masks: PyReadonlyArray4<'py, f32>,
        init_powers: PyReadonlyArray2<'py, f32>,
        target_fluence: PyReadonlyArray4<'py, f32>,
        target_mask: PyReadonlyArray3<'py, f32>,
        steps: usize,
        lr: f32,
        neumann_steps: usize,
        use_precond: bool,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray5<f32>>, Bound<'py, PyArray1<f32>>, f64)> {
        let sc = make_scene_3d(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (dz, h, w, c) = (sc.depth, sc.height, sc.width, sc.channels);
        let num_lamps = lamp_masks.shape()[0];
        let masks_sl = lamp_masks.as_slice().map_err(|_| PyRuntimeError::new_err("lamp_masks must be C-contiguous"))?;
        let init_sl = init_powers.as_slice().map_err(|_| PyRuntimeError::new_err("init_powers must be C-contiguous"))?;
        let tgt_phi = target_fluence.as_slice().map_err(|_| PyRuntimeError::new_err("target_fluence must be C-contiguous"))?;
        let tgt_msk = target_mask.as_slice().map_err(|_| PyRuntimeError::new_err("target_mask must be C-contiguous"))?;

        let precond = if use_precond {
            if let Some(ref cw) = self.cu_wts {
                let ukey = (c, dz, h, w);
                if !self.ufno_ws_cache.contains_key(&ukey) {
                    let uws = CudaUfno3dWorkspace::new(&self.eng, dz, h, w, c, cw)
                        .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                    self.ufno_ws_cache.insert(ukey, uws);
                }
                Some((cw, self.ufno_ws_cache.get_mut(&ukey).unwrap()))
            } else {
                None
            }
        } else {
            None
        };

        let res = nlo_cuda::cuda_inv3d::optimize_lamp_powers_3d_cuda(
            &self.eng,
            &self.k3d,
            &self.kinv3d,
            &sc,
            num_dirs,
            masks_sl,
            num_lamps,
            init_sl,
            tgt_phi,
            tgt_msk,
            steps,
            lr,
            neumann_steps,
            precond,
        )
        .map_err(|e| PyRuntimeError::new_err(format!("CUDA 3D inverse error: {e:?}")))?;

        let p_arr = res.powers.into_pyarray(py).reshape([num_lamps, c]).map_err(|e| PyRuntimeError::new_err(format!("{e}")))?;
        let rad_arr = res.radiance.into_pyarray(py).reshape([num_dirs, c, dz, h, w]).map_err(|e| PyRuntimeError::new_err(format!("{e}")))?;
        let loss_arr = res.loss_history.into_pyarray(py);
        Ok((p_arr, rad_arr, loss_arr, res.elapsed_ms))
    }
}

fn mat_from_slice(s: &[f32]) -> McMaterial {
    McMaterial {
        albedo: [s[0], s[1], s[2]],
        spec_albedo: [s[3], s[4], s[5]],
        roughness: s[6],
        spec_frac: s[7],
        emission: [s[8], s[9], s[10]],
    }
}

#[allow(clippy::too_many_arguments)]
fn build_mc_scene_cpu(
    walls: &[f32],
    boxes: &[f32],
    num_boxes: usize,
    spheres: &[f32],
    num_spheres: usize,
    lights: &[f32],
    num_lights: usize,
    med: &[f32],
) -> McScene3D {
    let mut w_arr = [McMaterial::diffuse([0.75; 3]); 6];
    for i in 0..6 {
        w_arr[i] = mat_from_slice(&walls[i * 11..(i + 1) * 11]);
    }
    let mut b_vec = Vec::with_capacity(num_boxes);
    for i in 0..num_boxes {
        let p = &boxes[i * 19..(i + 1) * 19];
        b_vec.push(McBox {
            center: [p[0], p[1], p[2]],
            half: [p[3], p[4], p[5]],
            cos_yaw: p[6],
            sin_yaw: p[7],
            mat: mat_from_slice(&p[8..19]),
        });
    }
    let mut s_vec = Vec::with_capacity(num_spheres);
    for i in 0..num_spheres {
        let p = &spheres[i * 15..(i + 1) * 15];
        s_vec.push(McSphere {
            center: [p[0], p[1], p[2]],
            radius: p[3],
            mat: mat_from_slice(&p[4..15]),
        });
    }
    let mut l_vec = Vec::with_capacity(num_lights);
    for i in 0..num_lights {
        let p = &lights[i * 16..(i + 1) * 16];
        l_vec.push(McRectLight {
            corner: [p[0], p[1], p[2]],
            u: [p[3], p[4], p[5]],
            v: [p[6], p[7], p[8]],
            normal: [p[9], p[10], p[11]],
            area: p[12],
            emission: [p[13], p[14], p[15]],
        });
    }
    let medium = McMedium {
        enabled: med[0] > 0.5,
        min_pt: [med[1], med[2], med[3]],
        max_pt: [med[4], med[5], med[6]],
        sigma_s: [med[7], med[8], med[9]],
        sigma_t: med[10],
        phase_g: med[11],
    };
    McScene3D {
        walls: w_arr,
        boxes: b_vec,
        spheres: s_vec,
        lights: l_vec,
        medium,
    }
}

#[pyclass]
pub struct RustMcNrcSolver3D {
    eng: CudaEngine,
    k_mc: CudaMcNrcKernels,
    ws: CudaNrcWorkspace,
    scene: Option<CudaMcScene>,
    cpu_scene: Option<McScene3D>,
}

#[pymethods]
impl RustMcNrcSolver3D {
    #[new]
    #[pyo3(signature = (max_train_rays=2048, max_width=512, max_height=512, seed=42, device_ordinal=0))]
    pub fn new(
        max_train_rays: usize,
        max_width: usize,
        max_height: usize,
        seed: u64,
        device_ordinal: usize,
    ) -> PyResult<Self> {
        let eng = CudaEngine::new(device_ordinal).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let k_mc = CudaMcNrcKernels::new(&eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let ws = CudaNrcWorkspace::new(&eng, max_train_rays, max_width, max_height, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        Ok(Self {
            eng,
            k_mc,
            ws,
            scene: None,
            cpu_scene: None,
        })
    }

    pub fn num_params(&self) -> usize {
        TOTAL_NRC_PARAMS
    }

    pub fn reset(&mut self, seed: u64, out_bias: f32) -> PyResult<()> {
        self.ws.reset(&self.eng, seed, out_bias).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_scene<'py>(
        &mut self,
        walls: PyReadonlyArray2<'py, f32>,
        boxes: PyReadonlyArray2<'py, f32>,
        spheres: PyReadonlyArray2<'py, f32>,
        lights: PyReadonlyArray2<'py, f32>,
        medium: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<()> {
        let err = |m: &str| PyRuntimeError::new_err(m.to_string());
        let w_sl = walls.as_slice().map_err(|_| err("walls must be C-contiguous f32"))?;
        let b_sl = boxes.as_slice().map_err(|_| err("boxes must be C-contiguous f32"))?;
        let s_sl = spheres.as_slice().map_err(|_| err("spheres must be C-contiguous f32"))?;
        let l_sl = lights.as_slice().map_err(|_| err("lights must be C-contiguous f32"))?;
        let m_sl = medium.as_slice().map_err(|_| err("medium must be C-contiguous f32"))?;
        let nb = boxes.shape()[0];
        let ns = spheres.shape()[0];
        let nl = lights.shape()[0];

        let cu_sc = CudaMcScene::upload_raw(&self.eng, w_sl, b_sl, nb, s_sl, ns, l_sl, nl, m_sl)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        self.scene = Some(cu_sc);
        self.cpu_scene = Some(build_mc_scene_cpu(w_sl, b_sl, nb, s_sl, ns, l_sl, nl, m_sl));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (n_steps, cam_pos, look_at, up, fov_deg=72.0, aspect=1.0, num_train_rays=2048, lr_start=0.015, lr_end=0.004, wd=1e-4, ema_max=0.94, seed_base=5000, blind_zero=false, use_tail_bootstrap=true, cache_indirect=true))]
    pub fn step_online_n(
        &mut self,
        n_steps: usize,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        aspect: f32,
        num_train_rays: usize,
        lr_start: f32,
        lr_end: f32,
        wd: f32,
        ema_max: f32,
        seed_base: u64,
        blind_zero: bool,
        use_tail_bootstrap: bool,
        cache_indirect: bool,
    ) -> PyResult<f64> {
        let sc = self.scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_scene first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        self.ws
            .step_online_n(
                &self.eng,
                &self.k_mc,
                sc,
                &cam,
                aspect,
                n_steps,
                num_train_rays,
                lr_start,
                lr_end,
                wd,
                ema_max,
                seed_base,
                blind_zero,
                use_tail_bootstrap,
                cache_indirect,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cam_pos, look_at, up, fov_deg=72.0, width=256, height=256, spp=8, max_bounces=12, seed=1))]
    pub fn render_pure_mc<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        width: usize,
        height: usize,
        spp: usize,
        max_bounces: usize,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, f64)> {
        let sc = self.scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_scene first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let res = self
            .ws
            .render_pure_mc(&self.eng, &self.k_mc, sc, &cam, width, height, spp, max_bounces, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let arr = res
            .hdr
            .into_pyarray(py)
            .reshape([height, width, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape hdr failed: {e}")))?;
        Ok((arr, res.elapsed_ms))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cam_pos, look_at, up, fov_deg=72.0, width=256, height=256, spp=1, max_short_bounces=0, seed=1, blind_zero=false, cache_indirect=true))]
    pub fn render_with_nrc<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        width: usize,
        height: usize,
        spp: usize,
        max_short_bounces: usize,
        seed: u64,
        blind_zero: bool,
        cache_indirect: bool,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, f64)> {
        let sc = self.scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_scene first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let res = self
            .ws
            .render_with_nrc(
                &self.eng,
                &self.k_mc,
                sc,
                &cam,
                width,
                height,
                spp,
                max_short_bounces,
                seed,
                blind_zero,
                cache_indirect,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let arr = res
            .hdr
            .into_pyarray(py)
            .reshape([height, width, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape hdr failed: {e}")))?;
        Ok((arr, res.elapsed_ms))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cam_pos, look_at, up, fov_deg=72.0, width=64, height=64, spp=32, max_bounces=12, seed=1))]
    pub fn render_pure_mc_cpu<'py>(
        &self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        width: usize,
        height: usize,
        spp: usize,
        max_bounces: usize,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, f64)> {
        let sc = self.cpu_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_scene first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let res = render_mc_3d_cpu(sc, &cam, width, height, spp, max_bounces, seed);
        let arr = res
            .hdr
            .into_pyarray(py)
            .reshape([height, width, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape cpu hdr failed: {e}")))?;
        Ok((arr, res.elapsed_ms))
    }
}

#[pymodule]
fn nlo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = optimize_lamp_powers_3d_cpu;
    m.add_class::<RustCpuSolver>()?;
    m.add_class::<RustCudaSolver>()?;
    m.add_class::<RustCpuSolver3D>()?;
    m.add_class::<RustCudaSolver3D>()?;
    m.add_class::<RustMcNrcSolver3D>()?;
    Ok(())
}
