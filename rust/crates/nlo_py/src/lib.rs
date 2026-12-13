//! Python PyO3 + NumPy bridge (`import nlo_rs`) to zero-allocation Rust CPU & CUDA solvers.

use nlo_core::nlom::UfnoWeights;
use nlo_core::scene::SceneFields;
use nlo_core::solvers_cpu::{
    solve_anderson as cpu_anderson, solve_bicgstab as cpu_bicgstab, solve_fgmres_cpu,
    solve_source_iteration as cpu_si, SolveResult,
};
use nlo_core::transport_cpu::CpuTransport;
use nlo_core::ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
use nlo_cuda::{
    CudaEngine, CudaKrylovWorkspace, CudaSceneCache, CudaUfnoCache, CudaUfnoWeights, CudaUfnoWorkspace,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray4, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4,
    PyUntypedArrayMethods,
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
    #[pyo3(signature = (method, solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g, num_dirs, max_sweeps, tol=None, theta_offset=0.0))]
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
    ) -> PyResult<(Bound<'py, PyArray4<f32>>, usize, f32, f64, Bound<'py, PyArray1<f32>>)> {
        let sc = make_scene(solid, albedo, wall_emission, sigma_a, sigma_s, vol_emission, phase_g)?;
        let (h, w, c) = (sc.height, sc.width, sc.channels);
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
            "bicgstab" => kw.solve_bicgstab(&self.eng, &cu_sc, max_sweeps, tol),
            "gmres" => kw.solve_fgmres(&self.eng, &cu_sc, None, max_sweeps, tol, false),
            "ufno_fgmres" | "blind_zero" => {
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
                kw.solve_fgmres(&self.eng, &cu_sc, Some((cw, &u_cache, uws)), max_sweeps, tol, method == "blind_zero")
            }
            other => return Err(PyRuntimeError::new_err(format!("Unknown solver method: {other}"))),
        }
        .map_err(|e| PyRuntimeError::new_err(format!("CUDA solve error: {e:?}")))?;

        pack_result(py, res, num_dirs, c, h, w)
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

#[pymodule]
fn nlo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustCpuSolver>()?;
    m.add_class::<RustCudaSolver>()?;
    Ok(())
}
