//! Python PyO3 + NumPy bridge (`import nlo_rs`) to zero-allocation Rust CPU & CUDA solvers.

use nlo_core::bvh_mesh::{generate_game_scene, GameMeshScene, GameSceneFamily};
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
use nlo_cuda::cuda_game_gi::{CudaBvhScene, CudaGameGiKernels, CudaGameGiWorkspace, GameGiConfig};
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
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::path::Path;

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

#[pyclass(unsendable)]
pub struct RustGameGiEngine {
    eng: CudaEngine,
    k_gi: CudaGameGiKernels,
    k_mc: CudaMcNrcKernels,
    ws: CudaGameGiWorkspace,
    base_scene: Option<GameMeshScene>,
    cur_scene: Option<GameMeshScene>,
    cu_scene: Option<CudaBvhScene>,
}

impl RustGameGiEngine {
    fn upload_scene(&mut self, sc: GameMeshScene) -> PyResult<()> {
        let (cu_sc, _packed) = CudaBvhScene::from_scene(&self.eng, &sc)
            .map_err(|e| PyRuntimeError::new_err(format!("BVH CUDA upload failed: {e:?}")))?;
        self.base_scene = Some(sc.clone());
        self.cur_scene = Some(sc);
        self.cu_scene = Some(cu_sc);
        self.ws.reset_history();
        Ok(())
    }
}

#[pymethods]
impl RustGameGiEngine {
    #[new]
    #[pyo3(signature = (max_train_rays=2048, max_width=1280, max_height=720, seed=42))]
    pub fn new(max_train_rays: usize, max_width: usize, max_height: usize, seed: u64) -> PyResult<Self> {
        let eng = CudaEngine::new(0).map_err(|e| PyRuntimeError::new_err(format!("CUDA init failed: {e:?}")))?;
        let k_gi = CudaGameGiKernels::new(&eng)
            .map_err(|e| PyRuntimeError::new_err(format!("GameGI kernel load failed: {e:?}")))?;
        let k_mc = CudaMcNrcKernels::new(&eng)
            .map_err(|e| PyRuntimeError::new_err(format!("NRC kernel load failed: {e:?}")))?;
        let ws = CudaGameGiWorkspace::new(&eng, max_train_rays, max_width, max_height, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("GameGI workspace failed: {e:?}")))?;
        Ok(Self { eng, k_gi, k_mc, ws, base_scene: None, cur_scene: None, cu_scene: None })
    }

    #[pyo3(signature = (family="ArchVilla", seed=9500, light_scale=1.0, sun_scale=1.0, fog_density=-1.0))]
    pub fn set_preset(
        &mut self,
        family: &str,
        seed: u64,
        light_scale: f32,
        sun_scale: f32,
        fog_density: f32,
    ) -> PyResult<(usize, i32)> {
        let fam = GameSceneFamily::from_name(family)
            .ok_or_else(|| PyRuntimeError::new_err(format!("Unknown game scene family: {family}")))?;
        let mut sc = generate_game_scene(seed, fam);
        if (light_scale - 1.0).abs() > 1e-6 {
            for m in &mut sc.materials {
                for c in &mut m.emission {
                    *c *= light_scale;
                }
            }
        }
        if (sun_scale - 1.0).abs() > 1e-6 {
            for c in &mut sc.env.sun_rad {
                *c *= sun_scale;
            }
        }
        if fog_density >= 0.0 {
            sc.env.fog_sigma_t = fog_density;
        }
        self.upload_scene(sc)?;
        Ok((self.tri_count(), self.emissive_count()))
    }

    pub fn load_obj(&mut self, path: &str) -> PyResult<(usize, i32)> {
        let sc = GameMeshScene::from_obj_file(Path::new(path))
            .map_err(PyRuntimeError::new_err)?;
        self.upload_scene(sc)?;
        Ok((self.tri_count(), self.emissive_count()))
    }

    #[pyo3(signature = (obj_text, mtl_text=None))]
    pub fn load_obj_str(&mut self, obj_text: &str, mtl_text: Option<&str>) -> PyResult<(usize, i32)> {
        let sc = GameMeshScene::from_obj_str(obj_text, mtl_text);
        self.upload_scene(sc)?;
        Ok((self.tri_count(), self.emissive_count()))
    }

    #[pyo3(signature = (light_scale=1.0, sun_scale=1.0, fog_density=-1.0, color_tint=[1.0, 1.0, 1.0]))]
    pub fn update_lighting(
        &mut self,
        light_scale: f32,
        sun_scale: f32,
        fog_density: f32,
        color_tint: [f32; 3],
    ) -> PyResult<()> {
        let base = self.base_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_preset or load_obj first"))?;
        let cu = self.cu_scene.as_mut().ok_or_else(|| PyRuntimeError::new_err("No CUDA scene"))?;
        let mut sc = base.clone();
        for m in &mut sc.materials {
            if m.emission[0] + m.emission[1] + m.emission[2] > 1e-5 {
                m.emission = [
                    m.emission[0] * light_scale * color_tint[0],
                    m.emission[1] * light_scale * color_tint[1],
                    m.emission[2] * light_scale * color_tint[2],
                ];
            }
        }
        sc.env.sun_rad = [
            sc.env.sun_rad[0] * sun_scale * color_tint[0],
            sc.env.sun_rad[1] * sun_scale * color_tint[1],
            sc.env.sun_rad[2] * sun_scale * color_tint[2],
        ];
        if fog_density >= 0.0 {
            sc.env.fog_sigma_t = fog_density;
        }
        let packed = sc.build_bvh();
        cu.update_materials_and_env(&self.eng, &packed, &sc.env)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        self.cur_scene = Some(sc);
        Ok(())
    }

    #[pyo3(signature = (dx, dy, dz, light_scale=1.0, sun_scale=1.0))]
    pub fn shift_lights(&mut self, dx: f32, dy: f32, dz: f32, light_scale: f32, sun_scale: f32) -> PyResult<()> {
        let base = self.base_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_preset or load_obj first"))?;
        let mut sc = base.clone();
        let mats = &sc.materials;
        for t in &mut sc.tris {
            let m = &mats[(t.mat_id as usize).min(mats.len() - 1)];
            if m.emission[0] + m.emission[1] + m.emission[2] > 1e-5 {
                for v in &mut t.v {
                    v[0] += dx;
                    v[1] += dy;
                    v[2] += dz;
                }
            }
        }
        for m in &mut sc.materials {
            if m.emission[0] + m.emission[1] + m.emission[2] > 1e-5 {
                m.emission = [m.emission[0] * light_scale, m.emission[1] * light_scale, m.emission[2] * light_scale];
            }
        }
        sc.env.sun_rad = [sc.env.sun_rad[0] * sun_scale, sc.env.sun_rad[1] * sun_scale, sc.env.sun_rad[2] * sun_scale];
        let (cu_sc, _packed) = CudaBvhScene::from_scene(&self.eng, &sc)
            .map_err(|e| PyRuntimeError::new_err(format!("BVH rebuild failed: {e:?}")))?;
        self.cur_scene = Some(sc);
        self.cu_scene = Some(cu_sc);
        Ok(())
    }

    pub fn default_camera(&self) -> PyResult<([f32; 3], [f32; 3], f32)> {
        let sc = self.cur_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("No scene loaded"))?;
        Ok((sc.default_cam_pos, sc.default_cam_look, sc.default_fov_deg))
    }

    pub fn tri_count(&self) -> usize {
        self.cur_scene.as_ref().map(|s| s.tris.len()).unwrap_or(0)
    }

    pub fn emissive_count(&self) -> i32 {
        self.cu_scene.as_ref().map(|s| s.num_emissives).unwrap_or(0)
    }

    pub fn reset_history(&mut self) {
        self.ws.reset_history();
    }

    #[pyo3(signature = (seed=42, out_bias=-4.0))]
    pub fn reset_all(&mut self, seed: u64, out_bias: f32) -> PyResult<()> {
        self.ws.reset_all(&self.eng, seed, out_bias).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=66.0, aspect=16.0/9.0, n_steps=4, num_rays=2048, lr=0.015, ema_decay=0.90, seed=1, blind_zero=false, max_hash_levels=5))]
    pub fn step_online(
        &mut self,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        aspect: f32,
        n_steps: usize,
        num_rays: usize,
        lr: f32,
        ema_decay: f32,
        seed: u64,
        blind_zero: bool,
        max_hash_levels: usize,
    ) -> PyResult<f64> {
        let cu = self.cu_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_preset or load_obj first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        self.ws
            .step_online_train(&self.eng, &self.k_gi, &self.k_mc, cu, &cam, aspect, n_steps, num_rays, lr, ema_decay, seed, blind_zero, max_hash_levels)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=66.0, width=1280, height=720,
        gi_mode=0, use_restir=true, restir_mode=1, use_svgf=true, use_nrc=true,
        train_steps=2, train_rays=2048, lr=0.015, ema_decay=0.90, max_hash_levels=5,
        blind_zero=false, jitter_aa=true, profile_stages=true, seed=1
    ))]
    pub fn render_frame<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        width: usize,
        height: usize,
        gi_mode: usize,
        use_restir: bool,
        restir_mode: usize,
        use_svgf: bool,
        use_nrc: bool,
        train_steps: usize,
        train_rays: usize,
        lr: f32,
        ema_decay: f32,
        max_hash_levels: usize,
        blind_zero: bool,
        jitter_aa: bool,
        profile_stages: bool,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyDict>)> {
        let cu = self.cu_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_preset or load_obj first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let cfg = GameGiConfig {
            gi_mode,
            use_restir,
            restir_mode,
            use_svgf,
            use_nrc,
            train_steps,
            train_rays,
            lr,
            ema_decay,
            max_hash_levels,
            blind_zero,
            jitter_aa,
            profile_stages,
        };
        let res = self.ws
            .render_frame(&self.eng, &self.k_gi, &self.k_mc, cu, &cam, width, height, &cfg, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let arr = res
            .hdr
            .into_pyarray(py)
            .reshape([height, width, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape hdr failed: {e}")))?;
        let d = PyDict::new(py);
        d.set_item("gbuf_ms", res.gbuf_ms)?;
        d.set_item("restir_ms", res.restir_ms)?;
        d.set_item("nrc_train_ms", res.nrc_train_ms)?;
        d.set_item("nrc_eval_ms", res.nrc_eval_ms)?;
        d.set_item("svgf_ms", res.svgf_ms)?;
        d.set_item("total_ms", res.total_ms)?;
        Ok((arr, d))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=66.0, width=640, height=360, spp=16, max_bounces=10, seed=1))]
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
        let cu = self.cu_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("Call set_preset or load_obj first"))?;
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let (hdr, ms) = self.ws
            .render_pure_mc(&self.eng, &self.k_gi, cu, &cam, width, height, spp, max_bounces, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        let arr = hdr
            .into_pyarray(py)
            .reshape([height, width, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape pure_mc hdr failed: {e}")))?;
        Ok((arr, ms))
    }
}

#[pyclass(unsendable)]
pub struct RustAaaGiEngine {
    eng: CudaEngine,
    kernels: nlo_cuda::cuda_aaa_gi::CudaAaaGiKernels,
    base_scene: Option<nlo_core::tlas_bvh::TlasScene>,
    cur_scene: Option<nlo_core::tlas_bvh::TlasScene>,
    ws: Option<nlo_cuda::cuda_aaa_gi::CudaAaaGiWorkspace>,
    offline_unet_weights: Option<Vec<f32>>,
    wmma_unet_weights: Option<Vec<f32>>,
    wmma2_unet_weights: Option<Vec<f32>>,
    kpcn_weights: Option<Vec<f32>>,
    #[cfg(windows)]
    hwrt: Option<nlo_vk::VkCudaHybridGiEngine>,
}

impl RustAaaGiEngine {
    fn sync_offline_weights_if_loaded(&mut self) -> PyResult<()> {
        if let Some(ref wts) = self.offline_unet_weights {
            if let Some(ws) = self.ws.as_mut() {
                ws.set_offline_unet_weights(&self.eng, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
            #[cfg(windows)]
            if let Some(hw) = self.hwrt.as_mut() {
                hw.cu_ws
                    .set_offline_unet_weights(&hw.cu_eng, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
        }
        if let Some(ref wts) = self.wmma_unet_weights {
            if let Some(ws) = self.ws.as_mut() {
                ws.set_wmma_unet_weights(&self.eng, &self.kernels, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
            #[cfg(windows)]
            if let Some(hw) = self.hwrt.as_mut() {
                hw.cu_ws
                    .set_wmma_unet_weights(&hw.cu_eng, &hw.cu_kernels, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
        }
        if let Some(ref wts) = self.wmma2_unet_weights {
            if let Some(ws) = self.ws.as_mut() {
                ws.set_wmma2_unet_weights(&self.eng, &self.kernels, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
            #[cfg(windows)]
            if let Some(hw) = self.hwrt.as_mut() {
                hw.cu_ws
                    .set_wmma2_unet_weights(&hw.cu_eng, &hw.cu_kernels, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
        }
        if let Some(ref wts) = self.kpcn_weights {
            if let Some(ws) = self.ws.as_mut() {
                ws.set_kpcn_weights(&self.eng, &self.kernels, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
            #[cfg(windows)]
            if let Some(hw) = self.hwrt.as_mut() {
                hw.cu_ws
                    .set_kpcn_weights(&hw.cu_eng, &hw.cu_kernels, wts)
                    .map_err(PyRuntimeError::new_err)?;
            }
        }
        Ok(())
    }

    fn install_scene(
        &mut self,
        sc: nlo_core::tlas_bvh::TlasScene,
        width: usize,
        height: usize,
        seed: u64,
        use_vk_hw_rt: bool,
    ) -> PyResult<()> {
        #[cfg(windows)]
        if use_vk_hw_rt {
            self.ws = None;
            if let Some(hw) = self.hwrt.as_mut() {
                hw.reload_scene(&sc, width, height, seed)
                    .map_err(PyRuntimeError::new_err)?;
            } else {
                let h = nlo_vk::VkCudaHybridGiEngine::new(&sc, width, height, seed)
                    .map_err(PyRuntimeError::new_err)?;
                self.hwrt = Some(h);
            }
            self.base_scene = Some(sc.clone());
            self.cur_scene = Some(sc);
            self.sync_offline_weights_if_loaded()?;
            return Ok(());
        }
        #[cfg(windows)]
        {
            self.hwrt = None;
        }
        #[cfg(not(windows))]
        let _ = use_vk_hw_rt;
        let ws = nlo_cuda::cuda_aaa_gi::CudaAaaGiWorkspace::new(&self.eng, &self.kernels, &sc, width, height, seed)
            .map_err(|e| PyRuntimeError::new_err(format!("AAA workspace init failed: {e:?}")))?;
        self.base_scene = Some(sc.clone());
        self.cur_scene = Some(sc);
        self.ws = Some(ws);
        self.sync_offline_weights_if_loaded()?;
        Ok(())
    }
}

#[pymethods]
impl RustAaaGiEngine {
    #[new]
    #[pyo3(signature = (device_ordinal=0))]
    pub fn new(device_ordinal: usize) -> PyResult<Self> {
        let eng = CudaEngine::new(device_ordinal)
            .map_err(|e| PyRuntimeError::new_err(format!("CUDA init failed: {e:?}")))?;
        let kernels = nlo_cuda::cuda_aaa_gi::CudaAaaGiKernels::new(&eng)
            .map_err(|e| PyRuntimeError::new_err(format!("AAA GI kernels init failed: {e:?}")))?;
        Ok(Self {
            eng,
            kernels,
            base_scene: None,
            cur_scene: None,
            ws: None,
            offline_unet_weights: None,
            wmma_unet_weights: None,
            wmma2_unet_weights: None,
            kpcn_weights: None,
            #[cfg(windows)]
            hwrt: None,
        })
    }

    #[pyo3(signature = (family_name, seed=42, width=1280, height=720, use_vk_hw_rt=false))]
    pub fn set_preset(
        &mut self,
        family_name: &str,
        seed: u64,
        width: usize,
        height: usize,
        use_vk_hw_rt: bool,
    ) -> PyResult<()> {
        let fam = nlo_core::tlas_bvh::AaaSceneFamily::from_name(family_name)
            .ok_or_else(|| PyRuntimeError::new_err(format!("Unknown AAA scene family: {family_name}")))?;
        let sc = nlo_core::tlas_bvh::TlasScene::generate(fam, seed);
        self.install_scene(sc, width, height, seed, use_vk_hw_rt)
    }

    #[pyo3(signature = (obj_text, mtl_text=None, width=1280, height=720, seed=42, use_vk_hw_rt=false))]
    pub fn load_obj_str(
        &mut self,
        obj_text: &str,
        mtl_text: Option<&str>,
        width: usize,
        height: usize,
        seed: u64,
        use_vk_hw_rt: bool,
    ) -> PyResult<()> {
        let sc = nlo_core::tlas_bvh::TlasScene::from_obj_str(obj_text, mtl_text);
        self.install_scene(sc, width, height, seed, use_vk_hw_rt)
    }

    #[pyo3(signature = (path, width=1280, height=720, seed=42, use_vk_hw_rt=true))]
    pub fn load_obj_file(
        &mut self,
        path: &str,
        width: usize,
        height: usize,
        seed: u64,
        use_vk_hw_rt: bool,
    ) -> PyResult<()> {
        let sc = nlo_core::tlas_bvh::TlasScene::from_obj_file(std::path::Path::new(path))
            .map_err(PyRuntimeError::new_err)?;
        self.install_scene(sc, width, height, seed, use_vk_hw_rt)
    }

    #[pyo3(signature = (sun_dir, sun_rad, sun_cos_half=0.9985, sky_horizon=None, sky_zenith=None, fog_sigma_t=-1.0))]
    pub fn set_env_sun(
        &mut self,
        sun_dir: [f32; 3],
        sun_rad: [f32; 3],
        sun_cos_half: f32,
        sky_horizon: Option<[f32; 3]>,
        sky_zenith: Option<[f32; 3]>,
        fog_sigma_t: f32,
    ) -> PyResult<()> {
        let cur = self.cur_scene.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        cur.env.sun_dir = nlo_core::tlas_bvh::v3_norm(sun_dir);
        cur.env.sun_rad = sun_rad;
        cur.env.sun_cos_half = sun_cos_half.clamp(0.95, 0.9999);
        if let Some(sh) = sky_horizon {
            cur.env.sky_horizon = sh;
        }
        if let Some(sz) = sky_zenith {
            cur.env.sky_zenith = sz;
        }
        if fog_sigma_t >= 0.0 {
            cur.env.fog_sigma_t = fog_sigma_t;
        }
        if let Some(base) = self.base_scene.as_mut() {
            base.env = cur.env;
        }
        if let Some(ws) = self.ws.as_mut() {
            ws.upload_dynamic_scene(&self.eng, cur)
                .map_err(|e| PyRuntimeError::new_err(format!("Dynamic env upload failed: {e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.update_dynamic_scene(cur).map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    pub fn animate_scene(&mut self, time_s: f32) -> PyResult<()> {
        let sc = self.cur_scene.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        sc.animate(time_s);
        if let Some(ws) = self.ws.as_mut() {
            ws.upload_dynamic_scene(&self.eng, sc)
                .map_err(|e| PyRuntimeError::new_err(format!("Dynamic TLAS/LBS upload failed: {e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.update_dynamic_scene(sc).map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    #[pyo3(signature = (light_scale=1.0, sun_scale=1.0, fog_density=-1.0, color_tint=[1.0, 1.0, 1.0], sun_dir=None))]
    pub fn update_lighting(
        &mut self,
        light_scale: f32,
        sun_scale: f32,
        fog_density: f32,
        color_tint: [f32; 3],
        sun_dir: Option<[f32; 3]>,
    ) -> PyResult<()> {
        let base = self.base_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        let cur = self.cur_scene.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        for (cm, bm) in cur.materials.iter_mut().zip(base.materials.iter()) {
            if bm.emit[0] + bm.emit[1] + bm.emit[2] > 1e-5 {
                cm.emit = [
                    bm.emit[0] * light_scale * color_tint[0],
                    bm.emit[1] * light_scale * color_tint[1],
                    bm.emit[2] * light_scale * color_tint[2],
                ];
            }
        }
        cur.env.sun_rad = [
            base.env.sun_rad[0] * sun_scale * color_tint[0],
            base.env.sun_rad[1] * sun_scale * color_tint[1],
            base.env.sun_rad[2] * sun_scale * color_tint[2],
        ];
        if let Some(sd) = sun_dir {
            cur.env.sun_dir = nlo_core::tlas_bvh::v3_norm(sd);
        }
        if fog_density >= 0.0 {
            cur.env.fog_sigma_t = fog_density;
        }
        if let Some(ws) = self.ws.as_mut() {
            ws.upload_dynamic_scene(&self.eng, cur)
                .map_err(|e| PyRuntimeError::new_err(format!("Dynamic lighting upload failed: {e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.update_dynamic_scene(cur).map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    pub fn default_camera(&self) -> PyResult<([f32; 3], [f32; 3], f32)> {
        let sc = self.cur_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        Ok((sc.default_cam_pos, sc.default_cam_look, sc.default_fov_deg))
    }

    pub fn effective_tri_count(&self) -> usize {
        self.cur_scene.as_ref().map(|s| s.effective_instanced_tris()).unwrap_or(0)
    }

    pub fn unique_tri_count(&self) -> usize {
        self.cur_scene.as_ref().map(|s| s.unique_blas_tris()).unwrap_or(0)
    }

    pub fn instance_count(&self) -> usize {
        self.cur_scene.as_ref().map(|s| s.instances.len()).unwrap_or(0)
    }

    pub fn emissive_count(&self) -> usize {
        if let Some(w) = self.ws.as_ref() {
            return w.num_emissives;
        }
        #[cfg(windows)]
        if let Some(h) = self.hwrt.as_ref() {
            return h.cu_ws.num_emissives;
        }
        0
    }

    pub fn reset_temporal(&mut self) {
        if let Some(ws) = self.ws.as_mut() {
            ws.reset_temporal();
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.reset_temporal();
        }
    }

    #[pyo3(signature = (seed=42))]
    pub fn reset_cache(&mut self, seed: u64) -> PyResult<()> {
        if let Some(ws) = self.ws.as_mut() {
            ws.reset_cache(&self.eng, &self.kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            ws.reset_temporal();
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.reset_cache(seed).map_err(PyRuntimeError::new_err)?;
            hw.reset_temporal();
        }
        Ok(())
    }

    #[pyo3(signature = (seed=42))]
    pub fn randomize_kpn_weights(&mut self, seed: u64) -> PyResult<()> {
        if let Some(ws) = self.ws.as_mut() {
            ws.randomize_kpn_weights(&self.eng, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.randomize_kpn_weights(seed).map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    pub fn read_uncertainty_map<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_ref() {
            let v = hw.read_uncertainty_map().map_err(PyRuntimeError::new_err)?;
            return v
                .into_pyarray(py)
                .reshape([hw.height, hw.width, 4])
                .map_err(|e| PyRuntimeError::new_err(format!("reshape unc failed: {e}")));
        }
        let ws = self.ws.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
        let v = ws
            .read_uncertainty_map(&self.eng)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        v.into_pyarray(py)
            .reshape([ws.height, ws.width, 4])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape unc failed: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=55.0,
        gi_mode=2, use_restir=true, restir_mode=1, use_alias_table=true,
        use_fp16_wmma=true, dual_lobe=true, use_svgf=true, use_nrc=true,
        train_steps=2, train_rays=2048, lr=0.015, ema_decay=0.90, max_hash_levels=5,
        blind_zero=false, jitter_aa=true, profile_stages=true, exposure=1.0, seed=1,
        tau_unc=0.35, unc_mode=0, use_hwrt=false, use_shadow_head=false,
        fast_opts=0, train_every=1, warmup_frames=0, steady_steps=0, cv_max_levels=0,
        nvc_mode=0, nvc_p_uni=0.5
    ))]
    pub fn render_frame<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        gi_mode: usize,
        use_restir: bool,
        restir_mode: usize,
        use_alias_table: bool,
        use_fp16_wmma: bool,
        dual_lobe: bool,
        use_svgf: bool,
        use_nrc: bool,
        train_steps: usize,
        train_rays: usize,
        lr: f32,
        ema_decay: f32,
        max_hash_levels: usize,
        blind_zero: bool,
        jitter_aa: bool,
        profile_stages: bool,
        exposure: f32,
        seed: u64,
        tau_unc: f32,
        unc_mode: usize,
        use_hwrt: bool,
        use_shadow_head: bool,
        fast_opts: u32,
        train_every: usize,
        warmup_frames: usize,
        steady_steps: usize,
        cv_max_levels: usize,
        nvc_mode: usize,
        nvc_p_uni: f32,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyDict>)> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let cfg = nlo_cuda::cuda_aaa_gi::AaaGiConfig {
            gi_mode,
            use_restir,
            restir_mode,
            use_alias_table,
            use_fp16_wmma,
            dual_lobe,
            use_svgf,
            use_nrc,
            train_steps,
            train_rays,
            lr,
            ema_decay,
            max_hash_levels,
            blind_zero,
            jitter_aa,
            profile_stages,
            exposure,
            tau_unc,
            unc_mode,
            use_shadow_head,
            fast_opts,
            train_every,
            warmup_frames,
            steady_steps,
            cv_max_levels,
            nvc_mode,
            nvc_p_uni,
        };
        #[cfg(windows)]
        let res = if use_hwrt {
            let hw = self.hwrt.as_mut().ok_or_else(|| {
                PyRuntimeError::new_err("Vulkan HW RT not initialized; call set_preset(..., use_vk_hw_rt=True)")
            })?;
            hw.render_frame_hwrt(&cam, cfg, seed, 0, true)
                .map_err(PyRuntimeError::new_err)?
        } else if let Some(ws) = self.ws.as_mut() {
            ws.render_frame(&self.eng, &self.kernels, &cam, cfg, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
        } else if let Some(hw) = self.hwrt.as_mut() {
            hw.cu_ws
                .render_frame(&hw.cu_eng, &hw.cu_kernels, &cam, cfg, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace"));
        };
        #[cfg(not(windows))]
        let res = {
            let _ = use_hwrt;
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
            ws.render_frame(&self.eng, &self.kernels, &cam, cfg, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
        };
        let arr = res
            .hdr
            .into_pyarray(py)
            .reshape([res.height, res.width, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape hdr failed: {e}")))?;
        let d = PyDict::new(py);
        d.set_item("gbuf_ms", res.gbuf_ms)?;
        d.set_item("restir_ms", res.restir_ms)?;
        d.set_item("nrc_train_ms", res.nrc_train_ms)?;
        d.set_item("nrc_eval_ms", res.nrc_eval_ms)?;
        d.set_item("svgf_ms", res.svgf_ms)?;
        d.set_item("total_ms", res.total_ms)?;
        d.set_item("gpu_only_ms", res.gpu_only_ms)?;
        d.set_item("solver_ms", res.solver_ms)?;
        d.set_item("taa_ms", res.taa_ms)?;
        d.set_item("nedo_did_train", res.nedo_did_train)?;
        d.set_item("glossy_rays_skipped", res.glossy_rays_skipped)?;
        d.set_item("glossy_rays_traced", res.glossy_rays_traced)?;
        d.set_item("diffuse_rays_skipped", res.diffuse_rays_skipped)?;
        d.set_item("diffuse_rays_traced", res.diffuse_rays_traced)?;
        d.set_item("shad_rays_skipped", res.shad_rays_skipped)?;
        d.set_item("shad_rays_traced", res.shad_rays_traced)?;
        d.set_item("nvc_rs_traced", res.nvc_rs_traced)?;
        d.set_item("nvc_rs_active", res.nvc_rs_active)?;
        d.set_item("nvc_sh_traced", res.nvc_sh_traced)?;
        d.set_item("nvc_sh_active", res.nvc_sh_active)?;
        Ok((arr, d))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (node_mode=1, cap_mode=0, n_tiles=4, lr=0.01, eps=0.05, wd_edge=1e-4, max_grad_norm=5.0, seed=42))]
    pub fn configure_nedo(
        &mut self,
        node_mode: i32,
        cap_mode: i32,
        n_tiles: usize,
        lr: f32,
        eps: f32,
        wd_edge: f32,
        max_grad_norm: f32,
        seed: u64,
    ) -> PyResult<()> {
        let cfg = nlo_cuda::cuda_aaa_gi::NedoConfig {
            node_mode,
            cap_mode,
            lobe_mode: 0,
            cap_d: cap_mode,
            cap_s: cap_mode,
            train_every: 1,
            n_tiles,
            lr,
            eps,
            wd_edge,
            max_grad_norm,
        };
        if let Some(ws) = self.ws.as_mut() {
            ws.configure_nedo(&self.eng, &self.kernels, cfg, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.configure_nedo(cfg, seed)
                .map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    #[pyo3(signature = (cap_mode=0, node_mode=1, use_rbar=false, seed=37))]
    pub fn nedo_audit_invariants<'py>(
        &mut self,
        py: Python<'py>,
        cap_mode: i32,
        node_mode: i32,
        use_rbar: bool,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let res = if let Some(ws) = self.ws.as_mut() {
            ws.nedo_audit_invariants(&self.eng, &self.kernels, cap_mode, node_mode, use_rbar, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
        } else {
            #[cfg(windows)]
            {
                let hw = self.hwrt.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
                hw.nedo_audit_invariants(cap_mode, node_mode, use_rbar, seed)
                    .map_err(PyRuntimeError::new_err)?
            }
            #[cfg(not(windows))]
            {
                return Err(PyRuntimeError::new_err("No AAA workspace"));
            }
        };
        let d = PyDict::new(py);
        d.set_item("sym_err", res.0)?;
        d.set_item("max_prin_viol", res.1)?;
        d.set_item("cons_err", res.2)?;
        d.set_item("init_parity_err", res.3)?;
        d.set_item("max_rel_fd", res.4)?;
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (lobe_mode=1, cap_d=2, cap_s=0, train_every=4, n_tiles=4, lr=0.03, eps=0.05, wd_edge=1e-4, max_grad_norm=5.0, seed=42))]
    pub fn configure_nedo38(
        &mut self,
        lobe_mode: i32,
        cap_d: i32,
        cap_s: i32,
        train_every: usize,
        n_tiles: usize,
        lr: f32,
        eps: f32,
        wd_edge: f32,
        max_grad_norm: f32,
        seed: u64,
    ) -> PyResult<()> {
        let cfg = nlo_cuda::cuda_aaa_gi::NedoConfig {
            node_mode: 2,
            cap_mode: cap_s,
            lobe_mode,
            cap_d,
            cap_s,
            train_every,
            n_tiles,
            lr,
            eps,
            wd_edge,
            max_grad_norm,
        };
        if let Some(ws) = self.ws.as_mut() {
            ws.configure_nedo(&self.eng, &self.kernels, cfg, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.configure_nedo(cfg, seed)
                .map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    #[pyo3(signature = (cap_d=2, cap_s=0, spec_only=false, seed=38))]
    pub fn nedo38_audit_invariants<'py>(
        &mut self,
        py: Python<'py>,
        cap_d: i32,
        cap_s: i32,
        spec_only: bool,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let res = if let Some(ws) = self.ws.as_mut() {
            ws.nedo38_audit_invariants(&self.eng, &self.kernels, cap_d, cap_s, spec_only, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
        } else {
            #[cfg(windows)]
            {
                let hw = self.hwrt.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
                hw.nedo38_audit_invariants(cap_d, cap_s, spec_only, seed)
                    .map_err(PyRuntimeError::new_err)?
            }
            #[cfg(not(windows))]
            {
                return Err(PyRuntimeError::new_err("No AAA workspace"));
            }
        };
        let d = PyDict::new(py);
        d.set_item("sym_err", res.0)?;
        d.set_item("max_prin_viol", res.1)?;
        d.set_item("cons_err", res.2)?;
        d.set_item("init_parity_err", res.3)?;
        d.set_item("max_rel_fd", res.4)?;
        Ok(d)
    }

    #[pyo3(signature = (cap_mode=2, pass_k=0, use_live_gb=false, seed=39))]
    pub fn lean_sym_spec_audit_invariants<'py>(
        &mut self,
        py: Python<'py>,
        cap_mode: i32,
        pass_k: i32,
        use_live_gb: bool,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let res = if let Some(ws) = self.ws.as_mut() {
            ws.lean_sym_spec_audit_invariants(&self.eng, &self.kernels, cap_mode, pass_k, use_live_gb, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?
        } else {
            #[cfg(windows)]
            {
                let hw = self.hwrt.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
                hw.lean_sym_spec_audit_invariants(cap_mode, pass_k, use_live_gb, seed)
                    .map_err(PyRuntimeError::new_err)?
            }
            #[cfg(not(windows))]
            {
                return Err(PyRuntimeError::new_err("No AAA workspace"));
            }
        };
        let d = PyDict::new(py);
        d.set_item("sym_err", res.0)?;
        d.set_item("max_prin_viol", res.1)?;
        d.set_item("cons_err", res.2)?;
        d.set_item("smem_vs_ref_max_abs", res.3)?;
        Ok(d)
    }

    pub fn set_offline_unet_weights(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
        let sl = weights
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("weights must be contiguous 1D f32 array"))?;
        if sl.len() != nlo_cuda::cuda_aaa_gi::UNET_TOTAL_PARAMS {
            return Err(PyRuntimeError::new_err(format!(
                "expected {} weights, got {}",
                nlo_cuda::cuda_aaa_gi::UNET_TOTAL_PARAMS,
                sl.len()
            )));
        }
        self.offline_unet_weights = Some(sl.to_vec());
        self.sync_offline_weights_if_loaded()
    }

    #[pyo3(signature = (seed=42))]
    pub fn clear_offline_unet_weights(&mut self, seed: u64) -> PyResult<()> {
        self.offline_unet_weights = None;
        if let Some(ws) = self.ws.as_mut() {
            ws.clear_offline_unet_weights(&self.eng, &self.kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.cu_ws
                .clear_offline_unet_weights(&hw.cu_eng, &hw.cu_kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        Ok(())
    }

    pub fn run_unet_forward<'py>(
        &mut self,
        py: Python<'py>,
        input_nchw: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let sh = input_nchw.shape();
        let inp = input_nchw
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("input_nchw must be C-contiguous f32"))?;
        #[cfg(windows)]
        let (out, h, w) = if let Some(ws) = self.ws.as_mut() {
            if sh != [nlo_cuda::cuda_aaa_gi::UNET_IN_CH, ws.height, ws.width] {
                return Err(PyRuntimeError::new_err(format!(
                    "expected shape [{}, {}, {}], got {:?}",
                    nlo_cuda::cuda_aaa_gi::UNET_IN_CH,
                    ws.height,
                    ws.width,
                    sh
                )));
            }
            let o = ws.run_unet_forward(&self.eng, &self.kernels, inp).map_err(PyRuntimeError::new_err)?;
            (o, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            if sh != [nlo_cuda::cuda_aaa_gi::UNET_IN_CH, hw.height, hw.width] {
                return Err(PyRuntimeError::new_err(format!(
                    "expected shape [{}, {}, {}], got {:?}",
                    nlo_cuda::cuda_aaa_gi::UNET_IN_CH,
                    hw.height,
                    hw.width,
                    sh
                )));
            }
            let o = hw.cu_ws.run_unet_forward(&hw.cu_eng, &hw.cu_kernels, inp).map_err(PyRuntimeError::new_err)?;
            (o, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (out, h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            let o = ws.run_unet_forward(&self.eng, &self.kernels, inp).map_err(PyRuntimeError::new_err)?;
            (o, ws.height, ws.width)
        };
        out.into_pyarray(py)
            .reshape([nlo_cuda::cuda_aaa_gi::UNET_OUT_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape unet out failed: {e}")))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=55.0,
        gi_mode=13, train_steps=2, train_rays=2048, lr=0.015, ema_decay=0.90,
        seed=1, spp=256
    ))]
    pub fn capture_offline_unet_sample<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        gi_mode: usize,
        train_steps: usize,
        train_rays: usize,
        lr: f32,
        ema_decay: f32,
        seed: u64,
        spp: usize,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>)> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let mut cfg = nlo_cuda::cuda_aaa_gi::AaaGiConfig::default();
        cfg.gi_mode = gi_mode;
        cfg.use_restir = false;
        cfg.use_svgf = false;
        cfg.use_nrc = gi_mode != 13;
        cfg.train_steps = train_steps;
        cfg.train_rays = train_rays;
        cfg.lr = lr;
        cfg.ema_decay = ema_decay;
        cfg.profile_stages = false;
        #[cfg(windows)]
        let (u_in, aux10, gt, h, w) = if let Some(ws) = self.ws.as_mut() {
            let (a, b, c) = ws
                .capture_offline_unet_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, c, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let (a, b, c) = hw
                .cu_ws
                .capture_offline_unet_sample(&hw.cu_eng, &hw.cu_kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, c, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (u_in, aux10, gt, h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            let (a, b, c) = ws
                .capture_offline_unet_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, c, ws.height, ws.width)
        };
        let a_in = u_in.into_pyarray(py).reshape([nlo_cuda::cuda_aaa_gi::UNET_IN_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape u_in failed: {e}")))?;
        let a_aux = aux10.into_pyarray(py).reshape([10, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape aux10 failed: {e}")))?;
        let a_gt = gt.into_pyarray(py).reshape([h, w, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape gt failed: {e}")))?;
        Ok((a_in, a_aux, a_gt))
    }

    pub fn set_wmma_unet_weights(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
        let sl = weights
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("weights must be contiguous 1D f32 array"))?;
        if sl.len() != nlo_cuda::cuda_aaa_gi::NRW_TOTAL_PARAMS {
            return Err(PyRuntimeError::new_err(format!(
                "expected {} WMMA weights, got {}",
                nlo_cuda::cuda_aaa_gi::NRW_TOTAL_PARAMS,
                sl.len()
            )));
        }
        self.wmma_unet_weights = Some(sl.to_vec());
        self.sync_offline_weights_if_loaded()
    }

    #[pyo3(signature = (seed=42))]
    pub fn clear_wmma_unet_weights(&mut self, seed: u64) -> PyResult<()> {
        self.wmma_unet_weights = None;
        if let Some(ws) = self.ws.as_mut() {
            ws.clear_wmma_unet_weights(&self.eng, &self.kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.cu_ws
                .clear_wmma_unet_weights(&hw.cu_eng, &hw.cu_kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        Ok(())
    }

    pub fn run_wmma_unet_forward<'py>(
        &mut self,
        py: Python<'py>,
        pix24_nchw: PyReadonlyArray3<'py, f32>,
        h_prev_nchw: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>)> {
        let pix = pix24_nchw
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("pix24_nchw must be contiguous f32 [24, H, W]"))?;
        let hpv = h_prev_nchw
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("h_prev_nchw must be contiguous f32 [16, H/2, W/2]"))?;
        let sh_p = pix24_nchw.shape();
        let sh_h = h_prev_nchw.shape();
        #[cfg(windows)]
        let ((raw8, h_curr), h, w) = if let Some(ws) = self.ws.as_mut() {
            let (h2, w2) = ((ws.height / 2).max(1), (ws.width / 2).max(1));
            if sh_p != [nlo_cuda::cuda_aaa_gi::NRW_IN_CH, ws.height, ws.width] {
                return Err(PyRuntimeError::new_err(format!("expected pix24 shape [{}, {}, {}], got {:?}", nlo_cuda::cuda_aaa_gi::NRW_IN_CH, ws.height, ws.width, sh_p)));
            }
            if sh_h != [nlo_cuda::cuda_aaa_gi::NRW_H_CH, h2, w2] {
                return Err(PyRuntimeError::new_err(format!("expected h_prev shape [{}, {}, {}], got {:?}", nlo_cuda::cuda_aaa_gi::NRW_H_CH, h2, w2, sh_h)));
            }
            let o = ws.run_wmma_unet_forward(&self.eng, &self.kernels, pix, hpv).map_err(PyRuntimeError::new_err)?;
            (o, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let (h2, w2) = ((hw.height / 2).max(1), (hw.width / 2).max(1));
            if sh_p != [nlo_cuda::cuda_aaa_gi::NRW_IN_CH, hw.height, hw.width] {
                return Err(PyRuntimeError::new_err(format!("expected pix24 shape [{}, {}, {}], got {:?}", nlo_cuda::cuda_aaa_gi::NRW_IN_CH, hw.height, hw.width, sh_p)));
            }
            if sh_h != [nlo_cuda::cuda_aaa_gi::NRW_H_CH, h2, w2] {
                return Err(PyRuntimeError::new_err(format!("expected h_prev shape [{}, {}, {}], got {:?}", nlo_cuda::cuda_aaa_gi::NRW_H_CH, h2, w2, sh_h)));
            }
            let o = hw.cu_ws.run_wmma_unet_forward(&hw.cu_eng, &hw.cu_kernels, pix, hpv).map_err(PyRuntimeError::new_err)?;
            (o, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let ((raw8, h_curr), h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            let (h2, w2) = ((ws.height / 2).max(1), (ws.width / 2).max(1));
            if sh_p != [nlo_cuda::cuda_aaa_gi::NRW_IN_CH, ws.height, ws.width] {
                return Err(PyRuntimeError::new_err(format!("expected pix24 shape [{}, {}, {}], got {:?}", nlo_cuda::cuda_aaa_gi::NRW_IN_CH, ws.height, ws.width, sh_p)));
            }
            if sh_h != [nlo_cuda::cuda_aaa_gi::NRW_H_CH, h2, w2] {
                return Err(PyRuntimeError::new_err(format!("expected h_prev shape [{}, {}, {}], got {:?}", nlo_cuda::cuda_aaa_gi::NRW_H_CH, h2, w2, sh_h)));
            }
            let o = ws.run_wmma_unet_forward(&self.eng, &self.kernels, pix, hpv).map_err(PyRuntimeError::new_err)?;
            (o, ws.height, ws.width)
        };
        let a_raw = raw8
            .into_pyarray(py)
            .reshape([nlo_cuda::cuda_aaa_gi::NRW_OUT_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape raw8 failed: {e}")))?;
        let a_h = h_curr
            .into_pyarray(py)
            .reshape([nlo_cuda::cuda_aaa_gi::NRW_H_CH, (h / 2).max(1), (w / 2).max(1)])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape h_curr failed: {e}")))?;
        Ok((a_raw, a_h))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos,
        look_at,
        up=[0.0, 1.0, 0.0],
        fov_deg=55.0,
        gi_mode=15,
        use_nrc=true,
        dual_lobe=true,
        train_steps=3,
        train_rays=2048,
        lr=0.008,
        ema_decay=0.985,
        seed=1,
        spp=256
    ))]
    pub fn capture_wmma_unet_sample<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        gi_mode: usize,
        use_nrc: bool,
        dual_lobe: bool,
        train_steps: usize,
        train_rays: usize,
        lr: f32,
        ema_decay: f32,
        seed: u64,
        spp: usize,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<i32>>, Bound<'py, PyArray3<f32>>)> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let mut cfg = nlo_cuda::cuda_aaa_gi::AaaGiConfig::default();
        cfg.gi_mode = gi_mode;
        cfg.use_restir = false;
        cfg.use_svgf = false;
        cfg.use_nrc = use_nrc;
        cfg.dual_lobe = dual_lobe;
        cfg.train_steps = train_steps;
        cfg.train_rays = train_rays;
        cfg.lr = lr;
        cfg.ema_decay = ema_decay;
        cfg.profile_stages = false;
        #[cfg(windows)]
        let (pix24, aux16, warp_idx, gt, h, w) = if let Some(ws) = self.ws.as_mut() {
            let (a, b, widx, c) = ws
                .capture_wmma_unet_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, widx, c, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let _ = hw
                .render_frame_hwrt(&cam, cfg, seed, 0, false)
                .map_err(|e| PyRuntimeError::new_err(format!("hwrt capture frame: {e}")))?;
            let (a, b, widx, c) = hw
                .cu_ws
                .capture_wmma_unet_buffers(&hw.cu_eng, &hw.cu_kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, widx, c, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (pix24, aux16, warp_idx, gt, h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            let (a, b, widx, c) = ws
                .capture_wmma_unet_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, widx, c, ws.height, ws.width)
        };
        let a_in = pix24.into_pyarray(py).reshape([nlo_cuda::cuda_aaa_gi::NRW_IN_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape pix24 failed: {e}")))?;
        let a_aux = aux16.into_pyarray(py).reshape([16, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape aux16 failed: {e}")))?;
        let a_w = warp_idx.into_pyarray(py).reshape([(h / 2).max(1), (w / 2).max(1)])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape warp_idx failed: {e}")))?;
        let a_gt = gt.into_pyarray(py).reshape([h, w, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape gt failed: {e}")))?;
        Ok((a_in, a_aux, a_w, a_gt))
    }

    pub fn set_wmma2_unet_weights(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
        let sl = weights
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("weights must be contiguous 1D f32 array"))?;
        if sl.len() != nlo_cuda::cuda_aaa_gi::NRW_TOTAL_PARAMS {
            return Err(PyRuntimeError::new_err(format!(
                "expected {} WMMA2 weights, got {}",
                nlo_cuda::cuda_aaa_gi::NRW_TOTAL_PARAMS,
                sl.len()
            )));
        }
        self.wmma2_unet_weights = Some(sl.to_vec());
        self.sync_offline_weights_if_loaded()
    }

    #[pyo3(signature = (seed=42))]
    pub fn clear_wmma2_unet_weights(&mut self, seed: u64) -> PyResult<()> {
        self.wmma2_unet_weights = None;
        if let Some(ws) = self.ws.as_mut() {
            ws.clear_wmma2_unet_weights(&self.eng, &self.kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.cu_ws
                .clear_wmma2_unet_weights(&hw.cu_eng, &hw.cu_kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos,
        look_at,
        up=[0.0, 1.0, 0.0],
        fov_deg=55.0,
        gi_mode=16,
        use_nrc=true,
        dual_lobe=true,
        train_steps=2,
        train_rays=2048,
        lr=0.014,
        ema_decay=0.97,
        seed=1,
        spp=256
    ))]
    pub fn capture_wmma2_unet_sample<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        gi_mode: usize,
        use_nrc: bool,
        dual_lobe: bool,
        train_steps: usize,
        train_rays: usize,
        lr: f32,
        ema_decay: f32,
        seed: u64,
        spp: usize,
    ) -> PyResult<(
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray3<f32>>,
    )> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let mut cfg = nlo_cuda::cuda_aaa_gi::AaaGiConfig::default();
        cfg.gi_mode = gi_mode;
        cfg.use_restir = false;
        cfg.use_svgf = false;
        cfg.use_nrc = use_nrc;
        cfg.dual_lobe = dual_lobe;
        cfg.train_steps = train_steps;
        cfg.train_rays = train_rays;
        cfg.lr = lr;
        cfg.ema_decay = ema_decay;
        cfg.profile_stages = false;
        #[cfg(windows)]
        let (pix24, aux39, warp_full, spec_warp_full, warp_h2, gt, h, w) = if let Some(ws) = self.ws.as_mut() {
            let (a, b, wf, swf, wh2, c) = ws
                .capture_wmma2_unet_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, wf, swf, wh2, c, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let _ = hw
                .render_frame_hwrt(&cam, cfg, seed, 0, false)
                .map_err(|e| PyRuntimeError::new_err(format!("hwrt wmma2 capture frame: {e}")))?;
            let (a, b, wf, swf, wh2, c) = hw
                .cu_ws
                .capture_wmma2_unet_buffers(&hw.cu_eng, &hw.cu_kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, wf, swf, wh2, c, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (pix24, aux39, warp_full, spec_warp_full, warp_h2, gt, h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            let (a, b, wf, swf, wh2, c) = ws
                .capture_wmma2_unet_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (a, b, wf, swf, wh2, c, ws.height, ws.width)
        };
        let a_in = pix24.into_pyarray(py).reshape([nlo_cuda::cuda_aaa_gi::NRW_IN_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape pix24 failed: {e}")))?;
        let a_aux = aux39.into_pyarray(py).reshape([nlo_cuda::cuda_aaa_gi::NRW2_AUX_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape aux39 failed: {e}")))?;
        let a_wf = warp_full.into_pyarray(py).reshape([h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape warp_full failed: {e}")))?;
        let a_swf = spec_warp_full.into_pyarray(py).reshape([h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape spec_warp_full failed: {e}")))?;
        let a_wh2 = warp_h2.into_pyarray(py).reshape([(h / 2).max(1), (w / 2).max(1)])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape warp_h2 failed: {e}")))?;
        let a_gt = gt.into_pyarray(py).reshape([h, w, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape gt failed: {e}")))?;
        Ok((a_in, a_aux, a_wf, a_swf, a_wh2, a_gt))
    }

    /// exp_041b: Set GGX alpha_min floor in `tlas_trace.cu` (0.012 legacy frosted, 0.001 true mirror).
    pub fn set_ggx_alpha_min(&mut self, val: f32) -> PyResult<()> {
        #[cfg(windows)]
        if let Some(ws) = self.ws.as_mut() {
            return ws
                .set_ggx_alpha_min(&self.eng, &self.kernels, val)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")));
        } else if let Some(hw) = self.hwrt.as_mut() {
            return hw
                .cu_ws
                .set_ggx_alpha_min(&hw.cu_eng, &hw.cu_kernels, val)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")));
        }
        #[cfg(not(windows))]
        if let Some(ws) = self.ws.as_mut() {
            return ws
                .set_ggx_alpha_min(&self.eng, &self.kernels, val)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")));
        }
        Err(PyRuntimeError::new_err("No AAA workspace"))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=55.0, spp=16, max_bounces=8, use_alias_table=true, seed=1))]
    pub fn render_pure_mc<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        spp: usize,
        max_bounces: usize,
        use_alias_table: bool,
        seed: u64,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, f64)> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        #[cfg(windows)]
        let (hdr, ms, w, h) = if let Some(ws) = self.ws.as_mut() {
            let (h_vec, ms) = ws
                .render_pure_mc(&self.eng, &self.kernels, &cam, spp, max_bounces, use_alias_table, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (h_vec, ms, ws.width, ws.height)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let (h_vec, ms) = hw
                .cu_ws
                .render_pure_mc(&hw.cu_eng, &hw.cu_kernels, &cam, spp, max_bounces, use_alias_table, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (h_vec, ms, hw.cu_ws.width, hw.cu_ws.height)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace"));
        };
        #[cfg(not(windows))]
        let (hdr, ms, w, h) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
            let (h_vec, ms) = ws
                .render_pure_mc(&self.eng, &self.kernels, &cam, spp, max_bounces, use_alias_table, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (h_vec, ms, ws.width, ws.height)
        };
        let arr = hdr
            .into_pyarray(py)
            .reshape([h, w, 3])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape pure_mc hdr failed: {e}")))?;
        Ok((arr, ms))
    }

    #[pyo3(signature = (iters=10))]
    pub fn bench_vk_hw_rt<'py>(&mut self, py: Python<'py>, iters: usize) -> PyResult<Bound<'py, PyDict>> {
        let sc = self.cur_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        let cam = McCamera3D {
            pos: sc.default_cam_pos,
            look_at: sc.default_cam_look,
            up: [0.0, 1.0, 0.0],
            fov_deg: sc.default_fov_deg,
        };
        #[cfg(windows)]
        let (w, h, sw_ms) = if let Some(ws) = self.ws.as_mut() {
            let sw = ws
                .bench_tlas_primary_shadow_ms(&self.eng, &self.kernels, &cam, iters)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (ws.width, ws.height, sw)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let sw = hw
                .cu_ws
                .bench_tlas_primary_shadow_ms(&hw.cu_eng, &hw.cu_kernels, &cam, iters)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (hw.cu_ws.width, hw.cu_ws.height, sw)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace"));
        };
        #[cfg(not(windows))]
        let (w, h, sw_ms) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
            let sw = ws
                .bench_tlas_primary_shadow_ms(&self.eng, &self.kernels, &cam, iters)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (ws.width, ws.height, sw)
        };
        let hw = nlo_vk::bench_vk_hw_rt_scene(sc, &cam, w, h, iters)
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("gpu_name", hw.gpu_name)?;
        d.set_item("width", hw.width)?;
        d.set_item("height", hw.height)?;
        d.set_item("num_blases", hw.num_blases)?;
        d.set_item("num_instances", hw.num_instances)?;
        d.set_item("unique_tris", hw.unique_tris)?;
        d.set_item("effective_instanced_tris", hw.effective_instanced_tris)?;
        d.set_item("as_build_ms", hw.as_build_ms)?;
        d.set_item("primary_only_gpu_ms", hw.primary_only_gpu_ms)?;
        d.set_item("primary_plus_shadow_gpu_ms", hw.primary_plus_shadow_gpu_ms)?;
        d.set_item("primary_plus_shadow_wall_ms", hw.primary_plus_shadow_wall_ms)?;
        d.set_item("cuda_sw_tlas_ms", sw_ms)?;
        d.set_item("hw_vs_sw_speedup", sw_ms / hw.primary_plus_shadow_gpu_ms.max(1e-4))?;
        d.set_item("hit_fraction", hw.hit_fraction)?;
        Ok(d)
    }

    pub fn set_kpcn_weights(&mut self, weights: PyReadonlyArray1<'_, f32>) -> PyResult<()> {
        let sl = weights
            .as_slice()
            .map_err(|_| PyRuntimeError::new_err("weights must be contiguous 1D f32 array"))?;
        if sl.len() != nlo_cuda::cuda_aaa_gi::KPCN_TOTAL_PARAMS {
            return Err(PyRuntimeError::new_err(format!(
                "expected {} KPCN weights, got {}",
                nlo_cuda::cuda_aaa_gi::KPCN_TOTAL_PARAMS,
                sl.len()
            )));
        }
        self.kpcn_weights = Some(sl.to_vec());
        self.sync_offline_weights_if_loaded()
    }

    #[pyo3(signature = (seed=42))]
    pub fn clear_kpcn_weights(&mut self, seed: u64) -> PyResult<()> {
        self.kpcn_weights = None;
        if let Some(ws) = self.ws.as_mut() {
            ws.clear_kpcn_weights(&self.eng, &self.kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        #[cfg(windows)]
        if let Some(hw) = self.hwrt.as_mut() {
            hw.cu_ws
                .clear_kpcn_weights(&hw.cu_eng, &hw.cu_kernels, seed)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        }
        Ok(())
    }

    pub fn run_kpcn_forward<'py>(
        &mut self,
        py: Python<'py>,
        pix24_nchw: PyReadonlyArray3<'py, f32>,
        h_prev_nchw: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>)> {
        let pix = pix24_nchw.as_slice().map_err(|_| PyRuntimeError::new_err("pix24 must be contiguous f32"))?;
        let hpv = h_prev_nchw.as_slice().map_err(|_| PyRuntimeError::new_err("h_prev must be contiguous f32"))?;
        #[cfg(windows)]
        let ((ctrl28, h_curr), h, w) = if let Some(ws) = self.ws.as_mut() {
            (ws.run_kpcn_forward(&self.eng, &self.kernels, pix, hpv).map_err(PyRuntimeError::new_err)?, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            (hw.cu_ws.run_kpcn_forward(&hw.cu_eng, &hw.cu_kernels, pix, hpv).map_err(PyRuntimeError::new_err)?, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let ((ctrl28, h_curr), h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            (ws.run_kpcn_forward(&self.eng, &self.kernels, pix, hpv).map_err(PyRuntimeError::new_err)?, ws.height, ws.width)
        };
        let a_c = ctrl28.into_pyarray(py).reshape([nlo_cuda::cuda_aaa_gi::KPCN_OUT_CH, h, w])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape ctrl28: {e}")))?;
        let a_h = h_curr.into_pyarray(py).reshape([nlo_cuda::cuda_aaa_gi::KPCN_H_CH, (h / 2).max(1), (w / 2).max(1)])
            .map_err(|e| PyRuntimeError::new_err(format!("reshape h_curr: {e}")))?;
        Ok((a_c, a_h))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=55.0,
        train_steps=4, train_rays=2048, lr=0.016, ema_decay=0.86,
        seed=1, spp=256
    ))]
    pub fn capture_kpcn_sample<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        train_steps: usize,
        train_rays: usize,
        lr: f32,
        ema_decay: f32,
        seed: u64,
        spp: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        let mut cfg = nlo_cuda::cuda_aaa_gi::AaaGiConfig::default();
        cfg.gi_mode = 19;
        cfg.use_restir = true;
        cfg.use_svgf = true;
        cfg.use_nrc = true;
        cfg.dual_lobe = true;
        cfg.use_shadow_head = false;
        cfg.train_steps = train_steps;
        cfg.train_rays = train_rays;
        cfg.lr = lr;
        cfg.ema_decay = ema_decay;
        cfg.profile_stages = false;
        #[cfg(windows)]
        let (tup, h, w) = if let Some(ws) = self.ws.as_mut() {
            let t = ws.capture_kpcn_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (t, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            let t = hw.cu_ws.capture_kpcn_sample(&hw.cu_eng, &hw.cu_kernels, &cam, cfg, seed, spp).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (t, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (tup, h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            let t = ws.capture_kpcn_sample(&self.eng, &self.kernels, &cam, cfg, seed, spp).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            (t, ws.height, ws.width)
        };
        let (diff_cur, spec_cur, dir_cur, vol, pos_t, norm_r, diff_alb, spec_alb, emit, mat_id, spec_hit_t, warp_d, warp_s, warp_h2, gt_hdr) = tup;
        let (h2, w2) = ((h / 2).max(1), (w / 2).max(1));
        let d = PyDict::new(py);
        d.set_item("diff_cur", diff_cur.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_cur", spec_cur.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("dir_cur", dir_cur.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("vol", vol.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("pos_t", pos_t.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("norm_r", norm_r.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("diff_alb", diff_alb.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_alb", spec_alb.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("emit", emit.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("mat_id", mat_id.into_pyarray(py).reshape([h, w]).unwrap())?;
        d.set_item("spec_hit_t", spec_hit_t.into_pyarray(py).reshape([h, w]).unwrap())?;
        d.set_item("warp_d", warp_d.into_pyarray(py).reshape([h, w]).unwrap())?;
        d.set_item("warp_s", warp_s.into_pyarray(py).reshape([h, w]).unwrap())?;
        d.set_item("warp_h2", warp_h2.into_pyarray(py).reshape([h2, w2]).unwrap())?;
        d.set_item("gt_hdr", gt_hdr.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        Ok(d)
    }

    pub fn verify_vk_zero_copy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let sc = self.cur_scene.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA scene loaded"))?;
        #[cfg(windows)]
        let (w, h) = if let Some(ws) = self.ws.as_ref() {
            (ws.width, ws.height)
        } else if let Some(hw) = self.hwrt.as_ref() {
            (hw.cu_ws.width, hw.cu_ws.height)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace"));
        };
        #[cfg(not(windows))]
        let (w, h) = {
            let ws = self.ws.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace"))?;
            (ws.width, ws.height)
        };
        let res = nlo_vk::verify_cuda_vulkan_zero_copy(sc, w, h)
            .map_err(PyRuntimeError::new_err)?;
        let d = PyDict::new(py);
        d.set_item("width", res.width)?;
        d.set_item("height", res.height)?;
        d.set_item("render_ms", res.render_ms)?;
        d.set_item("max_channel_diff_u8", res.max_channel_diff_u8)?;
        d.set_item("mean_channel_diff_u8", res.mean_channel_diff_u8)?;
        d.set_item("non_zero_pixels", res.non_zero_pixels)?;
        Ok(d)
    }

    pub fn read_exp033a_pred_split<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        #[cfg(windows)]
        let (tup, h, w) = if let Some(ws) = self.ws.as_ref() {
            (ws.read_exp033a_pred_split(&self.eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_ref() {
            (hw.cu_ws.read_exp033a_pred_split(&hw.cu_eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (tup, h, w) = {
            let ws = self.ws.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            (ws.read_exp033a_pred_split(&self.eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, ws.height, ws.width)
        };
        let (dd, ds, dr, drc, src, drr, vol, pos_t, norm_r, diff_alb, spec_alb, emit, mat_id, dru, sru) = tup;
        let d = PyDict::new(py);
        d.set_item("diff_denoised", dd.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_denoised", ds.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("dir_denoised", dr.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("diff_raw_clean", drc.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_raw_clean", src.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("dir_raw", drr.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("vol", vol.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("pos_t", pos_t.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("norm_r", norm_r.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("diff_alb", diff_alb.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_alb", spec_alb.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("emit", emit.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("mat_id", mat_id.into_pyarray(py).reshape([h, w]).unwrap())?;
        d.set_item("diff_raw_unclamped", dru.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_raw_unclamped", sru.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        Ok(d)
    }

    pub fn read_exp034c_kpcn_diag<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        #[cfg(windows)]
        let (tup, h, w) = if let Some(ws) = self.ws.as_ref() {
            (ws.read_exp034c_kpcn_diag(&self.eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_ref() {
            (hw.cu_ws.read_exp034c_kpcn_diag(&hw.cu_eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (tup, h, w) = {
            let ws = self.ws.as_ref().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            (ws.read_exp034c_kpcn_diag(&self.eng).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, ws.height, ws.width)
        };
        let (mh, mpw, dpw, spw, v5d, v5s) = tup;
        let d = PyDict::new(py);
        d.set_item("meta_hist", mh.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("meta_prev_w", mpw.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("diff_prev_w", dpw.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("spec_prev_w", spw.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("v5_diff_pred", v5d.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        d.set_item("v5_spec_pred", v5s.into_pyarray(py).reshape([h, w, 4]).unwrap())?;
        Ok(d)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        cam_pos, look_at, up=[0.0, 1.0, 0.0], fov_deg=55.0,
        spp=512, max_bounces=6, use_alias_table=true, seed=1
    ))]
    pub fn render_pure_mc_decomp<'py>(
        &mut self,
        py: Python<'py>,
        cam_pos: [f32; 3],
        look_at: [f32; 3],
        up: [f32; 3],
        fov_deg: f32,
        spp: usize,
        max_bounces: usize,
        use_alias_table: bool,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cam = McCamera3D { pos: cam_pos, look_at, up, fov_deg };
        #[cfg(windows)]
        let (tup, h, w) = if let Some(ws) = self.ws.as_mut() {
            (ws.render_pure_mc_decomp(&self.eng, &self.kernels, &cam, spp, max_bounces, use_alias_table, seed).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, ws.height, ws.width)
        } else if let Some(hw) = self.hwrt.as_mut() {
            (hw.cu_ws.render_pure_mc_decomp(&hw.cu_eng, &hw.cu_kernels, &cam, spp, max_bounces, use_alias_table, seed).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, hw.height, hw.width)
        } else {
            return Err(PyRuntimeError::new_err("No AAA workspace initialized"));
        };
        #[cfg(not(windows))]
        let (tup, h, w) = {
            let ws = self.ws.as_mut().ok_or_else(|| PyRuntimeError::new_err("No AAA workspace initialized"))?;
            (ws.render_pure_mc_decomp(&self.eng, &self.kernels, &cam, spp, max_bounces, use_alias_table, seed).map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?, ws.height, ws.width)
        };
        let (dd, ds, id, is_v, ev, pa, pn) = tup;
        let d = PyDict::new(py);
        d.set_item("dir_diff", dd.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        d.set_item("dir_spec", ds.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        d.set_item("ind_diff", id.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        d.set_item("ind_spec", is_v.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        d.set_item("emit_vol", ev.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        d.set_item("prim_alb", pa.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        d.set_item("prim_norm", pn.into_pyarray(py).reshape([h, w, 3]).unwrap())?;
        Ok(d)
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
    m.add_class::<RustGameGiEngine>()?;
    m.add_class::<RustAaaGiEngine>()?;
    Ok(())
}
