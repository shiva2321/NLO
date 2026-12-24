//! Zero-Copy CUDA-to-Vulkan GPU VRAM Sharing (`VK_KHR_external_memory_win32` + `cuImportExternalMemory`)
//! + Native `winit` & `VK_KHR_swapchain` Interactive Real-Time Neural GI Viewport!

use ash::vk;
use cudarc::driver::sys as cu_sys;
use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::TlasScene;
use nlo_cuda::cuda_aaa_gi::{AaaGiConfig, CudaAaaGiKernels, CudaAaaGiWorkspace};
use nlo_cuda::CudaEngine;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::ffi::CStr;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Clone, Debug)]
pub struct ZeroCopyVerifyResult {
    pub width: usize,
    pub height: usize,
    pub render_ms: f64,
    pub max_channel_diff_u8: u8,
    pub mean_channel_diff_u8: f64,
    pub non_zero_pixels: usize,
}

/// Shared Vulkan-owned + CUDA-imported Device-Local RGBA8 VRAM buffer (ZERO host copies!).
pub struct SharedCudaVkRgba8 {
    pub vk_buffer: vk::Buffer,
    pub vk_memory: vk::DeviceMemory,
    pub size_bytes: u64,
    pub cu_ext_mem: cu_sys::CUexternalMemory,
    pub cu_dev_ptr: u64,
    #[cfg(windows)]
    pub win32_handle: vk::HANDLE,
}

fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize].property_flags.contains(flags)
        {
            return Ok(i);
        }
    }
    Err(format!("No matching Vulkan memory type for {flags:?}"))
}

#[cfg(windows)]
#[cfg(windows)]
extern "system" {
    fn CloseHandle(hObject: *mut std::ffi::c_void) -> i32;
}

unsafe fn create_shared_rgba8(
    instance: &ash::Instance,
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    width: usize,
    height: usize,
) -> Result<SharedCudaVkRgba8, String> {
    let ext_win32 = ash::khr::external_memory_win32::Device::new(instance, device);
    let size_bytes = (width * height * 4) as u64;

    let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
    let buf_info = vk::BufferCreateInfo::default()
        .size(size_bytes)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf_info);
    let vk_buffer = device
        .create_buffer(&buf_info, None)
        .map_err(|e| format!("create shared buffer: {e}"))?;
    let req = device.get_buffer_memory_requirements(vk_buffer);
    let mem_type = find_mem_type(mem_props, req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;

    let mut export_info = vk::ExportMemoryAllocateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
    let mut ded_info = vk::MemoryDedicatedAllocateInfo::default().buffer(vk_buffer);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type)
        .push_next(&mut export_info)
        .push_next(&mut ded_info);
    let vk_memory = device
        .allocate_memory(&alloc_info, None)
        .map_err(|e| format!("allocate shared memory: {e}"))?;
    device
        .bind_buffer_memory(vk_buffer, vk_memory, 0)
        .map_err(|e| format!("bind shared buffer: {e}"))?;

    let get_h_info = vk::MemoryGetWin32HandleInfoKHR::default()
        .memory(vk_memory)
        .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
    let win32_handle = ext_win32
        .get_memory_win32_handle(&get_h_info)
        .map_err(|e| format!("vkGetMemoryWin32HandleKHR: {e}"))?;

    // Import exact Win32 Vulkan VRAM handle into CUDA via cuImportExternalMemory!
    let mut handle_desc = cu_sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
        type_: cu_sys::CUexternalMemoryHandleType_enum::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
        handle: cu_sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1 {
            win32: cu_sys::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                handle: win32_handle as *mut std::ffi::c_void,
                name: std::ptr::null(),
            },
        },
        size: req.size,
        flags: 0,
        reserved: [0u32; 16],
    };

    let mut cu_ext_mem: cu_sys::CUexternalMemory = std::ptr::null_mut();
    let r1 = cu_sys::cuImportExternalMemory(&mut cu_ext_mem, &mut handle_desc);
    if r1 != cu_sys::cudaError_enum::CUDA_SUCCESS {
        let _ = CloseHandle(win32_handle as *mut std::ffi::c_void);
        device.destroy_buffer(vk_buffer, None);
        device.free_memory(vk_memory, None);
        return Err(format!("cuImportExternalMemory failed: {r1:?}"));
    }

    let map_desc = cu_sys::CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
        offset: 0,
        size: size_bytes,
        flags: 0,
        reserved: [0u32; 16],
    };
    let mut cu_dev_ptr: cu_sys::CUdeviceptr = 0;
    let r2 = cu_sys::cuExternalMemoryGetMappedBuffer(&mut cu_dev_ptr, cu_ext_mem, &map_desc);
    if r2 != cu_sys::cudaError_enum::CUDA_SUCCESS {
        let _ = cu_sys::cuDestroyExternalMemory(cu_ext_mem);
        let _ = CloseHandle(win32_handle as *mut std::ffi::c_void);
        device.destroy_buffer(vk_buffer, None);
        device.free_memory(vk_memory, None);
        return Err(format!("cuExternalMemoryGetMappedBuffer failed: {r2:?}"));
    }

    Ok(SharedCudaVkRgba8 {
        vk_buffer,
        vk_memory,
        size_bytes,
        cu_ext_mem,
        cu_dev_ptr: cu_dev_ptr as u64,
        win32_handle,
    })
}

unsafe fn destroy_shared_rgba8(device: &ash::Device, sh: &SharedCudaVkRgba8) {
    let _ = cu_sys::cuMemFree_v2(sh.cu_dev_ptr as cu_sys::CUdeviceptr);
    let _ = cu_sys::cuDestroyExternalMemory(sh.cu_ext_mem);
    device.destroy_buffer(sh.vk_buffer, None);
    device.free_memory(sh.vk_memory, None);
    if sh.win32_handle != 0 {
        let _ = CloseHandle(sh.win32_handle as *mut std::ffi::c_void);
    }
}

#[inline]
fn aces_srgb_u8(x: f32) -> u8 {
    let x = x.max(0.0);
    let t = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
    let s = if t <= 0.0031308 {
        12.92 * t
    } else {
        1.055 * t.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Automated headless verification of Zero-Copy CUDA -> Vulkan VRAM sharing (`VK_KHR_external_memory_win32`):
/// Renders a real AAA GI frame directly from CUDA into a Vulkan-owned VRAM buffer, then reads back
/// ONLY from the Vulkan side and verifies exact pixel match against CUDA's ACES sRGB values!
#[cfg(windows)]
pub fn verify_cuda_vulkan_zero_copy(
    scene: &TlasScene,
    width: usize,
    height: usize,
) -> Result<ZeroCopyVerifyResult, String> {
    let eng = CudaEngine::new(0).map_err(|e| format!("CUDA init: {e:?}"))?;
    let kernels = CudaAaaGiKernels::new(&eng).map_err(|e| format!("AAA kernels: {e:?}"))?;
    let mut ws = CudaAaaGiWorkspace::new(&eng, &kernels, scene, width, height, 42)
        .map_err(|e| format!("AAA ws: {e:?}"))?;

    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("Vulkan load: {e}"))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"nlo_vk_interop_test")
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry
            .create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
            .map_err(|e| format!("vkCreateInstance: {e}"))?;
        let pd = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("enum pd: {e}"))?
            .into_iter()
            .find(|&d| {
                instance.get_physical_device_properties(d).device_type
                    == vk::PhysicalDeviceType::DISCRETE_GPU
            })
            .ok_or_else(|| "No discrete Vulkan GPU found".to_string())?;
        let mem_props = instance.get_physical_device_memory_properties(pd);
        let qfam = instance
            .get_physical_device_queue_family_properties(pd)
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER))
            .unwrap_or(0) as u32;
        let q_prio = [1.0f32];
        let q_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfam)
            .queue_priorities(&q_prio)];
        let dev_exts = [ash::khr::external_memory_win32::NAME.as_ptr()];
        let device = instance
            .create_device(
                pd,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&q_info)
                    .enabled_extension_names(&dev_exts),
                None,
            )
            .map_err(|e| format!("vkCreateDevice: {e}"))?;
        let queue = device.get_device_queue(qfam, 0);

        let shared = create_shared_rgba8(&instance, &device, &mem_props, width, height)?;

        let cam = McCamera3D {
            pos: scene.default_cam_pos,
            look_at: scene.default_cam_look,
            up: [0.0, 1.0, 0.0],
            fov_deg: scene.default_fov_deg,
        };
        let cfg = AaaGiConfig::default();
        // Warmup 4 frames directly into shared VRAM, then capture 5th frame (both HDR ref & shared VRAM)
        for f in 0..4 {
            let _ = ws
                .render_frame_ex(&eng, &kernels, &cam, cfg, 100 + f, shared.cu_dev_ptr, false)
                .map_err(|e| format!("warmup frame: {e:?}"))?;
        }
        let res = ws
            .render_frame_ex(&eng, &kernels, &cam, cfg, 104, shared.cu_dev_ptr, true)
            .map_err(|e| format!("test frame: {e:?}"))?;

        // Read back the Vulkan-owned buffer via Vulkan transfer queue to verify CUDA wrote directly into Vulkan VRAM!
        let stage_info = vk::BufferCreateInfo::default()
            .size(shared.size_bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let stage_buf = device.create_buffer(&stage_info, None).unwrap();
        let sreq = device.get_buffer_memory_requirements(stage_buf);
        let smem_t = find_mem_type(
            &mem_props,
            sreq.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let stage_mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(sreq.size)
                    .memory_type_index(smem_t),
                None,
            )
            .unwrap();
        device.bind_buffer_memory(stage_buf, stage_mem, 0).unwrap();

        let pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(qfam),
                None,
            )
            .unwrap();
        let cb = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        device.cmd_copy_buffer(
            cb,
            shared.vk_buffer,
            stage_buf,
            &[vk::BufferCopy::default().size(shared.size_bytes)],
        );
        device.end_command_buffer(cb).unwrap();
        device
            .queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], vk::Fence::null())
            .unwrap();
        device.queue_wait_idle(queue).unwrap();

        let ptr = device
            .map_memory(stage_mem, 0, shared.size_bytes, vk::MemoryMapFlags::empty())
            .unwrap() as *const u8;
        let vk_rgba = std::slice::from_raw_parts(ptr, (width * height * 4) as usize);

        let mut max_diff = 0u8;
        let mut diff_sum = 0u64;
        let mut non_zero = 0usize;
        for i in 0..(width * height) {
            let r_exp = aces_srgb_u8(res.hdr[i * 3 + 0] * cfg.exposure);
            let g_exp = aces_srgb_u8(res.hdr[i * 3 + 1] * cfg.exposure);
            let b_exp = aces_srgb_u8(res.hdr[i * 3 + 2] * cfg.exposure);
            let dr = r_exp.abs_diff(vk_rgba[i * 4 + 0]);
            let dg = g_exp.abs_diff(vk_rgba[i * 4 + 1]);
            let db = b_exp.abs_diff(vk_rgba[i * 4 + 2]);
            max_diff = max_diff.max(dr).max(dg).max(db);
            diff_sum += (dr as u64) + (dg as u64) + (db as u64);
            if vk_rgba[i * 4 + 0] > 4 || vk_rgba[i * 4 + 1] > 4 || vk_rgba[i * 4 + 2] > 4 {
                non_zero += 1;
            }
        }
        device.unmap_memory(stage_mem);

        device.destroy_command_pool(pool, None);
        device.destroy_buffer(stage_buf, None);
        device.free_memory(stage_mem, None);
        destroy_shared_rgba8(&device, &shared);
        device.destroy_device(None);
        instance.destroy_instance(None);

        Ok(ZeroCopyVerifyResult {
            width,
            height,
            render_ms: res.total_ms,
            max_channel_diff_u8: max_diff,
            mean_channel_diff_u8: diff_sum as f64 / (width * height * 3) as f64,
            non_zero_pixels: non_zero,
        })
    }
}

#[cfg(not(windows))]
pub fn verify_cuda_vulkan_zero_copy(
    _scene: &TlasScene,
    _width: usize,
    _height: usize,
) -> Result<ZeroCopyVerifyResult, String> {
    Err("Opaque Win32 external memory interop is Windows-only".to_string())
}

// ---- Native Interactive Live Swapchain Viewer (Zero-Copy CUDA -> Vulkan Swapchain!) ----

#[cfg(windows)]
use crate::hybrid_gi::{SwapchainPresenter, VkCudaHybridGiEngine};

/// Presets exposed in the live interactive viewer so users can compare both architectural paths
/// (Path A Fast Hybrid vs Path B Online NVC) alongside classical ReBLUR and BlindZero in real time.
pub fn viewer_preset_config(preset_id: usize) -> (&'static str, AaaGiConfig) {
    let mut cfg = AaaGiConfig::default();
    cfg.use_shadow_head = false;
    cfg.dual_lobe = true;
    cfg.lr = 0.016;
    cfg.ema_decay = 0.86;
    cfg.train_steps = 4;
    cfg.train_rays = 2048;
    cfg.train_every = 1;
    cfg.warmup_frames = 12;
    cfg.steady_steps = 2;
    cfg.profile_stages = true;
    let label = match preset_id {
        1 => {
            cfg.gi_mode = 19; cfg.unc_mode = 18; cfg.tau_unc = 1.0; cfg.fast_opts = 127 | 1024; cfg.nvc_mode = 0;
            "PathA_Fast_u18"
        }
        2 => {
            cfg.gi_mode = 19; cfg.unc_mode = 19; cfg.tau_unc = 1.0; cfg.fast_opts = 63 | 1024; cfg.nvc_mode = 0;
            "PathA_Sharp_u19"
        }
        3 => {
            cfg.gi_mode = 19; cfg.unc_mode = 18; cfg.tau_unc = 0.0; cfg.fast_opts = 127 | 1024; cfg.nvc_mode = 0;
            "PathA_MaxFPS_T9"
        }
        4 => {
            cfg.gi_mode = 19; cfg.unc_mode = 18; cfg.tau_unc = 1.0; cfg.fast_opts = 127 | 1024; cfg.nvc_mode = 3;
            "PathB_NVC_Both [C123:slower-RTX3060]"
        }
        5 => {
            cfg.gi_mode = 17; cfg.unc_mode = 1; cfg.tau_unc = 0.0; cfg.fast_opts = 1024; cfg.nvc_mode = 0;
            "Classical_ReBLUR_m17"
        }
        6 => {
            cfg.gi_mode = 19; cfg.unc_mode = 18; cfg.tau_unc = 1.0; cfg.blind_zero = true; cfg.fast_opts = 127 | 1024; cfg.nvc_mode = 0;
            "Null_BlindZero"
        }
        7 => {
            cfg.gi_mode = 19; cfg.unc_mode = 18; cfg.tau_unc = 1.0; cfg.fast_opts = 127 | 1024; cfg.nvc_mode = 6;
            "PathB_NVC_HashOnly [C123]"
        }
        _ => {
            cfg.gi_mode = preset_id.min(19);
            cfg.unc_mode = if cfg.gi_mode == 19 { 18 } else { 1 };
            cfg.tau_unc = if cfg.gi_mode == 19 { 1.0 } else { 0.0 };
            cfg.fast_opts = if cfg.gi_mode == 19 { 127 | 1024 } else { 1024 };
            cfg.nvc_mode = 0;
            "Custom"
        }
    };
    (label, cfg)
}

#[cfg(windows)]
struct LiveViewerApp {
    scene: TlasScene,
    width: usize,
    height: usize,
    preset_id: usize,
    preset_label: &'static str,
    cfg: AaaGiConfig,
    cam: McCamera3D,
    yaw: f32,
    pitch: f32,
    paused: bool,
    sim_time: f32,
    last_tick: Instant,
    fps_ema: f64,
    keys: [bool; 6], // W, S, A, D, Q, E

    window: Option<Window>,
    // Primary RTX Hardware RT + Zero-Copy CUDA->Vulkan Swapchain path
    hwrt: Option<VkCudaHybridGiEngine>,
    hw_sc: Option<SwapchainPresenter>,

    // Fallback SW-BVH CUDA->Vulkan Swapchain path
    eng: Option<CudaEngine>,
    kernels: Option<CudaAaaGiKernels>,
    ws: Option<CudaAaaGiWorkspace>,

    // Fallback Vulkan swapchain resources
    entry: Option<ash::Entry>,
    instance: Option<ash::Instance>,
    device: Option<ash::Device>,
    queue: vk::Queue,
    surface_ext: Option<ash::khr::surface::Instance>,
    surface: vk::SurfaceKHR,
    swapchain_ext: Option<ash::khr::swapchain::Device>,
    swapchain: vk::SwapchainKHR,
    sc_images: Vec<vk::Image>,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    sem_avail: vk::Semaphore,
    sem_done: vk::Semaphore,
    fence: vk::Fence,
    shared: Option<SharedCudaVkRgba8>,
}

#[cfg(windows)]
impl Drop for LiveViewerApp {
    fn drop(&mut self) {
        if let (Some(mut hw), Some(mut sp)) = (self.hwrt.take(), self.hw_sc.take()) {
            hw.destroy_swapchain(&mut sp);
        }
    }
}

#[cfg(windows)]
impl LiveViewerApp {
    fn apply_preset(&mut self, id: usize) {
        let keep_psr = self.cfg.fast_opts & 256;
        let keep_ggx = self.cfg.fast_opts & 1024;
        let (lbl, mut next) = viewer_preset_config(id);
        next.fast_opts = (next.fast_opts & !(256 | 1024)) | keep_psr | keep_ggx;
        self.preset_id = id;
        self.preset_label = lbl;
        self.cfg = next;
    }

    fn reset_state(&mut self) {
        if let Some(hw) = self.hwrt.as_mut() {
            let _ = hw.cu_ws.reset_cache(&hw.cu_eng, &hw.cu_kernels, 101);
            hw.cu_ws.reset_temporal();
        } else if let (Some(eng), Some(kernels), Some(ws)) = (self.eng.as_ref(), self.kernels.as_ref(), self.ws.as_mut()) {
            let _ = ws.reset_cache(eng, kernels, 101);
            ws.reset_temporal();
        }
    }

    fn init_gpu(&mut self, win: &Window) -> Result<(), String> {
        let disp_h = win.display_handle().map_err(|e| format!("{e}"))?.as_raw();
        let win_h = win.window_handle().map_err(|e| format!("{e}"))?.as_raw();
        match VkCudaHybridGiEngine::new_with_window(&self.scene, self.width, self.height, 42, disp_h, win_h) {
            Ok((hw, sp)) => {
                println!(
                    "Zero-Copy HWRT+CUDA->Vulkan Swapchain Live Viewer ready on {} ({}x{}, {} eff tris)",
                    hw.gpu_name, self.width, self.height, self.scene.effective_instanced_tris()
                );
                self.hwrt = Some(hw);
                self.hw_sc = Some(sp);
                return Ok(());
            }
            Err(e) => {
                eprintln!("HWRT swapchain init unavailable ({e}); falling back to SW-BVH CUDA->Vulkan.");
            }
        }
        let eng = CudaEngine::new(0).map_err(|e| format!("CUDA: {e:?}"))?;
        let kernels = CudaAaaGiKernels::new(&eng).map_err(|e| format!("kernels: {e:?}"))?;
        let ws = CudaAaaGiWorkspace::new(&eng, &kernels, &self.scene, self.width, self.height, 42)
            .map_err(|e| format!("ws: {e:?}"))?;

        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("vk load: {e}"))?;
            let disp_h = win.display_handle().map_err(|e| format!("{e}"))?.as_raw();
            let win_h = win.window_handle().map_err(|e| format!("{e}"))?.as_raw();
            let req_exts = ash_window::enumerate_required_extensions(disp_h)
                .map_err(|e| format!("req exts: {e}"))?;
            let app = vk::ApplicationInfo::default()
                .application_name(c"NLO_AAA_Vulkan_Viewer")
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&app)
                        .enabled_extension_names(req_exts),
                    None,
                )
                .map_err(|e| format!("vkCreateInstance: {e}"))?;
            let surface = ash_window::create_surface(&entry, &instance, disp_h, win_h, None)
                .map_err(|e| format!("create_surface: {e}"))?;
            let surface_ext = ash::khr::surface::Instance::new(&entry, &instance);

            let pd = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enum pd: {e}"))?
                .into_iter()
                .find(|&d| {
                    instance.get_physical_device_properties(d).device_type
                        == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .ok_or_else(|| "No discrete GPU".to_string())?;
            let mem_props = instance.get_physical_device_memory_properties(pd);
            let qfam = instance
                .get_physical_device_queue_family_properties(pd)
                .iter()
                .enumerate()
                .find(|(i, q)| {
                    q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && surface_ext
                            .get_physical_device_surface_support(pd, *i as u32, surface)
                            .unwrap_or(false)
                })
                .map(|(i, _)| i as u32)
                .ok_or_else(|| "No graphics+present queue".to_string())?;

            let q_prio = [1.0f32];
            let q_info = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfam)
                .queue_priorities(&q_prio)];
            let dev_exts = [
                ash::khr::swapchain::NAME.as_ptr(),
                ash::khr::external_memory_win32::NAME.as_ptr(),
            ];
            let device = instance
                .create_device(
                    pd,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&q_info)
                        .enabled_extension_names(&dev_exts),
                    None,
                )
                .map_err(|e| format!("vkCreateDevice: {e}"))?;
            let queue = device.get_device_queue(qfam, 0);

            let caps = surface_ext
                .get_physical_device_surface_capabilities(pd, surface)
                .map_err(|e| format!("caps: {e}"))?;
            let img_cnt = (caps.min_image_count + 1).min(if caps.max_image_count > 0 { caps.max_image_count } else { 3 });
            let swapchain_ext = ash::khr::swapchain::Device::new(&instance, &device);
            let sc_info = vk::SwapchainCreateInfoKHR::default()
                .surface(surface)
                .min_image_count(img_cnt)
                .image_format(vk::Format::R8G8B8A8_UNORM)
                .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .image_extent(vk::Extent2D {
                    width: self.width as u32,
                    height: self.height as u32,
                })
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
                .present_mode(vk::PresentModeKHR::IMMEDIATE);
            let swapchain = swapchain_ext
                .create_swapchain(&sc_info, None)
                .map_err(|e| format!("create_swapchain: {e}"))?;
            let sc_images = swapchain_ext
                .get_swapchain_images(swapchain)
                .map_err(|e| format!("get_sc_images: {e}"))?;

            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(qfam)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd_buf = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let sem_avail = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();
            let sem_done = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).unwrap();
            let fence = device
                .create_fence(
                    &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                    None,
                )
                .unwrap();
            let shared = create_shared_rgba8(&instance, &device, &mem_props, self.width, self.height)?;

            let name = CStr::from_ptr(instance.get_physical_device_properties(pd).device_name.as_ptr())
                .to_string_lossy();
            println!(
                "Zero-Copy CUDA->Vulkan Swapchain Live Viewer ready on {name} ({}x{}, {} effective tris)",
                self.width,
                self.height,
                self.scene.effective_instanced_tris()
            );

            self.eng = Some(eng);
            self.kernels = Some(kernels);
            self.ws = Some(ws);
            self.entry = Some(entry);
            self.instance = Some(instance);
            self.device = Some(device);
            self.queue = queue;
            self.surface_ext = Some(surface_ext);
            self.surface = surface;
            self.swapchain_ext = Some(swapchain_ext);
            self.swapchain = swapchain;
            self.sc_images = sc_images;
            self.cmd_pool = cmd_pool;
            self.cmd_buf = cmd_buf;
            self.sem_avail = sem_avail;
            self.sem_done = sem_done;
            self.fence = fence;
            self.shared = Some(shared);
        }
        Ok(())
    }

    fn render_and_present(&mut self) {
        let dt = self.last_tick.elapsed().as_secs_f32().clamp(0.001, 0.1);
        self.last_tick = Instant::now();

        // Update camera from WASD + Q/E
        let speed = 3.2 * dt;
        let fwd = [
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        ];
        let right = [self.yaw.cos(), 0.0, self.yaw.sin()];
        if self.keys[0] { for k in 0..3 { self.cam.pos[k] += fwd[k] * speed; } }
        if self.keys[1] { for k in 0..3 { self.cam.pos[k] -= fwd[k] * speed; } }
        if self.keys[2] { for k in 0..3 { self.cam.pos[k] -= right[k] * speed; } }
        if self.keys[3] { for k in 0..3 { self.cam.pos[k] += right[k] * speed; } }
        if self.keys[4] { self.cam.pos[1] -= speed; }
        if self.keys[5] { self.cam.pos[1] += speed; }
        self.cam.look_at = [
            self.cam.pos[0] + fwd[0],
            self.cam.pos[1] + fwd[1],
            self.cam.pos[2] + fwd[2],
        ];

        if let (Some(hw), Some(sp)) = (self.hwrt.as_mut(), self.hw_sc.as_mut()) {
            let animate_now = !self.paused
                && (self.scene.skinned_blas_id.is_some()
                    || !self.scene.dynamic_light_instances.is_empty()
                    || !self.scene.dynamic_prop_instances.is_empty());
            if animate_now {
                self.sim_time += dt;
                self.scene.animate(self.sim_time);
                let _ = hw.update_dynamic_scene(&self.scene);
            }
            let seed = 9001u64.wrapping_add(hw.cu_ws.frame_idx as u64);
            let res = match hw.render_frame_hwrt(&self.cam, self.cfg, seed, 0, false) {
                Ok(r) => r,
                Err(_) => return,
            };
            let _ = hw.present_swapchain(sp);
            let ms = res.gpu_only_ms.max(0.1);
            let fps = 1000.0 / ms;
            self.fps_ema = if self.fps_ema <= 0.1 { fps } else { self.fps_ema * 0.9 + fps * 0.1 };
            if let Some(w) = &self.window {
                let psr_s = if (self.cfg.fast_opts & 256) != 0 { "PSR:ON[C121!]" } else { "PSR:OFF" };
                let ggx_s = if (self.cfg.fast_opts & 1024) != 0 { "GGX:0.001" } else { "GGX:0.012" };
                let nvc_s = if self.cfg.nvc_mode != 0 && res.nvc_rs_active > 0 {
                    let rsk = res.nvc_rs_traced as f32 / res.nvc_rs_active as f32;
                    let shk = if res.nvc_sh_active > 0 { res.nvc_sh_traced as f32 / res.nvc_sh_active as f32 } else { 1.0 };
                    format!(" | rs_k={rsk:.2} sh_k={shk:.2}")
                } else {
                    String::new()
                };
                w.set_title(&format!(
                    "NLO [HWRT] | {} | [{}] {} | {psr_s} {ggx_s} | {:.1} FPS ({:.1} ms){nvc_s} | 1-7 Mode P:PSR G:GGX R:Reset",
                    self.scene.family.name(), self.preset_id, self.preset_label, self.fps_ema, ms
                ));
            }
            return;
        }

        let (Some(eng), Some(kernels), Some(ws), Some(device), Some(sc_ext), Some(shared)) = (
            self.eng.as_ref(),
            self.kernels.as_ref(),
            self.ws.as_mut(),
            self.device.as_ref(),
            self.swapchain_ext.as_ref(),
            self.shared.as_ref(),
        ) else {
            return;
        };

        if !self.paused
            && (self.scene.skinned_blas_id.is_some()
                || !self.scene.dynamic_light_instances.is_empty()
                || !self.scene.dynamic_prop_instances.is_empty())
        {
            self.sim_time += dt;
            self.scene.animate(self.sim_time);
            let _ = ws.upload_dynamic_scene(eng, &self.scene);
        }

        let seed = 9001u64.wrapping_add(ws.frame_idx as u64);
        let res = match ws.render_frame_ex(eng, kernels, &self.cam, self.cfg, seed, shared.cu_dev_ptr, false) {
            Ok(r) => r,
            Err(_) => return,
        };
        let fps = 1000.0 / res.total_ms.max(0.1);
        self.fps_ema = if self.fps_ema <= 0.1 { fps } else { self.fps_ema * 0.9 + fps * 0.1 };
        if let Some(w) = &self.window {
            let psr_s = if (self.cfg.fast_opts & 256) != 0 { "PSR:ON" } else { "PSR:OFF" };
            let ggx_s = if (self.cfg.fast_opts & 1024) != 0 { "GGX:0.001" } else { "GGX:0.012" };
            w.set_title(&format!(
                "NLO [SW-BVH] | {} | [{}] {} | {psr_s} {ggx_s} | {:.1} FPS ({:.1} ms) | 1-7 Mode P:PSR G:GGX R:Reset",
                self.scene.family.name(), self.preset_id, self.preset_label, self.fps_ema, res.total_ms
            ));
        }

        unsafe {
            let _ = device.wait_for_fences(&[self.fence], true, u64::MAX);
            let _ = device.reset_fences(&[self.fence]);
            let Ok((img_idx, _)) = sc_ext.acquire_next_image(self.swapchain, u64::MAX, self.sem_avail, vk::Fence::null()) else {
                return;
            };
            let img = self.sc_images[img_idx as usize];
            device.reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
            device.begin_command_buffer(self.cmd_buf, &vk::CommandBufferBeginInfo::default()).unwrap();

            let sub = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1);
            let to_dst = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(img)
                .subresource_range(sub)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );

            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: self.width as u32,
                    height: self.height as u32,
                    depth: 1,
                });
            device.cmd_copy_buffer_to_image(
                self.cmd_buf,
                shared.vk_buffer,
                img,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );

            let to_pres = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(img)
                .subresource_range(sub)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            device.cmd_pipeline_barrier(
                self.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_pres],
            );
            device.end_command_buffer(self.cmd_buf).unwrap();

            let wait_sems = [self.sem_avail];
            let sig_sems = [self.sem_done];
            let wait_stages = [vk::PipelineStageFlags::TRANSFER];
            let cbs = [self.cmd_buf];
            let _ = device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default()
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(&cbs)
                    .signal_semaphores(&sig_sems)],
                self.fence,
            );
            let scs = [self.swapchain];
            let idxs = [img_idx];
            let _ = sc_ext.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default()
                    .wait_semaphores(&sig_sems)
                    .swapchains(&scs)
                    .image_indices(&idxs),
            );
        }
    }
}

#[cfg(windows)]
impl ApplicationHandler for LiveViewerApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attrs = Window::default_attributes()
                .with_title("NLO AAA Neural GI [Zero-Copy CUDA->Vulkan]")
                .with_inner_size(winit::dpi::PhysicalSize::new(self.width as u32, self.height as u32))
                .with_resizable(false);
            let win = event_loop.create_window(attrs).expect("create window");
            if let Err(e) = self.init_gpu(&win) {
                eprintln!("Vulkan live viewer init error: {e}");
                event_loop.exit();
                return;
            }
            self.window = Some(win);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event: KeyEvent { physical_key: PhysicalKey::Code(code), state, .. },
                ..
            } => {
                let down = state == ElementState::Pressed;
                match code {
                    KeyCode::Escape if down => event_loop.exit(),
                    KeyCode::KeyW => self.keys[0] = down,
                    KeyCode::KeyS => self.keys[1] = down,
                    KeyCode::KeyA => self.keys[2] = down,
                    KeyCode::KeyD => self.keys[3] = down,
                    KeyCode::KeyQ => self.keys[4] = down,
                    KeyCode::KeyE => self.keys[5] = down,
                    KeyCode::ArrowLeft if down => self.yaw -= 0.08,
                    KeyCode::ArrowRight if down => self.yaw += 0.08,
                    KeyCode::ArrowUp if down => self.pitch = (self.pitch + 0.06).clamp(-1.2, 1.2),
                    KeyCode::ArrowDown if down => self.pitch = (self.pitch - 0.06).clamp(-1.2, 1.2),
                    KeyCode::Space if down => self.paused = !self.paused,
                    KeyCode::Digit1 if down => self.apply_preset(1),
                    KeyCode::Digit2 if down => self.apply_preset(2),
                    KeyCode::Digit3 if down => self.apply_preset(3),
                    KeyCode::Digit4 if down => self.apply_preset(4),
                    KeyCode::Digit5 if down => self.apply_preset(5),
                    KeyCode::Digit6 if down => self.apply_preset(6),
                    KeyCode::Digit7 if down => self.apply_preset(7),
                    KeyCode::KeyP if down => self.cfg.fast_opts ^= 256,
                    KeyCode::KeyG if down => self.cfg.fast_opts ^= 1024,
                    KeyCode::KeyR if down => self.reset_state(),
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_and_present();
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

/// Launch the interactive zero-copy CUDA->Vulkan Swapchain Live Viewer window.
#[cfg(windows)]
pub fn run_live_swapchain_viewer(
    scene: TlasScene,
    width: usize,
    height: usize,
    gi_mode: usize,
) -> Result<(), String> {
    let cam = McCamera3D {
        pos: scene.default_cam_pos,
        look_at: scene.default_cam_look,
        up: [0.0, 1.0, 0.0],
        fov_deg: scene.default_fov_deg,
    };
    let dx = cam.look_at[0] - cam.pos[0];
    let dy = cam.look_at[1] - cam.pos[1];
    let dz = cam.look_at[2] - cam.pos[2];
    let dl = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
    let yaw = dx.atan2(-dz);
    let pitch = (dy / dl).clamp(-0.99, 0.99).asin();

    let (preset_label, cfg) = viewer_preset_config(gi_mode);

    let el = EventLoop::new().map_err(|e| format!("EventLoop: {e}"))?;
    el.set_control_flow(ControlFlow::Poll);
    let mut app = LiveViewerApp {
        scene,
        width,
        height,
        preset_id: gi_mode,
        preset_label,
        cfg,
        cam,
        yaw,
        pitch,
        paused: false,
        sim_time: 0.0,
        last_tick: Instant::now(),
        fps_ema: 0.0,
        keys: [false; 6],
        window: None,
        hwrt: None,
        hw_sc: None,
        eng: None,
        kernels: None,
        ws: None,
        entry: None,
        instance: None,
        device: None,
        queue: vk::Queue::null(),
        surface_ext: None,
        surface: vk::SurfaceKHR::null(),
        swapchain_ext: None,
        swapchain: vk::SwapchainKHR::null(),
        sc_images: Vec::new(),
        cmd_pool: vk::CommandPool::null(),
        cmd_buf: vk::CommandBuffer::null(),
        sem_avail: vk::Semaphore::null(),
        sem_done: vk::Semaphore::null(),
        fence: vk::Fence::null(),
        shared: None,
    };
    el.run_app(&mut app).map_err(|e| format!("run_app: {e}"))?;
    Ok(())
}

#[cfg(not(windows))]
pub fn run_live_swapchain_viewer(
    _scene: TlasScene,
    _width: usize,
    _height: usize,
    _gi_mode: usize,
) -> Result<(), String> {
    Err("Opaque Win32 swapchain viewer is Windows-only".to_string())
}

#[cfg(test)]
mod tests {
    use super::viewer_preset_config;

    #[test]
    fn test_viewer_presets_match_paths() {
        let (l1, c1) = viewer_preset_config(1);
        assert_eq!(l1, "PathA_Fast_u18");
        assert_eq!((c1.gi_mode, c1.unc_mode, c1.nvc_mode, c1.fast_opts), (19, 18, 0, 127 | 1024));
        assert!((c1.fast_opts & 256) == 0, "PSR must default OFF (C121)");

        let (_, c2) = viewer_preset_config(2);
        assert_eq!((c2.gi_mode, c2.unc_mode, c2.nvc_mode), (19, 19, 0));

        let (_, c3) = viewer_preset_config(3);
        assert_eq!((c3.gi_mode, c3.unc_mode, c3.tau_unc, c3.nvc_mode), (19, 18, 0.0, 0));

        let (l4, c4) = viewer_preset_config(4);
        assert!(l4.contains("PathB_NVC"));
        assert_eq!((c4.gi_mode, c4.unc_mode, c4.nvc_mode), (19, 18, 3));

        let (_, c5) = viewer_preset_config(5);
        assert_eq!((c5.gi_mode, c5.unc_mode, c5.nvc_mode), (17, 1, 0));

        let (_, c6) = viewer_preset_config(6);
        assert!(c6.blind_zero);

        let (_, c7) = viewer_preset_config(7);
        assert_eq!(c7.nvc_mode, 6);
    }
}
