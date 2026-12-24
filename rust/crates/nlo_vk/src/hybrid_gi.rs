//! Unified Zero-Copy Vulkan Hardware RT (`VK_KHR_ray_query`) + CUDA Neural GI (`N-BSRF` / `Hash-NRC`) Engine.
//!
//! Traces primary G-Buffer rays, ReSTIR DI initial & spatial shadow rays, shadowed volumetric
//! god-ray sun visibility rays, and adaptive glossy bounce rays natively on RTX Hardware RT Cores,
//! sharing ray/hit/RGBA8 buffers directly in GPU VRAM with CUDA via `VK_KHR_external_memory_win32`
//! + `cuImportExternalMemory` (zero host RAM copies!).

#[cfg(windows)]
use ash::vk;
#[cfg(windows)]
use cudarc::driver::sys as cu_sys;
use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::{PackedTlasGpu, TlasScene};
use nlo_cuda::cuda_aaa_gi::{AaaFrameResult, AaaGiConfig, CudaAaaGiKernels, CudaAaaGiWorkspace};
use nlo_cuda::CudaEngine;
use std::ffi::CStr;
use std::time::Instant;

const HW_RT_WF_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hw_rt_wavefront.spv"));

#[repr(C)]
#[derive(Clone, Copy)]
struct WfPushConstants {
    cam_pos_w: [f32; 4],
    cam_fwd_h: [f32; 4],
    cam_right_jx: [f32; 4],
    cam_up_jy: [f32; 4],
    params: [u32; 4], // [mode, ray_count, 0, 0]
}

#[cfg(windows)]
struct VkBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    _size: vk::DeviceSize,
    device_addr: vk::DeviceAddress,
}

#[cfg(windows)]
pub struct SharedVkCudaBuf {
    pub vk_buffer: vk::Buffer,
    pub vk_memory: vk::DeviceMemory,
    pub size_bytes: u64,
    pub cu_ext_mem: cu_sys::CUexternalMemory,
    pub cu_dev_ptr: u64,
    pub win32_handle: vk::HANDLE,
}

#[cfg(windows)]
fn find_mem_type(
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    flags: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    for i in 0..mem_props.memory_type_count {
        if (type_bits & (1 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(flags)
        {
            return Ok(i);
        }
    }
    Err(format!("No matching Vulkan memory type for flags {flags:?}"))
}

#[cfg(windows)]
unsafe fn create_buf(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size: vk::DeviceSize,
    usage: vk::BufferUsageFlags,
    mem_flags: vk::MemoryPropertyFlags,
    need_bda: bool,
) -> Result<VkBuf, String> {
    let alloc_sz = size.max(256);
    let info = vk::BufferCreateInfo::default()
        .size(alloc_sz)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = device
        .create_buffer(&info, None)
        .map_err(|e| format!("create_buffer: {e}"))?;
    let req = device.get_buffer_memory_requirements(buffer);
    let mem_type = find_mem_type(mem_props, req.memory_type_bits, mem_flags)?;
    let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(if need_bda {
        vk::MemoryAllocateFlags::DEVICE_ADDRESS
    } else {
        vk::MemoryAllocateFlags::empty()
    });
    let mut alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    if need_bda {
        alloc_info = alloc_info.push_next(&mut flags_info);
    }
    let memory = device
        .allocate_memory(&alloc_info, None)
        .map_err(|e| format!("allocate_memory: {e}"))?;
    device
        .bind_buffer_memory(buffer, memory, 0)
        .map_err(|e| format!("bind_buffer_memory: {e}"))?;
    let device_addr = if need_bda {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    } else {
        0
    };
    Ok(VkBuf {
        buffer,
        memory,
        _size: alloc_sz,
        device_addr,
    })
}

#[cfg(windows)]
unsafe fn upload_host_buf<T: Copy>(
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    data: &[T],
    usage: vk::BufferUsageFlags,
    need_bda: bool,
) -> Result<VkBuf, String> {
    let byte_len = std::mem::size_of_val(data) as vk::DeviceSize;
    let buf = create_buf(
        device,
        mem_props,
        byte_len.max(16),
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        need_bda,
    )?;
    if !data.is_empty() {
        let ptr = device
            .map_memory(buf.memory, 0, byte_len, vk::MemoryMapFlags::empty())
            .map_err(|e| format!("map_memory: {e}"))?;
        std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, ptr as *mut u8, byte_len as usize);
        device.unmap_memory(buf.memory);
    }
    Ok(buf)
}

#[cfg(windows)]
unsafe fn destroy_buf(device: &ash::Device, b: &VkBuf) {
    device.destroy_buffer(b.buffer, None);
    device.free_memory(b.memory, None);
}

#[cfg(windows)]
extern "system" {
    fn CloseHandle(hObject: *mut std::ffi::c_void) -> i32;
}

#[cfg(windows)]
unsafe fn create_shared_vk_cuda_buf(
    instance: &ash::Instance,
    device: &ash::Device,
    mem_props: &vk::PhysicalDeviceMemoryProperties,
    size_bytes: u64,
    usage: vk::BufferUsageFlags,
) -> Result<SharedVkCudaBuf, String> {
    let ext_win32 = ash::khr::external_memory_win32::Device::new(instance, device);
    let alloc_sz = size_bytes.max(256);

    let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
    let buf_info = vk::BufferCreateInfo::default()
        .size(alloc_sz)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut ext_buf_info);
    let vk_buffer = device
        .create_buffer(&buf_info, None)
        .map_err(|e| format!("create shared buffer: {e}"))?;
    let req = device.get_buffer_memory_requirements(vk_buffer);
    let mem_type = find_mem_type(
        mem_props,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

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
        size: alloc_sz,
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

    Ok(SharedVkCudaBuf {
        vk_buffer,
        vk_memory,
        size_bytes: alloc_sz,
        cu_ext_mem,
        cu_dev_ptr: cu_dev_ptr as u64,
        win32_handle,
    })
}

#[cfg(windows)]
unsafe fn destroy_shared_buf(device: &ash::Device, sh: &SharedVkCudaBuf) {
    let _ = cu_sys::cuMemFree_v2(sh.cu_dev_ptr as cu_sys::CUdeviceptr);
    let _ = cu_sys::cuDestroyExternalMemory(sh.cu_ext_mem);
    device.destroy_buffer(sh.vk_buffer, None);
    device.free_memory(sh.vk_memory, None);
    if sh.win32_handle != 0 {
        let _ = CloseHandle(sh.win32_handle as *mut std::ffi::c_void);
    }
}

#[inline]
fn cam_push_wf(
    cam: &McCamera3D,
    w: usize,
    h: usize,
    jx: f32,
    jy: f32,
    mode: u32,
    ray_count: u32,
) -> WfPushConstants {
    let fx = cam.look_at[0] - cam.pos[0];
    let fy = cam.look_at[1] - cam.pos[1];
    let fz = cam.look_at[2] - cam.pos[2];
    let fl = (fx * fx + fy * fy + fz * fz).sqrt().max(1e-6);
    let fu = [fx / fl, fy / fl, fz / fl];
    let up = [0.0f32, 1.0, 0.0];
    let rx = fu[1] * up[2] - fu[2] * up[1];
    let ry = fu[2] * up[0] - fu[0] * up[2];
    let rz = fu[0] * up[1] - fu[1] * up[0];
    let rl = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-6);
    let ru = [rx / rl, ry / rl, rz / rl];
    let uu = [
        ru[1] * fu[2] - ru[2] * fu[1],
        ru[2] * fu[0] - ru[0] * fu[2],
        ru[0] * fu[1] - ru[1] * fu[0],
    ];
    let half_h = (cam.fov_deg.to_radians() * 0.5).tan();
    let half_w = half_h * (w as f32 / h as f32);
    WfPushConstants {
        cam_pos_w: [cam.pos[0], cam.pos[1], cam.pos[2], w as f32],
        cam_fwd_h: [fu[0], fu[1], fu[2], h as f32],
        cam_right_jx: [ru[0] * half_w, ru[1] * half_w, ru[2] * half_w, jx],
        cam_up_jy: [uu[0] * half_h, uu[1] * half_h, uu[2] * half_h, jy],
        params: [mode, ray_count, 0, 0],
    }
}

#[cfg(windows)]
pub struct VkCudaHybridGiEngine {
    pub width: usize,
    pub height: usize,
    pub gpu_name: String,
    pub has_godrays: bool,

    pub cu_eng: CudaEngine,
    pub cu_kernels: CudaAaaGiKernels,
    pub cu_ws: CudaAaaGiWorkspace,

    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    as_ext: ash::khr::acceleration_structure::Device,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
    fence: vk::Fence,

    blas_handles: Vec<vk::AccelerationStructureKHR>,
    blas_addrs: Vec<vk::DeviceAddress>,
    blas_storage: Vec<VkBuf>,
    tlas_handle: vk::AccelerationStructureKHR,
    tlas_storage: VkBuf,

    ds_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    pipe: vk::Pipeline,
    ds_pool: vk::DescriptorPool,
    ds_set: vk::DescriptorSet,

    pub shared_ray_in: SharedVkCudaBuf,
    pub shared_hit_out: SharedVkCudaBuf,
    pub shared_rgba8: SharedVkCudaBuf,
}

#[cfg(windows)]
pub struct SwapchainPresenter {
    surface_ext: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    swapchain_ext: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    sc_images: Vec<vk::Image>,
    cmd_buf: vk::CommandBuffer,
    sem_avail: vk::Semaphore,
    sem_done: vk::Semaphore,
    fence: vk::Fence,
}

#[cfg(windows)]
impl VkCudaHybridGiEngine {
    pub fn new(
        scene: &TlasScene,
        width: usize,
        height: usize,
        seed: u64,
    ) -> Result<Self, String> {
        let (eng, _) = Self::new_inner(scene, width, height, seed, None)?;
        Ok(eng)
    }

    pub fn new_with_window(
        scene: &TlasScene,
        width: usize,
        height: usize,
        seed: u64,
        disp_h: raw_window_handle::RawDisplayHandle,
        win_h: raw_window_handle::RawWindowHandle,
    ) -> Result<(Self, SwapchainPresenter), String> {
        let (eng, sc_opt) = Self::new_inner(scene, width, height, seed, Some((disp_h, win_h)))?;
        Ok((eng, sc_opt.expect("swapchain requested")))
    }

    fn new_inner(
        scene: &TlasScene,
        width: usize,
        height: usize,
        seed: u64,
        win_handles: Option<(raw_window_handle::RawDisplayHandle, raw_window_handle::RawWindowHandle)>,
    ) -> Result<(Self, Option<SwapchainPresenter>), String> {
        // Initialize CUDA first so the CUDA primary context is active before importing Vulkan Win32 memory!
        let cu_eng = CudaEngine::new(0).map_err(|e| format!("CUDA init: {e:?}"))?;
        let cu_kernels = CudaAaaGiKernels::new(&cu_eng).map_err(|e| format!("CUDA kernels: {e:?}"))?;
        let cu_ws = CudaAaaGiWorkspace::new(&cu_eng, &cu_kernels, scene, width, height, seed)
            .map_err(|e| format!("CUDA ws: {e:?}"))?;

        let packed = scene.pack_gpu();
        let has_godrays = scene.env.fog_sigma_t > 1e-4
            && (scene.env.sun_rad[0] + scene.env.sun_rad[1] + scene.env.sun_rad[2]) > 1e-4;

        unsafe {
            let entry = ash::Entry::load().map_err(|e| format!("Vulkan load: {e}"))?;
            let app_info = vk::ApplicationInfo::default()
                .application_name(c"nlo_vk_hybrid_gi")
                .api_version(vk::make_api_version(0, 1, 3, 0));
            let inst_exts: Vec<*const i8> = if let Some((disp_h, _)) = win_handles {
                ash_window::enumerate_required_extensions(disp_h)
                    .map_err(|e| format!("req exts: {e}"))?
                    .to_vec()
            } else {
                Vec::new()
            };
            let instance = entry
                .create_instance(
                    &vk::InstanceCreateInfo::default()
                        .application_info(&app_info)
                        .enabled_extension_names(&inst_exts),
                    None,
                )
                .map_err(|e| format!("vkCreateInstance: {e}"))?;
            let surf_pair = if let Some((disp_h, win_h)) = win_handles {
                let se = ash::khr::surface::Instance::new(&entry, &instance);
                let s = ash_window::create_surface(&entry, &instance, disp_h, win_h, None)
                    .map_err(|e| format!("create_surface: {e}"))?;
                Some((se, s))
            } else {
                None
            };

            let phys_devs = instance
                .enumerate_physical_devices()
                .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
            let mut chosen_pd = None;
            let mut chosen_qfam = 0u32;
            let mut gpu_name = String::new();
            for pd in phys_devs {
                let props = instance.get_physical_device_properties(pd);
                let qprops = instance.get_physical_device_queue_family_properties(pd);
                let exts = instance
                    .enumerate_device_extension_properties(pd)
                    .unwrap_or_default();
                let has_ext = |name: &CStr| {
                    exts.iter()
                        .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name)
                };
                if !(has_ext(ash::khr::acceleration_structure::NAME)
                    && has_ext(ash::khr::ray_query::NAME)
                    && has_ext(ash::khr::deferred_host_operations::NAME)
                    && has_ext(ash::khr::external_memory_win32::NAME)
                    && (surf_pair.is_none() || has_ext(ash::khr::swapchain::NAME)))
                {
                    continue;
                }
                if let Some((qi, _)) = qprops
                    .iter()
                    .enumerate()
                    .find(|(i, q)| {
                        let need_g = surf_pair.is_some();
                        let flags_ok = if need_g {
                            q.queue_flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                        } else {
                            q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        };
                        let pres_ok = match &surf_pair {
                            Some((se, s)) => se.get_physical_device_surface_support(pd, *i as u32, *s).unwrap_or(false),
                            None => true,
                        };
                        flags_ok && pres_ok
                    })
                {
                    chosen_pd = Some(pd);
                    chosen_qfam = qi as u32;
                    gpu_name = CStr::from_ptr(props.device_name.as_ptr())
                        .to_string_lossy()
                        .into_owned();
                    if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                        break;
                    }
                }
            }
            let pd = chosen_pd.ok_or_else(|| {
                "No Vulkan GPU with VK_KHR_ray_query + VK_KHR_external_memory_win32 found".to_string()
            })?;
            let mem_props = instance.get_physical_device_memory_properties(pd);

            let q_prios = [1.0f32];
            let q_infos = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(chosen_qfam)
                .queue_priorities(&q_prios)];
            let mut dev_exts = vec![
                ash::khr::acceleration_structure::NAME.as_ptr(),
                ash::khr::ray_query::NAME.as_ptr(),
                ash::khr::deferred_host_operations::NAME.as_ptr(),
                ash::khr::external_memory_win32::NAME.as_ptr(),
            ];
            if surf_pair.is_some() {
                dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
            }
            let mut feat_bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
                .buffer_device_address(true);
            let mut feat_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut feat_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let dev_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&q_infos)
                .enabled_extension_names(&dev_exts)
                .push_next(&mut feat_bda)
                .push_next(&mut feat_as)
                .push_next(&mut feat_rq);
            let device = instance
                .create_device(pd, &dev_info, None)
                .map_err(|e| format!("vkCreateDevice: {e}"))?;
            let queue = device.get_device_queue(chosen_qfam, 0);
            let as_ext = ash::khr::acceleration_structure::Device::new(&instance, &device);

            let cmd_pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(chosen_qfam)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("create_command_pool: {e}"))?;
            let cmd_buf = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(cmd_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(|e| format!("allocate_command_buffers: {e}"))?[0];
            let fence = device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("create_fence: {e}"))?;

            // 1. Build Hardware BLASes & TLAS matching CUDA's exact packed `islot` instance ordering!
            let (blas_handles, blas_addrs, blas_storage) =
                Self::build_blases(&device, &mem_props, queue, &as_ext, cmd_buf, scene)?;
            let (tlas_handle, tlas_storage) = Self::build_tlas_from_packed(
                &device,
                &mem_props,
                queue,
                &as_ext,
                cmd_buf,
                &blas_addrs,
                &packed,
            )?;

            // 2. Allocate Zero-Copy Shared Vulkan+CUDA VRAM buffers (3*W*H rays for spatial + 2 god-rays!)
            let max_rays = width * height * 3;
            let ray_bytes = (max_rays * 32) as u64;
            let rgba_bytes = (width * height * 4) as u64;
            let shared_ray_in = create_shared_vk_cuda_buf(
                &instance,
                &device,
                &mem_props,
                ray_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let shared_hit_out = create_shared_vk_cuda_buf(
                &instance,
                &device,
                &mem_props,
                ray_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            let shared_rgba8 = create_shared_vk_cuda_buf(
                &instance,
                &device,
                &mem_props,
                rgba_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )?;

            // 3. Wavefront GL_EXT_ray_query Compute Pipeline
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let ds_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("ds_layout: {e}"))?;
            let pc_range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(std::mem::size_of::<WfPushConstants>() as u32)];
            let pipe_layout = device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[ds_layout])
                        .push_constant_ranges(&pc_range),
                    None,
                )
                .map_err(|e| format!("pipe_layout: {e}"))?;

            let spv_u32: Vec<u32> = HW_RT_WF_SPV
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let shader = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spv_u32), None)
                .map_err(|e| format!("shader_module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(c"main");
            let pipe = device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(pipe_layout)],
                    None,
                )
                .map_err(|(_, e)| format!("compute_pipeline: {e}"))?[0];

            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(2),
            ];
            let ds_pool = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(|e| format!("ds_pool: {e}"))?;
            let ds_set = device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(ds_pool)
                        .set_layouts(&[ds_layout]),
                )
                .map_err(|e| format!("alloc ds: {e}"))?[0];

            Self::write_descriptors(
                &device,
                ds_set,
                tlas_handle,
                &shared_ray_in,
                &shared_hit_out,
            );

            let sc_presenter = if let Some((surface_ext, surface)) = surf_pair {
                let caps = surface_ext
                    .get_physical_device_surface_capabilities(pd, surface)
                    .map_err(|e| format!("caps: {e}"))?;
                let img_cnt = (caps.min_image_count + 1)
                    .min(if caps.max_image_count > 0 { caps.max_image_count } else { 3 });
                let swapchain_ext = ash::khr::swapchain::Device::new(&instance, &device);
                let sc_info = vk::SwapchainCreateInfoKHR::default()
                    .surface(surface)
                    .min_image_count(img_cnt)
                    .image_format(vk::Format::R8G8B8A8_UNORM)
                    .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                    .image_extent(vk::Extent2D { width: width as u32, height: height as u32 })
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
                let cb = device
                    .allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(cmd_pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    )
                    .map_err(|e| format!("alloc pres cb: {e}"))?[0];
                let sem_avail = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
                let sem_done = device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(|e| format!("{e}"))?;
                let sc_fence = device
                    .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
                    .map_err(|e| format!("{e}"))?;
                Some(SwapchainPresenter {
                    surface_ext, surface, swapchain_ext, swapchain, sc_images,
                    cmd_buf: cb, sem_avail, sem_done, fence: sc_fence,
                })
            } else {
                None
            };

            Ok((Self {
                width,
                height,
                gpu_name,
                has_godrays,
                cu_eng,
                cu_kernels,
                cu_ws,
                _entry: entry,
                instance,
                device,
                mem_props,
                queue,
                as_ext,
                cmd_pool,
                cmd_buf,
                fence,
                blas_handles,
                blas_addrs,
                blas_storage,
                tlas_handle,
                tlas_storage,
                ds_layout,
                pipe_layout,
                shader,
                pipe,
                ds_pool,
                ds_set,
                shared_ray_in,
                shared_hit_out,
                shared_rgba8,
            }, sc_presenter))
        }
    }

    pub fn present_swapchain(&mut self, sp: &mut SwapchainPresenter) -> Result<(), String> {
        unsafe {
            let _ = self.device.wait_for_fences(&[sp.fence], true, u64::MAX);
            let _ = self.device.reset_fences(&[sp.fence]);
            let (img_idx, _) = sp
                .swapchain_ext
                .acquire_next_image(sp.swapchain, u64::MAX, sp.sem_avail, vk::Fence::null())
                .map_err(|e| format!("acquire_next_image: {e}"))?;
            let img = sp.sc_images[img_idx as usize];
            self.device.reset_command_buffer(sp.cmd_buf, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("{e}"))?;
            self.device.begin_command_buffer(sp.cmd_buf, &vk::CommandBufferBeginInfo::default()).map_err(|e| format!("{e}"))?;
            let sub = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
            let to_dst = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(img)
                .subresource_range(sub)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            self.device.cmd_pipeline_barrier(
                sp.cmd_buf, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(), &[], &[], &[to_dst],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: self.width as u32, height: self.height as u32, depth: 1 });
            self.device.cmd_copy_buffer_to_image(
                sp.cmd_buf, self.shared_rgba8.vk_buffer, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region],
            );
            let to_pres = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(img)
                .subresource_range(sub)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            self.device.cmd_pipeline_barrier(
                sp.cmd_buf, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(), &[], &[], &[to_pres],
            );
            self.device.end_command_buffer(sp.cmd_buf).map_err(|e| format!("{e}"))?;
            let wait_sems = [sp.sem_avail];
            let sig_sems = [sp.sem_done];
            let wait_stages = [vk::PipelineStageFlags::TRANSFER];
            let cbs = [sp.cmd_buf];
            self.device
                .queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().wait_semaphores(&wait_sems).wait_dst_stage_mask(&wait_stages).command_buffers(&cbs).signal_semaphores(&sig_sems)],
                    sp.fence,
                )
                .map_err(|e| format!("present submit: {e}"))?;
            let scs = [sp.swapchain];
            let idxs = [img_idx];
            let _ = sp.swapchain_ext.queue_present(
                self.queue,
                &vk::PresentInfoKHR::default().wait_semaphores(&sig_sems).swapchains(&scs).image_indices(&idxs),
            );
        }
        Ok(())
    }

    pub fn destroy_swapchain(&mut self, sp: &mut SwapchainPresenter) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_fence(sp.fence, None);
            self.device.destroy_semaphore(sp.sem_done, None);
            self.device.destroy_semaphore(sp.sem_avail, None);
            sp.swapchain_ext.destroy_swapchain(sp.swapchain, None);
            sp.surface_ext.destroy_surface(sp.surface, None);
        }
    }

    unsafe fn write_descriptors(
        device: &ash::Device,
        ds_set: vk::DescriptorSet,
        tlas_handle: vk::AccelerationStructureKHR,
        ray_in: &SharedVkCudaBuf,
        hit_out: &SharedVkCudaBuf,
    ) {
        let tlas_arr = [tlas_handle];
        let mut as_write =
            vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&tlas_arr);
        let mut w0 = vk::WriteDescriptorSet::default()
            .dst_set(ds_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut as_write);
        w0.descriptor_count = 1;
        let b_in = [vk::DescriptorBufferInfo::default()
            .buffer(ray_in.vk_buffer)
            .offset(0)
            .range(ray_in.size_bytes)];
        let b_out = [vk::DescriptorBufferInfo::default()
            .buffer(hit_out.vk_buffer)
            .offset(0)
            .range(hit_out.size_bytes)];
        let w1 = vk::WriteDescriptorSet::default()
            .dst_set(ds_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b_in);
        let w2 = vk::WriteDescriptorSet::default()
            .dst_set(ds_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&b_out);
        device.update_descriptor_sets(&[w0, w1, w2], &[]);
    }

    unsafe fn build_single_blas(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        as_ext: &ash::khr::acceleration_structure::Device,
        cmd_buf: vk::CommandBuffer,
        tris: &[nlo_core::tlas_bvh::AaaTri],
    ) -> Result<(vk::AccelerationStructureKHR, vk::DeviceAddress, VkBuf), String> {
        let mut verts: Vec<[f32; 3]> = Vec::with_capacity(tris.len() * 3);
        for t in tris {
            verts.push(t.v0);
            verts.push(t.v1);
            verts.push(t.v2);
        }
        let prim_count = tris.len() as u32;
        let vbuf = upload_host_buf(
            device,
            mem_props,
            &verts,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;
        let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vbuf.device_addr,
            })
            .vertex_stride(12)
            .max_vertex((verts.len().saturating_sub(1)) as u32)
            .index_type(vk::IndexType::NONE_KHR);
        let geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri_data });
        let geoms = [geom];
        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        let mut sz_info = vk::AccelerationStructureBuildSizesInfoKHR::default();
        as_ext.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build_info,
            &[prim_count],
            &mut sz_info,
        );
        let as_buf = create_buf(
            device,
            mem_props,
            sz_info.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let scratch = create_buf(
            device,
            mem_props,
            sz_info.build_scratch_size + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let blas_h = as_ext
            .create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(as_buf.buffer)
                    .size(sz_info.acceleration_structure_size)
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                None,
            )
            .map_err(|e| format!("create_blas: {e}"))?;
        let build_cmd = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(blas_h)
            .geometries(&geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: (scratch.device_addr + 255) & !255,
            });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(prim_count)];
        device.reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cmd_buf, &vk::CommandBufferBeginInfo::default()).unwrap();
        as_ext.cmd_build_acceleration_structures(cmd_buf, &[build_cmd], &[&range]);
        device.end_command_buffer(cmd_buf).unwrap();
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd_buf])],
                vk::Fence::null(),
            )
            .map_err(|e| format!("submit blas: {e}"))?;
        device.queue_wait_idle(queue).unwrap();
        let addr = as_ext.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(blas_h),
        );
        destroy_buf(device, &vbuf);
        destroy_buf(device, &scratch);
        Ok((blas_h, addr, as_buf))
    }

    unsafe fn build_blases(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        as_ext: &ash::khr::acceleration_structure::Device,
        cmd_buf: vk::CommandBuffer,
        scene: &TlasScene,
    ) -> Result<(Vec<vk::AccelerationStructureKHR>, Vec<vk::DeviceAddress>, Vec<VkBuf>), String> {
        let mut hs = Vec::with_capacity(scene.blases.len());
        let mut addrs = Vec::with_capacity(scene.blases.len());
        let mut bufs = Vec::with_capacity(scene.blases.len());
        for blas in &scene.blases {
            let (h, a, b) = Self::build_single_blas(device, mem_props, queue, as_ext, cmd_buf, &blas.tris)?;
            hs.push(h);
            addrs.push(a);
            bufs.push(b);
        }
        Ok((hs, addrs, bufs))
    }

    /// Build Hardware TLAS strictly in CUDA's exact packed `islot = 0..num_instances` order so
    /// `instanceCustomIndex == islot` indexes directly into `d_tlas_instances`!
    unsafe fn build_tlas_from_packed(
        device: &ash::Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        queue: vk::Queue,
        as_ext: &ash::khr::acceleration_structure::Device,
        cmd_buf: vk::CommandBuffer,
        blas_addrs: &[vk::DeviceAddress],
        packed: &PackedTlasGpu,
    ) -> Result<(vk::AccelerationStructureKHR, VkBuf), String> {
        let mut vk_insts = Vec::with_capacity(packed.num_instances);
        for islot in 0..packed.num_instances {
            let base = islot * 40;
            let mut o2w = [0.0f32; 12];
            o2w.copy_from_slice(&packed.tlas_instances_f32[base + 12..base + 24]);
            let blas_node_off = packed.tlas_instances_f32[base + 36].to_bits();
            let blas_tri_off = packed.tlas_instances_f32[base + 37].to_bits();
            let blas_id = (0..packed.blas_tri_offsets.len())
                .find(|&b| {
                    packed.blas_node_offsets[b] == blas_node_off
                        && packed.blas_tri_offsets[b] == blas_tri_off
                })
                .unwrap_or(0);
            vk_insts.push(vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: o2w },
                instance_custom_index_and_mask: vk::Packed24_8::new((islot as u32) & 0x00FF_FFFF, 0xFF),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: blas_addrs[blas_id],
                },
            });
        }
        let inst_buf = upload_host_buf(
            device,
            mem_props,
            &vk_insts,
            vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
            true,
        )?;
        let inst_geom = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: inst_buf.device_addr,
                    }),
            });
        let t_geoms = [inst_geom];
        let t_build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&t_geoms);
        let mut t_sz = vk::AccelerationStructureBuildSizesInfoKHR::default();
        let inst_cnt = vk_insts.len() as u32;
        as_ext.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &t_build_info,
            &[inst_cnt],
            &mut t_sz,
        );
        let tlas_buf = create_buf(
            device,
            mem_props,
            t_sz.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let t_scratch = create_buf(
            device,
            mem_props,
            t_sz.build_scratch_size + 256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let tlas_h = as_ext
            .create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(tlas_buf.buffer)
                    .size(t_sz.acceleration_structure_size)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
            .map_err(|e| format!("create_tlas: {e}"))?;
        let t_cmd = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(tlas_h)
            .geometries(&t_geoms)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: (t_scratch.device_addr + 255) & !255,
            });
        let t_range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(inst_cnt)];
        device.reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cmd_buf, &vk::CommandBufferBeginInfo::default()).unwrap();
        as_ext.cmd_build_acceleration_structures(cmd_buf, &[t_cmd], &[&t_range]);
        device.end_command_buffer(cmd_buf).unwrap();
        device
            .queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd_buf])],
                vk::Fence::null(),
            )
            .map_err(|e| format!("submit tlas: {e}"))?;
        device.queue_wait_idle(queue).unwrap();
        destroy_buf(device, &inst_buf);
        destroy_buf(device, &t_scratch);
        Ok((tlas_h, tlas_buf))
    }

    unsafe fn dispatch_hwrt(&self, pc: WfPushConstants) -> Result<(), String> {
        let count = pc.params[1];
        if count == 0 {
            return Ok(());
        }
        // Guarantee CUDA writes to shared_ray_in are visible before Vulkan HWRT reads them (fixes race under GPU load!).
        self.cu_eng
            .stream
            .synchronize()
            .map_err(|e| format!("cu_sync_before_hwrt: {e:?}"))?;
        let gx = (count + 127) / 128;
        let pc_bytes = std::slice::from_raw_parts(
            (&pc as *const WfPushConstants) as *const u8,
            std::mem::size_of::<WfPushConstants>(),
        );
        self.device.reset_fences(&[self.fence]).map_err(|e| format!("reset_fences: {e}"))?;
        self.device
            .reset_command_buffer(self.cmd_buf, vk::CommandBufferResetFlags::empty())
            .map_err(|e| format!("reset_cb: {e}"))?;
        self.device
            .begin_command_buffer(
                self.cmd_buf,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("begin_cb: {e}"))?;
        self.device
            .cmd_bind_pipeline(self.cmd_buf, vk::PipelineBindPoint::COMPUTE, self.pipe);
        self.device.cmd_bind_descriptor_sets(
            self.cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            self.pipe_layout,
            0,
            &[self.ds_set],
            &[],
        );
        self.device.cmd_push_constants(
            self.cmd_buf,
            self.pipe_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            pc_bytes,
        );
        self.device.cmd_dispatch(self.cmd_buf, gx, 1, 1);
        self.device
            .end_command_buffer(self.cmd_buf)
            .map_err(|e| format!("end_cb: {e}"))?;
        self.device
            .queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[self.cmd_buf])],
                self.fence,
            )
            .map_err(|e| format!("submit hwrt: {e}"))?;
        self.device
            .wait_for_fences(&[self.fence], true, u64::MAX)
            .map_err(|e| format!("wait_fence: {e}"))?;
        Ok(())
    }

    /// Reload a new scene / resolution onto the EXISTING Vulkan device, CUDA context, and pipeline without leaking handles or VRAM!
    pub fn reload_scene(
        &mut self,
        scene: &TlasScene,
        width: usize,
        height: usize,
        seed: u64,
    ) -> Result<(), String> {
        let _ = self.cu_eng.ctx.bind_to_thread();
        let _ = self.cu_eng.stream.synchronize();
        unsafe {
            let _ = self.device.device_wait_idle();
        }
        let packed = scene.pack_gpu();
        self.has_godrays = scene.env.fog_sigma_t > 1e-4
            && (scene.env.sun_rad[0] + scene.env.sun_rad[1] + scene.env.sun_rad[2]) > 1e-4;
        self.cu_ws = CudaAaaGiWorkspace::new(&self.cu_eng, &self.cu_kernels, scene, width, height, seed)
            .map_err(|e| format!("CUDA ws reload: {e:?}"))?;

        unsafe {
            let (new_blas_h, new_blas_a, new_blas_b) = Self::build_blases(
                &self.device,
                &self.mem_props,
                self.queue,
                &self.as_ext,
                self.cmd_buf,
                scene,
            )?;
            let (new_tlas_h, new_tlas_b) = Self::build_tlas_from_packed(
                &self.device,
                &self.mem_props,
                self.queue,
                &self.as_ext,
                self.cmd_buf,
                &new_blas_a,
                &packed,
            )?;

            let old_tlas = std::mem::replace(&mut self.tlas_handle, new_tlas_h);
            let old_tlas_buf = std::mem::replace(&mut self.tlas_storage, new_tlas_b);
            self.as_ext.destroy_acceleration_structure(old_tlas, None);
            destroy_buf(&self.device, &old_tlas_buf);

            let old_blas_h = std::mem::replace(&mut self.blas_handles, new_blas_h);
            self.blas_addrs = new_blas_a;
            let old_blas_b = std::mem::replace(&mut self.blas_storage, new_blas_b);
            for h in old_blas_h {
                self.as_ext.destroy_acceleration_structure(h, None);
            }
            for b in old_blas_b {
                destroy_buf(&self.device, &b);
            }

            let req_ray_bytes = ((width * height * 3) * 32) as u64;
            let req_rgba_bytes = (width * height * 4) as u64;
            if req_ray_bytes > self.shared_ray_in.size_bytes
                || req_rgba_bytes > self.shared_rgba8.size_bytes
            {
                let new_ray_in = create_shared_vk_cuda_buf(
                    &self.instance,
                    &self.device,
                    &self.mem_props,
                    req_ray_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?;
                let new_hit_out = create_shared_vk_cuda_buf(
                    &self.instance,
                    &self.device,
                    &self.mem_props,
                    req_ray_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )?;
                let new_rgba8 = create_shared_vk_cuda_buf(
                    &self.instance,
                    &self.device,
                    &self.mem_props,
                    req_rgba_bytes,
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                )?;
                let old_ri = std::mem::replace(&mut self.shared_ray_in, new_ray_in);
                let old_ho = std::mem::replace(&mut self.shared_hit_out, new_hit_out);
                let old_rg = std::mem::replace(&mut self.shared_rgba8, new_rgba8);
                destroy_shared_buf(&self.device, &old_ri);
                destroy_shared_buf(&self.device, &old_ho);
                destroy_shared_buf(&self.device, &old_rg);
            }

            self.width = width;
            self.height = height;
            Self::write_descriptors(
                &self.device,
                self.ds_set,
                self.tlas_handle,
                &self.shared_ray_in,
                &self.shared_hit_out,
            );
        }
        Ok(())
    }

    /// Update dynamic transforms, skinned hero BLAS, and environment on BOTH Vulkan HW RT and CUDA!
    pub fn update_dynamic_scene(&mut self, scene: &TlasScene) -> Result<(), String> {
        let packed = scene.pack_gpu();
        self.cu_ws
            .upload_dynamic_scene(&self.cu_eng, scene)
            .map_err(|e| format!("cuda upload_dynamic_scene: {e:?}"))?;
        self.has_godrays = scene.env.fog_sigma_t > 1e-4
            && (scene.env.sun_rad[0] + scene.env.sun_rad[1] + scene.env.sun_rad[2]) > 1e-4;
        unsafe {
            self.device.queue_wait_idle(self.queue).unwrap();
            if let Some(sbid) = scene.skinned_blas_id {
                let (nh, na, nb) = Self::build_single_blas(
                    &self.device,
                    &self.mem_props,
                    self.queue,
                    &self.as_ext,
                    self.cmd_buf,
                    &scene.blases[sbid].tris,
                )?;
                let old_h = std::mem::replace(&mut self.blas_handles[sbid], nh);
                self.blas_addrs[sbid] = na;
                let old_b = std::mem::replace(&mut self.blas_storage[sbid], nb);
                self.as_ext.destroy_acceleration_structure(old_h, None);
                destroy_buf(&self.device, &old_b);
            }
            let (new_tlas, new_buf) = Self::build_tlas_from_packed(
                &self.device,
                &self.mem_props,
                self.queue,
                &self.as_ext,
                self.cmd_buf,
                &self.blas_addrs,
                &packed,
            )?;
            let old_tlas = std::mem::replace(&mut self.tlas_handle, new_tlas);
            let old_buf = std::mem::replace(&mut self.tlas_storage, new_buf);
            self.as_ext.destroy_acceleration_structure(old_tlas, None);
            destroy_buf(&self.device, &old_buf);
            Self::write_descriptors(
                &self.device,
                self.ds_set,
                self.tlas_handle,
                &self.shared_ray_in,
                &self.shared_hit_out,
            );
        }
        Ok(())
    }

    pub fn reset_temporal(&mut self) {
        self.cu_ws.reset_temporal();
    }

    pub fn reset_cache(&mut self, seed: u64) -> Result<(), String> {
        self.cu_ws
            .reset_cache(&self.cu_eng, &self.cu_kernels, seed)
            .map_err(|e| format!("reset_cache: {e:?}"))
    }

    pub fn randomize_kpn_weights(&mut self, seed: u64) -> Result<(), String> {
        self.cu_ws
            .randomize_kpn_weights(&self.cu_eng, seed)
            .map_err(|e| format!("randomize_kpn_weights: {e:?}"))
    }

    pub fn configure_nedo(&mut self, cfg: nlo_cuda::cuda_aaa_gi::NedoConfig, seed: u64) -> Result<(), String> {
        self.cu_ws
            .configure_nedo(&self.cu_eng, &self.cu_kernels, cfg, seed)
            .map_err(|e| format!("configure_nedo: {e:?}"))
    }

    pub fn nedo38_audit_invariants(
        &mut self,
        cap_d: i32,
        cap_s: i32,
        spec_only: bool,
        seed: u64,
    ) -> Result<(f64, f64, f64, f64, f64), String> {
        self.cu_ws
            .nedo38_audit_invariants(&self.cu_eng, &self.cu_kernels, cap_d, cap_s, spec_only, seed)
            .map_err(|e| format!("nedo38_audit_invariants: {e:?}"))
    }

    pub fn lean_sym_spec_audit_invariants(
        &mut self,
        cap_mode: i32,
        pass_k: i32,
        use_live_gb: bool,
        seed: u64,
    ) -> Result<(f64, f64, f64, f64), String> {
        self.cu_ws
            .lean_sym_spec_audit_invariants(&self.cu_eng, &self.cu_kernels, cap_mode, pass_k, use_live_gb, seed)
            .map_err(|e| format!("lean_sym_spec_audit_invariants: {e:?}"))
    }

    pub fn nedo_audit_invariants(
        &mut self,
        cap_mode: i32,
        node_mode: i32,
        use_rbar: bool,
        seed: u64,
    ) -> Result<(f64, f64, f64, f64, f64), String> {
        self.cu_ws
            .nedo_audit_invariants(&self.cu_eng, &self.cu_kernels, cap_mode, node_mode, use_rbar, seed)
            .map_err(|e| format!("nedo_audit_invariants: {e:?}"))
    }

    pub fn read_uncertainty_map(&self) -> Result<Vec<f32>, String> {
        self.cu_ws
            .read_uncertainty_map(&self.cu_eng)
            .map_err(|e| format!("read_uncertainty_map: {e:?}"))
    }

    /// Execute one COMPLETE real-time Neural GI frame using RTX Hardware RT Cores + Zero-Copy CUDA Shading & N-BSRF!
    pub fn render_frame_hwrt(
        &mut self,
        cam: &McCamera3D,
        cfg: AaaGiConfig,
        seed: u64,
        ext_rgba8_override: u64,
        readback_hdr: bool,
    ) -> Result<AaaFrameResult, String> {
        let w = self.width;
        let h = self.height;
        let total = (w * h) as u32;
        let prof = cfg.profile_stages;
        let (jx, jy) = self.cu_ws.current_frame_jitter(cfg);
        let ray_ptr = self.shared_ray_in.cu_dev_ptr;
        let hit_ptr = self.shared_hit_out.cu_dev_ptr;
        let rgba_ptr = if ext_rgba8_override != 0 {
            ext_rgba8_override
        } else {
            self.shared_rgba8.cu_dev_ptr
        };

        let t_total = Instant::now();
        let target_alpha_min = if (cfg.fast_opts & 1024) != 0 { 0.001f32 } else { 0.012f32 };
        self.cu_ws
            .set_ggx_alpha_min(&self.cu_eng, &self.cu_kernels, target_alpha_min)
            .map_err(|e| format!("set_ggx_alpha_min: {e:?}"))?;

        // 1. Hardware RT Primary Rays -> CUDA PBR G-Buffer Shade
        let t0 = Instant::now();
        unsafe {
            self.dispatch_hwrt(cam_push_wf(cam, w, h, jx, jy, 0, total))?;
        }
        self.cu_ws
            .hwrt_shade_gbuffer(&self.cu_eng, &self.cu_kernels, cam, cfg, hit_ptr)
            .map_err(|e| format!("hwrt_shade_gbuffer: {e:?}"))?;
        // 1P. exp_041: Optional 2-Bounce Mirror Primary Surface Replacement (fast_opts & 256)
        if (cfg.fast_opts & 256) != 0 {
            let n1 = self
                .cu_ws
                .hwrt_psr_emit(&self.cu_eng, &self.cu_kernels, cam, ray_ptr)
                .map_err(|e| format!("hwrt_psr_emit: {e:?}"))?;
            if n1 > 0 {
                unsafe { self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 1, n1))?; }
                let n2 = self
                    .cu_ws
                    .hwrt_psr_shade(&self.cu_eng, &self.cu_kernels, 1, n1, ray_ptr, hit_ptr)
                    .map_err(|e| format!("hwrt_psr_shade1: {e:?}"))?;
                if n2 > 0 {
                    self.cu_ws
                        .hwrt_mb3_copy_b_rays(&self.cu_eng, &self.cu_kernels, ray_ptr, n2)
                        .map_err(|e| format!("hwrt_psr_copy2: {e:?}"))?;
                    unsafe { self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 1, n2))?; }
                    let _ = self
                        .cu_ws
                        .hwrt_psr_shade(&self.cu_eng, &self.cu_kernels, 2, n2, ray_ptr, hit_ptr)
                        .map_err(|e| format!("hwrt_psr_shade2: {e:?}"))?;
                }
            }
        }
        if prof {
            self.cu_eng.stream.synchronize().map_err(|e| format!("sync: {e:?}"))?;
        }
        let gbuf_ms = if prof { t0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 1B. N-BSRF 3.0/4.0/3.5/5.0 (gi_mode == 7|8|9|10): Train 3-Head WMMA + 4,096 Shadow/AO Probes + Primary Triple-Head Eval BEFORE Sun Shadow!
        let mut v3_train_ms = 0.0f64;
        let mut v3_eval_ms = 0.0f64;
        if cfg.gi_mode == 7 || cfg.gi_mode == 8 || cfg.gi_mode == 9 || cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 18 || cfg.gi_mode == 19 {
            let t_tr3 = Instant::now();
            if self.cu_ws.should_train_frame(cfg.train_every) {
                self.cu_ws
                    .run_online_training(&self.cu_eng, &self.cu_kernels, cam, cfg, seed)
                    .map_err(|e| format!("run_online_training(v3/v4/v5): {e:?}"))?;
            }
            if prof {
                self.cu_eng.stream.synchronize().map_err(|e| format!("sync: {e:?}"))?;
                v3_train_ms = t_tr3.elapsed().as_secs_f64() * 1000.0;
            }
            let t_ev3 = Instant::now();
            if cfg.gi_mode == 18 {
                self.cu_ws
                    .run_v6_primary_eval(&self.cu_eng, &self.cu_kernels, cam, cfg)
                    .map_err(|e| format!("run_v6_primary_eval: {e:?}"))?;
            } else if cfg.gi_mode == 10 || cfg.gi_mode == 17 || cfg.gi_mode == 19 {
                self.cu_ws
                    .run_v5_primary_eval(&self.cu_eng, &self.cu_kernels, cam, cfg)
                    .map_err(|e| format!("run_v5_primary_eval: {e:?}"))?;
            } else if cfg.gi_mode == 8 {
                self.cu_ws
                    .run_v4_primary_eval(&self.cu_eng, &self.cu_kernels, cam, cfg)
                    .map_err(|e| format!("run_v4_primary_eval: {e:?}"))?;
            } else {
                self.cu_ws
                    .run_v3_primary_eval(&self.cu_eng, &self.cu_kernels, cam, cfg)
                    .map_err(|e| format!("run_v3_primary_eval: {e:?}"))?;
            }
            if prof {
                self.cu_eng.stream.synchronize().map_err(|e| format!("sync: {e:?}"))?;
                v3_eval_ms = t_ev3.elapsed().as_secs_f64() * 1000.0;
            }
        }

        // 2. Dedicated Soft-Sun Blocker Shadow (gi_mode == 6|7|8|9|10|11) + ReSTIR DI + Volumetric God-Rays on Hardware RT Cores!
        let prof_sub = std::env::var_os("NLO_PROF_SUB").is_some();
        let t1 = Instant::now();
        if cfg.gi_mode >= 6 && ((cfg.fast_opts & 1) == 0 || self.cu_ws.has_sun) {
            self.cu_ws
                .hwrt_sun_shadow_emit(&self.cu_eng, &self.cu_kernels, cfg, seed, ray_ptr)
                .map_err(|e| format!("hwrt_sun_shadow_emit: {e:?}"))?;
            let t_s1 = Instant::now();
            unsafe {
                self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 1, total))?;
            }
            let d_sun_vk = t_s1.elapsed().as_secs_f64() * 1000.0;
            self.cu_ws
                .hwrt_sun_shadow_finish(&self.cu_eng, &self.cu_kernels, ray_ptr, hit_ptr, cfg.fast_opts)
                .map_err(|e| format!("hwrt_sun_shadow_finish: {e:?}"))?;
            if prof_sub {
                eprintln!("SUB_SUN_TOTAL={:.3} sun_vk={:.3} has_sun={}", t1.elapsed().as_secs_f64() * 1000.0, d_sun_vk, self.cu_ws.has_sun);
            }
        }
        let t_ri = Instant::now();
        self.cu_ws
            .hwrt_restir_init_emit(&self.cu_eng, &self.cu_kernels, cam, cfg, seed, ray_ptr)
            .map_err(|e| format!("hwrt_restir_init_emit: {e:?}"))?;
        let d_ri_emit = t_ri.elapsed().as_secs_f64() * 1000.0;
        let t_ri_vk = Instant::now();
        unsafe {
            self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 2, total))?;
        }
        let d_ri_vk = t_ri_vk.elapsed().as_secs_f64() * 1000.0;
        let t_rs = Instant::now();
        self.cu_ws
            .hwrt_restir_spatial_emit(&self.cu_eng, &self.cu_kernels, cam, cfg, seed, hit_ptr, ray_ptr, self.has_godrays)
            .map_err(|e| format!("hwrt_restir_spatial_emit: {e:?}"))?;
        let d_rs_emit = t_rs.elapsed().as_secs_f64() * 1000.0;
        let t_rs_vk = Instant::now();
        if cfg.use_restir || self.has_godrays {
            let sp_rays = if self.has_godrays {
                total * 3
            } else if cfg.nvc_mode != 0 {
                self.cu_ws.last_nvc_rs_traced
            } else {
                total
            };
            if sp_rays > 0 {
                unsafe {
                    self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 2, sp_rays))?;
                }
            }
        }
        let d_rs_vk = t_rs_vk.elapsed().as_secs_f64() * 1000.0;
        let restir_ms = if prof { t1.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        if prof_sub {
            eprintln!("SUB_RESTIR ri_em={:.3} ri_vk={:.3} rs_em={:.3} rs_vk={:.3} godrays={}", d_ri_emit, d_ri_vk, d_rs_emit, d_rs_vk, self.has_godrays);
        }

        // 3 + 4A. Finish ReSTIR + Online WMMA Training + N-BSRF Pre-Pass + Emit Adaptive GI Bounce Rays
        let t_4a = Instant::now();
        let (nrc_train_stage_ms, dispatch_rays) = self
            .cu_ws
            .hwrt_spatial_finish_train_and_emit_spec(
                &self.cu_eng,
                &self.cu_kernels,
                cam,
                cfg,
                seed,
                hit_ptr,
                ray_ptr,
            )
            .map_err(|e| format!("hwrt_spatial_finish_train_and_emit_spec: {e:?}"))?;
        let d_4a = t_4a.elapsed().as_secs_f64() * 1000.0;
        let nrc_train_ms = v3_train_ms + nrc_train_stage_ms;

        // 4B. Hardware RT Adaptive Diffuse/Specular Bounce Rays
        let t_b = Instant::now();
        if dispatch_rays > 0 {
            unsafe {
                self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 1, dispatch_rays))?;
            }
        }
        let hwrt_bounce_ms = if prof { t_b.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        // 4C + 5. Finish Bounce + Dual/Triple-Head N-BSRF Eval + PCSS Direct Shadow + Dual SVGF + Zero-Copy Composite!
        let (hdr, eval_ms, svgf_ms, skipped, traced, diff_sk, diff_tr, shad_sk, shad_tr) = if cfg.gi_mode == 19 {
            let t_mb3 = Instant::now();
            let (cv_n, b2_n, mut sh_n) = self
                .cu_ws
                .hwrt_mb3_shade_b1(&self.cu_eng, &self.cu_kernels, cfg, seed, ray_ptr, hit_ptr)
                .map_err(|e| format!("hwrt_mb3_shade_b1: {e:?}"))?;
            let d_mb_b1 = t_mb3.elapsed().as_secs_f64() * 1000.0;
            let mut d_mb_b2 = 0.0;
            let mut d_mb_b3 = 0.0;
            let mut d_mb_sh = 0.0;
            let mut b3_n_log = 0u32;
            if b2_n > 0 {
                let t2 = Instant::now();
                self.cu_ws
                    .hwrt_mb3_copy_b_rays(&self.cu_eng, &self.cu_kernels, ray_ptr, b2_n)
                    .map_err(|e| format!("hwrt_mb3_copy_b2: {e:?}"))?;
                unsafe { self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 1, b2_n))?; }
                let (b3_n, sh_n2) = self
                    .cu_ws
                    .hwrt_mb3_shade_bnext(&self.cu_eng, &self.cu_kernels, cfg, seed, 2, b2_n, ray_ptr, hit_ptr)
                    .map_err(|e| format!("hwrt_mb3_shade_b2: {e:?}"))?;
                d_mb_b2 = t2.elapsed().as_secs_f64() * 1000.0;
                sh_n = sh_n2;
                b3_n_log = b3_n;
                if b3_n > 0 {
                    let t3 = Instant::now();
                    self.cu_ws
                        .hwrt_mb3_copy_b_rays(&self.cu_eng, &self.cu_kernels, ray_ptr, b3_n)
                        .map_err(|e| format!("hwrt_mb3_copy_b3: {e:?}"))?;
                    unsafe { self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 1, b3_n))?; }
                    let (_, sh_n3) = self
                        .cu_ws
                        .hwrt_mb3_shade_bnext(&self.cu_eng, &self.cu_kernels, cfg, seed, 3, b3_n, ray_ptr, hit_ptr)
                        .map_err(|e| format!("hwrt_mb3_shade_b3: {e:?}"))?;
                    d_mb_b3 = t3.elapsed().as_secs_f64() * 1000.0;
                    sh_n = sh_n3;
                }
            }
            let mut sh_n_disp = sh_n;
            if sh_n > 0 {
                let ts = Instant::now();
                if cfg.nvc_mode >= 3 {
                    sh_n_disp = self
                        .cu_ws
                        .hwrt_mb3_filter_sh_nvc(&self.cu_eng, &self.cu_kernels, cfg, seed, ray_ptr, sh_n)
                        .map_err(|e| format!("hwrt_mb3_filter_sh_nvc: {e:?}"))?;
                } else {
                    self.cu_ws
                        .hwrt_mb3_copy_sh_rays(&self.cu_eng, &self.cu_kernels, ray_ptr, sh_n)
                        .map_err(|e| format!("hwrt_mb3_copy_sh: {e:?}"))?;
                }
                if sh_n_disp > 0 {
                    unsafe { self.dispatch_hwrt(cam_push_wf(cam, w, h, 0.0, 0.0, 2, sh_n_disp))?; }
                }
                d_mb_sh = ts.elapsed().as_secs_f64() * 1000.0;
            }
            let mb3_ms = if prof { t_mb3.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
            let (hdr, ev_fin_ms, svgf_ms, sk, tr, dsk, dtr, ssk, str_) = self
                .cu_ws
                .hwrt_mb3_finalize_and_composite(
                    &self.cu_eng, &self.cu_kernels, cam, cfg, seed, cv_n, sh_n_disp, ray_ptr, hit_ptr, rgba_ptr, readback_hdr,
                )
                .map_err(|e| format!("hwrt_mb3_finalize_and_composite: {e:?}"))?;
            let t_nvc_tr = Instant::now();
            let nvc_train_ms = if cfg.nvc_mode == 2 || cfg.nvc_mode == 3 || cfg.nvc_mode == 6 {
                self.cu_ws
                    .run_nvc_train_step(&self.cu_eng, &self.cu_kernels, cfg.nvc_mode)
                    .map_err(|e| format!("run_nvc_train_step: {e:?}"))?;
                if prof {
                    self.cu_eng.stream.synchronize().map_err(|e| format!("nvc sync: {e:?}"))?;
                    t_nvc_tr.elapsed().as_secs_f64() * 1000.0
                } else {
                    0.0
                }
            } else {
                0.0
            };
            if prof && nvc_train_ms > 0.0 {
                // Keep nvc_train_ms inside gpu_only_ms without counting readback_hdr PCIe copy!
                if let Some(prev) = self.cu_ws.last_gpu_end {
                    self.cu_ws.last_gpu_end = Some(prev + std::time::Duration::from_secs_f64(nvc_train_ms / 1000.0));
                }
            }
            if prof_sub {
                eprintln!(
                    "SUB_FRAME gbuf={:.3} v5_tr={:.3} v5_ev={:.3} 4a={:.3} b1_vk={:.3} mb_b1={:.3}(cv={}) mb_b2={:.3}(n={}) mb_b3={:.3}(n={}) mb_sh={:.3}(n={}/{}) nvc_tr={:.3} ev_fin={:.3} svgf_raw={:.3} sol={:.3} taa={:.3}",
                    gbuf_ms, v3_train_ms, v3_eval_ms, d_4a, hwrt_bounce_ms, d_mb_b1, cv_n, d_mb_b2, b2_n, d_mb_b3, b3_n_log, d_mb_sh, sh_n_disp, sh_n, nvc_train_ms, ev_fin_ms, svgf_ms, self.cu_ws.last_solver_ms, self.cu_ws.last_taa_ms
                );
            }
            (hdr, mb3_ms + ev_fin_ms + nvc_train_ms, svgf_ms, sk, tr, dsk, dtr, ssk, str_)
        } else {
            self.cu_ws
                .hwrt_finish_spec_and_composite(
                    &self.cu_eng,
                    &self.cu_kernels,
                    cam,
                    cfg,
                    seed,
                    ray_ptr,
                    hit_ptr,
                    rgba_ptr,
                    readback_hdr,
                )
                .map_err(|e| format!("hwrt_finish_spec_and_composite: {e:?}"))?
        };

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let nrc_eval_ms = v3_eval_ms + eval_ms + hwrt_bounce_ms;
        Ok(AaaFrameResult {
            hdr,
            width: w,
            height: h,
            gbuf_ms,
            restir_ms,
            nrc_train_ms,
            nrc_eval_ms,
            svgf_ms: if prof && (cfg.fast_opts & 8) == 0 {
                (total_ms - gbuf_ms - restir_ms - nrc_train_ms - nrc_eval_ms).max(0.0)
            } else {
                svgf_ms
            },
            total_ms,
            gpu_only_ms: self.cu_ws.last_gpu_end.map(|t| t.duration_since(t_total).as_secs_f64() * 1000.0).unwrap_or(total_ms),
            solver_ms: self.cu_ws.last_solver_ms,
            taa_ms: self.cu_ws.last_taa_ms,
            nedo_did_train: self.cu_ws.last_nedo_did_train,
            glossy_rays_skipped: skipped,
            glossy_rays_traced: traced,
            diffuse_rays_skipped: diff_sk,
            diffuse_rays_traced: diff_tr,
            shad_rays_skipped: shad_sk,
            shad_rays_traced: shad_tr,
            nvc_rs_traced: self.cu_ws.last_nvc_rs_traced,
            nvc_rs_active: self.cu_ws.last_nvc_rs_active,
            nvc_sh_traced: self.cu_ws.last_nvc_sh_traced,
            nvc_sh_active: self.cu_ws.last_nvc_sh_active,
        })
    }
}

#[cfg(windows)]
impl Drop for VkCudaHybridGiEngine {
    fn drop(&mut self) {
        let _ = self.cu_eng.ctx.bind_to_thread();
        let _ = self.cu_eng.stream.synchronize();
        unsafe {
            let _ = self.device.device_wait_idle();
            destroy_shared_buf(&self.device, &self.shared_ray_in);
            destroy_shared_buf(&self.device, &self.shared_hit_out);
            destroy_shared_buf(&self.device, &self.shared_rgba8);
            self.device.destroy_descriptor_pool(self.ds_pool, None);
            self.device.destroy_pipeline(self.pipe, None);
            self.device.destroy_shader_module(self.shader, None);
            self.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.device.destroy_descriptor_set_layout(self.ds_layout, None);
            self.as_ext.destroy_acceleration_structure(self.tlas_handle, None);
            destroy_buf(&self.device, &self.tlas_storage);
            for h in &self.blas_handles {
                self.as_ext.destroy_acceleration_structure(*h, None);
            }
            for b in &self.blas_storage {
                destroy_buf(&self.device, b);
            }
            self.device.destroy_fence(self.fence, None);
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
