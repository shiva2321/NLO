//! Native Vulkan `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` Hardware RT Cores Benchmark.

use ash::vk;
use nlo_core::mc_3d::McCamera3D;
use nlo_core::tlas_bvh::TlasScene;
use std::ffi::CStr;
use std::time::Instant;

const HW_RT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hw_rt_bench.spv"));

#[derive(Clone, Debug)]
pub struct HwRtBenchResult {
    pub gpu_name: String,
    pub width: usize,
    pub height: usize,
    pub num_blases: usize,
    pub num_instances: usize,
    pub unique_tris: usize,
    pub effective_instanced_tris: usize,
    pub as_build_ms: f64,
    pub primary_only_gpu_ms: f64,
    pub primary_plus_shadow_gpu_ms: f64,
    pub primary_plus_shadow_wall_ms: f64,
    pub hit_fraction: f64,
    pub mean_hit_t: f64,
    pub sample_hits: Vec<(usize, usize, f32)>, // (x, y, hit_t) for parity check vs CPU/CUDA!
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PushConstants {
    cam_pos_w: [f32; 4],
    cam_fwd_h: [f32; 4],
    cam_right_sh: [f32; 4],
    cam_up_pad: [f32; 4],
    sun_dir_pad: [f32; 4],
}

struct VkBuf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    _size: vk::DeviceSize,
    device_addr: vk::DeviceAddress,
}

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
    let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
        .flags(if need_bda { vk::MemoryAllocateFlags::DEVICE_ADDRESS } else { vk::MemoryAllocateFlags::empty() });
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

unsafe fn destroy_buf(device: &ash::Device, b: &VkBuf) {
    device.destroy_buffer(b.buffer, None);
    device.free_memory(b.memory, None);
}

fn cam_push(cam: &McCamera3D, sun_dir: [f32; 3], w: usize, h: usize, shadow: bool) -> PushConstants {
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
    PushConstants {
        cam_pos_w: [cam.pos[0], cam.pos[1], cam.pos[2], w as f32],
        cam_fwd_h: [fu[0], fu[1], fu[2], h as f32],
        cam_right_sh: [ru[0] * half_w, ru[1] * half_w, ru[2] * half_w, if shadow { 1.0 } else { 0.0 }],
        cam_up_pad: [uu[0] * half_h, uu[1] * half_h, uu[2] * half_h, 0.0],
        sun_dir_pad: [sun_dir[0], sun_dir[1], sun_dir[2], 0.0],
    }
}

/// Build native Vulkan HW BLASes + TLAS for `scene` and benchmark `VK_KHR_ray_query` on RTX RT Cores.
pub fn bench_vk_hw_rt_scene(
    scene: &TlasScene,
    cam: &McCamera3D,
    width: usize,
    height: usize,
    iters: usize,
) -> Result<HwRtBenchResult, String> {
    unsafe {
        let entry = ash::Entry::load().map_err(|e| format!("Vulkan load failed: {e}"))?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"nlo_vk_hwrt")
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let inst_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = entry
            .create_instance(&inst_info, None)
            .map_err(|e| format!("vkCreateInstance: {e}"))?;

        let phys_devs = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("enumerate_physical_devices: {e}"))?;
        let mut chosen_pd = None;
        let mut chosen_qfam = 0u32;
        let mut gpu_name = String::new();
        let mut timestamp_period = 1.0f32;

        for pd in phys_devs {
            let props = instance.get_physical_device_properties(pd);
            let qprops = instance.get_physical_device_queue_family_properties(pd);
            let exts = instance
                .enumerate_device_extension_properties(pd)
                .unwrap_or_default();
            let has_ext = |name: &CStr| {
                exts.iter().any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name)
            };
            let ok_rt = has_ext(ash::khr::acceleration_structure::NAME)
                && has_ext(ash::khr::ray_query::NAME)
                && has_ext(ash::khr::deferred_host_operations::NAME);
            if !ok_rt {
                continue;
            }
            if let Some((qi, _)) = qprops
                .iter()
                .enumerate()
                .find(|(_, q)| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            {
                chosen_pd = Some(pd);
                chosen_qfam = qi as u32;
                gpu_name = CStr::from_ptr(props.device_name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                timestamp_period = props.limits.timestamp_period;
                if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                    break;
                }
            }
        }
        let pd = chosen_pd.ok_or_else(|| "No Vulkan GPU with VK_KHR_ray_query + VK_KHR_acceleration_structure found".to_string())?;
        let mem_props = instance.get_physical_device_memory_properties(pd);

        let q_prios = [1.0f32];
        let q_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(chosen_qfam)
            .queue_priorities(&q_prios)];
        let dev_exts = [
            ash::khr::acceleration_structure::NAME.as_ptr(),
            ash::khr::ray_query::NAME.as_ptr(),
            ash::khr::deferred_host_operations::NAME.as_ptr(),
        ];

        let mut feat_bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
            .buffer_device_address(true);
        let mut feat_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut feat_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default()
            .ray_query(true);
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

        // ---- 1. Build Hardware BLASes & TLAS ----
        let t_as0 = Instant::now();
        let mut blas_handles = Vec::with_capacity(scene.blases.len());
        let mut blas_addrs = Vec::with_capacity(scene.blases.len());
        let mut blas_storage_bufs = Vec::with_capacity(scene.blases.len());
        let mut temp_bufs = Vec::new();

        for blas in &scene.blases {
            let mut verts: Vec<[f32; 3]> = Vec::with_capacity(blas.tris.len() * 3);
            for t in &blas.tris {
                verts.push(t.v0);
                verts.push(t.v1);
                verts.push(t.v2);
            }
            let prim_count = blas.tris.len() as u32;
            let vbuf = upload_host_buf(
                &device,
                &mem_props,
                &verts,
                vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                    | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
                true,
            )?;

            let tri_data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::R32G32B32_SFLOAT)
                .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vbuf.device_addr })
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
                &device,
                &mem_props,
                sz_info.acceleration_structure_size,
                vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                true,
            )?;
            let scratch = create_buf(
                &device,
                &mem_props,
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
            let range = vk::AccelerationStructureBuildRangeInfoKHR::default()
                .primitive_count(prim_count);
            let ranges = [range];

            device.reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
            device.begin_command_buffer(cmd_buf, &vk::CommandBufferBeginInfo::default()).unwrap();
            as_ext.cmd_build_acceleration_structures(cmd_buf, &[build_cmd], &[&ranges]);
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
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(blas_h),
            );
            blas_handles.push(blas_h);
            blas_addrs.push(addr);
            blas_storage_bufs.push(as_buf);
            temp_bufs.push(vbuf);
            temp_bufs.push(scratch);
        }

        // Build Hardware TLAS from all scene instances
        let mut vk_insts = Vec::with_capacity(scene.instances.len());
        for inst in &scene.instances {
            let m = inst.obj_to_world;
            vk_insts.push(vk::AccelerationStructureInstanceKHR {
                transform: vk::TransformMatrixKHR { matrix: m },
                instance_custom_index_and_mask: vk::Packed24_8::new(inst.inst_id & 0x00FF_FFFF, 0xFF),
                instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                    0,
                    vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
                ),
                acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                    device_handle: blas_addrs[inst.blas_id as usize],
                },
            });
        }
        let inst_buf = upload_host_buf(
            &device,
            &mem_props,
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
            &device,
            &mem_props,
            t_sz.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let t_scratch = create_buf(
            &device,
            &mem_props,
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
            .queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd_buf])], vk::Fence::null())
            .map_err(|e| format!("submit tlas: {e}"))?;
        device.queue_wait_idle(queue).unwrap();
        let as_build_ms = t_as0.elapsed().as_secs_f64() * 1000.0;

        // ---- 2. Compute Pipeline with GL_EXT_ray_query ----
        let out_bytes = (width * height * 16) as vk::DeviceSize;
        let out_dev = create_buf(
            &device,
            &mem_props,
            out_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let out_stage = create_buf(
            &device,
            &mem_props,
            out_bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;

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
            .size(std::mem::size_of::<PushConstants>() as u32)];
        let pipe_layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[ds_layout])
                    .push_constant_ranges(&pc_range),
                None,
            )
            .map_err(|e| format!("pipe_layout: {e}"))?;

        let spv_u32: Vec<u32> = HW_RT_SPV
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
                .descriptor_count(1),
        ];
        let ds_pool = device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
            .map_err(|e| format!("ds_pool: {e}"))?;
        let ds = device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(ds_pool)
                    .set_layouts(&[ds_layout]),
            )
            .map_err(|e| format!("alloc_ds: {e}"))?[0];

        let tlas_arr = [tlas_h];
        let mut write_as = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&tlas_arr);
        let mut w0 = vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut write_as);
        w0.descriptor_count = 1;
        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(out_dev.buffer)
            .offset(0)
            .range(out_bytes)];
        let w1 = vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&buf_info);
        device.update_descriptor_sets(&[w0, w1], &[]);

        // GPU timestamp query pool
        let qpool = device
            .create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
            .map_err(|e| format!("query_pool: {e}"))?;

        let gx = ((width + 15) / 16) as u32;
        let gy = ((height + 7) / 8) as u32;

        let run_pass = |shadow: bool, reps: usize| -> Result<(f64, f64), String> {
            let pc = cam_push(cam, scene.env.sun_dir, width, height, shadow);
            let pc_bytes = std::slice::from_raw_parts(
                (&pc as *const PushConstants) as *const u8,
                std::mem::size_of::<PushConstants>(),
            );
            let mut gpu_sum = 0.0f64;
            let mut wall_sum = 0.0f64;
            for r in 0..(reps + 3) {
                device.reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
                device.begin_command_buffer(cmd_buf, &vk::CommandBufferBeginInfo::default()).unwrap();
                device.cmd_reset_query_pool(cmd_buf, qpool, 0, 2);
                device.cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe);
                device.cmd_bind_descriptor_sets(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipe_layout, 0, &[ds], &[]);
                device.cmd_push_constants(cmd_buf, pipe_layout, vk::ShaderStageFlags::COMPUTE, 0, pc_bytes);
                device.cmd_write_timestamp(cmd_buf, vk::PipelineStageFlags::TOP_OF_PIPE, qpool, 0);
                device.cmd_dispatch(cmd_buf, gx, gy, 1);
                device.cmd_write_timestamp(cmd_buf, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qpool, 1);
                device.end_command_buffer(cmd_buf).unwrap();

                let tw0 = Instant::now();
                device
                    .queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd_buf])], vk::Fence::null())
                    .map_err(|e| format!("submit dispatch: {e}"))?;
                device.queue_wait_idle(queue).unwrap();
                let w_ms = tw0.elapsed().as_secs_f64() * 1000.0;

                let mut ts = [0u64; 2];
                device
                    .get_query_pool_results(qpool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .map_err(|e| format!("get_query_pool_results: {e}"))?;
                let g_ms = (ts[1].saturating_sub(ts[0]) as f64) * (timestamp_period as f64) * 1e-6;
                if r >= 3 {
                    gpu_sum += g_ms;
                    wall_sum += w_ms;
                }
            }
            let n = reps.max(1) as f64;
            Ok((gpu_sum / n, wall_sum / n))
        };

        let (primary_only_gpu_ms, _) = run_pass(false, iters)?;
        let (primary_plus_shadow_gpu_ms, primary_plus_shadow_wall_ms) = run_pass(true, iters)?;

        // Copy output to staging buffer & verify hits
        device.reset_command_buffer(cmd_buf, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cmd_buf, &vk::CommandBufferBeginInfo::default()).unwrap();
        device.cmd_copy_buffer(
            cmd_buf,
            out_dev.buffer,
            out_stage.buffer,
            &[vk::BufferCopy::default().size(out_bytes)],
        );
        device.end_command_buffer(cmd_buf).unwrap();
        device
            .queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cmd_buf])], vk::Fence::null())
            .unwrap();
        device.queue_wait_idle(queue).unwrap();

        let ptr = device
            .map_memory(out_stage.memory, 0, out_bytes, vk::MemoryMapFlags::empty())
            .unwrap() as *const [f32; 4];
        let slice = std::slice::from_raw_parts(ptr, width * height);
        let mut hits = 0usize;
        let mut t_sum = 0.0f64;
        for px in slice {
            if px[0] > 0.0 {
                hits += 1;
                t_sum += px[0] as f64;
            }
        }
        let mut sample_hits = Vec::new();
        for sy in [height / 4, height / 2, (3 * height) / 4] {
            for sx in [width / 4, width / 2, (3 * width) / 4] {
                sample_hits.push((sx, sy, slice[sy * width + sx][0]));
            }
        }
        device.unmap_memory(out_stage.memory);

        // Clean Vulkan teardown
        device.destroy_query_pool(qpool, None);
        device.destroy_descriptor_pool(ds_pool, None);
        device.destroy_pipeline(pipe, None);
        device.destroy_shader_module(shader, None);
        device.destroy_pipeline_layout(pipe_layout, None);
        device.destroy_descriptor_set_layout(ds_layout, None);
        destroy_buf(&device, &out_dev);
        destroy_buf(&device, &out_stage);
        as_ext.destroy_acceleration_structure(tlas_h, None);
        destroy_buf(&device, &tlas_buf);
        destroy_buf(&device, &inst_buf);
        destroy_buf(&device, &t_scratch);
        for bh in blas_handles {
            as_ext.destroy_acceleration_structure(bh, None);
        }
        for b in blas_storage_bufs {
            destroy_buf(&device, &b);
        }
        for b in temp_bufs {
            destroy_buf(&device, &b);
        }
        device.destroy_command_pool(cmd_pool, None);
        device.destroy_device(None);
        instance.destroy_instance(None);

        Ok(HwRtBenchResult {
            gpu_name,
            width,
            height,
            num_blases: scene.blases.len(),
            num_instances: scene.instances.len(),
            unique_tris: scene.unique_blas_tris(),
            effective_instanced_tris: scene.effective_instanced_tris(),
            as_build_ms,
            primary_only_gpu_ms,
            primary_plus_shadow_gpu_ms,
            primary_plus_shadow_wall_ms,
            hit_fraction: hits as f64 / (width * height) as f64,
            mean_hit_t: if hits > 0 { t_sum / hits as f64 } else { 0.0 },
            sample_hits,
        })
    }
}
