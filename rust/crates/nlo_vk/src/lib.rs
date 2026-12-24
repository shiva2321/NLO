//! Native Rust Vulkan backend (`nlo_vk`):
//! 1. `hw_rt`: Real RTX Hardware RT Cores (`VK_KHR_acceleration_structure` + `VK_KHR_ray_query`)
//!    benchmark comparing HW RT vs Software CUDA TLAS/BLAS across 4K..1M+ effective instanced triangles.
//! 2. `interop_viewer`: Zero-copy CUDA-to-Vulkan GPU VRAM sharing (`VK_KHR_external_memory_win32` +
//!    `cuImportExternalMemory`) with automated GPU roundtrip verification and a native `winit` +
//!    `VK_KHR_swapchain` live interactive viewport.

pub mod hw_rt;
#[cfg(windows)]
pub mod hybrid_gi;
pub mod interop_viewer;

pub use hw_rt::{bench_vk_hw_rt_scene, HwRtBenchResult};
#[cfg(windows)]
pub use hybrid_gi::{SwapchainPresenter, VkCudaHybridGiEngine};
pub use interop_viewer::{run_live_swapchain_viewer, verify_cuda_vulkan_zero_copy, viewer_preset_config, ZeroCopyVerifyResult};
