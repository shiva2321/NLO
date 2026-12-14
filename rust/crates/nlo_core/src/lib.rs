//! Pure-Rust system and physics core for Neural Light Optimizer (NLO).

pub mod benchmarks_obj;
pub mod bvh_mesh;
pub mod complex;
pub mod fft2d;
pub mod inverse_3d;
pub mod inverse_cpu;
pub mod mc_3d;
pub mod nlom;
pub mod nlom3;
pub mod pbr_tex;
pub mod scene;
pub mod solvers_cpu;
pub mod tlas_bvh;
pub mod transport_3d;
pub mod transport_cpu;
pub mod ufno_3d_cpu;
pub mod ufno_cpu;

pub use inverse_cpu::{optimize_lamp_powers_cpu, InverseOptResult, ProjectedLbfgs};
pub use nlom::UfnoWeights;
pub use nlom3::Ufno3dWeights;
pub use scene::{FieldKind, SceneFields};
pub use solvers_cpu::{
    compute_rel_residual, solve_anderson, solve_bicgstab, solve_fgmres_cpu, solve_source_iteration, SolveResult,
};
pub use transport_3d::{solve_source_iter_3d_cpu, CpuTransport3D, SceneFields3D};
pub use transport_cpu::CpuTransport;
pub use ufno_3d_cpu::{
    solve_bicgstab_3d_cpu, solve_fgmres_3d_cpu, solve_gmres_3d_cpu, solve_oneshot_gmres_3d_cpu,
    ufno3d_forward_cpu, CpuUfno3dCache, CpuUfno3dWorkspace,
};
pub use ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
