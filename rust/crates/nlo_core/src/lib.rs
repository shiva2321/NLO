//! Pure-Rust system and physics core for Neural Light Optimizer (NLO).

pub mod complex;
pub mod fft2d;
pub mod inverse_cpu;
pub mod nlom;
pub mod scene;
pub mod solvers_cpu;
pub mod transport_cpu;
pub mod ufno_cpu;

pub use inverse_cpu::{optimize_lamp_powers_cpu, InverseOptResult};
pub use nlom::UfnoWeights;
pub use scene::{FieldKind, SceneFields};
pub use solvers_cpu::{
    compute_rel_residual, solve_anderson, solve_bicgstab, solve_fgmres_cpu, solve_source_iteration, SolveResult,
};
pub use transport_cpu::CpuTransport;
pub use ufno_cpu::{ufno_forward_cpu, CpuUfnoCache, CpuUfnoWorkspace};
