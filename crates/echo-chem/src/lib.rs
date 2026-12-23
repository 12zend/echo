//! `echo-chem` — Chemical reactions, combustion and electrochemistry.
//!
//! 担当分野: §11 化学、§12 燃焼、§24 電気化学（`docs/01_architecture.md` §11）。

pub mod electrochemistry;
pub mod kinetics;

/// Combustion. Only the diffusion-flame part is registered here (T-0278); the parent
/// module is inline so that `combustion/mod.rs` is not needed by this task.
pub mod combustion {
    pub mod diffusion;
}
