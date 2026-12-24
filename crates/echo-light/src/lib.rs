//! `echo-light` — Light transport: spectral, polarized, volumetric, refractive-index fields, time-resolved.
//!
//! 担当分野: §8 光学（輸送側）（`docs/01_architecture.md` §11）。

pub mod appearance;
pub mod labs;

pub mod atmosphere;
pub mod cloudscape;
pub mod geometry;
pub mod integrator;
pub mod polarization;
pub mod volume;

/// GPU (wgpu/WGSL) fast implementations. Enabled with the `gpu` feature (ADR-0001).
#[cfg(feature = "gpu")]
pub mod gpu;
