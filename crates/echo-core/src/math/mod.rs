//! Vectors, matrices, quaternions and rigid transforms.
//!
//! Self-contained (no external linear-algebra crate). All types are generic over
//! [`Real`], implemented for `f32` and `f64`. The reference implementation uses `f64`
//! (AGENTS.md §4); `f32` is provided for GPU-side and camera-relative values.

pub mod complex;
mod mat3;
mod quat;
mod real;
mod transform;
mod vec3;

pub use mat3::Mat3;
pub use quat::Quat;
pub use real::Real;
pub use transform::RigidTransform;
pub use vec3::Vec3;
