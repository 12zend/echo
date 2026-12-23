//! Rigid-body motion and contact (`echo-mech`, §3 剛体).
//!
//! - [`quat`]: unit quaternions for orientation (PH-03-002).
//! - [`inertia`]: inertia of spheres, boxes, cylinders and triangle meshes (PH-03-038).
//! - [`body`]: shapes, materials, state, and the free-rotation integrator (PH-03-002, PH-03-050).
//! - [`collision`]: contacts against planes and box-box, first contact time (PH-03-020).
//! - [`world`]: stepping with sequential impulses, restitution and Coulomb friction
//!   (PH-03-021, PH-03-022, PH-03-025, PH-03-026, PH-03-037, PH-03-055).
//!
//! Units: the public API uses `echo-core::units` types. Inside the kernels, all values are SI
//! `f64`. Dimensionless unit vectors and coefficients are plain `f64`.
//!
//! Terms: PH-03-002, PH-03-008, PH-03-009, PH-03-010, PH-03-020, PH-03-021, PH-03-022,
//! PH-03-025, PH-03-026, PH-03-037, PH-03-038, PH-03-039, PH-03-049, PH-03-050, PH-03-055

pub mod body;
pub mod collision;
pub mod inertia;
pub mod quat;
pub mod world;

mod vec3;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, P1, P2, Z0};

/// Moment of inertia, `M L²` (kg m²).
///
/// Terms: PH-03-038
pub type MomentOfInertia<T = f64> = Quantity<Dim<P2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Angular velocity, `T⁻¹` (rad s⁻¹; the radian is dimensionless).
///
/// Terms: PH-03-002
pub type AngularVelocity<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>, T>;
