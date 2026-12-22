//! Polarization: Stokes vectors and Mueller matrices (reference implementation, `f64`).
//!
//! Stokes components are dimensionless, so `f64` is used directly. Conventions are documented
//! in [`stokes`] and [`mueller`].
//!
//! Terms: PH-08-033, PH-08-036, PH-08-037

pub mod mueller;
pub mod stokes;
pub mod vertex;

pub use mueller::{Mueller, frame_rotation};
pub use stokes::{Frame, Stokes};
