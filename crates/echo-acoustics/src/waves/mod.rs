//! Wave acoustics: finite differences, layered media, room reverberation and
//! radiation from point sources and apertures.
//!
//! Terms: PH-17-001, PH-17-002, PH-17-003, PH-17-004, PH-17-005, PH-17-006,
//! PH-17-007, PH-17-008, PH-17-009, PH-17-010, PH-17-011, PH-17-012,
//! PH-17-013, PH-17-014, PH-17-015, PH-17-016, PH-17-018, PH-17-032, PH-17-051
//!
//! Scope of this module (T-0290):
//! - [`fdtd`]: 2-D staggered-grid linear acoustics with rigid walls and a sponge
//!   absorbing layer (second order in space and time). 3-D and impedance walls
//!   are not implemented.
//! - [`transfer`]: normal-incidence layer transfer matrices, oblique fluid-fluid
//!   pressure reflection, and the limp-mass transmission loss (mass law).
//! - [`room`]: Sabine and Eyring reverberation times, and rectangular-room image
//!   sources.
//! - [`radiation`]: spherical waves from a point source, two coherent point
//!   sources, and the Fraunhofer single slit.

use echo_core::units::Dim;
use echo_core::units::{Density, Quantity, Velocity};
use typenum::consts::{N1, N2, P1, Z0};

pub mod diffraction;
pub mod fdtd;
pub mod fdtd3d;
pub mod radiation;
pub mod room;
pub mod transfer;

/// Specific acoustic impedance ρc (Pa s m⁻¹ = kg m⁻² s⁻¹).
///
/// Terms: PH-17-003
pub type Impedance<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface density (areal mass) of a panel (kg m⁻²).
///
/// Terms: PH-17-016
pub type SurfaceDensity<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// A homogeneous fluid described by its density and sound speed.
///
/// Terms: PH-17-001, PH-17-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Medium {
    /// Density ρ₀ (kg m⁻³).
    pub rho0: Density<f64>,
    /// Sound speed c (m s⁻¹).
    pub c: Velocity<f64>,
}

impl Medium {
    /// Creates a medium from density and sound speed.
    ///
    /// Terms: PH-17-003
    pub const fn new(rho0: Density<f64>, c: Velocity<f64>) -> Self {
        Self { rho0, c }
    }

    /// Specific acoustic impedance ρ₀ c.
    ///
    /// Terms: PH-17-003
    pub fn impedance(self) -> Impedance<f64> {
        self.rho0 * self.c
    }
}
