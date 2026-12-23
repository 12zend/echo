//! Charged particles and the basics of plasma (PH-21-001..006, 008, 013, 016).
//!
//! Scope: the physics needed for visible and measurable phenomena (aurora,
//! lightning afterglow, ionospheric radio reflection, sheaths at walls).
//! Fusion-reactor performance is out of scope (`AGENTS.md` §5).
//!
//! Public APIs take and return typed SI quantities. Internal arithmetic is `f64`.

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

pub mod constants;
pub mod dipole;
pub mod ionization;
pub mod particle;
pub mod pic;
pub mod sheath;
pub mod waves;

/// Magnetic flux density, `M^1 T^-2 I^-1` (T = kg A^-1 s^-2).
///
/// Terms: PH-21-005
pub type MagneticFluxDensity<T = f64> = Quantity<Dim<Z0, P1, N2, N1, Z0, Z0, Z0>, T>;

/// Electric field strength, `L^1 M^1 T^-3 I^-1` (V m^-1 = kg m s^-3 A^-1).
///
/// Terms: PH-21-005
pub type ElectricField<T = f64> = Quantity<Dim<P1, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Number density, `L^-3` (m^-3).
///
/// Terms: PH-21-001
pub type NumberDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Electric potential, `L^2 M^1 T^-3 I^-1` (V).
///
/// Terms: PH-21-004
pub type ElectricPotential<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;
