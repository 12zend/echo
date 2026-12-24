//! Circuits, induction and related electromagnetic phenomena (PH-07-004, 006–008,
//! 013–016, 028, 035–037, 066, 069).
//!
//! Scope: lumped circuits solved by modified nodal analysis (time domain with
//! trapezoidal integration, and phasor AC), eddy currents in a plate and a
//! solid cylinder, Joule and induction heating, Debye dielectric loss and
//! Johnson–Nyquist noise.
//!
//! Public APIs take typed SI quantities. Internal arithmetic is `f64`.
//! Constants come from `crate::plasma::constants` (CODATA 2022 / SI 2019).

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, P4, Z0};

pub mod bessel;
pub mod complex;
pub mod dielectric;
pub mod eddy;
pub mod electrostatic;
pub mod joule;
pub mod linalg;
pub mod network;
pub mod noise;
pub mod rlc;

/// Electric potential, `L² M T⁻³ I⁻¹` (V).
///
/// Terms: PH-07-013
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electric resistance, `L² M T⁻³ I⁻²` (Ω).
///
/// Terms: PH-07-007
pub type Resistance<T = f64> = Quantity<Dim<P2, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Electrical conductivity, `L⁻³ M⁻¹ T³ I²` (S m⁻¹).
///
/// Terms: PH-07-008
pub type Conductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;

/// Inductance, `L² M T⁻² I⁻²` (H).
///
/// Terms: PH-07-014
pub type Inductance<T = f64> = Quantity<Dim<P2, P1, N2, N2, Z0, Z0, Z0>, T>;

/// Capacitance, `L⁻² M⁻¹ T⁴ I²` (F).
///
/// Terms: PH-07-066
pub type Capacitance<T = f64> = Quantity<Dim<N2, N1, P4, P2, Z0, Z0, Z0>, T>;

/// Current density, `L⁻² I` (A m⁻²).
///
/// Terms: PH-07-006
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Volumetric power density, `L⁻¹ M T⁻³` (W m⁻³).
///
/// Terms: PH-07-035
pub type PowerDensity<T = f64> = Quantity<Dim<N1, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Magnetic flux, `L² M T⁻² I⁻¹` (Wb).
///
/// Terms: PH-07-013
pub type MagneticFlux<T = f64> = Quantity<Dim<P2, P1, N2, N1, Z0, Z0, Z0>, T>;

/// Specific heat capacity, `L² T⁻² Θ⁻¹` (J kg⁻¹ K⁻¹).
///
/// Terms: PH-07-035
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Magnetic field strength, `L⁻¹ I` (A m⁻¹).
///
/// Terms: PH-07-016
pub type MagneticFieldStrength<T = f64> = Quantity<Dim<N1, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Power per unit area, `M T⁻³` (W m⁻²).
///
/// Terms: PH-07-036
pub type SurfacePowerDensity<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Power per unit length, `L M T⁻³` (W m⁻¹).
///
/// Terms: PH-07-036
pub type PowerPerLength<T = f64> = Quantity<Dim<P1, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Electric field strength, `L M T⁻³ I⁻¹` (V m⁻¹).
///
/// Terms: PH-07-035
pub type ElectricField<T = f64> = Quantity<Dim<P1, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electrical resistivity, `L³ M T⁻³ I⁻²` (Ω m).
///
/// Terms: PH-07-007
pub type Resistivity<T = f64> = Quantity<Dim<P3, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Number density, `L⁻³` (m⁻³).
///
/// Terms: PH-07-008
pub type NumberDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Temperature coefficient of resistivity, `Θ⁻¹` (K⁻¹).
///
/// Terms: PH-07-007
pub type InverseTemperature<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, N1, Z0, Z0>, T>;

/// Rate of change of temperature, `Θ T⁻¹` (K s⁻¹).
///
/// Terms: PH-07-035
pub type TemperatureRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, P1, Z0, Z0>, T>;

/// Surface charge density, `L⁻² T I` (C m⁻²).
///
/// Terms: PH-07-004
pub type SurfaceChargeDensity<T = f64> = Quantity<Dim<N2, Z0, P1, P1, Z0, Z0, Z0>, T>;

/// Errors from the circuit and field solvers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CircuitError {
    /// The system matrix is singular (floating node, loop of voltage sources, …).
    Singular,
    /// A parameter is outside the domain of the model (named in the message).
    InvalidParameter(&'static str),
    /// The request is outside the validity range of the model (named in the message).
    OutOfRange(&'static str),
    /// A nonlinear state iteration (diode switching) did not settle.
    NoConvergence,
}

impl fmt::Display for CircuitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Singular => write!(f, "singular system matrix"),
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::OutOfRange(what) => write!(f, "outside the model range: {what}"),
            Self::NoConvergence => write!(f, "state iteration did not converge"),
        }
    }
}

impl std::error::Error for CircuitError {}
