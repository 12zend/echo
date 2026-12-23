//! Typed SI quantities for electrochemistry.
//!
//! Aliases that already exist in `echo_core::units` (length, time, temperature,
//! energy, pressure, electric current, electric charge, amount of substance,
//! area, dimensionless) are re-exported from there. The others are defined here
//! with their SI dimension exponents (L, M, T, I, Θ, N, J).
//!
//! Terms: PH-24-001

use echo_core::units::Dim;
use echo_core::units::Quantity;
pub use echo_core::units::{
    AmountOfSubstance, Area, Dimensionless, ElectricCharge, ElectricCurrent, Energy, Length,
    Pressure, Temperature, Time,
};
use typenum::consts::{N1, N2, N3, N4, P1, P2, P4, Z0};

/// Electric potential, V = kg m² s⁻³ A⁻¹.
///
/// Terms: PH-24-001
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electrical resistance, Ω = kg m² s⁻³ A⁻².
///
/// Terms: PH-24-001
pub type Resistance<T = f64> = Quantity<Dim<P2, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Area-specific resistance, Ω m².
///
/// Terms: PH-24-002
pub type ResistanceArea<T = f64> = Quantity<Dim<P4, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Electrode reaction current density, A m⁻².
///
/// Terms: PH-24-002
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Molar concentration (or activity-like amount density), mol m⁻³.
///
/// Terms: PH-24-003
pub type Concentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Molar flux, mol m⁻² s⁻¹ (positive when leaving the particle).
///
/// Terms: PH-24-001
pub type MolarFlux<T = f64> = Quantity<Dim<N2, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Diffusion coefficient, m² s⁻¹.
///
/// Terms: PH-24-003
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface charge density, C m⁻².
///
/// Terms: PH-24-010
pub type SurfaceChargeDensity<T = f64> = Quantity<Dim<N2, Z0, P1, P1, Z0, Z0, Z0>, T>;

/// Molar energy (for example a molar Gibbs energy of reaction), J mol⁻¹.
///
/// Terms: PH-24-008
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Faraday constant, C mol⁻¹.
///
/// Terms: PH-24-001
pub type FaradayConstant<T = f64> = Quantity<Dim<Z0, Z0, P1, P1, Z0, N1, Z0>, T>;

/// Molar gas constant, J mol⁻¹ K⁻¹.
///
/// Terms: PH-24-002
pub type GasConstant<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, N1, Z0>, T>;

/// Capacitance, F = A² s⁴ kg⁻¹ m⁻².
///
/// Terms: PH-24-010
pub type Capacitance<T = f64> = Quantity<Dim<N2, N1, P4, P2, Z0, Z0, Z0>, T>;

/// Areal capacitance (double-layer capacitance per area), F m⁻².
///
/// Terms: PH-24-010
pub type CapacitancePerArea<T = f64> = Quantity<Dim<N4, N1, P4, P2, Z0, Z0, Z0>, T>;

/// Power per area, W m⁻² = kg s⁻³.
///
/// Terms: PH-24-009
pub type PowerDensity<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Heat capacity, J K⁻¹ = kg m² s⁻² K⁻¹.
///
/// Terms: PH-24-001
pub type HeatCapacity<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Molar flow rate, mol s⁻¹.
///
/// Terms: PH-24-009
pub type MolarFlowRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Power, W (re-exported from `echo_core::units`).
///
/// Terms: PH-24-001
pub use echo_core::units::Power;
