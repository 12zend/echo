//! Lava flow cooling and incandescence (T-0282).
//!
//! Scope of this first version (card PH-13-011, tier T1 with a 1-D crust):
//!
//! 1. [`viscosity`]: temperature-dependent viscosity of a melt, Vogel–Fulcher–Tammann form.
//! 2. [`film`]: steady thin-film flow on a slope, Jeffreys (Newtonian) and Bingham (yield stress).
//! 3. [`crust`]: a 1-D conduction problem with latent heat (enthalpy method) for the solidifying
//!    crust under a fixed surface temperature. Used for the Neumann `√t` law and the erfc check.
//! 4. [`radiation`]: Planck emission, Stefan–Boltzmann exitance, Wien's law, the visible fraction,
//!    the CIE 1931 chromaticity and the sRGB colour of a hot surface, and the radiative-only cooling.
//!
//! Not implemented yet (see the task report): the time-dependent 2-D free-surface film solver,
//! the crack geometry that sets the open fraction, and the material data in `params/`.
//! Material values used by the tests are written in the tests; none are defaults.
//!
//! Terms: PH-13-011

pub mod crust;
pub mod film;
pub mod radiation;
pub mod viscosity;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Dynamic viscosity (Pa s = kg m⁻¹ s⁻¹).
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Thermal conductivity (W m⁻¹ K⁻¹ = kg m s⁻³ K⁻¹).
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Specific heat capacity (J kg⁻¹ K⁻¹ = m² s⁻² K⁻¹).
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Specific energy, such as latent heat (J kg⁻¹ = m² s⁻²).
pub type SpecificEnergy<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Areal heat capacity (J m⁻² K⁻¹ = kg s⁻² K⁻¹).
pub type ArealHeatCapacity<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Volume flux per unit width (m² s⁻¹).
pub type AreaFlux<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Energy per unit area (J m⁻² = kg s⁻²).
pub type AreaEnergy<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Error of the volcanic models: a parameter is outside the model's range of validity.
///
/// Terms: PH-13-011
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VolcanicError(pub String);

impl std::fmt::Display for VolcanicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "volcanic model error: {}", self.0)
    }
}

impl std::error::Error for VolcanicError {}
