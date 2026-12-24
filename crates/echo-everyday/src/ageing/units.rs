//! Typed SI quantities for ageing.
//!
//! Aliases that already exist in `echo_core::units` are re-exported. The others are
//! defined here with their SI dimension exponents (L, M, T, I, Θ, N, J).
//!
//! Terms: PH-27-017

pub use echo_core::units::{
    Density, Dimensionless, Energy, Frequency, InverseLength, Length, Mass, Temperature, Time,
    Velocity,
};
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Electrode current density, A m⁻².
///
/// Terms: PH-11-028
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Molar mass, kg mol⁻¹.
///
/// Terms: PH-11-028
pub type MolarMass<T = f64> = Quantity<Dim<Z0, P1, Z0, Z0, Z0, N1, Z0>, T>;

/// Areal mass (mass per unit area), kg m⁻².
///
/// Terms: PH-11-028
pub type ArealMass<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Faraday constant, C mol⁻¹.
///
/// Terms: PH-11-028
pub type FaradayConstant<T = f64> = Quantity<Dim<Z0, Z0, P1, P1, Z0, N1, Z0>, T>;

/// Electric potential, V = kg m² s⁻³ A⁻¹.
///
/// Terms: PH-11-051
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Diffusion coefficient, and the parabolic oxide growth constant k_p, m² s⁻¹.
///
/// Terms: PH-11-012
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Molar concentration, mol m⁻³.
///
/// Terms: PH-27-017
pub type Concentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Molar absorptivity (decadic), m² mol⁻¹.
///
/// Terms: PH-27-018
pub type MolarAbsorptivity<T = f64> = Quantity<Dim<P2, Z0, Z0, Z0, Z0, N1, Z0>, T>;

/// Spectral irradiance (energy, per wavelength), W m⁻³ = kg m⁻¹ s⁻³.
///
/// Terms: PH-27-018
pub type SpectralIrradiance<T = f64> = Quantity<Dim<N1, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Spectral photon irradiance (amount of photons, per wavelength), mol m⁻³ s⁻¹.
///
/// Terms: PH-27-018
pub type SpectralPhotonIrradiance<T = f64> = Quantity<Dim<N3, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Exposure dose (irradiant energy per area), J m⁻² = kg s⁻².
///
/// Terms: PH-27-018
pub type Dose<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;
