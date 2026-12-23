//! Plane-parallel shortwave and longwave radiative transfer and radiative balance.
//!
//! The module contains the radiation components needed by the atmospheric energy
//! budget (PH-09-034 greenhouse effect, PH-09-035 radiation budget) and nocturnal
//! surface cooling (PH-06-056):
//!
//! - [`expint`]: exponential integrals `E_n` and the exact isothermal slab emissivity.
//! - [`shortwave`]: Eddington two-stream transfer with scattering, direct beam and
//!   delta-Eddington scaling for strong forward scattering.
//! - [`longwave`]: absorption and emission only, integrated over angle exactly with
//!   the exponential integrals for piecewise-isothermal layers.
//! - [`column`]: a layered grey / windowed-grey / k-distribution column whose
//!   absorption coefficients are supplied by the caller (no real-gas tables).
//! - [`equilibrium`]: radiative equilibrium, convective adjustment and
//!   radiative-convective equilibrium, energy budgets and time evolution.
//! - [`nocturnal`]: ground cooling by conduction and downward atmospheric radiation.
//!
//! All public APIs take and return quantities from [`echo_core::units`]. The
//! equations are written in SI units internally (`f64`).
//!
//! Terms: PH-09-034, PH-09-035, PH-06-056

pub mod column;
pub mod equilibrium;
pub mod expint;
mod linalg;
pub mod longwave;
pub mod nocturnal;
pub mod shortwave;

use std::fmt;

use echo_core::units::{Dim, Quantity};
pub use echo_core::units::{Dimensionless, Length, Temperature, Time};
use typenum::consts::{N1, N2, N3, N4, P1, P2, Z0};

pub use column::{LongwaveBand, RadiativeColumn, ShortwaveLayer};
pub use equilibrium::{
    EquilibriumSolution, EvolutionResult, RadiativeHeating, SolarForcing, ThermalState,
    effective_emission_height, evolve_radiative_equilibrium, radiative_convective_equilibrium,
    radiative_equilibrium, radiative_heating,
};
pub use expint::{exponential_integral, isothermal_emissivity, isothermal_transmittance};
pub use longwave::{LongwaveFluxes, longwave_exact};
pub use nocturnal::{
    CoolingResult, brunt_cooling_drop, conduction_surface_cooling, linearized_cooling_drop,
    nocturnal_radiative_cooling,
};
pub use shortwave::{ShortwaveResult, TwoStreamScheme, shortwave_two_stream};

/// Upward or downward radiative flux density in `W m^-2`.
///
/// Positive is upward for [`LongwaveFluxes::upward`] and downward for
/// [`LongwaveFluxes::downward`]; see each function for the sign convention.
///
/// Terms: PH-09-035
pub type Flux = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, f64>;

/// Stefan-Boltzmann constant in `W m^-2 K^-4`.
///
/// The caller passes the value (for example `5.670374419184e-8` from
/// `const.sigma_SB`, CODATA 2022 derived value; source not opened here,
/// unverified).
///
/// Terms: PH-09-034, PH-06-056
pub type StefanBoltzmann = Quantity<Dim<Z0, P1, N3, Z0, N4, Z0, Z0>, f64>;

/// Thermal conductivity in `W m^-1 K^-1`.
///
/// Terms: PH-06-056
pub type ThermalConductivity = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, f64>;

/// Thermal diffusivity in `m^2 s^-1`.
///
/// Terms: PH-06-056
pub type ThermalDiffusivity = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, f64>;

/// Areal heat capacity in `J m^-2 K^-1`.
///
/// Terms: PH-09-034
pub type ArealHeatCapacity = Quantity<Dim<Z0, P1, N2, Z0, N1, Z0, Z0>, f64>;

/// Optical depth (dimensionless).
///
/// Terms: PH-09-035
pub type OpticalDepth = Dimensionless;

/// Temperature lapse rate `-dT/dz` in `K m^-1`.
///
/// Terms: PH-09-038
pub type LapseRate = <Temperature as core::ops::Div<Length>>::Output;

/// Errors from radiative transfer and balance calculations.
///
/// Terms: PH-09-034, PH-09-035, PH-06-056
#[derive(Debug, Clone, PartialEq)]
pub enum RadiativeError {
    /// An argument is outside the domain of the equations or non-finite.
    InvalidInput(String),
    /// A linear system in the discrete transfer or equilibrium solve is singular.
    SingularMatrix(String),
    /// An iterative solve did not converge.
    NoConvergence(String),
}

impl fmt::Display for RadiativeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid radiative input: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular radiative system: {msg}"),
            Self::NoConvergence(msg) => write!(f, "radiative iteration did not converge: {msg}"),
        }
    }
}

impl std::error::Error for RadiativeError {}

pub(crate) fn ensure_finite(name: &str, value: f64) -> Result<(), RadiativeError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(RadiativeError::InvalidInput(format!(
            "{name} must be finite, got {value}"
        )))
    }
}

pub(crate) fn ensure_nonnegative(name: &str, value: f64) -> Result<(), RadiativeError> {
    ensure_finite(name, value)?;
    if value < 0.0 {
        return Err(RadiativeError::InvalidInput(format!(
            "{name} must be non-negative, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn ensure_positive(name: &str, value: f64) -> Result<(), RadiativeError> {
    ensure_finite(name, value)?;
    if value <= 0.0 {
        return Err(RadiativeError::InvalidInput(format!(
            "{name} must be positive, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn ensure_unit_interval(name: &str, value: f64) -> Result<(), RadiativeError> {
    ensure_finite(name, value)?;
    if !(0.0..=1.0).contains(&value) {
        return Err(RadiativeError::InvalidInput(format!(
            "{name} must lie in [0, 1], got {value}"
        )));
    }
    Ok(())
}

/// Global-mean solar flux absorbed by a planet with Bond albedo `albedo`.
///
/// `F = S (1 - A) / 4`, with `S` the solar constant at the planet's orbit
/// (standard global-mean energy balance; textbook result, original text not opened,
/// unverified).
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for a negative or non-finite solar
/// constant or an albedo outside `[0, 1]`.
///
/// Terms: PH-09-035
pub fn absorbed_planetary_flux(
    solar_constant: Flux,
    albedo: Dimensionless,
) -> Result<Flux, RadiativeError> {
    let s = solar_constant.value();
    let a = albedo.value();
    ensure_nonnegative("solar_constant", s)?;
    ensure_unit_interval("albedo", a)?;
    Ok(Flux::new(s * (1.0 - a) / 4.0))
}

/// Effective radiating temperature from an absorbed flux `F`.
///
/// `sigma T_e^4 = F`, so `T_e = (F / sigma)^(1/4)` (Stefan-Boltzmann law,
/// PH-09-035, textbook result; original text not opened, unverified).
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for a negative/non-finite flux or a
/// non-positive/non-finite Stefan-Boltzmann constant.
///
/// Terms: PH-09-035
pub fn effective_temperature(
    absorbed_flux: Flux,
    sigma: StefanBoltzmann,
) -> Result<Temperature, RadiativeError> {
    let f = absorbed_flux.value();
    let s = sigma.value();
    ensure_nonnegative("absorbed_flux", f)?;
    ensure_positive("sigma", s)?;
    Ok(Temperature::new((f / s).powf(0.25)))
}

/// Planetary effective temperature from the solar constant and Bond albedo.
///
/// Combines [`absorbed_planetary_flux`] and [`effective_temperature`]:
/// `sigma T_e^4 = S (1 - A) / 4`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for invalid `solar_constant`,
/// `albedo` or `sigma`.
///
/// Terms: PH-09-035
pub fn planetary_effective_temperature(
    solar_constant: Flux,
    albedo: Dimensionless,
    sigma: StefanBoltzmann,
) -> Result<Temperature, RadiativeError> {
    let flux = absorbed_planetary_flux(solar_constant, albedo)?;
    effective_temperature(flux, sigma)
}

/// Eddington grey-atmosphere temperature at longwave optical depth `tau`.
///
/// The Eddington (two-stream) grey radiative-equilibrium solution for a
/// plane-parallel atmosphere with constant opacity and no incoming longwave
/// radiation at the top is
///
/// `T(tau)^4 = (3/4) T_e^4 (tau + 2/3)`,
///
/// with `T_e` the effective temperature (`sigma T_e^4 = F`). `tau` is measured
/// downward from the top of the atmosphere. This is the Eddington (1916) grey
/// solution; the original paper was not opened here (unverified), the
/// relation follows directly from the moment equations in the module docs.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for negative `optical_depth` or
/// non-finite inputs.
///
/// Terms: PH-09-034
pub fn eddington_temperature_profile(
    optical_depth: OpticalDepth,
    effective_temperature: Temperature,
) -> Result<Temperature, RadiativeError> {
    let tau = optical_depth.value();
    let te = effective_temperature.value();
    ensure_nonnegative("optical_depth", tau)?;
    ensure_nonnegative("effective_temperature", te)?;
    let t4 = 0.75 * te.powi(4) * (tau + 2.0 / 3.0);
    Ok(Temperature::new(t4.powf(0.25)))
}

/// Eddington grey-atmosphere black surface temperature at surface optical depth.
///
/// With a black surface at `tau = tau_s`, the Eddington solution gives
///
/// `T_s^4 = (3/4) T_e^4 (tau_s + 4/3)`
///
/// (Eddington 1916; original text not opened, unverified). The temperature
/// jump between the surface and the adjacent atmospheric level (`tau_s`) is
/// `sigma (T_s^4 - T_a(tau_s)^4) = F / 2`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for negative `surface_optical_depth`
/// or non-finite inputs.
///
/// Terms: PH-09-034
pub fn eddington_surface_temperature(
    surface_optical_depth: OpticalDepth,
    effective_temperature: Temperature,
) -> Result<Temperature, RadiativeError> {
    let tau = surface_optical_depth.value();
    let te = effective_temperature.value();
    ensure_nonnegative("surface_optical_depth", tau)?;
    ensure_nonnegative("effective_temperature", te)?;
    let t4 = 0.75 * te.powi(4) * (tau + 4.0 / 3.0);
    Ok(Temperature::new(t4.powf(0.25)))
}

/// Logarithmic radiative forcing `Delta F = alpha ln(C / C_0)`.
///
/// `concentration_ratio` is `C / C0` (dimensionless, must be positive) and
/// `alpha` the forcing coefficient in `W m^-2` supplied by the caller. The
/// card PH-09-034 quotes `alpha = 5.35 W m^-2` from Myhre et al. (1998,
/// Geophys. Res. Lett. 25, 2715); that source was not opened here
/// (unverified), and the formula is an approximation near the reference
/// concentration.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for a non-positive/non-finite
/// ratio or coefficient.
///
/// Terms: PH-09-034
pub fn logarithmic_radiative_forcing(
    concentration_ratio: Dimensionless,
    alpha: Flux,
) -> Result<Flux, RadiativeError> {
    let ratio = concentration_ratio.value();
    let alpha_v = alpha.value();
    ensure_positive("concentration_ratio", ratio)?;
    ensure_positive("alpha", alpha_v)?;
    Ok(Flux::new(alpha_v * ratio.ln()))
}

/// Surface temperature of a single isothermal grey layer of emissivity `eps`.
///
/// Radiative equilibrium of one isothermal layer (emissivity/absorptivity `eps`
/// in the longwave, transparent to the absorbed shortwave flux `F`) gives
/// `T_s = T_e [2 / (2 - eps)]^(1/4)` (card PH-09-034 verification formula;
/// derived in the module tests from the layer energy balance, unverified
/// against an external text).
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] when `eps` is outside `[0, 1]` or
/// the temperature is non-finite.
///
/// Terms: PH-09-034
pub fn single_layer_surface_temperature(
    emissivity: Dimensionless,
    effective_temperature: Temperature,
) -> Result<Temperature, RadiativeError> {
    let eps = emissivity.value();
    let te = effective_temperature.value();
    ensure_unit_interval("emissivity", eps)?;
    ensure_nonnegative("effective_temperature", te)?;
    let factor = (2.0 / (2.0 - eps)).powf(0.25);
    Ok(Temperature::new(te * factor))
}
