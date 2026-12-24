//! Atmospheric scattering: molecular Rayleigh and aerosol extinction, air mass and
//! single-scattering sky radiance.
//!
//! - Molecular optical depth uses the existing [`crate::air`] refractive index, the
//!   [`crate::molecular::rayleigh`] cross section, the King factor and the vertical column of
//!   [`crate::molecular::column`] at sea level, 45° N, 360 ppm CO2 (Bodhaine et al. 1999,
//!   Table 3: `tau_R(550 nm) = 0.097069`).
//! - Aerosol optical depth follows the Ångström power law `tau_a(lambda) = tau_a(550)
//!   (lambda / 550 nm)^(-alpha)` with `alpha = 1.3` (a representative continental value; not
//!   checked against a primary table).
//! - Air mass uses Kasten & Young, *Applied Optics* 28 (1989) 4735:
//!   `m = 1 / (cos z + 0.50572 (96.07995 - z)^(-1.6364))` with `z` in degrees.
//! - The single-scattering plane-parallel factor integrates the scattering source over height
//!   with equal molecular and aerosol scale heights.
//!
//! Terms: PH-08-023, PH-08-025

use std::f64::consts::PI;

use echo_core::units::{Length, Pressure, Temperature};

use crate::air;
use crate::molecular::column::rayleigh_optical_depth;
use crate::molecular::depolarization::{CO2_STANDARD_FRACTION, king_factor_air};
use crate::molecular::number_density;
use crate::molecular::phase::phase_matrix;
use crate::molecular::rayleigh::cross_section;

use super::phase::henyey_greenstein;
use super::{ScatteringError, check_positive, invalid, out_of_range};

/// Standard sea-level pressure used for the atmosphere lab, Pa (U.S. Standard Atmosphere
/// 1976 sea-level value).
///
/// Terms: PH-08-023
pub const STANDARD_PRESSURE_PA: f64 = 101_325.0;

/// Standard sea-level temperature used for the atmosphere lab, K (U.S. Standard Atmosphere
/// 1976 sea-level value).
///
/// Terms: PH-08-023
pub const STANDARD_TEMPERATURE_K: f64 = 288.15;

/// Reference wavelength of the aerosol optical depth parameter, m (550 nm).
///
/// Terms: PH-08-023
pub const AEROSOL_REFERENCE_WAVELENGTH: f64 = 550e-9;

/// Ångström exponent of the representative continental aerosol (dimensionless; typical value
/// around 1.3, not checked against a primary table).
///
/// Terms: PH-08-023
pub const AEROSOL_ANGSTROM_EXPONENT: f64 = 1.3;

/// Henyey–Greenstein asymmetry of the representative aerosol (typical value around 0.65, not
/// checked against a primary table).
///
/// Terms: PH-08-023
pub const AEROSOL_ASYMMETRY_G: f64 = 0.65;

/// Sea-level latitude of the reference column, rad (45° N, as in Bodhaine et al. 1999 Table 3).
const REFERENCE_LATITUDE_RAD: f64 = PI / 4.0;

/// Vertical molecular Rayleigh optical depth of the standard sea-level atmosphere.
///
/// Uses the Ciddor refractive index (`air::refractive_index` at 288.15 K, 101 325 Pa, dry air,
/// 360 ppm CO2), the King factor of air and the column number density at sea level, 45° N.
///
/// Terms: PH-08-023, PH-08-025
pub fn molecular_optical_depth(wavelength: Length) -> Result<f64, ScatteringError> {
    let lambda = check_positive(wavelength.value(), "wavelength")?;
    let lambda = Length::new(lambda);
    let t = Temperature::new(STANDARD_TEMPERATURE_K);
    let p = Pressure::new(STANDARD_PRESSURE_PA);
    let n = air::refractive_index(lambda, t, p, 0.0, CO2_STANDARD_FRACTION * 1e6);
    let density = number_density(p, t);
    let king = king_factor_air(lambda, CO2_STANDARD_FRACTION);
    let sigma = cross_section(lambda, n, density, king);
    let tau = rayleigh_optical_depth(
        sigma,
        p,
        Length::new(0.0),
        REFERENCE_LATITUDE_RAD,
        CO2_STANDARD_FRACTION,
    );
    if tau.is_finite() && tau >= 0.0 {
        Ok(tau)
    } else {
        Err(invalid(format!("non-finite Rayleigh optical depth {tau}")))
    }
}

/// Aerosol optical depth at `wavelength` from its 550 nm value by the Ångström law.
///
/// Terms: PH-08-023, PH-08-025
pub fn aerosol_optical_depth(wavelength: Length, aod_550: f64) -> Result<f64, ScatteringError> {
    let lambda = check_positive(wavelength.value(), "wavelength")?;
    if !(aod_550.is_finite() && aod_550 >= 0.0) {
        return Err(invalid(format!(
            "aerosol optical depth must be finite and >= 0, got {aod_550}"
        )));
    }
    Ok(aod_550 * (lambda / AEROSOL_REFERENCE_WAVELENGTH).powf(-AEROSOL_ANGSTROM_EXPONENT))
}

/// Total vertical optical depth of molecules and aerosol at `wavelength`.
///
/// Terms: PH-08-023, PH-08-025
pub fn air_optical_depth(wavelength: Length, aod_550: f64) -> Result<f64, ScatteringError> {
    Ok(molecular_optical_depth(wavelength)? + aerosol_optical_depth(wavelength, aod_550)?)
}

/// Normalized Rayleigh phase function of unpolarized air (sr^-1), `integral p dOmega = 1`.
///
/// Uses King factor of standard air at 550 nm and the existing molecular Mueller phase matrix:
/// `p(mu) = P11(mu) / (4 pi)`.
///
/// Terms: PH-08-023
pub fn normalized_rayleigh_phase(mu: f64) -> Result<f64, ScatteringError> {
    if !(mu.is_finite() && (-1.0..=1.0).contains(&mu)) {
        return Err(invalid(format!(
            "cosine of scattering angle must be in [-1, 1], got {mu}"
        )));
    }
    let king = king_factor_air(
        Length::new(AEROSOL_REFERENCE_WAVELENGTH),
        CO2_STANDARD_FRACTION,
    );
    Ok(phase_matrix(mu, king)[0][0] / (4.0 * PI))
}

/// Normalized Henyey–Greenstein phase function of the representative aerosol (sr^-1).
///
/// Terms: PH-08-023
pub fn aerosol_phase(mu: f64) -> Result<f64, ScatteringError> {
    henyey_greenstein(mu, AEROSOL_ASYMMETRY_G)
}

/// Kasten & Young (1989) relative optical air mass at solar zenith angle `zenith_rad`.
///
/// The formula is used with the zenith angle in degrees:
/// `m = 1 / (cos z + 0.50572 (96.07995 - z)^(-1.6364))`.
/// Valid from the zenith to the horizon; rejected above 90°.
///
/// Terms: PH-08-025
pub fn kasten_young_air_mass(zenith_rad: f64) -> Result<f64, ScatteringError> {
    if !(zenith_rad.is_finite() && (0.0..=std::f64::consts::FRAC_PI_2).contains(&zenith_rad)) {
        return Err(out_of_range(format!(
            "solar zenith angle must be in [0, pi/2], got {zenith_rad}"
        )));
    }
    let z_deg = zenith_rad.to_degrees();
    let denom = zenith_rad.cos() + 0.50572 * (96.07995 - z_deg).powf(-1.6364);
    if !(denom.is_finite() && denom > 0.0) {
        return Err(out_of_range("air mass formula is singular"));
    }
    Ok(1.0 / denom)
}

/// Direct-beam transmittance through the atmosphere: `exp(-m (tau_R + tau_a))`.
///
/// `air_mass` is the relative optical air mass (dimensionless).
///
/// Terms: PH-08-023, PH-08-025
pub fn direct_transmittance(
    wavelength: Length,
    air_mass: f64,
    aod_550: f64,
) -> Result<f64, ScatteringError> {
    if !(air_mass.is_finite() && air_mass > 0.0) {
        return Err(invalid(format!(
            "air mass must be finite and positive, got {air_mass}"
        )));
    }
    let tau = air_optical_depth(wavelength, aod_550)? * air_mass;
    Ok((-tau).exp())
}

/// Dimensionless single-scattering sky radiance factor at one wavelength.
///
/// `mu_s` and `mu_v` are the cosines of the solar and view zenith angles; `tau_total` is the
/// total vertical extinction optical depth; `scattering_phase_weight` is
/// `tau_R p_R(cos Theta) + tau_a p_a(cos Theta)` with normalized phase functions `p`
/// (`integral p dOmega = 1`). The returned factor multiplies the incident disk radiance.
///
/// With equal scale heights the integral over height is
/// `(weight / tau_total) * integral_0^tau exp(-t/mu_s) exp(-(tau-t)/mu_v) dt / mu_v`.
/// The phase functions are normalized to integrate to one over solid angle, so no extra
/// `1/(4 pi)` factor appears.
///
/// Terms: PH-08-023, PH-08-025
pub fn plane_parallel_single_scatter(
    mu_s: f64,
    mu_v: f64,
    tau_total: f64,
    scattering_phase_weight: f64,
) -> Result<f64, ScatteringError> {
    if !(mu_s.is_finite() && mu_s > 0.0) {
        return Err(invalid(format!("mu_s must be positive, got {mu_s}")));
    }
    if !(mu_v.is_finite() && mu_v > 0.0) {
        return Err(invalid(format!("mu_v must be positive, got {mu_v}")));
    }
    if !(tau_total.is_finite() && tau_total >= 0.0) {
        return Err(invalid(format!(
            "tau_total must be finite and >= 0, got {tau_total}"
        )));
    }
    if !(scattering_phase_weight.is_finite() && scattering_phase_weight >= 0.0) {
        return Err(invalid(format!(
            "scattering_phase_weight must be finite and >= 0, got {scattering_phase_weight}"
        )));
    }
    if tau_total == 0.0 {
        return Ok(0.0);
    }
    let integral = if (mu_s - mu_v).abs() <= 1e-9 * mu_s.max(mu_v) {
        let mu = 0.5 * (mu_s + mu_v);
        (tau_total / mu) * (-tau_total / mu).exp()
    } else {
        ((-tau_total / mu_s).exp() - (-tau_total / mu_v).exp()) * mu_s / (mu_s - mu_v)
    };
    Ok(scattering_phase_weight / tau_total * integral)
}
