//! Expected photoelectron count from a spectral irradiance, quantum efficiency,
//! pixel area and exposure time.
//!
//! `N_e = A · t · ∫ QE(λ) · E_λ(λ) · λ / (h c) dλ`
//!
//! where `E_λ` is the spectral irradiance at the sensor surface, `A` the pixel
//! area, `t` the exposure time, and `hc/λ` the energy of one photon.
//!
//! Terms: PH-20-004, PH-28-004

use echo_core::spectral::Spectrum;
use echo_core::units::{Area, Length, SpectralRadiance, Time};

use super::SensorError;

/// Planck constant in J s (exact in SI since 2019; CODATA 2018 value).
const PLANCK_CONSTANT: f64 = 6.626_070_15e-34;
/// Speed of light in vacuum in m s^-1 (exact in SI).
const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Spectral irradiance per unit wavelength, W m^-2 m^-1.
///
/// Its dimension is the same as [`SpectralRadiance`] (M L^-1 T^-3), because the
/// steradian is dimensionless. The alias only documents the meaning.
///
/// Terms: PH-20-004
pub type SpectralIrradiance = SpectralRadiance;

/// Expected photoelectrons per pixel for a spectral irradiance table.
///
/// `irradiance` is sampled at ascending wavelengths; the integral uses the
/// trapezoidal rule on that grid, and `qe` is evaluated at the same nodes
/// (zero outside its control range). `qe` values should lie in `[0, 1]`.
///
/// Returns the expected number of electrons (dimensionless).
///
/// Terms: PH-20-004, PH-28-004
///
/// # Errors
///
/// Returns [`SensorError::InvalidSpectrum`] if the table has fewer than two
/// points or its wavelengths are not strictly increasing.
pub fn expected_photoelectrons(
    irradiance: &[(Length, SpectralIrradiance)],
    qe: &Spectrum,
    pixel_area: Area,
    exposure: Time,
) -> Result<f64, SensorError> {
    if irradiance.len() < 2 {
        return Err(SensorError::InvalidSpectrum(
            "irradiance table needs at least two points",
        ));
    }
    if irradiance
        .windows(2)
        .any(|w| w[1].0.value() <= w[0].0.value())
    {
        return Err(SensorError::InvalidSpectrum(
            "irradiance wavelengths must be strictly increasing",
        ));
    }

    // Photon-number integrand per metre of wavelength: QE · E_λ · λ / (hc), in s^-1 m^-3.
    let integrand = |lambda_m: f64, e_lambda: f64| {
        let qe_value = qe.eval(Length::new(lambda_m));
        qe_value * e_lambda * lambda_m / (PLANCK_CONSTANT * SPEED_OF_LIGHT)
    };

    let photon_flux_per_area: f64 = irradiance
        .windows(2)
        .map(|w| {
            let (l0, e0) = (w[0].0.value(), w[0].1.value());
            let (l1, e1) = (w[1].0.value(), w[1].1.value());
            0.5 * (integrand(l0, e0) + integrand(l1, e1)) * (l1 - l0)
        })
        .sum();

    Ok(photon_flux_per_area * pixel_area.value() * exposure.value())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_short_table() {
        let qe = Spectrum::new(&[(Length::new(360e-9), 1.0), (Length::new(830e-9), 1.0)]).unwrap();
        let one = [(Length::new(500e-9), SpectralRadiance::new(1.0))];
        assert!(expected_photoelectrons(&one, &qe, Area::new(1e-12), Time::new(0.01)).is_err());
    }
}
