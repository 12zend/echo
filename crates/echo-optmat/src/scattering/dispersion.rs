//! Phase, group velocity and two-beam optical phase of a dispersive medium.
//!
//! `v_p = c / n`, `n_g = n - lambda dn/dlambda`, `v_g = c / n_g` (Sellmeier 1871; the
//! wavelength is the vacuum wavelength, as in [`crate::dispersion`]).
//!
//! Terms: PH-08-030, PH-08-039, PH-08-040

use echo_core::units::{Length, Velocity};

use crate::dispersion::Glass;

use super::{ScatteringError, check_positive, invalid};

/// Phase velocity `v_p = c / n` (m s^-1).
///
/// Terms: PH-08-040
pub fn phase_velocity(index: f64, c: Velocity) -> Result<Velocity, ScatteringError> {
    let n = check_positive(index, "refractive index")?;
    let speed = check_positive(c.value(), "speed of light")?;
    Ok(Velocity::new(speed / n))
}

/// Optical path length `n d` (m).
///
/// Terms: PH-08-030, PH-08-040
pub fn optical_path_length(index: f64, distance: Length) -> Result<Length, ScatteringError> {
    let n = check_positive(index, "refractive index")?;
    let d = distance.value();
    if !(d.is_finite() && d >= 0.0) {
        return Err(invalid(format!(
            "distance must be finite and >= 0, got {d}"
        )));
    }
    Ok(Length::new(n * d))
}

/// Phase delay `2 pi OPL / lambda` (rad) of an optical path relative to vacuum.
///
/// Terms: PH-08-030
pub fn phase_difference(optical_path: Length, wavelength: Length) -> Result<f64, ScatteringError> {
    let opl = optical_path.value();
    if !(opl.is_finite() && opl >= 0.0) {
        return Err(invalid(format!(
            "optical path must be finite and >= 0, got {opl}"
        )));
    }
    let lambda = check_positive(wavelength.value(), "wavelength")?;
    Ok(2.0 * std::f64::consts::PI * opl / lambda)
}

/// Intensity of two coherent beams: `I = I1 + I2 + 2 sqrt(I1 I2) cos(delta_phi)`.
///
/// Terms: PH-08-030
pub fn two_beam_intensity(i1: f64, i2: f64, phase: f64) -> Result<f64, ScatteringError> {
    let a = i1;
    let b = i2;
    if !(a.is_finite() && a >= 0.0 && b.is_finite() && b >= 0.0) {
        return Err(invalid("beam intensities must be finite and >= 0"));
    }
    if !phase.is_finite() {
        return Err(invalid("phase must be finite"));
    }
    Ok(a + b + 2.0 * (a * b).sqrt() * phase.cos())
}

/// Group index `n_g = n - lambda dn/dlambda` from the public refractive index of a glass.
///
/// The derivative is a central difference with step `1e-5 lambda`.
///
/// Terms: PH-08-039
pub fn group_index(glass: &Glass, wavelength: Length) -> Result<f64, ScatteringError> {
    let lambda = check_positive(wavelength.value(), "wavelength")?;
    let step = 1e-5 * lambda;
    if step >= lambda {
        return Err(invalid("derivative step is not smaller than wavelength"));
    }
    let n = glass
        .refractive_index(Length::new(lambda))
        .map_err(|e| ScatteringError::Dispersion(e.to_string()))?;
    let n_plus = glass
        .refractive_index(Length::new(lambda + step))
        .map_err(|e| ScatteringError::Dispersion(e.to_string()))?;
    let n_minus = glass
        .refractive_index(Length::new(lambda - step))
        .map_err(|e| ScatteringError::Dispersion(e.to_string()))?;
    let dn_dlambda = (n_plus - n_minus) / (2.0 * step);
    Ok(n - lambda * dn_dlambda)
}

/// Group velocity `v_g = c / n_g` (m s^-1) of a glass at vacuum wavelength `wavelength`.
///
/// Terms: PH-08-039
pub fn group_velocity(
    glass: &Glass,
    wavelength: Length,
    c: Velocity,
) -> Result<Velocity, ScatteringError> {
    let ng = group_index(glass, wavelength)?;
    let speed = check_positive(c.value(), "speed of light")?;
    if !(ng.is_finite() && ng > 0.0) {
        return Err(invalid(format!("group index must be positive, got {ng}")));
    }
    Ok(Velocity::new(speed / ng))
}
