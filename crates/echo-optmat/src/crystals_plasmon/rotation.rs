//! Optical activity (natural rotation): Biot's law and circular birefringence.
//!
//! `theta_deg = [alpha] * l_dm * c_g_per_ml` (Biot 1815; Hecht, *Optics*, 5th
//! ed.; card PH-08-035) and equivalently
//! `theta = (pi / lambda) (n_L - n_R) d` from circular birefringence
//! (Born & Wolf, *Principles of Optics*).
//!
//! Terms: PH-08-035

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;

use super::{CrystalsError, invalid, non_negative, positive};

/// Rotates a Jones vector by `theta` radians (counter-clockwise when looking into
/// the beam), `[[cos, -sin], [sin, cos]]`.
///
/// Terms: PH-08-035
pub fn apply_rotation(field: [Complex64; 2], theta: f64) -> Result<[Complex64; 2], CrystalsError> {
    if !(theta.is_finite() && field.iter().all(|z| z.re.is_finite() && z.im.is_finite())) {
        return Err(invalid("rotation and field must be finite"));
    }
    let (s, c) = theta.sin_cos();
    Ok([
        Complex64::real(c) * field[0] - Complex64::real(s) * field[1],
        Complex64::real(s) * field[0] + Complex64::real(c) * field[1],
    ])
}

/// Angle of optical rotation in degrees from Biot's law:
/// `theta_deg = [alpha] * (length in dm) * (concentration in g/mL)`.
///
/// `specific_rotation` is in deg dm^-1 (g mL^-1)^-1 (sucrose +66.5 at 20 °C, 589 nm;
/// card PH-08-035, source unverified), `concentration_g_per_ml` in g/mL and
/// `path_length` in metres (`l_dm = 10 l_m`).
///
/// Terms: PH-08-035
pub fn biot_rotation_degrees(
    specific_rotation: f64,
    concentration_g_per_ml: f64,
    path_length: Length,
) -> Result<f64, CrystalsError> {
    if !specific_rotation.is_finite() {
        return Err(invalid("specific rotation must be finite"));
    }
    let c = non_negative(concentration_g_per_ml, "concentration")?;
    let l = non_negative(path_length.value(), "path length")?;
    Ok(specific_rotation * (10.0 * l) * c)
}

/// Specific rotation at a wavelength over that at the sodium D line, one-term Drude equation
/// `1 / (lambda^2 - lambda_0^2)` with `lambda_0^2 = 0.0213 um^2` for sucrose (Lowry and Richards
/// 1924, J. Chem. Soc. 125, 2511; value unverified). Blue light turns about twice as far as red,
/// which colours the light behind an analyser.
///
/// Terms: PH-08-035
pub fn sucrose_rotatory_dispersion(wavelength: Length) -> Result<f64, CrystalsError> {
    const POLE_UM2: f64 = 0.0213;
    let um = positive(wavelength.value(), "wavelength")? * 1.0e6;
    let gap = um * um - POLE_UM2;
    if gap <= 0.0 {
        return Err(invalid("wavelength is beyond the Drude pole"));
    }
    Ok((0.5893 * 0.5893 - POLE_UM2) / gap)
}

/// Optical rotation `theta = (pi / lambda) (n_L - n_R) d` (radians) from the
/// circular birefringence between left and right circular polarizations.
///
/// Terms: PH-08-035
pub fn circular_birefringence_rotation(
    n_left: f64,
    n_right: f64,
    length: Length,
    wavelength: Length,
) -> Result<f64, CrystalsError> {
    let nl = positive(n_left, "left index")?;
    let nr = positive(n_right, "right index")?;
    let d = non_negative(length.value(), "length")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(PI / lambda * (nl - nr) * d)
}

/// Specific rotation in rad m^2 kg^-1 (conversion helper) from the observed angle:
/// `[alpha] = theta / (c_si * l)` with `theta` in radians, c in kg/m^3 (1 g/mL =
/// 1000 kg/m^3) and l in m.
///
/// Terms: PH-08-035
pub fn specific_rotation_si(
    theta_rad: f64,
    concentration_kg_per_m3: f64,
    length: Length,
) -> Result<f64, CrystalsError> {
    if !theta_rad.is_finite() {
        return Err(invalid("theta must be finite"));
    }
    let c = positive(concentration_kg_per_m3, "concentration")?;
    let l = positive(length.value(), "length")?;
    Ok(theta_rad / (c * l))
}
