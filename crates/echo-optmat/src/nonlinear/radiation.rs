//! Radiation pressure: momentum flux `(1 + R) I / c` of light and broadband
//! electromagnetic radiation.
//!
//! Card PH-08-073 (light pressure) and PH-08-074 (radiation pressure over a spectrum).
//!
//! Terms: PH-08-073, PH-08-074

use echo_core::units::{Length, Pressure, Velocity};

use super::{NonlinearError, non_negative, positive};

/// Radiation pressure `p = (1 + R) I / c` (Pa) on a surface normal to a beam of
/// irradiance `irradiance` (W/m^2) and power reflectance `reflectance` in `[0, 1]`.
///
/// A perfect absorber (`R = 0`) gives `I / c`; a perfect reflector (`R = 1`) gives
/// `2 I / c`.
///
/// Terms: PH-08-073, PH-08-074
pub fn radiation_pressure(
    irradiance: f64,
    reflectance: f64,
    c: Velocity,
) -> Result<Pressure, NonlinearError> {
    let i = non_negative(irradiance, "irradiance")?;
    if !(reflectance.is_finite() && (0.0..=1.0).contains(&reflectance)) {
        return Err(super::invalid(format!(
            "reflectance must be in [0, 1], got {reflectance}"
        )));
    }
    let speed = positive(c.value(), "speed of light")?;
    Ok(Pressure::new((1.0 + reflectance) * i / speed))
}

/// Broadband radiation pressure (Pa) of a set of spectral bands: sum
/// `(1 + R_i) I_i / c` over entries `(band wavelength, band irradiance, R)`.
///
/// Each entry gives the irradiance (W/m^2) integrated over its band. The wavelength
/// identifies the band (strictly increasing and positive) and the pressure is
/// independent of wavelength for a given irradiance.
///
/// Terms: PH-08-074
pub fn broadband_radiation_pressure(
    bands: &[(Length, f64, f64)],
    c: Velocity,
) -> Result<Pressure, NonlinearError> {
    if bands.is_empty() {
        return Err(super::invalid("broadband pressure needs at least one band"));
    }
    let speed = positive(c.value(), "speed of light")?;
    let mut total = 0.0;
    let mut previous = 0.0_f64;
    for &(lambda, irradiance, r) in bands {
        let l = positive(lambda.value(), "wavelength")?;
        if l <= previous {
            return Err(super::invalid("wavelengths must be strictly increasing"));
        }
        previous = l;
        let e = non_negative(irradiance, "band irradiance")?;
        if !(r.is_finite() && (0.0..=1.0).contains(&r)) {
            return Err(super::invalid(format!(
                "reflectance must be in [0, 1], got {r}"
            )));
        }
        total += (1.0 + r) * e;
    }
    Ok(Pressure::new(total / speed))
}
