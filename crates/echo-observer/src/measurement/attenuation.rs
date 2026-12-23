//! Beer-Lambert path attenuation (PH-20-008).
//!
//! For absorption/scattering coefficient `mu` (`m^-1`) over path length `L`
//! (`m`), the transmittance is
//!
//! ```text
//! T = exp(-mu L)   (Beer 1852, Lambert 1760; card PH-20-008 §2 T1 — original
//! texts not opened here: unverified citations).
//! ```
//!
//! For a piecewise-uniform path with segment coefficients `mu_j` and lengths
//! `L_j`, the optical depth is `sum_j mu_j L_j` and `T = exp(-sum_j mu_j L_j)`
//! (card §2 T2). Negative coefficients or lengths, non-finite inputs and
//! mismatched segment arrays are rejected.
//!
//! Terms: PH-20-008

use echo_core::units::{Dimensionless, InverseLength, Length};

use super::{MeasurementError, require_finite};

/// Validates a coefficient and a path length.
fn validate_path(
    coefficient: InverseLength,
    path_length: Length,
) -> Result<(f64, f64), MeasurementError> {
    let mu = coefficient.value();
    let l = path_length.value();
    require_finite(mu, "attenuation coefficient")?;
    require_finite(l, "path length")?;
    if mu < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "attenuation coefficient must be non-negative",
        ));
    }
    if l < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "path length must be non-negative",
        ));
    }
    Ok((mu, l))
}

/// Beer-Lambert transmittance `exp(-mu L)` for a uniform medium.
///
/// Terms: PH-20-008
pub fn beer_lambert_transmittance(
    coefficient: InverseLength,
    path_length: Length,
) -> Result<Dimensionless, MeasurementError> {
    let (mu, l) = validate_path(coefficient, path_length)?;
    Ok(Dimensionless::new((-mu * l).exp()))
}

/// Attenuates an input dimensionless intensity by `exp(-mu L)`.
///
/// Terms: PH-20-008
pub fn attenuate_signal(
    input: Dimensionless,
    coefficient: InverseLength,
    path_length: Length,
) -> Result<Dimensionless, MeasurementError> {
    let x = input.value();
    require_finite(x, "input intensity")?;
    let t = beer_lambert_transmittance(coefficient, path_length)?;
    let out = x * t.value();
    require_finite(out, "attenuated intensity")?;
    Ok(Dimensionless::new(out))
}

/// Transmittance of a piecewise-uniform path: `exp(-sum_j mu_j L_j)`.
///
/// The two slices must have the same length (zero segments produce
/// transmittance 1).
///
/// Terms: PH-20-008
pub fn path_transmittance(
    coefficients: &[InverseLength],
    segment_lengths: &[Length],
) -> Result<Dimensionless, MeasurementError> {
    if coefficients.len() != segment_lengths.len() {
        return Err(MeasurementError::InsufficientData(
            "coefficient and segment-length arrays must have the same length",
        ));
    }
    let mut optical_depth = 0.0;
    for (&mu, &l) in coefficients.iter().zip(segment_lengths.iter()) {
        let (mu, l) = validate_path(mu, l)?;
        optical_depth += mu * l;
    }
    require_finite(optical_depth, "optical depth")?;
    Ok(Dimensionless::new((-optical_depth).exp()))
}
