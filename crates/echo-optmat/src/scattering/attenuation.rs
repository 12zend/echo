//! Attenuation of light from a point source: geometric spreading and extinction.
//!
//! `E(r) = I / r^2 exp(-sigma_t r)` combines the inverse-square law of energy conservation
//! in vacuum with Beer–Lambert extinction in a homogeneous medium (Chandrasekhar 1960).
//!
//! Terms: PH-08-028

use echo_core::units::{InverseLength, Length};

use super::{Irradiance, ScatteringError, check_positive, invalid};

/// Irradiance of an isotropic point source of radiant intensity `radiant_intensity` (W sr^-1)
/// at `distance` in a medium with extinction coefficient `extinction`.
///
/// Returns `I / r^2 exp(-sigma_t r)` in W m^-2. `radiant_intensity` is a plain `f64` in
/// W sr^-1 because the steradian is dimensionless.
///
/// Terms: PH-08-028
pub fn point_source_irradiance(
    radiant_intensity: f64,
    distance: Length,
    extinction: InverseLength,
) -> Result<Irradiance, ScatteringError> {
    let intensity = check_positive(radiant_intensity, "radiant intensity")?;
    let r = check_positive(distance.value(), "distance")?;
    let sigma = extinction.value();
    if !(sigma.is_finite() && sigma >= 0.0) {
        return Err(invalid(format!(
            "extinction coefficient must be finite and >= 0, got {sigma}"
        )));
    }
    Ok(Irradiance::new(intensity / (r * r) * (-sigma * r).exp()))
}

/// Optical depth `tau = sigma * distance` of a homogeneous medium (dimensionless).
///
/// Terms: PH-08-028
pub fn optical_depth(extinction: InverseLength, distance: Length) -> Result<f64, ScatteringError> {
    let sigma = extinction.value();
    if !(sigma.is_finite() && sigma >= 0.0) {
        return Err(invalid(format!(
            "extinction coefficient must be finite and >= 0, got {sigma}"
        )));
    }
    let r = distance.value();
    if !(r.is_finite() && r >= 0.0) {
        return Err(invalid(format!(
            "distance must be finite and >= 0, got {r}"
        )));
    }
    Ok(sigma * r)
}

/// Direct transmittance `exp(-sigma distance)` of a homogeneous medium.
///
/// Terms: PH-08-028
pub fn transmittance(extinction: InverseLength, distance: Length) -> Result<f64, ScatteringError> {
    Ok((-optical_depth(extinction, distance)?).exp())
}
