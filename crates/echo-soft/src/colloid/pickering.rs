//! Pickering stabilisation: detachment energy of a spherical particle from a
//! flat fluid interface (PH-23-008).
//!
//! Terms: PH-23-008

use core::f64::consts::PI;

use echo_core::units::{Dimensionless, Energy, Length, Temperature};

use super::{Angle, BOLTZMANN, ColloidResult, SurfaceTension, require_finite, require_positive};

/// Detachment energy of a spherical particle of radius `r` from a flat interface:
///
/// `E = π r² γ (1 − |cos θ|)²`,
///
/// where `θ` is the contact angle measured on the water side and `γ` is the
/// interfacial tension. Pieranski (1980); Binks (2002) (version/source text not
/// checked, unverified). The energy is symmetric under `θ → π − θ` and maximal
/// at `θ = 90°`.
///
/// Terms: PH-23-008
pub fn pickering_detachment_energy(
    radius: Length,
    interfacial_tension: SurfaceTension,
    contact_angle: Angle,
) -> ColloidResult<Energy> {
    let r = require_positive(radius.value(), "particle radius")?;
    let gamma = require_positive(interfacial_tension.value(), "interfacial tension")?;
    let theta = require_finite(contact_angle.value(), "contact angle")?;
    let factor = 1.0 - theta.cos().abs();
    Ok(Energy::new(PI * r * r * gamma * factor * factor))
}

/// Ratio `E / (k_B T)` of the Pickering detachment energy to thermal energy.
///
/// Terms: PH-23-008
pub fn pickering_detachment_ratio(
    energy: Energy,
    temperature: Temperature,
) -> ColloidResult<Dimensionless> {
    let e = require_positive(energy.value(), "detachment energy")?;
    let t = require_positive(temperature.value(), "temperature")?;
    Ok(Dimensionless::new(e / (BOLTZMANN * t)))
}
