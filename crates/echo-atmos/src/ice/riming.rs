//! Riming (accretion of supercooled droplets by snow) and graupel
//! classification (PH-09-047).
//!
//! T1 mass growth of a riming particle of effective radius `r` is
//!
//! ```text
//! dm/dt = E pi r^2 |V_g - V_d| L_w,
//! ```
//!
//! where `V_g` and `V_d` are the fall speeds of the particle and droplets
//! relative to the air and `L_w` the supercooled liquid-water content. Both
//! speeds are air-relative, so an updraft shifts both ground speeds equally
//! and cancels from the difference.
//!
//! The snow/graupel classification uses the rime mass fraction
//! `R = m_rime / m` with the card's threshold `R > 0.5` for graupel. The card
//! marks this threshold as provisional/unverified against observations, so
//! the constant below carries the same caveat.
//!
//! Terms: PH-09-047

use core::f64::consts::PI;

use echo_core::units::{Dimensionless, Length, Mass, Velocity};

use crate::ice::error::{IceError, IceResult, fraction, nonnegative, positive};
use crate::ice::units::MassRate;

/// Card threshold `R = m_rime / m > 0.5` for graupel (PH-09-047 §2).
///
/// The card itself marks this criterion as "要確認" (provisional, not verified
/// against observations in this implementation).
///
/// Terms: PH-09-047
pub const GRAUPEL_RIME_FRACTION_THRESHOLD: Dimensionless = Dimensionless::new(0.5);

/// Riming mass growth rate `E pi r^2 |V_g - V_d| L_w`.
///
/// The two fall speeds are relative to the surrounding air. All inputs except
/// the speed difference are non-negative; the collection efficiency must be in
/// `[0, 1]`. If `V_g == V_d`, the liquid-water content is zero, or the
/// collection efficiency is zero, the rate is zero.
///
/// Terms: PH-09-047
pub fn riming_mass_rate(
    radius: Length,
    particle_fall_speed: Velocity,
    droplet_fall_speed: Velocity,
    liquid_water_content: echo_core::units::Density,
    collection_efficiency: Dimensionless,
) -> IceResult<MassRate> {
    let r = nonnegative(radius.value(), "radius")?;
    let vg = nonnegative(particle_fall_speed.value(), "particle_fall_speed")?;
    let vd = nonnegative(droplet_fall_speed.value(), "droplet_fall_speed")?;
    let lwc = nonnegative(liquid_water_content.value(), "liquid_water_content")?;
    let e = fraction(collection_efficiency.value(), "collection_efficiency")?;
    let rate = e * PI * r * r * (vg - vd).abs() * lwc;
    if !rate.is_finite() {
        return Err(IceError::NonFinite("riming_mass_rate"));
    }
    Ok(MassRate::new(rate))
}

/// Snow/graupel classes from the rime mass fraction.
///
/// Terms: PH-09-047
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RimeClass {
    /// Rime fraction at or below the threshold.
    Snow,
    /// Rime fraction above the threshold.
    Graupel,
}

/// Classifies a particle from its total mass and rime mass.
///
/// `rime_mass` must lie in `[0, total_mass]`. The split is `R > 0.5`
/// ([`GRAUPEL_RIME_FRACTION_THRESHOLD`]); exactly `0.5` remains snow.
///
/// Terms: PH-09-047
pub fn classify_graupel(total_mass: Mass, rime_mass: Mass) -> IceResult<RimeClass> {
    let total = positive(total_mass.value(), "total_mass")?;
    let rime = nonnegative(rime_mass.value(), "rime_mass")?;
    if rime > total * (1.0 + 1.0e-12) {
        return Err(IceError::InvalidArgument("rime_mass"));
    }
    let ratio = (rime / total).min(1.0);
    if ratio > GRAUPEL_RIME_FRACTION_THRESHOLD.value() {
        Ok(RimeClass::Graupel)
    } else {
        Ok(RimeClass::Snow)
    }
}
