//! Flash temperature and seizure of a sliding contact (PH-25-006).
//!
//! Two limits of Archard's moving circular heat source of radius `a` carrying total
//! friction power `Q = mu W v` split between two bodies:
//!
//! - Low Peclet number (`Pe = v a / kappa << 1`): the isothermal-disc spreading
//!   resistance `Q_i = 4 k_i a Delta T_i` for each body, in series, gives
//!   `Delta T = mu W v / (4 a (k1 + k2))` (card eq. 1).
//! - High Peclet number (`Pe >> 1`): the moving-source average rise of body `i` is
//!   `Delta T_i = 0.310 (Q_i / (k_i a)) sqrt(kappa_i / (v a))`; equality of the two
//!   body rises fixes the heat partition `Q_i` (card eq. 1').
//!
//! Seizure is the irreversible state `T_b + Delta T_f >= T_s` (card eq. 2).
//!
//! The moving-source coefficient `0.310` and the material limit temperatures are
//! quoted from the card; the primary references were not opened here and remain
//! unverified.
//!
//! Terms: PH-25-006

use echo_core::units::{Dimensionless, Force, Length, Temperature, Velocity};

use crate::tribology::flash::ThermalDiffusivity;
use crate::tribology::heating::ThermalConductivity;

use super::{WearError, require_finite, require_non_negative, require_positive};

/// Peclet number `Pe = v a / kappa` of a circular contact of radius `a`.
///
/// Terms: PH-25-006
pub fn contact_peclet(
    speed: Velocity,
    radius: Length,
    diffusivity: ThermalDiffusivity,
) -> Result<Dimensionless, WearError> {
    let v = require_finite(speed.value(), "sliding speed")?;
    let a = require_non_negative(radius.value(), "contact radius")?;
    let alpha = require_positive(diffusivity.value(), "thermal diffusivity")?;
    Ok(Dimensionless::new(v.abs() * a / alpha))
}

/// Slow-limit flash temperature rise `mu W v / (4 a (k1 + k2))` (card eq. 1).
///
/// Valid for `Pe << 1` (the card's numerical example has Pe ≈ 0.16).
///
/// # Errors
///
/// Rejects negative friction or speed, non-positive load, radius or total thermal
/// conductivity.
///
/// Terms: PH-25-006
pub fn flash_temperature_slow(
    friction: Dimensionless,
    load: Force,
    speed: Velocity,
    radius: Length,
    conductivity1: ThermalConductivity,
    conductivity2: ThermalConductivity,
) -> Result<Temperature, WearError> {
    let mu = require_non_negative(friction.value(), "friction coefficient")?;
    let w = require_positive(load.value(), "normal load")?;
    let v = require_non_negative(speed.value(), "sliding speed")?;
    let a = require_positive(radius.value(), "contact radius")?;
    let k1 = require_positive(conductivity1.value(), "conductivity 1")?;
    let k2 = require_positive(conductivity2.value(), "conductivity 2")?;
    Ok(Temperature::new(mu * w * v / (4.0 * a * (k1 + k2))))
}

/// High-Peclet heat partition fraction into body 1 of the card eq. (1').
///
/// Equality of `Delta T_i = 0.310 (Q_i/(k_i a)) sqrt(kappa_i/(v a))` between bodies
/// gives `f1 = (k1/sqrt(kappa1)) / (k1/sqrt(kappa1) + k2/sqrt(kappa2))`.
///
/// Terms: PH-25-006
pub fn fast_heat_partition(
    conductivity1: ThermalConductivity,
    conductivity2: ThermalConductivity,
    diffusivity1: ThermalDiffusivity,
    diffusivity2: ThermalDiffusivity,
) -> Result<Dimensionless, WearError> {
    let k1 = require_positive(conductivity1.value(), "conductivity 1")?;
    let k2 = require_positive(conductivity2.value(), "conductivity 2")?;
    let a1 = require_positive(diffusivity1.value(), "diffusivity 1")?;
    let a2 = require_positive(diffusivity2.value(), "diffusivity 2")?;
    let c1 = k1 / a1.sqrt();
    let c2 = k2 / a2.sqrt();
    Ok(Dimensionless::new(c1 / (c1 + c2)))
}

/// Fast-limit flash temperature rise from the moving circular source (card eq. 1').
///
/// `Delta T = 0.310 (Q/(k1 a)) sqrt(kappa1/(v a))` with the heat partitioned between
/// the bodies so that their mean surface rises are equal.
///
/// # Errors
///
/// Rejects negative friction or speed, non-positive load, radius, speed, conductivity
/// or diffusivity. Zero speed is outside the high-Peclet range.
///
/// Terms: PH-25-006
pub fn flash_temperature_fast(
    friction: Dimensionless,
    load: Force,
    speed: Velocity,
    radius: Length,
    conductivity1: ThermalConductivity,
    conductivity2: ThermalConductivity,
    diffusivity1: ThermalDiffusivity,
    diffusivity2: ThermalDiffusivity,
) -> Result<Temperature, WearError> {
    let mu = require_non_negative(friction.value(), "friction coefficient")?;
    let w = require_positive(load.value(), "normal load")?;
    let v = require_positive(speed.value(), "sliding speed")?;
    let a = require_positive(radius.value(), "contact radius")?;
    let k1 = require_positive(conductivity1.value(), "conductivity 1")?;
    let k2 = require_positive(conductivity2.value(), "conductivity 2")?;
    let al1 = require_positive(diffusivity1.value(), "diffusivity 1")?;
    let al2 = require_positive(diffusivity2.value(), "diffusivity 2")?;
    let f1 = fast_heat_partition(
        ThermalConductivity::new(k1),
        ThermalConductivity::new(k2),
        ThermalDiffusivity::new(al1),
        ThermalDiffusivity::new(al2),
    )?
    .value();
    let q_total = mu * w * v;
    let rise = 0.310 * (f1 * q_total / (k1 * a)) * (al1 / (v * a)).sqrt();
    Ok(Temperature::new(rise))
}

/// Seizure criterion `T_b + Delta T_f >= T_s` (card eq. 2).
///
/// Returns `Ok(true)` when the interface reaches the material-pair limit temperature.
///
/// # Errors
///
/// Rejects non-finite temperatures or a non-positive limit temperature.
///
/// Terms: PH-25-006
pub fn seizure_criterion(
    bulk_temperature: Temperature,
    flash_rise: Temperature,
    limit_temperature: Temperature,
) -> Result<bool, WearError> {
    let tb = require_finite(bulk_temperature.value(), "bulk temperature")?;
    let rise = require_non_negative(flash_rise.value(), "flash temperature rise")?;
    let ts = require_positive(limit_temperature.value(), "limit temperature")?;
    Ok(tb + rise >= ts)
}

/// Interface temperature `T_b + Delta T_f` in kelvin.
///
/// Terms: PH-25-006
pub fn interface_temperature(
    bulk_temperature: Temperature,
    flash_rise: Temperature,
) -> Result<Temperature, WearError> {
    let tb = require_finite(bulk_temperature.value(), "bulk temperature")?;
    let rise = require_non_negative(flash_rise.value(), "flash temperature rise")?;
    Ok(Temperature::new(tb + rise))
}
