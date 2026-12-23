//! Diffusion-limited electrode currents: Cottrell's law and the Nernst diffusion layer.
//!
//! For a potential step at a planar electrode with a semi-infinite solution, the
//! surface concentration of the consumed species is zero, and the flux follows
//! from `c(x,t) = c_b erfc(x/(2√(Dt)))`. Each species has its own diffusion
//! coefficient, so the oxidized and reduced forms are passed separately.
//!
//! Terms: PH-24-003

use echo_core::units::{Area, ElectricCharge, ElectricCurrent, Length, Time};

use super::constants::FARADAY;
use super::units::{Concentration, CurrentDensity, Diffusivity};
use super::{ElectrochemError, ElectrochemResult};

/// Cottrell current at time `t` after a potential step to the diffusion limit.
///
/// `i(t) = n F A c_b √(D / (π t))`. The species that is consumed by the reaction is
/// the one whose bulk concentration and diffusion coefficient are passed here.
/// Its current decays as `t^(−1/2)`.
///
/// Terms: PH-24-003
pub fn cottrell_current(
    n: u32,
    area: Area,
    c_bulk: Concentration,
    diffusivity: Diffusivity,
    t: Time,
) -> ElectrochemResult<ElectricCurrent> {
    check_common(
        n,
        area.value(),
        c_bulk.value(),
        diffusivity.value(),
        t.value(),
    )?;
    let factor = f64::from(n) * FARADAY.value() * area.value() * c_bulk.value();
    let rate = (diffusivity.value() / (std::f64::consts::PI * t.value())).sqrt();
    Ok(ElectricCurrent::new(factor * rate))
}

/// Charge passed up to time `t` under the Cottrell current, `Q(t) = 2 n F A c_b √(D t / π)`.
///
/// This is the time integral of [`cottrell_current`] from 0 to `t`.
///
/// Terms: PH-24-003
pub fn cottrell_charge(
    n: u32,
    area: Area,
    c_bulk: Concentration,
    diffusivity: Diffusivity,
    t: Time,
) -> ElectrochemResult<ElectricCharge> {
    check_common(
        n,
        area.value(),
        c_bulk.value(),
        diffusivity.value(),
        t.value(),
    )?;
    let factor = 2.0 * f64::from(n) * FARADAY.value() * area.value() * c_bulk.value();
    let root = (diffusivity.value() * t.value() / std::f64::consts::PI).sqrt();
    Ok(ElectricCharge::new(factor * root))
}

/// Limiting current density of a planar Nernst diffusion layer of thickness `δ`,
/// `i_L = n F D c_b / δ`.
///
/// Terms: PH-24-003
pub fn limiting_current_density(
    n: u32,
    c_bulk: Concentration,
    diffusivity: Diffusivity,
    layer: Length,
) -> ElectrochemResult<CurrentDensity> {
    check_common(n, 1.0, c_bulk.value(), diffusivity.value(), 1.0)?;
    if !(layer.value() > 0.0 && layer.value().is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "diffusion layer thickness must be > 0",
        ));
    }
    let i_l = f64::from(n) * FARADAY.value() * diffusivity.value() * c_bulk.value() / layer.value();
    Ok(CurrentDensity::new(i_l))
}

fn check_common(n: u32, area: f64, c: f64, d: f64, t: f64) -> ElectrochemResult<()> {
    if n == 0 {
        return Err(ElectrochemError::InvalidInput(
            "electron number must be >= 1",
        ));
    }
    if !(area > 0.0 && area.is_finite()) {
        return Err(ElectrochemError::InvalidInput("electrode area must be > 0"));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "bulk concentration must be >= 0",
        ));
    }
    if !(d > 0.0 && d.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "diffusion coefficient must be > 0",
        ));
    }
    if !(t > 0.0 && t.is_finite()) {
        return Err(ElectrochemError::InvalidInput("time must be > 0"));
    }
    Ok(())
}
