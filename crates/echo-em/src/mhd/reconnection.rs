//! Sweet–Parker and plasmoid-regime magnetic reconnection.
//!
//! Sweet–Parker `M = S^{-1/2}`, `delta = L S^{-1/2}` with Lundquist number
//! `S = L v_A / eta_m`. For `S > S_c ~ 1e4` the current sheet splits into
//! plasmoids and the rate is roughly constant, `M ~ 0.01`.
//!
//! References: Sweet (1958); Parker (1957); Loureiro, Schekochihin & Cowley
//! (2007); Bhattacharjee et al. (2009). Editions and pages unverified.
//!
//! Terms: PH-21-009

use echo_core::units::{Length, Pressure, Velocity};

use super::MhdError;
use crate::plasma::MagneticFluxDensity;
use crate::plasma::constants::MU_0;

/// Critical Lundquist number for plasmoid-dominated reconnection (unverified value).
///
/// Terms: PH-21-009
pub const PLASMOID_THRESHOLD_S: f64 = 1.0e4;
/// Reconnection rate in the plasmoid-dominated regime (`M ~ 0.01`).
///
/// Terms: PH-21-009
pub const PLASMOID_RATE: f64 = 0.01;

/// Sweet–Parker reconnection rate `M = S^{-1/2}`.
///
/// Terms: PH-21-009
pub fn sweet_parker_rate(lundquist: f64) -> Result<f64, MhdError> {
    if !(lundquist.is_finite() && lundquist > 0.0) {
        return Err(MhdError::InvalidInput("Lundquist number"));
    }
    Ok(lundquist.sqrt().recip())
}

/// Reconnection rate with the plasmoid transition at `S_c = 1e4`.
///
/// Below `S_c` this is `S^{-1/2}`; above `S_c` it stays at `PLASMOID_RATE`.
///
/// Terms: PH-21-009
pub fn reconnection_rate(lundquist: f64) -> Result<f64, MhdError> {
    let sp = sweet_parker_rate(lundquist)?;
    if lundquist > PLASMOID_THRESHOLD_S {
        Ok(PLASMOID_RATE)
    } else {
        Ok(sp)
    }
}

/// Current-sheet thickness `delta = L S^{-1/2}`.
///
/// Terms: PH-21-009
pub fn current_sheet_thickness(
    sheet_half_length: Length,
    lundquist: f64,
) -> Result<Length, MhdError> {
    let l = sheet_half_length.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(MhdError::InvalidInput("sheet length"));
    }
    let rate = sweet_parker_rate(lundquist)?;
    Ok(Length::new(l * rate))
}

/// Inflow speed `v_in = M v_A`.
///
/// Terms: PH-21-009
pub fn inflow_speed(alfven: Velocity, lundquist: f64) -> Result<Velocity, MhdError> {
    let va = alfven.value();
    if !(va.is_finite() && va >= 0.0) {
        return Err(MhdError::InvalidInput("Alfvén speed"));
    }
    let rate = reconnection_rate(lundquist)?;
    Ok(Velocity::new(va * rate))
}

/// Lundquist number `S = L v_A / eta_m`.
///
/// Terms: PH-21-009
pub fn lundquist_number(
    sheet_half_length: Length,
    alfven: Velocity,
    diffusivity: f64,
) -> Result<f64, MhdError> {
    let l = sheet_half_length.value();
    let va = alfven.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(MhdError::InvalidInput("sheet length"));
    }
    if !(va.is_finite() && va >= 0.0) {
        return Err(MhdError::InvalidInput("Alfvén speed"));
    }
    if !(diffusivity.is_finite() && diffusivity > 0.0) {
        return Err(MhdError::InvalidInput("magnetic diffusivity"));
    }
    Ok(l * va / diffusivity)
}

/// Magnetic energy density `B^2 / (2 mu_0)` released per unit volume.
///
/// Terms: PH-21-009
pub fn magnetic_energy_density(field: MagneticFluxDensity) -> Result<Pressure, MhdError> {
    let b = field.value();
    if !(b.is_finite() && b >= 0.0) {
        return Err(MhdError::InvalidInput("magnetic field"));
    }
    Ok(Pressure::new(b * b / (2.0 * MU_0)))
}
