//! Step-index optical fibre: critical angle, numerical aperture, V number and
//! LP-mode cutoffs, ray guidance and attenuation.
//!
//! Critical angle `theta_c = asin(n_cl / n_co)`, numerical aperture
//! `NA = sqrt(n_co^2 - n_cl^2)`, normalized frequency `V = 2 pi a NA / lambda`
//! and LP mode cutoffs from the zeros of the Bessel functions
//! (Snyder & Love, *Optical Waveguide Theory*, 1983; card PH-08-118).
//!
//! Terms: PH-08-118

use std::f64::consts::PI;

use echo_core::units::Length;

use super::{CrystalsError, invalid, non_negative, out_of_range, positive};

/// Critical angle `theta_c = asin(n_clad / n_core)` (radians) at the core-cladding
/// boundary.
///
/// Terms: PH-08-118
pub fn critical_angle(n_core: f64, n_clad: f64) -> Result<f64, CrystalsError> {
    let co = positive(n_core, "core index")?;
    let cl = positive(n_clad, "cladding index")?;
    if cl >= co {
        return Err(out_of_range("cladding index must be below the core index"));
    }
    Ok((cl / co).asin())
}

/// Numerical aperture `NA = sqrt(n_core^2 - n_clad^2)` (dimensionless).
///
/// Terms: PH-08-118
pub fn numerical_aperture(n_core: f64, n_clad: f64) -> Result<f64, CrystalsError> {
    let co = positive(n_core, "core index")?;
    let cl = positive(n_clad, "cladding index")?;
    if cl >= co {
        return Err(out_of_range("cladding index must be below the core index"));
    }
    Ok((co * co - cl * cl).sqrt())
}

/// Maximum acceptance angle in air, `theta_accept = asin(NA)` (radians).
///
/// Terms: PH-08-118
pub fn acceptance_angle(n_core: f64, n_clad: f64) -> Result<f64, CrystalsError> {
    let na = numerical_aperture(n_core, n_clad)?;
    if na > 1.0 {
        return Err(out_of_range("NA exceeds 1 (not bounded by air)"));
    }
    Ok(na.asin())
}

/// Normalized frequency `V = 2 pi a NA / lambda`.
///
/// Terms: PH-08-118
pub fn v_number(
    core_radius: Length,
    numerical_aperture: f64,
    wavelength: Length,
) -> Result<f64, CrystalsError> {
    let a = positive(core_radius.value(), "core radius")?;
    let na = positive(numerical_aperture, "numerical aperture")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(2.0 * PI * a * na / lambda)
}

/// Linearly polarized fibre modes.
///
/// Terms: PH-08-118
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LpMode {
    /// Fundamental mode `LP01` (cutoff `V = 0`).
    Lp01,
    /// `LP11` (cutoff first zero of `J0`, 2.4048).
    Lp11,
    /// `LP21` (cutoff first zero of `J1`, 3.8317).
    Lp21,
    /// `LP02` (cutoff second zero of `J0`, 5.5201).
    Lp02,
}

/// Cutoff normalized frequency `V_c` of an LP mode, from the zeros of `J0`/`J1`.
///
/// Terms: PH-08-118
pub fn cutoff_v(mode: LpMode) -> f64 {
    match mode {
        LpMode::Lp01 => 0.0,
        LpMode::Lp11 => 2.404_825_557_7,
        LpMode::Lp21 => 3.831_705_970_2,
        LpMode::Lp02 => 5.520_078_110_3,
    }
}

/// Whether a meridional ray launched from air at angle `launch_angle` (radians to
/// the fibre axis) is guided by total internal reflection at the core-cladding wall.
///
/// Uses Snell's law at the end face and the TIR condition at the side wall directly
/// (not the NA shortcut).
///
/// Terms: PH-08-118
pub fn meridional_ray_guided(
    launch_angle: f64,
    n_core: f64,
    n_clad: f64,
) -> Result<bool, CrystalsError> {
    let co = positive(n_core, "core index")?;
    let cl = positive(n_clad, "cladding index")?;
    if !launch_angle.is_finite() {
        return Err(invalid("launch angle must be finite"));
    }
    let sin_core = launch_angle.sin() / co;
    if sin_core.abs() >= 1.0 {
        return Ok(false);
    }
    let cos_core = (1.0 - sin_core * sin_core).sqrt();
    Ok(co * cos_core > cl)
}

/// Power after a fibre of `length` with attenuation `loss_db_per_km` (dB/km):
/// `P = P0 * 10^(-loss * length_km / 10)`.
///
/// Terms: PH-08-118
pub fn transmitted_power(
    power: f64,
    loss_db_per_km: f64,
    length: Length,
) -> Result<f64, CrystalsError> {
    let p0 = non_negative(power, "power")?;
    let loss = non_negative(loss_db_per_km, "attenuation")?;
    let l = non_negative(length.value(), "length")?;
    Ok(p0 * 10.0_f64.powf(-loss * (l / 1000.0) / 10.0))
}
