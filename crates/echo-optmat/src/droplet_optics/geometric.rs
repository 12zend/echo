//! Geometric-optics rainbows of a spherical drop: ray deviation for `p` internal
//! reflections, and the stationary (rainbow) angle where the deviation is extremal.
//!
//! Angles are plane angles in radians (`echo-core` has no angle unit type yet).
//! The scattering angle `Theta` is the angle between the incident and the outgoing
//! direction, so `Theta = 180 deg` is backscatter. The antisolar angle of a rainbow
//! is `180 deg - Theta`.
//!
//! # Formulas
//!
//! A ray with incidence angle `i` refracts to `r` with `sin i = n sin r` and
//! undergoes `p` internal reflections. The total turning angle is
//! `D(i) = p pi + 2 i - 2 (p + 1) r`, and `Theta = D` folded into `[0, pi]`
//! (`Theta = 2 pi - D` when `D > pi`). `dD/di = 0` gives the rainbow condition
//! `n cos r = (p + 1) cos i`, so
//! `cos i = sqrt((n^2 - 1) / ((p + 1)^2 - 1))` (Descartes 1637; Greenler,
//! *Rainbows, Halos, and Glories*, 1980, ch. 3). For `p = 1` the primary rainbow
//! is at `Theta` near 138 deg, for `p = 2` the secondary rainbow near 129.5 deg
//! (n = 1.333). The primary is a minimum of `D`, the secondary a maximum of `Theta`.
//!
//! Terms: PH-08-053

use std::f64::consts::PI;

/// Errors from the geometric rainbow formulas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeometricError {
    /// The refractive index must be finite and greater than 1.
    InvalidIndex,
    /// The number of internal reflections `p` must be at least 1.
    InvalidReflections,
    /// The incidence angle must lie in `[0, pi/2]`.
    InvalidIncidence,
    /// No rainbow exists for this `n` and `p` (needs `n <= p + 1`).
    NoRainbow,
}

/// A rainbow: the incidence angle at which the scattering angle is stationary,
/// and that scattering angle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rainbow {
    /// Incidence angle at the rainbow (radians).
    pub incidence: f64,
    /// Scattering angle `Theta` at the rainbow (radians).
    pub scattering_angle: f64,
}

fn check_index(n: f64) -> Result<(), GeometricError> {
    if n.is_finite() && n > 1.0 {
        Ok(())
    } else {
        Err(GeometricError::InvalidIndex)
    }
}

fn check_reflections(p: u32) -> Result<(), GeometricError> {
    if p >= 1 {
        Ok(())
    } else {
        Err(GeometricError::InvalidReflections)
    }
}

/// Scattering angle `Theta` (radians, in `[0, pi]`) of a ray that enters a sphere
/// of index `n` at incidence `incidence` and has `p` internal reflections.
///
/// `incidence` must be in `[0, pi/2]`.
///
/// Terms: PH-08-053
pub fn scattering_angle(n: f64, p: u32, incidence: f64) -> Result<f64, GeometricError> {
    check_index(n)?;
    check_reflections(p)?;
    if !(0.0..=PI / 2.0).contains(&incidence) {
        return Err(GeometricError::InvalidIncidence);
    }
    let refracted = (incidence.sin() / n).asin();
    let turning = p as f64 * PI + 2.0 * incidence - 2.0 * (p as f64 + 1.0) * refracted;
    let t = turning.rem_euclid(2.0 * PI);
    Ok(if t > PI { 2.0 * PI - t } else { t })
}

/// The rainbow of order `p` (`p = 1` primary, `p = 2` secondary) for index `n`.
///
/// Uses the closed form `cos i = sqrt((n^2 - 1) / ((p + 1)^2 - 1))`, which is the
/// stationary point of the turning angle. Returns `Err(NoRainbow)` when `n > p + 1`.
///
/// Terms: PH-08-053
pub fn rainbow(n: f64, p: u32) -> Result<Rainbow, GeometricError> {
    check_index(n)?;
    check_reflections(p)?;
    let q = (p as f64 + 1.0).powi(2) - 1.0;
    let cos_i_sq = (n * n - 1.0) / q;
    if cos_i_sq > 1.0 {
        return Err(GeometricError::NoRainbow);
    }
    let incidence = cos_i_sq.sqrt().acos();
    let scattering_angle = scattering_angle(n, p, incidence)?;
    Ok(Rainbow {
        incidence,
        scattering_angle,
    })
}
