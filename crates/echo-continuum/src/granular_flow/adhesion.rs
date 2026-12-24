//! Adhesive contact: Dupré work of adhesion, JKR and DMT pull-off (T1).
//!
//! Dupré: `W_ad = gamma_1 + gamma_2 - gamma_12`.
//! JKR (1971): pull-off force `F_c = (3/2) pi W_ad R`; the normal load for a
//! contact radius `a` is
//! `P(a) = 4 E* a^3 / (3 R) - sqrt(8 pi W_ad E* a^3)`.
//! DMT (1975): pull-off force `F_c = 2 pi W_ad R`.
//!
//! Terms: PH-04-017

use echo_core::units::{Dimensionless, Force, Length, Pressure};

use super::{GranularFlowError, SurfaceEnergy, non_negative, positive};

/// Dupré work of adhesion `W_ad = gamma_1 + gamma_2 - gamma_12`.
///
/// Terms: PH-04-017
pub fn work_of_adhesion(
    gamma_1: SurfaceEnergy,
    gamma_2: SurfaceEnergy,
    gamma_12: SurfaceEnergy,
) -> Result<SurfaceEnergy, GranularFlowError> {
    let g1 = non_negative("gamma_1", gamma_1.value())?;
    let g2 = non_negative("gamma_2", gamma_2.value())?;
    let g12 = non_negative("gamma_12", gamma_12.value())?;
    let w = g1 + g2 - g12;
    if w < 0.0 {
        return Err(GranularFlowError::InvalidParameter("adhesion_work"));
    }
    Ok(SurfaceEnergy::new(w))
}

/// JKR pull-off force `F_c = (3/2) pi W_ad R`.
///
/// Terms: PH-04-017
pub fn jkr_pull_off(work: SurfaceEnergy, radius: Length) -> Result<Force, GranularFlowError> {
    let w = positive("adhesion_work", work.value())?;
    let r = positive("radius", radius.value())?;
    Ok(Force::new(1.5 * core::f64::consts::PI * w * r))
}

/// DMT pull-off force `F_c = 2 pi W_ad R`.
///
/// Terms: PH-04-017
pub fn dmt_pull_off(work: SurfaceEnergy, radius: Length) -> Result<Force, GranularFlowError> {
    let w = positive("adhesion_work", work.value())?;
    let r = positive("radius", radius.value())?;
    Ok(Force::new(2.0 * core::f64::consts::PI * w * r))
}

/// JKR normal load `P(a)` at contact radius `a`.
///
/// Terms: PH-04-017
pub fn jkr_normal_load(
    contact_radius: Length,
    work: SurfaceEnergy,
    radius: Length,
    effective_modulus: Pressure,
) -> Result<Force, GranularFlowError> {
    let a = non_negative("contact_radius", contact_radius.value())?;
    let w = non_negative("adhesion_work", work.value())?;
    let r = positive("radius", radius.value())?;
    let e = positive("effective_modulus", effective_modulus.value())?;
    let elastic = 4.0 * e * a * a * a / (3.0 * r);
    let adhesive = (8.0 * core::f64::consts::PI * w * e * a * a * a).sqrt();
    Ok(Force::new(elastic - adhesive))
}

/// JKR separation `delta(a)` at contact radius `a`
/// (`delta = a^2/R - sqrt(2 pi W a / E*)`).
///
/// Terms: PH-04-017
pub fn jkr_separation(
    contact_radius: Length,
    work: SurfaceEnergy,
    radius: Length,
    effective_modulus: Pressure,
) -> Result<Length, GranularFlowError> {
    let a = non_negative("contact_radius", contact_radius.value())?;
    let w = non_negative("adhesion_work", work.value())?;
    let r = positive("radius", radius.value())?;
    let e = positive("effective_modulus", effective_modulus.value())?;
    let elastic = a * a / r;
    let adhesive = (2.0 * core::f64::consts::PI * w * a / e).sqrt();
    Ok(Length::new(elastic - adhesive))
}

/// Hertz contact radius `a = (3 P R / (4 E*))^(1/3)` (non-adhesive limit).
///
/// Terms: PH-04-017
pub fn hertz_contact_radius(
    load: Force,
    radius: Length,
    effective_modulus: Pressure,
) -> Result<Length, GranularFlowError> {
    let p = non_negative("load", load.value())?;
    let r = positive("radius", radius.value())?;
    let e = positive("effective_modulus", effective_modulus.value())?;
    Ok(Length::new((3.0 * p * r / (4.0 * e)).cbrt()))
}

/// Stable JKR contact radius for a given load `P`.
///
/// Solves `P(a) = P` on the branch `a >= a_c` (`dP/da >= 0`) with bisection.
/// Returns an error when `P` is below the JKR pull-off load.
///
/// Terms: PH-04-017
pub fn jkr_contact_radius(
    load: Force,
    work: SurfaceEnergy,
    radius: Length,
    effective_modulus: Pressure,
) -> Result<Length, GranularFlowError> {
    let p_signed = load.value();
    if !p_signed.is_finite() {
        return Err(GranularFlowError::InvalidParameter("load"));
    }
    let w = positive("adhesion_work", work.value())?;
    let r = positive("radius", radius.value())?;
    let e = positive("effective_modulus", effective_modulus.value())?;
    let pull = 1.5 * core::f64::consts::PI * w * r;
    if p_signed < -pull {
        return Err(GranularFlowError::InvalidParameter("load_below_pull_off"));
    }
    let c = 4.0 * e / (3.0 * r);
    let d = (8.0 * core::f64::consts::PI * w * e).sqrt();
    let a_c = (d / (2.0 * c)).powf(2.0 / 3.0);
    if p_signed == -pull {
        return Ok(Length::new(a_c));
    }
    // P(a) increases monotonically for a > a_c.
    let mut lo = a_c;
    let mut hi = (a_c * 2.0).max(1e-12);
    let load_at = |a: f64| c * a * a * a - d * a.powf(1.5);
    let mut guard = 0;
    while load_at(hi) < p_signed && guard < 200 {
        hi *= 2.0;
        guard += 1;
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if load_at(mid) < p_signed {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Length::new(0.5 * (lo + hi)))
}

/// One point of a JKR force-separation curve.
///
/// Terms: PH-04-017
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JkrPoint {
    /// Contact radius `a` (m).
    pub contact_radius: Length,
    /// Normal load `P` (N).
    pub load: Force,
    /// Separation `delta` (m).
    pub separation: Length,
}

/// Samples the stable JKR branch from the pull-off point up to `a_max`.
///
/// Terms: PH-04-017
pub fn jkr_force_displacement(
    work: SurfaceEnergy,
    radius: Length,
    effective_modulus: Pressure,
    points: usize,
) -> Result<Vec<JkrPoint>, GranularFlowError> {
    let w = positive("adhesion_work", work.value())?;
    let r = positive("radius", radius.value())?;
    let e = positive("effective_modulus", effective_modulus.value())?;
    if points < 2 {
        return Err(GranularFlowError::InvalidParameter("points"));
    }
    let c = 4.0 * e / (3.0 * r);
    let d = (8.0 * core::f64::consts::PI * w * e).sqrt();
    let a_c = (d / (2.0 * c)).powf(2.0 / 3.0);
    let a_max = a_c * 3.0;
    let mut out = Vec::with_capacity(points);
    for i in 0..points {
        let t = i as f64 / (points - 1) as f64;
        let a = a_c + t * (a_max - a_c);
        let load = jkr_normal_load(
            Length::new(a),
            SurfaceEnergy::new(w),
            Length::new(r),
            Pressure::new(e),
        )?;
        let separation = jkr_separation(
            Length::new(a),
            SurfaceEnergy::new(w),
            Length::new(r),
            Pressure::new(e),
        )?;
        out.push(JkrPoint {
            contact_radius: Length::new(a),
            load,
            separation,
        });
    }
    Ok(out)
}

/// Dimensionless ratio of DMT to JKR pull-off forces (`4/3`).
///
/// Terms: PH-04-017
pub fn dmt_jkr_ratio() -> Dimensionless {
    Dimensionless::new(4.0 / 3.0)
}
