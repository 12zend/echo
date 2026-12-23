//! Meniscus in a circular tube (axisymmetric Young–Laplace), and Jurin's law.
//!
//! With `z` the height above the bath, `r` the radius and `psi` the tangent angle from
//! horizontal, the equilibrium surface satisfies (arc length `s` from the axis)
//! `x' = cos psi`, `z' = sin psi`, `psi' = z / l_c^2 - sin psi / x`, with the axis
//! regularity `psi(0) = 0` and the wall condition `psi(R) = pi/2 - theta`.
//! The apex height `z_0` is the single unknown; a root search selects it.
//!
//! Jurin's law `h = 2 gamma cos theta / (rho g R)` is the limit `R / l_c -> 0`.
//! The next term of the expansion is of relative order `(R / l_c)^2`.
//! Reference for the expansion: Rayleigh (1899), "Notes on capillarity"
//! (bibliographic detail unverified here).
//!
//! Terms: PH-04-020, PH-04-022

use super::{CapillaryError, Liquid, bisect, contact_angle_rad, integrate_until};
use echo_core::units::Length;

/// Equilibrium meniscus in a tube, as a profile from the axis to the wall.
///
/// Terms: PH-04-020
#[derive(Debug, Clone, PartialEq)]
pub struct TubeMeniscus {
    /// Height of the meniscus on the axis above the bath.
    pub apex_height: Length,
    /// Height of the meniscus at the wall above the bath (the capillary rise).
    pub wall_height: Length,
    /// Profile `(r, z)` from the axis (`r = 0`) to the wall (`r = R`), for drawing.
    pub profile: Vec<(Length, Length)>,
}

/// Tangent angle at the wall reached from apex height `z0`; returns `None` if the
/// profile turns before reaching the wall.
fn shoot(z0: f64, lc: f64, radius: f64, record: &mut Vec<(f64, f64)>, keep: bool) -> Option<f64> {
    let rhs = |y: &[f64; 3]| {
        let [x, z, psi] = *y;
        [psi.cos(), psi.sin(), z / (lc * lc) - psi.sin() / x]
    };
    let x0 = radius * 1e-6;
    let y0 = [x0, z0, x0 * z0 / (2.0 * lc * lc)];
    let h = radius * 1e-4;
    let event = |y: &[f64; 3]| y[0] - radius;
    if keep {
        record.push((x0, z0));
    }
    let mut sink = |y: &[f64; 3]| {
        if keep {
            record.push((y[0], y[1]));
        }
    };
    let end = integrate_until(&rhs, y0, h, 2_000_000, event, &mut sink)?;
    if end[2] >= std::f64::consts::FRAC_PI_2 {
        return None;
    }
    Some(end[2])
}

/// Solves the axisymmetric meniscus in a tube of radius `radius`.
///
/// Returns an error for non-positive radius or a contact angle outside `(0, pi)`.
///
/// Terms: PH-04-020, PH-04-022
pub fn tube_meniscus(
    liquid: &Liquid,
    radius: Length,
    theta: echo_core::units::Dimensionless,
) -> Result<TubeMeniscus, CapillaryError> {
    let t = contact_angle_rad(theta)?;
    let r = radius.value();
    if !(r.is_finite() && r > 0.0) {
        return Err(CapillaryError::InvalidInput("tube radius must be positive"));
    }
    let lc = liquid.capillary_length().value();
    let target = std::f64::consts::FRAC_PI_2 - t;
    // Jurin estimate of the bracket size.
    let jurin = 2.0 * lc * lc * t.cos() / r;
    // At z0 = 0 the surface is flat (psi = 0), so the root lies between 0 and the Jurin scale.
    let k = 1.5 * jurin.abs() + 2.0 * r + 1e-3 * lc;
    let (lo, hi) = if jurin >= 0.0 { (0.0, k) } else { (-k, 0.0) };
    let f = |z0: f64| match shoot(z0, lc, r, &mut Vec::new(), false) {
        Some(psi_end) => psi_end - target,
        None => std::f64::consts::PI,
    };
    let z0 = bisect(f, lo, hi, 1e-13 * lc).ok_or(CapillaryError::NoSolution("tube apex height"))?;
    let mut profile = Vec::new();
    let psi_end = shoot(z0, lc, r, &mut profile, true).ok_or(CapillaryError::NoSolution(
        "tube profile did not reach the wall",
    ))?;
    debug_assert!((psi_end - target).abs() < 1e-6);
    let (_, wall_z) = profile.last().copied().unwrap_or((r, z0));
    Ok(TubeMeniscus {
        apex_height: Length::new(z0),
        wall_height: Length::new(wall_z),
        profile: profile
            .into_iter()
            .map(|(x, z)| (Length::new(x), Length::new(z)))
            .collect(),
    })
}

/// Jurin's height `2 gamma cos theta / (rho g R)`, the leading term for `R << l_c`.
///
/// Terms: PH-04-020
pub fn jurin_height(
    liquid: &Liquid,
    radius: Length,
    theta: echo_core::units::Dimensionless,
) -> Result<Length, CapillaryError> {
    let t = contact_angle_rad(theta)?;
    let r = radius.value();
    if !(r.is_finite() && r > 0.0) {
        return Err(CapillaryError::InvalidInput("tube radius must be positive"));
    }
    let lc = liquid.capillary_length().value();
    Ok(Length::new(2.0 * lc * lc * t.cos() / r))
}
