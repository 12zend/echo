//! Axisymmetric sessile drop on a flat solid (Young–Laplace with gravity).
//!
//! Units: apex radius `b` is the length scale and `beta = b^2 / l_c^2` the Bond number.
//! The apex is at the top (`x = 0`, `z = 0`), the drop extends downward (`z < 0`) and
//! `s` is the arc length from the apex. The shape obeys
//! `x' = cos psi`, `z' = -sin psi`, `psi' = 2 - beta z - sin psi / x`, `V' = pi x^2 sin psi`,
//! with the apex condition `psi(0) = 0` and the contact condition `psi_c = theta`
//! (Young's law for a flat solid: `cos theta = cos psi_c`).
//!
//! Given the volume `V` and `theta`, the scale `b` is solved from
//! `beta^{3/2} * Vhat(beta) = V / l_c^3`, where `Vhat` is the dimensionless volume at
//! unit apex radius. Limits used in tests: a sphere cap at small `beta`
//! (`Vhat = pi (2 - 3 cos theta + cos^3 theta) / 3`) and the pool depth
//! `2 l_c sin(theta/2)` at large volume, approached from above like `1/R` (see the test).
//!
//! Terms: PH-04-019, PH-04-021, PH-04-022

use super::{CapillaryError, Liquid, bisect, contact_angle_rad, integrate_until};
use echo_core::units::{Length, Volume};

/// Step size in units of the apex radius.
const STEP: f64 = 5e-4;
/// Start of the series near the apex, in apex units (scaled by `1 / sqrt(beta)` for large drops).
const APEX_START: f64 = 1e-6;

/// Solved sessile drop.
///
/// Terms: PH-04-022
#[derive(Debug, Clone, PartialEq)]
pub struct DropShape {
    /// Apex radius of curvature, b.
    pub apex_radius: Length,
    /// Contact radius, a.
    pub contact_radius: Length,
    /// Height from the solid to the apex.
    pub height: Length,
    /// Volume of the drop.
    pub volume: Volume,
    /// Bond number `beta = b^2 / l_c^2`.
    pub bond_number: f64,
    /// Profile `(r, z)` with `z = 0` at the apex and `z < 0` below it, for drawing.
    pub profile: Vec<(Length, Length)>,
}

/// Result of one shooting from the apex in dimensionless units.
struct Shot {
    x_c: f64,
    z_c: f64,
    volume: f64,
    profile: Vec<(f64, f64)>,
}

/// Shoots from the apex with Bond number `beta` until the tangent angle reaches `theta`.
///
/// The step shrinks like `1 / sqrt(beta)`, the scale of the drop height in apex units.
fn shoot(beta: f64, theta: f64, keep: bool) -> Option<Shot> {
    let rhs = |y: &[f64; 4]| {
        let [x, _z, psi, _v] = *y;
        [
            psi.cos(),
            -psi.sin(),
            2.0 - beta * y[1] - psi.sin() / x,
            x * x * psi.sin(),
        ]
    };
    // Start inside the apex region, whose size is 1 / sqrt(beta) in apex units.
    let s0 = APEX_START / beta.sqrt().max(1.0);
    let y0 = [s0, -0.5 * s0 * s0, s0, 0.0];
    let mut profile = Vec::new();
    let event = |y: &[f64; 4]| y[2] - theta;
    let mut sink = |y: &[f64; 4]| {
        if keep {
            profile.push((y[0], y[1]));
        }
    };
    let step = STEP / beta.sqrt().max(1.0);
    let end = integrate_until(&rhs, y0, step, 40_000_000, event, &mut sink)?;
    Some(Shot {
        x_c: end[0],
        z_c: end[1],
        volume: std::f64::consts::PI * end[3],
        profile,
    })
}

/// Solves the sessile drop of volume `volume` on a flat solid with contact angle `theta`.
///
/// Returns an error for a non-positive volume or a contact angle outside `(0, pi)`.
///
/// Terms: PH-04-019, PH-04-022
pub fn sessile_drop(
    liquid: &Liquid,
    theta: echo_core::units::Dimensionless,
    volume: Volume,
) -> Result<DropShape, CapillaryError> {
    let t = contact_angle_rad(theta)?;
    let v = volume.value();
    if !(v.is_finite() && v > 0.0) {
        return Err(CapillaryError::InvalidInput("drop volume must be positive"));
    }
    let lc = liquid.capillary_length().value();
    let vnd = v / (lc * lc * lc);
    // g(u) = beta^{3/2} Vhat(beta) - vnd with beta = exp(u).
    let g = |u: f64| {
        let beta = u.exp();
        match shoot(beta, t, false) {
            Some(shot) => beta.powf(1.5) * shot.volume - vnd,
            None => -1.0e300,
        }
    };
    // The apex radius grows like exp(R / l_c) for a pool of radius R, so the Bond number spans
    // many decades: 1e200 corresponds to R of about 200 l_c.
    let u = bisect(g, (1e-6_f64).ln(), (1e200_f64).ln(), 1e-12)
        .ok_or(CapillaryError::NoSolution("sessile drop scale"))?;
    let beta = u.exp();
    let shot = shoot(beta, t, true).ok_or(CapillaryError::NoSolution("sessile profile"))?;
    let b = beta.sqrt() * lc;
    Ok(DropShape {
        apex_radius: Length::new(b),
        contact_radius: Length::new(shot.x_c * b),
        height: Length::new(-shot.z_c * b),
        volume: Volume::new(shot.volume * b * b * b),
        bond_number: beta,
        profile: shot
            .profile
            .into_iter()
            .map(|(x, z)| (Length::new(x * b), Length::new(z * b)))
            .collect(),
    })
}
