//! Two-dimensional meniscus at a vertical wall.
//!
//! The first integral of the 2-D Laplace equation with the bath at `z = 0` far away is
//! `cos psi = 1 - z^2 / (2 l_c^2)` (psi: tangent angle from horizontal). The wall
//! condition `cos psi_w = sin theta` then gives the height at the wall:
//! `h_w = sign(cos theta) * l_c * sqrt(2 (1 - sin theta))`.
//! Reference: de Gennes, Brochard-Wyart & Quéré, *Capillarity and Wetting Phenomena*
//! (Springer, 2004), the wall meniscus section (bibliographic detail unverified here).
//!
//! Terms: PH-04-020, PH-04-022

use super::{CapillaryError, Liquid, contact_angle_rad};
use echo_core::units::{Dimensionless, Length};

/// Height of the meniscus at a vertical wall above the flat bath (positive: wetting).
///
/// Valid for any liquid in the limit of a flat bath far from the wall. Returns a
/// negative height for `theta > pi/2`.
///
/// Terms: PH-04-020, PH-04-022
pub fn wall_height(liquid: &Liquid, theta: Dimensionless) -> Result<Length, CapillaryError> {
    let t = contact_angle_rad(theta)?;
    let lc = liquid.capillary_length().value();
    let magnitude = lc * (2.0 * (1.0 - t.sin())).sqrt();
    Ok(Length::new(if t.cos() >= 0.0 {
        magnitude
    } else {
        -magnitude
    }))
}
