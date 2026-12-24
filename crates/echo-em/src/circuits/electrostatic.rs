//! Electrostatic induction by a point charge above a grounded conducting plane
//! (method of images).
//!
//! A point charge `q` at height `d` induces on the plane the surface charge
//! `σ(r) = −q d / (2π (r² + d²)^{3/2})`, where `r` is the distance from the
//! foot of the perpendicular. The image charge `−q` at depth `d` gives the attraction
//! `F = q²/(4πε₀ (2d)²)`. The induced charge in total is `−q`.
//!
//! Constants: `ε₀` from `crate::plasma::constants` (CODATA 2022).
//!
//! Terms: PH-07-004

use core::f64::consts::PI;

use echo_core::units::{ElectricCharge, Force, Length};

use super::{CircuitError, SurfaceChargeDensity};
use crate::plasma::constants::EPSILON_0;

/// Induced surface charge density at radius `r` on a grounded plane, for a point
/// charge `q` at height `d`.
///
/// Terms: PH-07-004
pub fn induced_surface_charge(
    q: ElectricCharge<f64>,
    d: Length<f64>,
    r: Length<f64>,
) -> Result<SurfaceChargeDensity<f64>, CircuitError> {
    let (q, d, r) = (q.value(), d.value(), r.value());
    if !(d > 0.0 && d.is_finite() && r >= 0.0 && r.is_finite() && q.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "height must be positive; radius and charge finite",
        ));
    }
    Ok(SurfaceChargeDensity::new(
        -q * d / (2.0 * PI * (r * r + d * d).powf(1.5)),
    ))
}

/// Attraction between the point charge and the grounded plane, `q²/(4πε₀(2d)²)`.
///
/// Terms: PH-07-004
pub fn image_force(q: ElectricCharge<f64>, d: Length<f64>) -> Result<Force<f64>, CircuitError> {
    let (q, d) = (q.value(), d.value());
    if !(d > 0.0 && d.is_finite() && q.is_finite()) {
        return Err(CircuitError::InvalidParameter(
            "height must be positive; charge finite",
        ));
    }
    Ok(Force::new(
        q * q / (4.0 * PI * EPSILON_0 * (2.0 * d) * (2.0 * d)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centre_value_and_force_for_one_nanocoulomb_at_ten_centimetres() {
        let q = ElectricCharge::new(1e-9);
        let d = Length::new(0.1);
        let sigma0 = induced_surface_charge(q, d, Length::new(0.0))
            .unwrap()
            .value();
        assert!((sigma0 + 1.591_549e-8).abs() < 1e-13, "σ(0) = {sigma0}");
        let f = image_force(q, d).unwrap().value();
        assert!((f - 2.2468e-7).abs() < 1e-11, "F = {f}");
    }
}
