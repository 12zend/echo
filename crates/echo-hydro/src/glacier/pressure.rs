//! Sea-ice internal pressure (Hibler strength) and contact force.
//!
//! Hibler (1979, *J. Phys. Oceanogr.* 9; the text and equation number are
//! unverified here) gives the maximum compressive internal stress per unit length
//! as `P = P* h exp(-C (1 - A))`, where `h` is ice thickness, `A` is ice
//! concentration in `[0, 1]`, and `P*`, `C` are empirical constants passed as
//! arguments (`P*` about `2.75e4 N m^-2`, `C` about 20 for Arctic sea ice).
//!
//! The T0 upper bound is `F = sigma_c * A_contact`, with the compressive strength
//! `sigma_c` passed as an argument (no verified default is given in the card).
//!
//! Terms: PH-10-014

use echo_core::units::{Area, Density, Dim, Dimensionless, Force, Length, Pressure, Quantity};
use typenum::{N2, P1, Z0};

use super::GlacierError;

/// Internal stress per unit length, units N m^-1 = kg s^-2.
///
/// Terms: PH-10-014
pub type ForcePerLength<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Hibler ice strength `P = P* h exp(-C (1 - A))` in N m^-1.
///
/// `concentration` must lie in `[0, 1]`; `thickness` must be non-negative.
/// Errors otherwise.
///
/// Terms: PH-10-014
pub fn hibler_strength(
    p_star: Pressure<f64>,
    c: Dimensionless<f64>,
    thickness: Length<f64>,
    concentration: Dimensionless<f64>,
) -> Result<ForcePerLength<f64>, GlacierError> {
    let pstar = p_star.value();
    let c_val = c.value();
    let h = thickness.value();
    let a = concentration.value();
    if !pstar.is_finite()
        || pstar < 0.0
        || !c_val.is_finite()
        || c_val < 0.0
        || !h.is_finite()
        || h < 0.0
        || !a.is_finite()
        || !(0.0..=1.0).contains(&a)
    {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(ForcePerLength::new(pstar * h * (-c_val * (1.0 - a)).exp()))
}

/// T0 contact force upper bound `F = sigma_c * A_contact`.
///
/// Errors if either argument is negative or non-finite.
///
/// Terms: PH-10-014
pub fn contact_force(
    compressive_strength: Pressure<f64>,
    contact_area: Area<f64>,
) -> Result<Force<f64>, GlacierError> {
    let sigma = compressive_strength.value();
    let area = contact_area.value();
    if !sigma.is_finite() || sigma < 0.0 || !area.is_finite() || area < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Force::new(sigma * area))
}

/// Hydrostatic pressure `p = rho g z` at depth `z` below the water surface.
///
/// Included for checking the pressure exerted on a structure by a water column.
///
/// Terms: PH-10-014
pub fn hydrostatic_pressure(
    density: Density<f64>,
    gravity: echo_core::units::Acceleration<f64>,
    depth: Length<f64>,
) -> Result<Pressure<f64>, GlacierError> {
    let rho = density.value();
    let g = gravity.value();
    let z = depth.value();
    if !rho.is_finite() || rho < 0.0 || !g.is_finite() || g < 0.0 || !z.is_finite() || z < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    Ok(Pressure::new(rho * g * z))
}
