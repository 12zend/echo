//! Electrostatic capacitance of simple ice-crystal shapes.
//!
//! The capacitance `C` is defined so that a conducting sphere of radius `r`
//! has `C = r` (the normalisation used by the diffusion-growth formula of
//! PH-09-016). Analytical solutions for conducting spheroids:
//!
//! - Oblate spheroid (semi-axes `a = b > c`, plate-like):
//!   `C = sqrt(a^2 - c^2) / acos(c / a) = a e / asin(e)`,
//!   with `e = sqrt(1 - (c/a)^2)`. The thin-disk limit is `C -> 2 a / pi`.
//! - Prolate spheroid (semi-axes `a > b = c`, column-like):
//!   `C = sqrt(a^2 - b^2) / acosh(a / b)`,
//!   and the slender-rod limit is `C -> a / ln(2 a / b)`.
//!
//! Both reduce to `C = a` for a sphere. These are classical potential-theory
//! results for a conducting ellipsoid; no fitted coefficients are used.
//!
//! Terms: PH-09-016

use echo_core::units::Length;

use crate::ice::error::{IceError, IceResult, positive};

/// Capacitance of a sphere of radius `radius`: `C = radius`.
///
/// Terms: PH-09-016
pub fn sphere_capacitance(radius: Length) -> IceResult<Length> {
    Ok(Length::new(positive(radius.value(), "radius")?))
}

/// Capacitance of an oblate spheroid with equatorial semi-axis
/// `equatorial_radius` (`a = b`) and polar semi-axis `polar_radius` (`c <= a`).
///
/// `C = a * e / asin(e)`, `e = sqrt((a - c)(a + c)) / a`.
/// The limit `c -> 0` is the thin conducting disk `2 a / pi`.
///
/// Terms: PH-09-016
pub fn oblate_spheroid_capacitance(
    equatorial_radius: Length,
    polar_radius: Length,
) -> IceResult<Length> {
    let a = positive(equatorial_radius.value(), "equatorial_radius")?;
    let c = positive(polar_radius.value(), "polar_radius")?;
    if c > a * (1.0 + 1.0e-15) {
        return Err(IceError::UnsupportedShape(
            "oblate spheroid requires polar_radius <= equatorial_radius",
        ));
    }
    let c_clamped = c.min(a);
    if (a - c_clamped) <= a * 1.0e-15 {
        return Ok(Length::new(a));
    }
    let e = (((a - c_clamped) * (a + c_clamped)).sqrt()) / a;
    // For very small e, e/asin(e) = 1 + e^2/6 + O(e^4); the direct quotient is
    // well conditioned down to e ~ 1e-8, below which use the series.
    let factor = if e < 1.0e-8 {
        1.0 + e * e / 6.0
    } else {
        e / e.asin()
    };
    Ok(Length::new(a * factor))
}

/// Capacitance of a prolate spheroid with axial semi-axis `axial_radius`
/// (`a >= b`) and equatorial semi-axis `equatorial_radius` (`b = c`).
///
/// `C = sqrt(a^2 - b^2) / acosh(a / b)`.
/// The slender-rod limit is `a / ln(2 a / b)`.
///
/// Terms: PH-09-016
pub fn prolate_spheroid_capacitance(
    axial_radius: Length,
    equatorial_radius: Length,
) -> IceResult<Length> {
    let a = positive(axial_radius.value(), "axial_radius")?;
    let b = positive(equatorial_radius.value(), "equatorial_radius")?;
    if b > a * (1.0 + 1.0e-15) {
        return Err(IceError::UnsupportedShape(
            "prolate spheroid requires equatorial_radius <= axial_radius",
        ));
    }
    let b_clamped = b.min(a);
    if (a - b_clamped) <= a * 1.0e-15 {
        return Ok(Length::new(a));
    }
    let root = ((a - b_clamped) * (a + b_clamped)).sqrt();
    // acosh(a / b) = ln((a + sqrt(a^2 - b^2)) / b), stable for slender bodies.
    let acosh = ((a + root) / b_clamped).ln();
    Ok(Length::new(root / acosh))
}

/// Capacitance of a plate-like oblate spheroid. Alias of
/// [`oblate_spheroid_capacitance`] with the semi-axes named by shape.
///
/// Terms: PH-09-016
pub fn plate_capacitance(plate_radius: Length, half_thickness: Length) -> IceResult<Length> {
    oblate_spheroid_capacitance(plate_radius, half_thickness)
}

/// Capacitance of a column-like prolate spheroid. Alias of
/// [`prolate_spheroid_capacitance`] with the semi-axes named by shape.
///
/// Terms: PH-09-016
pub fn column_capacitance(half_length: Length, column_radius: Length) -> IceResult<Length> {
    prolate_spheroid_capacitance(half_length, column_radius)
}

/// Capacitance of a spheroid whose symmetry axis is `axial_radius` and whose
/// perpendicular semi-axis is `equatorial_radius`.
///
/// Chooses the oblate branch when `axial_radius <= equatorial_radius` and the
/// prolate branch otherwise. Equal axes give a sphere.
///
/// Terms: PH-09-016
pub fn spheroid_capacitance(axial_radius: Length, equatorial_radius: Length) -> IceResult<Length> {
    let a = positive(axial_radius.value(), "axial_radius")?;
    let b = positive(equatorial_radius.value(), "equatorial_radius")?;
    if a <= b {
        oblate_spheroid_capacitance(equatorial_radius, axial_radius)
    } else {
        prolate_spheroid_capacitance(axial_radius, equatorial_radius)
    }
}
