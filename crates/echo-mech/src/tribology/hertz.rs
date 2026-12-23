//! Hertz contact between elastic bodies: sphere on plane, sphere on sphere, and
//! cylinder on plane (line contact). Only the frictionless normal contact is solved.
//!
//! Notation (card PH-25-002, section 2):
//!
//! - `1/E* = Σ (1 − ν_i²)/E_i` (Johnson's reduced modulus; no factor 2).
//! - `1/R = Σ 1/R_i` (reduced radius; a plane has `R_i = ∞`).
//! - Point contact: `a³ = 3 F R / (4 E*)`, `p₀ = 3F / (2π a²)`, `δ = a² / R`.
//! - Line contact: `b² = 4 w′ R / (π E*)`, `p₀ = 2 w′ / (π b)`, with `w′ = F/L`.
//!
//! Independent checks used by the tests (`tests/tribology_hertz.rs`): the force
//! equilibrium `∫ p dA = F`, the Boussinesq superposition of the pressure for the
//! centre displacement `π p₀ a / (2E*)` per body, and the stated numbers of the card.
//!
//! Limits: frictionless, isotropic, linear elastic, half-space approximation
//! (`a` small compared with the bodies). Elliptic contact and the subsurface stress
//! field are not implemented here.
//!
//! Terms: PH-25-002

use echo_core::units::{Dim, Force, Length, Pressure, Quantity};
use typenum::consts::{N2, P1, Z0};

/// Force per unit length `w′` (N m⁻¹) of a line contact.
pub type LinearLoad<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors for invalid Hertz inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HertzError {
    /// A quantity that must be strictly positive was zero, negative or not finite.
    NonPositive(&'static str),
    /// Poisson's ratio outside the range where the half-space model is defined (−1, 0.5).
    PoissonOutOfRange,
}

/// Elastic material of one body in a contact. The unit of `youngs_modulus` is Pa.
///
/// Values are supplied by the caller (material data, `data/materials/`). Terms: PH-25-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElasticBody {
    /// Young's modulus `E` (Pa).
    pub youngs_modulus: Pressure,
    /// Poisson's ratio `ν` (dimensionless).
    pub poisson_ratio: f64,
}

/// Result of a point (sphere) Hertz contact. Terms: PH-25-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphereContact {
    /// Contact radius `a`.
    pub contact_radius: Length,
    /// Maximum (centre) contact pressure `p₀`.
    pub max_pressure: Pressure,
    /// Mean contact pressure `p_m = F / (π a²)`.
    pub mean_pressure: Pressure,
    /// Approach `δ = a² / R` of the two distant points.
    pub approach: Length,
    /// Reduced modulus `E*` used for this contact.
    pub reduced_modulus: Pressure,
    /// Reduced radius `R` used for this contact.
    pub reduced_radius: Length,
}

/// Result of a line (cylinder) Hertz contact. Terms: PH-25-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LineContact {
    /// Half width `b` of the contact strip.
    pub half_width: Length,
    /// Maximum contact pressure `p₀ = 2w′/(πb)`.
    pub max_pressure: Pressure,
    /// Reduced modulus `E*` used for this contact.
    pub reduced_modulus: Pressure,
    /// Reduced radius `R` used for this contact.
    pub reduced_radius: Length,
}

fn check_positive(value: f64, name: &'static str) -> Result<(), HertzError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(HertzError::NonPositive(name))
    }
}

fn check_body(body: &ElasticBody) -> Result<(), HertzError> {
    check_positive(body.youngs_modulus.value(), "youngs_modulus")?;
    let nu = body.poisson_ratio;
    if !(nu.is_finite() && nu > -1.0 && nu < 0.5) {
        return Err(HertzError::PoissonOutOfRange);
    }
    Ok(())
}

/// Reduced modulus `E*` of two bodies: `1/E* = Σ (1 − ν_i²)/E_i`. Terms: PH-25-002
pub fn reduced_modulus(bodies: [ElasticBody; 2]) -> Result<Pressure, HertzError> {
    bodies.iter().try_for_each(check_body)?;
    let inverse: f64 = bodies
        .iter()
        .map(|b| (1.0 - b.poisson_ratio * b.poisson_ratio) / b.youngs_modulus.value())
        .sum();
    Ok(Pressure::new(1.0 / inverse))
}

/// Reduced radius `R` with `1/R = 1/R₁ + 1/R₂`. Terms: PH-25-002
pub fn reduced_radius(r1: Length, r2: Length) -> Result<Length, HertzError> {
    check_positive(r1.value(), "radius_1")?;
    check_positive(r2.value(), "radius_2")?;
    Ok(Length::new(
        r1.value() * r2.value() / (r1.value() + r2.value()),
    ))
}

/// Sphere (radius `radius`) pressed on a flat plane with the force `force`.
///
/// `a = (3FR/(4E*))^(1/3)`, `p₀ = 3F/(2πa²)`, `δ = a²/R`. Terms: PH-25-002
pub fn sphere_on_plane(
    force: Force,
    radius: Length,
    bodies: [ElasticBody; 2],
) -> Result<SphereContact, HertzError> {
    let e_star = reduced_modulus(bodies)?;
    sphere_contact(force, radius, e_star)
}

/// Two spheres (radii `r1`, `r2`) pressed together with force `force`.
/// The reduced radius is `R = r1 r2 / (r1 + r2)`. Terms: PH-25-002
pub fn sphere_on_sphere(
    force: Force,
    r1: Length,
    body1: ElasticBody,
    r2: Length,
    body2: ElasticBody,
) -> Result<SphereContact, HertzError> {
    let e_star = reduced_modulus([body1, body2])?;
    let r_eff = reduced_radius(r1, r2)?;
    sphere_contact(force, r_eff, e_star)
}

fn sphere_contact(
    force: Force,
    reduced_radius: Length,
    e_star: Pressure,
) -> Result<SphereContact, HertzError> {
    check_positive(force.value(), "force")?;
    let f = force.value();
    let r = reduced_radius.value();
    let es = e_star.value();
    let a = (3.0 * f * r / (4.0 * es)).cbrt();
    let area = std::f64::consts::PI * a * a;
    Ok(SphereContact {
        contact_radius: Length::new(a),
        max_pressure: Pressure::new(3.0 * f / (2.0 * area)),
        mean_pressure: Pressure::new(f / area),
        approach: Length::new(a * a / r),
        reduced_modulus: e_star,
        reduced_radius,
    })
}

/// Line contact of a cylinder (radius `radius`) on a plane, with load per unit length
/// `w_per_length` (`w′ = F/L`).
///
/// `b = sqrt(4 w′ R / (π E*))`, `p₀ = 2 w′ / (π b)`. Terms: PH-25-002
pub fn line_contact(
    w_per_length: LinearLoad,
    radius: Length,
    bodies: [ElasticBody; 2],
) -> Result<LineContact, HertzError> {
    check_positive(w_per_length.value(), "w_per_length")?;
    check_positive(radius.value(), "radius")?;
    let e_star = reduced_modulus(bodies)?;
    let w = w_per_length.value();
    let r = radius.value();
    let es = e_star.value();
    let b = (4.0 * w * r / (std::f64::consts::PI * es)).sqrt();
    Ok(LineContact {
        half_width: Length::new(b),
        max_pressure: Pressure::new(2.0 * w / (std::f64::consts::PI * b)),
        reduced_modulus: e_star,
        reduced_radius: radius,
    })
}

/// Result of an elliptical Hertz contact.
///
/// Terms: PH-25-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EllipticContact {
    /// Semi-axis of the contact ellipse along x.
    pub semi_axis_x: Length,
    /// Semi-axis of the contact ellipse along y.
    pub semi_axis_y: Length,
    /// Largest pressure, `3 F / (2 π a_x a_y)`, at the centre.
    pub max_pressure: Pressure,
    /// Approach of distant points.
    pub approach: Length,
    /// Reduced modulus E*.
    pub reduced_modulus: Pressure,
}

/// `(K(m), S)` for the parameter `m = e²`, with `S = (K − E) / K`, by the arithmetic–geometric
/// mean. `S` is summed directly, so `K − E` keeps its accuracy as `m → 0`.
fn elliptic_k_and_s(m: f64) -> (f64, f64) {
    let (mut a, mut g) = (1.0_f64, (1.0 - m).sqrt());
    let (mut s, mut weight) = (0.5 * m, 0.5_f64);
    // The gap c shrinks quadratically, so after c < 1e-9 a the rest is below rounding.
    for _ in 0..40 {
        let c = 0.5 * (a - g);
        (a, g) = (0.5 * (a + g), (a * g).sqrt());
        weight *= 2.0;
        s += weight * c * c;
        if c.abs() < 1e-9 * a {
            break;
        }
    }
    (std::f64::consts::PI / (2.0 * a), s)
}

/// Contact of two bodies whose undeformed gap is `x²/(2 R_x) + y²/(2 R_y)`, with `R_x`, `R_y` the
/// relative radii of curvature (`1/R = 1/R₁ + 1/R₂` in each direction, principal axes aligned).
///
/// The pressure `p₀ √(1 − x²/a² − y²/b²)` on an ellipse (long semi-axis `a`, `e² = 1 − b²/a²`)
/// sinks an elastic half-space by `(p₀ b / E*) [K − (x²/a²) (K − E)/e² − (y²/a²) (E a²/b² − K)/e²]`
/// (the potential of an ellipsoidal density; the tests check it against the direct Boussinesq
/// integral of the pressure, also off the axes). Matching the two quadratic terms with the gap
/// gives the eccentricity from `R_x/R_y`, and then the size from the force.
///
/// # Errors
/// Non-positive force or radii, or an elastic constant out of range.
///
/// Terms: PH-25-002
pub fn elliptic_contact(
    force: Force,
    radius_x: Length,
    radius_y: Length,
    bodies: [ElasticBody; 2],
) -> Result<EllipticContact, HertzError> {
    check_positive(force.value(), "force")?;
    check_positive(radius_x.value(), "radius_x")?;
    check_positive(radius_y.value(), "radius_y")?;
    let e_star = reduced_modulus(bodies)?;
    let (rx, ry) = (radius_x.value(), radius_y.value());
    // The long axis lies along the direction of the larger radius.
    let (long, short) = (rx.max(ry), rx.min(ry));
    let ratio = long / short;
    // Curvature ratio as a function of k = b/a: increasing from 1 as k falls from 1 to 0.
    let curvature_ratio = |k: f64| {
        let m = (1.0 - k) * (1.0 + k);
        if m <= 0.0 {
            return 1.0;
        }
        let (_, s) = elliptic_k_and_s(m);
        (m - s) / (k * k * s)
    };
    // Bisection in ln k. For a slender ellipse k falls more slowly than 1/ratio.
    let (mut lo, mut hi) = (-(ratio.ln() + 1.0), 0.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if curvature_ratio(mid.exp()) > ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let k = (0.5 * (lo + hi)).exp();
    let m = (1.0 - k) * (1.0 + k);
    let (big_k, s_over_m) = if m > 0.0 {
        let (big_k, s) = elliptic_k_and_s(m);
        (big_k, s / m)
    } else {
        (std::f64::consts::FRAC_PI_2, 0.5)
    };
    let (f, es) = (force.value(), e_star.value());
    let a = (3.0 * f * big_k * s_over_m * long / (std::f64::consts::PI * es)).cbrt();
    let b = k * a;
    let (ax, ay) = if rx >= ry { (a, b) } else { (b, a) };
    Ok(EllipticContact {
        semi_axis_x: Length::new(ax),
        semi_axis_y: Length::new(ay),
        max_pressure: Pressure::new(3.0 * f / (2.0 * std::f64::consts::PI * a * b)),
        approach: Length::new(3.0 * f * big_k / (2.0 * std::f64::consts::PI * es * a)),
        reduced_modulus: e_star,
    })
}
