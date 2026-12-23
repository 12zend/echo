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
