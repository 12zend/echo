//! Skin deformation and wrinkles (PH-15-042): thin-film buckling wavelength
//! from a numerical minimisation of the wrinkling energy, and the T0 strain
//! sign criterion.
//!
//! The dimensionless wrinkling energy of a sinusoidal mode with q = k h is
//! `F(q) = q^2 / 12 + (E_s / (2 E_f)) / q`. Its minimum satisfies
//! `q^3 = 3 E_s / E_f`, giving `lambda = 2 pi h (E_f / (3 E_s))^(1/3)`
//! (Stafford et al. 2004 thin-film buckling form; original paper not opened:
//! 未照合). The model finds q by golden-section minimisation, not by the
//! closed-form wavelength.
//!
//! Terms: PH-15-042

use echo_core::units::{Length, Pressure};

/// Thin-film buckling wavelength in metres, obtained by minimising the
/// dimensionless wrinkling energy numerically.
///
/// Requires positive thickness and elastic moduli.
///
/// Terms: PH-15-042
pub fn wrinkle_wavelength(
    film_thickness: Length,
    film_modulus: Pressure,
    substrate_modulus: Pressure,
) -> Result<Length, &'static str> {
    let h = film_thickness.value();
    let e_f = film_modulus.value();
    let e_s = substrate_modulus.value();
    if !(h > 0.0 && e_f > 0.0 && e_s > 0.0) {
        return Err("thickness and elastic moduli must be positive");
    }
    let ratio = e_s / e_f;
    let energy = |q: f64| q * q / 12.0 + ratio / (2.0 * q);
    // Bracket q* around (3 ratio)^(1/3) with a wide margin, then run
    // golden-section search on the convex positive branch.
    let q0 = (3.0 * ratio).cbrt();
    let (mut a, mut b) = (q0 * 0.05, q0 * 20.0);
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    for _ in 0..120 {
        if energy(c) < energy(d) {
            b = d;
            d = c;
            c = b - phi * (b - a);
        } else {
            a = c;
            c = d;
            d = a + phi * (b - a);
        }
    }
    let q = 0.5 * (a + b);
    let k = q / h;
    Ok(Length::new(2.0 * std::f64::consts::PI / k))
}

/// T0 wrinkle criterion: a groove appears when the principal strain is
/// compressive (`strain < 0`).
///
/// Terms: PH-15-042
pub fn wrinkle_present(principal_strain: f64) -> bool {
    principal_strain < 0.0
}

/// Wrinkle groove depth scale used for shading: proportional to compressive
/// strain magnitude and skin tension-line strength.
///
/// Terms: PH-15-042
pub fn groove_depth_fraction(
    principal_strain: f64,
    tension_scale: f64,
    thickness: Length,
) -> Length {
    let compression = (-principal_strain).max(0.0);
    Length::new(0.25 * compression * tension_scale.max(0.0) * thickness.value())
}
