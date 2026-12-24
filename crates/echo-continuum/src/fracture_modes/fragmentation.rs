//! Cleavage fracture and comminution (`PH-04-049`, `PH-04-050`).
//!
//! Terms: PH-04-049 PH-04-050

use echo_core::units::{Dimensionless, Length, Pressure};

use super::{FractureEnergy, FractureError, Result};

fn effective_modulus(youngs: Pressure, poisson: Dimensionless, plane_strain: bool) -> Result<f64> {
    let e = youngs.value();
    let nu = poisson.value();
    if e <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "Young's modulus must be positive",
        ));
    }
    if !(-1.0 < nu && nu < 0.5) {
        return Err(FractureError::OutOfRange(
            "Poisson's ratio must lie in (-1, 0.5)",
        ));
    }
    Ok(if plane_strain { e / (1.0 - nu * nu) } else { e })
}

/// Griffith cleavage stress for a through crack of half-length `a`:
/// `σ_f = √(2 E′ γ_s / (π a))` with `E′ = E` (plane stress) or
/// `E′ = E / (1 − ν²)` (plane strain).
///
/// `surface_energy` is the surface energy per new face `γ_s` (J m⁻²).
///
/// Terms: PH-04-049
pub fn griffith_stress(
    youngs: Pressure,
    poisson: Dimensionless,
    surface_energy: FractureEnergy,
    half_crack: Length,
    plane_strain: bool,
) -> Result<Pressure> {
    let a = half_crack.value();
    if a <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "crack half-length must be positive",
        ));
    }
    let e_eff = effective_modulus(youngs, poisson, plane_strain)?;
    let gamma = surface_energy.value();
    let sigma = (2.0 * e_eff * gamma / (std::f64::consts::PI * a)).sqrt();
    if !sigma.is_finite() {
        return Err(FractureError::InvalidParameter(
            "Griffith stress is not finite",
        ));
    }
    Ok(Pressure::new(sigma))
}

/// Energy release rate of a centre crack under remote tension
/// `G = σ² π a / E′` (equivalently `K_I² / E′`).
///
/// Terms: PH-04-049
pub fn griffith_energy_release(
    stress: Pressure,
    half_crack: Length,
    youngs: Pressure,
    poisson: Dimensionless,
    plane_strain: bool,
) -> Result<FractureEnergy> {
    let a = half_crack.value();
    if a <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "crack half-length must be positive",
        ));
    }
    let sigma = stress.value();
    if sigma <= 0.0 {
        return Err(FractureError::OutOfRange(
            "energy release under tension requires positive stress",
        ));
    }
    let e_eff = effective_modulus(youngs, poisson, plane_strain)?;
    let g = sigma * sigma * std::f64::consts::PI * a / e_eff;
    FractureEnergy::new(g)
}

/// Selects the cleavage plane with the smallest surface energy; returns its index.
///
/// Terms: PH-04-049
pub fn preferred_cleavage_plane(surface_energies: &[FractureEnergy]) -> Result<usize> {
    if surface_energies.is_empty() {
        return Err(FractureError::InvalidParameter(
            "need at least one cleavage plane",
        ));
    }
    let mut best = 0usize;
    let mut value = surface_energies[0].value();
    for (i, e) in surface_energies.iter().enumerate().skip(1) {
        if e.value() < value {
            best = i;
            value = e.value();
        }
    }
    Ok(best)
}

/// Cubic-symmetry anisotropic cleavage surface energy:
/// `γ(n) = γ_0 [1 + a (1 − (n_x⁴ + n_y⁴ + n_z⁴))]`
/// for a unit normal `n` (axes are the {100} directions; `a >= 0` raises the
/// energy away from {100}).
///
/// Terms: PH-04-049
pub fn cubic_cleavage_energy(
    base: FractureEnergy,
    anisotropy: Dimensionless,
    normal: [f64; 3],
) -> Result<FractureEnergy> {
    let a = anisotropy.value();
    if a < 0.0 || !a.is_finite() {
        return Err(FractureError::InvalidParameter(
            "anisotropy must be finite and non-negative",
        ));
    }
    let norm = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(FractureError::InvalidParameter(
            "normal must have non-zero finite length",
        ));
    }
    let n = normal.map(|v| v / norm);
    let sum4 = n[0].powi(4) + n[1].powi(4) + n[2].powi(4);
    FractureEnergy::new(base.value() * (1.0 + a * (1.0 - sum4)))
}

/// Rosin–Rammler cumulative mass fraction below size `x`:
/// `F(x) = 1 − exp(−(x / x_c)^n)`.
///
/// `characteristic` is `x_c` (m), `exponent` is `n` (dimensionless, > 0).
///
/// Terms: PH-04-050
pub fn rosin_rammler_cdf(
    size: Length,
    characteristic: Length,
    exponent: Dimensionless,
) -> Result<Dimensionless> {
    let x = size.value();
    let xc = characteristic.value();
    let n = exponent.value();
    if x < 0.0 || !x.is_finite() {
        return Err(FractureError::InvalidParameter(
            "fragment size must be finite and non-negative",
        ));
    }
    if xc <= 0.0 || n <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "characteristic size and exponent must be positive",
        ));
    }
    let t = (x / xc).powf(n);
    Ok(Dimensionless::new(-(-t).exp_m1()))
}

/// Inverse of [`rosin_rammler_cdf`]:
/// `x(u) = x_c (−ln(1 − u))^{1/n}` for `u` in `[0, 1)`.
///
/// Terms: PH-04-050
pub fn rosin_rammler_quantile(
    probability: Dimensionless,
    characteristic: Length,
    exponent: Dimensionless,
) -> Result<Length> {
    let u = probability.value();
    let xc = characteristic.value();
    let n = exponent.value();
    if !(0.0..1.0).contains(&u) {
        return Err(FractureError::OutOfRange("probability must lie in [0, 1)"));
    }
    if xc <= 0.0 || n <= 0.0 {
        return Err(FractureError::InvalidParameter(
            "characteristic size and exponent must be positive",
        ));
    }
    if u == 0.0 {
        return Ok(Length::new(0.0));
    }
    let x = xc * (-(1.0 - u).ln()).powf(1.0 / n);
    if !x.is_finite() {
        return Err(FractureError::OutOfRange("quantile overflowed"));
    }
    Ok(Length::new(x))
}

/// Bond's law for the specific energy of comminution in SI units:
/// `E = 0.01 W_i (1/√P − 1/√F)` J kg⁻¹,
/// where `work_index` is `W_i` in J kg⁻¹, `feed_80` is the 80 % passing size
/// `F` (m) before crushing and `product_80` is `P` (m) after crushing.
///
/// The conventional formula `E[kWh/t] = 10 W_i[kWh/t](1/√P_µm − 1/√F_µm)`
/// gives the same result after unit conversion (10 × 10⁻³ / 10⁻³ ... see doc
/// and the lab check).
///
/// Terms: PH-04-050
pub fn bond_specific_energy(
    work_index_j_per_kg: f64,
    feed_80: Length,
    product_80: Length,
) -> Result<f64> {
    let w = work_index_j_per_kg;
    let f = feed_80.value();
    let p = product_80.value();
    if !(w > 0.0 && w.is_finite()) {
        return Err(FractureError::InvalidParameter(
            "work index must be positive",
        ));
    }
    if !(f > 0.0 && p > 0.0) {
        return Err(FractureError::InvalidParameter(
            "feed and product sizes must be positive",
        ));
    }
    if p >= f {
        return Err(FractureError::OutOfRange(
            "product 80 % size must be smaller than feed size",
        ));
    }
    Ok(0.01 * w * (1.0 / p.sqrt() - 1.0 / f.sqrt()))
}
