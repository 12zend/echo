//! Martensite transformation: Koistinen–Marburger fraction and the lattice
//! (Bain) transformation stretches with the resulting volume change.
//!
//! Terms: PH-04-039

use echo_core::units::{Dimensionless, Length, Temperature};

use super::{MetallurgyError, Result, positive};

/// Martensite volume fraction `f_M = 1 − exp(−α (M_s − T))` for `T < M_s`,
/// zero for `T ≥ M_s`.
///
/// `alpha` is in K^-1.
///
/// Terms: PH-04-039
pub fn koistinen_marburger_fraction(
    temperature: Temperature,
    ms: Temperature,
    alpha: f64,
) -> Result<Dimensionless> {
    if !positive(alpha) {
        return Err(MetallurgyError::InvalidInput(
            "Koistinen–Marburger α must be positive",
        ));
    }
    let t = temperature.value();
    let ms = ms.value();
    if !(positive(t) && positive(ms)) {
        return Err(MetallurgyError::OutOfRange(
            "temperatures must be positive absolute temperatures",
        ));
    }
    if t >= ms {
        return Ok(Dimensionless::new(0.0));
    }
    let f = 1.0 - (-alpha * (ms - t)).exp();
    Ok(Dimensionless::new(f.clamp(0.0, 1.0)))
}

/// Bain transformation stretches from fcc austenite (`a_fcc`) to bct martensite
/// (`a_bct`, `c_bct`): `[√2 a_bct/a_fcc, √2 a_bct/a_fcc, c_bct/a_fcc]`.
///
/// Their product equals the atomic volume ratio `2 a_bct² c_bct / a_fcc³`.
///
/// Terms: PH-04-039
pub fn bain_stretches(
    austenite_a: Length,
    martensite_a: Length,
    martensite_c: Length,
) -> Result<[Dimensionless; 3]> {
    let ag = austenite_a.value();
    let am = martensite_a.value();
    let cm = martensite_c.value();
    if !(positive(ag) && positive(am) && positive(cm)) {
        return Err(MetallurgyError::InvalidInput(
            "lattice parameters must be positive",
        ));
    }
    let transverse = std::f64::consts::SQRT_2 * am / ag;
    Ok([
        Dimensionless::new(transverse),
        Dimensionless::new(transverse),
        Dimensionless::new(cm / ag),
    ])
}

/// Deformation gradient of the transformation at martensite fraction `fraction`
/// (linear mixture in the Bain principal axes), `F = diag(1 + f (λ_i − 1))`.
///
/// Terms: PH-04-039
pub fn transformation_deformation_gradient(
    fraction: Dimensionless,
    stretches: [Dimensionless; 3],
) -> Result<[[f64; 3]; 3]> {
    let f = fraction.value();
    if !(0.0..=1.0).contains(&f) {
        return Err(MetallurgyError::OutOfRange(
            "martensite fraction must lie in 0..=1",
        ));
    }
    let mut m = [[0.0; 3]; 3];
    for (i, stretch) in stretches.iter().enumerate() {
        m[i][i] = 1.0 + f * (stretch.value() - 1.0);
    }
    Ok(m)
}

/// Determinant of a 3×3 matrix.
///
/// Terms: PH-04-039
pub fn determinant(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Volume change `det F − 1` of the transformation at `fraction` (dimensionless).
///
/// Terms: PH-04-039
pub fn transformation_volume_change(
    fraction: Dimensionless,
    stretches: [Dimensionless; 3],
) -> Result<Dimensionless> {
    let f = transformation_deformation_gradient(fraction, stretches)?;
    Ok(Dimensionless::new(determinant(&f) - 1.0))
}
