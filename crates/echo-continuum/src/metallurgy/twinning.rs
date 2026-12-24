//! Twinning deformation: Schmid factor, critical resolved shear stress and the
//! twin shear strain of fcc {111}<112> twinning.
//!
//! Terms: PH-04-033

use echo_core::units::{Dimensionless, Pressure};

use super::{MetallurgyError, Result, positive};

/// Twin shear of fcc {111}<112> twinning, `s = 1/√2`.
///
/// It follows from the geometry: the twinning partial moves the (111) planes by
/// `a√6/6` while the (111) interplanar spacing is `a/√3`, so
/// `s = (a√6/6)/(a/√3) = 1/√2`.
///
/// Terms: PH-04-033
pub const FCC_TWIN_SHEAR: f64 = std::f64::consts::FRAC_1_SQRT_2;

fn unit(v: [f64; 3]) -> Result<[f64; 3]> {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !positive(n) {
        return Err(MetallurgyError::InvalidInput(
            "direction vectors must be non-zero and finite",
        ));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

/// Schmid factor `m = cos φ cos λ` for a plane normal `n`, a direction `d` and
/// a uniaxial load direction `l`.
///
/// The three vectors are normalised internally; the result is non-negative and
/// at most 0.5 for a symmetric slip/twin system.
///
/// Terms: PH-04-033
pub fn schmid_factor(
    plane_normal: [f64; 3],
    direction: [f64; 3],
    load_direction: [f64; 3],
) -> Result<Dimensionless> {
    let n = unit(plane_normal)?;
    let d = unit(direction)?;
    let l = unit(load_direction)?;
    let ln = (l[0] * n[0] + l[1] * n[1] + l[2] * n[2]).abs();
    let ld = (l[0] * d[0] + l[1] * d[1] + l[2] * d[2]).abs();
    Ok(Dimensionless::new(ln * ld))
}

/// Resolved shear stress `τ = m σ` on a twin/slip system (Pa).
///
/// Terms: PH-04-033
pub fn resolved_shear_stress(uniaxial_stress: Pressure, schmid: Dimensionless) -> Result<Pressure> {
    let m = schmid.value();
    if !(0.0..=0.5).contains(&m) {
        return Err(MetallurgyError::OutOfRange(
            "Schmid factor must lie in 0..=0.5",
        ));
    }
    Ok(Pressure::new(uniaxial_stress.value() * m))
}

/// Twinning shear strain `γ = s f` from the twin volume fraction `f` and twin
/// shear `s`.
///
/// Terms: PH-04-033
pub fn twin_shear_strain(fraction: Dimensionless, twin_shear: f64) -> Result<Dimensionless> {
    let f = fraction.value();
    if !(0.0..=1.0).contains(&f) || twin_shear < 0.0 {
        return Err(MetallurgyError::OutOfRange(
            "twin fraction must lie in 0..=1 and twin shear must be non-negative",
        ));
    }
    Ok(Dimensionless::new(twin_shear * f))
}

/// Deformation gradient of a simple shear on a plane with unit normal `n` in
/// the unit direction `d`, `F = I + γ d ⊗ n`.
///
/// For a twin direction lying in the twin plane (`d·n = 0`) this is volume
/// preserving (`det F = 1`).
///
/// Terms: PH-04-033
pub fn twin_deformation_gradient(
    shear: f64,
    plane_normal: [f64; 3],
    direction: [f64; 3],
) -> Result<[[f64; 3]; 3]> {
    let n = unit(plane_normal)?;
    let d = unit(direction)?;
    let mut f = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            f[i][j] = (if i == j { 1.0 } else { 0.0 }) + shear * d[i] * n[j];
        }
    }
    Ok(f)
}

/// Determinant of a 3×3 matrix.
///
/// Terms: PH-04-033
pub fn determinant3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}
