//! Circular membrane (drumhead): mode frequencies and a polar finite-volume eigen solver.
//!
//! The frequency of the mode with azimuthal order `m` and radial order `n` is
//! f_{mn} = j_{mn} c_m / (2π a), where c_m = sqrt(T / σ) and j_{mn} is the n-th positive zero
//! of the Bessel function J_m. The table below is for the 3 lowest zeros of J_0, the 2 lowest of
//! J_1 and the lowest of J_2; the tests recompute them from the power series of J_m.
//! Values from Abramowitz & Stegun (1964), Table 9.5, not checked against the printed table (unverified).
//!
//! Terms: PH-17-036

use std::f64::consts::PI;

use echo_core::units::{Frequency, Length};

use super::linalg::tridiagonal_eigenvalue;
use super::{AreaDensity, TensionPerLength};

/// Positive zeros j_{m,n} of J_m, n = 1, 2, … (table; see the module note).
///
/// Returns `None` outside the tabulated range.
/// Terms: PH-17-036
pub fn bessel_zero(m: u32, n: u32) -> Option<f64> {
    match (m, n) {
        (0, 1) => Some(2.404_825_557_695_773),
        (0, 2) => Some(5.520_078_110_286_311),
        (0, 3) => Some(8.653_727_912_911_013),
        (1, 1) => Some(3.831_705_970_207_512),
        (1, 2) => Some(7.015_586_669_815_619),
        (2, 1) => Some(5.135_622_301_840_683),
        _ => None,
    }
}

/// Speed of transverse waves on the membrane, c_m = sqrt(T / σ).
///
/// Terms: PH-17-036
pub fn wave_speed(tension: TensionPerLength, areal: AreaDensity) -> f64 {
    (tension.value() / areal.value()).sqrt()
}

/// Frequency of a mode with Bessel zero `zero` (= j_{mn}), f = j c_m / (2π a).
///
/// Terms: PH-17-036
pub fn mode_frequency(
    radius: Length,
    tension: TensionPerLength,
    areal: AreaDensity,
    zero: f64,
) -> Frequency {
    let c = wave_speed(tension, areal);
    Frequency::new(zero * c / (2.0 * PI * radius.value()))
}

/// Dimensionless eigenvalue estimates a·√λ for the Dirichlet Laplacian on a disk of radius `a`,
/// for azimuthal order `m`, computed with a polar finite-volume discretization.
///
/// Cells are cell-centred in r with N = `cells` intervals, and the outer boundary is at r = a
/// with w = 0. The operator is −(1/r) d/dr (r dw/dr) + m²/r² w. The matrix is symmetric in the
/// weighted form A w = λ R w with R = diag(r_i). The result is the `count` smallest values of
/// a·√λ, which approach j_{m,n} with second-order accuracy in 1/cells.
///
/// Terms: PH-17-036
pub fn polar_eigen_estimates(m: u32, cells: usize, count: usize) -> Vec<f64> {
    assert!(cells >= 4, "need at least 4 cells");
    let n = cells;
    let h = 1.0 / n as f64; // radius a = 1
    // Radius of cell i (0-based index i ↔ i+1 in the derivation): (i + 1/2) h.
    let r_cell: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * h).collect();
    // Face k lies at radius k h between cell k-1 and cell k (k = 0 is the axis, k = n is the rim).
    let face = |k: usize| k as f64 * h;
    let m2 = f64::from(m) * f64::from(m);
    let mut diag = vec![0.0; n];
    let mut off = vec![0.0; n.saturating_sub(1)];
    for i in 0..n {
        let inner = face(i);
        let outer = face(i + 1);
        // Rim face: distance h/2 from the last cell centre, so its coefficient is doubled.
        let outer_coef = if i + 1 == n {
            2.0 * outer / (h * h)
        } else {
            outer / (h * h)
        };
        diag[i] = (inner / (h * h)) + outer_coef + m2 / r_cell[i];
    }
    // Symmetric form C = R^{-1/2} A R^{-1/2}: the diagonal is divided by R_i.
    let c_diag: Vec<f64> = diag.iter().zip(&r_cell).map(|(d, r)| d / r).collect();
    for i in 0..n.saturating_sub(1) {
        let coupling = -face(i + 1) / (h * h);
        off[i] = coupling / (r_cell[i] * r_cell[i + 1]).sqrt();
    }
    // Symmetric tridiagonal form C = R^{-1/2} A R^{-1/2}.
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let lambda = tridiagonal_eigenvalue(&c_diag, &off, k);
        out.push(lambda.sqrt());
    }
    out
}
