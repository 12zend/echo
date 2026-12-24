//! Linear stability of a homogeneous steady state of a two-component reaction–diffusion system.
//!
//! For a Fourier mode with squared wavenumber `mu` (`k^2` in the continuum, or the discrete
//! Laplacian eigenvalue on a grid), the perturbation obeys `d/dt x = (J - mu diag(D)) x`.
//! The growth rate `sigma(mu)` is the largest real part of the eigenvalues of this 2 x 2 matrix.
//! Turing instability means `sigma > 0` for some `mu > 0` while `sigma < 0` at `mu = 0`.
//!
//! Terms: PH-19-007, PH-11-030

use super::Grid;
use std::f64::consts::PI;

/// Largest real part of the eigenvalues of `J - mu diag(d)` (2 x 2, closed form).
///
/// Terms: PH-19-007, PH-11-030
pub fn growth_rate(jac: [[f64; 2]; 2], d: [f64; 2], mu: f64) -> f64 {
    let m11 = jac[0][0] - mu * d[0];
    let m22 = jac[1][1] - mu * d[1];
    let m12 = jac[0][1];
    let m21 = jac[1][0];
    let tr = m11 + m22;
    let det = m11 * m22 - m12 * m21;
    let disc = 0.25 * tr * tr - det;
    if disc >= 0.0 {
        0.5 * tr + disc.sqrt()
    } else {
        0.5 * tr
    }
}

/// Discrete Laplacian eigenvalue of the Fourier mode `(mx, my)` on a periodic grid:
/// `(4 / h^2) (sin^2(pi mx / nx) + sin^2(pi my / ny))`.
///
/// Terms: PH-19-006
pub fn discrete_mu(grid: &Grid, mx: usize, my: usize) -> f64 {
    let h = grid.spacing().value();
    let sx = (PI * mx as f64 / grid.nx() as f64).sin();
    let sy = (PI * my as f64 / grid.ny() as f64).sin();
    (4.0 / (h * h)) * (sx * sx + sy * sy)
}

/// Scans `sigma(k^2)` over `k in (0, k_max]` on `samples` points and returns
/// `(k_at_max, sigma_max)`. Returns `None` if no sample has `sigma > 0`.
///
/// Terms: PH-19-007
pub fn most_unstable_wavenumber(
    jac: [[f64; 2]; 2],
    d: [f64; 2],
    k_max: f64,
    samples: usize,
) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    for n in 1..=samples {
        let k = k_max * n as f64 / samples as f64;
        let s = growth_rate(jac, d, k * k);
        if s > 0.0 && best.is_none_or(|(_, bs)| s > bs) {
            best = Some((k, s));
        }
    }
    best
}
