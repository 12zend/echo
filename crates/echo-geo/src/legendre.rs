//! Fully normalized associated Legendre functions and real orthonormal
//! spherical harmonics on the unit sphere.
//!
//! Convention (Holmes & Featherstone 2002, fully normalized, without the
//! Condon–Shortley phase): `P̄_ℓm(x)` with `∫_{-1}^{1} P̄_ℓm(x)² dx = 2`.
//! The real harmonics are
//!
//! - `Y_ℓ0 = P̄_ℓ0 / (2√π)`,
//! - `Y_ℓm,cos = P̄_ℓm cos(mφ) / √(2π)`, `Y_ℓm,sin = P̄_ℓm sin(mφ) / √(2π)` for `m ≥ 1`,
//!
//! which are orthonormal on the sphere: `∫ Y_i Y_j dΩ = δ_ij` with `∫ dΩ = 4π`.
//! The recurrences use only products and square roots of bounded quantities,
//! so the values stay finite for `ℓ` in the hundreds (`P̄_ℓm` is `O(√ℓ)`).
//!
//! Terms: (planet terrain, card pending)

/// Index of `P̄_ℓm` (`0 ≤ m ≤ ℓ`) in a triangular table.
///
/// Terms: (planet terrain, card pending)
#[inline]
pub fn tri(l: usize, m: usize) -> usize {
    l * (l + 1) / 2 + m
}

/// Length of a triangular table holding `P̄_ℓm` for `0 ≤ m ≤ ℓ ≤ lmax`.
///
/// Terms: (planet terrain, card pending)
#[inline]
pub fn table_len(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 2) / 2
}

/// Fills `out` with `P̄_ℓm(x)` for all `0 ≤ m ≤ ℓ ≤ lmax`, at `x = cos θ`
/// and `s = sin θ ≥ 0`. `out` must have length at least [`table_len`]`(lmax)`.
///
/// Terms: (planet terrain, card pending)
pub fn pbar_table(x: f64, s: f64, lmax: usize, out: &mut [f64]) {
    debug_assert!(out.len() >= table_len(lmax));
    out[tri(0, 0)] = 1.0;
    for m in 1..=lmax {
        out[tri(m, m)] = ((2 * m + 1) as f64 / (2 * m) as f64).sqrt() * s * out[tri(m - 1, m - 1)];
    }
    for m in 0..lmax {
        out[tri(m + 1, m)] = ((2 * m + 3) as f64).sqrt() * x * out[tri(m, m)];
    }
    for m in 0..=lmax {
        let mf = m as f64;
        for l in (m + 2)..=lmax {
            let lf = l as f64;
            let a = ((4.0 * lf * lf - 1.0) / (lf * lf - mf * mf)).sqrt();
            let b = (((lf - 1.0) * (lf - 1.0) - mf * mf) * (2.0 * lf + 1.0)
                / ((2.0 * lf - 3.0) * (lf * lf - mf * mf)))
                .sqrt();
            out[tri(l, m)] = a * x * out[tri(l - 1, m)] - b * out[tri(l - 2, m)];
        }
    }
}

/// `∂P̄_ℓm/∂θ` at `x = cos θ`, `s = sin θ > 0`, from the table `p` computed by
/// [`pbar_table`] (which must cover degree `ℓ`). Requires `1 ≤ ℓ`.
///
/// The identity `∂_θ P̄_ℓm = [ℓ x P̄_ℓm − √((2ℓ+1)(ℓ²−m²)/(2ℓ−1)) P̄_{ℓ−1,m}] / s`
/// has a `0/0` cancellation at the poles. Its absolute error is about `ε / s`.
///
/// Terms: (planet terrain, card pending)
pub fn dpbar_dtheta(p: &[f64], x: f64, s: f64, l: usize, m: usize) -> f64 {
    let lf = l as f64;
    let mf = m as f64;
    let direct = lf * x * p[tri(l, m)];
    let lower = if l > m {
        ((2.0 * lf + 1.0) * (lf * lf - mf * mf) / (2.0 * lf - 1.0)).sqrt() * p[tri(l - 1, m)]
    } else {
        0.0
    };
    (direct - lower) / s
}

/// Number of real basis functions of degree `ℓ`.
///
/// Terms: (planet terrain, card pending)
#[inline]
pub fn degree_size(l: usize) -> usize {
    2 * l + 1
}

/// Global index of the first basis function of degree `ℓ ≥ 1` in a packed
/// coefficient vector that starts at `ℓ = 1`. The total length up to `lmax`
/// is `(lmax + 1)² - 1`.
///
/// Terms: (planet terrain, card pending)
#[inline]
pub fn degree_offset(l: usize) -> usize {
    l * l - 1
}

/// Order `m` and cosine flag of the real basis function `k` (`0 ≤ k ≤ 2ℓ`)
/// of a degree: `k = 0` is `m = 0`, odd `k` is `cos(mφ)` with `m = (k+1)/2`,
/// even `k ≥ 2` is `sin(mφ)` with `m = k/2`.
///
/// Terms: (planet terrain, card pending)
#[inline]
pub fn order_of(k: usize) -> (usize, bool) {
    if k == 0 {
        (0, true)
    } else if k % 2 == 1 {
        (k.div_ceil(2), true)
    } else {
        (k / 2, false)
    }
}

/// Normalization constant of the real harmonic of order `m`.
///
/// Terms: (planet terrain, card pending)
#[inline]
pub fn harmonic_norm(m: usize) -> f64 {
    if m == 0 {
        1.0 / (2.0 * std::f64::consts::PI.sqrt())
    } else {
        1.0 / (2.0 * std::f64::consts::PI).sqrt()
    }
}
