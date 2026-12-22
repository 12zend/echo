//! Riccati-Bessel functions and logarithmic derivatives used by the Mie series.
//!
//! Conventions (time dependence `exp(-i omega t)`, outgoing waves `exp(+i k r)`):
//! - `psi_n(z) = z j_n(z)`, with `psi_{-1}(z) = cos z`, `psi_0(z) = sin z`.
//! - `xi_n(x) = x h_n^(1)(x) = psi_n(x) + i x y_n(x)` (real `x`), which behaves as
//!   `exp(+i x)` for large `x`. The code stores `x y_n(x)` (not `-x y_n`), so the
//!   Bohren & Huffman `chi_n = -x y_n` appears there as `xi_n = psi_n - i chi_n`.
//! - `D_n(z) = psi_n'(z) / psi_n(z)`, the logarithmic derivative at the complex
//!   argument `z = m x`.
//!
//! Stability: `psi_n(x)` and `xi_n(x)` are evaluated for real `x` (Miller's
//! downward recurrence for `psi_n`, upward recurrence for `chi_n`). `D_n(mx)` uses
//! the downward recurrence of the logarithmic derivative (Wiscombe, Appl. Opt. 19,
//! 1505 (1980), sec. 2), which avoids overflow of `psi_n(mx)` itself for absorbing
//! spheres of large size parameter.
//!
//! Terms: PH-08-014

use echo_core::math::complex::Complex64 as Complex;

/// Rescale threshold for the downward recurrences (keeps `f64` in range).
const RESCALE_HIGH: f64 = 1.0e200;
const RESCALE_FACTOR: f64 = 1.0e-200;

/// Riccati-Bessel values at real `x > 0` for `n = 0..=nmax`.
///
/// Returns `(psi, xi)` with `psi[n] = psi_n(x)` (real) and `xi[n] = xi_n(x)`.
pub(crate) fn psi_xi_real(x: f64, nmax: usize) -> (Vec<f64>, Vec<Complex>) {
    let psi = psi_real(x, nmax);
    let chi = chi_real(x, nmax);
    let xi = psi
        .iter()
        .zip(chi.iter())
        .map(|(&p, &c)| Complex::new(p, c))
        .collect();
    (psi, xi)
}

/// `psi_n(x)` for real `x > 0` by Miller's downward recurrence, normalized with
/// `psi_0 = sin x` (or `psi_{-1} = cos x` when that is the larger value).
fn psi_real(x: f64, nmax: usize) -> Vec<f64> {
    let nstart = nmax + 20 + x.ceil() as usize;
    let mut f = vec![0.0_f64; nstart + 2];
    f[nstart] = 1.0e-30;
    for n in (1..=nstart).rev() {
        f[n - 1] = (2.0 * n as f64 + 1.0) / x * f[n] - f[n + 1];
        if f[n - 1].abs() > RESCALE_HIGH {
            for v in f.iter_mut().take(nstart + 1).skip(n - 1) {
                *v *= RESCALE_FACTOR;
            }
        }
    }
    // The n = 0 step of the same recurrence gives the unnormalized psi_{-1} = f0/x - f1.
    let fm1 = f[0] / x - f[1];
    let (sin_x, cos_x) = x.sin_cos();
    let scale = if cos_x.abs() > sin_x.abs() {
        cos_x / fm1
    } else {
        sin_x / f[0]
    };
    f.iter().take(nmax + 1).map(|v| v * scale).collect()
}

/// `x y_n(x)` for real `x > 0`, by upward recurrence (stable for `y_n`).
///
/// `x y_0 = -cos x`, `x y_1 = -cos x / x - sin x`, and the recurrence
/// `x y_n = (2n-1)/x (x y_{n-1}) - x y_{n-2}`.
fn chi_real(x: f64, nmax: usize) -> Vec<f64> {
    let (sin_x, cos_x) = x.sin_cos();
    let mut chi = vec![0.0_f64; nmax + 1];
    chi[0] = -cos_x;
    if nmax >= 1 {
        chi[1] = -cos_x / x - sin_x;
    }
    for n in 2..=nmax {
        chi[n] = (2.0 * n as f64 - 1.0) / x * chi[n - 1] - chi[n - 2];
    }
    chi
}

/// Logarithmic derivatives `D_n(z) = psi_n'(z) / psi_n(z)` for `n = 0..=nmax`
/// at a complex argument, by the downward recurrence
/// `D_{n-1} = n/z - 1/(D_n + n/z)`, started from `D = 0` well above `nmax`.
///
/// The error of the arbitrary start decays only beyond the turning point `n = |z|`, by
/// about `exp(-(4 sqrt(2) / 3) d^{3/2} / |z|^{1/2})` over a margin `d`. Rounding level
/// (`exp(-37)`) therefore needs `d ~ 7.3 |z|^{1/3}`; a fixed margin loses accuracy as `|z|`
/// grows when the sphere does not absorb.
pub(crate) fn log_derivative(z: Complex, nmax: usize) -> Vec<Complex> {
    let modulus = z.abs();
    let nstart = nmax.max((modulus + 8.0 * modulus.cbrt()).ceil() as usize) + 20;
    let mut out = vec![Complex::ZERO; nmax + 1];
    let mut d = Complex::ZERO;
    for n in (1..=nstart).rev() {
        let nz = Complex::real(n as f64) / z;
        d = nz - Complex::ONE / (d + nz);
        if n - 1 <= nmax {
            out[n - 1] = d;
        }
    }
    out
}
