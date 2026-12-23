//! Fractional Brownian field by spectral synthesis.
//!
//! A 1D fractional Brownian motion (fBm) with Hurst exponent `H ∈ (0, 1)` has
//! the power spectral density `S(k) ∝ |k|^{−(2H+1)}` (Mandelbrot & Van Ness
//! 1968, *SIAM Review* 10, 422; unverified: original article not opened here).
//! Spectral synthesis filters white Gaussian noise in Fourier space with
//! amplitude `|k|^{−(H+1/2)}` and transforms back. The result is normalized so
//! that the exact discrete increment variance at lag 1 equals 1, matching
//! `E[(B_H(t+h) − B_H(t))²] = h^{2H}` at `h = 1`.
//!
//! Terms: PH-19-016

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;

use super::StatisticalError;

#[derive(Debug, Clone, Copy, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self::new(self.re - other.re, self.im - other.im)
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }

    #[inline]
    fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
}

/// In-place radix-2 Cooley–Tukey FFT (length must be a power of two).
fn fft(a: &mut [Complex], inverse: bool) {
    let n = a.len();
    if n < 2 {
        return;
    }
    debug_assert!(n.is_power_of_two());
    // Bit-reversal permutation.
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2_usize;
    while len <= n {
        let angle = sign * 2.0 * PI / len as f64;
        let wlen = Complex::new(angle.cos(), angle.sin());
        let half = len / 2;
        let mut start = 0_usize;
        while start < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = a[start + k];
                let v = a[start + k + half].mul(w);
                a[start + k] = u.add(v);
                a[start + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for value in a.iter_mut() {
            *value = value.scale(inv_n);
        }
    }
}

/// Draws `n` standard normal variates using Box–Muller with the counter-based
/// RNG, deterministically indexed by pair number.
fn standard_normals(n: usize, rng: &Rng) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    let pairs = n.div_ceil(2);
    for pair in 0..pairs {
        let idx = pair as u32;
        let u1 = rng.uniform_f64(idx, 0, 0).max(f64::MIN_POSITIVE);
        let u2 = rng.uniform_f64(idx, 0, 1);
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = 2.0 * PI * u2;
        out.push(radius * angle.cos());
        if out.len() < n {
            out.push(radius * angle.sin());
        }
    }
    out
}

/// Generates an `n`-point periodic fractional Brownian field with Hurst
/// exponent `h` (`0 < H < 1`, `n` a power of two ≥ 4) by spectral synthesis.
///
/// The field is zero-mean and normalized so that the exact discrete increment
/// variance at lag 1 is 1; at other lags `h_lag`, the increment variance
/// scales as `h_lag^{2H}` for lags well below `n`.
///
/// Terms: PH-19-016
pub fn fbm_spectral_synthesis(
    n: usize,
    h: Dimensionless,
    seed: u64,
) -> Result<Vec<f64>, StatisticalError> {
    if n < 4 || !n.is_power_of_two() {
        return Err(StatisticalError::InvalidSize(
            "n must be a power of two of at least 4",
        ));
    }
    let hurst = h.into_scalar();
    if !(0.0 < hurst && hurst < 1.0) {
        return Err(StatisticalError::OutOfRange("H must be in (0, 1)"));
    }
    let rng = Rng::new(seed, 0);
    let normals = standard_normals(n, &rng);
    let mut spectrum: Vec<Complex> = normals
        .iter()
        .map(|&value| Complex::new(value, 0.0))
        .collect();
    fft(&mut spectrum, false);

    // Amplitude filter A(k) = |k_lattice|^{−(H+1/2)} with the discrete
    // wavenumber |k_lattice| = 2 sin(π k / n) (the square root of the lattice
    // Laplacian eigenvalue). This reduces to the continuum |k| at long
    // wavelengths and keeps the lattice-scale spectrum finite, so the
    // increment variance follows h^{2H} down to a few lattice spacings.
    let mut amp = vec![0.0_f64; n];
    amp[0] = 0.0;
    let half = n / 2;
    for k in 1..=half {
        let magnitude = 2.0 * (PI * k as f64 / n as f64).sin();
        let a = magnitude.powf(-(hurst + 0.5));
        amp[k] = a;
        if k < half {
            amp[n - k] = a;
        }
    }
    for k in 0..n {
        spectrum[k] = spectrum[k].scale(amp[k]);
    }
    fft(&mut spectrum, true);

    // Exact theoretical increment variance at lag 1 for this discrete filter:
    // C(h) = (2/n) Σ_k A(k)² (1 − cos(2π k h / n)).
    let mut c1 = 0.0_f64;
    for (k, &a) in amp.iter().enumerate().skip(1) {
        let angle = 2.0 * PI * k as f64 / n as f64;
        c1 += (a * a) * (1.0 - angle.cos());
    }
    c1 *= 2.0 / n as f64;
    if !c1.is_finite() || c1 <= 0.0 {
        return Err(StatisticalError::OutOfRange("degenerate spectrum"));
    }
    let scale = 1.0 / c1.sqrt();
    Ok(spectrum.iter().map(|value| value.re * scale).collect())
}

/// Periodic average squared increment at `lag`: `S_2(lag) = (1/n) Σ_i
/// (f(i+lag) − f(i))²`.
///
/// Terms: PH-19-016
pub fn structure_function(field: &[f64], lag: usize) -> Result<Dimensionless, StatisticalError> {
    let n = field.len();
    if n == 0 {
        return Err(StatisticalError::InvalidSize("field must not be empty"));
    }
    if lag == 0 || lag >= n {
        return Err(StatisticalError::OutOfRange("lag must be in 1..n"));
    }
    let mut sum = 0.0_f64;
    for i in 0..n {
        let diff = field[(i + lag) % n] - field[i];
        sum += diff * diff;
    }
    Ok(Dimensionless::new(sum / n as f64))
}
