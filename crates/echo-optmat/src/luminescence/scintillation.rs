//! Atmospheric scintillation: Kolmogorov phase screens, Fried parameter and Fresnel propagation.
//!
//! The refractive-index structure constant `C_n^2` (m^-2/3) integrated over a path of length
//! `L` gives the phase structure function of a plane wave
//!
//! ```text
//! D_phi(r) = 2.91 k^2 C_n^2 L r^(5/3) = 6.88 (r / r0)^(5/3)
//! ```
//!
//! with `k = 2 pi / lambda` and the Fried parameter
//! `r0 = (0.423 k^2 C_n^2 L)^(-3/5)`. The weak-fluctuation Rytov scintillation index is
//! `sigma_I^2 = 1.23 C_n^2 k^(7/6) L^(11/6)` (Tatarskii 1961; Andrews & Phillips 2005).
//!
//! The phase screen here is a one-dimensional slice of the isotropic 2D Kolmogorov field: a
//! random Fourier series with 1D power spectral density
//! `S(k_x) = 2 pi * 0.033 C_n^2 k^2 L * I * |k_x|^(-8/3)`,
//! `I = sqrt(pi) Gamma(4/3) / Gamma(11/6) = 1.68261852639`. Wavevectors are log-spaced over
//! a wide range so that the 5/3 structure function holds over the sampled separations.
//!
//! Limitations: single thin layer (no Hufnagel-Valley height profile), one-dimensional slice,
//! no inner or outer scale other than the wide wavevector band. These are reported as warnings
//! in the lab.
//!
//! Terms: PH-08-109

use std::f64::consts::PI;
use std::fmt;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::units::Length;

/// Fried parameter coefficient in `r0 = (0.423 k^2 C_n^2 L)^(-3/5)`.
///
/// Terms: PH-08-109
pub const FRIED_COEFFICIENT: f64 = 0.423;
/// Structure-function coefficient `2.91 = 6.88 * 0.423` (Kolmogorov 5/3 law).
///
/// Terms: PH-08-109
pub const PHASE_STRUCTURE_COEFFICIENT: f64 = 2.91;
/// Rytov scintillation-index coefficient for a plane wave.
///
/// Terms: PH-08-109
pub const RYTOV_COEFFICIENT: f64 = 1.23;
/// Kolmogorov refractive-index spectrum coefficient `0.033`.
///
/// Terms: PH-08-109
pub const KOLMOGOROV_SPECTRUM_COEFFICIENT: f64 = 0.033;
/// `I = sqrt(pi) Gamma(4/3) / Gamma(11/6)`, the transverse integral of the 2D spectrum.
///
/// Terms: PH-08-109
pub const TRANSVERSE_INTEGRAL: f64 = 1.682_618_526_384_861_2;
/// Baseline `C_n^2` at ground level for the reference weak-turbulence case, m^-2/3.
///
/// Representative clear-night value (not checked against a specific measurement).
///
/// Terms: PH-08-109
pub const REFERENCE_CN2: f64 = 4.0e-17;

/// Errors of the scintillation model.
///
/// Terms: PH-08-109
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScintillationError {
    /// A physical input must be finite and positive.
    NonPositiveInput,
    /// The grid length must be a positive power of two.
    InvalidGridSize,
    /// A lag is not smaller than the screen length.
    InvalidLag,
    /// The power-law fit needs at least two positive points.
    InsufficientPoints,
}

impl fmt::Display for ScintillationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveInput => f.write_str("input must be finite and positive"),
            Self::InvalidGridSize => f.write_str("grid length must be a positive power of two"),
            Self::InvalidLag => f.write_str("lag must be smaller than the grid length"),
            Self::InsufficientPoints => f.write_str("fit needs at least two positive points"),
        }
    }
}

impl std::error::Error for ScintillationError {}

fn check_positive(value: f64) -> Result<f64, ScintillationError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ScintillationError::NonPositiveInput)
    }
}

fn wave_number(wavelength: Length) -> Result<f64, ScintillationError> {
    let lambda = check_positive(wavelength.value())?;
    Ok(2.0 * PI / lambda)
}

/// Fried parameter `r0 = (0.423 k^2 C_n^2 L)^(-3/5)` in metres.
///
/// Terms: PH-08-109
pub fn fried_parameter(
    wavelength: Length,
    cn2: f64,
    path: Length,
) -> Result<Length, ScintillationError> {
    let k = wave_number(wavelength)?;
    let cn2 = check_positive(cn2)?;
    let length = check_positive(path.value())?;
    let r0 = (FRIED_COEFFICIENT * k * k * cn2 * length).powf(-0.6);
    Ok(Length::new(r0))
}

/// Weak-fluctuation (Rytov) plane-wave scintillation index `sigma_I^2`.
///
/// Terms: PH-08-109
pub fn rytov_scintillation_index(
    wavelength: Length,
    cn2: f64,
    path: Length,
) -> Result<f64, ScintillationError> {
    let k = wave_number(wavelength)?;
    let cn2 = check_positive(cn2)?;
    let length = check_positive(path.value())?;
    Ok(RYTOV_COEFFICIENT * cn2 * k.powf(7.0 / 6.0) * length.powf(11.0 / 6.0))
}

/// Theoretical Kolmogorov phase structure function `D_phi(r)` in rad^2.
///
/// Terms: PH-08-109
pub fn phase_structure_theory(
    separation: Length,
    wavelength: Length,
    cn2: f64,
    path: Length,
) -> Result<f64, ScintillationError> {
    let k = wave_number(wavelength)?;
    let cn2 = check_positive(cn2)?;
    let length = check_positive(path.value())?;
    let r = check_positive(separation.value())?;
    Ok(PHASE_STRUCTURE_COEFFICIENT * k * k * cn2 * length * r.powf(5.0 / 3.0))
}

fn gaussian_pair(rng: &Rng, index: u32) -> (f64, f64) {
    let u1 = rng.uniform_f64(index, 0, 0).max(f64::MIN_POSITIVE);
    let u2 = rng.uniform_f64(index, 0, 1);
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = 2.0 * PI * u2;
    (radius * angle.cos(), radius * angle.sin())
}

/// Generates a one-dimensional Kolmogorov phase screen on `n` samples over `width`.
///
/// `seed` and `stream` select independent realisations through `echo_core::rng::Rng`.
/// The result is the phase in radians at `x_i = i * width / n`.
///
/// Terms: PH-08-109
pub fn generate_phase_screen(
    n: usize,
    width: Length,
    wavelength: Length,
    cn2: f64,
    path: Length,
    seed: u64,
    stream: u32,
) -> Result<Vec<f64>, ScintillationError> {
    if n == 0 {
        return Err(ScintillationError::InvalidGridSize);
    }
    let w = check_positive(width.value())?;
    let k = wave_number(wavelength)?;
    let cn2 = check_positive(cn2)?;
    let length = check_positive(path.value())?;
    let dx = w / n as f64;
    let k_min = 2.0 * PI / (100.0 * w);
    let k_max = 100.0 * PI / dx;
    let ratio = 1.08_f64;
    let mut ks = Vec::new();
    let mut kk = k_min;
    while kk < k_max {
        ks.push(kk);
        kk *= ratio;
    }
    let a_coeff = 2.0 * PI * KOLMOGOROV_SPECTRUM_COEFFICIENT * cn2 * k * k * length;
    let rng = Rng::new(seed, stream);
    let xs: Vec<f64> = (0..n).map(|i| i as f64 * dx).collect();
    let mut phi = vec![0.0; n];
    let sqrt_ratio = ratio.sqrt();
    for (j, &k_j) in ks.iter().enumerate() {
        let lo = k_j / sqrt_ratio;
        let hi = k_j * sqrt_ratio;
        let bin_power =
            a_coeff * TRANSVERSE_INTEGRAL * 0.6 * (lo.powf(-5.0 / 3.0) - hi.powf(-5.0 / 3.0));
        if !(bin_power.is_finite() && bin_power > 0.0) {
            continue;
        }
        let (a, b) = gaussian_pair(&rng, j as u32);
        let scale = (2.0 * bin_power).sqrt();
        let a = a * scale;
        let b = b * scale;
        for (slot, &x) in phi.iter_mut().zip(&xs) {
            let (s, c) = (k_j * x).sin_cos();
            *slot += a * c + b * s;
        }
    }
    Ok(phi)
}

/// Sample structure function `D(r) = <(phi(x + r) - phi(x))^2>` at the given lags in samples.
///
/// Averages pairs without periodic wrap, so large lags have fewer pairs. Returns `(r, D)`.
///
/// Terms: PH-08-109
pub fn structure_function(
    screen: &[f64],
    width: Length,
    lags: &[usize],
) -> Result<Vec<(Length, f64)>, ScintillationError> {
    let n = screen.len();
    if n < 2 {
        return Err(ScintillationError::InvalidGridSize);
    }
    let w = check_positive(width.value())?;
    let dx = w / n as f64;
    let mut out = Vec::with_capacity(lags.len());
    for &lag in lags {
        if lag == 0 || lag >= n {
            return Err(ScintillationError::InvalidLag);
        }
        let mut sum = 0.0;
        let mut count = 0usize;
        for i in 0..(n - lag) {
            let d = screen[i + lag] - screen[i];
            sum += d * d;
            count += 1;
        }
        let d = sum / count as f64;
        out.push((Length::new(lag as f64 * dx), d));
    }
    Ok(out)
}

/// Least-squares slope of `ln D` against `ln r`; skips non-positive points.
///
/// Terms: PH-08-109
pub fn fit_structure_slope(points: &[(Length, f64)]) -> Result<f64, ScintillationError> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for &(r, d) in points {
        if r.value() > 0.0 && d > 0.0 && d.is_finite() {
            xs.push(r.value().ln());
            ys.push(d.ln());
        }
    }
    if xs.len() < 2 {
        return Err(ScintillationError::InsufficientPoints);
    }
    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (x, y) in xs.iter().zip(&ys) {
        let dx = x - mean_x;
        sxx += dx * dx;
        sxy += dx * (y - mean_y);
    }
    if !(sxx.is_finite() && sxx > 0.0) {
        return Err(ScintillationError::InsufficientPoints);
    }
    Ok(sxy / sxx)
}

/// In-place radix-2 complex FFT; `inverse` uses `exp(+i 2 pi k n / N)` and divides by `N`.
fn fft(values: &mut [Complex64], inverse: bool) -> Result<(), ScintillationError> {
    let n = values.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(ScintillationError::InvalidGridSize);
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            values.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let angle = sign * 2.0 * PI / len as f64;
        let wlen = Complex64::new(angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex64::ONE;
            for k in 0..len / 2 {
                let u = values[start + k];
                let v = values[start + k + len / 2] * w;
                values[start + k] = u + v;
                values[start + k + len / 2] = u - v;
                w = w * wlen;
            }
        }
        len <<= 1;
    }
    if inverse {
        let scale = 1.0 / n as f64;
        for v in values.iter_mut() {
            *v = *v * Complex64::real(scale);
        }
    }
    Ok(())
}

/// One-dimensional Fresnel propagation of a sampled complex field over `distance`.
///
/// The transfer function is `exp(-i pi lambda z f^2)` with spatial frequency `f` in m^-1.
/// The transform is unitary, so the mean intensity is conserved.
///
/// Terms: PH-08-109
pub fn fresnel_propagate_1d(
    field: &[Complex64],
    width: Length,
    wavelength: Length,
    distance: Length,
) -> Result<Vec<Complex64>, ScintillationError> {
    let n = field.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(ScintillationError::InvalidGridSize);
    }
    let w = check_positive(width.value())?;
    let lambda = check_positive(wavelength.value())?;
    let z = check_positive(distance.value())?;
    let dx = w / n as f64;
    let mut spectrum = field.to_vec();
    fft(&mut spectrum, false)?;
    for (index, value) in spectrum.iter_mut().enumerate() {
        let signed = if index < n / 2 {
            index as f64
        } else {
            index as f64 - n as f64
        };
        let f = signed / (n as f64 * dx);
        let phase = -PI * lambda * z * f * f;
        let (s, c) = phase.sin_cos();
        *value = *value * Complex64::new(c, s);
    }
    fft(&mut spectrum, true)?;
    Ok(spectrum)
}

/// Aperture-averaged intensity by an exact periodic boxcar integral over piecewise-constant
/// samples.
///
/// `aperture` is the diameter in metres; the sum is centred on each sample. The mean is
/// preserved. If `aperture >= width`, the full-period mean is returned.
///
/// Terms: PH-08-109
pub fn aperture_average(
    values: &[f64],
    width: Length,
    aperture: Length,
) -> Result<Vec<f64>, ScintillationError> {
    let n = values.len();
    if n == 0 {
        return Err(ScintillationError::InvalidGridSize);
    }
    let w = check_positive(width.value())?;
    let a = check_positive(aperture.value())?;
    let dx = w / n as f64;
    if a >= w {
        let mean = values.iter().sum::<f64>() / n as f64;
        return Ok(vec![mean; n]);
    }
    let half = 0.5 * a / dx;
    let mut out = vec![0.0; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let start = i as f64 - half;
        let end = i as f64 + half;
        let first = start.floor() as isize;
        let last = end.ceil() as isize;
        let mut integral = 0.0;
        for cell in first..last {
            let cell_lo = cell as f64;
            let cell_hi = cell_lo + 1.0;
            let overlap = (end.min(cell_hi) - start.max(cell_lo)).max(0.0);
            if overlap > 0.0 {
                let idx = cell.rem_euclid(n as isize) as usize;
                integral += overlap * values[idx];
            }
        }
        *slot = integral / (2.0 * half);
    }
    Ok(out)
}
