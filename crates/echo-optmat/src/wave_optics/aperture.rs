//! Fraunhofer (far-field) diffraction from apertures, in the scalar theory.
//!
//! Conventions: the far-field amplitude is the Huygens-Fresnel sum
//! `U(sin θ) = Σ a_n exp(i k x_n sin θ)` with `k = 2π/λ`, so a sample at
//! position `x_n` contributes with its own phase. Intensities are normalized to
//! the on-axis value of the same aperture unless stated otherwise.
//!
//! Analytic forms used here:
//! - single slit of width `a`: `I/I_0 = (sin β / β)²`, `β = π a sin θ / λ`
//!   (Born & Wolf, *Principles of Optics*, 7th ed., sec. 8.5.2);
//! - circular aperture of diameter `D`: `I/I_0 = (2 J_1(v) / v)²`,
//!   `v = π D sin θ / λ`, first dark ring at `sin θ = 1.21967 λ / D`
//!   (Born & Wolf, sec. 8.8.2);
//! - encircled energy inside `v`: `1 − J_0(v)² − J_1(v)²`, which is 83.78 % at the
//!   first dark ring (Born & Wolf, sec. 8.8.2).
//!
//! The general-aperture functions evaluate the sums directly (no FFT), so they
//! serve as an independent check of the closed forms.
//!
//! Terms: PH-08-032, PH-08-050

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;

use super::WaveError;
use super::bessel::{FIRST_ZERO_J1, j0, j1};

/// Factor `c` in the first dark ring of a circular aperture, `sin θ = c λ / D`,
/// with `c = j_{1,1} / π = 1.219670`.
pub const AIRY_FIRST_DARK_FACTOR: f64 = FIRST_ZERO_J1 / PI;

/// Validates a wavelength and returns it in metres.
fn wavelength_m(lambda: Length) -> Result<f64, WaveError> {
    let l = lambda.value();
    if l.is_finite() && l > 0.0 {
        Ok(l)
    } else {
        Err(WaveError::InvalidWavelength)
    }
}

/// Validates a size (positive and finite) and returns it in metres.
fn size_m(size: Length) -> Result<f64, WaveError> {
    let s = size.value();
    if s.is_finite() && s > 0.0 {
        Ok(s)
    } else {
        Err(WaveError::InvalidSize)
    }
}

fn check_angle(theta: f64) -> Result<(), WaveError> {
    if theta.is_finite() {
        Ok(())
    } else {
        Err(WaveError::InvalidAngle)
    }
}

/// Unit phasor `exp(i phase)`.
fn cis(phase: f64) -> Complex64 {
    Complex64::from_polar(1.0, phase)
}

/// `sin(x)/x` with the limit 1 at `x = 0`.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 { 1.0 } else { x.sin() / x }
}

/// Phase argument `β = π a sin θ / λ` of a slit of width `a`.
///
/// Terms: PH-08-032
pub fn slit_beta(width: Length, lambda: Length, theta: f64) -> Result<f64, WaveError> {
    check_angle(theta)?;
    Ok(PI * size_m(width)? * theta.sin() / wavelength_m(lambda)?)
}

/// Normalized far-field intensity `(sin β / β)²` of a single slit at angle `theta`
/// from the normal (Fraunhofer, scalar).
///
/// Terms: PH-08-032
pub fn single_slit_intensity(width: Length, lambda: Length, theta: f64) -> Result<f64, WaveError> {
    let beta = slit_beta(width, lambda, theta)?;
    let s = sinc(beta);
    Ok(s * s)
}

/// Normalized far-field intensity of a circular aperture of diameter `diameter`,
/// `(2 J_1(v)/v)²` with `v = π D sin θ / λ`.
///
/// Terms: PH-08-050
pub fn airy_intensity(diameter: Length, lambda: Length, theta: f64) -> Result<f64, WaveError> {
    check_angle(theta)?;
    let v = PI * size_m(diameter)? * theta.sin() / wavelength_m(lambda)?;
    if v.abs() < 1e-12 {
        return Ok(1.0);
    }
    let a = 2.0 * j1(v) / v;
    Ok(a * a)
}

/// Fraction of the power of a circular aperture that falls inside the radius
/// given by `v = π D sin θ / λ`, equal to `1 − J_0(v)² − J_1(v)²`.
///
/// Terms: PH-08-050
pub fn encircled_energy(v: f64) -> f64 {
    let a = j0(v);
    let b = j1(v);
    1.0 - a * a - b * b
}

/// Normalized intensity of `slits` equal slits of width `width` and pitch
/// `pitch`, relative to the principal maximum. It is the product of the slit
/// envelope `(sin β / β)²` and the array factor `(sin(Nγ) / (N sin γ))²`,
/// `γ = π d sin θ / λ`.
///
/// Terms: PH-08-032
pub fn multi_slit_intensity(
    slits: u32,
    pitch: Length,
    width: Length,
    lambda: Length,
    theta: f64,
) -> Result<f64, WaveError> {
    if slits == 0 {
        return Err(WaveError::InvalidSize);
    }
    check_angle(theta)?;
    let gamma = PI * size_m(pitch)? * theta.sin() / wavelength_m(lambda)?;
    let envelope = single_slit_intensity(width, lambda, theta)?;
    let n = f64::from(slits);
    let array = if gamma.sin().abs() < 1e-12 {
        1.0
    } else {
        let r = (n * gamma).sin() / (n * gamma.sin());
        r * r
    };
    Ok(envelope * array)
}

/// Far-field amplitude of uniformly sampled 1D aperture by direct summation:
/// `U = Σ_n a_n exp(i k n Δx sin θ)`, `k = 2π/λ`, `Δx` the sample pitch.
///
/// Terms: PH-08-032
pub fn fraunhofer_1d(
    samples: &[Complex64],
    pitch: Length,
    lambda: Length,
    theta: f64,
) -> Result<Complex64, WaveError> {
    check_angle(theta)?;
    let dx = size_m(pitch)?;
    let k = 2.0 * PI / wavelength_m(lambda)?;
    let s = theta.sin();
    let mut sum = Complex64::ZERO;
    for (n, a) in samples.iter().enumerate() {
        sum = sum + *a * cis(k * n as f64 * dx * s);
    }
    Ok(sum)
}

/// Far-field amplitude of a 2D aperture sampled on an `nx × ny` grid (row-major,
/// `x` varies fastest), by direct summation over the grid. The direction is
/// given by the direction sines `(sin θ_x, sin θ_y)`.
///
/// Terms: PH-08-050
pub fn fraunhofer_2d(
    samples: &[Complex64],
    nx: usize,
    pitch: Length,
    lambda: Length,
    sin_x: f64,
    sin_y: f64,
) -> Result<Complex64, WaveError> {
    if nx == 0 || samples.len() % nx != 0 {
        return Err(WaveError::InvalidSize);
    }
    if !(sin_x.is_finite() && sin_y.is_finite()) {
        return Err(WaveError::InvalidAngle);
    }
    let dx = size_m(pitch)?;
    let k = 2.0 * PI / wavelength_m(lambda)?;
    let mut sum = Complex64::ZERO;
    for (idx, a) in samples.iter().enumerate() {
        let ix = (idx % nx) as f64;
        let iy = (idx / nx) as f64;
        let phase = k * dx * (ix * sin_x + iy * sin_y);
        sum = sum + *a * cis(phase);
    }
    Ok(sum)
}

/// Unnormalized discrete Fourier transform `F_k = Σ_n f_n exp(−2π i k n / N)`
/// by direct summation, `O(N²)`.
///
/// Terms: PH-08-032
pub fn dft(values: &[Complex64]) -> Vec<Complex64> {
    let n = values.len();
    (0..n)
        .map(|k| {
            values
                .iter()
                .enumerate()
                .fold(Complex64::ZERO, |acc, (j, f)| {
                    let phase = -2.0 * PI * (k * j) as f64 / n as f64;
                    acc + *f * cis(phase)
                })
        })
        .collect()
}
