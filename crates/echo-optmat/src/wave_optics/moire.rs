//! Moire patterns: the product of two periodic transmissions and the spatial
//! frequencies that result, including the aliasing when the product is sampled
//! by a pixel grid.
//!
//! Two gratings with periods `p1`, `p2` and transmissions
//! `T_i(x) = ½ (1 + cos(2π x / p_i))` give a product whose components are at
//! `f1`, `f2`, their sum `f1 + f2`, and the beat `|f1 − f2|` (the moire
//! frequency), with `f_i = 1 / p_i`. The beat has half the amplitude of the
//! fundamentals, so it is separated from them by searching a low-frequency band.
//! Sampling at pitch `q` folds any frequency `f` to `|f − m / q|` with the
//! integer `m` nearest to `f q`.
//!
//! Terms: PH-08-104

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::{InverseLength, Length};

use super::WaveError;

/// Spatial frequency of a grating of period `p`, `1 / p`.
///
/// Terms: PH-08-104
pub fn spatial_frequency(period: Length) -> Result<InverseLength, WaveError> {
    let p = period.value();
    if !(p.is_finite() && p > 0.0) {
        return Err(WaveError::InvalidSize);
    }
    Ok(InverseLength::new(1.0 / p))
}

/// Moire (beat) frequency `|f1 − f2|` of two gratings.
///
/// Terms: PH-08-104
pub fn moire_frequency(f1: InverseLength, f2: InverseLength) -> InverseLength {
    InverseLength::new((f1.value() - f2.value()).abs())
}

/// Transmission of a grating of period `period` at position `x`,
/// `½ (1 + cos(2π x / p))`.
///
/// Terms: PH-08-104
pub fn grating_transmission(x: Length, period: Length) -> f64 {
    0.5 * (1.0 + (2.0 * PI * x.value() / period.value()).cos())
}

/// Product of two grating transmissions at position `x`.
///
/// Terms: PH-08-104
pub fn product_transmission(x: Length, p1: Length, p2: Length) -> f64 {
    grating_transmission(x, p1) * grating_transmission(x, p2)
}

/// Frequency folded by sampling with pixel pitch `pixel_pitch`:
/// `|f − m / q|` with `m = round(f q)`.
///
/// Terms: PH-08-104
pub fn alias_frequency(f: InverseLength, pixel_pitch: Length) -> Result<InverseLength, WaveError> {
    let q = pixel_pitch.value();
    if !(q.is_finite() && q > 0.0) {
        return Err(WaveError::InvalidSize);
    }
    let m = (f.value() * q).round();
    Ok(InverseLength::new((f.value() - m / q).abs()))
}

/// Frequency of the strongest discrete Fourier component among
/// `f_min ≤ f ≤ f_max`, for samples at pitch `pitch` (direct DFT, `O(N²)`).
/// The DC term is excluded by the band. The result is quantized to `1 / (N pitch)`.
///
/// Terms: PH-08-104
pub fn dominant_frequency(
    samples: &[f64],
    pitch: Length,
    f_min: InverseLength,
    f_max: InverseLength,
) -> Result<InverseLength, WaveError> {
    let n = samples.len();
    let dx = pitch.value();
    if n < 4 || !(dx.is_finite() && dx > 0.0) {
        return Err(WaveError::InvalidSize);
    }
    let df = 1.0 / (n as f64 * dx);
    let mut best = (f64::NEG_INFINITY, 0.0);
    for k in 0..=n / 2 {
        let f = k as f64 * df;
        if f < f_min.value() || f > f_max.value() {
            continue;
        }
        let mut acc = Complex64::ZERO;
        for (j, s) in samples.iter().enumerate() {
            let phase = -2.0 * PI * (k * j) as f64 / n as f64;
            acc = acc + Complex64::from_polar(*s, phase);
        }
        let mag = acc.abs();
        if mag > best.0 {
            best = (mag, f);
        }
    }
    Ok(InverseLength::new(best.1))
}
