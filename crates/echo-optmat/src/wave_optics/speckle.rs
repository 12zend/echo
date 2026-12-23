//! Fully developed speckle from coherent light scattered by a rough surface.
//!
//! The field at an image point is the sum of `N` phasors with independent
//! uniform phases `φ_k`, `E = Σ exp(i φ_k)`. For large `N` the field is a
//! circular complex Gaussian and the normalized intensity `I = |E|²/N` follows
//! the exponential distribution with mean 1, variance 1, contrast
//! `C = σ_I / ⟨I⟩ = 1`. Averaging `M` independent patterns (for example
//! wavelengths or polarizations that do not correlate) gives `C = 1/√M`.
//!
//! Random phases come only from `echo_core::rng::Rng` (counter-based), so the
//! result is deterministic in the seed and does not depend on thread order.
//!
//! Terms: PH-08-103

use std::f64::consts::TAU;

use echo_core::rng::Rng;

use super::WaveError;

/// Normalized speckle intensity `|Σ_k exp(i φ_k)|² / N` at one image point, with
/// phases drawn from the counter-based generator at `(pixel, sample)`.
///
/// Terms: PH-08-103
pub fn speckle_intensity(
    rng: &Rng,
    pixel: u32,
    sample: u32,
    scatterers: u32,
) -> Result<f64, WaveError> {
    if scatterers == 0 {
        return Err(WaveError::InvalidSize);
    }
    let (mut re, mut im) = (0.0, 0.0);
    for k in 0..scatterers {
        let phase = TAU * rng.uniform_f64(pixel, sample, k);
        re += phase.cos();
        im += phase.sin();
    }
    Ok((re * re + im * im) / f64::from(scatterers))
}

/// Intensity averaged over `patterns` independent speckle patterns at the same
/// image point (each pattern uses its own sample index). Its contrast is `1/√patterns`.
///
/// Terms: PH-08-103
pub fn averaged_speckle(
    rng: &Rng,
    pixel: u32,
    patterns: u32,
    scatterers: u32,
) -> Result<f64, WaveError> {
    if patterns == 0 {
        return Err(WaveError::InvalidSize);
    }
    let mut sum = 0.0;
    for p in 0..patterns {
        sum += speckle_intensity(rng, pixel, p, scatterers)?;
    }
    Ok(sum / f64::from(patterns))
}

/// Contrast `σ / mean` of a set of intensity samples (population standard deviation).
///
/// Terms: PH-08-103
pub fn contrast(values: &[f64]) -> Result<f64, WaveError> {
    if values.len() < 2 {
        return Err(WaveError::InvalidSize);
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    Ok(var.sqrt() / mean)
}
