//! Self-phase modulation of a Gaussian pulse by the optical Kerr effect.
//!
//! For an instantaneous Kerr response the temporal phase is `phi(t) = k0 n2 I(t) L`,
//! so the field `E(t) = sqrt(I(t)) exp(i phi(t))` is Fourier transformed directly
//! (Agrawal, *Nonlinear Fiber Optics*; card PH-08-071). Dispersion is neglected.
//!
//! Terms: PH-08-071

use std::f64::consts::PI;

use echo_core::units::{Length, Time};

use super::{NonlinearError, non_negative, positive};

/// Self-phase-modulated power spectrum of a Gaussian pulse.
///
/// - `intensity_peak`: peak intensity I0 (W/m^2).
/// - `pulse_width`: intensity 1/e half-width tau (s), `I(t) = I0 exp(-t^2 / tau^2)`.
/// - `n2`: nonlinear index (m^2/W).
/// - `length`: medium length (m).
/// - `wavelength`: carrier vacuum wavelength (m).
/// - `samples`: even number of time samples (at least 32).
///
/// Returns `(frequency offset from carrier in Hz, spectral intensity density)` sorted
/// by frequency. The density integrates over Hz to the pulse fluence `integral I dt`.
///
/// Terms: PH-08-071
pub fn spm_spectrum(
    intensity_peak: f64,
    pulse_width: Time,
    n2: f64,
    length: Length,
    wavelength: Length,
    samples: usize,
) -> Result<Vec<(f64, f64)>, NonlinearError> {
    let i0 = non_negative(intensity_peak, "peak intensity")?;
    let tau = positive(pulse_width.value(), "pulse width")?;
    let n_2 = non_negative(n2, "nonlinear refractive index")?;
    let l = positive(length.value(), "length")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    if samples < 32 || samples % 2 != 0 {
        return Err(super::invalid(
            "samples must be an even number of at least 32",
        ));
    }
    let b = 2.0 * PI * n_2 * i0 * l / lambda;
    let window = 16.0 * tau;
    let dt = window / samples as f64;
    let t0 = -0.5 * window;
    let amplitude = i0.max(0.0).sqrt();

    let mut field = Vec::with_capacity(samples);
    for k in 0..samples {
        let t = t0 + k as f64 * dt;
        let shape = (-(t * t) / (tau * tau)).exp(); // I(t) / I0
        let env = amplitude * shape.sqrt();
        let phase = b * shape;
        field.push((env * phase.cos(), env * phase.sin()));
    }

    let half = samples / 2;
    let mut spectrum = Vec::with_capacity(samples);
    for m in 0..samples {
        let signed_m = if m <= half {
            m as i64
        } else {
            m as i64 - samples as i64
        };
        let freq = signed_m as f64 / window;
        let mut re = 0.0;
        let mut im = 0.0;
        let step = -2.0 * PI * signed_m as f64 / samples as f64;
        let (step_sin, step_cos) = step.sin_cos();
        let (mut ph_re, mut ph_im) = (1.0_f64, 0.0_f64);
        for &(er, ei) in &field {
            re += er * ph_re - ei * ph_im;
            im += er * ph_im + ei * ph_re;
            let next_re = ph_re * step_cos - ph_im * step_sin;
            let next_im = ph_re * step_sin + ph_im * step_cos;
            ph_re = next_re;
            ph_im = next_im;
        }
        let re = re * dt;
        let im = im * dt;
        spectrum.push((freq, re * re + im * im));
    }
    spectrum.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    Ok(spectrum)
}

/// Full width at half maximum (Hz) of a sampled spectral intensity curve.
///
/// Terms: PH-08-071
pub fn spectral_fwhm(spectrum: &[(f64, f64)]) -> Result<f64, NonlinearError> {
    if spectrum.len() < 3 {
        return Err(super::invalid("spectrum has fewer than three points"));
    }
    let (imax, peak) =
        spectrum
            .iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &(_, v))| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
    if !(peak.is_finite() && peak > 0.0) {
        return Err(super::invalid("spectrum has no positive peak"));
    }
    let half = 0.5 * peak;
    let cross = |range: Vec<usize>| -> Option<f64> {
        for w in range.windows(2) {
            let (i, j) = (w[0], w[1]);
            let (vi, vj) = (spectrum[i].1, spectrum[j].1);
            if (vi - half) * (vj - half) <= 0.0 && (vi != vj) {
                let t = (half - vi) / (vj - vi);
                return Some(spectrum[i].0 + t * (spectrum[j].0 - spectrum[i].0));
            }
        }
        None
    };
    let left = cross((0..=imax).rev().collect())
        .ok_or_else(|| super::invalid("left half-maximum crossing not found in spectrum"))?;
    let right = cross((imax..spectrum.len()).collect())
        .ok_or_else(|| super::invalid("right half-maximum crossing not found in spectrum"))?;
    Ok(right - left)
}
