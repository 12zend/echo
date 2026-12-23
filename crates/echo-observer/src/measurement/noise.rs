//! Deterministic band-limited power-law noise synthesis (PH-20-016).
//!
//! The generated series has power spectral density `S(f) ~ f^{-alpha}` for
//! `alpha = 0` (white), `1` (pink / 1/f) or `2` (Brownian / 1/f²), over an
//! explicit finite frequency band `[low_cutoff, high_cutoff]`:
//!
//! 1. draw `N` independent standard normal samples from the counter-based
//!    [`Rng`] (Box-Muller transform on `uniform_f64(0, i, 0/1)`);
//! 2. take a radix-2 FFT;
//! 3. multiply every frequency bin by `(f / f_ref)^{-alpha/2}` inside the band
//!    and by exactly zero outside it (hard frequency-domain truncation; the
//!    time series therefore has abrupt band edges / sinc ringing);
//! 4. take the inverse FFT, remove the mean, and rescale to the requested RMS.
//!
//! Because the spectrum is shaped directly, the slope in the pass band is the
//! requested `alpha` (not the Voss-McCartney ripple approximation), and the
//! truncation frequencies are explicit. DC (`k = 0`) is always excluded so the
//! mean is zero. The cost is `O(N log N)`.
//!
//! The Fourier coefficients are drawn from `echo_core::rng::Rng`, so the output
//! is a pure function of `(seed, stream, N, sample rate, band, alpha, rms)`
//! and is independent of thread count or evaluation order.
//!
//! Terms: PH-20-016

use std::f64::consts::TAU;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Frequency};

use super::{MeasurementError, require_finite};

/// Parameters of a band-limited power-law noise synthesis.
///
/// Terms: PH-20-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerLawNoiseSpec {
    /// Spectral exponent `alpha` in `S(f) ~ f^{-alpha}`; allowed range
    /// `0 <= alpha <= 2` (white, pink, Brownian).
    pub alpha: f64,
    /// Lower truncation frequency (must be positive and below `high_cutoff`).
    pub low_cutoff: Frequency,
    /// Upper truncation frequency (at most the Nyquist frequency).
    pub high_cutoff: Frequency,
}

/// In-place radix-2 Cooley-Tukey FFT. `data.len()` must be a power of two.
fn fft(data: &mut [Complex64], inverse: bool) {
    let n = data.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let angle = if inverse { TAU } else { -TAU } / (len as f64);
        let wlen = Complex64::new(angle.cos(), angle.sin());
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            let mut w = Complex64::ONE;
            for k in 0..half {
                let u = data[start + k];
                let v = data[start + k + half] * w;
                data[start + k] = u + v;
                data[start + k + half] = u - v;
                w = w * wlen;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let scale = 1.0 / (n as f64);
        for z in data.iter_mut() {
            *z = Complex64::new(z.re * scale, z.im * scale);
        }
    }
}

/// Standard normal samples from the counter-based RNG (Box-Muller).
///
/// Sample `i` consumes `uniform_f64(0, i, 0)` and `uniform_f64(0, i, 1)`.
pub(crate) fn white_gaussian(rng: Rng, samples: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(samples);
    for i in 0..samples {
        let idx = i as u32;
        let u1 = rng.uniform_f64(0, idx, 0);
        let u2 = rng.uniform_f64(0, idx, 1);
        let radius = (-2.0 * u1.max(f64::MIN_POSITIVE).ln()).sqrt();
        out.push(radius * (TAU * u2).cos());
    }
    out
}

/// Raw synthesis in unitless sample-rate units (helper shared with `clock`).
pub(crate) fn synthesize_power_law_raw(
    rng: Rng,
    samples: usize,
    sample_rate: f64,
    alpha: f64,
    low_cutoff: f64,
    high_cutoff: f64,
    rms: f64,
) -> Result<Vec<f64>, MeasurementError> {
    if samples < 8 || !samples.is_power_of_two() {
        return Err(MeasurementError::InvalidParameter(
            "sample count must be a power of two >= 8",
        ));
    }
    require_finite(sample_rate, "sample rate")?;
    require_finite(alpha, "spectral exponent")?;
    require_finite(low_cutoff, "low cutoff")?;
    require_finite(high_cutoff, "high cutoff")?;
    require_finite(rms, "rms")?;
    if sample_rate <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "sample rate must be positive",
        ));
    }
    if !(0.0..=2.0).contains(&alpha) {
        return Err(MeasurementError::OutOfDomain(
            "alpha must be in [0, 2] (white, pink, Brownian)",
        ));
    }
    if low_cutoff <= 0.0 || high_cutoff <= low_cutoff {
        return Err(MeasurementError::InvalidParameter(
            "cutoffs must satisfy 0 < low_cutoff < high_cutoff",
        ));
    }
    let nyquist = 0.5 * sample_rate;
    if high_cutoff > nyquist {
        return Err(MeasurementError::OutOfDomain(
            "high cutoff exceeds the Nyquist frequency",
        ));
    }
    if rms <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "requested rms must be positive",
        ));
    }

    let mut data: Vec<Complex64> = white_gaussian(rng, samples)
        .into_iter()
        .map(Complex64::real)
        .collect();
    fft(&mut data, false);

    let df = sample_rate / (samples as f64);
    let f_ref = (low_cutoff * high_cutoff).sqrt();
    let mut selected = 0usize;
    for k in 1..=samples / 2 {
        let f = (k as f64) * df;
        let in_band = f >= low_cutoff * (1.0 - 1e-12) && f <= high_cutoff * (1.0 + 1e-12);
        let weight = if in_band {
            selected += 1;
            if alpha == 0.0 {
                1.0
            } else {
                (f / f_ref).powf(-0.5 * alpha)
            }
        } else {
            0.0
        };
        let bin = data[k];
        data[k] = Complex64::new(bin.re * weight, bin.im * weight);
        let mirror = samples - k;
        if mirror != k {
            let other = data[mirror];
            data[mirror] = Complex64::new(other.re * weight, other.im * weight);
        }
    }
    if selected == 0 {
        return Err(MeasurementError::OutOfDomain(
            "no frequency bins lie in the requested band",
        ));
    }
    data[0] = Complex64::ZERO;

    fft(&mut data, true);
    let mut series: Vec<f64> = data.into_iter().map(|z| z.re).collect();
    let mean = series.iter().sum::<f64>() / (samples as f64);
    for x in &mut series {
        *x -= mean;
    }
    let variance = series.iter().map(|x| x * x).sum::<f64>() / (samples as f64);
    let actual_rms = variance.sqrt();
    if !(actual_rms.is_finite() && actual_rms > 0.0) {
        return Err(MeasurementError::NonfiniteInput(
            "synthesized noise has zero or non-finite rms",
        ));
    }
    let scale = rms / actual_rms;
    for x in &mut series {
        *x *= scale;
    }
    Ok(series)
}

/// Synthesizes band-limited power-law noise with the requested RMS.
///
/// The returned sequence has length `samples` (a power of two >= 8), zero
/// mean and sample RMS `rms`. Frequencies outside
/// `[spec.low_cutoff, spec.high_cutoff]` are set to zero exactly in the
/// Fourier domain (up to floating-point roundoff).
///
/// Terms: PH-20-016
pub fn synthesize_power_law_noise(
    rng: Rng,
    samples: usize,
    sample_rate: Frequency,
    spec: PowerLawNoiseSpec,
    rms: Dimensionless,
) -> Result<Vec<Dimensionless>, MeasurementError> {
    let raw = synthesize_power_law_raw(
        rng,
        samples,
        sample_rate.value(),
        spec.alpha,
        spec.low_cutoff.value(),
        spec.high_cutoff.value(),
        rms.value(),
    )?;
    Ok(raw.into_iter().map(Dimensionless::new).collect())
}
