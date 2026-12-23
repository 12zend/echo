//! Clock stability: Allan variance and deterministic clock-noise series
//! (PH-20-021).
//!
//! For fractional frequency samples `y_i` taken with interval `tau_0`, the
//! Allan variance at averaging time `tau = m tau_0` is
//!
//! ```text
//! sigma_y^2(tau) = 1/2 < (ybar_{k+1} - ybar_k)^2 >,
//! ```
//!
//! where `ybar_k` is the average of the `m` samples in block `k`
//! (D. W. Allan, *Proc. IEEE* 54, 221, 1966; card PH-20-021 §2 T0 — the
//! original paper was not opened here: unverified citation). The
//! non-overlapping block estimator is used here; the unused tail shorter than
//! one block is dropped.
//!
//! The five standard power-law noise processes and their Allan-deviation
//! slopes `mu` in `sigma_y(tau) ~ tau^mu` are (IEEE Std 1139 noise-type table;
//! edition not recorded and standard text not opened here: unverified
//! citation):
//!
//! | process | `S_y(f)` | `mu` |
//! |---|---|---|
//! | white phase modulation | `~ f^2` | `-1` |
//! | flicker phase modulation | `~ f` | `-1` |
//! | white frequency modulation | `const` | `-1/2` |
//! | flicker frequency modulation | `~ 1/f` | `0` |
//! | random-walk frequency modulation | `~ 1/f^2` | `+1/2` |
//!
//! Generation uses the counter-based [`Rng`]:
//!
//! - white / random-walk frequency noise are iid normals and their cumulative
//!   sum;
//! - flicker frequency noise is band-limited `1/f` noise from [`super::noise`];
//! - phase-modulation processes are the discrete difference of white or
//!   band-limited `1/f` phase samples.
//!
//! Every series is scaled to the requested RMS (around zero mean) so that the
//! amplitude parameter is unambiguous.
//!
//! Terms: PH-20-021

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Time};

use super::noise::{synthesize_power_law_raw, white_gaussian};
use super::{MeasurementError, require_finite};

/// Standard power-law clock noise processes.
///
/// Terms: PH-20-021
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockNoiseType {
    /// White phase modulation (`S_y ~ f^2`, Allan slope -1).
    WhitePhase,
    /// Flicker phase modulation (`S_y ~ f`, Allan slope -1).
    FlickerPhase,
    /// White frequency modulation (`S_y` flat, Allan slope -1/2).
    WhiteFrequency,
    /// Flicker frequency modulation (`S_y ~ 1/f`, Allan slope 0).
    FlickerFrequency,
    /// Random-walk frequency modulation (`S_y ~ 1/f^2`, Allan slope +1/2).
    RandomWalkFrequency,
}

impl ClockNoiseType {
    /// Theoretical Allan-deviation slope `mu` in `sigma_y(tau) ~ tau^mu`.
    ///
    /// Terms: PH-20-021
    pub fn theoretical_allan_slope(self) -> f64 {
        match self {
            Self::WhitePhase => -1.0,
            Self::FlickerPhase => -1.0,
            Self::WhiteFrequency => -0.5,
            Self::FlickerFrequency => 0.0,
            Self::RandomWalkFrequency => 0.5,
        }
    }
}

fn scale_to_rms(values: &mut [f64], rms: f64) -> Result<(), MeasurementError> {
    if values.is_empty() {
        return Err(MeasurementError::InsufficientData(
            "clock noise needs at least one sample",
        ));
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    for v in values.iter_mut() {
        *v -= mean;
    }
    let variance = values.iter().map(|v| v * v).sum::<f64>() / n;
    let actual = variance.sqrt();
    if !(actual.is_finite() && actual > 0.0) {
        return Err(MeasurementError::NonfiniteInput(
            "clock noise has zero or non-finite RMS",
        ));
    }
    let scale = rms / actual;
    for v in values.iter_mut() {
        *v *= scale;
        if !v.is_finite() {
            return Err(MeasurementError::NonfiniteInput("scaled clock noise"));
        }
    }
    Ok(())
}

/// Generates one deterministic fractional-frequency noise series of length
/// `samples` (a power of two `>= 32`) with sample RMS `rms`.
///
/// All randomness comes from `rng` (`uniform_f64(0, sample_index, 0/1)`).
///
/// Terms: PH-20-021
pub fn generate_clock_noise(
    rng: Rng,
    samples: usize,
    kind: ClockNoiseType,
    rms: Dimensionless,
) -> Result<Vec<Dimensionless>, MeasurementError> {
    if samples < 32 || !samples.is_power_of_two() {
        return Err(MeasurementError::InvalidParameter(
            "sample count must be a power of two >= 32",
        ));
    }
    require_finite(rms.value(), "rms")?;
    if rms.value() <= 0.0 {
        return Err(MeasurementError::InvalidParameter("rms must be positive"));
    }

    let mut values: Vec<f64> = match kind {
        ClockNoiseType::WhiteFrequency => white_gaussian(rng, samples),
        ClockNoiseType::RandomWalkFrequency => {
            let increments = white_gaussian(rng, samples);
            let mut acc = 0.0;
            increments
                .into_iter()
                .map(|x| {
                    acc += x;
                    acc
                })
                .collect()
        }
        ClockNoiseType::WhitePhase => {
            let phase = white_gaussian(rng, samples + 1);
            phase.windows(2).map(|w| w[1] - w[0]).collect()
        }
        ClockNoiseType::FlickerFrequency => {
            let fs = 1.0;
            let df = fs / (samples as f64);
            synthesize_power_law_raw(rng, samples, fs, 1.0, df, 0.5 * fs, 1.0)?
        }
        ClockNoiseType::FlickerPhase => {
            let phase_samples = 2 * samples;
            let fs = 1.0;
            let df = fs / (phase_samples as f64);
            let phase = synthesize_power_law_raw(rng, phase_samples, fs, 1.0, df, 0.5 * fs, 1.0)?;
            phase[..=samples].windows(2).map(|w| w[1] - w[0]).collect()
        }
    };
    scale_to_rms(&mut values, rms.value())?;
    Ok(values.into_iter().map(Dimensionless::new).collect())
}

/// Non-overlapping-block Allan variance of a fractional-frequency series.
///
/// `tau_samples` is the number of samples `m` per averaging time. The series
/// must contain at least `2 m` samples; the tail remainder is dropped.
///
/// Terms: PH-20-021
pub fn allan_variance(
    series: &[Dimensionless],
    tau_samples: usize,
) -> Result<Dimensionless, MeasurementError> {
    if tau_samples == 0 {
        return Err(MeasurementError::InvalidParameter(
            "averaging block length must be at least one sample",
        ));
    }
    let blocks = series.len() / tau_samples;
    if blocks < 2 {
        return Err(MeasurementError::InsufficientData(
            "need at least two complete averaging blocks",
        ));
    }
    let mut prefix = Vec::with_capacity(series.len() + 1);
    prefix.push(0.0f64);
    for v in series {
        let x = v.value();
        require_finite(x, "frequency sample")?;
        prefix.push(prefix[prefix.len() - 1] + x);
    }
    let m = tau_samples as f64;
    let mut sum_sq = 0.0;
    let mut previous = (prefix[tau_samples] - prefix[0]) / m;
    for k in 1..blocks {
        let start = k * tau_samples;
        let end = start + tau_samples;
        let current = (prefix[end] - prefix[start]) / m;
        let d = current - previous;
        sum_sq += d * d;
        previous = current;
    }
    let variance = sum_sq / (2.0 * (blocks - 1) as f64);
    require_finite(variance, "Allan variance")?;
    Ok(Dimensionless::new(variance))
}

/// Allan deviation `sqrt(Allan variance)` for `tau_samples` samples per block.
///
/// Terms: PH-20-021
pub fn allan_deviation(
    series: &[Dimensionless],
    tau_samples: usize,
) -> Result<Dimensionless, MeasurementError> {
    let variance = allan_variance(series, tau_samples)?.value();
    Ok(Dimensionless::new(variance.sqrt()))
}

/// Convenience: Allan deviation at physical averaging time `tau` for a series
/// sampled every `sample_interval`. `tau` must be an integer multiple of the
/// interval.
///
/// Terms: PH-20-021
pub fn allan_deviation_at(
    series: &[Dimensionless],
    sample_interval: Time,
    tau: Time,
) -> Result<Dimensionless, MeasurementError> {
    let dt = sample_interval.value();
    let t = tau.value();
    require_finite(dt, "sample interval")?;
    require_finite(t, "averaging time")?;
    if dt <= 0.0 || t <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "sample interval and averaging time must be positive",
        ));
    }
    let ratio = t / dt;
    let rounded = ratio.round();
    if (ratio - rounded).abs() > 1e-9 * rounded.max(1.0) {
        return Err(MeasurementError::OutOfDomain(
            "averaging time must be an integer multiple of the sample interval",
        ));
    }
    allan_deviation(series, rounded as usize)
}
