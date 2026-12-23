//! Dead-time losses for counting detectors (PH-20-014).
//!
//! For a Poisson arrival process of true rate `n` and dead time `tau`:
//!
//! - Non-paralyzable: an event is counted only if it arrives at least `tau`
//!   after the last counted event. The observed rate is
//!   `m = n / (1 + n tau)`.
//! - Paralyzable: every arrival during the dead time restarts the dead time.
//!   An event is counted only if it arrives at least `tau` after the previous
//!   *arrival*; the observed rate is `m = n exp(-n tau)`.
//!
//! These standard expressions are attributed in card PH-20-014 §2 (T0, T1) to
//! G. F. Knoll, *Radiation Detection and Measurement* (edition not recorded;
//! the original text was not opened here: unverified citation). The formulas
//! themselves are checked against the event-list state machine in tests.
//!
//! Both models are also implemented directly as event-list state machines, and
//! the tests compare the Monte Carlo event lists against the closed forms.
//!
//! Terms: PH-20-014

use echo_core::rng::Rng;
use echo_core::units::{Frequency, Time};

use super::{MeasurementError, require_finite};

/// Dead-time model of a counting detector.
///
/// Terms: PH-20-014
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadTimeModel {
    /// Each counted event locks out the detector for `tau`; arrivals in the
    /// lockout are ignored and do not extend it.
    NonParalyzable,
    /// Every arrival during the lockout restarts the lockout for `tau` from
    /// that arrival.
    Paralyzable,
}

fn validate_rate_and_tau(true_rate: Frequency, tau: Time) -> Result<(f64, f64), MeasurementError> {
    let n = true_rate.value();
    let t = tau.value();
    require_finite(n, "true event rate")?;
    require_finite(t, "dead time")?;
    if n < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "true event rate must be non-negative",
        ));
    }
    if t < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "dead time must be non-negative",
        ));
    }
    Ok((n, t))
}

/// Observed count rate for a Poisson arrival process.
///
/// Non-paralyzable: `m = n / (1 + n tau)`.
/// Paralyzable: `m = n exp(-n tau)`.
///
/// Terms: PH-20-014
pub fn observed_rate(
    true_rate: Frequency,
    tau: Time,
    model: DeadTimeModel,
) -> Result<Frequency, MeasurementError> {
    let (n, t) = validate_rate_and_tau(true_rate, tau)?;
    let m = match model {
        DeadTimeModel::NonParalyzable => n / (1.0 + n * t),
        DeadTimeModel::Paralyzable => n * (-n * t).exp(),
    };
    require_finite(m, "observed rate")?;
    Ok(Frequency::new(m))
}

/// Applies the dead-time state machine to a sorted list of arrival times.
///
/// `arrivals` must be strictly increasing. Returns the detected arrival times.
///
/// Terms: PH-20-014
pub fn filter_events(
    arrivals: &[Time],
    tau: Time,
    model: DeadTimeModel,
) -> Result<Vec<Time>, MeasurementError> {
    let t = tau.value();
    require_finite(t, "dead time")?;
    if t < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "dead time must be non-negative",
        ));
    }
    let mut previous: Option<f64> = None;
    for a in arrivals {
        let v = a.value();
        require_finite(v, "arrival time")?;
        if let Some(p) = previous
            && v <= p
        {
            return Err(MeasurementError::OutOfDomain(
                "arrival times must be strictly increasing",
            ));
        }
        previous = Some(v);
    }

    let mut detected = Vec::new();
    let mut last_reference: Option<f64> = None;
    for a in arrivals {
        let v = a.value();
        match model {
            DeadTimeModel::NonParalyzable => {
                // Ignored arrivals do not update the reference time.
                if last_reference.is_none_or(|r| v >= r + t) {
                    detected.push(*a);
                    last_reference = Some(v);
                }
            }
            DeadTimeModel::Paralyzable => {
                // Every arrival updates the reference time (restarts lockout).
                if last_reference.is_none_or(|r| v >= r + t) {
                    detected.push(*a);
                }
                last_reference = Some(v);
            }
        }
    }
    Ok(detected)
}

/// Simulates a Poisson arrival process and counts detections over `duration`.
///
/// Inter-arrival times are exponential with rate `true_rate`, drawn from the
/// counter-based [`Rng`] (`uniform_f64(0, event_index, 0)`), so the result is
/// a deterministic function of `(seed, stream, parameters)`.
///
/// Terms: PH-20-014
pub fn monte_carlo_count(
    rng: Rng,
    true_rate: Frequency,
    tau: Time,
    model: DeadTimeModel,
    duration: Time,
) -> Result<u64, MeasurementError> {
    let (n, t) = validate_rate_and_tau(true_rate, tau)?;
    let d = duration.value();
    require_finite(d, "duration")?;
    if d <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "duration must be positive",
        ));
    }
    if n == 0.0 {
        return Ok(0);
    }
    if n * d > 1.0e8 {
        return Err(MeasurementError::OutOfDomain(
            "expected event count exceeds the explicit event-list limit (1e8)",
        ));
    }

    let mut count = 0u64;
    let mut time = 0.0f64;
    let mut index = 0u32;
    let mut last_reference: Option<f64> = None;
    loop {
        let u = rng.uniform_f64(0, index, 0);
        index = index
            .checked_add(1)
            .ok_or(MeasurementError::OutOfDomain("too many events"))?;
        // 1 - u lies in (0, 1], so the logarithm is finite.
        let gap = -(1.0 - u).ln() / n;
        time += gap;
        if time > d {
            break;
        }
        match model {
            DeadTimeModel::NonParalyzable => {
                if last_reference.is_none_or(|r| time >= r + t) {
                    count += 1;
                    last_reference = Some(time);
                }
            }
            DeadTimeModel::Paralyzable => {
                if last_reference.is_none_or(|r| time >= r + t) {
                    count += 1;
                }
                last_reference = Some(time);
            }
        }
    }
    Ok(count)
}

/// Monte Carlo count rate `count / duration` over `duration`.
///
/// Terms: PH-20-014
pub fn monte_carlo_rate(
    rng: Rng,
    true_rate: Frequency,
    tau: Time,
    model: DeadTimeModel,
    duration: Time,
) -> Result<Frequency, MeasurementError> {
    let count = monte_carlo_count(rng, true_rate, tau, model, duration)?;
    Ok(Frequency::new(count as f64 / duration.value()))
}
