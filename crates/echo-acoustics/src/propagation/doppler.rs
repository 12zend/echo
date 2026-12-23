//! Doppler effect for a moving source and observer.
//!
//! T0 (collinear, stationary medium):
//!
//! ```text
//! f' = f (c + v_r) / (c − v_s)
//! ```
//!
//! where `v_s` is positive when the source approaches the observer and `v_r`
//! is positive when the observer approaches the source. For a stationary
//! observer and an arbitrary angle `θ` between the source velocity and the
//! direction from the source to the observer,
//! `f' = f c / (c − v_s cos θ)`.
//!
//! T1 (retarded time): the emission time `t_e` satisfies
//! `t_r − t_e = |x_obs − x_s(t_e)| / c`. Differentiating gives
//! `f_r = f_e / (1 − (v_s/c) · sign(x_obs − x_s))` for collinear motion.
//!
//! Terms: PH-17-017

use std::fmt;

use echo_core::units::{Dimensionless, Frequency, Length, Time, Velocity};

/// Errors from the Doppler module.
///
/// Terms: PH-17-017
#[derive(Debug, Clone, PartialEq)]
pub enum DopplerError {
    /// The source speed is at or above the sound speed; the T0 formula is out of
    /// range (see PH-17-026 for the shock).
    SourceAtOrAboveSoundSpeed,
    /// The prefactor `c + v_r` is not positive.
    InvalidObserverSpeed,
    /// The denominator `c − v_s cos θ` is not positive.
    SingularLaw,
    /// The retarded-time equation did not converge or has no unique root.
    NoRetardedSolution,
    /// Non-physical sound speed or invalid input.
    InvalidState,
}

impl fmt::Display for DopplerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceAtOrAboveSoundSpeed => f.write_str("source speed at or above sound speed"),
            Self::InvalidObserverSpeed => f.write_str("invalid observer speed"),
            Self::SingularLaw => f.write_str("Doppler denominator is not positive"),
            Self::NoRetardedSolution => f.write_str("no unique retarded-time solution"),
            Self::InvalidState => f.write_str("invalid Doppler state"),
        }
    }
}

impl std::error::Error for DopplerError {}

/// Collinear T0 Doppler frequency shift.
///
/// `source_speed_toward_observer` is positive when the source approaches the
/// observer; `observer_speed_toward_source` is positive when the observer
/// approaches the source.
///
/// Terms: PH-17-017
pub fn doppler_collinear(
    emitted: Frequency,
    sound_speed: Velocity,
    source_speed_toward_observer: Velocity,
    observer_speed_toward_source: Velocity,
) -> Result<Frequency, DopplerError> {
    let c = sound_speed.value();
    let vs = source_speed_toward_observer.value();
    let vr = observer_speed_toward_source.value();
    if !c.is_finite() || c <= 0.0 || !vs.is_finite() || !vr.is_finite() {
        return Err(DopplerError::InvalidState);
    }
    if vs >= c {
        return Err(DopplerError::SourceAtOrAboveSoundSpeed);
    }
    let denom = c - vs;
    if denom <= 0.0 {
        return Err(DopplerError::SourceAtOrAboveSoundSpeed);
    }
    if c + vr <= 0.0 {
        return Err(DopplerError::InvalidObserverSpeed);
    }
    Ok(Frequency::new(emitted.value() * (c + vr) / denom))
}

/// Stationary-observer Doppler frequency at an angle to the source velocity.
///
/// `cos_theta` is the cosine of the angle between the source velocity and the
/// direction from the source toward the observer (`+1` approaching).
///
/// Terms: PH-17-017
pub fn doppler_stationary_observer_at_angle(
    emitted: Frequency,
    sound_speed: Velocity,
    source_speed: Velocity,
    cos_theta: Dimensionless,
) -> Result<Frequency, DopplerError> {
    let c = sound_speed.value();
    let vs = source_speed.value();
    let denom = c - vs * cos_theta.value();
    if !c.is_finite() || c <= 0.0 || !denom.is_finite() || denom <= 0.0 {
        return Err(DopplerError::SingularLaw);
    }
    Ok(Frequency::new(emitted.value() * c / denom))
}

/// A source moving at constant velocity along one line.
///
/// Terms: PH-17-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MovingSource {
    /// Position at `t = 0` (m).
    pub initial_position: Length,
    /// Constant velocity, positive toward increasing position (m s⁻¹).
    pub velocity: Velocity,
}

impl MovingSource {
    /// Position at time `t`.
    ///
    /// Terms: PH-17-017
    pub fn position_at(&self, t: Time) -> Length {
        Length::new(self.initial_position.value() + self.velocity.value() * t.value())
    }
}

/// Solves the retarded emission time `t_e` for a collinear moving source:
/// `t_r − t_e = |x_obs − x_s(t_e)| / c`.
///
/// Terms: PH-17-017
pub fn retarded_emission_time(
    receiver_time: Time,
    observer_position: Length,
    source: &MovingSource,
    sound_speed: Velocity,
) -> Result<Time, DopplerError> {
    let c = sound_speed.value();
    let v = source.velocity.value();
    if !c.is_finite() || c <= 0.0 || !v.is_finite() || v.abs() >= c {
        return Err(DopplerError::InvalidState);
    }
    let t_r = receiver_time.value();
    let x_obs = observer_position.value();
    let g = |te: f64| {
        let d = x_obs - (source.initial_position.value() + v * te);
        te + d.abs() / c - t_r
    };
    // Newton iteration is a contraction for |v| < c.
    let mut te = t_r;
    for _ in 0..80 {
        let d = x_obs - (source.initial_position.value() + v * te);
        let sgn = if d >= 0.0 { 1.0 } else { -1.0 };
        let gv = g(te);
        let dg = 1.0 - (v / c) * sgn;
        if dg.abs() < 1.0e-14 {
            return Err(DopplerError::NoRetardedSolution);
        }
        let step = gv / dg;
        te -= step;
        if step.abs() < 1.0e-15 * (1.0 + te.abs()) {
            return Ok(Time::new(te));
        }
    }
    Err(DopplerError::NoRetardedSolution)
}

/// Received frequency from the derivative of the retarded-time relation for a
/// stationary collinear observer.
///
/// Terms: PH-17-017
pub fn received_frequency_stationary_observer(
    emitted: Frequency,
    receiver_time: Time,
    observer_position: Length,
    source: &MovingSource,
    sound_speed: Velocity,
) -> Result<Frequency, DopplerError> {
    let te = retarded_emission_time(receiver_time, observer_position, source, sound_speed)?;
    let c = sound_speed.value();
    let v = source.velocity.value();
    let d = observer_position.value() - source.position_at(te).value();
    let sgn = if d >= 0.0 { 1.0 } else { -1.0 };
    let dtr_dte = 1.0 - (v / c) * sgn;
    if dtr_dte <= 0.0 {
        return Err(DopplerError::SourceAtOrAboveSoundSpeed);
    }
    Ok(Frequency::new(emitted.value() / dtr_dte))
}

/// Radius of the spherical wavefront emitted at `emission_time` and observed at
/// `receiver_time`, `r = c (t_r − t_e)`.
///
/// Terms: PH-17-017
pub fn wavefront_radius(
    receiver_time: Time,
    emission_time: Time,
    sound_speed: Velocity,
) -> Result<Length, DopplerError> {
    let dt = receiver_time.value() - emission_time.value();
    if dt < 0.0 || !dt.is_finite() || sound_speed.value() <= 0.0 {
        return Err(DopplerError::InvalidState);
    }
    Ok(Length::new(sound_speed.value() * dt))
}
