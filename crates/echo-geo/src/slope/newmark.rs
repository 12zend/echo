//! Newmark sliding block (card PH-13-016, tier T2: sliding after the failure).
//!
//! A rigid block rests on a slope whose static resistance is an acceleration `a_y` (the yield
//! acceleration, for an infinite slope `a_y = (FS_static − 1) g sin β`). When the ground accelerates
//! with `a(t)` downslope, the block slides relative to the ground while `v > 0` and the relative
//! acceleration is
//!
//! - `a(t) − a_y` while sliding or while `a(t) > a_y`,
//! - zero otherwise (the block stays at rest).
//!
//! The block never slides back up, so the relative velocity is clamped at zero.
//!
//! Source: Newmark, N. M. (1965), "Effects of earthquakes on dams and embankments", Géotechnique
//! 15(2). Unverified: the text was not opened for this implementation.
//!
//! Terms: PH-13-016

use echo_core::units::{Acceleration, Length, Time};

use super::{SlopeError, check_positive};

/// Analytic displacement of a sliding block under a rectangular ground pulse of acceleration
/// `pulse_acc` and duration `duration`, starting from rest.
///
/// # Errors
///
/// Returns [`SlopeError`] when the yield acceleration is not positive or the duration is not
/// positive.
///
/// Terms: PH-13-016
pub fn rectangular_pulse_displacement(
    yield_acc: Acceleration,
    pulse_acc: Acceleration,
    duration: Time,
) -> Result<Length, SlopeError> {
    check_positive("yield acceleration", yield_acc.value())?;
    check_positive("duration", duration.value())?;
    let a_y = yield_acc.value();
    let excess = pulse_acc.value() - a_y;
    if excess <= 0.0 {
        return Ok(Length::new(0.0));
    }
    let t = duration.value();
    // Accelerating phase d1 = excess t²/2; decelerating phase at −a_y from the speed excess·t.
    let d = excess * t * t / 2.0 * (1.0 + excess / a_y);
    Ok(Length::new(d))
}

/// Displacement of a sliding block under a ground acceleration `ground(t)`, from rest, by explicit
/// time stepping with step `dt` until `t_end`.
///
/// The displacement is integrated with the trapezoid rule on the velocity. The result converges to
/// the analytic value at first order in `dt`.
///
/// # Errors
///
/// Returns [`SlopeError`] when the yield acceleration, the step or the end time is not positive.
///
/// Terms: PH-13-016
pub fn sliding_displacement<F>(
    yield_acc: Acceleration,
    ground: F,
    dt: Time,
    t_end: Time,
) -> Result<Length, SlopeError>
where
    F: Fn(Time) -> Acceleration,
{
    check_positive("yield acceleration", yield_acc.value())?;
    check_positive("time step", dt.value())?;
    check_positive("end time", t_end.value())?;
    let a_y = yield_acc.value();
    let h = dt.value();
    let steps = (t_end.value() / h).round() as usize;
    let mut v = 0.0_f64;
    let mut d = 0.0_f64;
    for k in 0..steps {
        let a = ground(Time::new(k as f64 * h)).value();
        // While sliding the block decelerates by a_y against a ground that is at rest.
        let relative = if v > 0.0 || a > a_y { a - a_y } else { 0.0 };
        let v_next = (v + relative * h).max(0.0);
        d += 0.5 * (v + v_next) * h;
        v = v_next;
    }
    Ok(Length::new(d))
}
