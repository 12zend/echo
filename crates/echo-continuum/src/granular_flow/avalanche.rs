//! Coulomb block sliding on a planar slope with start/stop hysteresis (T1).
//!
//! A block starts sliding when `tan(theta) > mu_s` and, while sliding, obeys
//! `d^2 s / dt^2 = g (sin(theta) - mu_k cos(theta))`. Because `mu_s > mu_k`,
//! the start angle `atan(mu_s)` is larger than the stop angle `atan(mu_k)`.
//!
//! Terms: PH-04-026

use echo_core::units::{Acceleration, Dimensionless, Length, Time, Velocity};

use super::{GranularFlowError, non_negative, positive};

/// Start-slope threshold `theta_start = atan(mu_s)`.
///
/// Terms: PH-04-026
pub fn start_slope_threshold(
    static_friction: Dimensionless,
) -> Result<Dimensionless, GranularFlowError> {
    let mu = non_negative("static_friction", static_friction.value())?;
    Ok(Dimensionless::new(mu.atan()))
}

/// Stop-slope threshold `theta_stop = atan(mu_k)`.
///
/// Terms: PH-04-026
pub fn stop_slope_threshold(
    kinetic_friction: Dimensionless,
) -> Result<Dimensionless, GranularFlowError> {
    let mu = non_negative("kinetic_friction", kinetic_friction.value())?;
    Ok(Dimensionless::new(mu.atan()))
}

/// Sliding acceleration `a = g (sin(theta) - mu_k cos(theta))` along the slope.
///
/// Terms: PH-04-026
pub fn sliding_acceleration(
    slope_angle: Dimensionless,
    kinetic_friction: Dimensionless,
    gravity: Acceleration,
) -> Result<Acceleration, GranularFlowError> {
    let theta = slope_angle.value();
    if !theta.is_finite() || !(0.0..core::f64::consts::FRAC_PI_2).contains(&theta) {
        return Err(GranularFlowError::InvalidParameter("slope_angle"));
    }
    let mu = non_negative("kinetic_friction", kinetic_friction.value())?;
    let g = positive("gravity", gravity.value())?;
    Ok(Acceleration::new(g * (theta.sin() - mu * theta.cos())))
}

/// One sample of the block trajectory.
///
/// Terms: PH-04-026
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlideSample {
    /// Time (s).
    pub time: Time,
    /// Distance down the slope (m).
    pub distance: Length,
    /// Speed down the slope (m s^-1).
    pub speed: Velocity,
    /// Whether the block is sliding at this sample.
    pub sliding: bool,
}

/// Integrates the Coulomb block on a slope from rest for `steps` steps.
///
/// The block starts only if `tan(theta) > mu_s`, and stops again if its speed
/// would change sign while the slope is below the start threshold. Returns
/// the trajectory; a non-positive time step or invalid friction is an error.
///
/// Terms: PH-04-026
pub fn block_slide(
    slope_angle: Dimensionless,
    static_friction: Dimensionless,
    kinetic_friction: Dimensionless,
    gravity: Acceleration,
    dt: Time,
    steps: usize,
) -> Result<Vec<SlideSample>, GranularFlowError> {
    let theta = slope_angle.value();
    if !theta.is_finite() || !(0.0..core::f64::consts::FRAC_PI_2).contains(&theta) {
        return Err(GranularFlowError::InvalidParameter("slope_angle"));
    }
    let mu_s = non_negative("static_friction", static_friction.value())?;
    let mu_k = non_negative("kinetic_friction", kinetic_friction.value())?;
    let g = positive("gravity", gravity.value())?;
    let h = positive("dt", dt.value())?;
    if steps == 0 {
        return Err(GranularFlowError::InvalidParameter("steps"));
    }
    let starts = theta.tan() > mu_s;
    let a = g * (theta.sin() - mu_k * theta.cos());
    let mut s = 0.0_f64;
    let mut v = 0.0_f64;
    let mut sliding = starts;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(SlideSample {
        time: Time::new(0.0),
        distance: Length::new(0.0),
        speed: Velocity::new(0.0),
        sliding,
    });
    for i in 1..=steps {
        if sliding {
            // Constant-acceleration kinematics (velocity Verlet step).
            let s_new = s + v * h + 0.5 * a * h * h;
            let v_new = v + a * h;
            if v_new <= 0.0 && a < 0.0 {
                s = s_new;
                v = 0.0;
                sliding = false;
            } else {
                s = s_new;
                v = v_new;
            }
        }
        out.push(SlideSample {
            time: Time::new(i as f64 * h),
            distance: Length::new(s),
            speed: Velocity::new(v),
            sliding,
        });
    }
    Ok(out)
}
