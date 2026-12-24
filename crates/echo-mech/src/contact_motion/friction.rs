//! Coulomb friction, sliding on an incline and stopping on a horizontal plane.
//!
//! Models (PH-03-024, PH-03-056):
//!
//! - A block at rest on an incline of angle `θ`: it stays at rest while
//!   `tan θ ≤ μ_s` (and `g (sin θ − μ_k cos θ) > 0` once moving). The static
//!   threshold is `tan θ_s = μ_s`.
//! - Once sliding, the acceleration along the incline is
//!   `a = g (sin θ − μ_k cos θ)`.
//! - A block sliding on a level plane with initial speed `v0` decelerates at
//!   `μ_k g` and stops after `d = v0² / (2 μ_k g)`; the work of friction is
//!   `μ_k m g d = ½ m v0²`.
//!
//! The base coefficients below are representative dry-contact values for the
//! lab scene; they were not verified against a materials handbook in this task
//! (未照合). Counterfactual lab parameters scale them (ADR-0003 §1).
//!
//! Terms: PH-03-024, PH-03-056

use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Mass, Time, Velocity};

use super::{ContactMotionError, ensure_non_negative, ensure_positive};

/// Base static friction coefficient of the lab scene (representative dry contact, 未照合).
///
/// Terms: PH-03-024, PH-03-056
pub const BASE_STATIC_FRICTION: f64 = 0.60;

/// Base kinetic friction coefficient of the lab scene (representative dry contact, 未照合).
///
/// Terms: PH-03-024, PH-03-056
pub const BASE_KINETIC_FRICTION: f64 = 0.30;

/// Error type of this module.
///
/// Terms: PH-03-024, PH-03-056
pub type FrictionError = ContactMotionError;

/// One sample of a sliding block.
///
/// Terms: PH-03-024, PH-03-056
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlidePoint {
    /// Time (s).
    pub time: Time,
    /// Position along the motion (m).
    pub position: Length,
    /// Speed (m s^-1).
    pub speed: Velocity,
}

/// Result of a horizontal sliding stop.
///
/// Terms: PH-03-056
#[derive(Debug, Clone, PartialEq)]
pub struct SlideResult {
    /// Time history up to the stop event.
    pub points: Vec<SlidePoint>,
    /// Time when the block stops (s).
    pub stop_time: Time,
    /// Distance travelled until it stops (m).
    pub stop_distance: Length,
    /// Magnitude of the deceleration `μ_k g` (m s^-2).
    pub deceleration: Acceleration,
    /// Work dissipated by friction `μ_k m g d` (J).
    pub friction_work: Energy,
}

/// Returns the static friction threshold angle `atan(μ_s)` (rad).
///
/// # Errors
///
/// Returns [`FrictionError::NonFinite`] or [`FrictionError::OutOfRange`] for invalid `μ_s`.
///
/// Terms: PH-03-024
pub fn static_threshold_angle(mu_s: f64) -> Result<Dimensionless, FrictionError> {
    ensure_finite_mu(mu_s, "mu_s")?;
    Ok(Dimensionless::new(mu_s.atan()))
}

fn ensure_finite_mu(mu: f64, name: &'static str) -> Result<(), FrictionError> {
    ensure_non_negative(mu, name)?;
    Ok(())
}

/// Whether a block initially at rest on an incline starts to slide.
///
/// Sliding starts when the slope exceeds the static threshold (`tan θ > μ_s`)
/// and gravity along the slope overcomes kinetic friction
/// (`g (sin θ − μ_k cos θ) > 0`).
///
/// # Errors
///
/// Returns an error for non-finite inputs or non-positive gravity.
///
/// Terms: PH-03-024, PH-03-056
pub fn starts_to_slide(
    theta: Dimensionless,
    mu_s: f64,
    mu_k: f64,
    gravity: Acceleration,
) -> Result<bool, FrictionError> {
    let angle = theta.value();
    if !angle.is_finite() {
        return Err(FrictionError::NonFinite { name: "theta" });
    }
    ensure_finite_mu(mu_s, "mu_s")?;
    ensure_finite_mu(mu_k, "mu_k")?;
    ensure_positive(gravity.value(), "gravity")?;
    if angle <= 0.0 || angle >= core::f64::consts::FRAC_PI_2 {
        if angle == 0.0 {
            return Ok(false);
        }
        return Err(FrictionError::OutOfRange { name: "theta" });
    }
    let tan = angle.tan();
    let along = angle.sin() - mu_k * angle.cos();
    Ok(tan > mu_s && along > 0.0)
}

/// Acceleration along an incline while sliding: `a = g (sin θ − μ_k cos θ)`.
///
/// # Errors
///
/// Returns an error for invalid angle, friction or gravity.
///
/// Terms: PH-03-024, PH-03-056
pub fn incline_acceleration(
    theta: Dimensionless,
    mu_k: f64,
    gravity: Acceleration,
) -> Result<Acceleration, FrictionError> {
    let angle = theta.value();
    if !(angle.is_finite() && angle > 0.0 && angle < core::f64::consts::FRAC_PI_2) {
        return Err(FrictionError::OutOfRange { name: "theta" });
    }
    ensure_finite_mu(mu_k, "mu_k")?;
    ensure_positive(gravity.value(), "gravity")?;
    Ok(Acceleration::new(
        gravity.value() * (angle.sin() - mu_k * angle.cos()),
    ))
}

/// Result of an incline simulation starting from rest.
///
/// Terms: PH-03-024
#[derive(Debug, Clone, PartialEq)]
pub struct InclineResult {
    /// Whether the block slides.
    pub slides: bool,
    /// Acceleration along the incline (m s^-2, zero when at rest).
    pub acceleration: Acceleration,
    /// Time history; two identical rest samples when the block does not slide.
    pub points: Vec<SlidePoint>,
}

/// Simulates a block released from rest on an incline for `duration` seconds.
///
/// # Errors
///
/// Returns an error for invalid inputs.
///
/// Terms: PH-03-024
pub fn simulate_incline(
    theta: Dimensionless,
    mu_s: f64,
    mu_k: f64,
    gravity: Acceleration,
    duration: Time,
    steps: usize,
) -> Result<InclineResult, FrictionError> {
    ensure_positive(duration.value(), "duration")?;
    if steps < 2 {
        return Err(FrictionError::OutOfRange { name: "steps" });
    }
    let slides = starts_to_slide(theta, mu_s, mu_k, gravity)?;
    if !slides {
        return Ok(InclineResult {
            slides: false,
            acceleration: Acceleration::new(0.0),
            points: vec![
                SlidePoint {
                    time: Time::new(0.0),
                    position: Length::new(0.0),
                    speed: Velocity::new(0.0),
                },
                SlidePoint {
                    time: duration,
                    position: Length::new(0.0),
                    speed: Velocity::new(0.0),
                },
            ],
        });
    }
    let a = incline_acceleration(theta, mu_k, gravity)?.value();
    let dt = duration.value() / steps as f64;
    let mut points = Vec::with_capacity(steps + 1);
    let mut x = 0.0;
    let mut v = 0.0;
    points.push(SlidePoint {
        time: Time::new(0.0),
        position: Length::new(x),
        speed: Velocity::new(v),
    });
    for i in 1..=steps {
        let v_new = v + a * dt;
        x += 0.5 * (v + v_new) * dt;
        v = v_new;
        points.push(SlidePoint {
            time: Time::new(i as f64 * dt),
            position: Length::new(x),
            speed: Velocity::new(v),
        });
    }
    Ok(InclineResult {
        slides: true,
        acceleration: Acceleration::new(a),
        points,
    })
}

/// Simulates a block sliding on a level plane until it stops.
///
/// The motion is integrated with velocity Verlet and an exact stop event; the
/// time step is chosen from the estimate `v0 / (μ_k g)`.
///
/// # Errors
///
/// Returns an error for non-positive speed, mass, gravity or kinetic friction.
///
/// Terms: PH-03-056
pub fn simulate_slide(
    mass: Mass,
    initial_speed: Velocity,
    mu_k: f64,
    gravity: Acceleration,
) -> Result<SlideResult, FrictionError> {
    ensure_positive(mass.value(), "mass")?;
    ensure_positive(initial_speed.value(), "initial_speed")?;
    ensure_positive(gravity.value(), "gravity")?;
    ensure_positive(mu_k, "mu_k")?;
    let v0 = initial_speed.value();
    let m = mass.value();
    let g = gravity.value();
    let a = -mu_k * g;
    let t_est = v0 / (-a);
    let dt = t_est / 4000.0;
    let decel = -a;

    let mut x = 0.0;
    let mut v = v0;
    let mut t = 0.0;
    let mut points = vec![SlidePoint {
        time: Time::new(0.0),
        position: Length::new(0.0),
        speed: Velocity::new(v),
    }];
    const MAX_STEPS: usize = 100_000;
    let mut steps = 0;
    let (t_stop, x_stop) = loop {
        steps += 1;
        if steps > MAX_STEPS {
            return Err(FrictionError::StepLimit);
        }
        let v_new = v + a * dt;
        if v_new <= 0.0 {
            let tau = v / decel;
            let x_stop = x + v * tau + 0.5 * a * tau * tau;
            points.push(SlidePoint {
                time: Time::new(t + tau),
                position: Length::new(x_stop),
                speed: Velocity::new(0.0),
            });
            break (t + tau, x_stop);
        }
        let x_new = x + 0.5 * (v + v_new) * dt;
        t += dt;
        x = x_new;
        v = v_new;
        points.push(SlidePoint {
            time: Time::new(t),
            position: Length::new(x),
            speed: Velocity::new(v),
        });
    };
    let work = mu_k * m * g * x_stop;
    Ok(SlideResult {
        points,
        stop_time: Time::new(t_stop),
        stop_distance: Length::new(x_stop),
        deceleration: Acceleration::new(decel),
        friction_work: Energy::new(work),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn static_threshold_matches_atan_mu() {
        let theta = static_threshold_angle(0.5).unwrap().value();
        assert!((theta.tan() - 0.5).abs() < 1e-12);
        assert!((theta - 0.5_f64.atan()).abs() < 1e-14);
    }

    #[test]
    fn slide_stops_at_analytic_distance_and_work() {
        let m = Mass::new(2.0);
        let v0 = Velocity::new(3.0);
        let g = Acceleration::new(9.8);
        let mu = 0.4;
        let r = simulate_slide(m, v0, mu, g).unwrap();
        let expected = v0.value().powi(2) / (2.0 * mu * g.value());
        assert!((r.stop_distance.value() - expected).abs() < 1e-8 * expected);
        let ke = 0.5 * m.value() * v0.value().powi(2);
        assert!((r.friction_work.value() - ke).abs() < 1e-7 * ke);
    }

    #[test]
    fn incline_threshold_and_acceleration() {
        let g = Acceleration::new(9.8);
        let mu_s: f64 = 0.6;
        let mu_k: f64 = 0.3;
        let theta = Dimensionless::new(mu_s.atan() - 1e-4);
        assert!(!starts_to_slide(theta, mu_s, mu_k, g).unwrap());
        let theta = Dimensionless::new(mu_s.atan() + 1e-4);
        assert!(starts_to_slide(theta, mu_s, mu_k, g).unwrap());
        let a = incline_acceleration(Dimensionless::new(0.8), mu_k, g)
            .unwrap()
            .value();
        let expected = 9.8 * (0.8_f64.sin() - 0.3 * 0.8_f64.cos());
        assert!((a - expected).abs() < 1e-12);
    }
}
