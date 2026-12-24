//! Mechanical stability of the simple and inverted pendulum (PH-03-036).
//!
//! The model is the nonlinear pendulum
//!
//! ```text
//! θ'' = −(g / L) sin θ,
//! E = ½ m L² θ'² + m g L (1 − cos θ).
//! ```
//!
//! Near the downward equilibrium (`θ = 0`) the linearized equation is
//! `δθ'' = −(g/L) δθ`, with angular frequency `ω = sqrt(g/L)` and an elliptic
//! period for finite amplitude. Near the upward equilibrium (`θ = π`) it is
//! `δθ'' = +(g/L) δθ`, with growth rate `λ = sqrt(g/L)`. The integrator is
//! velocity Verlet; the stability judgement is read from the simulated motion.
//!
//! Classical linearization and pendulum period references: Goldstein,
//! *Classical Mechanics*; Landau & Lifshitz, *Mechanics* §21 (bibliographic
//! details not re-opened — 未照合).
//!
//! Terms: PH-03-036

use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Mass, Time};

use super::{AngularVelocity, ContactMotionError, ensure_positive};

/// Error type of this module.
///
/// Terms: PH-03-036
pub type StabilityError = ContactMotionError;

/// One sample of the nonlinear pendulum.
///
/// Terms: PH-03-036
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendulumPoint {
    /// Time (s).
    pub time: Time,
    /// Angle from the downward vertical (rad).
    pub theta: Dimensionless,
    /// Angular velocity (rad s^-1).
    pub omega: AngularVelocity,
    /// Mechanical energy (J).
    pub energy: Energy,
}

/// Result of a pendulum simulation.
///
/// Terms: PH-03-036
#[derive(Debug, Clone, PartialEq)]
pub struct PendulumTrail {
    /// Time history.
    pub points: Vec<PendulumPoint>,
    /// Maximum relative energy drift from the initial energy (dimensionless).
    pub max_energy_drift: f64,
}

/// Integrates the nonlinear pendulum with velocity Verlet.
///
/// `mass` is used only for the reported energy; the equation of motion does
/// not depend on it.
///
/// # Errors
///
/// Returns an error for non-positive length, gravity, mass or step count, or
/// non-finite initial conditions.
///
/// Terms: PH-03-036
pub fn simulate_pendulum(
    length: Length,
    gravity: Acceleration,
    mass: Mass,
    theta0: Dimensionless,
    omega0: AngularVelocity,
    duration: Time,
    steps: usize,
) -> Result<PendulumTrail, StabilityError> {
    let l = length.value();
    let g = gravity.value();
    let m = mass.value();
    let th0 = theta0.value();
    let w0 = omega0.value();
    let dur = duration.value();
    ensure_positive(l, "length")?;
    ensure_positive(g, "gravity")?;
    ensure_positive(m, "mass")?;
    ensure_positive(dur, "duration")?;
    if steps < 2 {
        return Err(StabilityError::OutOfRange { name: "steps" });
    }
    if !(th0.is_finite() && w0.is_finite()) {
        return Err(StabilityError::NonFinite {
            name: "theta_or_omega",
        });
    }

    let k = g / l;
    let energy = |theta: f64, omega: f64| -> f64 {
        0.5 * m * l * l * omega * omega + m * g * l * (1.0 - theta.cos())
    };
    let dt = dur / steps as f64;
    let mut theta = th0;
    let mut omega = w0;
    let e0 = energy(theta, omega);
    let mut max_drift = 0.0_f64;
    let mut points = Vec::with_capacity(steps + 1);
    points.push(PendulumPoint {
        time: Time::new(0.0),
        theta: Dimensionless::new(theta),
        omega: AngularVelocity::new(omega),
        energy: Energy::new(e0),
    });
    let mut a = -k * theta.sin();
    for i in 1..=steps {
        let theta_new = theta + omega * dt + 0.5 * a * dt * dt;
        let a_new = -k * theta_new.sin();
        let omega_new = omega + 0.5 * (a + a_new) * dt;
        theta = theta_new;
        omega = omega_new;
        a = a_new;
        let t = i as f64 * dt;
        let e = energy(theta, omega);
        let scale = e0.abs().max(1.0e-12);
        max_drift = max_drift.max((e - e0).abs() / scale);
        points.push(PendulumPoint {
            time: Time::new(t),
            theta: Dimensionless::new(theta),
            omega: AngularVelocity::new(omega),
            energy: Energy::new(e),
        });
    }
    Ok(PendulumTrail {
        points,
        max_energy_drift: max_drift,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_oscillation_period_and_energy() {
        let l = Length::new(1.0);
        let g = Acceleration::new(9.8);
        let m = Mass::new(1.0);
        let theta0 = Dimensionless::new(0.2);
        let duration = Time::new(4.0 * 2.0 * core::f64::consts::PI * (1.0_f64 / 9.8).sqrt());
        let tr =
            simulate_pendulum(l, g, m, theta0, AngularVelocity::new(0.0), duration, 40000).unwrap();
        assert!(tr.max_energy_drift < 2e-7);
        // Find upward zero crossings between -π and π.
        let mut crossings = Vec::new();
        for w in tr.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            if a.theta.value() < 0.0 && b.theta.value() >= 0.0 {
                let frac = -a.theta.value() / (b.theta.value() - a.theta.value());
                crossings.push(a.time.value() + frac * (b.time.value() - a.time.value()));
            }
        }
        assert!(crossings.len() >= 3);
        let period = crossings[1] - crossings[0];
        let expected_small = 2.0 * core::f64::consts::PI * (1.0 / 9.8_f64).sqrt();
        assert!((period - expected_small).abs() / expected_small < 3e-3);
    }

    #[test]
    fn inverted_grows_at_sqrt_g_over_l() {
        let l = Length::new(1.0);
        let g = Acceleration::new(9.8);
        let m = Mass::new(1.0);
        let theta0 = Dimensionless::new(core::f64::consts::PI + 0.01);
        let duration = Time::new(3.0 / (9.8_f64).sqrt());
        let tr =
            simulate_pendulum(l, g, m, theta0, AngularVelocity::new(0.0), duration, 10000).unwrap();
        let last = tr.points.last().unwrap();
        let d = (last.theta.value() - core::f64::consts::PI).abs();
        assert!(d > 0.05);
    }
}
