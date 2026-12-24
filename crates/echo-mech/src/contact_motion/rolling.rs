//! Rolling resistance of a solid sphere on a rigid horizontal plane (PH-03-027).
//!
//! A sphere of mass `m`, radius `R` and moment of inertia `I = κ m R²` rolls
//! without slipping (`v = R ω`) under the rolling resistance moment
//! `M_r = δ F_n = δ m g`. The equivalent resisting force is `F_r = δ m g / R`,
//! and the effective inertia is `m_eff = m (1 + κ)`. Hence
//!
//! ```text
//! a = −F_r / m_eff = −δ g / (R (1 + κ)),
//! d_stop = m_eff v0² / (2 F_r) = (1 + κ) v0² R / (2 δ g),
//! ```
//!
//! and the dissipated energy `M_r θ = δ m g d / R` equals the initial kinetic
//! energy `½ m (1 + κ) v0²`.
//!
//! For a solid sphere `κ = 2/5` (classical rigid-body result; Goldstein,
//! *Classical Mechanics*, rigid-body chapter, bibliographic details not
//! re-opened — 未照合). The lab's rolling resistance ratio `C_rr = δ/R` is a
//! representative value for a hard ball on a hard plane (未照合).
//!
//! Terms: PH-03-027

use echo_core::units::{Acceleration, Energy, Length, Mass, Time, Velocity};

use super::{AngularVelocity, ContactMotionError, ensure_positive};

/// Base rolling resistance ratio `C_rr = δ/R` of the lab scene (hard ball on hard plane, 未照合).
///
/// Terms: PH-03-027
pub const ROLLING_RESISTANCE_RATIO: f64 = 0.002;

/// Inertia factor `κ = I / (m R²)` of a uniform solid sphere, `2/5`.
///
/// Terms: PH-03-027
pub const SOLID_SPHERE_INERTIA_FACTOR: f64 = 0.4;

/// Error type of this module.
///
/// Terms: PH-03-027
pub type RollingError = ContactMotionError;

/// One sample of a rolling sphere.
///
/// Terms: PH-03-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RollingPoint {
    /// Time (s).
    pub time: Time,
    /// Position along the plane (m).
    pub position: Length,
    /// Translational speed (m s^-1).
    pub speed: Velocity,
    /// Angular speed `v/R` (rad s^-1, positive rolling direction).
    pub omega: AngularVelocity,
    /// Roll angle `θ = x/R` (rad).
    pub roll_angle: f64,
}

/// Result of a rolling sphere decelerating under rolling resistance.
///
/// Terms: PH-03-027
#[derive(Debug, Clone, PartialEq)]
pub struct RollingResult {
    /// Time history up to the stop event.
    pub points: Vec<RollingPoint>,
    /// Stop time (s).
    pub stop_time: Time,
    /// Stop distance (m).
    pub stop_distance: Length,
    /// Deceleration magnitude (m s^-2).
    pub deceleration: Acceleration,
    /// Initial kinetic energy (J).
    pub initial_energy: Energy,
    /// Energy dissipated by the rolling resistance moment `M_r θ` (J).
    pub dissipated_energy: Energy,
    /// Maximum `|v − R ω|` over the run (m s^-1).
    pub max_slip_residual: Velocity,
}

/// Simulates a solid sphere rolling without slipping until rolling resistance stops it.
///
/// `inertia_factor` is `κ = I/(m R²)` (2/5 for a solid sphere). `resistance_arm`
/// is `δ` (m), the rolling resistance arm length in `M_r = δ m g`.
///
/// # Errors
///
/// Returns an error for non-positive mass, radius, speed, gravity or arm, or a
/// non-positive inertia factor.
///
/// Terms: PH-03-027
pub fn simulate_rolling(
    mass: Mass,
    radius: Length,
    inertia_factor: f64,
    initial_speed: Velocity,
    gravity: Acceleration,
    resistance_arm: Length,
) -> Result<RollingResult, RollingError> {
    let m = mass.value();
    let r = radius.value();
    let kappa = inertia_factor;
    let v0 = initial_speed.value();
    let g = gravity.value();
    let delta = resistance_arm.value();
    ensure_positive(m, "mass")?;
    ensure_positive(r, "radius")?;
    ensure_positive(kappa, "inertia_factor")?;
    ensure_positive(v0, "initial_speed")?;
    ensure_positive(g, "gravity")?;
    ensure_positive(delta, "resistance_arm")?;

    let inertia = kappa * m * r * r;
    let normal = m * g;
    let moment = delta * normal;
    let effective_mass = m + inertia / (r * r);
    let decel = moment / (r * effective_mass); // magnitude of deceleration (m s^-2)
    let a = -decel;
    let t_est = v0 / decel;
    let dt = t_est / 4000.0;

    let mut x = 0.0;
    let mut v = v0;
    let mut omega = v0 / r;
    let mut theta = 0.0;
    let mut t = 0.0;
    let mut max_residual: f64 = 0.0;
    let mut points = vec![RollingPoint {
        time: Time::new(0.0),
        position: Length::new(0.0),
        speed: Velocity::new(v),
        omega: AngularVelocity::new(omega),
        roll_angle: 0.0,
    }];
    const MAX_STEPS: usize = 100_000;
    let mut steps = 0;
    let (t_stop, x_stop, theta_stop) = loop {
        steps += 1;
        if steps > MAX_STEPS {
            return Err(RollingError::StepLimit);
        }
        let v_new = v + a * dt;
        if v_new <= 0.0 {
            let tau = v / decel;
            let x_stop = x + v * tau + 0.5 * a * tau * tau;
            let omega_new = v_new / r;
            let theta_stop = theta + 0.5 * (omega + omega_new.max(0.0)) * tau;
            // Residual during the final partial step.
            let residual = (v_new - r * omega_new).abs();
            max_residual = max_residual.max(residual);
            points.push(RollingPoint {
                time: Time::new(t + tau),
                position: Length::new(x_stop),
                speed: Velocity::new(0.0),
                omega: AngularVelocity::new(0.0),
                roll_angle: theta_stop,
            });
            break (t + tau, x_stop, theta_stop);
        }
        let x_new = x + 0.5 * (v + v_new) * dt;
        let omega_new = v_new / r;
        theta += 0.5 * (omega + omega_new) * dt;
        let residual = (v_new - r * omega_new).abs();
        max_residual = max_residual.max(residual);
        t += dt;
        x = x_new;
        v = v_new;
        omega = omega_new;
        points.push(RollingPoint {
            time: Time::new(t),
            position: Length::new(x),
            speed: Velocity::new(v),
            omega: AngularVelocity::new(omega),
            roll_angle: theta,
        });
    };

    let initial_energy = 0.5 * m * v0 * v0 + 0.5 * inertia * (v0 / r) * (v0 / r);
    let dissipated = moment * theta_stop;
    let _ = x_stop;
    Ok(RollingResult {
        points,
        stop_time: Time::new(t_stop),
        stop_distance: Length::new(x_stop),
        deceleration: Acceleration::new(decel),
        initial_energy: Energy::new(initial_energy),
        dissipated_energy: Energy::new(dissipated),
        max_slip_residual: Velocity::new(max_residual),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_stop_matches_analytic_and_energy() {
        let m = Mass::new(0.2);
        let r = Length::new(0.05);
        let v0 = Velocity::new(0.5);
        let g = Acceleration::new(9.8);
        let ratio = 0.002;
        let delta = Length::new(ratio * r.value());
        let res = simulate_rolling(m, r, 0.4, v0, g, delta).unwrap();
        let expected = 1.4 * v0.value().powi(2) / (2.0 * ratio * g.value());
        assert!((res.stop_distance.value() - expected).abs() < 1e-8 * expected);
        let ratio_energy = res.dissipated_energy.value() / res.initial_energy.value();
        assert!((ratio_energy - 1.0).abs() < 1e-8);
        assert!(res.max_slip_residual.value() < 1e-12);
    }
}
