//! Independent particles under constant gravity integrated with velocity Verlet.
//!
//! Terms: PH-01-009

use echo_core::units::{Acceleration, Length, Mass, Time, Velocity};

use super::FoundationsError;

/// Result of two independent particles under gravity.
///
/// Terms: PH-01-009
#[derive(Debug, Clone, PartialEq)]
pub struct BallisticRun {
    /// Mass of each particle (kg).
    pub masses: Vec<Mass>,
    /// Initial `(vx, vy)` of each particle (m s^-1).
    pub initial_velocities: Vec<(Velocity, Velocity)>,
    /// Sample times (s).
    pub times: Vec<Time>,
    /// Trajectories `(x, y)` in metres for each particle, aligned with `times`.
    pub positions: Vec<Vec<(Length, Length)>>,
}

/// Integrates two independent particles with masses 1 kg and 2 kg and initial velocities
/// `(0, v)` and `(0.5 v, v)` under `a = (0, -g)`.
///
/// Velocity Verlet is exact for a constant acceleration, so the trajectories can be
/// compared with the closed-form parabola and the masses with their initial sum.
///
/// Terms: PH-01-009
pub fn ballistic_two_particles(
    gravity: Acceleration,
    launch_speed: Velocity,
    duration: Time,
    steps: usize,
) -> Result<BallisticRun, FoundationsError> {
    let g = gravity.value();
    let v = launch_speed.value();
    let t_end = duration.value();
    if !(g.is_finite() && g >= 0.0) {
        return Err(FoundationsError::new(
            "gravity must be finite and non-negative",
        ));
    }
    if !(v.is_finite() && t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new(
            "speed must be finite and duration positive",
        ));
    }
    if steps == 0 {
        return Err(FoundationsError::new("steps must be >= 1"));
    }
    let masses = vec![Mass::new(1.0), Mass::new(2.0)];
    let initial_velocities = vec![
        (Velocity::new(0.0), Velocity::new(v)),
        (Velocity::new(0.5 * v), Velocity::new(v)),
    ];
    let dt = t_end / steps as f64;
    let mut times = Vec::with_capacity(steps + 1);
    let mut trajectories: Vec<Vec<(Length, Length)>> =
        vec![Vec::with_capacity(steps + 1); masses.len()];
    let mut state: Vec<(f64, f64, f64, f64)> = initial_velocities
        .iter()
        .map(|(vx, vy)| (0.0, 0.0, vx.value(), vy.value()))
        .collect();
    for (i, s) in state.iter().enumerate() {
        trajectories[i].push((Length::new(s.0), Length::new(s.1)));
    }
    times.push(Time::new(0.0));
    for step in 1..=steps {
        for s in state.iter_mut() {
            let vy_half = s.3 - 0.5 * g * dt;
            s.0 += s.2 * dt;
            s.1 += vy_half * dt;
            s.3 = vy_half - 0.5 * g * dt;
        }
        for (i, s) in state.iter().enumerate() {
            trajectories[i].push((Length::new(s.0), Length::new(s.1)));
        }
        times.push(Time::new(step as f64 * dt));
    }
    Ok(BallisticRun {
        masses,
        initial_velocities,
        times,
        positions: trajectories,
    })
}
