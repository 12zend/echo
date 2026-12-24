//! One-dimensional wave updates: finite propagation of a compact pulse and a standing mode.
//!
//! Terms: PH-01-004, PH-01-005, PH-01-010

use echo_core::units::{Length, Time, Velocity};

use super::FoundationsError;

/// Result of a compact pulse on a fixed-end string; `snapshots[n]` is the displacement (m)
/// at time `n * dt`.
///
/// Terms: PH-01-004, PH-01-005
#[derive(Debug, Clone, PartialEq)]
pub struct PulseRun {
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s), equal to `dx / speed` (Courant number 1).
    pub dt: Time,
    /// Number of time steps.
    pub steps: usize,
    /// Displacement (m) on the grid at each step, `steps + 1` snapshots.
    pub snapshots: Vec<Vec<f64>>,
}

/// Result of a free standing mode with displacement zero at both ends.
///
/// Terms: PH-01-010
#[derive(Debug, Clone, PartialEq)]
pub struct StandingRun {
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s), equal to `dx / speed`.
    pub dt: Time,
    /// Number of time steps.
    pub steps: usize,
    /// Selected snapshots `(step index, displacement in m)` including the final step.
    pub snapshots: Vec<(usize, Vec<f64>)>,
}

/// Propagates a compact cosine-squared displacement pulse of half-width `initial_radius`
/// with zero initial velocity, using the leapfrog scheme at Courant number 1:
/// `u[n+1] = u[n-1] + c^2 dt^2 / dx^2 * (u[i-1] - 2 u[i] + u[i+1])`.
///
/// With `c dt = dx` the update is the exact d'Alembert shift, so support cannot leave the
/// initial support widened by `c t`. Fixed zero endpoints are far outside the pulse.
///
/// Terms: PH-01-004, PH-01-005
pub fn propagate_pulse(
    speed: Velocity,
    length: Length,
    grid_points: usize,
    initial_radius: Length,
    duration: Time,
) -> Result<PulseRun, FoundationsError> {
    let c = speed.value();
    let l = length.value();
    let r = initial_radius.value();
    let t_end = duration.value();
    if !(c.is_finite() && c > 0.0 && l.is_finite() && l > 0.0 && r.is_finite() && r > 0.0) {
        return Err(FoundationsError::new(
            "speed, length and radius must be positive",
        ));
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new("duration must be positive"));
    }
    if grid_points < 5 || grid_points % 2 == 0 {
        return Err(FoundationsError::new(
            "grid_points must be an odd number >= 5",
        ));
    }
    let dx = l / (grid_points - 1) as f64;
    let radius_cells = (r / dx).round() as usize;
    let center = grid_points / 2;
    if radius_cells == 0 || 2 * radius_cells >= center {
        return Err(FoundationsError::new(
            "pulse radius must be at least one cell and stay away from the ends",
        ));
    }
    let dt = dx / c;
    let steps = (t_end / dt).ceil() as usize;
    if steps == 0 {
        return Err(FoundationsError::new(
            "duration is shorter than one time step",
        ));
    }
    let rc = radius_cells as f64;
    let mut initial = vec![0.0; grid_points];
    for (i, u) in initial.iter_mut().enumerate() {
        let d = i as f64 - center as f64;
        if d.abs() < rc {
            *u = 0.5 * (1.0 + (core::f64::consts::PI * d / rc).cos());
        }
    }
    let mut snapshots = Vec::with_capacity(steps + 1);
    snapshots.push(initial.clone());
    if steps >= 1 {
        // u^1 = u^0 + (c dt)^2 / 2 * Laplacian(u^0), with c dt = dx.
        let mut first = vec![0.0; grid_points];
        for i in 1..grid_points - 1 {
            first[i] = 0.5 * (initial[i - 1] + initial[i + 1]);
        }
        snapshots.push(first.clone());
        let mut prev = initial;
        let mut curr = first;
        for _ in 2..=steps {
            let mut next = vec![0.0; grid_points];
            for i in 1..grid_points - 1 {
                next[i] = curr[i - 1] + curr[i + 1] - prev[i];
            }
            prev = curr;
            curr = next;
            snapshots.push(curr.clone());
        }
    }
    Ok(PulseRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        snapshots,
    })
}

/// Simulates the standing mode `sin(mode π x / L)` with zero initial velocity and fixed
/// endpoints on the same leapfrog scheme at Courant number 1.
///
/// Terms: PH-01-010
pub fn standing_wave(
    speed: Velocity,
    length: Length,
    mode: usize,
    grid_points: usize,
    duration: Time,
) -> Result<StandingRun, FoundationsError> {
    let c = speed.value();
    let l = length.value();
    let t_end = duration.value();
    if !(c.is_finite() && c > 0.0 && l.is_finite() && l > 0.0) {
        return Err(FoundationsError::new("speed and length must be positive"));
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new("duration must be positive"));
    }
    if mode == 0 {
        return Err(FoundationsError::new("mode must be >= 1"));
    }
    if grid_points < 3 {
        return Err(FoundationsError::new("grid_points must be >= 3"));
    }
    let dx = l / (grid_points - 1) as f64;
    let dt = dx / c;
    let steps = (t_end / dt).ceil() as usize;
    if steps == 0 {
        return Err(FoundationsError::new(
            "duration is shorter than one time step",
        ));
    }
    let k = core::f64::consts::PI * mode as f64 / l;
    let mut initial = vec![0.0; grid_points];
    for (i, u) in initial.iter_mut().enumerate() {
        let x = i as f64 * dx;
        *u = (k * x).sin();
    }
    initial[0] = 0.0;
    initial[grid_points - 1] = 0.0;

    let mut selected = Vec::new();
    let sample_steps = [0, steps / 4, steps / 2, (3 * steps) / 4, steps];
    let mut last_sample = None;
    for &s in &sample_steps {
        if last_sample == Some(s) {
            continue;
        }
        last_sample = Some(s);
        selected.push(s);
    }

    let mut snapshots_out = Vec::new();
    if selected.contains(&0) {
        snapshots_out.push((0, initial.clone()));
    }
    if steps >= 1 {
        let mut first = vec![0.0; grid_points];
        for i in 1..grid_points - 1 {
            first[i] = 0.5 * (initial[i - 1] + initial[i + 1]);
        }
        snapshots_out.push((1, first.clone()));
        let mut prev = initial;
        let mut curr = first;
        for n in 2..=steps {
            let mut next = vec![0.0; grid_points];
            for i in 1..grid_points - 1 {
                next[i] = curr[i - 1] + curr[i + 1] - prev[i];
            }
            prev = curr;
            curr = next;
            if selected.contains(&n) {
                snapshots_out.push((n, curr.clone()));
            }
        }
    }
    snapshots_out.sort_by_key(|(s, _)| *s);
    snapshots_out.dedup_by_key(|(s, _)| *s);
    Ok(StandingRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        snapshots: snapshots_out,
    })
}
