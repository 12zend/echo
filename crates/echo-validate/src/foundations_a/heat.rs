//! One-dimensional heat equation on a slab with Dirichlet or insulated boundaries.
//!
//! Terms: PH-01-024, PH-01-025, PH-01-026, PH-01-027

use echo_core::units::{Length, Temperature, Time};

use super::FoundationsError;

/// Boundary condition of the slab ends.
///
/// Terms: PH-01-024, PH-01-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Boundary {
    /// Both ends held at the given temperature.
    FixedBoth(Temperature),
    /// Both ends insulated (zero temperature gradient, zero heat flux).
    Insulated,
}

/// One saved temperature profile.
///
/// Terms: PH-01-024, PH-01-025, PH-01-026, PH-01-027
#[derive(Debug, Clone, PartialEq)]
pub struct HeatProfile {
    /// Time of this profile (s).
    pub time: Time,
    /// Temperature on the grid nodes (K).
    pub temperature: Vec<Temperature>,
}

/// Result of `heat_slab`: five profiles at fractions 0, 1/4, 1/2, 3/4, 1 of the run.
///
/// Terms: PH-01-024, PH-01-025, PH-01-026, PH-01-027
#[derive(Debug, Clone, PartialEq)]
pub struct HeatRun {
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s).
    pub dt: Time,
    /// Total number of steps (a multiple of four so the middle profile is exact).
    pub steps: usize,
    /// Saved profiles.
    pub profiles: Vec<HeatProfile>,
}

/// Integrates `T_t = alpha T_xx` explicitly (FTCS, `alpha dt / dx^2 = 0.2`).
///
/// The initial perturbation is `A sin(pi x / L)` for fixed ends (zero at the ends) and
/// `A cos(pi x / L)` for insulated ends (zero gradient at the ends), added to the base
/// temperature. `profiles` has five entries at 0, 1/4, 1/2, 3/4 and 1 of the run.
///
/// Terms: PH-01-024, PH-01-025, PH-01-026, PH-01-027
pub fn heat_slab(
    diffusivity_m2_s: f64,
    length: Length,
    grid_points: usize,
    duration: Time,
    base_temperature: Temperature,
    amplitude_k: f64,
    boundary: Boundary,
) -> Result<HeatRun, FoundationsError> {
    let l = length.value();
    let t_end = duration.value();
    let alpha = diffusivity_m2_s;
    let base = base_temperature.value();
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err(FoundationsError::new("diffusivity must be positive"));
    }
    if !(l.is_finite() && l > 0.0) {
        return Err(FoundationsError::new("length must be positive"));
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new("duration must be positive"));
    }
    if !(base.is_finite() && amplitude_k.is_finite()) {
        return Err(FoundationsError::new(
            "base temperature and amplitude must be finite",
        ));
    }
    if grid_points < 5 {
        return Err(FoundationsError::new("grid_points must be >= 5"));
    }
    let dx = l / (grid_points - 1) as f64;
    let r = 0.2;
    let dt = r * dx * dx / alpha;
    let raw_steps = (t_end / dt).ceil() as usize;
    if raw_steps == 0 {
        return Err(FoundationsError::new(
            "duration is shorter than one time step",
        ));
    }
    let steps = raw_steps.div_ceil(4) * 4;

    let k = core::f64::consts::PI / l;
    let mut prev = vec![base; grid_points];
    for (i, value) in prev.iter_mut().enumerate() {
        let x = i as f64 * dx;
        let mode = match boundary {
            Boundary::FixedBoth(_) => (k * x).sin(),
            Boundary::Insulated => (k * x).cos(),
        };
        *value = base + amplitude_k * mode;
    }
    match boundary {
        Boundary::FixedBoth(t0) => {
            prev[0] = t0.value();
            prev[grid_points - 1] = t0.value();
        }
        Boundary::Insulated => {}
    }
    let sample_steps = [0, steps / 4, steps / 2, (3 * steps) / 4, steps];
    let mut profiles = Vec::with_capacity(5);
    let mut next = vec![base; grid_points];
    for step in 0..=steps {
        if sample_steps.contains(&step) {
            profiles.push(HeatProfile {
                time: Time::new(step as f64 * dt),
                temperature: prev.iter().map(|&v| Temperature::new(v)).collect(),
            });
        }
        if step == steps {
            break;
        }
        match boundary {
            Boundary::FixedBoth(t0) => {
                let fixed = t0.value();
                next[0] = fixed;
                next[grid_points - 1] = fixed;
                for i in 1..grid_points - 1 {
                    next[i] = prev[i] + r * (prev[i - 1] - 2.0 * prev[i] + prev[i + 1]);
                }
            }
            Boundary::Insulated => {
                next[0] = prev[0] + 2.0 * r * (prev[1] - prev[0]);
                next[grid_points - 1] = prev[grid_points - 1]
                    + 2.0 * r * (prev[grid_points - 2] - prev[grid_points - 1]);
                for i in 1..grid_points - 1 {
                    next[i] = prev[i] + r * (prev[i - 1] - 2.0 * prev[i] + prev[i + 1]);
                }
            }
        }
        core::mem::swap(&mut prev, &mut next);
    }
    Ok(HeatRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        profiles,
    })
}
