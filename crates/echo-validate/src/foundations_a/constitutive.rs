//! One-dimensional linear-elastic wave: stress updated from strain rate with the elastic
//! modulus, velocity updated from the stress gradient with the density.
//!
//! Terms: PH-01-028

use echo_core::units::{Density, Length, Pressure, Time};

use super::FoundationsError;

/// Result of a right-moving sinusoidal wave on a periodic elastic ring.
///
/// Terms: PH-01-028
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticRun {
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s), with Courant number `c dt / dx = 0.5`.
    pub dt: Time,
    /// Number of steps taken.
    pub steps: usize,
    /// Time of the final stress profile (s).
    pub final_time: Time,
    /// Final stress at cell centres `x = (i + 1/2) dx` (Pa).
    pub final_stress: Vec<Pressure>,
}

/// Evolves the first-order system
/// `rho dv/dt = d sigma/dx`, `d sigma/dt = E dv/dx`
/// on a periodic ring of length `length` for mode `mode` (velocity amplitude 1 m/s),
/// using a staggered leapfrog scheme.
///
/// Terms: PH-01-028
pub fn elastic_ring_wave(
    modulus: Pressure,
    density: Density,
    length: Length,
    grid_points: usize,
    mode: usize,
    duration: Time,
) -> Result<ElasticRun, FoundationsError> {
    let e = modulus.value();
    let rho = density.value();
    let l = length.value();
    let t_end = duration.value();
    if !(e.is_finite() && e > 0.0 && rho.is_finite() && rho > 0.0) {
        return Err(FoundationsError::new(
            "modulus and density must be positive",
        ));
    }
    if !(l.is_finite() && l > 0.0) {
        return Err(FoundationsError::new("length must be positive"));
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(FoundationsError::new("duration must be positive"));
    }
    if grid_points < 4 || mode == 0 {
        return Err(FoundationsError::new(
            "grid_points must be >= 4 and mode >= 1",
        ));
    }
    let dx = l / grid_points as f64;
    let c = (e / rho).sqrt();
    let courant = 0.5;
    let dt = courant * dx / c;
    let steps = (t_end / dt).round() as usize;
    if steps == 0 {
        return Err(FoundationsError::new(
            "duration is shorter than one time step",
        ));
    }
    let k = core::f64::consts::TAU * mode as f64 / l;
    // Pure right-moving discrete eigenmode: sigma_i at cell centres, velocity lags by
    // half a time step. Stress amplitude is positive (velocity amplitude is -1 m/s).
    let omega = (2.0 / dt) * (courant * (k * dx * 0.5).sin()).asin();
    let stress_amp = rho * c;
    let mut stress: Vec<f64> = (0..grid_points)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx;
            stress_amp * (k * x).sin()
        })
        .collect();
    let mut velocity: Vec<f64> = (0..grid_points)
        .map(|i| {
            let x = i as f64 * dx;
            -(k * x - omega * dt * 0.5).sin()
        })
        .collect();
    let mut next_stress = vec![0.0; grid_points];
    for _ in 0..steps {
        // sigma^{n+1} from v^{n+1/2} (v currently holds n+1/2).
        for i in 0..grid_points {
            let ip = (i + 1) % grid_points;
            next_stress[i] = stress[i] + e * (dt / dx) * (velocity[ip] - velocity[i]);
        }
        core::mem::swap(&mut stress, &mut next_stress);
        // v^{n+3/2} from sigma^{n+1}.
        for i in 0..grid_points {
            let im = (i + grid_points - 1) % grid_points;
            velocity[i] += dt / (rho * dx) * (stress[i] - stress[im]);
        }
    }
    Ok(ElasticRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        final_time: Time::new(steps as f64 * dt),
        final_stress: stress.iter().map(|&v| Pressure::new(v)).collect(),
    })
}
