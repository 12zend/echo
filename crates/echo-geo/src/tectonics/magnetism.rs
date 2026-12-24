//! Geodynamo dipole field, magnetic diffusion/Reynolds numbers, reversal times
//! and the Rikitake low-order reversal model.
//!
//! Terms: PH-13-021, PH-13-022

use echo_core::rng::Rng;
use echo_core::units::{Length, Time, Velocity};

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Vacuum permeability `mu_0` in N A^-2 (CODATA 2018).
///
/// Terms: PH-13-021
pub const VACUUM_PERMEABILITY: f64 = 1.256_637_062_12e-6;

/// Dipole magnetic field vector at `position` (m) for dipole moment `moment`
/// (A m^2). Components are in tesla.
///
/// `B = (mu_0 / 4 pi) (3 (M . r_hat) r_hat - M) / r^3`.
///
/// Terms: PH-13-021
pub fn dipole_field(moment: [f64; 3], position: [f64; 3]) -> [f64; 3] {
    let r2 = position[0] * position[0] + position[1] * position[1] + position[2] * position[2];
    let r = r2.sqrt();
    if r == 0.0 {
        return [0.0; 3];
    }
    let rhat = [position[0] / r, position[1] / r, position[2] / r];
    let mdotr = moment[0] * rhat[0] + moment[1] * rhat[1] + moment[2] * rhat[2];
    let k = VACUUM_PERMEABILITY / (4.0 * std::f64::consts::PI) / (r2 * r);
    [
        k * (3.0 * mdotr * rhat[0] - moment[0]),
        k * (3.0 * mdotr * rhat[1] - moment[1]),
        k * (3.0 * mdotr * rhat[2] - moment[2]),
    ]
}

/// Magnitude of the dipole surface field (T) at colatitude `colatitude` (rad)
/// for a dipole moment aligned with the polar axis (T = tesla).
///
/// Terms: PH-13-021
pub fn dipole_surface_field(moment_a_m2: f64, radius: Length, colatitude: f64) -> f64 {
    let r = radius.value();
    let p = [r * colatitude.sin(), 0.0, r * colatitude.cos()];
    let m = [0.0, 0.0, moment_a_m2];
    let b = dipole_field(m, p);
    (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt()
}

/// Magnetic diffusivity `eta = 1 / (mu_0 sigma)` in m^2 s^-1.
///
/// Terms: PH-13-021
pub fn magnetic_diffusivity(conductivity_s_per_m: f64) -> Result<f64, &'static str> {
    if !positive(conductivity_s_per_m) {
        return Err("electrical conductivity must be positive");
    }
    Ok(1.0 / (VACUUM_PERMEABILITY * conductivity_s_per_m))
}

/// Magnetic Reynolds number `Rm = U L / eta`.
///
/// Terms: PH-13-021
pub fn magnetic_reynolds(
    flow_speed: Velocity,
    length_scale: Length,
    diffusivity: f64,
) -> Result<f64, &'static str> {
    if !positive(diffusivity) || !positive(length_scale.value()) {
        return Err("diffusivity and length scale must be positive");
    }
    Ok(flow_speed.value() * length_scale.value() / diffusivity)
}

/// Magnetic diffusion time `tau = L^2 / eta`.
///
/// Terms: PH-13-021
pub fn magnetic_diffusion_time(
    length_scale: Length,
    diffusivity: f64,
) -> Result<Time, &'static str> {
    if !positive(diffusivity) {
        return Err("diffusivity must be positive");
    }
    let l = length_scale.value();
    Ok(Time::new(l * l / diffusivity))
}

/// Reversal intervals drawn from an exponential distribution of mean
/// `mean_interval` using the counter-based RNG.
///
/// The inverse CDF is `-tau ln(1 - u)` with `u` uniform in `[0, 1)`.
///
/// Terms: PH-13-022
pub fn reversal_intervals(
    mean_interval: Time,
    count: usize,
    seed: u64,
) -> Result<Vec<Time>, &'static str> {
    if !positive(mean_interval.value()) {
        return Err("mean reversal interval must be positive");
    }
    if count == 0 || count > u32::MAX as usize {
        return Err("count must be in 1..=u32::MAX");
    }
    let rng = Rng::new(seed, 0x13_022);
    let mut intervals = Vec::with_capacity(count);
    for i in 0..count {
        let u = rng.uniform_f64(i as u32, 0, 0);
        let interval = -mean_interval.value() * (1.0 - u).ln();
        intervals.push(Time::new(interval));
    }
    Ok(intervals)
}

/// Cumulative reversal times from [`reversal_intervals`].
///
/// Terms: PH-13-022
pub fn reversal_times(
    mean_interval: Time,
    count: usize,
    seed: u64,
) -> Result<Vec<Time>, &'static str> {
    let intervals = reversal_intervals(mean_interval, count, seed)?;
    let mut t = 0.0;
    let mut times = Vec::with_capacity(count);
    for interval in intervals {
        t += interval.value();
        times.push(Time::new(t));
    }
    Ok(times)
}

/// Time derivative `(dx/dt, dy/dt, dz/dt)` of the Rikitake two-disc model.
///
/// Terms: PH-13-022
pub fn rikitake_derivative(state: [f64; 3], mu: f64, a: f64) -> [f64; 3] {
    let [x, y, z] = state;
    [-mu * x + y * z, -mu * y + x * (z - a), 1.0 - x * y]
}

/// One RK4 step of the Rikitake model.
///
/// Terms: PH-13-022
pub fn rikitake_step(state: [f64; 3], dt: f64, mu: f64, a: f64) -> [f64; 3] {
    let add =
        |s: [f64; 3], k: [f64; 3], h: f64| [s[0] + h * k[0], s[1] + h * k[1], s[2] + h * k[2]];
    let k1 = rikitake_derivative(state, mu, a);
    let k2 = rikitake_derivative(add(state, k1, 0.5 * dt), mu, a);
    let k3 = rikitake_derivative(add(state, k2, 0.5 * dt), mu, a);
    let k4 = rikitake_derivative(add(state, k3, dt), mu, a);
    [
        state[0] + dt * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
        state[1] + dt * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
        state[2] + dt * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]) / 6.0,
    ]
}

/// Non-zero equilibrium of the Rikitake model: `xy = 1`, `z = mu x^2`,
/// `x^2 = (a + sqrt(a^2 + 4 mu^2)) / (2 mu)`.
///
/// Terms: PH-13-022
pub fn rikitake_equilibrium(mu: f64, a: f64) -> Result<[f64; 3], &'static str> {
    if !positive(mu) {
        return Err("mu must be positive");
    }
    let disc = (a * a + 4.0 * mu * mu).sqrt();
    let x2 = (a + disc) / (2.0 * mu);
    if !positive(x2) {
        return Err("no positive equilibrium");
    }
    let x = x2.sqrt();
    let y = 1.0 / x;
    let z = mu * x2;
    Ok([x, y, z])
}

/// Jacobian matrix of the Rikitake derivative at `state`.
///
/// Terms: PH-13-022
pub fn rikitake_jacobian(state: [f64; 3], mu: f64, a: f64) -> [[f64; 3]; 3] {
    let [x, y, z] = state;
    [[-mu, z, y], [z - a, -mu, x], [-y, -x, 0.0]]
}

/// Integrates the Rikitake model with RK4 from `initial` for `steps` of
/// `dt` dimensionless time, returning every state.
///
/// Terms: PH-13-022
pub fn rikitake_trajectory(
    initial: [f64; 3],
    mu: f64,
    a: f64,
    dt: f64,
    steps: usize,
) -> Result<Vec<[f64; 3]>, &'static str> {
    if !positive(dt) || steps == 0 {
        return Err("dt and steps must be positive");
    }
    let mut state = initial;
    let mut out = Vec::with_capacity(steps + 1);
    out.push(state);
    for _ in 0..steps {
        state = rikitake_step(state, dt, mu, a);
        if !state.iter().all(|v| v.is_finite()) {
            return Err("Rikitake integration diverged");
        }
        out.push(state);
    }
    Ok(out)
}
