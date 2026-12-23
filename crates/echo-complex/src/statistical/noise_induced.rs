//! Noise-induced phenomena: Kramers escape and stochastic resonance.
//!
//! Normalized bistable potential `V(x) = −x²/2 + x⁴/4` with wells at `x = ±1`
//! and barrier `ΔV = V(0) − V(±1) = 1/4`. Kramers escape rate in the
//! overdamped limit (Kramers 1940, *Physica* 7, 284; unverified original):
//!
//! `r_K = √(V''(x_min) |V''(x_max)|) / (2π) · exp(−ΔV / D)`
//!
//! with `V''(±1) = 2`, `V''(0) = −1`, so `r_K = (√2 / 2π) exp(−1 / (4D))`.
//! The stochastic resonance model is
//! `dx/dt = x − x³ + A cos(Ωt) + √(2D) ξ(t)`.
//!
//! Terms: PH-19-020

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;

use super::StatisticalError;

/// Kramers escape rate for a one-dimensional barrier with the given height,
/// well curvature and barrier curvature magnitude, at noise strength `d`.
///
/// Terms: PH-19-020
pub fn kramers_rate(
    barrier_height: Dimensionless,
    curv_min: Dimensionless,
    curv_max_abs: Dimensionless,
    d: Dimensionless,
) -> Result<Dimensionless, StatisticalError> {
    let dv = barrier_height.into_scalar();
    let cmin = curv_min.into_scalar();
    let cmax = curv_max_abs.into_scalar();
    let noise = d.into_scalar();
    if !dv.is_finite() || dv <= 0.0 {
        return Err(StatisticalError::OutOfRange(
            "barrier height must be positive",
        ));
    }
    if !cmin.is_finite() || !cmax.is_finite() || cmin <= 0.0 || cmax <= 0.0 {
        return Err(StatisticalError::OutOfRange("curvatures must be positive"));
    }
    if !noise.is_finite() || noise <= 0.0 {
        return Err(StatisticalError::OutOfRange("D must be positive"));
    }
    let prefactor = (cmin * cmax).sqrt() / (2.0 * std::f64::consts::PI);
    Ok(Dimensionless::new(prefactor * (-dv / noise).exp()))
}

/// Kramers escape rate for the normalized bistable potential
/// `V(x) = −x²/2 + x⁴/4` (`ΔV = 1/4`, curvatures 2 and 1).
///
/// Terms: PH-19-020
pub fn kramers_rate_bistable(d: Dimensionless) -> Result<Dimensionless, StatisticalError> {
    kramers_rate(
        Dimensionless::new(0.25),
        Dimensionless::new(2.0),
        Dimensionless::new(1.0),
        d,
    )
}

/// Deterministic drift `−dV/dx = x − x³` of the normalized bistable potential.
///
/// Terms: PH-19-020
pub fn bistable_drift(x: f64) -> f64 {
    x - x * x * x
}

/// Signal-to-noise ratio of the driven bistable Langevin equation
/// `dx/dt = x − x³ + A cos(Ωt) + √(2D) ξ(t)`.
///
/// The response is integrated with Euler–Maruyama over an integer number of
/// drive periods. The SNR is the ensemble-averaged periodogram power at the
/// drive frequency divided by the mean power of the adjacent background bins
/// (`k0 ± 1..=8`). `steps_per_period` sets the time step
/// `dt = 2π / (Ω · steps_per_period)`.
///
/// Terms: PH-19-020
pub fn stochastic_resonance_snr(
    d: Dimensionless,
    amplitude: Dimensionless,
    omega: Dimensionless,
    steps_per_period: u32,
    periods: u32,
    paths: u32,
    seed: u64,
) -> Result<Dimensionless, StatisticalError> {
    let noise = d.into_scalar();
    let amp = amplitude.into_scalar();
    let om = omega.into_scalar();
    let spp = steps_per_period as usize;
    let n_periods = periods as usize;
    if !noise.is_finite() || noise <= 0.0 {
        return Err(StatisticalError::OutOfRange("D must be positive"));
    }
    if spp < 16 || n_periods == 0 || paths == 0 {
        return Err(StatisticalError::InvalidSize(
            "need steps_per_period >= 16, periods > 0, paths > 0",
        ));
    }
    if !om.is_finite() || om <= 0.0 {
        return Err(StatisticalError::OutOfRange("omega must be positive"));
    }
    let total_steps = spp * n_periods;
    let dt = 2.0 * std::f64::consts::PI / (om * spp as f64);
    let sqrt_2d_dt = (2.0 * noise * dt).sqrt();
    let rng = Rng::new(seed, 0);
    let k0 = n_periods;
    // Background bins adjacent to the drive bin (folded into [1, n-1]).
    let mut background_bins: Vec<usize> = Vec::new();
    for offset in 1..=8_usize {
        let plus = (k0 + offset) % total_steps;
        let minus = (k0 + total_steps - offset) % total_steps;
        if plus != 0 && plus != k0 && !background_bins.contains(&plus) {
            background_bins.push(plus);
        }
        if minus != 0 && minus != k0 && !background_bins.contains(&minus) {
            background_bins.push(minus);
        }
    }
    let mut signal_power = 0.0_f64;
    let mut background_power = 0.0_f64;
    for path in 0..paths {
        let mut x = -1.0_f64;
        let mut re_signal = 0.0_f64;
        let mut im_signal = 0.0_f64;
        let mut re_bg = vec![0.0_f64; background_bins.len()];
        let mut im_bg = vec![0.0_f64; background_bins.len()];
        for step in 0..total_steps {
            let t = (step as f64 + 0.5) * dt;
            let u1 = rng.uniform_f64(path, step as u32, 0).max(f64::MIN_POSITIVE);
            let u2 = rng.uniform_f64(path, step as u32, 1);
            let xi = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let drive = amp * (om * t).cos();
            x += (bistable_drift(x) + drive) * dt + sqrt_2d_dt * xi;
            let angle_signal = 2.0 * std::f64::consts::PI * (k0 * step) as f64 / total_steps as f64;
            re_signal += x * angle_signal.cos();
            im_signal -= x * angle_signal.sin();
            for (j, &bin) in background_bins.iter().enumerate() {
                let angle = 2.0 * std::f64::consts::PI * (bin * step) as f64 / total_steps as f64;
                re_bg[j] += x * angle.cos();
                im_bg[j] -= x * angle.sin();
            }
        }
        let norm = 1.0 / (total_steps as f64).powi(2);
        signal_power += (re_signal * re_signal + im_signal * im_signal) * norm;
        let mut bg = 0.0_f64;
        for j in 0..background_bins.len() {
            bg += (re_bg[j] * re_bg[j] + im_bg[j] * im_bg[j]) * norm;
        }
        background_power += bg / background_bins.len() as f64;
    }
    let bg_mean = background_power / f64::from(paths);
    if bg_mean <= 0.0 || !bg_mean.is_finite() {
        return Err(StatisticalError::OutOfRange("background power is zero"));
    }
    Ok(Dimensionless::new(signal_power / background_power))
}
