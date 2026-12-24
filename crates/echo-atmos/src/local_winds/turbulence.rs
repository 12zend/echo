//! Turbulence statistics and stochastic gusts (PH-09-009, PH-09-066).
//!
//! - Gradient Richardson number `Ri = (g/theta) (dtheta/dz) / (dU/dz)^2` and the critical
//!   value `Ri_c = 0.25` (Miles 1961, Howard 1961; unverified edition).
//! - Kolmogorov inertial-range energy spectrum `E(k) = C_K eps^(2/3) k^(-5/3)` with
//!   `C_K = 1.5` for the three-dimensional spectrum (Pope 2000, unverified).
//! - Kaimal longitudinal gust spectrum `n S_u(n) / u*^2 = 105 f / (1 + 33 f)^(5/3)`,
//!   `f = n z / U` (Kaimal et al. 1972, unverified coefficients).
//! - Deterministic gust synthesis with random phases from `echo_core::rng::Rng`.

use std::f64::consts::TAU;

use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Dimensionless, Frequency, Length, Temperature, Time, Velocity,
};

use super::{FrequencySquared, LapseRate, LocalWindError, finite, non_negative, positive};

/// Gradient Richardson number `Ri = N^2 / (dU/dz)^2` with
/// `N^2 = (g/theta) dtheta/dz`.
///
/// Returns an error when the wind shear is zero (the limit is infinite for stable
/// stratification and undefined for the algebraic expression).
///
/// Terms: PH-09-009
pub fn richardson_number(
    gravity: Acceleration,
    potential_temperature: Temperature,
    dtheta_dz: LapseRate,
    wind_shear: Frequency,
) -> Result<Dimensionless, LocalWindError> {
    let g = positive("gravity", gravity.value())?;
    let theta = positive("potential temperature", potential_temperature.value())?;
    let gradient = finite("dtheta/dz", dtheta_dz.value())?;
    let shear = wind_shear.value();
    if !shear.is_finite() {
        return Err(LocalWindError::OutOfRange("wind shear", shear));
    }
    if shear == 0.0 {
        return Err(LocalWindError::OutOfRange("wind shear (zero)", 0.0));
    }
    Ok(Dimensionless::new((g * gradient / theta) / (shear * shear)))
}

/// Squared Brunt-Vaisala frequency `N^2 = (g/theta) dtheta/dz`, s^-2.
///
/// Terms: PH-09-009
pub fn brunt_vaisala_squared(
    gravity: Acceleration,
    potential_temperature: Temperature,
    dtheta_dz: LapseRate,
) -> Result<FrequencySquared, LocalWindError> {
    let g = positive("gravity", gravity.value())?;
    let theta = positive("potential temperature", potential_temperature.value())?;
    let gradient = finite("dtheta/dz", dtheta_dz.value())?;
    Ok(FrequencySquared::new(g * gradient / theta))
}

/// Three-dimensional Kolmogorov inertial-range spectrum `E(k) = C_K eps^(2/3) k^(-5/3)`.
///
/// `wavenumber` is in m^-1, `dissipation` (epsilon) in m^2 s^-3; the result is in m^3 s^-2
/// as a raw SI value because the dimension has no named alias.
///
/// Terms: PH-09-009
pub fn kolmogorov_spectrum(
    wavenumber: f64,
    dissipation: f64,
    c_k: Dimensionless,
) -> Result<f64, LocalWindError> {
    let k = positive("wavenumber", wavenumber)?;
    let eps = positive("dissipation", dissipation)?;
    let c = positive("Kolmogorov constant", c_k.value())?;
    Ok(c * eps.powf(2.0 / 3.0) * k.powf(-5.0 / 3.0))
}

/// One-dimensional Kaimal longitudinal power spectrum `S_u(n)`, m^2 s^-2 Hz^-1.
///
/// `n S_u(n) / u*^2 = 105 f / (1 + 33 f)^(5/3)` with `f = n z / U`.
/// `frequency` is n in Hz, `mean_wind` must be non-zero.
///
/// Terms: PH-09-066
pub fn kaimal_spectrum(
    frequency: Frequency,
    u_star: Velocity,
    height: Length,
    mean_wind: Velocity,
) -> Result<f64, LocalWindError> {
    let n = non_negative("frequency", frequency.value())?;
    let ustar = non_negative("friction velocity", u_star.value())?;
    let z = non_negative("height", height.value())?;
    let wind = mean_wind.value();
    if !wind.is_finite() || wind == 0.0 {
        return Err(LocalWindError::OutOfRange("mean wind (zero)", wind));
    }
    let sweep = (z / wind).abs();
    let denom = 1.0 + 33.0 * n * sweep;
    Ok(ustar * ustar * 105.0 * sweep / denom.powf(5.0 / 3.0))
}

/// Dimensionless Kaimal spectrum `105 f / (1 + 33 f)^(5/3)`.
///
/// Terms: PH-09-066
pub fn kaimal_dimensionless(f: f64) -> Result<f64, LocalWindError> {
    let f = non_negative("reduced frequency f", f)?;
    Ok(105.0 * f / (1.0 + 33.0 * f).powf(5.0 / 3.0))
}

/// Settings for synthetic gust time series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GustSettings {
    /// Mean wind speed, m s^-1.
    pub mean_wind: Velocity,
    /// Friction velocity u*, m s^-1.
    pub friction_velocity: Velocity,
    /// Measurement height, m.
    pub height: Length,
    /// Sampling rate, Hz.
    pub sample_rate: Frequency,
    /// Number of samples.
    pub samples: usize,
    /// Lowest synthesized frequency, Hz.
    pub band_low: Frequency,
    /// Highest synthesized frequency, Hz.
    pub band_high: Frequency,
    /// Number of log-spaced modes.
    pub modes: usize,
    /// Random seed.
    pub seed: u64,
    /// Wind direction relative to the x axis, rad.
    pub direction: Dimensionless,
}

/// Synthesized longitudinal gust time series.
#[derive(Debug, Clone, PartialEq)]
pub struct GustSeries {
    /// Sample times, s.
    pub time: Vec<Time>,
    /// Longitudinal velocity fluctuation u', m s^-1.
    pub fluctuation: Vec<Velocity>,
    /// Wind vector components (east, north), m s^-1.
    pub wind_east: Vec<Velocity>,
    /// Wind vector components (east, north), m s^-1.
    pub wind_north: Vec<Velocity>,
    /// Variance of the synthesized fluctuation expected from the discrete spectrum, m^2 s^-2.
    pub spectral_variance: f64,
}

/// Synthesizes a stationary zero-mean gust time series using Kaimal amplitudes and random
/// phases drawn from the counter-based RNG.
///
/// Terms: PH-09-066
pub fn synthesize_gusts(settings: &GustSettings) -> Result<GustSeries, LocalWindError> {
    if settings.samples < 8 {
        return Err(LocalWindError::Invalid("too few samples"));
    }
    if settings.modes < 2 {
        return Err(LocalWindError::Invalid("too few spectral modes"));
    }
    let wind = non_negative("mean wind", settings.mean_wind.value())?;
    let ustar = non_negative("friction velocity", settings.friction_velocity.value())?;
    let z = positive("height", settings.height.value())?;
    let fs = positive("sample rate", settings.sample_rate.value())?;
    let f_lo = positive("band low", settings.band_low.value())?;
    let f_hi = positive("band high", settings.band_high.value())?;
    if f_hi <= f_lo || f_hi >= 0.5 * fs {
        return Err(LocalWindError::OutOfRange("frequency band", f_hi));
    }
    if !settings.direction.value().is_finite() {
        return Err(LocalWindError::OutOfRange(
            "direction",
            settings.direction.value(),
        ));
    }
    let log_low = f_lo.ln();
    let log_high = f_hi.ln();
    let dlog = (log_high - log_low) / settings.modes as f64;
    let rng = Rng::new(settings.seed, 17);
    let n = settings.samples;
    let dt = 1.0 / fs;
    let mut fluctuation = vec![0.0_f64; n];
    let mut variance = 0.0_f64;
    for k in 0..settings.modes {
        let log_f = log_low + (k as f64 + 0.5) * dlog;
        let f = log_f.exp();
        let df = f * dlog;
        let s = if wind == 0.0 {
            0.0
        } else {
            let sweep = (z / wind).abs();
            let denom = 1.0 + 33.0 * f * sweep;
            ustar * ustar * 105.0 * sweep / denom.powf(5.0 / 3.0)
        };
        let amplitude = (2.0 * s * df).max(0.0).sqrt();
        variance += 0.5 * amplitude * amplitude;
        let phase = TAU * rng.uniform_f64(k as u32, 0, 0);
        for (j, value) in fluctuation.iter_mut().enumerate() {
            let t = j as f64 * dt;
            *value += amplitude * (TAU * f * t + phase).cos();
        }
    }
    let direction = settings.direction.value();
    let cos_d = direction.cos();
    let sin_d = direction.sin();
    let time = (0..n).map(|j| Time::new(j as f64 * dt)).collect();
    let fluct: Vec<Velocity> = fluctuation.iter().map(|v| Velocity::new(*v)).collect();
    let mut wind_east = Vec::with_capacity(n);
    let mut wind_north = Vec::with_capacity(n);
    for v in &fluctuation {
        wind_east.push(Velocity::new((wind + v) * cos_d));
        wind_north.push(Velocity::new((wind + v) * sin_d));
    }
    Ok(GustSeries {
        time,
        fluctuation: fluct,
        wind_east,
        wind_north,
        spectral_variance: variance,
    })
}
