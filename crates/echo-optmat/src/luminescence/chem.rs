//! Chemiluminescence and bioluminescence reaction kinetics.
//!
//! - Chemiluminescence: an equimolar second-order reaction `A + B -> P*` with rate constant
//!   `k` and initial concentration `c0` obeys `dc/dt = -k c^2` and emits photons at the rate
//!   `k c^2 Phi_CL`. The analytic solution is `c(t) = c0 / (1 + k c0 t)`.
//! - Bioluminescence: an enzyme-catalysed reaction with Michaelis-Menten rate
//!   `v = Vmax S / (Km + S)` consumes substrate and emits `v Phi_BL` photons per unit volume.
//!   The integrated progress curve satisfies
//!   `t = (S0 - S) / Vmax + (Km / Vmax) ln(S0 / S)`.
//!
//! Terms: PH-08-063, PH-08-064

use std::fmt;

use echo_core::units::Time;

/// Errors of the reaction-light models.
///
/// Terms: PH-08-063, PH-08-064
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChemError {
    /// A concentration must be finite and positive.
    NonPositiveConcentration,
    /// A kinetic constant must be finite and positive.
    NonPositiveRate,
    /// A quantum yield must lie in `[0, 1]`.
    YieldOutOfRange,
    /// A time span must be finite and positive.
    InvalidTimeSpan,
    /// The number of steps must be positive.
    NoSteps,
}

impl fmt::Display for ChemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveConcentration => f.write_str("concentration must be positive"),
            Self::NonPositiveRate => f.write_str("rate constant must be positive"),
            Self::YieldOutOfRange => f.write_str("quantum yield must lie in [0, 1]"),
            Self::InvalidTimeSpan => f.write_str("time span must be positive"),
            Self::NoSteps => f.write_str("number of steps must be positive"),
        }
    }
}

impl std::error::Error for ChemError {}

fn check_positive(value: f64, err: ChemError) -> Result<f64, ChemError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err)
    }
}

fn check_yield(y: f64) -> Result<f64, ChemError> {
    if y.is_finite() && (0.0..=1.0).contains(&y) {
        Ok(y)
    } else {
        Err(ChemError::YieldOutOfRange)
    }
}

/// Evolution of a chemiluminescent reaction.
///
/// Terms: PH-08-063
#[derive(Debug, Clone, PartialEq)]
pub struct ChemEvolution {
    /// Reactant concentration `c(t)` in mol m^-3.
    pub concentration: Vec<(Time, f64)>,
    /// Cumulative emitted photons per volume in m^-3 (photons per m^3).
    pub cumulative_photons: Vec<(Time, f64)>,
}

/// Instantaneous photon emission rate per volume `k c^2 Phi_CL`, photons m^-3 s^-1.
///
/// `rate_constant` is in m^3 mol^-1 s^-1, `concentration` in mol m^-3, `yield_` is
/// dimensionless.
///
/// Terms: PH-08-063
pub fn chemiluminescence_photon_rate(
    concentration: f64,
    rate_constant: f64,
    yield_: f64,
) -> Result<f64, ChemError> {
    let c = check_positive(concentration, ChemError::NonPositiveConcentration)?;
    let k = check_positive(rate_constant, ChemError::NonPositiveRate)?;
    let phi = check_yield(yield_)?;
    Ok(k * c * c * phi)
}

/// Integrates the second-order reaction `dc/dt = -k c^2` with RK4 and accumulates emitted photons.
///
/// Terms: PH-08-063
pub fn integrate_chemiluminescence(
    initial_concentration: f64,
    rate_constant: f64,
    yield_: f64,
    t_end: Time,
    steps: usize,
) -> Result<ChemEvolution, ChemError> {
    let c0 = check_positive(initial_concentration, ChemError::NonPositiveConcentration)?;
    let k = check_positive(rate_constant, ChemError::NonPositiveRate)?;
    let phi = check_yield(yield_)?;
    let t_end_value = t_end.value();
    if !(t_end_value.is_finite() && t_end_value > 0.0) {
        return Err(ChemError::InvalidTimeSpan);
    }
    if steps == 0 {
        return Err(ChemError::NoSteps);
    }
    let dt = t_end_value / steps as f64;
    let derivative = |c: f64| -k * c * c;
    let mut c = c0;
    let mut photons = 0.0;
    let mut concentration = Vec::with_capacity(steps + 1);
    let mut cumulative_photons = Vec::with_capacity(steps + 1);
    concentration.push((Time::new(0.0), c));
    cumulative_photons.push((Time::new(0.0), photons));
    for i in 1..=steps {
        let k1 = derivative(c);
        let k2 = derivative(c + 0.5 * dt * k1);
        let k3 = derivative(c + 0.5 * dt * k2);
        let k4 = derivative(c + dt * k3);
        let next = c + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        let emitted = 0.5 * (k * c * c + k * next * next) * phi * dt;
        photons += emitted.max(0.0);
        c = next;
        let t = Time::new(i as f64 * dt);
        concentration.push((t, c));
        cumulative_photons.push((t, photons));
    }
    Ok(ChemEvolution {
        concentration,
        cumulative_photons,
    })
}

/// Evolution of a bioluminescent enzyme reaction.
///
/// Terms: PH-08-064
#[derive(Debug, Clone, PartialEq)]
pub struct BioEvolution {
    /// Substrate concentration `S(t)` in mol m^-3.
    pub substrate: Vec<(Time, f64)>,
    /// Cumulative emitted photons per volume in m^-3.
    pub cumulative_photons: Vec<(Time, f64)>,
}

/// Michaelis-Menten reaction rate `v = Vmax S / (Km + S)`, mol m^-3 s^-1.
///
/// Terms: PH-08-064
pub fn michaelis_menten_rate(substrate: f64, vmax: f64, km: f64) -> Result<f64, ChemError> {
    let s = check_positive(substrate, ChemError::NonPositiveConcentration)?;
    let v = check_positive(vmax, ChemError::NonPositiveRate)?;
    let k = check_positive(km, ChemError::NonPositiveConcentration)?;
    Ok(v * s / (k + s))
}

/// Integrates `dS/dt = -Vmax S / (Km + S)` with RK4 and accumulates emitted photons.
///
/// Terms: PH-08-064
pub fn integrate_bioluminescence(
    initial_substrate: f64,
    vmax: f64,
    km: f64,
    yield_: f64,
    t_end: Time,
    steps: usize,
) -> Result<BioEvolution, ChemError> {
    let s0 = check_positive(initial_substrate, ChemError::NonPositiveConcentration)?;
    let v = check_positive(vmax, ChemError::NonPositiveRate)?;
    let k = check_positive(km, ChemError::NonPositiveConcentration)?;
    let phi = check_yield(yield_)?;
    let t_end_value = t_end.value();
    if !(t_end_value.is_finite() && t_end_value > 0.0) {
        return Err(ChemError::InvalidTimeSpan);
    }
    if steps == 0 {
        return Err(ChemError::NoSteps);
    }
    let dt = t_end_value / steps as f64;
    let derivative = |s: f64| -v * s / (k + s);
    let mut s = s0;
    let mut photons = 0.0;
    let mut substrate = Vec::with_capacity(steps + 1);
    let mut cumulative_photons = Vec::with_capacity(steps + 1);
    substrate.push((Time::new(0.0), s));
    cumulative_photons.push((Time::new(0.0), photons));
    for i in 1..=steps {
        let k1 = derivative(s);
        let k2 = derivative(s + 0.5 * dt * k1);
        let k3 = derivative(s + 0.5 * dt * k2);
        let k4 = derivative(s + dt * k3);
        let next = (s + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).max(0.0);
        let rate0 = v * s / (k + s);
        let rate1 = v * next / (k + next);
        photons += 0.5 * (rate0 + rate1) * phi * dt;
        s = next;
        let t = Time::new(i as f64 * dt);
        substrate.push((t, s));
        cumulative_photons.push((t, photons));
    }
    Ok(BioEvolution {
        substrate,
        cumulative_photons,
    })
}
