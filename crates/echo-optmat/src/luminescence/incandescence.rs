//! Incandescence: grey-body thermal emission from Planck's law.
//!
//! A hot solid with spectral emissivity `epsilon` radiates
//! `L_lambda(lambda, T) = epsilon * B_lambda(lambda, T)`, where `B_lambda` is
//! [`crate::emission::planck::spectral_radiance`]. For a grey body the integrated radiance is
//! `epsilon * sigma * T^4 / pi`, and the spectral peak follows Wien's displacement law
//! `lambda_max T = b` with `b = 2.897771955e-3 m K`.
//!
//! Terms: PH-08-060

use std::fmt;

use echo_core::units::{Length, Radiance, SpectralRadiance, Temperature};

use crate::emission::planck::{PlanckConstants, spectral_radiance};

/// Wien's displacement constant `b = h c / (x k_B)` with `x = 4.965114231744276`, m K.
///
/// CODATA 2022 derived value.
///
/// Terms: PH-08-060
pub const WIEN_B: f64 = 2.897_771_955e-3;

/// Errors of the incandescence model.
///
/// Terms: PH-08-060
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncandescenceError {
    /// Temperature must be finite and positive.
    NonPositiveTemperature,
    /// Emissivity must lie in `[0, 1]`.
    EmissivityOutOfRange,
    /// The integration needs at least two intervals.
    NoSteps,
}

impl fmt::Display for IncandescenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveTemperature => f.write_str("temperature must be positive"),
            Self::EmissivityOutOfRange => f.write_str("emissivity must lie in [0, 1]"),
            Self::NoSteps => f.write_str("integration steps must be positive"),
        }
    }
}

impl std::error::Error for IncandescenceError {}

fn check_temperature(t: Temperature) -> Result<f64, IncandescenceError> {
    let value = t.value();
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(IncandescenceError::NonPositiveTemperature)
    }
}

fn check_emissivity(emissivity: f64) -> Result<f64, IncandescenceError> {
    if emissivity.is_finite() && (0.0..=1.0).contains(&emissivity) {
        Ok(emissivity)
    } else {
        Err(IncandescenceError::EmissivityOutOfRange)
    }
}

/// Grey-body spectral radiance `epsilon B_lambda` in W sr^-1 m^-2 m^-1 (SI stored value).
///
/// Terms: PH-08-060
pub fn graybody_spectral_radiance(
    constants: &PlanckConstants,
    wavelength: Length,
    temperature: Temperature,
    emissivity: f64,
) -> Result<SpectralRadiance, IncandescenceError> {
    let eps = check_emissivity(emissivity)?;
    check_temperature(temperature)?;
    if !(wavelength.value().is_finite() && wavelength.value() > 0.0) {
        return Err(IncandescenceError::NonPositiveTemperature);
    }
    let planck = spectral_radiance(constants, wavelength, temperature);
    Ok(SpectralRadiance::new(eps * planck.value()))
}

/// Integrated grey-body radiance `int L_lambda dlambda` in W sr^-1 m^-2.
///
/// Simpson integration in `s = ln(lambda)` from 1 nm to 1 m. The expected closed form is
/// `epsilon * sigma_SB * T^4 / pi`.
///
/// Terms: PH-08-060
pub fn integrated_radiance(
    constants: &PlanckConstants,
    temperature: Temperature,
    emissivity: f64,
    steps: usize,
) -> Result<Radiance, IncandescenceError> {
    let t = check_temperature(temperature)?;
    let eps = check_emissivity(emissivity)?;
    if steps == 0 {
        return Err(IncandescenceError::NoSteps);
    }
    let n = steps.max(2);
    let s0 = 1.0e-9_f64.ln();
    let s1 = 1.0_f64.ln();
    let ds = (s1 - s0) / n as f64;
    let integrand = |s: f64| {
        let lambda = s.exp();
        let b = crate::emission::planck::spectral_radiance(
            constants,
            Length::new(lambda),
            Temperature::new(t),
        );
        eps * b.value() * lambda
    };
    let mut sum = integrand(s0) + integrand(s1);
    for i in 1..n {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * integrand(s0 + i as f64 * ds);
    }
    Ok(Radiance::new(sum * ds / 3.0))
}

/// Wien peak wavelength of the grey-body spectrum, by golden-section search on `ln lambda`.
///
/// The expected value is `WIEN_B / T`. The search bracket is 1 nm to 10 cm.
///
/// Terms: PH-08-060
pub fn peak_wavelength(
    constants: &PlanckConstants,
    temperature: Temperature,
) -> Result<Length, IncandescenceError> {
    let t = check_temperature(temperature)?;
    let objective =
        |s: f64| spectral_radiance(constants, Length::new(s.exp()), Temperature::new(t)).value();
    let mut lo = 1.0e-9_f64.ln();
    let mut hi = 0.1_f64.ln();
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = objective(c);
    let mut fd = objective(d);
    for _ in 0..120 {
        if fc > fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = objective(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = objective(d);
        }
    }
    Ok(Length::new((0.5 * (lo + hi)).exp()))
}

/// Fraction of the grey-body radiance inside `[short, long]`, for example visible light.
///
/// Uses the same Simpson integration as [`integrated_radiance`].
///
/// Terms: PH-08-060
pub fn band_fraction(
    constants: &PlanckConstants,
    temperature: Temperature,
    emissivity: f64,
    short: Length,
    long: Length,
    steps: usize,
) -> Result<f64, IncandescenceError> {
    let t = check_temperature(temperature)?;
    let eps = check_emissivity(emissivity)?;
    if steps == 0 || short.value() <= 0.0 || long.value() <= short.value() {
        return Err(IncandescenceError::NoSteps);
    }
    let n = steps.max(2);
    let s0 = short.value().ln();
    let s1 = long.value().ln();
    let ds = (s1 - s0) / n as f64;
    let integrand = |s: f64| {
        let lambda = s.exp();
        let b = spectral_radiance(constants, Length::new(lambda), Temperature::new(t));
        eps * b.value() * lambda
    };
    let mut sum = integrand(s0) + integrand(s1);
    for i in 1..n {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * integrand(s0 + i as f64 * ds);
    }
    let band = sum * ds / 3.0;
    let total = integrated_radiance(constants, temperature, emissivity, steps)?.value();
    if total <= 0.0 || !total.is_finite() {
        return Err(IncandescenceError::NonPositiveTemperature);
    }
    Ok(band / total)
}
