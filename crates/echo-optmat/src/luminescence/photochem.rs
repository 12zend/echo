//! Photochemistry of dyes: photobleaching, photochromism and fluorescent whitening.
//!
//! - Photobleaching: `dN/dt = -sigma Phi_photon phi_b N`, rate `k_b = sigma Phi phi_b`, with
//!   cross section `sigma` (m^2), photon fluence rate `Phi` (m^-2 s^-1) and bleaching quantum
//!   yield `phi_b`. Irreversible; analytic decay `N(t) = N0 exp(-k_b t)`.
//! - Photochromism: two states with fraction `x` in the coloured form,
//!   `dx/dt = k_f I (1 - x) - k_b(T) x`, `x_pss = k_f I / (k_f I + k_b)`. The thermal back
//!   rate follows Arrhenius `k_b(T) = A exp(-Ea / (k_B T))`. Total absorption is linear in the
//!   two states: `alpha = c [x epsilon_B + (1 - x) epsilon_A]`.
//! - Fluorescent whitening: a UV-A absorber (300–395 nm support) re-emits blue light
//!   (400–600 nm support), so every emitted wavelength is longer than every absorbed one.
//!   Absorbed power `P_abs` yields emitted power `Phi P_abs` with a normalised emission band.
//!
//! Terms: PH-08-097, PH-08-098, PH-08-117

use std::f64::consts::PI;
use std::fmt;

use echo_core::units::{Area, Energy, Frequency, Length, Temperature, Time};

use crate::ocean::erf;

/// Errors of the photochemistry models.
///
/// Terms: PH-08-097, PH-08-098, PH-08-117
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotochemError {
    /// A rate, cross section, concentration or prefactor must be finite and positive.
    NonPositiveInput,
    /// A quantum yield or fraction must lie in `[0, 1]`.
    OutOfRange,
    /// A wavelength or time span is invalid.
    InvalidDomain,
    /// The number of steps must be positive.
    NoSteps,
}

impl fmt::Display for PhotochemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveInput => f.write_str("input must be finite and positive"),
            Self::OutOfRange => f.write_str("value must lie in its physical range"),
            Self::InvalidDomain => f.write_str("wavelength or time span out of range"),
            Self::NoSteps => f.write_str("number of steps must be positive"),
        }
    }
}

impl std::error::Error for PhotochemError {}

fn check_positive(v: f64) -> Result<f64, PhotochemError> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(PhotochemError::NonPositiveInput)
    }
}

/// First-order photobleaching rate `k_b = sigma Phi phi_b`, s^-1.
///
/// `cross_section` is in m^2, `photon_fluence_rate` in m^-2 s^-1 and `quantum_yield`
/// dimensionless.
///
/// Terms: PH-08-097
pub fn bleaching_rate(
    cross_section: Area,
    photon_fluence_rate: f64,
    quantum_yield: f64,
) -> Result<Frequency, PhotochemError> {
    let sigma = check_positive(cross_section.value())?;
    let fluence = check_positive(photon_fluence_rate)?;
    if !(quantum_yield.is_finite() && (0.0..=1.0).contains(&quantum_yield)) {
        return Err(PhotochemError::OutOfRange);
    }
    Ok(Frequency::new(sigma * fluence * quantum_yield))
}

/// Integrates `dN/dt = -k_b N` with RK4; returns residual fraction samples `N(t)/N(0)`.
///
/// Terms: PH-08-097
pub fn integrate_photobleaching(
    rate: Frequency,
    t_end: Time,
    steps: usize,
) -> Result<Vec<(Time, f64)>, PhotochemError> {
    let k = check_positive(rate.value())?;
    let t_end_value = check_positive(t_end.value())?;
    if steps == 0 {
        return Err(PhotochemError::NoSteps);
    }
    let dt = t_end_value / steps as f64;
    let derivative = |n: f64| -k * n;
    let mut n = 1.0;
    let mut points = Vec::with_capacity(steps + 1);
    points.push((Time::new(0.0), n));
    for i in 1..=steps {
        let k1 = derivative(n);
        let k2 = derivative(n + 0.5 * dt * k1);
        let k3 = derivative(n + 0.5 * dt * k2);
        let k4 = derivative(n + dt * k3);
        n += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        points.push((Time::new(i as f64 * dt), n));
    }
    Ok(points)
}

/// Photochemical forward rate `k_f I` from a rate coefficient in m^2 J^-1 and irradiance W m^-2.
///
/// Terms: PH-08-098
pub fn photochromic_forward_rate(
    rate_coefficient: f64,
    irradiance: f64,
) -> Result<Frequency, PhotochemError> {
    let k = check_positive(rate_coefficient)?;
    let i = check_positive(irradiance)?;
    Ok(Frequency::new(k * i))
}

/// Arrhenius thermal back-reaction rate `A exp(-Ea / (k_B T))`, s^-1.
///
/// `k_b` is the Boltzmann constant in J K^-1 (from `const.k_B`).
///
/// Terms: PH-08-098
pub fn arrhenius_rate(
    prefactor: Frequency,
    activation_energy: Energy,
    temperature: Temperature,
    k_b: f64,
) -> Result<Frequency, PhotochemError> {
    let a = check_positive(prefactor.value())?;
    let ea = activation_energy.value();
    if !(ea.is_finite() && ea >= 0.0) {
        return Err(PhotochemError::InvalidDomain);
    }
    let t = check_positive(temperature.value())?;
    let kb = check_positive(k_b)?;
    Ok(Frequency::new(a * (-ea / (kb * t)).exp()))
}

/// Photostationary coloured fraction `x_pss = k_f I / (k_f I + k_b)`.
///
/// Terms: PH-08-098
pub fn photochromic_steady_state(
    forward_rate: Frequency,
    thermal_back_rate: Frequency,
) -> Result<f64, PhotochemError> {
    let kf = forward_rate.value();
    let kb = thermal_back_rate.value();
    if !(kf.is_finite() && kb.is_finite() && kf >= 0.0 && kb >= 0.0 && kf + kb > 0.0) {
        return Err(PhotochemError::NonPositiveInput);
    }
    Ok(kf / (kf + kb))
}

/// Integrates `dx/dt = k_f (1 - x) - k_b x` with RK4 from `initial_x`.
///
/// Terms: PH-08-098
pub fn integrate_photochromism(
    initial_x: f64,
    forward_rate: Frequency,
    thermal_back_rate: Frequency,
    t_end: Time,
    steps: usize,
) -> Result<Vec<(Time, f64)>, PhotochemError> {
    let kf = forward_rate.value();
    let kb = thermal_back_rate.value();
    if !(kf.is_finite() && kb.is_finite() && kf >= 0.0 && kb >= 0.0 && kf + kb > 0.0) {
        return Err(PhotochemError::NonPositiveInput);
    }
    if !(initial_x.is_finite() && (0.0..=1.0).contains(&initial_x)) {
        return Err(PhotochemError::OutOfRange);
    }
    let t_end_value = check_positive(t_end.value())?;
    if steps == 0 {
        return Err(PhotochemError::NoSteps);
    }
    let dt = t_end_value / steps as f64;
    let derivative = |x: f64| kf * (1.0 - x) - kb * x;
    let mut x = initial_x;
    let mut points = Vec::with_capacity(steps + 1);
    points.push((Time::new(0.0), x));
    for i in 1..=steps {
        let k1 = derivative(x);
        let k2 = derivative(x + 0.5 * dt * k1);
        let k3 = derivative(x + 0.5 * dt * k2);
        let k4 = derivative(x + dt * k3);
        x = (x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(0.0, 1.0);
        points.push((Time::new(i as f64 * dt), x));
    }
    Ok(points)
}

/// Two-state absorption coefficient `c [x eps_B + (1 - x) eps_A]`.
///
/// `concentration` is in mol m^-3 and `eps_a`/`eps_b` are molar absorption coefficients in
/// m^2 mol^-1; the result is in m^-1 (unit concentration and cross section times path).
///
/// Terms: PH-08-098
pub fn two_state_absorption(concentration: f64, x: f64, eps_a: f64, eps_b: f64) -> f64 {
    concentration * (x * eps_b + (1.0 - x) * eps_a)
}

/// Fixed absorption support of the fluorescent brightener, nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_ABSORPTION_MIN_NM: f64 = 300.0;
/// Fixed absorption support upper edge, nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_ABSORPTION_MAX_NM: f64 = 395.0;
/// Peak of the brightener absorption band, nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_ABSORPTION_PEAK_NM: f64 = 350.0;
/// Gaussian width of the absorption band, nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_ABSORPTION_SIGMA_NM: f64 = 25.0;
/// Fixed emission support lower edge (above the absorption support), nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_EMISSION_MIN_NM: f64 = 400.0;
/// Fixed emission support upper edge, nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_EMISSION_MAX_NM: f64 = 600.0;
/// Gaussian width of the brightener emission band, nm.
///
/// Terms: PH-08-117
pub const BRIGHTENER_EMISSION_SIGMA_NM: f64 = 25.0;

/// Fluorescent whitening agent: absorption of UV-A and re-emission in the blue.
///
/// Terms: PH-08-117
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrightenerOptics {
    /// Absorbance (base 10) at the absorption peak, dimensionless.
    pub absorbance_peak: f64,
    /// Emission quantum yield in `[0, 1]`.
    pub quantum_yield: f64,
    /// Peak wavelength of the emission band in metres.
    pub emission_peak: Length,
}

impl BrightenerOptics {
    /// Builds the optics of a brightener, validating physical ranges.
    ///
    /// Terms: PH-08-117
    pub fn new(
        absorbance_peak: f64,
        quantum_yield: f64,
        emission_peak: Length,
    ) -> Result<Self, PhotochemError> {
        if !(absorbance_peak.is_finite() && absorbance_peak >= 0.0) {
            return Err(PhotochemError::OutOfRange);
        }
        if !(quantum_yield.is_finite() && (0.0..=1.0).contains(&quantum_yield)) {
            return Err(PhotochemError::OutOfRange);
        }
        let peak_nm = emission_peak.value() * 1.0e9;
        if !(BRIGHTENER_EMISSION_MIN_NM..=BRIGHTENER_EMISSION_MAX_NM).contains(&peak_nm) {
            return Err(PhotochemError::InvalidDomain);
        }
        Ok(Self {
            absorbance_peak,
            quantum_yield,
            emission_peak,
        })
    }

    /// Fraction of incident light absorbed at `wavelength_nm`.
    ///
    /// Zero outside `[300, 395]` nm; inside, `1 - 10^(-A_peak exp(-(lambda-350)^2/(2*25^2)))`.
    ///
    /// Terms: PH-08-117
    pub fn absorption_fraction(&self, wavelength_nm: f64) -> f64 {
        if !(BRIGHTENER_ABSORPTION_MIN_NM..=BRIGHTENER_ABSORPTION_MAX_NM).contains(&wavelength_nm) {
            return 0.0;
        }
        let z = (wavelength_nm - BRIGHTENER_ABSORPTION_PEAK_NM) / BRIGHTENER_ABSORPTION_SIGMA_NM;
        let absorbance = self.absorbance_peak * (-0.5 * z * z).exp();
        1.0 - 10.0_f64.powf(-absorbance)
    }

    /// Absorbed power from an incident spectral irradiance in W m^-2 nm^-1.
    ///
    /// Simpson integration over the absorption support 300–395 nm at 0.25 nm steps.
    ///
    /// Terms: PH-08-117
    pub fn absorbed_power(&self, incident_w_m2_nm: impl Fn(f64) -> f64) -> f64 {
        let n = 380usize;
        let a = BRIGHTENER_ABSORPTION_MIN_NM;
        let b = BRIGHTENER_ABSORPTION_MAX_NM;
        let h = (b - a) / n as f64;
        let integrand = |lambda: f64| incident_w_m2_nm(lambda) * self.absorption_fraction(lambda);
        let mut sum = integrand(a) + integrand(b);
        for i in 1..n {
            sum += if i % 2 == 1 { 4.0 } else { 2.0 } * integrand(a + i as f64 * h);
        }
        (sum * h / 3.0).max(0.0)
    }

    /// Normalised emission shape in nm^-1 on `[400, 600]` nm (truncated Gaussian).
    ///
    /// Integrates to 1 over the support; zero outside.
    ///
    /// Terms: PH-08-117
    pub fn emission_density_nm(&self, wavelength_nm: f64) -> f64 {
        if !(BRIGHTENER_EMISSION_MIN_NM..=BRIGHTENER_EMISSION_MAX_NM).contains(&wavelength_nm) {
            return 0.0;
        }
        let peak_nm = self.emission_peak.value() * 1.0e9;
        let sigma = BRIGHTENER_EMISSION_SIGMA_NM;
        let norm = 0.5
            * (erf((BRIGHTENER_EMISSION_MAX_NM - peak_nm) / (sigma * 2.0_f64.sqrt()))
                - erf((BRIGHTENER_EMISSION_MIN_NM - peak_nm) / (sigma * 2.0_f64.sqrt())));
        if !(norm.is_finite() && norm > 0.0) {
            return 0.0;
        }
        let z = (wavelength_nm - peak_nm) / sigma;
        (-0.5 * z * z).exp() / (sigma * (2.0 * PI).sqrt() * norm)
    }

    /// Emitted power per unit wavelength (in the incident unit per nm) at `wavelength_nm`.
    ///
    /// `absorbed_power` is the total absorbed power in W m^-2; the result is
    /// `absorbed_power * quantum_yield * emission_density_nm`. The wavelength-integrated
    /// emitted power equals `quantum_yield * absorbed_power`.
    ///
    /// Terms: PH-08-117
    pub fn emitted_power_density(&self, wavelength_nm: f64, absorbed_power: f64) -> f64 {
        absorbed_power * self.quantum_yield * self.emission_density_nm(wavelength_nm)
    }
}
