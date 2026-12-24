//! Spontaneous emission, excited-state decay and spectral line shapes.
//!
//! Rate equation for the excited-state population `N2`:
//!
//! ```text
//! dN2/dt = -(A21 + Q) N2,   N2(t) = N2(0) exp(-t / tau),   tau = 1 / (A21 + Q)
//! ```
//!
//! with Einstein spontaneous-emission coefficient `A21` (`radiative`) and total non-radiative
//! rate `Q` (`nonradiative`). The radiative quantum yield is `Phi = A21 / (A21 + Q)`.
//! An isolated electric dipole radiates the angular pattern `sin^2(theta)` relative to the
//! dipole axis (Einstein 1917; Born & Wolf, *Principles of Optics*, 7th ed.).
//!
//! Terms: PH-08-057, PH-08-061, PH-08-062, PH-08-095

use std::f64::consts::PI;
use std::fmt;

use echo_core::units::{Energy, Frequency, Time};

use crate::emission::planck::PlanckConstants;

/// Errors of the excited-state emission model.
///
/// Terms: PH-08-057, PH-08-095
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmissionError {
    /// A lifetime must be finite and strictly positive.
    NonPositiveLifetime,
    /// A quantum yield must lie in `[0, 1]`.
    YieldOutOfRange,
    /// Both decay rates cannot be zero and must be finite and non-negative.
    InvalidRates,
    /// A time span must be finite and positive.
    InvalidTimeSpan,
    /// The number of integration steps must be positive.
    NoSteps,
}

impl fmt::Display for EmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveLifetime => f.write_str("lifetime must be positive"),
            Self::YieldOutOfRange => f.write_str("quantum yield must lie in [0, 1]"),
            Self::InvalidRates => {
                f.write_str("decay rates must be finite and non-negative, with a positive sum")
            }
            Self::InvalidTimeSpan => f.write_str("time span must be finite and positive"),
            Self::NoSteps => f.write_str("number of steps must be positive"),
        }
    }
}

impl std::error::Error for EmissionError {}

/// Radiative and non-radiative decay rates of an excited state, s^-1.
///
/// Terms: PH-08-057, PH-08-095
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmitterRates {
    /// Einstein A21 (radiative) rate, s^-1.
    pub radiative: Frequency,
    /// Total non-radiative relaxation rate Q, s^-1.
    pub nonradiative: Frequency,
}

impl EmitterRates {
    /// Splits a lifetime `tau` into `kr = Phi / tau` and `knr = (1 - Phi) / tau`.
    ///
    /// Terms: PH-08-057, PH-08-061, PH-08-095
    pub fn from_lifetime_yield(lifetime: Time, quantum_yield: f64) -> Result<Self, EmissionError> {
        let tau = lifetime.value();
        if !(tau.is_finite() && tau > 0.0) {
            return Err(EmissionError::NonPositiveLifetime);
        }
        if !(quantum_yield.is_finite() && (0.0..=1.0).contains(&quantum_yield)) {
            return Err(EmissionError::YieldOutOfRange);
        }
        Ok(Self {
            radiative: Frequency::new(quantum_yield / tau),
            nonradiative: Frequency::new((1.0 - quantum_yield) / tau),
        })
    }

    /// Total decay rate `A21 + Q`, s^-1.
    ///
    /// Terms: PH-08-057, PH-08-095
    pub fn total(&self) -> Frequency {
        Frequency::new(self.radiative.value() + self.nonradiative.value())
    }

    /// Radiative quantum yield `Phi = A21 / (A21 + Q)`.
    ///
    /// Terms: PH-08-057, PH-08-061, PH-08-062, PH-08-095
    pub fn quantum_yield(&self) -> Result<f64, EmissionError> {
        quantum_yield(self.radiative, self.nonradiative)
    }
}

/// Radiative quantum yield `Phi = kr / (kr + knr)`.
///
/// Terms: PH-08-057, PH-08-061, PH-08-062, PH-08-095
pub fn quantum_yield(radiative: Frequency, nonradiative: Frequency) -> Result<f64, EmissionError> {
    let (kr, knr) = (radiative.value(), nonradiative.value());
    let total = kr + knr;
    if !(kr.is_finite() && knr.is_finite() && kr >= 0.0 && knr >= 0.0 && total > 0.0) {
        return Err(EmissionError::InvalidRates);
    }
    Ok(kr / total)
}

/// Integrates `dN/dt = -(kr + knr) N` with classical fourth-order Runge-Kutta.
///
/// Returns samples `(t, N)` from `t = 0` to `t = t_end`, including both endpoints.
/// The exact solution for the check is `N(0) exp(-(kr + knr) t)`.
///
/// Terms: PH-08-057, PH-08-061, PH-08-062, PH-08-095
pub fn integrate_excited_population(
    initial: f64,
    rates: &EmitterRates,
    t_end: Time,
    steps: usize,
) -> Result<Vec<(Time, f64)>, EmissionError> {
    let total = rates.total().value();
    let t_end = t_end.value();
    if !(total.is_finite() && total > 0.0) {
        return Err(EmissionError::InvalidRates);
    }
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(EmissionError::InvalidTimeSpan);
    }
    if steps == 0 {
        return Err(EmissionError::NoSteps);
    }
    let dt = t_end / steps as f64;
    let mut points = Vec::with_capacity(steps + 1);
    let mut n = initial;
    points.push((Time::new(0.0), n));
    let derivative = |v: f64| -total * v;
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

/// Radiative photons emitted per unit volume over a sampled trajectory, by the trapezoid rule
/// on `radiative_rate * N(t) dt`.
///
/// The unit is the unit of `initial` times s^-1 s (photons per volume when `initial` is a
/// number density). The exact integral for an exponential decay is `N0 * Phi`.
///
/// Terms: PH-08-057, PH-08-061, PH-08-062, PH-08-095
pub fn emitted_photons(trajectory: &[(Time, f64)], radiative: Frequency) -> f64 {
    let kr = radiative.value();
    let mut total = 0.0;
    for pair in trajectory.windows(2) {
        let (t0, n0) = (pair[0].0.value(), pair[0].1);
        let (t1, n1) = (pair[1].0.value(), pair[1].1);
        total += 0.5 * (n0 + n1) * kr * (t1 - t0);
    }
    total
}

/// Dipole radiation pattern `sin^2(theta)` of a linear electric dipole, normalised to 1 at 90°.
///
/// `theta` is the angle in radians from the dipole axis.
///
/// Terms: PH-08-095
pub fn dipole_pattern(theta: f64) -> f64 {
    let s = theta.sin();
    s * s
}

/// Einstein relation `A21 = 8 pi h nu^3 / c^3 * B21` for a transition at `frequency`.
///
/// `b21` is the Einstein B coefficient in SI units `m^3 J^-1 s^-2` for an energy density per
/// unit frequency. `h` and `c` are read from `constants`.
///
/// Terms: PH-08-095
pub fn einstein_a_from_b(frequency: Frequency, b21: f64, constants: &PlanckConstants) -> Frequency {
    let nu = frequency.value();
    let h = constants.h.value();
    let c = constants.c.value();
    Frequency::new(8.0 * PI * h * nu.powi(3) / c.powi(3) * b21)
}

/// Photon energy `h nu` in joules for the transition frequency `nu`.
///
/// Terms: PH-08-057, PH-08-095
pub fn photon_energy(frequency: Frequency, constants: &PlanckConstants) -> Energy {
    Energy::new(constants.h.value() * frequency.value())
}

/// Convolution of a Gaussian and a Lorentzian: the Voigt profile, in inverse `x` units.
///
/// `sigma > 0` is the Gaussian standard deviation and `gamma > 0` the Lorentzian half width at
/// half maximum, both in the unit of `x` (nanometres for spectral lines). A zero width returns
/// the other profile; a negative width returns 0.
///
/// Terms: PH-08-057
pub fn voigt_profile(x: f64, sigma: f64, gamma: f64) -> f64 {
    if sigma < 0.0 || gamma < 0.0 || !(sigma.is_finite() && gamma.is_finite() && x.is_finite()) {
        return 0.0;
    }
    let gaussian = |u: f64| {
        if sigma == 0.0 {
            if u == 0.0 { 1.0 } else { 0.0 }
        } else {
            (-0.5 * (u / sigma).powi(2)).exp() / (sigma * (2.0 * PI).sqrt())
        }
    };
    let lorentzian = |d: f64| {
        if gamma == 0.0 {
            if d == 0.0 { 1.0 } else { 0.0 }
        } else {
            gamma / (PI * (d * d + gamma * gamma))
        }
    };
    if sigma == 0.0 {
        return lorentzian(x);
    }
    if gamma == 0.0 {
        return gaussian(x);
    }
    let half = 8.0 * sigma;
    let n = 128usize;
    let du = 2.0 * half / n as f64;
    let integrand = |i: usize| {
        let u = -half + i as f64 * du;
        gaussian(u) * lorentzian(x - u)
    };
    let mut sum = integrand(0) + integrand(n);
    for i in 1..n {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * integrand(i);
    }
    sum * du / 3.0
}

/// Normalised Gaussian band `1 / (sigma sqrt(2 pi)) exp(-(lambda - center)^2 / (2 sigma^2))`
/// in inverse nanometres; returns 0 for non-positive `sigma_nm`.
///
/// Terms: PH-08-057, PH-08-061, PH-08-062, PH-08-102
pub fn gaussian_band_nm(wavelength_nm: f64, center_nm: f64, sigma_nm: f64) -> f64 {
    if !(sigma_nm.is_finite() && sigma_nm > 0.0 && wavelength_nm.is_finite()) {
        return 0.0;
    }
    let z = (wavelength_nm - center_nm) / sigma_nm;
    (-0.5 * z * z).exp() / (sigma_nm * (2.0 * PI).sqrt())
}
