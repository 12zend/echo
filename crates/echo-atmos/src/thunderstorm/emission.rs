//! Lightning-channel optical emission (T1 tier).
//!
//! The channel is treated either as an optically thick blackbody surface or as
//! an optically thin emitter; the regime is an explicit argument. Nitrogen and
//! oxygen line spectra are not included at this tier (PH-08-094 / T2 work).
//!
//! Constants are passed in [`RadiationConstants`]. The convenience constructor
//! [`RadiationConstants::si_2019()`] uses the exact SI 2019 defined values of
//! `h`, `c` and `k_B` (no empirical coefficient is embedded in the physics).
//!
//! Terms: PH-09-026

use core::ops::{Div, Mul};

use echo_core::units::{
    ElectricCurrent, Energy, Length, Power, SpectralRadiance, Temperature, Time, Velocity,
};

use super::{Exitance, ThunderstormError, finite, positive_temperature};

/// Planck constant in joule seconds (J s).
/// Terms: PH-09-026
pub type Action = <Energy as Mul<Time>>::Output;

/// Boltzmann constant in joules per kelvin (J/K).
/// Terms: PH-09-026
pub type BoltzmannConstant = <Energy as Div<Temperature>>::Output;

/// Radiated power per unit channel length in watts per metre (W/m).
/// Terms: PH-09-026
pub type PowerPerLength = <Power as Div<Length>>::Output;

/// Physical constants needed for thermal radiation.
///
/// Terms: PH-09-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiationConstants {
    /// Planck constant `h`.
    pub planck: Action,
    /// Speed of light in vacuum `c`.
    pub speed_of_light: Velocity,
    /// Boltzmann constant `k_B`.
    pub boltzmann: BoltzmannConstant,
}

impl RadiationConstants {
    /// Exact SI 2019 defining values: `h = 6.62607015e-34 J s`,
    /// `c = 299792458 m/s`, `k_B = 1.380649e-23 J/K`.
    ///
    /// These are the SI defining constants (SI Brochure, 9th ed.); the values
    /// match `params/core/constants.toml`.
    ///
    /// Terms: PH-09-026
    pub fn si_2019() -> Self {
        Self {
            planck: Action::new(6.626_070_15e-34),
            speed_of_light: Velocity::new(299_792_458.0),
            boltzmann: BoltzmannConstant::new(1.380_649e-23),
        }
    }
}

/// Wien displacement constant `b = h c / (x k_B)`, with `x` the root of
/// `x = 5 (1 - exp(-x))` (dimensionless root 4.965114231744276...).
const WIEN_X: f64 = 4.965_114_231_744_276;

/// Planck spectral radiance `B_lambda(T)` in `W sr^-1 m^-2 m^-1` (stored SI).
///
/// `B_lambda = (2 h c^2 / lambda^5) / (exp(h c / (lambda k_B T)) - 1)`.
/// Wavelength and temperature must be positive.
///
/// Terms: PH-09-026
pub fn planck_spectral_radiance(
    wavelength: Length,
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<SpectralRadiance, ThunderstormError> {
    let lam = finite(wavelength.value(), "wavelength")?;
    if lam <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "wavelength must be positive",
        ));
    }
    let t = positive_temperature(temperature, "temperature")?;
    let h = constants.planck.value();
    let c = constants.speed_of_light.value();
    let kb = constants.boltzmann.value();
    if h <= 0.0 || c <= 0.0 || kb <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "radiation constants must be positive",
        ));
    }
    let x = h * c / (lam * kb * t);
    let denom = if x > 700.0 { f64::INFINITY } else { x.exp_m1() };
    let value = if denom.is_infinite() {
        0.0
    } else {
        (2.0 * h * c * c / lam.powi(5)) / denom
    };
    Ok(SpectralRadiance::new(value))
}

/// Wien peak wavelength `lambda_max = h c / (x k_B T)`.
///
/// Terms: PH-09-026
pub fn wien_wavelength(
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<Length, ThunderstormError> {
    let t = positive_temperature(temperature, "temperature")?;
    let h = constants.planck.value();
    let c = constants.speed_of_light.value();
    let kb = constants.boltzmann.value();
    if h <= 0.0 || c <= 0.0 || kb <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "radiation constants must be positive",
        ));
    }
    Ok(Length::new(h * c / (WIEN_X * kb * t)))
}

/// Total blackbody exitance `sigma T^4` in W/m^2, with
/// `sigma = 2 pi^5 k_B^4 / (15 h^3 c^2)` derived from the constants.
///
/// Terms: PH-09-026
pub fn stefan_boltzmann_exitance(
    temperature: Temperature,
    constants: &RadiationConstants,
) -> Result<Exitance, ThunderstormError> {
    let t = positive_temperature(temperature, "temperature")?;
    let h = constants.planck.value();
    let c = constants.speed_of_light.value();
    let kb = constants.boltzmann.value();
    if h <= 0.0 || c <= 0.0 || kb <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "radiation constants must be positive",
        ));
    }
    let sigma = 2.0 * core::f64::consts::PI.powi(5) * kb.powi(4) / (15.0 * h.powi(3) * c * c);
    Ok(Exitance::new(sigma * t.powi(4)))
}

/// Fraction of blackbody exitance inside `[lambda_min, lambda_max]`.
///
/// The integral of `pi B_lambda dlambda` is computed by adaptive Simpson
/// quadrature and divided by `sigma T^4`. Both wavelength bounds must be
/// positive and `lambda_min < lambda_max`.
///
/// Terms: PH-09-026
pub fn visible_fraction(
    temperature: Temperature,
    lambda_min: Length,
    lambda_max: Length,
    constants: &RadiationConstants,
) -> Result<f64, ThunderstormError> {
    let t = positive_temperature(temperature, "temperature")?;
    let lo = finite(lambda_min.value(), "minimum wavelength")?;
    let hi = finite(lambda_max.value(), "maximum wavelength")?;
    if lo <= 0.0 || hi <= lo {
        return Err(ThunderstormError::InvalidInput(
            "wavelength bounds must satisfy 0 < min < max",
        ));
    }
    let total = stefan_boltzmann_exitance(temperature, constants)?.value();
    if total <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "blackbody exitance must be positive",
        ));
    }
    let h = constants.planck.value();
    let c = constants.speed_of_light.value();
    let kb = constants.boltzmann.value();
    let f = |lam: f64| -> f64 {
        let x = h * c / (lam * kb * t);
        if x > 700.0 {
            return 0.0;
        }
        core::f64::consts::PI * (2.0 * h * c * c / lam.powi(5)) / x.exp_m1()
    };
    let integral = adaptive_simpson(&f, lo, hi, 1e-9 * total, 30)?;
    Ok(integral / total)
}

/// Emission regime of the lightning channel.
///
/// Terms: PH-09-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EmissionRegime {
    /// Optically thick channel: radiance is the blackbody function.
    OpticallyThickBlackbody,
    /// Optically thin channel: radiance is `tau * B_lambda`, where `tau` is the
    /// optical depth through the channel diameter. The thin limit is accepted
    /// only for `0 < tau <= 0.1`; larger values return an error.
    OpticallyThin {
        /// Optical depth through the channel diameter (dimensionless).
        optical_depth: f64,
    },
}

/// A straight channel segment with uniform temperature, radius and length.
///
/// Terms: PH-09-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelSegment {
    /// Channel temperature.
    pub temperature: Temperature,
    /// Channel radius.
    pub radius: Length,
    /// Channel segment length.
    pub length: Length,
    /// Emission regime.
    pub regime: EmissionRegime,
}

impl ChannelSegment {
    /// Validates the segment parameters.
    ///
    /// Terms: PH-09-026
    pub fn new(
        temperature: Temperature,
        radius: Length,
        length: Length,
        regime: EmissionRegime,
    ) -> Result<Self, ThunderstormError> {
        positive_temperature(temperature, "temperature")?;
        let r = finite(radius.value(), "radius")?;
        let l = finite(length.value(), "length")?;
        if r <= 0.0 || l <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "radius and length must be positive",
            ));
        }
        if let EmissionRegime::OpticallyThin { optical_depth } = regime {
            let tau = finite(optical_depth, "optical depth")?;
            if tau <= 0.0 || tau > 0.1 {
                return Err(ThunderstormError::OutOfRange {
                    name: "optical depth",
                    value: tau,
                    min: f64::MIN_POSITIVE,
                    max: 0.1,
                });
            }
        }
        Ok(Self {
            temperature,
            radius,
            length,
            regime,
        })
    }
}

/// Spectral radiance emitted by a channel segment at `wavelength`.
///
/// Optically thick: `B_lambda(T)`; optically thin: `tau * B_lambda(T)`.
///
/// Terms: PH-09-026
pub fn channel_spectral_radiance(
    wavelength: Length,
    segment: &ChannelSegment,
    constants: &RadiationConstants,
) -> Result<SpectralRadiance, ThunderstormError> {
    let b = planck_spectral_radiance(wavelength, segment.temperature, constants)?.value();
    let value = match segment.regime {
        EmissionRegime::OpticallyThickBlackbody => b,
        EmissionRegime::OpticallyThin { optical_depth } => {
            let tau = finite(optical_depth, "optical depth")?;
            if tau <= 0.0 || tau > 0.1 {
                return Err(ThunderstormError::OutOfRange {
                    name: "optical depth",
                    value: tau,
                    min: f64::MIN_POSITIVE,
                    max: 0.1,
                });
            }
            tau * b
        }
    };
    Ok(SpectralRadiance::new(value))
}

/// Radiated power per unit channel length (W/m).
///
/// Optically thick: lateral surface area per length `2 pi r` times `sigma T^4`.
/// Optically thin: the same expression times the diameter optical depth `tau`
/// (spherical isotropic emission in the thin limit).
///
/// Terms: PH-09-026
pub fn channel_power_per_length(
    segment: &ChannelSegment,
    constants: &RadiationConstants,
) -> Result<PowerPerLength, ThunderstormError> {
    let r = finite(segment.radius.value(), "radius")?;
    let l = finite(segment.length.value(), "length")?;
    if r <= 0.0 || l <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "radius and length must be positive",
        ));
    }
    let area_per_length = 2.0 * core::f64::consts::PI * r;
    let mut flux = stefan_boltzmann_exitance(segment.temperature, constants)?.value();
    match segment.regime {
        EmissionRegime::OpticallyThickBlackbody => {}
        EmissionRegime::OpticallyThin { optical_depth } => {
            let tau = finite(optical_depth, "optical depth")?;
            if tau <= 0.0 || tau > 0.1 {
                return Err(ThunderstormError::OutOfRange {
                    name: "optical depth",
                    value: tau,
                    min: f64::MIN_POSITIVE,
                    max: 0.1,
                });
            }
            flux *= tau;
        }
    }
    Ok(PowerPerLength::new(area_per_length * flux))
}

/// One return-stroke flash in a lightning discharge sequence.
///
/// Terms: PH-09-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Flash {
    /// Time of the stroke peak.
    pub time: Time,
    /// Emission duration of the stroke.
    pub duration: Time,
    /// Peak current of the stroke.
    pub peak_current: ElectricCurrent,
}

/// Builds a deterministic flash sequence from stroke peak times, durations and
/// peak currents. Times must be non-negative and non-decreasing, durations
/// positive, currents positive; all slices must have the same length.
///
/// Terms: PH-09-026
pub fn flash_sequence(
    times: &[Time],
    durations: &[Time],
    peak_currents: &[ElectricCurrent],
) -> Result<Vec<Flash>, ThunderstormError> {
    if times.len() != durations.len() || times.len() != peak_currents.len() {
        return Err(ThunderstormError::Degenerate(
            "flash sequence slices must have equal lengths",
        ));
    }
    let mut previous = -1.0_f64;
    let mut flashes = Vec::with_capacity(times.len());
    for i in 0..times.len() {
        let t = finite(times[i].value(), "stroke time")?;
        let d = finite(durations[i].value(), "stroke duration")?;
        let c = finite(peak_currents[i].value(), "peak current")?;
        if t < 0.0 || t < previous {
            return Err(ThunderstormError::InvalidInput(
                "stroke times must be non-negative and non-decreasing",
            ));
        }
        if d <= 0.0 || c <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "stroke durations and peak currents must be positive",
            ));
        }
        previous = t;
        flashes.push(Flash {
            time: Time::new(t),
            duration: Time::new(d),
            peak_current: ElectricCurrent::new(c),
        });
    }
    Ok(flashes)
}

/// Numerical integration with adaptive Simpson quadrature.
fn adaptive_simpson(
    f: &dyn Fn(f64) -> f64,
    a: f64,
    b: f64,
    tolerance: f64,
    max_depth: u32,
) -> Result<f64, ThunderstormError> {
    let fa = f(a);
    let fb = f(b);
    let m = 0.5 * (a + b);
    let fm = f(m);
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    adaptive_rec(f, a, b, fa, fm, fb, whole, tolerance, max_depth, 0)
}

#[allow(clippy::too_many_arguments)]
fn adaptive_rec(
    f: &dyn Fn(f64) -> f64,
    a: f64,
    b: f64,
    fa: f64,
    fm: f64,
    fb: f64,
    whole: f64,
    tolerance: f64,
    depth_left: u32,
    depth: u32,
) -> Result<f64, ThunderstormError> {
    let m = 0.5 * (a + b);
    let lm = 0.5 * (a + m);
    let rm = 0.5 * (m + b);
    let flm = f(lm);
    let frm = f(rm);
    let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
    let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
    let delta = left + right - whole;
    if depth >= 30 || delta.abs() <= 15.0 * tolerance {
        return Ok(left + right + delta / 15.0);
    }
    if depth_left == 0 {
        return Err(ThunderstormError::NotConverged {
            iterations: depth as usize,
            residual: delta.abs(),
        });
    }
    let left_val = adaptive_rec(
        f,
        a,
        m,
        fa,
        flm,
        fm,
        left,
        tolerance * 0.5,
        depth_left - 1,
        depth + 1,
    )?;
    let right_val = adaptive_rec(
        f,
        m,
        b,
        fm,
        frm,
        fb,
        right,
        tolerance * 0.5,
        depth_left - 1,
        depth + 1,
    )?;
    Ok(left_val + right_val)
}
