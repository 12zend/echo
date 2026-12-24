//! Compact-object and strong-field models (T-0397): gravitational waves from a
//! circular binary, a thin accretion disk, a relativistic jet and Hawking
//! radiation.
//!
//! Terms: PH-18-007, PH-18-022, PH-18-023, PH-18-048

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{Frequency, Length, Mass, Power, Temperature, Time};

/// Errors of the compact-object models.
#[derive(Debug, Clone, PartialEq)]
pub enum CompactError {
    /// An input is non-positive or outside its domain.
    OutOfRange(&'static str, f64),
}

impl fmt::Display for CompactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(what, value) => write!(f, "{what} out of range: {value}"),
        }
    }
}

impl std::error::Error for CompactError {}

fn positive(what: &'static str, value: f64) -> Result<f64, CompactError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CompactError::OutOfRange(what, value))
    }
}

// ---------------------------------------------------------------------------
// PH-18-007 gravitational waves
// ---------------------------------------------------------------------------

/// Chirp mass `M_c = (m1 m2)^(3/5) / (m1 + m2)^(1/5)`.
///
/// Terms: PH-18-007
pub fn chirp_mass(m1: Mass, m2: Mass) -> Result<Mass, CompactError> {
    positive("m1", m1.value())?;
    positive("m2", m2.value())?;
    let mc = (m1.value() * m2.value()).powf(0.6) / (m1.value() + m2.value()).powf(0.2);
    Ok(Mass::new(mc))
}

/// Frequency derivative `df/dt = (96/5) pi^(8/3) (G M_c / c^3)^(5/3) f^(11/3)`.
/// Returns Hz s^-1.
///
/// Terms: PH-18-007
pub fn gw_frequency_derivative(
    f: Frequency,
    chirp_mass: Mass,
    g: f64,
    c: f64,
) -> Result<f64, CompactError> {
    positive("frequency", f.value())?;
    positive("chirp mass", chirp_mass.value())?;
    positive("G", g)?;
    positive("c", c)?;
    Ok(96.0 / 5.0
        * PI.powf(8.0 / 3.0)
        * (g * chirp_mass.value() / c.powi(3)).powf(5.0 / 3.0)
        * f.value().powf(11.0 / 3.0))
}

/// Gravitational-wave strain amplitude
/// `h0 = (4/d) (G M_c / c^2)^(5/3) (pi f / c)^(2/3)`.
///
/// Terms: PH-18-007
pub fn gw_strain_amplitude(
    f: Frequency,
    chirp_mass: Mass,
    distance: Length,
    g: f64,
    c: f64,
) -> Result<f64, CompactError> {
    positive("frequency", f.value())?;
    positive("chirp mass", chirp_mass.value())?;
    positive("distance", distance.value())?;
    Ok(4.0 / distance.value()
        * (g * chirp_mass.value() / (c * c)).powf(5.0 / 3.0)
        * (PI * f.value() / c).powf(2.0 / 3.0))
}

/// Time to merger for a circular binary at frequency `f`:
/// `t_c = (5/256) (G M_c / c^3)^(-5/3) (pi f)^(-8/3)`.
///
/// Terms: PH-18-007
pub fn gw_time_to_merger(
    f: Frequency,
    chirp_mass: Mass,
    g: f64,
    c: f64,
) -> Result<Time, CompactError> {
    positive("frequency", f.value())?;
    positive("chirp mass", chirp_mass.value())?;
    let t = 5.0 / 256.0
        * (g * chirp_mass.value() / c.powi(3)).powf(-5.0 / 3.0)
        * (PI * f.value()).powf(-8.0 / 3.0);
    Ok(Time::new(t))
}

/// Accumulated gravitational-wave phase from `f_ref` to `f` in the 0PN chirp:
/// `dPhi/df = 2 pi f / (df/dt)`, which integrates to
/// `(6 pi / (5 C)) (f_ref^(-5/3) - f^(-5/3))`, with
/// `C = (96/5) pi^(8/3) (G M_c / c^3)^(5/3)`.
///
/// Terms: PH-18-007
pub fn gw_phase_difference(
    f: Frequency,
    f_ref: Frequency,
    chirp_mass: Mass,
    g: f64,
    c: f64,
) -> Result<f64, CompactError> {
    positive("frequency", f.value())?;
    positive("reference frequency", f_ref.value())?;
    let c_coef =
        96.0 / 5.0 * PI.powf(8.0 / 3.0) * (g * chirp_mass.value() / c.powi(3)).powf(5.0 / 3.0);
    Ok(6.0 * PI / (5.0 * c_coef) * (f_ref.value().powf(-5.0 / 3.0) - f.value().powf(-5.0 / 3.0)))
}

// ---------------------------------------------------------------------------
// PH-18-022 accretion disk
// ---------------------------------------------------------------------------

/// Schwarzschild innermost stable circular orbit `r_in = 6 G M / c^2`.
///
/// Terms: PH-18-022
pub fn isco_radius(mass: Mass, g: f64, c: f64) -> Result<Length, CompactError> {
    positive("mass", mass.value())?;
    Ok(Length::new(6.0 * g * mass.value() / (c * c)))
}

/// Thin-disk surface flux
/// `F(r) = (3 G M Mdot)/(8 pi r^3) * (1 - sqrt(r_in / r))` (W m^-2).
///
/// Terms: PH-18-022
pub fn disk_flux(
    radius: Length,
    inner_radius: Length,
    mdot_kg_s: f64,
    mass: Mass,
    g: f64,
) -> Result<f64, CompactError> {
    positive("radius", radius.value())?;
    positive("inner radius", inner_radius.value())?;
    positive("accretion rate", mdot_kg_s)?;
    if radius.value() <= inner_radius.value() {
        return Ok(0.0);
    }
    let r = radius.value();
    Ok(3.0 * g * mass.value() * mdot_kg_s / (8.0 * PI * r.powi(3))
        * (1.0 - (inner_radius.value() / r).sqrt()))
}

/// Local effective temperature `T(r) = (F(r)/sigma_SB)^(1/4)`.
///
/// Terms: PH-18-022
pub fn disk_temperature(
    radius: Length,
    inner_radius: Length,
    mdot_kg_s: f64,
    mass: Mass,
    g: f64,
    sigma_sb: f64,
) -> Result<Temperature, CompactError> {
    positive("sigma_SB", sigma_sb)?;
    let f = disk_flux(radius, inner_radius, mdot_kg_s, mass, g)?;
    Ok(Temperature::new((f / sigma_sb).max(0.0).powf(0.25)))
}

/// Relativistic efficiency at ISCO `eta = 1 - sqrt(8/9)` (Schwarzschild).
///
/// Terms: PH-18-022
pub fn isco_efficiency() -> f64 {
    1.0 - (8.0 / 9.0_f64).sqrt()
}

/// Gravitational + Doppler factor
/// `g = sqrt(1 - r_s/r) / (Gamma (1 - beta cos theta))`.
///
/// `beta` is the orbital speed in units of c and `cos_theta` is the cosine
/// between the velocity and the direction to the observer.
///
/// Terms: PH-18-022
pub fn disk_shift_factor(
    radius: Length,
    mass: Mass,
    g: f64,
    c: f64,
    beta: f64,
    cos_theta: f64,
) -> Result<f64, CompactError> {
    positive("radius", radius.value())?;
    let rs = 2.0 * g * mass.value() / (c * c);
    let grav = (1.0 - rs / radius.value()).max(0.0).sqrt();
    if !(0.0..1.0).contains(&beta) {
        return Err(CompactError::OutOfRange("beta", beta));
    }
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    Ok(grav / (gamma * (1.0 - beta * cos_theta)))
}

/// Keplerian orbital speed in units of c at radius r (Newtonian estimate capped
/// below 1; the caller should stay outside the ISCO).
///
/// Terms: PH-18-022
pub fn disk_orbital_beta(radius: Length, mass: Mass, g: f64, c: f64) -> Result<f64, CompactError> {
    positive("radius", radius.value())?;
    Ok((g * mass.value() / (radius.value() * c * c))
        .sqrt()
        .min(0.99))
}

// ---------------------------------------------------------------------------
// PH-18-023 relativistic jet
// ---------------------------------------------------------------------------

/// Speed `beta = sqrt(1 - 1/Gamma^2)` for a Lorentz factor `Gamma >= 1`.
///
/// Terms: PH-18-023
pub fn beta_from_lorentz(gamma: f64) -> Result<f64, CompactError> {
    if !gamma.is_finite() || gamma < 1.0 {
        return Err(CompactError::OutOfRange("Lorentz factor", gamma));
    }
    Ok((1.0 - 1.0 / (gamma * gamma)).sqrt())
}

/// Doppler factor `delta = 1 / (Gamma (1 - beta cos theta))`.
///
/// Terms: PH-18-023
pub fn doppler_factor(gamma: f64, theta_rad: f64) -> Result<f64, CompactError> {
    let beta = beta_from_lorentz(gamma)?;
    Ok(1.0 / (gamma * (1.0 - beta * theta_rad.cos())))
}

/// Apparent transverse speed `beta_app = beta sin(theta) / (1 - beta cos(theta))`.
///
/// Terms: PH-18-023
pub fn apparent_speed(gamma: f64, theta_rad: f64) -> Result<f64, CompactError> {
    let beta = beta_from_lorentz(gamma)?;
    let denom = 1.0 - beta * theta_rad.cos();
    if denom <= 1e-12 {
        return Err(CompactError::OutOfRange("1 - beta cos(theta)", denom));
    }
    Ok(beta * theta_rad.sin() / denom)
}

/// Observed-time compression `dt_obs / dt_src = 1 - beta cos(theta)`.
///
/// Terms: PH-18-023
pub fn observed_time_factor(gamma: f64, theta_rad: f64) -> Result<f64, CompactError> {
    let beta = beta_from_lorentz(gamma)?;
    Ok(1.0 - beta * theta_rad.cos())
}

/// Doppler boosting `S_obs / S_rest = delta^(p + alpha)` (`p = 3` blob, `p = 2`
/// continuous jet).
///
/// Terms: PH-18-023
pub fn beaming_factor(delta: f64, p: f64, alpha: f64) -> f64 {
    delta.powf(p + alpha)
}

// ---------------------------------------------------------------------------
// PH-18-048 Hawking radiation
// ---------------------------------------------------------------------------

/// Hawking temperature `T_H = hbar c^3 / (8 pi G M k_B)`.
///
/// Terms: PH-18-048
pub fn hawking_temperature(
    mass: Mass,
    g: f64,
    c: f64,
    hbar: f64,
    k_b: f64,
) -> Result<Temperature, CompactError> {
    positive("mass", mass.value())?;
    positive("hbar", hbar)?;
    positive("k_B", k_b)?;
    Ok(Temperature::new(
        hbar * c.powi(3) / (8.0 * PI * g * mass.value() * k_b),
    ))
}

/// Hawking power `P = hbar c^6 / (15360 pi G^2 M^2)`.
///
/// Terms: PH-18-048
pub fn hawking_power(mass: Mass, g: f64, c: f64, hbar: f64) -> Result<Power, CompactError> {
    positive("mass", mass.value())?;
    positive("hbar", hbar)?;
    Ok(Power::new(
        hbar * c.powi(6) / (15360.0 * PI * g * g * mass.value().powi(2)),
    ))
}

/// Evaporation time `t_ev = 5120 pi G^2 M^3 / (hbar c^4)`.
///
/// Terms: PH-18-048
pub fn evaporation_time(mass: Mass, g: f64, c: f64, hbar: f64) -> Result<Time, CompactError> {
    positive("mass", mass.value())?;
    positive("hbar", hbar)?;
    Ok(Time::new(
        5120.0 * PI * g * g * mass.value().powi(3) / (hbar * c.powi(4)),
    ))
}
