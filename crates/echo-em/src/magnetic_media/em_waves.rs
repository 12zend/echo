//! Electromagnetic shielding, Debye magnetic loss and lossy-medium absorption.
//!
//! Conventions: time dependence `e^{j omega t}`, complex relative permittivity
//! `eps_r = eps' - j eps''` and complex relative permeability `mu_r = mu' - j mu''`.
//! A uniform plane-wave slab in air is solved exactly with a 2x2 transfer matrix.
//!
//! References: Schelkunoff (1943); Ott, *Electromagnetic Compatibility Engineering*
//! (edition unverified); Snoek (1948); Jackson §7.
//!
//! Terms: PH-07-027, PH-07-029, PH-07-030

use echo_core::units::{Frequency, Length};

use super::{
    ElectricalConductivity, InverseLength, MagneticFieldStrength, MagneticFluxDensity,
    MagneticMediaError, PowerDensity, Resistance,
};
use crate::circuits::complex::Complex;
use crate::plasma::constants::{EPSILON_0, MU_0, SPEED_OF_LIGHT};

fn positive(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

fn nonnegative(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

fn omega_of(frequency: Frequency) -> Result<f64, MagneticMediaError> {
    let f = positive(frequency.value(), "frequency")?;
    Ok(2.0 * core::f64::consts::PI * f)
}

fn complex_sinh_cosh(z: Complex) -> (Complex, Complex) {
    let ch = z.re.cosh();
    let sh = z.re.sinh();
    let c = z.im.cos();
    let s = z.im.sin();
    (Complex::new(sh * c, ch * s), Complex::new(ch * c, sh * s))
}

/// Skin depth `delta = sqrt(2 / (omega mu sigma))` of a good conductor.
///
/// Terms: PH-07-027
pub fn skin_depth(
    frequency: Frequency,
    conductivity: ElectricalConductivity,
    relative_permeability: f64,
) -> Result<Length, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let sigma = positive(conductivity.value(), "conductivity")?;
    let mur = positive(relative_permeability, "relative permeability")?;
    Ok(Length::new((2.0 / (omega * MU_0 * mur * sigma)).sqrt()))
}

/// Magnitude of the conductor surface impedance `|Z_s| = sqrt(omega mu / (2 sigma))`.
///
/// Terms: PH-07-027
pub fn surface_impedance_magnitude(
    frequency: Frequency,
    conductivity: ElectricalConductivity,
    relative_permeability: f64,
) -> Result<Resistance, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let sigma = positive(conductivity.value(), "conductivity")?;
    let mur = positive(relative_permeability, "relative permeability")?;
    Ok(Resistance::new((omega * MU_0 * mur / sigma).sqrt()))
}

/// Absorption loss `A = 20 log10(e^{t/delta}) = 8.6858896 t / delta` in dB.
///
/// Terms: PH-07-027
pub fn shielding_absorption_db(thickness: Length, skin: Length) -> Result<f64, MagneticMediaError> {
    let t = positive(thickness.value(), "thickness")?;
    let d = positive(skin.value(), "skin depth")?;
    Ok(20.0 / 10.0_f64.ln() * t / d)
}

/// Reflection loss `R = 20 log10(|Z_w / (4 Z_s)|)` in dB for a plane wave in air.
///
/// Terms: PH-07-027
pub fn shielding_reflection_db(
    frequency: Frequency,
    conductivity: ElectricalConductivity,
    relative_permeability: f64,
) -> Result<f64, MagneticMediaError> {
    let z_s = surface_impedance_magnitude(frequency, conductivity, relative_permeability)?.value();
    let z_w = (MU_0 / EPSILON_0).sqrt();
    Ok(20.0 * (z_w / (4.0 * z_s)).log10())
}

/// Complex relative permittivity of a conductor `1 - j sigma / (omega eps0)`.
///
/// Terms: PH-07-027
pub fn conductor_relative_permittivity(
    frequency: Frequency,
    conductivity: ElectricalConductivity,
) -> Result<Complex, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let sigma = nonnegative(conductivity.value(), "conductivity")?;
    Ok(Complex::new(1.0, -sigma / (omega * EPSILON_0)))
}

/// Exact power coefficients of a uniform slab in air at normal incidence.
///
/// `reflectance = |r|^2`, `transmittance = |t|^2`, `absorptance = 1 - R - T`, and
/// `shielding_db = -20 log10 |t|` for the electric-field transmission coefficient.
///
/// Terms: PH-07-027, PH-07-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlabResponse {
    /// Power reflectance `|r|^2`.
    pub reflectance: f64,
    /// Power transmittance `|t|^2`.
    pub transmittance: f64,
    /// Absorbed fraction `1 - R - T`.
    pub absorptance: f64,
    /// Shielding effectiveness in dB, positive for attenuation.
    pub shielding_db: f64,
}

/// Solves a uniform plane-wave slab in air by a 2x2 field transfer matrix.
///
/// `eps_rel` uses `eps' - j eps''`; `mu_r` is real positive. `thickness = 0`
/// gives zero reflection and unit transmission.
///
/// Terms: PH-07-027, PH-07-030
pub fn slab_coefficients(
    frequency: Frequency,
    eps_rel: Complex,
    mu_r: f64,
    thickness: Length,
) -> Result<SlabResponse, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let d = nonnegative(thickness.value(), "thickness")?;
    let mur = positive(mu_r, "relative permeability")?;
    if !(eps_rel.re.is_finite() && eps_rel.re > 0.0 && eps_rel.im.is_finite()) {
        return Err(MagneticMediaError::InvalidInput("relative permittivity"));
    }
    if d == 0.0 {
        return Ok(SlabResponse {
            reflectance: 0.0,
            transmittance: 1.0,
            absorptance: 0.0,
            shielding_db: 0.0,
        });
    }
    let k0 = omega / SPEED_OF_LIGHT;
    let z0 = (MU_0 / EPSILON_0).sqrt();
    let n = (eps_rel * Complex::new(mur, 0.0)).sqrt();
    let gamma = Complex::new(0.0, k0) * n;
    let zm = Complex::new(z0, 0.0) * (Complex::new(mur, 0.0) / eps_rel).sqrt();
    let (sh, ch) = complex_sinh_cosh(gamma.scale(d));
    let a = ch;
    let b = zm * sh;
    let c = sh / zm;
    let dm = ch;
    let z0c = Complex::new(z0, 0.0);
    let t = Complex::new(2.0, 0.0) / ((a + b / z0c) + (z0c * c + dm));
    let r = t * (a + b / z0c) - Complex::new(1.0, 0.0);
    let reflectance = r.norm_sqr();
    let transmittance = t.norm_sqr();
    let absorptance = (1.0 - reflectance - transmittance).max(0.0);
    let t_mag = t.abs().max(1e-300);
    Ok(SlabResponse {
        reflectance,
        transmittance,
        absorptance,
        shielding_db: -20.0 * t_mag.log10(),
    })
}

/// Debye relative permeability `(mu', mu'')` for relaxation strength `delta_mu`
/// and time constant `tau`.
///
/// Terms: PH-07-029
pub fn debye_permeability(
    frequency: Frequency,
    delta_mu: f64,
    relaxation_time: echo_core::units::Time,
) -> Result<(f64, f64), MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let dm = nonnegative(delta_mu, "relaxation strength")?;
    let tau = positive(relaxation_time.value(), "relaxation time")?;
    let x = omega * tau;
    let d = 1.0 + x * x;
    Ok((1.0 + dm / d, dm * x / d))
}

/// Magnetic loss power density `p = (1/2) omega mu0 mu'' |H|^2`.
///
/// `h_amplitude` is the peak magnetic field strength in A m^-1.
///
/// Terms: PH-07-029
pub fn magnetic_loss_density(
    frequency: Frequency,
    mu_double_prime: f64,
    h_amplitude: MagneticFieldStrength,
) -> Result<PowerDensity, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let mu2 = nonnegative(mu_double_prime, "mu''")?;
    let h = h_amplitude.value();
    if !h.is_finite() {
        return Err(MagneticMediaError::InvalidInput("magnetic field"));
    }
    Ok(PowerDensity::new(0.5 * omega * MU_0 * mu2 * h * h))
}

/// Exact attenuation and phase constants `(alpha, beta)` of a lossy medium.
///
/// `eps_real = eps' >= 0`, `eps_imag = eps'' >= 0`, real relative permeability.
///
/// Terms: PH-07-030
pub fn propagation_constants(
    frequency: Frequency,
    eps_real: f64,
    eps_imag: f64,
    mu_r: f64,
) -> Result<(InverseLength, InverseLength), MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let er = nonnegative(eps_real, "eps'")?;
    let ei = nonnegative(eps_imag, "eps''")?;
    let mur = positive(mu_r, "relative permeability")?;
    if er == 0.0 {
        return Err(MagneticMediaError::OutsideDomain("eps' must be positive"));
    }
    let k0 = omega / SPEED_OF_LIGHT;
    let n = (Complex::new(er, -ei) * Complex::new(mur, 0.0)).sqrt();
    let gamma = Complex::new(0.0, k0) * n;
    Ok((InverseLength::new(gamma.re), InverseLength::new(gamma.im)))
}

/// Low-loss attenuation `alpha ~= k0 eps'' / (2 sqrt(eps'))`.
///
/// Terms: PH-07-030
pub fn low_loss_attenuation(
    frequency: Frequency,
    eps_real: f64,
    eps_imag: f64,
) -> Result<InverseLength, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let er = positive(eps_real, "eps'")?;
    let ei = nonnegative(eps_imag, "eps''")?;
    let k0 = omega / SPEED_OF_LIGHT;
    Ok(InverseLength::new(k0 * ei / (2.0 * er.sqrt())))
}

/// Power penetration depth `delta_p = 1 / (2 alpha)`.
///
/// Terms: PH-07-030
pub fn power_penetration_depth(alpha: InverseLength) -> Result<Length, MagneticMediaError> {
    let a = positive(alpha.value(), "attenuation constant")?;
    Ok(Length::new(1.0 / (2.0 * a)))
}

/// Uniform amplitude of a periodic magnetic flux density waveform consistent with
/// `mu'`, `mu''`: `B(t) = mu0 H0 (mu' cos omega t + mu'' sin omega t)`.
///
/// Terms: PH-07-029
pub fn debye_flux_density_at(
    frequency: Frequency,
    mu_prime: f64,
    mu_double_prime: f64,
    h_amplitude: MagneticFieldStrength,
    time: echo_core::units::Time,
) -> Result<MagneticFluxDensity, MagneticMediaError> {
    let omega = omega_of(frequency)?;
    let h = h_amplitude.value();
    if !(h.is_finite() && mu_prime.is_finite() && mu_double_prime.is_finite()) {
        return Err(MagneticMediaError::InvalidInput("field or permeability"));
    }
    let phase = omega * time.value();
    Ok(MagneticFluxDensity::new(
        MU_0 * h * (mu_prime * phase.cos() + mu_double_prime * phase.sin()),
    ))
}
