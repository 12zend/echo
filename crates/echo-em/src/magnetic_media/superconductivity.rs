//! London penetration, Meissner screening and Josephson junction models.
//!
//! References: F. London and H. London (1935); Bardeen, Cooper & Schrieffer (1957);
//! Josephson (1962); Stewart (1968) and McCumber (1968); Ambegaokar & Baratoff
//! (1963). Editions and pages are unverified.
//!
//! Terms: PH-07-010, PH-07-061, PH-07-062

use echo_core::units::{ElectricCurrent, Energy, Frequency, Length, Temperature};

use super::{Capacitance, MagneticFluxDensity, MagneticMediaError, Resistance, Voltage};
use crate::magnetism::MagneticFlux;
use crate::plasma::NumberDensity;
use crate::plasma::constants::{BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, PLANCK};

const HBAR: f64 = PLANCK / (2.0 * core::f64::consts::PI);

const MU_0: f64 = 1.256_637_061_27e-6;

fn positive(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

/// London penetration depth `lambda_L = sqrt(m_e / (mu_0 n_s e^2))`.
///
/// Terms: PH-07-010, PH-07-061
pub fn london_penetration_depth(
    superfluid_density: NumberDensity,
) -> Result<Length, MagneticMediaError> {
    let ns = positive(superfluid_density.value(), "superfluid density")?;
    let value = (ELECTRON_MASS / (MU_0 * ns * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE)).sqrt();
    Ok(Length::new(value))
}

/// London field profile `B(x) = B_0 exp(-x / lambda)` at depth `x`.
///
/// Terms: PH-07-010, PH-07-061
pub fn london_field_profile(
    surface_field: MagneticFluxDensity,
    depth: Length,
    lambda: Length,
) -> Result<MagneticFluxDensity, MagneticMediaError> {
    let b0 = surface_field.value();
    let x = depth.value();
    let l = positive(lambda.value(), "penetration depth")?;
    if !(b0.is_finite() && x.is_finite() && x >= 0.0) {
        return Err(MagneticMediaError::InvalidInput("field or depth"));
    }
    Ok(MagneticFluxDensity::new(b0 * (-x / l).exp()))
}

/// Two-fluid temperature dependence `lambda(T) = lambda(0) / sqrt(1 - (T/T_c)^4)`.
///
/// Terms: PH-07-061
pub fn penetration_depth_at_temperature(
    lambda_zero: Length,
    temperature: Temperature,
    critical_temperature: Temperature,
) -> Result<Length, MagneticMediaError> {
    let l0 = positive(lambda_zero.value(), "lambda(0)")?;
    let t = temperature.value();
    let tc = positive(critical_temperature.value(), "critical temperature")?;
    if !(t.is_finite() && t >= 0.0) {
        return Err(MagneticMediaError::InvalidInput("temperature"));
    }
    if t >= tc {
        return Err(MagneticMediaError::OutsideDomain(
            "temperature at or above T_c",
        ));
    }
    let ratio = t / tc;
    Ok(Length::new(l0 / (1.0 - ratio.powi(4)).sqrt()))
}

/// Equator surface field of a perfectly diamagnetic sphere in a uniform field:
/// `1.5 B_0` (Landau & Lifshitz, *Electrodynamics of Continuous Media*, unverified).
///
/// Terms: PH-07-061
pub fn meissner_sphere_equator_field(
    applied_field: MagneticFluxDensity,
) -> Result<MagneticFluxDensity, MagneticMediaError> {
    let b = applied_field.value();
    if !b.is_finite() {
        return Err(MagneticMediaError::InvalidInput("applied field"));
    }
    Ok(MagneticFluxDensity::new(1.5 * b))
}

/// Response of a body cooled in a field below `T_c`.
///
/// Terms: PH-07-061
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoolingMode {
    /// Normal metal: field remains the applied field.
    Normal,
    /// Perfect conductor: flux is frozen and stays the same.
    PerfectConductor,
    /// Superconductor: Meissner expels the field from the interior.
    Superconductor,
}

/// Interior field after cooling in a uniform applied field.
///
/// Terms: PH-07-061
pub fn field_inside_after_cooling(
    mode: CoolingMode,
    applied_field: MagneticFluxDensity,
) -> Result<MagneticFluxDensity, MagneticMediaError> {
    let b = applied_field.value();
    if !b.is_finite() {
        return Err(MagneticMediaError::InvalidInput("applied field"));
    }
    Ok(MagneticFluxDensity::new(match mode {
        CoolingMode::Normal | CoolingMode::PerfectConductor => b,
        CoolingMode::Superconductor => 0.0,
    }))
}

/// DC Josephson current `I = I_c sin(phi)`.
///
/// Terms: PH-07-062
pub fn josephson_dc_current(
    critical_current: ElectricCurrent,
    phase_rad: f64,
) -> Result<ElectricCurrent, MagneticMediaError> {
    let ic = critical_current.value();
    if !(ic.is_finite() && ic >= 0.0) {
        return Err(MagneticMediaError::InvalidInput("critical current"));
    }
    if !phase_rad.is_finite() {
        return Err(MagneticMediaError::InvalidInput("phase"));
    }
    Ok(ElectricCurrent::new(ic * phase_rad.sin()))
}

/// Josephson oscillation frequency `f = 2 e V / h` for a DC voltage `V`.
///
/// Terms: PH-07-062
pub fn josephson_frequency(voltage: Voltage) -> Result<Frequency, MagneticMediaError> {
    let v = voltage.value();
    if !v.is_finite() {
        return Err(MagneticMediaError::InvalidInput("voltage"));
    }
    Ok(Frequency::new(2.0 * ELEMENTARY_CHARGE * v.abs() / PLANCK))
}

/// Shapiro step voltage `V_n = n h f / (2 e)`.
///
/// Terms: PH-07-062
pub fn shapiro_step_voltage(
    frequency: Frequency,
    step: i32,
) -> Result<Voltage, MagneticMediaError> {
    let f = frequency.value();
    if !(f.is_finite() && f >= 0.0) {
        return Err(MagneticMediaError::InvalidInput("frequency"));
    }
    Ok(Voltage::new(
        f64::from(step) * PLANCK * f / (2.0 * ELEMENTARY_CHARGE),
    ))
}

/// Magnetic flux quantum `Phi_0 = h / (2 e)` in Wb.
///
/// Terms: PH-07-062
pub fn flux_quantum() -> MagneticFlux {
    MagneticFlux::new(PLANCK / (2.0 * ELEMENTARY_CHARGE))
}

/// Fraunhofer critical current `I_c(Phi) = I_c0 |sin(pi Phi / Phi_0) / (pi Phi / Phi_0)|`.
///
/// Terms: PH-07-062
pub fn fraunhofer_current(
    flux: MagneticFlux,
    ic_zero: ElectricCurrent,
) -> Result<ElectricCurrent, MagneticMediaError> {
    let phi = flux.value();
    let ic0 = positive(ic_zero.value(), "critical current")?;
    if !phi.is_finite() {
        return Err(MagneticMediaError::InvalidInput("flux"));
    }
    let phi0 = flux_quantum().value();
    let x = core::f64::consts::PI * phi / phi0;
    let factor = if x.abs() < 1e-12 {
        1.0
    } else {
        (x.sin() / x).abs()
    };
    Ok(ElectricCurrent::new(ic0 * factor))
}

/// Ambegaokar–Baratoff product `I_c R_N = (pi Delta / (2 e)) tanh(Delta / (2 k_B T))`.
///
/// With `temperature = None` the zero-temperature limit `tanh -> 1` is used.
///
/// Terms: PH-07-062
pub fn ambegaokar_baratoff(
    gap_energy: Energy,
    temperature: Option<Temperature>,
) -> Result<Voltage, MagneticMediaError> {
    let delta = positive(gap_energy.value(), "gap energy")?;
    let factor = match temperature {
        None => 1.0,
        Some(t) => {
            let tk = positive(t.value(), "temperature")?;
            (delta / (2.0 * BOLTZMANN * tk)).tanh()
        }
    };
    Ok(Voltage::new(
        core::f64::consts::PI * delta / (2.0 * ELEMENTARY_CHARGE) * factor,
    ))
}

/// Stewart–McCumber parameter `beta_c = 2 e I_c R_N^2 C / hbar`.
///
/// Terms: PH-07-062
pub fn stewart_mccumber_beta(
    critical_current: ElectricCurrent,
    normal_resistance: Resistance,
    capacitance: Capacitance,
) -> Result<f64, MagneticMediaError> {
    let ic = positive(critical_current.value(), "critical current")?;
    let rn = positive(normal_resistance.value(), "normal resistance")?;
    let c = positive(capacitance.value(), "capacitance")?;
    Ok(2.0 * ELEMENTARY_CHARGE * ic * rn * rn * c / HBAR)
}

/// RCSJ plasma frequency `omega_p = sqrt(2 e I_c / (hbar C))`, rad s^-1 (stored as `Frequency`).
///
/// Terms: PH-07-062
pub fn rcsj_plasma_frequency(
    critical_current: ElectricCurrent,
    capacitance: Capacitance,
) -> Result<Frequency, MagneticMediaError> {
    let ic = positive(critical_current.value(), "critical current")?;
    let c = positive(capacitance.value(), "capacitance")?;
    Ok(Frequency::new(
        (2.0 * ELEMENTARY_CHARGE * ic / (HBAR * c)).sqrt(),
    ))
}

/// One RK4 step of the normalized RCSJ equation in `s = omega_p t`.
///
/// `dphi/ds = u`, `du/ds = bias_ratio - sin(phi) - u / sqrt(beta_c)`.
///
/// Terms: PH-07-062
pub fn rcsj_step(
    phi: f64,
    u: f64,
    bias_ratio: f64,
    beta_c: f64,
    ds: f64,
) -> Result<(f64, f64), MagneticMediaError> {
    if !(phi.is_finite() && u.is_finite() && bias_ratio.is_finite()) {
        return Err(MagneticMediaError::InvalidInput("RCSJ state"));
    }
    let bc = positive(beta_c, "beta_c")?;
    let h = positive(ds, "step size")?;
    let damp = 1.0 / bc.sqrt();
    let f = |p: f64, v: f64| -> (f64, f64) { (v, bias_ratio - p.sin() - damp * v) };
    let (k1p, k1u) = f(phi, u);
    let (k2p, k2u) = f(phi + 0.5 * h * k1p, u + 0.5 * h * k1u);
    let (k3p, k3u) = f(phi + 0.5 * h * k2p, u + 0.5 * h * k2u);
    let (k4p, k4u) = f(phi + h * k3p, u + h * k3u);
    let next_phi = phi + h * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0;
    let next_u = u + h * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0;
    if next_phi.is_finite() && next_u.is_finite() {
        Ok((next_phi, next_u))
    } else {
        Err(MagneticMediaError::OutsideDomain("non-finite RCSJ state"))
    }
}
