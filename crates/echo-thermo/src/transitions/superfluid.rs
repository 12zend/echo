//! Helium-II two-fluid phenomenology and circulation quantization.
//!
//! `rho = rho_s + rho_n`, `rho_n / rho = (T / T_lambda)^p` (Gorter–Casimir
//! approximation, exponent p material-dependent; bibliographic details
//! unverified), `kappa = h / m` for He-4.
//!
//! Terms: PH-06-031

use echo_core::units::{Density, Mass, Pressure, Temperature};

use super::{TransitionsError, finite, non_negative, positive};

/// Two-fluid normal fraction `rho_n / rho = (T / T_lambda)^p` for `T < T_lambda`.
///
/// Terms: PH-06-031
pub fn normal_fraction(
    temperature: Temperature,
    lambda_temperature: Temperature,
    exponent: f64,
) -> Result<f64, TransitionsError> {
    let t = non_negative(temperature.value(), "temperature")?;
    let tl = positive(lambda_temperature.value(), "lambda temperature")?;
    let p = positive(exponent, "two-fluid exponent")?;
    if t >= tl {
        return Ok(1.0);
    }
    Ok((t / tl).powf(p))
}

/// Superfluid fraction `rho_s / rho = 1 - rho_n / rho`.
///
/// Terms: PH-06-031
pub fn superfluid_fraction(
    temperature: Temperature,
    lambda_temperature: Temperature,
    exponent: f64,
) -> Result<f64, TransitionsError> {
    Ok(1.0 - normal_fraction(temperature, lambda_temperature, exponent)?)
}

/// Circulation quantum `kappa = h / m` in m^2/s for a boson of mass `particle_mass`.
///
/// `planck` is the Planck constant in J s (supplied from the registry by callers).
///
/// Terms: PH-06-031
pub fn circulation_quantum(planck: f64, particle_mass: Mass) -> Result<f64, TransitionsError> {
    let h = positive(planck, "Planck constant")?;
    let m = positive(particle_mass.value(), "particle mass")?;
    Ok(h / m)
}

/// Superfluid tangential velocity of a quantized vortex `v_s = kappa / (2 pi r)`.
///
/// Terms: PH-06-031
pub fn quantized_vortex_speed(
    circulation: f64,
    radius: echo_core::units::Length,
) -> Result<f64, TransitionsError> {
    let kappa = positive(circulation, "circulation quantum")?;
    let r = positive(radius.value(), "radius")?;
    Ok(kappa / (2.0 * core::f64::consts::PI * r))
}

/// Fountain-effect thermomechanical pressure `Delta p = rho s Delta T`.
///
/// `entropy_per_mass` is in J/(kg K).
///
/// Terms: PH-06-031
pub fn fountain_pressure(
    density: Density,
    entropy_per_mass: f64,
    delta_temperature: Temperature,
) -> Result<Pressure, TransitionsError> {
    let rho = positive(density.value(), "density")?;
    let s = finite(entropy_per_mass, "specific entropy")?;
    let dt = finite(delta_temperature.value(), "temperature difference")?;
    Ok(Pressure::new(rho * s * dt))
}
