//! Hard-sphere mean free path and Knudsen number (PH-06-037).
//!
//! The hard-sphere mean free path is
//!
//! ```text
//! lambda = k_B T / (sqrt(2) pi d^2 p) = 1 / (sqrt(2) n pi d^2)
//! ```
//!
//! (Clausius 1858; Maxwell 1860; kinetic-theory form in Chapman & Cowling,
//! *The Mathematical Theory of Non-uniform Gases*). The collision time is
//! `tau_c = lambda / <v>` with the mean speed `<v>` from PH-06-036.
//!
//! Terms: PH-06-037

use core::f64::consts::{PI, SQRT_2};
use echo_core::units::{Area, Frequency, Length, Mass, Pressure, Temperature, Time, Velocity};

use super::distribution::mean_speed;
use super::{AVOGADRO, AmountDensity, BOLTZMANN, KineticError, NumberDensity, positive};

/// Hard-sphere collision cross section `pi d^2`.
///
/// Terms: PH-06-037
pub fn hard_sphere_cross_section(diameter: Length) -> Result<Area, KineticError> {
    let d = positive(diameter.value(), "molecular diameter")?;
    Ok(Area::new(PI * d * d))
}

/// Ideal-gas number density `n = p / (k_B T)`.
///
/// Terms: PH-06-036, PH-06-037
pub fn ideal_gas_number_density(
    temperature: Temperature,
    pressure: Pressure,
) -> Result<NumberDensity, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let p = positive(pressure.value(), "pressure")?;
    Ok(NumberDensity::new(p / (BOLTZMANN * t)))
}

/// Converts a molar density to a number density, `n = c N_A`.
///
/// Terms: PH-06-037
pub fn number_density_from_amount_density(
    amount_density: AmountDensity,
) -> Result<NumberDensity, KineticError> {
    let c = positive(amount_density.value(), "amount density")?;
    Ok(NumberDensity::new(c * AVOGADRO))
}

/// Mean free path from pressure, temperature and hard-sphere diameter.
///
/// `lambda = k_B T / (sqrt(2) pi d^2 p)`.
///
/// Terms: PH-06-037
pub fn mean_free_path(
    temperature: Temperature,
    pressure: Pressure,
    diameter: Length,
) -> Result<Length, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let p = positive(pressure.value(), "pressure")?;
    let d = positive(diameter.value(), "molecular diameter")?;
    Ok(Length::new(BOLTZMANN * t / (SQRT_2 * PI * d * d * p)))
}

/// Mean free path from number density and hard-sphere diameter.
///
/// `lambda = 1 / (sqrt(2) n pi d^2)`.
///
/// Terms: PH-06-037
pub fn mean_free_path_from_number_density(
    number_density: NumberDensity,
    diameter: Length,
) -> Result<Length, KineticError> {
    let n = positive(number_density.value(), "number density")?;
    let d = positive(diameter.value(), "molecular diameter")?;
    Ok(Length::new(1.0 / (SQRT_2 * n * PI * d * d)))
}

/// Mean collision time `tau_c = lambda / <v>`.
///
/// The mean speed is `sqrt(8 k_B T / (pi m))` (PH-06-036).
///
/// Terms: PH-06-037
pub fn collision_time(
    mean_free_path: Length,
    temperature: Temperature,
    mass: Mass,
) -> Result<Time, KineticError> {
    let lambda = positive(mean_free_path.value(), "mean free path")?;
    let v_bar = mean_speed(temperature, mass)?.value();
    Ok(Time::new(lambda / v_bar))
}

/// Mean collision frequency `nu = 1 / tau_c = <v> / lambda`.
///
/// Terms: PH-06-037
pub fn collision_frequency(
    mean_free_path: Length,
    temperature: Temperature,
    mass: Mass,
) -> Result<Frequency, KineticError> {
    let tau = collision_time(mean_free_path, temperature, mass)?;
    Ok(Frequency::new(1.0 / tau.value()))
}

/// Knudsen number `Kn = lambda / L` (dimensionless).
///
/// Terms: PH-06-037
pub fn knudsen_number(
    mean_free_path: Length,
    characteristic_length: Length,
) -> Result<f64, KineticError> {
    let lambda = positive(mean_free_path.value(), "mean free path")?;
    let len = positive(characteristic_length.value(), "characteristic length")?;
    Ok(lambda / len)
}

/// Mean speed in a gas of temperature `temperature` and molecular mass `mass`.
///
/// Convenience re-export of PH-06-036 for collision-time callers.
///
/// Terms: PH-06-036, PH-06-037
pub fn thermal_speed(temperature: Temperature, mass: Mass) -> Result<Velocity, KineticError> {
    mean_speed(temperature, mass)
}
