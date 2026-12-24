//! London superconductivity phenomenology: penetration depth, two-fluid
//! temperature dependence and thermodynamic critical field.
//!
//! `lambda_L = sqrt(m / (mu0 n_s q^2))`, `lambda(T) = lambda(0) / sqrt(1 - (T/T_c)^4)`,
//! `B_c(T) = B_c(0) (1 - (T/T_c)^2)` (London & London 1935; Gorter–Casimir
//! two-fluid model; bibliographic details unverified).
//!
//! Terms: PH-06-030

use echo_core::units::{ElectricCharge, Length, Mass, Temperature};

use super::{TransitionsError, finite, positive};

/// London penetration depth `lambda_L` from carrier mass, density and charge.
///
/// `number_density` is in m^-3 and `mu0` in N A^-2.
///
/// Terms: PH-06-030
pub fn london_penetration_depth(
    mass: Mass,
    number_density: f64,
    charge: ElectricCharge,
    mu0: f64,
) -> Result<Length, TransitionsError> {
    let m = positive(mass.value(), "carrier mass")?;
    let n = positive(number_density, "carrier number density")?;
    let q = positive(charge.value(), "carrier charge")?;
    let mu = positive(mu0, "vacuum permeability")?;
    Ok(Length::new((m / (mu * n * q * q)).sqrt()))
}

/// Two-fluid penetration depth `lambda(T) = lambda0 / sqrt(1 - (T/T_c)^4)`.
///
/// Terms: PH-06-030
pub fn two_fluid_penetration_depth(
    temperature: Temperature,
    critical_temperature: Temperature,
    zero_temperature_depth: Length,
) -> Result<Length, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let tc = positive(critical_temperature.value(), "critical temperature")?;
    let l0 = positive(
        zero_temperature_depth.value(),
        "zero-temperature penetration depth",
    )?;
    if t >= tc {
        return Err(TransitionsError::OutOfRange {
            quantity: "temperature",
            bound: "T < T_c",
        });
    }
    let r = t / tc;
    Ok(Length::new(l0 / (1.0 - r.powi(4)).sqrt()))
}

/// Thermodynamic critical field `B_c(T) = B_c(0) (1 - (T/T_c)^2)` in tesla.
///
/// Terms: PH-06-030
pub fn critical_field(
    temperature: Temperature,
    critical_temperature: Temperature,
    zero_temperature_field: f64,
) -> Result<f64, TransitionsError> {
    let t = positive(temperature.value(), "temperature")?;
    let tc = positive(critical_temperature.value(), "critical temperature")?;
    let b0 = finite(zero_temperature_field, "zero-temperature critical field")?;
    if t >= tc {
        return Ok(0.0);
    }
    let r = t / tc;
    Ok(b0 * (1.0 - r * r))
}

/// London magnetic field profile inside a superconductor half-space:
/// `B(x) = B_surface exp(-x / lambda)`, in tesla.
///
/// Terms: PH-06-030
pub fn london_field_profile(
    depth: Length,
    surface_field: f64,
    penetration_depth: Length,
) -> Result<f64, TransitionsError> {
    let x = depth.value();
    let b0 = finite(surface_field, "surface field")?;
    let lambda = positive(penetration_depth.value(), "penetration depth")?;
    if !(x.is_finite() && x >= 0.0) {
        return Err(TransitionsError::OutOfRange {
            quantity: "depth",
            bound: "finite and >= 0",
        });
    }
    Ok(b0 * (-x / lambda).exp())
}

/// Magnetic pressure `B^2 / (2 mu0)` in Pa used for levitation estimates.
///
/// Terms: PH-06-030
pub fn magnetic_pressure(field: f64, mu0: f64) -> Result<f64, TransitionsError> {
    let b = finite(field, "magnetic field")?;
    let mu = positive(mu0, "vacuum permeability")?;
    Ok(b * b / (2.0 * mu))
}
