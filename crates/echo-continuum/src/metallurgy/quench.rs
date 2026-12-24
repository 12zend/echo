//! Quenching: lumped-capacitance cooling of a part in a quench bath.
//!
//! Terms: PH-04-036

use echo_core::units::{Length, Temperature, Time};

use super::{MetallurgyError, Result, positive};

/// Thermal time constant `τ = ρ c_p V / (h A) = (ρ c_p L) / h` (s).
///
/// `volumetric_heat_capacity` is ρ c_p in J m^-3 K^-1, `heat_transfer` is h in
/// W m^-2 K^-1 and `volume_to_area` is V/A in m.
///
/// Terms: PH-04-036
pub fn thermal_time_constant(
    volumetric_heat_capacity: f64,
    heat_transfer: f64,
    volume_to_area: Length,
) -> Result<Time> {
    let l = volume_to_area.value();
    if !(positive(volumetric_heat_capacity) && positive(heat_transfer) && positive(l)) {
        return Err(MetallurgyError::InvalidInput(
            "time constant needs ρ c_p > 0, h > 0 and V/A > 0",
        ));
    }
    Ok(Time::new(volumetric_heat_capacity * l / heat_transfer))
}

/// Cooling rate `dT/dt = −(T − T∞)/τ` (K s^-1).
///
/// Terms: PH-04-036
pub fn lumped_cooling_rate(
    temperature: Temperature,
    ambient: Temperature,
    tau: Time,
) -> Result<f64> {
    if !positive(tau.value()) {
        return Err(MetallurgyError::InvalidInput(
            "cooling time constant must be positive",
        ));
    }
    Ok(-(temperature.value() - ambient.value()) / tau.value())
}

/// Analytic lumped cooling `T(t) = T∞ + (T_0 − T∞) exp(−t/τ)` (K).
///
/// Terms: PH-04-036
pub fn lumped_cooling(
    initial: Temperature,
    ambient: Temperature,
    tau: Time,
    time: Time,
) -> Result<Temperature> {
    if !positive(tau.value()) || time.value() < 0.0 {
        return Err(MetallurgyError::OutOfRange("cooling needs τ > 0 and t ≥ 0"));
    }
    let dt = initial.value() - ambient.value();
    Ok(Temperature::new(
        ambient.value() + dt * (-time.value() / tau.value()).exp(),
    ))
}
