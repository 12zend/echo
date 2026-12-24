//! Ohmic conduction, resistance and its temperature dependence, Joule heating
//! and the adiabatic temperature rise, and the Drude model of conduction.
//!
//! Formulas:
//!
//! - `R = ρL/A`, `ρ(T) = ρ₀[1 + α(T − T₀)]` (linear, valid near `T₀`).
//! - `P = I²R`, `q = J·E = σ|E|² = |J|²/σ` (W m⁻³).
//! - Adiabatic: `dT/dt = q/(ρ_m c_p)`.
//! - Drude: `σ = n e² τ/m_e`, `v_d = J/(ne)`, `v_F = ħ(3π²n)^{1/3}/m_e`, `ℓ = v_F τ`.
//! - Matthiessen: `1/τ = 1/τ_ph + 1/τ_imp`.
//!
//! Constants are from `crate::plasma::constants` (SI 2019 exact, CODATA 2022).
//! Material values are passed in by the caller (for example from `data/materials/`).
//!
//! Terms: PH-07-006, PH-07-007, PH-07-008, PH-07-035

use echo_core::units::{Area, Density, Length, Power, Temperature, Time, Velocity};

use super::{
    CircuitError, Conductivity, CurrentDensity, ElectricField, InverseTemperature, NumberDensity,
    PowerDensity, Resistance, Resistivity, SpecificHeat, TemperatureRate,
};
use crate::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, PLANCK};

fn positive(x: f64, what: &'static str) -> Result<f64, CircuitError> {
    if x > 0.0 && x.is_finite() {
        Ok(x)
    } else {
        Err(CircuitError::InvalidParameter(what))
    }
}

/// Resistivity at temperature `t` by the linear law `ρ₀[1 + α(T − T₀)]`.
///
/// Valid near `T₀` only; the caller must keep the temperature range within the
/// coefficient's validity (for copper, roughly ±100 K around 20 °C; check the source).
///
/// Terms: PH-07-007
pub fn resistivity_at(
    rho0: Resistivity<f64>,
    alpha: InverseTemperature<f64>,
    t0: Temperature<f64>,
    t: Temperature<f64>,
) -> Result<Resistivity<f64>, CircuitError> {
    let rho0 = positive(rho0.value(), "resistivity must be positive")?;
    let t_ref = positive(t0.value(), "reference temperature must be positive")?;
    let t = positive(t.value(), "temperature must be positive")?;
    let factor = 1.0 + alpha.value() * (t - t_ref);
    if factor <= 0.0 {
        return Err(CircuitError::OutOfRange(
            "linear resistivity law gives a non-positive value",
        ));
    }
    Ok(Resistivity::new(rho0 * factor))
}

/// Resistance of a uniform wire, `R = ρL/A`.
///
/// Terms: PH-07-007
pub fn wire_resistance(
    rho: Resistivity<f64>,
    length: Length<f64>,
    area: Area<f64>,
) -> Result<Resistance<f64>, CircuitError> {
    let rho = positive(rho.value(), "resistivity must be positive")?;
    let l = positive(length.value(), "length must be positive")?;
    let a = positive(area.value(), "area must be positive")?;
    Ok(Resistance::new(rho * l / a))
}

/// Joule heating `P = I²R` of a resistance carrying current `I`.
///
/// Terms: PH-07-035
#[must_use]
pub fn joule_power(
    current: echo_core::units::ElectricCurrent<f64>,
    r: Resistance<f64>,
) -> Power<f64> {
    let i = current.value();
    Power::new(i * i * r.value())
}

/// Volumetric Joule heating `q = σE²` (W m⁻³).
///
/// Terms: PH-07-035
#[must_use]
pub fn joule_density(sigma: Conductivity<f64>, e: ElectricField<f64>) -> PowerDensity<f64> {
    let e = e.value();
    PowerDensity::new(sigma.value() * e * e)
}

/// Adiabatic heating rate `dT/dt = q/(ρ_m c_p)` (K s⁻¹).
///
/// Terms: PH-07-035
pub fn adiabatic_heating_rate(
    q: PowerDensity<f64>,
    rho_m: Density<f64>,
    c_p: SpecificHeat<f64>,
) -> Result<TemperatureRate<f64>, CircuitError> {
    let rho_c = positive(rho_m.value(), "density must be positive")?
        * positive(c_p.value(), "specific heat must be positive")?;
    Ok(TemperatureRate::new(q.value() / rho_c))
}

/// Mean drift speed `v_d = J/(n e)` of a single-carrier conductor (m s⁻¹).
///
/// Terms: PH-07-006
pub fn drift_velocity(
    j: CurrentDensity<f64>,
    n: NumberDensity<f64>,
) -> Result<Velocity<f64>, CircuitError> {
    let n = positive(n.value(), "carrier density must be positive")?;
    Ok(Velocity::new(j.value() / (n * ELEMENTARY_CHARGE)))
}

/// Drude relaxation time `τ = m_e σ/(n e²)`.
///
/// Terms: PH-07-008
pub fn drude_relaxation_time(
    n: NumberDensity<f64>,
    sigma: Conductivity<f64>,
) -> Result<Time<f64>, CircuitError> {
    let n = positive(n.value(), "carrier density must be positive")?;
    let s = positive(sigma.value(), "conductivity must be positive")?;
    Ok(Time::new(
        ELECTRON_MASS * s / (n * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE),
    ))
}

/// Fermi speed of a free-electron gas, `v_F = ħ(3π²n)^{1/3}/m_e`.
///
/// Terms: PH-07-008
pub fn fermi_velocity(n: NumberDensity<f64>) -> Result<Velocity<f64>, CircuitError> {
    let n = positive(n.value(), "electron density must be positive")?;
    let hbar = PLANCK / (2.0 * core::f64::consts::PI);
    let kf = (3.0 * core::f64::consts::PI * core::f64::consts::PI * n).cbrt();
    Ok(Velocity::new(hbar * kf / ELECTRON_MASS))
}

/// Mean free path `ℓ = v_F τ`.
///
/// Terms: PH-07-008
#[must_use]
pub fn mean_free_path(v: Velocity<f64>, tau: Time<f64>) -> Length<f64> {
    Length::new(v.value() * tau.value())
}

/// Matthiessen's rule: `1/τ = 1/τ_a + 1/τ_b` for two independent scattering channels.
///
/// Terms: PH-07-008
pub fn matthiessen(tau_a: Time<f64>, tau_b: Time<f64>) -> Result<Time<f64>, CircuitError> {
    let a = positive(tau_a.value(), "relaxation time must be positive")?;
    let b = positive(tau_b.value(), "relaxation time must be positive")?;
    Ok(Time::new(a * b / (a + b)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_and_temperature_numbers() {
        // 10 m of 1 mm² copper at 20 °C: R = 0.168 Ω.
        let r = wire_resistance(
            Resistivity::new(1.68e-8),
            Length::new(10.0),
            Area::new(1e-6),
        )
        .unwrap();
        assert!((r.value() - 0.168).abs() < 1e-12);
        // At 100 °C with α = 3.93 × 10⁻³ K⁻¹: ρ = ρ₀(1 + 0.3144) = 2.208 × 10⁻⁸ Ω m, R = 0.221 Ω.
        let rho = resistivity_at(
            Resistivity::new(1.68e-8),
            InverseTemperature::new(3.93e-3),
            Temperature::new(293.15),
            Temperature::new(373.15),
        )
        .unwrap();
        assert!((rho.value() - 2.208e-8).abs() < 1e-11, "{}", rho.value());
    }
}
