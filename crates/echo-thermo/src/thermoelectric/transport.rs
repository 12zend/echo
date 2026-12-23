//! 熱電輸送の線形構成式と Kelvin 関係（PH-06-033・034・035）。
//!
//! 電流と熱流の連成（Onsager 型、PH-06-033 の T1）：
//! `J = σ (E − S ∇T)`、`q = Π J − κ ∇T`、`Π = S T`（Kelvin 関係）。
//! Thomson 係数は `τ = T dS/dT = dΠ/dT − S`。
//!
//! Seebeck 効果（PH-06-034）：開回路（`J = 0`）では `E = S ∇T`、起電力は
//! 温度差の積分 `ΔV = ΔS ΔT`（S 一定）または `∫(S_A − S_B) dT`。
//!
//! Terms: PH-06-033, PH-06-034, PH-06-035

use echo_core::units::Temperature;

use super::{
    ElectricField, HeatFlux, SeebeckCoefficient, SeebeckDerivative, TemperatureGradient,
    ThermoelectricError, Voltage, require_positive,
};

/// Constant thermoelectric transport coefficients of a material.
///
/// Terms: PH-06-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Properties {
    /// Seebeck coefficient `S`, V/K.
    ///
    /// Terms: PH-06-034
    pub seebeck: SeebeckCoefficient,
    /// Electrical conductivity `σ`, S/m.
    ///
    /// Terms: PH-06-033
    pub electrical_conductivity: super::ElectricalConductivity,
    /// Thermal conductivity `κ`, W/(m K).
    ///
    /// Terms: PH-06-033
    pub thermal_conductivity: super::ThermalConductivity,
}

impl Properties {
    /// Validates that the transport coefficients are usable.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for non-finite Seebeck
    /// coefficient or non-positive conductivities.
    ///
    /// Terms: PH-06-033
    pub fn validate(&self) -> Result<(), ThermoelectricError> {
        if !self.seebeck.value().is_finite() {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "Seebeck coefficient",
                bound: "finite",
            });
        }
        require_positive(
            self.electrical_conductivity.value(),
            "electrical conductivity",
        )?;
        require_positive(self.thermal_conductivity.value(), "thermal conductivity")?;
        Ok(())
    }
}

/// Coupled current density and heat flux at a point.
///
/// Terms: PH-06-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnsagerFluxes {
    /// Current density `J = σ(E − S ∇T)`, A/m².
    ///
    /// Terms: PH-06-033
    pub current_density: super::CurrentDensity,
    /// Heat flux `q = Π J − κ ∇T`, W/m².
    ///
    /// Terms: PH-06-035
    pub heat_flux: HeatFlux,
    /// Peltier coefficient `Π = S T`, V.
    ///
    /// Terms: PH-06-035
    pub peltier: Voltage,
}

/// Peltier coefficient from the Kelvin relation `Π = S T`.
///
/// # Errors
///
/// Returns [`ThermoelectricError::OutOfRange`] for a non-positive temperature
/// or non-finite Seebeck coefficient.
///
/// Terms: PH-06-035
pub fn peltier_coefficient(
    seebeck: SeebeckCoefficient,
    temperature: Temperature,
) -> Result<Voltage, ThermoelectricError> {
    require_positive(temperature.value(), "absolute temperature")?;
    if !seebeck.value().is_finite() {
        return Err(ThermoelectricError::OutOfRange {
            quantity: "Seebeck coefficient",
            bound: "finite",
        });
    }
    Ok(Voltage::new(seebeck.value() * temperature.value()))
}

/// Thomson coefficient `τ = T dS/dT`.
///
/// The second Kelvin relation gives `τ = dΠ/dT − S = T dS/dT`.
///
/// # Errors
///
/// Returns [`ThermoelectricError::OutOfRange`] for non-positive temperature
/// or non-finite coefficients.
///
/// Terms: PH-06-035
pub fn thomson_coefficient(
    temperature: Temperature,
    seebeck_derivative: SeebeckDerivative,
) -> Result<SeebeckCoefficient, ThermoelectricError> {
    require_positive(temperature.value(), "absolute temperature")?;
    if !seebeck_derivative.value().is_finite() {
        return Err(ThermoelectricError::OutOfRange {
            quantity: "Seebeck temperature derivative",
            bound: "finite",
        });
    }
    Ok(SeebeckCoefficient::new(
        temperature.value() * seebeck_derivative.value(),
    ))
}

/// Coupled current and heat flux from `(E, ∇T)` with constant `S`.
///
/// # Errors
///
/// Returns [`ThermoelectricError::OutOfRange`] for invalid properties,
/// non-positive temperature or non-finite fields.
///
/// Terms: PH-06-033, PH-06-035
pub fn transport_fluxes(
    properties: &Properties,
    temperature: Temperature,
    temperature_gradient: TemperatureGradient,
    electric_field: ElectricField,
) -> Result<OnsagerFluxes, ThermoelectricError> {
    properties.validate()?;
    require_positive(temperature.value(), "absolute temperature")?;
    if !temperature_gradient.value().is_finite() || !electric_field.value().is_finite() {
        return Err(ThermoelectricError::OutOfRange {
            quantity: "field",
            bound: "finite",
        });
    }
    let sigma = properties.electrical_conductivity.value();
    let seebeck = properties.seebeck.value();
    let kappa = properties.thermal_conductivity.value();
    let grad = temperature_gradient.value();
    let field = electric_field.value();
    let j = sigma * (field - seebeck * grad);
    let peltier = seebeck * temperature.value();
    let q = peltier * j - kappa * grad;
    Ok(OnsagerFluxes {
        current_density: super::CurrentDensity::new(j),
        heat_flux: HeatFlux::new(q),
        peltier: Voltage::new(peltier),
    })
}

/// Seebeck voltage of a single material with constant `S`, `ΔV = S ΔT`.
///
/// `delta_t` is the temperature difference `T_hot − T_cold` in kelvin.
///
/// # Errors
///
/// Returns [`ThermoelectricError::OutOfRange`] for non-finite inputs.
///
/// Terms: PH-06-034
pub fn seebeck_voltage(
    seebeck: SeebeckCoefficient,
    delta_t: Temperature,
) -> Result<Voltage, ThermoelectricError> {
    if !seebeck.value().is_finite() || !delta_t.value().is_finite() {
        return Err(ThermoelectricError::OutOfRange {
            quantity: "Seebeck input",
            bound: "finite",
        });
    }
    Ok(Voltage::new(seebeck.value() * delta_t.value()))
}

/// Open-circuit emf of a thermocouple with constant coefficients,
/// `ΔV = (S_A − S_B) ΔT`.
///
/// # Errors
///
/// Returns [`ThermoelectricError::OutOfRange`] for non-finite inputs.
///
/// Terms: PH-06-034
pub fn thermocouple_voltage(
    seebeck_a: SeebeckCoefficient,
    seebeck_b: SeebeckCoefficient,
    delta_t: Temperature,
) -> Result<Voltage, ThermoelectricError> {
    if !seebeck_a.value().is_finite()
        || !seebeck_b.value().is_finite()
        || !delta_t.value().is_finite()
    {
        return Err(ThermoelectricError::OutOfRange {
            quantity: "thermocouple input",
            bound: "finite",
        });
    }
    Ok(Voltage::new(
        (seebeck_a.value() - seebeck_b.value()) * delta_t.value(),
    ))
}

/// Open-circuit emf `∫_{T_cold}^{T_hot} (S_A(T) − S_B(T)) dT` by composite Simpson.
///
/// `intervals` must be a positive even number. The integration avoids
/// committing to a particular temperature-dependence model; callers supply it.
///
/// # Errors
///
/// Returns [`ThermoelectricError::OutOfRange`] for non-positive temperatures,
/// non-finite function values or an invalid interval count.
///
/// Terms: PH-06-034
pub fn thermocouple_emf_integral(
    seebeck_a: impl Fn(f64) -> f64,
    seebeck_b: impl Fn(f64) -> f64,
    cold_temperature: Temperature,
    hot_temperature: Temperature,
    intervals: usize,
) -> Result<Voltage, ThermoelectricError> {
    require_positive(cold_temperature.value(), "cold temperature")?;
    require_positive(hot_temperature.value(), "hot temperature")?;
    if intervals < 2 || intervals % 2 != 0 {
        return Err(ThermoelectricError::OutOfRange {
            quantity: "Simpson interval count",
            bound: "even and >= 2",
        });
    }
    let a = cold_temperature.value();
    let b = hot_temperature.value();
    let n = intervals;
    let h = (b - a) / n as f64;
    let f = |t: f64| -> Result<f64, ThermoelectricError> {
        let v = seebeck_a(t) - seebeck_b(t);
        if !v.is_finite() {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "Seebeck function value",
                bound: "finite",
            });
        }
        Ok(v)
    };
    let mut sum = f(a)? + f(b)?;
    for i in 1..n {
        let x = a + i as f64 * h;
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * f(x)?;
    }
    Ok(Voltage::new(sum * h / 3.0))
}

/// Figure of merit `Z = S² σ / κ`, 1/K.
///
/// # Errors
///
/// Propagates [`Properties::validate`].
///
/// Terms: PH-06-033
pub fn figure_of_merit(properties: &Properties) -> Result<f64, ThermoelectricError> {
    properties.validate()?;
    let s = properties.seebeck.value();
    Ok(
        s * s * properties.electrical_conductivity.value()
            / properties.thermal_conductivity.value(),
    )
}
