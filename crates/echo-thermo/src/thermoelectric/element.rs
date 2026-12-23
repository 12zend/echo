//! 1 次元の熱電素子（PH-06-033・034・035）。
//!
//! 定物性（S、σ、κ 一定）の定常 1 次元素子を解析解で扱う。
//! 電流密度 `J = I/A` は一定。熱流は `q(x) = S T(x) J − κ dT/dx`。
//! エネルギー収支 `dq/dx = J E = J²/σ + S J dT/dx` から、温度は
//!
//! `d²T/dx² = −J²/(κ σ)`
//!
//! を満たす（ジュール熱により温度分布は上に凸）。
//!
//! - 両端温度固定：`T(x) = T_h + (T_c − T_h) x/L + (J²/(2 κ σ)) x (L − x)`。
//!   `x = 0` が高温端、`x = L` が低温端。`J = 0` で純粋な熱伝導の直線分布。
//! - 低温端が断熱（`q(0) = 0`）、高温端の温度 `T_h` 固定：冷却の「熱流 0」の
//!   極限。`T_c = (T_h + J² L²/(2 κ σ)) / (1 + S J L/κ)`。
//! - 冷却性能（標準的な集中定数表現）：
//!   `Q_c = S I T_c − ½ I² R − K (T_h − T_c)`、
//!   `Q_h = S I T_h + ½ I² R − K (T_h − T_c)`、`P = Q_h − Q_c`、
//!   `R = L/(σ A)`、`K = κ A/L`。
//! - 最大温度差 `ΔT_max = ½ Z T_c²`、`Z = S² σ/κ`。高温端温度を固定した
//!   最大温度差は `ΔT = ½ Z (T_h − ΔT)²` の小さい方の根。
//!
//! 適用範囲：`T > 0`、`σ > 0`、`κ > 0`。範囲外は `ThermoelectricError`。
//!
//! Terms: PH-06-033, PH-06-034, PH-06-035

use echo_core::units::{Area, ElectricCurrent, Length, Power, Temperature};

use super::transport::{Properties, figure_of_merit};
use super::{CurrentDensity, ElectricField, HeatFlux, ThermoelectricError, require_positive};

/// Rectangular element geometry.
///
/// Terms: PH-06-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElementGeometry {
    /// Length between the hot and cold ends, m.
    ///
    /// Terms: PH-06-033
    pub length: Length,
    /// Cross-sectional area, m².
    ///
    /// Terms: PH-06-033
    pub area: Area,
}

/// A one-dimensional thermoelectric element with constant properties.
///
/// Terms: PH-06-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermoelectricElement {
    /// Transport coefficients.
    ///
    /// Terms: PH-06-033
    pub properties: Properties,
    /// Element geometry.
    ///
    /// Terms: PH-06-033
    pub geometry: ElementGeometry,
}

/// Steady temperature and heat-flux samples along an element.
///
/// Terms: PH-06-033
#[derive(Debug, Clone, PartialEq)]
pub struct TemperatureProfile {
    /// Sample positions from `x = 0` to `x = L`, m.
    ///
    /// Terms: PH-06-033
    pub positions: Vec<Length>,
    /// Temperatures at the sample positions, K.
    ///
    /// Terms: PH-06-035
    pub temperatures: Vec<Temperature>,
    /// Heat flux `q(x) = S T J − κ dT/dx` in the +x direction, W/m².
    ///
    /// Terms: PH-06-035
    pub heat_flux: Vec<HeatFlux>,
    /// Constant current density `J = I/A`, A/m².
    ///
    /// Terms: PH-06-033
    pub current_density: CurrentDensity,
    /// Electric field `E = J/σ + S dT/dx` at each sample, V/m.
    ///
    /// Terms: PH-06-033
    pub electric_field: Vec<ElectricField>,
}

/// Cooler operating point for a fixed hot and cold temperature.
///
/// Terms: PH-06-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoolerPerformance {
    /// Heat absorbed at the cold end, W (positive cooling).
    ///
    /// Terms: PH-06-035
    pub cold_heat_rate: Power,
    /// Heat rejected at the hot end, W.
    ///
    /// Terms: PH-06-035
    pub hot_heat_rate: Power,
    /// Electrical power input, W.
    ///
    /// Terms: PH-06-035
    pub electrical_power: Power,
    /// Coefficient of performance `Q_c / P` (zero when `P <= 0`).
    ///
    /// Terms: PH-06-035
    pub cop: f64,
}

impl ThermoelectricElement {
    /// Validates geometry and properties.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for non-positive length,
    /// area or transport coefficients.
    ///
    /// Terms: PH-06-033
    pub fn validate(&self) -> Result<(), ThermoelectricError> {
        require_positive(self.geometry.length.value(), "element length")?;
        require_positive(self.geometry.area.value(), "element area")?;
        self.properties.validate()
    }

    /// Current density from the total current, A/m².
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for invalid geometry or
    /// non-finite current.
    ///
    /// Terms: PH-06-033
    pub fn current_density(
        &self,
        current: ElectricCurrent,
    ) -> Result<CurrentDensity, ThermoelectricError> {
        self.validate()?;
        if !current.value().is_finite() {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "current",
                bound: "finite",
            });
        }
        Ok(CurrentDensity::new(
            current.value() / self.geometry.area.value(),
        ))
    }

    /// Steady profile with fixed hot and cold end temperatures.
    ///
    /// `x = 0` is the hot end (`hot_temperature`), `x = L` is the cold end
    /// (`cold_temperature`). `samples` evenly spaced points include both ends.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for invalid geometry,
    /// non-positive temperatures, non-finite current or `samples < 2`.
    ///
    /// Terms: PH-06-033, PH-06-035
    pub fn fixed_temperature_profile(
        &self,
        current: ElectricCurrent,
        hot_temperature: Temperature,
        cold_temperature: Temperature,
        samples: usize,
    ) -> Result<TemperatureProfile, ThermoelectricError> {
        self.validate()?;
        require_positive(hot_temperature.value(), "hot-side temperature")?;
        require_positive(cold_temperature.value(), "cold-side temperature")?;
        if samples < 2 {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "profile sample count",
                bound: "samples >= 2",
            });
        }
        let j = self.current_density(current)?.value();
        let length = self.geometry.length.value();
        let sigma = self.properties.electrical_conductivity.value();
        let kappa = self.properties.thermal_conductivity.value();
        let seebeck = self.properties.seebeck.value();
        let curvature = j * j / (kappa * sigma); // = -T''
        let t_hot = hot_temperature.value();
        let t_cold = cold_temperature.value();

        let mut positions = Vec::with_capacity(samples);
        let mut temperatures = Vec::with_capacity(samples);
        let mut heat_flux = Vec::with_capacity(samples);
        let mut electric_field = Vec::with_capacity(samples);
        for i in 0..samples {
            let frac = i as f64 / (samples - 1) as f64;
            let x = length * frac;
            let t = t_hot + (t_cold - t_hot) * frac + 0.5 * curvature * x * (length - x);
            let dt_dx = (t_cold - t_hot) / length + 0.5 * curvature * (length - 2.0 * x);
            let e_field = j / sigma + seebeck * dt_dx;
            let q = seebeck * t * j - kappa * dt_dx;
            positions.push(Length::new(x));
            temperatures.push(Temperature::new(t));
            heat_flux.push(HeatFlux::new(q));
            electric_field.push(ElectricField::new(e_field));
        }
        Ok(TemperatureProfile {
            positions,
            temperatures,
            heat_flux,
            current_density: CurrentDensity::new(j),
            electric_field,
        })
    }

    /// Steady profile with an adiabatic cold end (`q(0) = 0`) and fixed hot end.
    ///
    /// `x = 0` is the cold end, `x = L` the hot end at `hot_temperature`.
    /// The cold temperature is
    /// `T_c = (T_h + J² L²/(2 κ σ)) / (1 + S J L/κ)`.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for invalid properties,
    /// non-positive hot temperature, non-finite current, `samples < 2`, or when
    /// `1 + S J L/κ <= 0` (outside the physical regime).
    ///
    /// Terms: PH-06-035
    pub fn adiabatic_cold_profile(
        &self,
        current: ElectricCurrent,
        hot_temperature: Temperature,
        samples: usize,
    ) -> Result<TemperatureProfile, ThermoelectricError> {
        self.validate()?;
        require_positive(hot_temperature.value(), "hot-side temperature")?;
        if samples < 2 {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "profile sample count",
                bound: "samples >= 2",
            });
        }
        let j = self.current_density(current)?.value();
        let length = self.geometry.length.value();
        let sigma = self.properties.electrical_conductivity.value();
        let kappa = self.properties.thermal_conductivity.value();
        let seebeck = self.properties.seebeck.value();
        let t_hot = hot_temperature.value();
        let denom = 1.0 + seebeck * j * length / kappa;
        if denom <= 0.0 || !denom.is_finite() {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "adiabatic cold-end denominator",
                bound: "1 + S J L / kappa > 0",
            });
        }
        let curvature = j * j / (kappa * sigma);
        let t_cold = (t_hot + 0.5 * curvature * length * length) / denom;
        if t_cold <= 0.0 || !t_cold.is_finite() {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "cold-end temperature",
                bound: "T_c > 0",
            });
        }
        let slope0 = seebeck * t_cold * j / kappa;

        let mut positions = Vec::with_capacity(samples);
        let mut temperatures = Vec::with_capacity(samples);
        let mut heat_flux = Vec::with_capacity(samples);
        let mut electric_field = Vec::with_capacity(samples);
        for i in 0..samples {
            let x = length * i as f64 / (samples - 1) as f64;
            let t = t_cold + slope0 * x - 0.5 * curvature * x * x;
            let dt_dx = slope0 - curvature * x;
            let e_field = j / sigma + seebeck * dt_dx;
            let q = seebeck * t * j - kappa * dt_dx;
            positions.push(Length::new(x));
            temperatures.push(Temperature::new(t));
            heat_flux.push(HeatFlux::new(q));
            electric_field.push(ElectricField::new(e_field));
        }
        Ok(TemperatureProfile {
            positions,
            temperatures,
            heat_flux,
            current_density: CurrentDensity::new(j),
            electric_field,
        })
    }

    /// Resistance `R = L/(σ A)`, ohm.
    ///
    /// # Errors
    ///
    /// Propagates [`ThermoelectricElement::validate`].
    ///
    /// Terms: PH-06-033
    pub fn electrical_resistance(&self) -> Result<f64, ThermoelectricError> {
        self.validate()?;
        Ok(self.geometry.length.value()
            / (self.properties.electrical_conductivity.value() * self.geometry.area.value()))
    }

    /// Thermal conductance `K = κ A/L`, W/K.
    ///
    /// # Errors
    ///
    /// Propagates [`ThermoelectricElement::validate`].
    ///
    /// Terms: PH-06-033
    pub fn thermal_conductance(&self) -> Result<f64, ThermoelectricError> {
        self.validate()?;
        Ok(
            self.properties.thermal_conductivity.value() * self.geometry.area.value()
                / self.geometry.length.value(),
        )
    }

    /// Lumped cooler performance at fixed end temperatures.
    ///
    /// `Q_c = S I T_c − ½ I² R − K (T_h − T_c)`,
    /// `Q_h = S I T_h + ½ I² R − K (T_h − T_c)`,
    /// `P = Q_h − Q_c = I² R + S I (T_h − T_c)`.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for invalid properties,
    /// non-positive temperatures or non-finite current.
    ///
    /// Terms: PH-06-035
    pub fn cooler_performance(
        &self,
        current: ElectricCurrent,
        hot_temperature: Temperature,
        cold_temperature: Temperature,
    ) -> Result<CoolerPerformance, ThermoelectricError> {
        self.validate()?;
        require_positive(hot_temperature.value(), "hot-side temperature")?;
        require_positive(cold_temperature.value(), "cold-side temperature")?;
        if !current.value().is_finite() {
            return Err(ThermoelectricError::OutOfRange {
                quantity: "current",
                bound: "finite",
            });
        }
        let current_a = current.value();
        let s = self.properties.seebeck.value();
        let r = self.electrical_resistance()?;
        let k = self.thermal_conductance()?;
        let t_h = hot_temperature.value();
        let t_c = cold_temperature.value();
        let delta_t = t_h - t_c;
        let q_c = s * current_a * t_c - 0.5 * current_a * current_a * r - k * delta_t;
        let q_h = s * current_a * t_h + 0.5 * current_a * current_a * r - k * delta_t;
        let p = q_h - q_c;
        let cop = if p > 0.0 { q_c / p } else { 0.0 };
        Ok(CoolerPerformance {
            cold_heat_rate: Power::new(q_c),
            hot_heat_rate: Power::new(q_h),
            electrical_power: Power::new(p),
            cop,
        })
    }

    /// Maximum temperature difference at a given cold-side temperature,
    /// `ΔT_max = ½ Z T_c²`, with `Z = S² σ/κ`.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for invalid properties or
    /// non-positive cold temperature.
    ///
    /// Terms: PH-06-035
    pub fn max_temperature_difference(
        &self,
        cold_temperature: Temperature,
    ) -> Result<Temperature, ThermoelectricError> {
        self.validate()?;
        require_positive(cold_temperature.value(), "cold-side temperature")?;
        let z = figure_of_merit(&self.properties)?;
        let dt = 0.5 * z * cold_temperature.value().powi(2);
        Ok(Temperature::new(dt))
    }

    /// Maximum temperature difference with the hot-side temperature fixed.
    ///
    /// Solves `ΔT = ½ Z (T_h − ΔT)²` for its smaller root.
    ///
    /// # Errors
    ///
    /// Returns [`ThermoelectricError::OutOfRange`] for invalid properties or
    /// non-positive hot temperature.
    ///
    /// Terms: PH-06-035
    pub fn max_temperature_difference_fixed_hot(
        &self,
        hot_temperature: Temperature,
    ) -> Result<Temperature, ThermoelectricError> {
        self.validate()?;
        require_positive(hot_temperature.value(), "hot-side temperature")?;
        let z = figure_of_merit(&self.properties)?;
        let t_h = hot_temperature.value();
        if z == 0.0 {
            return Ok(Temperature::new(0.0));
        }
        // Cancellation-free form of ((1 + z T_h) - sqrt(1 + 2 z T_h)) / z.
        let root = (1.0 + 2.0 * z * t_h).sqrt();
        let dt = z * t_h * t_h / (1.0 + z * t_h + root);
        Ok(Temperature::new(dt))
    }

    /// Current that maximizes the temperature difference for a fixed hot end.
    ///
    /// `I_opt = S T_c σ A / L` with `T_c` from
    /// [`ThermoelectricElement::max_temperature_difference_fixed_hot`].
    ///
    /// # Errors
    ///
    /// Propagates [`ThermoelectricElement::max_temperature_difference_fixed_hot`]
    /// and [`ThermoelectricElement::validate`].
    ///
    /// Terms: PH-06-035
    pub fn optimal_current(
        &self,
        hot_temperature: Temperature,
    ) -> Result<ElectricCurrent, ThermoelectricError> {
        self.validate()?;
        let delta_t = self.max_temperature_difference_fixed_hot(hot_temperature)?;
        let t_c = hot_temperature.value() - delta_t.value();
        let s = self.properties.seebeck.value();
        let sigma = self.properties.electrical_conductivity.value();
        let area = self.geometry.area.value();
        let length = self.geometry.length.value();
        Ok(ElectricCurrent::new(s * t_c * sigma * area / length))
    }
}
