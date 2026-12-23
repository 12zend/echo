//! 湿り空気の状態：水蒸気の分圧、質量分率、露点、密度。
//!
//! 水蒸気の分圧は相対湿度と飽和蒸気圧（液体の水に対する、IF97 領域 4）の積とする。
//! 露点は飽和蒸気圧の逆写像（[`crate::water::saturation::saturation_temperature`]）で求める。
//! 空気と水蒸気は理想気体の混合として扱う（圧縮性の補正は入れない）。
//!
//! 湿球温度は含めない（ASHRAE Handbook—Fundamentals 2017 Ch. 1 の式は本文で未確認）。
//! 飽和蒸気圧の増強係数（空気の存在による増加、約 0.4 %）は含めない（限界）。
//!
//! Terms: PH-06-045, PH-06-044

use echo_core::units::{Density, Pressure, Temperature};

use super::{GAS_CONSTANT, MOLAR_MASS_DRY_AIR, MOLAR_MASS_WATER};
use crate::water::{WaterError, saturation};

/// A state of moist air: total pressure, temperature and relative humidity.
///
/// Terms: PH-06-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoistAir {
    /// Air temperature.
    ///
    /// Terms: PH-06-045
    pub temperature: Temperature,
    /// Total (moist-air) pressure.
    ///
    /// Terms: PH-06-045
    pub pressure: Pressure,
    /// Relative humidity, 0 to 1, with respect to liquid water.
    ///
    /// Terms: PH-06-044
    pub relative_humidity: f64,
}

impl MoistAir {
    /// Creates a moist-air state after checking its bounds.
    ///
    /// # Errors
    ///
    /// Returns [`WaterError::OutOfRange`] when the pressure is not positive or the relative
    /// humidity is outside 0 to 1.
    ///
    /// Terms: PH-06-045
    pub fn new(
        temperature: Temperature,
        pressure: Pressure,
        relative_humidity: f64,
    ) -> Result<Self, WaterError> {
        if pressure.value().is_nan() || pressure.value() <= 0.0 {
            return Err(WaterError::OutOfRange {
                quantity: "moist air pressure",
                bound: "p > 0",
            });
        }
        if !(0.0..=1.0).contains(&relative_humidity) {
            return Err(WaterError::OutOfRange {
                quantity: "relative humidity",
                bound: "0 <= RH <= 1",
            });
        }
        Ok(Self {
            temperature,
            pressure,
            relative_humidity,
        })
    }

    /// Partial pressure of water vapour, `RH * p_sat(T)`.
    ///
    /// # Errors
    ///
    /// Returns the range error of [`saturation::saturation_pressure`], or
    /// [`WaterError::OutOfRange`] when the vapour would exceed the total pressure.
    ///
    /// Terms: PH-06-044
    pub fn vapour_pressure(&self) -> Result<Pressure, WaterError> {
        let e = self.relative_humidity * saturation::saturation_pressure(self.temperature)?.value();
        if e >= self.pressure.value() {
            return Err(WaterError::OutOfRange {
                quantity: "vapour pressure",
                bound: "e < p",
            });
        }
        Ok(Pressure::new(e))
    }

    /// Dew point: the temperature at which the vapour pressure equals `p_sat`.
    ///
    /// # Errors
    ///
    /// Returns an error when the vapour pressure is zero or below the triple point
    /// (the inverse of the liquid saturation line does not cover it).
    ///
    /// Terms: PH-06-044
    pub fn dew_point(&self) -> Result<Temperature, WaterError> {
        saturation::saturation_temperature(self.vapour_pressure()?)
    }

    /// Mass fraction of water vapour, `Y = e M_w / (e M_w + (p - e) M_a)`.
    ///
    /// # Errors
    ///
    /// Propagates [`MoistAir::vapour_pressure`].
    ///
    /// Terms: PH-06-045
    pub fn vapour_mass_fraction(&self) -> Result<f64, WaterError> {
        let e = self.vapour_pressure()?.value();
        Ok(mass_fraction_from_vapour_pressure(e, self.pressure.value()))
    }

    /// Mass density of the moist air (ideal mixture).
    ///
    /// # Errors
    ///
    /// Propagates [`MoistAir::vapour_pressure`].
    ///
    /// Terms: PH-06-045
    pub fn density(&self) -> Result<Density, WaterError> {
        let e = self.vapour_pressure()?.value();
        Ok(Density::new(moist_density(
            self.temperature.value(),
            self.pressure.value(),
            e,
        )))
    }
}

/// Vapour mass fraction for a vapour partial pressure `e` in total pressure `p`.
///
/// Terms: PH-06-045
pub fn mass_fraction_from_vapour_pressure(e: f64, p: f64) -> f64 {
    let vapour = e * MOLAR_MASS_WATER;
    vapour / (vapour + (p - e) * MOLAR_MASS_DRY_AIR)
}

/// Density of moist air (kg/m^3) at absolute temperature `t_k`, total pressure `p` (Pa), and
/// vapour partial pressure `e` (Pa), as an ideal mixture of dry air and water vapour.
///
/// Terms: PH-06-045
pub fn moist_density(t_k: f64, p: f64, e: f64) -> f64 {
    let r_air = GAS_CONSTANT / MOLAR_MASS_DRY_AIR;
    let r_vap = GAS_CONSTANT / MOLAR_MASS_WATER;
    (p - e) / (r_air * t_k) + e / (r_vap * t_k)
}

/// Density of dry air (kg/m^3) from the ideal-gas law, `p M_a / (R T)`.
///
/// Terms: PH-06-045
pub fn dry_air_density(temperature: Temperature, pressure: Pressure) -> Density {
    Density::new(pressure.value() * MOLAR_MASS_DRY_AIR / (GAS_CONSTANT * temperature.value()))
}
