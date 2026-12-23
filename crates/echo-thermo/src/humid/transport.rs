//! 空気と水蒸気の輸送係数。
//!
//! - 空気の粘度：Sutherland の式、μ = μ0 (T/T0)^{3/2} (T0 + S)/(T + S)、
//!   μ0 = 1.716e-5 Pa s（T0 = 273.15 K）、S = 110.4 K（CFD-Wiki の Sutherland's law の記載。
//!   Cambridge の熱流体ノートと一致）。使用範囲は 250 K から 400 K に限る（要確認の外挿）。
//! - 空気の熱伝導率：k = μ c_p / Pr。c_p = 1006.3 J/(kg K)、Pr = 0.707（約 300 K の値。
//!   温度依存は無視する。出典は `data/thermo/humid_air/README.md`）。
//! - 水蒸気の空気中の拡散係数：Marrero & Mason (1972) J. Phys. Chem. Ref. Data 1(1)
//!   の表 13 の式（4.3-2）。ln(p D) = ln A + s ln T、p は atm、D は cm^2/s、
//!   air-H2O の A = 1.87e-6（10^5 A = 0.187）、s = 2.072、範囲 282 K から 450 K。
//!   SI では D [m^2/s] = 1.87e-10 · T^{2.072} · (101 325 / p[Pa])。
//!
//! Terms: PH-06-045, PH-05-001

use echo_core::units::{Pressure, Temperature};

use super::{AIR_HEAT_CAPACITY, AIR_PRANDTL, Diffusivity};
use crate::water::{Conductivity, DynamicViscosity, WaterError};

/// Sutherland reference viscosity of air, Pa s, at `T0 = 273.15 K` (CFD-Wiki).
const SUTHERLAND_MU0: f64 = 1.716e-5;
/// Sutherland reference temperature, K.
const SUTHERLAND_T0: f64 = 273.15;
/// Sutherland constant of air, K.
const SUTHERLAND_S: f64 = 110.4;
/// Use range of the air viscosity formula, K.
const AIR_MU_RANGE: (f64, f64) = (250.0, 400.0);
/// Marrero-Mason coefficient for air-H2O in SI, m^2/s (with p in atm), 1.87e-6 cm^2/s.
const MM_A_SI_M2_PER_S: f64 = 1.87e-10;
/// Marrero-Mason exponent for air-H2O.
const MM_S: f64 = 2.072;
/// Marrero-Mason use range for air-H2O, K.
const MM_RANGE: (f64, f64) = (282.0, 450.0);
/// Standard atmosphere, Pa.
const ATM_PA: f64 = 101_325.0;

/// Dynamic viscosity of dry air by Sutherland's law.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 250 K to 400 K.
///
/// Terms: PH-05-001
pub fn air_dynamic_viscosity(t: Temperature) -> Result<DynamicViscosity, WaterError> {
    let t_k = t.value();
    if !(AIR_MU_RANGE.0..=AIR_MU_RANGE.1).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "air viscosity",
            bound: "250 K <= T <= 400 K",
        });
    }
    let mu = SUTHERLAND_MU0 * (t_k / SUTHERLAND_T0).powf(1.5) * (SUTHERLAND_T0 + SUTHERLAND_S)
        / (t_k + SUTHERLAND_S);
    Ok(DynamicViscosity::new(mu))
}

/// Thermal conductivity of dry air, `k = μ c_p / Pr`, with the constants of this module.
///
/// # Errors
///
/// Propagates [`air_dynamic_viscosity`].
///
/// Terms: PH-06-045
pub fn air_thermal_conductivity(t: Temperature) -> Result<Conductivity, WaterError> {
    let mu = air_dynamic_viscosity(t)?.value();
    Ok(Conductivity::new(mu * AIR_HEAT_CAPACITY / AIR_PRANDTL))
}

/// Binary diffusion coefficient of water vapour in air, Marrero & Mason (1972).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 282 K to 450 K or for `p <= 0`.
///
/// Terms: PH-06-045
pub fn vapour_diffusivity(t: Temperature, p: Pressure) -> Result<Diffusivity, WaterError> {
    let t_k = t.value();
    let p_pa = p.value();
    if !(MM_RANGE.0..=MM_RANGE.1).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "vapour diffusivity in air",
            bound: "282 K <= T <= 450 K",
        });
    }
    if p_pa.is_nan() || p_pa <= 0.0 {
        return Err(WaterError::OutOfRange {
            quantity: "vapour diffusivity in air",
            bound: "p > 0",
        });
    }
    let d = MM_A_SI_M2_PER_S * t_k.powf(MM_S) * (ATM_PA / p_pa);
    Ok(Diffusivity::new(d))
}
