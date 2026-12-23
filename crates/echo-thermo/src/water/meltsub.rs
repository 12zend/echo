//! 氷 Ih の融解圧と昇華圧：IAPWS R14-08(2011)。
//!
//! - 融解圧（式 (1)）：π = 1 + Σ a_i (1 - θ^{b_i})、273.16 K から 251.165 K。
//! - 昇華圧（式 (6)）：ln π = θ^{-1} Σ a_i θ^{b_i}、50 K から 273.16 K。
//!
//! π = p / p*、θ = T / T*。融解圧は T* = T_t = 273.16 K、p* = p_t = 611.657 Pa。
//! 検査値は R14-08 Table 3（260 K と 230 K）。
//!
//! Terms: PH-06-019, PH-06-018

use echo_core::units::{Pressure, Temperature};

use super::{TRIPLE_POINT_P_PA, TRIPLE_POINT_T_K, WaterError};

/// Melting-pressure coefficients `(a_i, b_i)` of Eq. (1), R14-08(2011) §3.1.
const MELT_A: [f64; 3] = [0.119_539_337e7, 0.808_183_159e5, 0.333_826_860e4];
const MELT_B: [f64; 3] = [0.3e1, 0.2575e2, 0.10375e3];
/// Sublimation-pressure coefficients `(a_i, b_i)` of Eq. (6), R14-08(2011) §4.
const SUBL_A: [f64; 3] = [-0.212_144_006e2, 0.273_203_819e2, -0.610_598_130e1];
const SUBL_B: [f64; 3] = [0.333_333_333e-2, 0.120_666_667e1, 0.170_333_333e1];

const MELT_T_MIN_K: f64 = 251.165;
const SUBL_T_MIN_K: f64 = 50.0;

/// Melting pressure of ice Ih at temperature `t`, Eq. (1).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 251.165 K to 273.16 K.
///
/// Terms: PH-06-019
pub fn melting_pressure(t: Temperature) -> Result<Pressure, WaterError> {
    let t_k = t.value();
    if !(MELT_T_MIN_K..=TRIPLE_POINT_T_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "ice Ih melting pressure",
            bound: "251.165 K <= T <= 273.16 K",
        });
    }
    let theta = t_k / TRIPLE_POINT_T_K;
    let sum: f64 = MELT_A
        .iter()
        .zip(MELT_B.iter())
        .map(|(a, b)| a * (1.0 - theta.powf(*b)))
        .sum();
    Ok(Pressure::new(TRIPLE_POINT_P_PA * (1.0 + sum)))
}

/// Sublimation pressure of ice Ih at temperature `t`, Eq. (6).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 50 K to 273.16 K.
///
/// Terms: PH-06-018
pub fn sublimation_pressure(t: Temperature) -> Result<Pressure, WaterError> {
    let t_k = t.value();
    if !(SUBL_T_MIN_K..=TRIPLE_POINT_T_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "ice Ih sublimation pressure",
            bound: "50 K <= T <= 273.16 K",
        });
    }
    let theta = t_k / TRIPLE_POINT_T_K;
    let sum: f64 = SUBL_A
        .iter()
        .zip(SUBL_B.iter())
        .map(|(a, b)| a * theta.powf(*b))
        .sum();
    Ok(Pressure::new(TRIPLE_POINT_P_PA * (sum / theta).exp()))
}
