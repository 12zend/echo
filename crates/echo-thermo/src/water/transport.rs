//! 水の輸送係数と表面張力。
//!
//! - 表面張力：IAPWS R1-76(2014)。三重点から臨界点まで。
//! - 粘度：IAPWS R12-08(2008)、式 (10)-(12)。臨界増大項 μ2 は実装していない。
//!   μ2 は臨界点付近（645.91 K < T < 650.77 K かつ 245.8 < ρ < 405.3 kg/m³）でだけ
//!   大きく、その外では文書によれば不確かさ以下。この箱の中はエラーを返す。
//! - 熱伝導率：IAPWS R15-11(2011)、式 (15)-(17)。臨界増大項 λ2 は実装していない。
//!   λ2 の寄与は文書の検査値（620 K、20 MPa）で 2 % を超えるため、
//!   [`thermal_conductivity_at_density`] の範囲は 273.16 K から 373.15 K に限る。
//!   この範囲で λ2 が無視できることは、文書の 298.15 K の点（χ < 0 で λ2 = 0）でしか確かめていない。
//!
//! 粘度・熱伝導率の密度は、液体の水では IF97 領域 1 の密度を使う（R12-08 §3、R15-11 §3 の推奨）。
//!
//! Terms: PH-06-054, PH-06-002, PH-05-001

use echo_core::units::{Density, Pressure, Temperature};

use super::coefficients::{
    COND_L0, COND_L1, SURF_B, SURF_B_COEF, SURF_MU, SURF_TC, VISC_H0, VISC_H1,
};
use super::{Conductivity, DynamicViscosity, SurfaceTension, TRIPLE_POINT_T_K, WaterError, liquid};

/// Round-off allowance on the closed lower bound 273.16 K when a caller computes T = t + 273.15.
const BOUND_EPS: f64 = 1e-9;
/// Reference temperature of R12-08 and R15-11, K.
const T_REF_K: f64 = 647.096;
/// Reference density of R12-08 and R15-11, kg/m³.
const RHO_REF: f64 = 322.0;
/// Reference viscosity of R12-08, Pa s.
const MU_REF: f64 = 1.0e-6;
/// Reference thermal conductivity of R15-11, W/(m K).
const LAMBDA_REF: f64 = 1.0e-3;

/// Upper temperature bound of R12-08 (viscosity) and R15-11 dilute-gas term, K.
const T_MAX_TRANSPORT_K: f64 = 1173.15;
/// Upper density bound used by this module, kg/m³.
const RHO_MAX: f64 = 1200.0;
/// Temperature range of the conductivity function (see the module note), K.
const T_MAX_CONDUCTIVITY_K: f64 = 373.15;

/// Critical-enhancement box of R12-08 §2.7, Eq. (13): the enhancement is not implemented here.
const CRITICAL_T_LO_K: f64 = 645.91;
const CRITICAL_T_HI_K: f64 = 650.77;
const CRITICAL_RHO_LO: f64 = 245.8;
const CRITICAL_RHO_HI: f64 = 405.3;

/// Surface tension of water, R1-76(2014): `sigma = B tau^mu (1 - b tau)`, `tau = 1 - T/Tc`.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 273.16 K to 647.096 K.
///
/// Terms: PH-06-054
pub fn surface_tension(t: Temperature) -> Result<SurfaceTension, WaterError> {
    let t_k = t.value();
    if !(TRIPLE_POINT_T_K - BOUND_EPS..=SURF_TC).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "surface tension",
            bound: "273.16 K <= T <= 647.096 K",
        });
    }
    let tau = 1.0 - t_k / SURF_TC;
    let sigma = SURF_B * tau.powf(SURF_MU) * (1.0 - SURF_B_COEF * tau);
    Ok(SurfaceTension::new(sigma))
}

fn check_density_domain(
    quantity: &'static str,
    t_k: f64,
    rho: f64,
    t_max: f64,
) -> Result<(), WaterError> {
    if !(TRIPLE_POINT_T_K - BOUND_EPS..=t_max).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity,
            bound: "temperature range of the correlation",
        });
    }
    if !(0.0..=RHO_MAX).contains(&rho) {
        return Err(WaterError::OutOfRange {
            quantity,
            bound: "0 <= rho <= 1200 kg/m^3",
        });
    }
    Ok(())
}

fn powi(x: f64, n: i32) -> f64 {
    if n == 0 { 1.0 } else { x.powi(n) }
}

/// Dynamic viscosity of water at `(T, rho)`, R12-08(2008) Eq. (10) with `mu_2 = 1`.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] for 273.16 K <= T <= 1173.15 K and 0 <= rho <= 1200
/// kg/m³, and inside the critical-enhancement box (not implemented).
///
/// Terms: PH-05-001
pub fn dynamic_viscosity_at_density(
    t: Temperature,
    rho: Density,
) -> Result<DynamicViscosity, WaterError> {
    let t_k = t.value();
    let rho_kg = rho.value();
    check_density_domain("dynamic viscosity", t_k, rho_kg, T_MAX_TRANSPORT_K)?;
    if (CRITICAL_T_LO_K < t_k && t_k < CRITICAL_T_HI_K)
        && (CRITICAL_RHO_LO < rho_kg && rho_kg < CRITICAL_RHO_HI)
    {
        return Err(WaterError::OutOfRange {
            quantity: "dynamic viscosity",
            bound: "outside the critical-enhancement box (mu_2 not implemented)",
        });
    }
    let tb = t_k / T_REF_K;
    let rb = rho_kg / RHO_REF;

    let mut denom = 0.0;
    for (i, &h) in VISC_H0.iter().enumerate() {
        denom += h / tb.powi(i as i32);
    }
    let mu0 = 100.0 * tb.sqrt() / denom;

    let mut sum = 0.0;
    for &(i, j, h) in VISC_H1.iter() {
        sum += h * powi(1.0 / tb - 1.0, i as i32) * powi(rb - 1.0, j as i32);
    }
    let mu1 = (rb * sum).exp();

    Ok(DynamicViscosity::new(MU_REF * mu0 * mu1))
}

/// Dynamic viscosity of liquid water at `(T, p)`, using the IF97 density.
///
/// # Errors
///
/// Returns the range errors of [`liquid::properties`] and [`dynamic_viscosity_at_density`].
///
/// Terms: PH-05-001
pub fn dynamic_viscosity(t: Temperature, p: Pressure) -> Result<DynamicViscosity, WaterError> {
    let rho = liquid::properties(t, p)?.density;
    dynamic_viscosity_at_density(t, rho)
}

/// Dilute-gas thermal conductivity, R15-11(2011) Eq. (16), `lambda_0(T)`.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 273.16 K to 1173.15 K.
///
/// Terms: PH-06-002
pub fn dilute_gas_conductivity(t: Temperature) -> Result<Conductivity, WaterError> {
    let t_k = t.value();
    if !(TRIPLE_POINT_T_K - BOUND_EPS..=T_MAX_TRANSPORT_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "dilute-gas thermal conductivity",
            bound: "273.16 K <= T <= 1173.15 K",
        });
    }
    let tb = t_k / T_REF_K;
    let mut denom = 0.0;
    for (k, &l) in COND_L0.iter().enumerate() {
        denom += l / tb.powi(k as i32);
    }
    let lambda0 = tb.sqrt() / denom;
    Ok(Conductivity::new(LAMBDA_REF * lambda0))
}

/// Thermal conductivity of water at `(T, rho)`, R15-11(2011) Eq. (15) with `lambda_2 = 0`.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] for 273.16 K <= T <= 373.15 K and 0 <= rho <= 1200
/// kg/m³ (see the module note on `lambda_2`).
///
/// Terms: PH-06-002
pub fn thermal_conductivity_at_density(
    t: Temperature,
    rho: Density,
) -> Result<Conductivity, WaterError> {
    let t_k = t.value();
    let rho_kg = rho.value();
    check_density_domain("thermal conductivity", t_k, rho_kg, T_MAX_CONDUCTIVITY_K)?;
    let lambda0 = dilute_gas_conductivity(t)?.value();
    let tb = t_k / T_REF_K;
    let rb = rho_kg / RHO_REF;
    let mut sum = 0.0;
    for (i, row) in COND_L1.iter().enumerate() {
        for (j, &l) in row.iter().enumerate() {
            sum += l * powi(1.0 / tb - 1.0, i as i32) * powi(rb - 1.0, j as i32);
        }
    }
    let lambda1 = (rb * sum).exp();
    Ok(Conductivity::new(lambda0 * lambda1))
}

/// Thermal conductivity of liquid water at `(T, p)`, using the IF97 density.
///
/// # Errors
///
/// Returns the range errors of [`liquid::properties`] and
/// [`thermal_conductivity_at_density`].
///
/// Terms: PH-06-002
pub fn thermal_conductivity(t: Temperature, p: Pressure) -> Result<Conductivity, WaterError> {
    let rho = liquid::properties(t, p)?.density;
    thermal_conductivity_at_density(t, rho)
}
