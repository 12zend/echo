//! 液体の水の熱力学量（IAPWS-IF97 領域 1、R7-97(2012) §5）。
//!
//! 基本式は比ギブズ自由エネルギー γ(π, τ) で、π = p / p*、τ = T* / T、
//! p* = 16.53 MPa、T* = 1386 K、R = 0.461 526 kJ/(kg K)。
//! 係数は `coefficients::IF97_REGION1`（Table 2）。検査値は `tests/water_liquid.rs`。
//!
//! 適用範囲：273.15 K ≤ T ≤ 623.15 K、0 < p ≤ 100 MPa。飽和圧の下限は
//! まだ検査していない（飽和線は後続の領域 4 で扱う）。
//!
//! Terms: PH-06-008, PH-06-054

use echo_core::units::{Density, Pressure, Temperature};

use super::coefficients::IF97_REGION1;
use super::{SpecificEnergy, SpecificHeat, WaterError};

/// Specific gas constant of IF97, J/(kg K) (R7-97(2012) Eq. (1): 0.461 526 kJ/(kg K)).
///
/// Terms: PH-06-008
const R_WATER: f64 = 461.526;
/// Reduced pressure unit p*, Pa (R7-97(2012) §5.1).
const P_STAR: f64 = 16.53e6;
/// Reduced temperature unit T*, K (R7-97(2012) §5.1).
const T_STAR: f64 = 1386.0;
/// Lower temperature bound of the region, K.
const T_MIN_K: f64 = 273.15;
/// Upper temperature bound of the region, K.
const T_MAX_K: f64 = 623.15;
/// Upper pressure bound of the region, Pa.
const P_MAX_PA: f64 = 100.0e6;

/// Thermodynamic properties of liquid water at one state.
///
/// Terms: PH-06-008, PH-06-054
#[derive(Debug, Clone, Copy)]
pub struct LiquidProperties {
    /// Mass density.
    ///
    /// Terms: PH-06-054
    pub density: Density,
    /// Isobaric heat capacity c_p = (dh/dT)_p.
    ///
    /// Terms: PH-06-008
    pub isobaric_heat_capacity: SpecificHeat,
    /// Specific enthalpy h.
    ///
    /// Terms: PH-06-008
    pub enthalpy: SpecificEnergy,
    /// Specific internal energy u = h - p v.
    ///
    /// Terms: PH-06-008
    pub internal_energy: SpecificEnergy,
    /// Specific entropy s.
    ///
    /// Terms: PH-06-008
    pub entropy: SpecificHeat,
    /// Specific Gibbs free energy g = h - T s.
    ///
    /// Terms: PH-06-008
    pub gibbs_energy: SpecificEnergy,
}

/// The dimensionless Gibbs energy `gamma` and the derivatives the region-1 relations need:
/// `pi` is `gamma_pi`, `tau` is `gamma_tau`, `tau_tau` is `gamma_tautau`, `pi_tau` is `gamma_pitau`.
struct GammaDerivatives {
    gamma: f64,
    pi: f64,
    tau: f64,
    tau_tau: f64,
    pi_tau: f64,
}

fn checked_state(t_k: f64, p_pa: f64, quantity: &'static str) -> Result<(), WaterError> {
    if !(T_MIN_K..=T_MAX_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity,
            bound: "273.15 K <= T <= 623.15 K",
        });
    }
    if !(p_pa > 0.0 && p_pa <= P_MAX_PA) {
        return Err(WaterError::OutOfRange {
            quantity,
            bound: "0 < p <= 100 MPa",
        });
    }
    Ok(())
}

/// Integer power that returns 1 for exponent 0 and tolerates a negative exponent on a
/// non-zero base (the coefficient multiplying such a term is then exactly zero).
fn powi(x: f64, n: i32) -> f64 {
    if n == 0 { 1.0 } else { x.powi(n) }
}

fn gamma_derivatives(pi: f64, tau: f64) -> GammaDerivatives {
    let a = 7.1 - pi;
    let b = tau - 1.222;
    let mut out = GammaDerivatives {
        gamma: 0.0,
        pi: 0.0,
        tau: 0.0,
        tau_tau: 0.0,
        pi_tau: 0.0,
    };
    for &(i, j, n) in IF97_REGION1.iter() {
        let (fi, fj) = (f64::from(i), f64::from(j));
        out.gamma += n * powi(a, i) * powi(b, j);
        out.pi += -n * fi * powi(a, i - 1) * powi(b, j);
        out.tau += n * fj * powi(a, i) * powi(b, j - 1);
        out.tau_tau += n * fj * (fj - 1.0) * powi(a, i) * powi(b, j - 2);
        out.pi_tau += -n * fi * fj * powi(a, i - 1) * powi(b, j - 1);
    }
    out
}

/// Evaluates the properties of liquid water at `(t, p)` from IF97 region 1.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 273.15 K to 623.15 K and 0 < p <= 100 MPa.
///
/// Terms: PH-06-008, PH-06-054
pub fn properties(t: Temperature, p: Pressure) -> Result<LiquidProperties, WaterError> {
    let t_k = t.value();
    let p_pa = p.value();
    checked_state(t_k, p_pa, "liquid water properties")?;

    let pi = p_pa / P_STAR;
    let tau = T_STAR / t_k;
    let d = gamma_derivatives(pi, tau);
    let rt = R_WATER * t_k;

    // v = (R T / p) pi gamma_pi, from the Gibbs energy derivative with respect to p.
    let specific_volume = rt * d.pi / P_STAR;
    let density = 1.0 / specific_volume;
    let enthalpy = rt * tau * d.tau;
    let internal_energy = rt * (tau * d.tau - pi * d.pi);
    let entropy = R_WATER * (tau * d.tau - d.gamma);
    let cp = -R_WATER * tau * tau * d.tau_tau;
    let gibbs = rt * d.gamma;

    Ok(LiquidProperties {
        density: Density::new(density),
        isobaric_heat_capacity: SpecificHeat::new(cp),
        enthalpy: SpecificEnergy::new(enthalpy),
        internal_energy: SpecificEnergy::new(internal_energy),
        entropy: SpecificHeat::new(entropy),
        gibbs_energy: SpecificEnergy::new(gibbs),
    })
}

/// Returns `g(T, p)` of liquid water, J/kg. Used by the melting-point solver.
///
/// # Errors
///
/// Same range as [`properties`].
///
/// Terms: PH-06-019
pub(crate) fn gibbs_raw(t_k: f64, p_pa: f64) -> Result<f64, WaterError> {
    checked_state(t_k, p_pa, "liquid water Gibbs energy")?;
    let d = gamma_derivatives(p_pa / P_STAR, T_STAR / t_k);
    Ok(R_WATER * t_k * d.gamma)
}

/// Returns `(gamma_pi - tau * gamma_pi_tau)` at `(t, p)`. Its zero is the temperature of
/// maximum density at fixed pressure, since (dv/dT)_p is proportional to it.
///
/// Terms: PH-06-054
pub(crate) fn density_extremum_function(t_k: f64, p_pa: f64) -> Result<f64, WaterError> {
    checked_state(t_k, p_pa, "liquid water density derivative")?;
    let tau = T_STAR / t_k;
    let d = gamma_derivatives(p_pa / P_STAR, tau);
    Ok(d.pi - tau * d.pi_tau)
}
