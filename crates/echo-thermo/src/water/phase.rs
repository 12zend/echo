//! 水と氷の相平衡：融点、融解の潜熱、密度の最大温度（IAPWS の基本式から計算）。
//!
//! 融点は、液体の水と氷 Ih のギブズ自由エネルギーが等しい温度として解く。
//! 両者の基準状態は違うので、三重点で g を一致させる定数を先に求め、氷の g に足す。
//! 定数を足しても、氷の比定圧比熱と密度は変わらない。エンタルピーは同じ定数だけ変わる。
//!
//! 適用範囲：三重点圧力 611.657 Pa から p0 = 101 325 Pa までの融解（融点は
//! 273.15 K から 273.16 K の間）。密度の最大は 273.15 K から 290 K の間で探す。
//!
//! Terms: PH-06-009, PH-06-019, PH-06-054

use echo_core::units::{Pressure, Temperature};

use super::{
    NORMAL_PRESSURE_PA, SpecificEnergy, TRIPLE_POINT_P_PA, TRIPLE_POINT_T_K, WaterError, ice,
    liquid, meltsub, saturation, vapor,
};

const BISECTION_STEPS: usize = 200;

/// Specific Gibbs energy offset `g_liquid - g_ice` at the triple point, J/kg.
///
/// Adding this offset to the ice Gibbs energy aligns the two reference states at the triple
/// point. Its value is about -1e-6 J/kg; it changes the latent heat by the same amount.
///
/// # Errors
///
/// Returns an error only if the triple-point state is outside a validity range, which
/// does not happen for the fixed triple-point values.
///
/// Terms: PH-06-009
pub fn triple_point_gibbs_offset() -> Result<SpecificEnergy, WaterError> {
    let gl = liquid::gibbs_raw(TRIPLE_POINT_T_K, TRIPLE_POINT_P_PA)?;
    let gi = ice::gibbs_raw(TRIPLE_POINT_T_K, TRIPLE_POINT_P_PA)?;
    Ok(SpecificEnergy::new(gl - gi))
}

/// Residual `g_liquid - (g_ice + offset)` at `(t, p)`, J/kg. Zero on the melting curve.
fn melting_residual(t_k: f64, p_pa: f64, offset: f64) -> Result<f64, WaterError> {
    Ok(liquid::gibbs_raw(t_k, p_pa)? - ice::gibbs_raw(t_k, p_pa)? - offset)
}

fn bisect<F>(quantity: &'static str, lo: f64, hi: f64, f: F) -> Result<f64, WaterError>
where
    F: Fn(f64) -> Result<f64, WaterError>,
{
    let (mut a, mut b) = (lo, hi);
    let (mut fa, fb) = (f(a)?, f(b)?);
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if fa.signum() == fb.signum() {
        return Err(WaterError::NoBracket { quantity });
    }
    for _ in 0..BISECTION_STEPS {
        let m = 0.5 * (a + b);
        let fm = f(m)?;
        if fm == 0.0 || (b - a) < 1e-14 {
            return Ok(m);
        }
        if fm.signum() == fa.signum() {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
    }
    Ok(0.5 * (a + b))
}

fn check_melting_pressure(p: Pressure) -> Result<f64, WaterError> {
    let p_pa = p.value();
    if !(TRIPLE_POINT_P_PA..=NORMAL_PRESSURE_PA).contains(&p_pa) {
        return Err(WaterError::OutOfRange {
            quantity: "melting temperature",
            bound: "611.657 Pa <= p <= 101 325 Pa",
        });
    }
    Ok(p_pa)
}

/// Melting temperature of ice Ih at pressure `p`, from equal Gibbs energies of water and ice.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 611.657 Pa to 101 325 Pa.
///
/// Terms: PH-06-019
pub fn melting_temperature(p: Pressure) -> Result<Temperature, WaterError> {
    let p_pa = check_melting_pressure(p)?;
    let offset = triple_point_gibbs_offset()?.value();
    let t = bisect("melting temperature", 273.15, TRIPLE_POINT_T_K, |t| {
        melting_residual(t, p_pa, offset)
    })?;
    Ok(Temperature::new(t))
}

/// Specific melting enthalpy `h_liquid - h_ice` at the melting temperature of pressure `p`.
///
/// # Errors
///
/// Same range as [`melting_temperature`].
///
/// Terms: PH-06-009
pub fn latent_heat_of_fusion(p: Pressure) -> Result<SpecificEnergy, WaterError> {
    let p_pa = check_melting_pressure(p)?;
    let offset = triple_point_gibbs_offset()?.value();
    let t = melting_temperature(Pressure::new(p_pa))?.value();
    let h_liquid = liquid::properties(Temperature::new(t), Pressure::new(p_pa))?
        .enthalpy
        .value();
    let (h_ice, _) = ice::enthalpy_gibbs_raw(t, p_pa)?;
    // The aligned ice enthalpy is h_ice + offset (a constant offset in g shifts h by the same amount).
    Ok(SpecificEnergy::new(h_liquid - (h_ice + offset)))
}

/// Specific enthalpy of ice Ih on the liquid-water reference state: `h_ice + offset`.
///
/// Using this function for ice and [`liquid::properties`] for water gives a consistent
/// reference, so that `h_water - h_ice` is the latent heat at the same `(T, p)`. Adding a
/// constant to g adds the same constant to h and u and leaves c_p, s and rho unchanged.
///
/// # Errors
///
/// Returns the range errors of [`ice::properties`].
///
/// Terms: PH-06-009
pub fn aligned_ice_enthalpy(t: Temperature, p: Pressure) -> Result<SpecificEnergy, WaterError> {
    let offset = triple_point_gibbs_offset()?.value();
    let (h_ice, _) = ice::enthalpy_gibbs_raw(t.value(), p.value())?;
    Ok(SpecificEnergy::new(h_ice + offset))
}

/// Specific enthalpy of vaporisation `h_vapour - h_liquid` on the saturation line at `t`.
///
/// # Errors
///
/// Returns the range errors of [`saturation::saturation_pressure`], [`vapor::properties`]
/// and [`liquid::properties`].
///
/// Terms: PH-06-009
pub fn vaporization_enthalpy(t: Temperature) -> Result<SpecificEnergy, WaterError> {
    let p = saturation::saturation_pressure(t)?;
    let h_v = vapor::properties(t, p)?.enthalpy.value();
    let h_l = liquid::properties(t, p)?.enthalpy.value();
    Ok(SpecificEnergy::new(h_v - h_l))
}

/// Specific enthalpy of sublimation `h_vapour - h_ice` on the sublimation curve at `t`.
///
/// Only 273.15 K to 273.16 K is supported: the vapour part uses IF97 region 2, which starts
/// at 273.15 K; the metastable-vapour extension is not implemented.
///
/// # Errors
///
/// Returns the range errors of [`meltsub::sublimation_pressure`], [`vapor::properties`]
/// and [`aligned_ice_enthalpy`].
///
/// Terms: PH-06-009
pub fn sublimation_enthalpy(t: Temperature) -> Result<SpecificEnergy, WaterError> {
    let p = meltsub::sublimation_pressure(t)?;
    let h_v = vapor::properties(t, p)?.enthalpy.value();
    let h_i = aligned_ice_enthalpy(t, p)?.value();
    Ok(SpecificEnergy::new(h_v - h_i))
}

/// Temperature of maximum density of liquid water at pressure `p`.
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside the liquid region, and
/// [`WaterError::NoBracket`] when no sign change is found in 273.15 K to 290 K.
///
/// Terms: PH-06-054
pub fn density_maximum_temperature(p: Pressure) -> Result<Temperature, WaterError> {
    let p_pa = p.value();
    let t = bisect("temperature of maximum density", 273.15, 290.0, |t| {
        liquid::density_extremum_function(t, p_pa)
    })?;
    Ok(Temperature::new(t))
}
