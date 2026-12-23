//! 気泡の核生成と単一気泡の成長（PH-06-024）。
//!
//! - 臨界気泡：Laplace 圧 `Δp = 2σ/r` と自由エネルギー障壁
//!   `ΔG* = 16πσ³/(3Δp²)`（Volmer & Weber 1926。カードは書誌要確認）。
//! - マイキッチ・ローゼナウ・グリフィス（1970）の単一気泡成長：
//!   無次元の半径 `R⁺ = R A/B²`、時間 `t⁺ = t A²/B²` に対して
//!   `R⁺ = (2/3)[(t⁺+1)^{3/2} − (t⁺)^{3/2} − 1]`。
//!   慣性支配の極限 `R ~ A t`（`t⁺ << 1`）と、熱拡散支配の極限
//!   `R ~ B sqrt(t)`（`t⁺ >> 1`）を滑らかにつなぐ。
//!   `A = sqrt(b ΔT h_fg ρ_v/(T_sat ρ_l))`、`B = sqrt(12/π) Ja sqrt(α_l)`、
//!   `Ja = ρ_l c_p,l ΔT/(ρ_v h_fg)`。
//!   `b = 2/3` は無限媒体、`b = π/7` は面上の気泡（文献値、unverified）。
//!
//! 適用範囲：`ΔT > 0`、`t >= 0`。式の外では [`BoilingError`] を返す。
//!
//! Terms: PH-06-024, PH-06-039

use echo_core::units::{Energy, Length, Pressure, Temperature, Time};

use super::{BoilingError, correlations::BoilingFluid};
use crate::water::{SurfaceTension, saturation};

/// Critical vapour bubble from classical nucleation.
///
/// Terms: PH-06-024
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalBubble {
    /// Critical radius `r* = 2σ/Δp`, m.
    ///
    /// Terms: PH-06-024
    pub radius: Length,
    /// Free-energy barrier `ΔG* = 16πσ³/(3Δp²)`, J.
    ///
    /// Terms: PH-06-024
    pub barrier: Energy,
}

/// Critical bubble radius and nucleation barrier for pressure difference `delta_p`.
///
/// `Δp` is the vapour pressure excess over the ambient liquid pressure (Pa).
/// Formula from classical nucleation theory (Volmer & Weber 1926, unverified
/// bibliographic details).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] when `surface_tension <= 0` or
/// `delta_p <= 0`.
///
/// Terms: PH-06-024
pub fn critical_bubble(
    surface_tension: SurfaceTension,
    delta_pressure: Pressure,
) -> Result<CriticalBubble, BoilingError> {
    let sigma = surface_tension.value();
    let dp = delta_pressure.value();
    if sigma.is_nan() || sigma <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "surface tension",
            bound: "sigma > 0",
        });
    }
    if dp.is_nan() || dp <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "bubble pressure difference",
            bound: "delta_p > 0",
        });
    }
    let radius = 2.0 * sigma / dp;
    let barrier = 16.0 * core::f64::consts::PI * sigma.powi(3) / (3.0 * dp * dp);
    Ok(CriticalBubble {
        radius: Length::new(radius),
        barrier: Energy::new(barrier),
    })
}

/// Vapour pressure excess `p_sat(T) − p_ambient`, Pa.
///
/// Uses the IF97 saturation line of water. A non-positive result means the
/// liquid is not superheated relative to the ambient pressure.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] outside the saturation-line range or
/// when `p_sat(T) <= p_ambient`.
///
/// Terms: PH-06-024
pub fn superheat_pressure_difference(
    temperature: Temperature,
    ambient_pressure: Pressure,
) -> Result<Pressure, BoilingError> {
    let p_sat = saturation::saturation_pressure(temperature)?.value();
    let ambient = ambient_pressure.value();
    if ambient.is_nan() || ambient < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "ambient pressure",
            bound: "p >= 0",
        });
    }
    if p_sat <= ambient {
        return Err(BoilingError::OutOfRange {
            quantity: "bubble pressure difference",
            bound: "p_sat(T) > p_ambient",
        });
    }
    Ok(Pressure::new(p_sat - ambient))
}

/// Critical bubble radius from a water superheated state `(T, p_ambient)`.
///
/// # Errors
///
/// Propagates [`superheat_pressure_difference`] and [`critical_bubble`].
///
/// Terms: PH-06-024
pub fn critical_bubble_in_water(
    surface_tension: SurfaceTension,
    temperature: Temperature,
    ambient_pressure: Pressure,
) -> Result<CriticalBubble, BoilingError> {
    let dp = superheat_pressure_difference(temperature, ambient_pressure)?;
    critical_bubble(surface_tension, dp)
}

/// Parameters of the Mikic–Rohsenow–Griffith bubble-growth model.
///
/// Terms: PH-06-024
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BubbleGrowthModel {
    /// Saturated liquid density, kg/m³.
    ///
    /// Terms: PH-06-024
    pub liquid_density: echo_core::units::Density,
    /// Saturated vapour density, kg/m³.
    ///
    /// Terms: PH-06-024
    pub vapor_density: echo_core::units::Density,
    /// Liquid specific heat, J/(kg K).
    ///
    /// Terms: PH-06-024
    pub liquid_specific_heat: crate::water::SpecificHeat,
    /// Liquid thermal conductivity, W/(m K).
    ///
    /// Terms: PH-06-024
    pub liquid_thermal_conductivity: crate::water::Conductivity,
    /// Latent heat, J/kg.
    ///
    /// Terms: PH-06-024
    pub latent_heat: crate::water::SpecificEnergy,
    /// Saturation temperature, K.
    ///
    /// Terms: PH-06-024
    pub saturation_temperature: Temperature,
    /// Shape factor `b`: 2/3 in an infinite liquid, π/7 on a surface (unverified).
    ///
    /// Terms: PH-06-024
    pub shape_factor: f64,
}

/// Growth coefficients `(A, B)` of the MGR model in SI units.
///
/// `A` is m/s (inertia), `B` is m/s^{1/2} (thermal). Returned as plain `f64`
/// because the dimensional structure is fractional in time; the callers expose
/// typed radii and times.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for non-positive properties, a
/// non-positive shape factor, or `delta_t <= 0`.
///
/// Terms: PH-06-024
pub fn mikic_coefficients(
    model: &BubbleGrowthModel,
    delta_t: Temperature,
) -> Result<(f64, f64), BoilingError> {
    let dt = delta_t.value();
    if dt.is_nan() || dt <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "wall superheat",
            bound: "delta_t > 0",
        });
    }
    let rho_l = model.liquid_density.value();
    let rho_v = model.vapor_density.value();
    let cp = model.liquid_specific_heat.value();
    let k = model.liquid_thermal_conductivity.value();
    let h_fg = model.latent_heat.value();
    let t_sat = model.saturation_temperature.value();
    let b = model.shape_factor;
    if !rho_l.is_finite()
        || rho_l <= 0.0
        || !rho_v.is_finite()
        || rho_v <= 0.0
        || !cp.is_finite()
        || cp <= 0.0
        || !k.is_finite()
        || k <= 0.0
        || !h_fg.is_finite()
        || h_fg <= 0.0
        || !t_sat.is_finite()
        || t_sat <= 0.0
        || !b.is_finite()
        || b <= 0.0
    {
        return Err(BoilingError::OutOfRange {
            quantity: "bubble growth properties",
            bound: "all properties and shape factor > 0",
        });
    }
    let alpha = k / (rho_l * cp);
    let ja = rho_l * cp * dt / (rho_v * h_fg);
    let a = (b * dt * h_fg * rho_v / (t_sat * rho_l)).sqrt();
    let b_coef = (12.0 / core::f64::consts::PI).sqrt() * ja * alpha.sqrt();
    Ok((a, b_coef))
}

/// Dimensionless MGR radius `R⁺` as a function of `t⁺ >= 0`.
///
/// `R⁺ = (2/3)[(t⁺+1)^{3/2} − (t⁺)^{3/2} − 1]`.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for a negative or non-finite `t⁺`.
///
/// Terms: PH-06-024
pub fn mikic_dimensionless_radius(t_plus: f64) -> Result<f64, BoilingError> {
    if t_plus.is_nan() || t_plus < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "dimensionless time",
            bound: "t_plus >= 0",
        });
    }
    // For small t_plus use the cancellation-free expansion of the two powers.
    if t_plus < 1.0e-3 {
        // (1+t)^{3/2} - t^{3/2} - 1; evaluate directly is accurate enough near 1e-3,
        // and for very small t use a series to avoid cancellation.
        if t_plus < 1.0e-6 {
            return Ok(t_plus - 0.5 * t_plus * t_plus);
        }
    }
    let f = (2.0 / 3.0) * ((t_plus + 1.0).powf(1.5) - t_plus.powf(1.5) - 1.0);
    Ok(f)
}

/// Single-bubble radius at time `time` from the MGR model, m.
///
/// # Errors
///
/// Propagates [`mikic_coefficients`]; returns [`BoilingError::OutOfRange`] for
/// negative or non-finite `time`.
///
/// Terms: PH-06-024
pub fn mikic_radius(
    model: &BubbleGrowthModel,
    delta_t: Temperature,
    time: Time,
) -> Result<Length, BoilingError> {
    let t = time.value();
    if t.is_nan() || t < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "growth time",
            bound: "time >= 0",
        });
    }
    let (a, b) = mikic_coefficients(model, delta_t)?;
    let scale_time = a * a / (b * b);
    let t_plus = t * scale_time;
    let f = mikic_dimensionless_radius(t_plus)?;
    let radius = (b * b / a) * f;
    Ok(Length::new(radius))
}

/// Inertia-controlled asymptote `R = A t`, m.
///
/// # Errors
///
/// Propagates [`mikic_coefficients`]; returns [`BoilingError::OutOfRange`] for
/// negative `time`.
///
/// Terms: PH-06-024
pub fn inertia_asymptote_radius(
    model: &BubbleGrowthModel,
    delta_t: Temperature,
    time: Time,
) -> Result<Length, BoilingError> {
    let t = time.value();
    if t.is_nan() || t < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "growth time",
            bound: "time >= 0",
        });
    }
    let (a, _) = mikic_coefficients(model, delta_t)?;
    Ok(Length::new(a * t))
}

/// Thermal-diffusion-controlled asymptote `R = B sqrt(t)`, m.
///
/// # Errors
///
/// Propagates [`mikic_coefficients`]; returns [`BoilingError::OutOfRange`] for
/// negative `time`.
///
/// Terms: PH-06-024
pub fn thermal_asymptote_radius(
    model: &BubbleGrowthModel,
    delta_t: Temperature,
    time: Time,
) -> Result<Length, BoilingError> {
    let t = time.value();
    if t.is_nan() || t < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "growth time",
            bound: "time >= 0",
        });
    }
    let (_, b) = mikic_coefficients(model, delta_t)?;
    Ok(Length::new(b * t.sqrt()))
}

/// Convenience wrapper: critical bubble for the saturation state of `fluid`.
///
/// Terms: PH-06-024
pub fn critical_bubble_from_fluid(
    fluid: &BoilingFluid,
    pressure_difference: Pressure,
) -> Result<CriticalBubble, BoilingError> {
    critical_bubble(fluid.surface_tension, pressure_difference)
}
