//! 冷たい壁への凝結の速さと、壁の表面温度を決める熱収支（PH-06-045 の T1 の範囲）。
//!
//! 壁の外側の表面は水の膜で覆われ、飽和していると仮定する（表面の蒸気圧は p_sat(T_s)）。
//! 表面の質量流束（表面へ向かう正）は、ステファン流れを含む物質伝達として
//!
//! ṁ'' = ρ h_m ln[(1 − Y_s)/(1 − Y_∞)]
//!
//! と書く（Y は水蒸気の質量分率）。ṁ'' > 0 は凝結、< 0 は蒸発を表す（符号の確認は試験で行う）。
//! 熱の収支（壁の外表面、定常、水側の内表面の温度は一定とみなす）は
//!
//! h_c (T_∞ − T_s) + ε σ (T_r⁴ − T_s⁴) + ṁ'' h_fg = (k_w / L_w)(T_s − T_in)
//!
//! と書き、T_s について二分法で解く（放射は線形化しない）。h_c は平板の自然対流
//! （[`super::convection`]）による。h_m も同じ相関式を Pr→Sc、Ra→Ra_m で用い、
//! 浮力は温度と湿度の両方による密度差（`|ρ_∞ − ρ_s|`）から Gr を作る。
//!
//! 含めないもの：水の内側の自然対流（水の温度を内表面の温度とみなす）、凝縮水の顕熱、
//! 水滴の大きさの分布（描画用の成長則は別段階）、乾いた表面（蒸気の吸着や核生成の遅れ）。
//!
//! Terms: PH-06-045, PH-06-044, PH-06-025

use echo_core::units::{Length, Temperature};

use super::air::{MoistAir, mass_fraction_from_vapour_pressure, moist_density};
use super::convection::churchill_chu_nusselt;
use super::transport::{air_dynamic_viscosity, air_thermal_conductivity, vapour_diffusivity};
use super::{
    AIR_HEAT_CAPACITY, HeatFlux, HeatTransferCoefficient, MassFlux, STANDARD_GRAVITY,
    STEFAN_BOLTZMANN,
};
use crate::water::{Conductivity, WaterError, phase, saturation};

/// A cold wall (for example a glass) with water on its inner side.
///
/// Terms: PH-06-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CondensingWall {
    /// Height of the vertical plate used for the natural-convection correlation.
    ///
    /// Terms: PH-06-045
    pub height: Length,
    /// Wall thickness.
    ///
    /// Terms: PH-06-045
    pub thickness: Length,
    /// Thermal conductivity of the wall material.
    ///
    /// Terms: PH-06-045
    pub conductivity: Conductivity,
    /// Hemispherical emissivity of the outer wall surface, 0 to 1.
    ///
    /// Terms: PH-06-045
    pub emissivity: f64,
    /// Temperature of the inner side of the wall (water), assumed fixed.
    ///
    /// Terms: PH-06-045
    pub inner_temperature: Temperature,
    /// Temperature of the surroundings that the wall exchanges radiation with.
    ///
    /// Terms: PH-06-045
    pub radiant_temperature: Temperature,
}

/// Solved steady state of the outer surface of the wall.
///
/// Terms: PH-06-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceBalance {
    /// Outer surface temperature T_s.
    ///
    /// Terms: PH-06-045
    pub surface_temperature: Temperature,
    /// Condensation rate toward the surface; negative values are evaporation.
    ///
    /// Terms: PH-06-045
    pub condensation_rate: MassFlux,
    /// Convective heat flow into the surface from the air.
    ///
    /// Terms: PH-06-045
    pub convective_flux: HeatFlux,
    /// Net radiative heat flow into the surface.
    ///
    /// Terms: PH-06-045
    pub radiative_flux: HeatFlux,
    /// Latent heat flow into the surface, `ṁ'' h_fg`.
    ///
    /// Terms: PH-06-045
    pub latent_flux: HeatFlux,
    /// Convective heat transfer coefficient used.
    ///
    /// Terms: PH-06-045
    pub convective_coefficient: HeatTransferCoefficient,
    /// Heat flow conducted through the wall to the inner side.
    ///
    /// Terms: PH-06-045
    pub conducted_flux: HeatFlux,
    /// Residual of the surface energy balance, `in − out`, at the solved temperature.
    ///
    /// Terms: PH-06-045
    pub residual: HeatFlux,
}

/// Fluxes at one trial surface temperature (all SI, kelvin and W/m^2 as f64).
#[derive(Debug, Clone, Copy)]
struct Terms {
    condensation: f64,
    h_conv: f64,
    sensible: f64,
    radiative: f64,
    latent: f64,
    conducted: f64,
}

impl Terms {
    fn residual(&self) -> f64 {
        self.sensible + self.radiative + self.latent - self.conducted
    }
}

fn terms(air: &MoistAir, wall: &CondensingWall, ts: f64) -> Result<Terms, WaterError> {
    let t_inf = air.temperature.value();
    let p = air.pressure.value();
    let t_film = 0.5 * (t_inf + ts);
    let film = Temperature::new(t_film);

    let mu = air_dynamic_viscosity(film)?.value();
    let k = air_thermal_conductivity(film)?.value();
    let d = vapour_diffusivity(film, air.pressure)?.value();

    let rho_inf = air.density()?.value();
    let e_inf = air.vapour_pressure()?.value();
    let e_s = saturation::saturation_pressure(Temperature::new(ts))?.value();
    if e_s.is_nan() || e_s >= p {
        return Err(WaterError::OutOfRange {
            quantity: "surface vapour pressure",
            bound: "p_sat(T_s) < p",
        });
    }
    let rho_s = moist_density(ts, p, e_s);
    let y_inf = mass_fraction_from_vapour_pressure(e_inf, p);
    let y_s = mass_fraction_from_vapour_pressure(e_s, p);

    // Dimensionless groups; the buoyancy uses both the temperature and the humidity.
    let nu = mu / rho_inf;
    let pr = mu * AIR_HEAT_CAPACITY / k;
    let sc = nu / d;
    let gr = STANDARD_GRAVITY * (rho_inf - rho_s).abs() / rho_inf * wall.height.value().powi(3)
        / (nu * nu);
    let nu_c = churchill_chu_nusselt(gr * pr, pr)?;
    let sh = churchill_chu_nusselt(gr * sc, sc)?;
    let h_c = nu_c * k / wall.height.value();
    let h_m = sh * d / wall.height.value();

    // Stefan flow: the vapour is drawn toward the surface by condensation.
    let condensation = rho_inf * h_m * ((1.0 - y_s) / (1.0 - y_inf)).ln();
    let h_fg = phase::vaporization_enthalpy(Temperature::new(ts))?.value();

    let t_r = wall.radiant_temperature.value();
    let emissivity = wall.emissivity;
    let sigma = STEFAN_BOLTZMANN;
    let radiative = emissivity * sigma * (t_r.powi(4) - ts.powi(4));

    let conducted =
        wall.conductivity.value() / wall.thickness.value() * (ts - wall.inner_temperature.value());

    Ok(Terms {
        condensation,
        h_conv: h_c,
        sensible: h_c * (t_inf - ts),
        radiative,
        latent: condensation * h_fg,
        conducted,
    })
}

/// Solves the steady surface temperature of the wall and the condensation rate.
///
/// The inner (water) temperature must be below the air temperature. The search bracket is
/// `[max(T_in − 20 K, 273.16 K), T_∞]`.
///
/// # Errors
///
/// Returns [`WaterError::NoBracket`] when the balance has no root between the inner and
/// outer temperatures, and the range errors of the property functions.
///
/// Terms: PH-06-045, PH-06-044
pub fn solve_surface_balance(
    air: &MoistAir,
    wall: &CondensingWall,
) -> Result<SurfaceBalance, WaterError> {
    let t_inf = air.temperature.value();
    let t_in = wall.inner_temperature.value();
    if t_in.is_nan() || t_in >= t_inf {
        return Err(WaterError::NoBracket {
            quantity: "surface temperature (inner temperature must be below the air)",
        });
    }
    // An evaporating (wet, warm) surface can sit below the inner temperature, so the lower
    // bound extends 20 K below it, clamped at the triple point (saturation line limit).
    let mut lo = (t_in - 20.0).max(crate::water::TRIPLE_POINT_T_K);
    let mut hi = t_inf;
    // The residual decreases with T_s: sensible and latent heat in fall, conduction rises.
    if terms(air, wall, lo)?.residual() < 0.0 || terms(air, wall, hi)?.residual() > 0.0 {
        return Err(WaterError::NoBracket {
            quantity: "surface temperature",
        });
    }
    for _ in 0..400 {
        let mid = 0.5 * (lo + hi);
        if terms(air, wall, mid)?.residual() > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-13 {
            break;
        }
    }
    let ts = 0.5 * (lo + hi);
    let tm = terms(air, wall, ts)?;
    Ok(SurfaceBalance {
        surface_temperature: Temperature::new(ts),
        condensation_rate: MassFlux::new(tm.condensation),
        convective_flux: HeatFlux::new(tm.sensible),
        radiative_flux: HeatFlux::new(tm.radiative),
        latent_flux: HeatFlux::new(tm.latent),
        convective_coefficient: HeatTransferCoefficient::new(tm.h_conv),
        conducted_flux: HeatFlux::new(tm.conducted),
        residual: HeatFlux::new(tm.residual()),
    })
}
