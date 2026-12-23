//! 沸騰の経験相関式（PH-06-020・043）。
//!
//! 係数と式の確認状況：
//! - ローゼナウ（1952）の核沸騰：
//!   `q'' = μ_l h_fg [g(ρ_l - ρ_v)/σ]^{1/2} [c_p,l ΔT / (C_sf h_fg Pr_l^n)]^3`。
//!   カード PH-06-043 が書誌を要確認としている。このモジュールでは `C_sf` と `n` を
//!   呼び出し側が渡す（unverified）。
//! - ズーバーの限界熱流束：
//!   `q''_CHF = C_chf h_fg [σ g (ρ_l - ρ_v)]^{1/4} sqrt(ρ_v)`。
//!   カードは `C ρ_v h_fg [σ g (ρ_l - ρ_v)/ρ_v^2]^{1/4}` と同値な形。`C_chf` は
//!   版により異なるため引数（unverified）。
//! - ズーバーの最小熱流束（膜沸騰の下限）：
//!   `q''_min = C_min ρ_v h_fg [σ g (ρ_l - ρ_v)/(ρ_l + ρ_v)^2]^{1/4}`。
//!   係数は要確認（unverified）。
//! - ブロムリー（1950）の膜沸騰：
//!   `h = C_b [k_v^3 ρ_v (ρ_l - ρ_v) g (h_fg + f c_p,v ΔT)/(μ_v L ΔT)]^{1/4}`。
//!   平板・円柱の形状係数と `f = 0.4` は要確認（unverified）。放射は
//!   `q''_rad = ε σ_SB (T_w^4 - T_sat^4)` に `radiation_factor` を掛けて足す。
//! - 自然対流（沸騰前）：`Nu = C_nat Ra^n`、`Ra = g β ΔT L^3/(ν α)`。
//!   水平加熱面の上式の係数は要確認（unverified）。
//!
//! 適用範囲の外（負の過熱度、非正の密度・潜熱・長さ、`P/H > 1` など）は
//! [`BoilingError`] を返す。
//!
//! Terms: PH-06-020, PH-06-043

use echo_core::units::{Acceleration, Density, Length, Temperature};

use super::{BoilingError, HeatFlux};
use crate::water::{
    Conductivity, DynamicViscosity, SpecificEnergy, SpecificHeat, SurfaceTension, saturation,
};

/// Working fluid properties needed by the boiling correlations.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoilingFluid {
    /// Saturated liquid density, kg/m³.
    ///
    /// Terms: PH-06-043
    pub liquid_density: Density,
    /// Saturated vapour density, kg/m³.
    ///
    /// Terms: PH-06-043
    pub vapor_density: Density,
    /// Liquid thermal conductivity, W/(m K).
    ///
    /// Terms: PH-06-043
    pub liquid_thermal_conductivity: Conductivity,
    /// Vapour thermal conductivity, W/(m K).
    ///
    /// Terms: PH-06-043
    pub vapor_thermal_conductivity: Conductivity,
    /// Liquid dynamic viscosity, Pa s.
    ///
    /// Terms: PH-06-043
    pub liquid_viscosity: DynamicViscosity,
    /// Vapour dynamic viscosity, Pa s.
    ///
    /// Terms: PH-06-043
    pub vapor_viscosity: DynamicViscosity,
    /// Liquid specific heat capacity, J/(kg K).
    ///
    /// Terms: PH-06-043
    pub liquid_specific_heat: SpecificHeat,
    /// Vapour specific heat capacity, J/(kg K).
    ///
    /// Terms: PH-06-043
    pub vapor_specific_heat: SpecificHeat,
    /// Latent heat of vaporisation, J/kg.
    ///
    /// Terms: PH-06-043
    pub latent_heat: SpecificEnergy,
    /// Surface tension of the liquid, N/m.
    ///
    /// Terms: PH-06-043
    pub surface_tension: SurfaceTension,
    /// Volumetric thermal expansion coefficient of the liquid, 1/K.
    ///
    /// Terms: PH-06-043
    pub thermal_expansion: super::ExpansionCoefficient,
    /// Saturation temperature at the ambient pressure, K.
    ///
    /// Terms: PH-06-020
    pub saturation_temperature: Temperature,
}

/// Heated surface and the fluid-surface correlation coefficients.
///
/// The numerical values are supplied by the caller so that the unverified
/// bibliographic coefficients are explicit.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeatedSurface {
    /// Characteristic length (plate width or cylinder diameter), m.
    ///
    /// Terms: PH-06-043
    pub characteristic_length: Length,
    /// Hemispherical emissivity of the surface, 0 to 1.
    ///
    /// Terms: PH-06-043
    pub emissivity: f64,
    /// Natural-convection Nusselt coefficient `C_nat` (unverified).
    ///
    /// Terms: PH-06-043
    pub natural_convection_coefficient: f64,
    /// Natural-convection Rayleigh exponent (unverified).
    ///
    /// Terms: PH-06-043
    pub natural_convection_exponent: f64,
    /// Rohsenow coefficient `C_sf` (unverified).
    ///
    /// Terms: PH-06-043
    pub rohsenow_csf: f64,
    /// Rohsenow Prandtl exponent `n` (unverified; 1 for water).
    ///
    /// Terms: PH-06-043
    pub rohsenow_pr_exponent: f64,
    /// Bromley leading coefficient `C_b` (unverified).
    ///
    /// Terms: PH-06-043
    pub bromley_coefficient: f64,
    /// Bromley vapour-sensible-heat fraction `f` (unverified; 0.4).
    ///
    /// Terms: PH-06-043
    pub bromley_vapor_heat_fraction: f64,
    /// Weight on the radiation contribution to film boiling (unverified; 0.75).
    ///
    /// Terms: PH-06-043
    pub radiation_factor: f64,
}

/// Physical constants and correlation coefficients not tied to the surface.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoilingConstants {
    /// Gravitational acceleration, m/s².
    ///
    /// Terms: PH-06-043
    pub gravity: Acceleration,
    /// Zuber critical-heat-flux coefficient `C_chf` (unverified).
    ///
    /// Terms: PH-06-043
    pub zuber_chf_coefficient: f64,
    /// Zuber minimum-heat-flux coefficient `C_min` (unverified).
    ///
    /// Terms: PH-06-043
    pub zuber_min_coefficient: f64,
    /// Stefan-Boltzmann constant, W/(m² K⁴).
    ///
    /// Terms: PH-06-043
    pub stefan_boltzmann: f64,
}

fn positive(name: &'static str, value: f64) -> Result<f64, BoilingError> {
    if value.is_nan() || value <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: name,
            bound: "value > 0",
        });
    }
    Ok(value)
}

fn check_fluid(fluid: &BoilingFluid) -> Result<(), BoilingError> {
    positive("liquid density", fluid.liquid_density.value())?;
    positive("vapour density", fluid.vapor_density.value())?;
    positive(
        "liquid conductivity",
        fluid.liquid_thermal_conductivity.value(),
    )?;
    positive(
        "vapour conductivity",
        fluid.vapor_thermal_conductivity.value(),
    )?;
    positive("liquid viscosity", fluid.liquid_viscosity.value())?;
    positive("vapour viscosity", fluid.vapor_viscosity.value())?;
    positive("liquid specific heat", fluid.liquid_specific_heat.value())?;
    positive("vapour specific heat", fluid.vapor_specific_heat.value())?;
    positive("latent heat", fluid.latent_heat.value())?;
    positive("surface tension", fluid.surface_tension.value())?;
    positive("thermal expansion", fluid.thermal_expansion.value())?;
    positive(
        "saturation temperature",
        fluid.saturation_temperature.value(),
    )?;
    if fluid.vapor_density.value() >= fluid.liquid_density.value() {
        return Err(BoilingError::OutOfRange {
            quantity: "vapour density",
            bound: "rho_v < rho_l",
        });
    }
    Ok(())
}

fn check_surface(surface: &HeatedSurface) -> Result<(), BoilingError> {
    positive(
        "characteristic length",
        surface.characteristic_length.value(),
    )?;
    positive(
        "natural convection coefficient",
        surface.natural_convection_coefficient,
    )?;
    positive(
        "natural convection exponent",
        surface.natural_convection_exponent,
    )?;
    positive("Rohsenow C_sf", surface.rohsenow_csf)?;
    positive("Rohsenow Pr exponent", surface.rohsenow_pr_exponent)?;
    positive("Bromley coefficient", surface.bromley_coefficient)?;
    if surface.bromley_vapor_heat_fraction < 0.0 || surface.bromley_vapor_heat_fraction.is_nan() {
        return Err(BoilingError::OutOfRange {
            quantity: "Bromley vapour heat fraction",
            bound: ">= 0",
        });
    }
    if surface.radiation_factor < 0.0 || surface.radiation_factor.is_nan() {
        return Err(BoilingError::OutOfRange {
            quantity: "Bromley radiation factor",
            bound: ">= 0",
        });
    }
    if !(0.0..=1.0).contains(&surface.emissivity) || surface.emissivity.is_nan() {
        return Err(BoilingError::OutOfRange {
            quantity: "emissivity",
            bound: "0 <= epsilon <= 1",
        });
    }
    Ok(())
}

fn check_constants(constants: &BoilingConstants) -> Result<(), BoilingError> {
    positive("gravity", constants.gravity.value())?;
    positive("Zuber CHF coefficient", constants.zuber_chf_coefficient)?;
    positive(
        "Zuber minimum-flux coefficient",
        constants.zuber_min_coefficient,
    )?;
    positive("Stefan-Boltzmann constant", constants.stefan_boltzmann)?;
    Ok(())
}

/// Heat flux of natural convection before boiling onset, W/m².
///
/// `Nu = C Ra^n`, `Ra = g β ΔT L³/(ν α)`, `q'' = Nu k_l ΔT / L`.
/// The natural-convection correlation coefficient is unverified (see module doc).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for negative or non-finite superheat or
/// non-positive fluid/surface properties.
///
/// Terms: PH-06-043
pub fn natural_convection_heat_flux(
    fluid: &BoilingFluid,
    surface: &HeatedSurface,
    constants: &BoilingConstants,
    delta_t: Temperature,
) -> Result<HeatFlux, BoilingError> {
    check_fluid(fluid)?;
    check_surface(surface)?;
    check_constants(constants)?;
    let dt = delta_t.value();
    if dt.is_nan() || dt < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "wall superheat",
            bound: "delta_t >= 0",
        });
    }
    if dt == 0.0 {
        return Ok(HeatFlux::new(0.0));
    }
    let k = fluid.liquid_thermal_conductivity.value();
    let rho = fluid.liquid_density.value();
    let cp = fluid.liquid_specific_heat.value();
    let mu = fluid.liquid_viscosity.value();
    let nu = mu / rho;
    let alpha = k / (rho * cp);
    let length = surface.characteristic_length.value();
    let ra = constants.gravity.value() * fluid.thermal_expansion.value() * dt * length.powi(3)
        / (nu * alpha);
    let nu_avg =
        surface.natural_convection_coefficient * ra.powf(surface.natural_convection_exponent);
    let h = nu_avg * k / length;
    Ok(HeatFlux::new(h * dt))
}

/// Rohsenow nucleate-boiling heat flux at wall superheat `delta_t`, W/m².
///
/// The correlation and coefficient are unverified (see module doc).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for negative superheat or non-positive
/// fluid/surface properties.
///
/// Terms: PH-06-043
pub fn rohsenow_heat_flux(
    fluid: &BoilingFluid,
    surface: &HeatedSurface,
    constants: &BoilingConstants,
    delta_t: Temperature,
) -> Result<HeatFlux, BoilingError> {
    check_fluid(fluid)?;
    check_surface(surface)?;
    check_constants(constants)?;
    let dt = delta_t.value();
    if dt.is_nan() || dt < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "wall superheat",
            bound: "delta_t >= 0",
        });
    }
    if dt == 0.0 {
        return Ok(HeatFlux::new(0.0));
    }
    let mu = fluid.liquid_viscosity.value();
    let h_fg = fluid.latent_heat.value();
    let cp = fluid.liquid_specific_heat.value();
    let k = fluid.liquid_thermal_conductivity.value();
    let pr = mu * cp / k;
    let rho_l = fluid.liquid_density.value();
    let rho_v = fluid.vapor_density.value();
    let sigma = fluid.surface_tension.value();
    let g = constants.gravity.value();
    let scale = mu * h_fg * (g * (rho_l - rho_v) / sigma).sqrt();
    let superheat_term =
        cp * dt / (surface.rohsenow_csf * h_fg * pr.powf(surface.rohsenow_pr_exponent));
    Ok(HeatFlux::new(scale * superheat_term.powi(3)))
}

/// Wall superheat required by Rohsenow's correlation for `heat_flux`, K.
///
/// This is the exact inverse of [`rohsenow_heat_flux`].
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for negative heat flux or non-positive
/// fluid/surface properties.
///
/// Terms: PH-06-043
pub fn rohsenow_superheat(
    fluid: &BoilingFluid,
    surface: &HeatedSurface,
    constants: &BoilingConstants,
    heat_flux: HeatFlux,
) -> Result<Temperature, BoilingError> {
    check_fluid(fluid)?;
    check_surface(surface)?;
    check_constants(constants)?;
    let q = heat_flux.value();
    if q.is_nan() || q < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "heat flux",
            bound: "q >= 0",
        });
    }
    if q == 0.0 {
        return Ok(Temperature::new(0.0));
    }
    let mu = fluid.liquid_viscosity.value();
    let h_fg = fluid.latent_heat.value();
    let cp = fluid.liquid_specific_heat.value();
    let k = fluid.liquid_thermal_conductivity.value();
    let pr = mu * cp / k;
    let rho_l = fluid.liquid_density.value();
    let rho_v = fluid.vapor_density.value();
    let sigma = fluid.surface_tension.value();
    let g = constants.gravity.value();
    let scale = mu * h_fg * (g * (rho_l - rho_v) / sigma).sqrt();
    let pr_term = surface.rohsenow_csf * h_fg * pr.powf(surface.rohsenow_pr_exponent) / cp;
    let dt = pr_term * (q / scale).cbrt();
    Ok(Temperature::new(dt))
}

/// Zuber critical heat flux (CHF), W/m².
///
/// `q''_CHF = C_chf h_fg [σ g (ρ_l - ρ_v)]^{1/4} sqrt(ρ_v)`. The coefficient
/// `C_chf` is supplied by the caller and is unverified (see module doc).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for non-positive properties or `ρ_v >= ρ_l`.
///
/// Terms: PH-06-043
pub fn zuber_chf(
    fluid: &BoilingFluid,
    constants: &BoilingConstants,
) -> Result<HeatFlux, BoilingError> {
    check_fluid(fluid)?;
    check_constants(constants)?;
    let h_fg = fluid.latent_heat.value();
    let rho_l = fluid.liquid_density.value();
    let rho_v = fluid.vapor_density.value();
    let sigma = fluid.surface_tension.value();
    let g = constants.gravity.value();
    let q = constants.zuber_chf_coefficient
        * h_fg
        * (sigma * g * (rho_l - rho_v)).powf(0.25)
        * rho_v.sqrt();
    Ok(HeatFlux::new(q))
}

/// Zuber minimum heat flux at the lower edge of film boiling, W/m².
///
/// `q''_min = C_min ρ_v h_fg [σ g (ρ_l - ρ_v)/(ρ_l + ρ_v)^2]^{1/4}`. The
/// coefficient is supplied by the caller and is unverified (see module doc).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for non-positive properties or `ρ_v >= ρ_l`.
///
/// Terms: PH-06-043
pub fn zuber_minimum_flux(
    fluid: &BoilingFluid,
    constants: &BoilingConstants,
) -> Result<HeatFlux, BoilingError> {
    check_fluid(fluid)?;
    check_constants(constants)?;
    let h_fg = fluid.latent_heat.value();
    let rho_l = fluid.liquid_density.value();
    let rho_v = fluid.vapor_density.value();
    let sigma = fluid.surface_tension.value();
    let g = constants.gravity.value();
    let inside = sigma * g * (rho_l - rho_v) / (rho_l + rho_v).powi(2);
    let q = constants.zuber_min_coefficient * rho_v * h_fg * inside.powf(0.25);
    Ok(HeatFlux::new(q))
}

/// Bromley film-boiling heat flux at wall superheat `delta_t`, W/m².
///
/// Convection is `h = C_b [k_v^3 ρ_v (ρ_l − ρ_v) g (h_fg + f c_p,v ΔT)/(μ_v L ΔT)]^{1/4}`
/// and radiation is `radiation_factor ε σ_SB (T_w^4 − T_sat^4)`. The
/// correlation, shape factor and coefficients are unverified (see module doc).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for negative superheat or non-positive
/// fluid/surface/constant properties.
///
/// Terms: PH-06-043
pub fn bromley_film_heat_flux(
    fluid: &BoilingFluid,
    surface: &HeatedSurface,
    constants: &BoilingConstants,
    delta_t: Temperature,
) -> Result<HeatFlux, BoilingError> {
    check_fluid(fluid)?;
    check_surface(surface)?;
    check_constants(constants)?;
    let dt = delta_t.value();
    if dt.is_nan() || dt < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "wall superheat",
            bound: "delta_t >= 0",
        });
    }
    if dt == 0.0 {
        return Ok(HeatFlux::new(0.0));
    }
    let k_v = fluid.vapor_thermal_conductivity.value();
    let rho_v = fluid.vapor_density.value();
    let rho_l = fluid.liquid_density.value();
    let mu_v = fluid.vapor_viscosity.value();
    let cp_v = fluid.vapor_specific_heat.value();
    let h_fg = fluid.latent_heat.value();
    let g = constants.gravity.value();
    let length = surface.characteristic_length.value();
    let modified_latent = h_fg + surface.bromley_vapor_heat_fraction * cp_v * dt;
    let inside = k_v.powi(3) * rho_v * (rho_l - rho_v) * g * modified_latent / (mu_v * length * dt);
    let h_conv = surface.bromley_coefficient * inside.powf(0.25);
    let q_conv = h_conv * dt;

    let t_sat = fluid.saturation_temperature.value();
    let t_w = t_sat + dt;
    let q_rad = surface.radiation_factor
        * surface.emissivity
        * constants.stefan_boltzmann
        * (t_w.powi(4) - t_sat.powi(4));
    Ok(HeatFlux::new(q_conv + q_rad))
}

/// Wall superheat at which Bromley film boiling matches the Zuber minimum flux, K.
///
/// This defines the Leidenfrost point in the curve model: film boiling at this
/// superheat carries the minimum heat flux `q''_min`. The Zuber and Bromley
/// correlations are unverified (see module doc).
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for invalid properties or when the
/// solution exceeds 5000 K, and [`BoilingError::NoBracket`] if the film-boiling
/// flux never reaches the minimum flux.
///
/// Terms: PH-06-043
pub fn leidenfrost_superheat(
    fluid: &BoilingFluid,
    surface: &HeatedSurface,
    constants: &BoilingConstants,
) -> Result<Temperature, BoilingError> {
    let q_min = zuber_minimum_flux(fluid, constants)?.value();
    if q_min <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "minimum heat flux",
            bound: "q_min > 0",
        });
    }
    let mut lo = 1.0e-6;
    // Start from a physically relevant superheat guess and expand the bracket.
    let mut hi = 1.0;
    let mut f_hi =
        bromley_film_heat_flux(fluid, surface, constants, Temperature::new(hi))?.value() - q_min;
    let mut expansions = 0;
    while f_hi < 0.0 {
        lo = hi;
        hi *= 2.0;
        expansions += 1;
        if expansions > 20 || hi > 5000.0 {
            return Err(BoilingError::NoBracket {
                quantity: "Leidenfrost superheat",
            });
        }
        f_hi = bromley_film_heat_flux(fluid, surface, constants, Temperature::new(hi))?.value()
            - q_min;
    }
    let f_lo =
        bromley_film_heat_flux(fluid, surface, constants, Temperature::new(lo))?.value() - q_min;
    if f_lo > 0.0 {
        return Err(BoilingError::NoBracket {
            quantity: "Leidenfrost superheat",
        });
    }
    let mut a = lo;
    let mut b = hi;
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        let fm =
            bromley_film_heat_flux(fluid, surface, constants, Temperature::new(m))?.value() - q_min;
        if fm == 0.0 || (b - a) < 1.0e-12 {
            return Ok(Temperature::new(m));
        }
        if fm < 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    Ok(Temperature::new(0.5 * (a + b)))
}

/// Saturation temperature of water at `pressure` (wrapper of the IF97 saturation line).
///
/// # Errors
///
/// Returns the range error of [`saturation::saturation_temperature`].
///
/// Terms: PH-06-020
pub fn water_boiling_point(
    pressure: echo_core::units::Pressure,
) -> Result<Temperature, BoilingError> {
    Ok(saturation::saturation_temperature(pressure)?)
}
