//! Supercooled-droplet icing on surfaces, cylinders and freezing rain.
//!
//! The T1 surface model of PH-09-021 uses the impingement mass flux
//! `m_dot_imp = E LWC V` (per unit surface area) and the card's reduced heat
//! balance
//!
//! ```text
//! f = min(1, (h + m_dot_imp c_w) (T_0 - T_inf) / (m_dot_imp L_f)),
//! ```
//!
//! where `f` is the frozen fraction of the impinging water, `h` the
//! convection coefficient, `c_w` the specific heat of water and `L_f` the
//! latent heat of fusion. `f >= 1` (clamped to 1) is rime (all water freezes,
//! dry growth), `f < 1` is glaze (surface at 0 °C with a liquid film) and zero
//! impingement or an air temperature at/above freezing gives no ice. For a
//! cylinder per unit length the same balance uses the swept capture
//! `2 R E LWC V` and the perimeter heat-transfer area `2 pi R`; the frozen
//! fraction is identical to the per-area formula with the mean flux.
//!
//! Freezing rain (PH-09-048) turns liquid-equivalent precipitation rate `P`
//! into an ice-layer thickness rate
//! `dh/dt = P rho_w f_fr / rho_ice`; mass conservation
//! `rho_ice h = rho_w P f_fr t` holds by construction. The vertical
//! temperature classification treats a warm layer above a subfreezing surface
//! as freezing rain, an all-subfreezing column as snow and a surface at or
//! above freezing as rain.
//!
//! Terms: PH-09-021, PH-09-048

use core::f64::consts::PI;

use echo_core::units::{Density, Dimensionless, Length, Temperature, Time, Velocity};

use crate::ice::error::{IceError, IceResult, fraction, nonnegative, positive};
use crate::ice::units::{
    HeatFlux, HeatTransferCoefficient, MassFlux, MassRatePerLength, SpecificEnergy, SpecificHeat,
};

/// Icing regime on a surface.
///
/// Terms: PH-09-021
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IcingRegime {
    /// No capture or surface/air at or above the melting point.
    None,
    /// All captured water freezes (`f = 1`); dry, white rime.
    Rime,
    /// Only part of the captured water freezes (`f < 1`); glaze with runoff.
    Glaze,
}

/// Result of the surface icing balance.
///
/// Terms: PH-09-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceIcing {
    /// Impinging water mass flux (kg m^-2 s^-1).
    pub impingement_flux: MassFlux,
    /// Frozen fraction of the impinging water.
    pub freezing_fraction: Dimensionless,
    /// Ice mass flux (kg m^-2 s^-1).
    pub ice_mass_flux: MassFlux,
    /// Liquid runoff flux (kg m^-2 s^-1).
    pub runoff_flux: MassFlux,
    /// Rime/glaze/no-icing classification.
    pub regime: IcingRegime,
}

/// Result of icing on a circular cylinder per unit length.
///
/// Terms: PH-09-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderIcing {
    /// Captured water mass rate per unit length (kg m^-1 s^-1).
    pub captured_mass_rate_per_length: MassRatePerLength,
    /// Frozen fraction of the captured water.
    pub freezing_fraction: Dimensionless,
    /// Ice mass rate per unit length (kg m^-1 s^-1).
    pub ice_mass_rate_per_length: MassRatePerLength,
    /// Liquid runoff mass rate per unit length (kg m^-1 s^-1).
    pub runoff_mass_rate_per_length: MassRatePerLength,
    /// Rime/glaze/no-icing classification.
    pub regime: IcingRegime,
}

/// Cosine-like capture factor of a surface element facing the air flow.
///
/// `normal` points out of the surface and `flow` points along the air motion.
/// The factor is `max(0, -normal_hat · flow_hat)`, so a surface directly
/// facing the flow gets 1, a surface parallel or on the leeward side gets 0.
/// Both vectors must be finite and non-zero.
///
/// Terms: PH-09-021
pub fn windward_factor(normal: [f64; 3], flow: [f64; 3]) -> IceResult<Dimensionless> {
    let mut n2 = 0.0;
    let mut f2 = 0.0;
    let mut dot = 0.0;
    for (n, f) in normal.iter().zip(flow.iter()) {
        if !n.is_finite() || !f.is_finite() {
            return Err(IceError::InvalidArgument("direction"));
        }
        n2 += n * n;
        f2 += f * f;
        dot += n * f;
    }
    if n2 <= 0.0 || f2 <= 0.0 {
        return Err(IceError::InvalidArgument("direction"));
    }
    let cos_incidence = -dot / (n2.sqrt() * f2.sqrt());
    Ok(Dimensionless::new(cos_incidence.clamp(0.0, 1.0)))
}

/// Internal icing balance for a total captured rate and an effective
/// heat-transfer area factor `h_area = h * A`.
///
/// Returns `(freezing_fraction, ice_rate, runoff_rate, regime)`.
fn icing_balance(
    captured_rate: f64,
    h_area: f64,
    air_temperature: f64,
    melting_temperature: f64,
    water_specific_heat: f64,
    latent_heat_fusion: f64,
) -> IceResult<(Dimensionless, f64, f64, IcingRegime)> {
    if air_temperature >= melting_temperature || captured_rate <= 0.0 {
        let runoff = if air_temperature >= melting_temperature {
            captured_rate.max(0.0)
        } else {
            0.0
        };
        return Ok((Dimensionless::new(0.0), 0.0, runoff, IcingRegime::None));
    }
    let delta = melting_temperature - air_temperature;
    let numerator = (h_area + captured_rate * water_specific_heat) * delta;
    let denominator = captured_rate * latent_heat_fusion;
    let raw = numerator / denominator;
    if !raw.is_finite() {
        return Err(IceError::NonFinite("icing_balance"));
    }
    if raw >= 1.0 {
        Ok((
            Dimensionless::new(1.0),
            captured_rate,
            0.0,
            IcingRegime::Rime,
        ))
    } else {
        let f = raw.clamp(0.0, 1.0);
        Ok((
            Dimensionless::new(f),
            captured_rate * f,
            captured_rate * (1.0 - f),
            IcingRegime::Glaze,
        ))
    }
}

/// Supercooled-water icing balance on a surface element.
///
/// `liquid_water_content` (kg m^-3), `air_speed` (m s^-1),
/// `collection_efficiency` (0..1) and `orientation_factor` (0..1, for example
/// [`windward_factor`]) produce the impingement mass flux
/// `E LWC V orientation_factor`. The frozen fraction uses the card's T1
/// balance; `air_temperature >= melting_temperature` gives no ice and all
/// impinged water runs off. `heat_transfer_coefficient` must be non-negative.
///
/// Terms: PH-09-021
#[allow(clippy::too_many_arguments)]
pub fn surface_icing(
    liquid_water_content: Density,
    air_speed: Velocity,
    collection_efficiency: Dimensionless,
    orientation_factor: Dimensionless,
    heat_transfer_coefficient: HeatTransferCoefficient,
    air_temperature: Temperature,
    melting_temperature: Temperature,
    water_specific_heat: SpecificHeat,
    latent_heat_fusion: SpecificEnergy,
) -> IceResult<SurfaceIcing> {
    let lwc = nonnegative(liquid_water_content.value(), "liquid_water_content")?;
    let v = nonnegative(air_speed.value(), "air_speed")?;
    let e = fraction(collection_efficiency.value(), "collection_efficiency")?;
    let orientation = fraction(orientation_factor.value(), "orientation_factor")?;
    let h = nonnegative(
        heat_transfer_coefficient.value(),
        "heat_transfer_coefficient",
    )?;
    let t_air = positive(air_temperature.value(), "air_temperature")?;
    let t_melt = positive(melting_temperature.value(), "melting_temperature")?;
    let cw = nonnegative(water_specific_heat.value(), "water_specific_heat")?;
    let lf = positive(latent_heat_fusion.value(), "latent_heat_fusion")?;

    let impingement = e * lwc * v * orientation;
    if !impingement.is_finite() {
        return Err(IceError::NonFinite("surface_icing"));
    }
    let (f, ice, runoff, regime) = icing_balance(impingement, h, t_air, t_melt, cw, lf)?;
    Ok(SurfaceIcing {
        impingement_flux: MassFlux::new(impingement),
        freezing_fraction: f,
        ice_mass_flux: MassFlux::new(ice),
        runoff_flux: MassFlux::new(runoff),
        regime,
    })
}

/// Frozen fraction from a heat-removal flux and an incoming water flux
/// `min(1, Q_out / (m_dot_in L_f))` (PH-09-048).
///
/// A zero incoming flux gives zero fraction; `heat_removal_flux` and
/// `incoming_water_flux` must be non-negative and `latent_heat_fusion`
/// positive.
///
/// Terms: PH-09-048
pub fn freezing_fraction_from_heat_flux(
    heat_removal_flux: HeatFlux,
    incoming_water_flux: MassFlux,
    latent_heat_fusion: SpecificEnergy,
) -> IceResult<Dimensionless> {
    let q = nonnegative(heat_removal_flux.value(), "heat_removal_flux")?;
    let mdot = nonnegative(incoming_water_flux.value(), "incoming_water_flux")?;
    let lf = positive(latent_heat_fusion.value(), "latent_heat_fusion")?;
    if mdot == 0.0 {
        return Ok(Dimensionless::new(0.0));
    }
    Ok(Dimensionless::new((q / (mdot * lf)).clamp(0.0, 1.0)))
}

/// Ice-layer thickness growth rate from freezing rain:
/// `dh/dt = P rho_w f_fr / rho_ice`.
///
/// `precipitation_rate` is the liquid-equivalent precipitation rate (m s^-1),
/// `freezing_fraction` in `[0, 1]`, `water_density` and `ice_density` positive.
///
/// Terms: PH-09-048
pub fn freezing_rain_ice_thickness_rate(
    precipitation_rate: Velocity,
    freezing_fraction: Dimensionless,
    water_density: Density,
    ice_density: Density,
) -> IceResult<Velocity> {
    let p = nonnegative(precipitation_rate.value(), "precipitation_rate")?;
    let f = fraction(freezing_fraction.value(), "freezing_fraction")?;
    let rho_w = positive(water_density.value(), "water_density")?;
    let rho_ice = positive(ice_density.value(), "ice_density")?;
    let rate = p * rho_w * f / rho_ice;
    if !rate.is_finite() {
        return Err(IceError::NonFinite("freezing_rain_ice_thickness_rate"));
    }
    Ok(Velocity::new(rate))
}

/// Ice thickness accumulated over `duration` at a constant thickness rate.
///
/// Terms: PH-09-048
pub fn ice_thickness_after(thickness_rate: Velocity, duration: Time) -> IceResult<Length> {
    let rate = nonnegative(thickness_rate.value(), "thickness_rate")?;
    let t = nonnegative(duration.value(), "duration")?;
    Ok(Length::new(rate * t))
}

/// Precipitation type from a vertical temperature profile.
///
/// Terms: PH-09-048
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecipitationType {
    /// Surface at or above the melting point.
    Rain,
    /// Entire column at or below the melting point.
    Snow,
    /// Warm layer aloft above a subfreezing surface (liquid that can
    /// supercool before reaching the ground).
    FreezingRain,
}

/// Classifies precipitation from temperatures ordered from the ground upward.
///
/// - empty slice or non-positive/non-finite temperature is an error;
/// - surface temperature at or above `melting_temperature` -> [`PrecipitationType::Rain`];
/// - subfreezing surface with any layer above `melting_temperature` ->
///   [`PrecipitationType::FreezingRain`];
/// - otherwise (all layers at or below freezing) -> [`PrecipitationType::Snow`].
///
/// Terms: PH-09-048
pub fn classify_precipitation(
    temperatures_ground_to_top: &[Temperature],
    melting_temperature: Temperature,
) -> IceResult<PrecipitationType> {
    if temperatures_ground_to_top.is_empty() {
        return Err(IceError::InvalidArgument("temperature_profile"));
    }
    let t_melt = positive(melting_temperature.value(), "melting_temperature")?;
    let mut warm_layer = false;
    for t in temperatures_ground_to_top {
        let value = positive(t.value(), "temperature")?;
        if value > t_melt {
            warm_layer = true;
        }
    }
    let surface = temperatures_ground_to_top[0].value();
    if surface >= t_melt {
        Ok(PrecipitationType::Rain)
    } else if warm_layer {
        Ok(PrecipitationType::FreezingRain)
    } else {
        Ok(PrecipitationType::Snow)
    }
}

/// Total water capture rate per unit cylinder length in cross-flow:
/// `2 R E LWC V`.
///
/// Terms: PH-09-021
pub fn cylinder_capture_rate_per_length(
    cylinder_radius: Length,
    liquid_water_content: Density,
    air_speed: Velocity,
    collection_efficiency: Dimensionless,
) -> IceResult<MassRatePerLength> {
    let r = nonnegative(cylinder_radius.value(), "cylinder_radius")?;
    let lwc = nonnegative(liquid_water_content.value(), "liquid_water_content")?;
    let v = nonnegative(air_speed.value(), "air_speed")?;
    let e = fraction(collection_efficiency.value(), "collection_efficiency")?;
    let rate = 2.0 * r * e * lwc * v;
    if !rate.is_finite() {
        return Err(IceError::NonFinite("cylinder_capture_rate_per_length"));
    }
    Ok(MassRatePerLength::new(rate))
}

/// Icing balance on a circular cylinder in cross-flow.
///
/// Capture is the swept rate `2 R E LWC V` per unit length. The heat-balance
/// area is the perimeter `2 pi R` per unit length, so the same T1 balance as
/// [`surface_icing`] gives
/// `f = min(1, (h 2 pi R + m_dot c_w)(T_0 - T_inf)/(m_dot L_f))`.
///
/// Terms: PH-09-021
#[allow(clippy::too_many_arguments)]
pub fn cylinder_icing(
    cylinder_radius: Length,
    liquid_water_content: Density,
    air_speed: Velocity,
    collection_efficiency: Dimensionless,
    heat_transfer_coefficient: HeatTransferCoefficient,
    air_temperature: Temperature,
    melting_temperature: Temperature,
    water_specific_heat: SpecificHeat,
    latent_heat_fusion: SpecificEnergy,
) -> IceResult<CylinderIcing> {
    let r = nonnegative(cylinder_radius.value(), "cylinder_radius")?;
    let lwc = nonnegative(liquid_water_content.value(), "liquid_water_content")?;
    let v = nonnegative(air_speed.value(), "air_speed")?;
    let e = fraction(collection_efficiency.value(), "collection_efficiency")?;
    let h = nonnegative(
        heat_transfer_coefficient.value(),
        "heat_transfer_coefficient",
    )?;
    let t_air = positive(air_temperature.value(), "air_temperature")?;
    let t_melt = positive(melting_temperature.value(), "melting_temperature")?;
    let cw = nonnegative(water_specific_heat.value(), "water_specific_heat")?;
    let lf = positive(latent_heat_fusion.value(), "latent_heat_fusion")?;

    let captured = 2.0 * r * e * lwc * v;
    if !captured.is_finite() {
        return Err(IceError::NonFinite("cylinder_icing"));
    }
    let h_area = 2.0 * PI * r * h;
    let (f, ice, runoff, regime) = icing_balance(captured, h_area, t_air, t_melt, cw, lf)?;
    Ok(CylinderIcing {
        captured_mass_rate_per_length: MassRatePerLength::new(captured),
        freezing_fraction: f,
        ice_mass_rate_per_length: MassRatePerLength::new(ice),
        runoff_mass_rate_per_length: MassRatePerLength::new(runoff),
        regime,
    })
}
