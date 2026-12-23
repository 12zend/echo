//! Hail collection growth and the wet/dry (Schumann–Ludlam) heat balance.
//!
//! A hailstone of radius `r` moving at terminal speed `V_t` through a cloud of
//! supercooled liquid water content `L_w` captures mass at
//!
//! ```text
//! dm/dt = E pi r^2 V_t L_w,
//! ```
//!
//! where `E` is the collection efficiency (PH-09-046 T1). With constant bulk
//! density `rho_h`, writing `m = (4/3) pi rho_h r^3` gives the exact
//! collection-only radius growth `dr/dt = E V_t L_w / (4 rho_h)`, so `r(t)` is
//! linear and `m(t)` cubic in time while `V_t` is held constant. The vertical
//! motion is `dz/dt = u - V_t`; mass capture does not depend on the updraft
//! `u` because the supercooled droplets move with the air and only the
//! air-relative speed `V_t` enters the collection rate.
//!
//! The heat balance on the surface at temperature `T_s` uses:
//! - heat released by the captured water, which arrives at `T_a`: freezing gives `L_f`, and
//!   warming the supercooled water to `T_s` takes up `c_w (T_s - T_a)`, so the net release is
//!   `m_dot_c [L_f - c_w (T_s - T_a)]` (the ice is given the specific heat of water),
//! - heat transferred to air: `h A (T_s - T_a)` (no evaporation or radiative
//!   term in T1; the card's reduced form omits them).
//!
//! All captured water freezes (dry growth) while the surface stays below
//! 0 °C. When the required heat removal exceeds the capacity at `T_s = T_0`,
//! the surface is pinned at the melting point (wet growth). The unfrozen excess also takes up
//! heat before it runs off at `T_0`, so the frozen fraction is
//! `f = (h A + m_dot_c c_w) (T_0 - T_a) / (m_dot_c L_f)`, the balance used for icing in
//! [`crate::ice::icing`]. It reaches one at the critical captured mass rate
//! `m_dot_crit = h A (T_0 - T_a) / [L_f - c_w (T_0 - T_a)]`, the Schumann–Ludlam limit.
//!
//! Terms: PH-09-046, PH-09-047

use core::f64::consts::PI;

use echo_core::units::{Area, Density, Dimensionless, Length, Mass, Temperature, Time, Velocity};

use crate::ice::error::{IceError, IceResult, fraction, nonnegative, positive};
use crate::ice::units::{HeatTransferCoefficient, MassRate, SpecificEnergy, SpecificHeat};

/// Mass of a sphere of radius `radius` and bulk density `density`.
///
/// Terms: PH-09-046
pub fn mass_from_radius(radius: Length, density: Density) -> IceResult<Mass> {
    let r = nonnegative(radius.value(), "radius")?;
    let rho = positive(density.value(), "density")?;
    Ok(Mass::new(4.0 / 3.0 * PI * rho * r * r * r))
}

/// Hail collection mass rate `dm/dt = E pi r^2 V_t L_w`.
///
/// All inputs are non-negative; `collection_efficiency` must lie in
/// `[0, 1]`. A zero radius, efficiency, speed or liquid-water content gives a
/// zero rate.
///
/// Terms: PH-09-046
pub fn collection_mass_rate(
    radius: Length,
    terminal_speed: Velocity,
    liquid_water_content: Density,
    collection_efficiency: Dimensionless,
) -> IceResult<MassRate> {
    let r = nonnegative(radius.value(), "radius")?;
    let v = nonnegative(terminal_speed.value(), "terminal_speed")?;
    let lwc = nonnegative(liquid_water_content.value(), "liquid_water_content")?;
    let e = fraction(collection_efficiency.value(), "collection_efficiency")?;
    let rate = e * PI * r * r * v * lwc;
    if !rate.is_finite() {
        return Err(IceError::NonFinite("collection_mass_rate"));
    }
    Ok(MassRate::new(rate))
}

/// A spherical hailstone growing by collection.
///
/// `height` is a signed vertical coordinate (positive upward).
///
/// Terms: PH-09-046
#[derive(Debug, Clone, PartialEq)]
pub struct HailParticle {
    /// Hail radius (m).
    pub radius: Length,
    /// Bulk hail density (kg m^-3).
    pub density: Density,
    /// Vertical position (m).
    pub height: Length,
}

impl HailParticle {
    /// Creates a hailstone with the given radius, density and height.
    ///
    /// Terms: PH-09-046
    pub fn new(radius: Length, density: Density, height: Length) -> IceResult<Self> {
        nonnegative(radius.value(), "radius")?;
        positive(density.value(), "density")?;
        if !height.value().is_finite() {
            return Err(IceError::InvalidArgument("height"));
        }
        Ok(Self {
            radius,
            density,
            height,
        })
    }

    /// Current spherical mass `4/3 pi rho r^3`.
    ///
    /// Terms: PH-09-046
    pub fn mass(&self) -> IceResult<Mass> {
        mass_from_radius(self.radius, self.density)
    }

    /// Advances collection-only growth by `duration` with constant terminal
    /// speed `terminal_speed` and updraft `updraft`.
    ///
    /// The radius update is the exact solution of the constant-speed
    /// collection ODE over the step:
    /// `r_new = r + E V_t L_w duration / (4 rho_h)`. Height changes by
    /// `(updraft - terminal_speed) duration`. Returns the accreted mass.
    ///
    /// Terms: PH-09-046
    pub fn advance_collection(
        &mut self,
        duration: Time,
        terminal_speed: Velocity,
        updraft: Velocity,
        liquid_water_content: Density,
        collection_efficiency: Dimensionless,
    ) -> IceResult<Mass> {
        let dt = nonnegative(duration.value(), "duration")?;
        let v = nonnegative(terminal_speed.value(), "terminal_speed")?;
        let u = updraft.value();
        if !u.is_finite() {
            return Err(IceError::InvalidArgument("updraft"));
        }
        let lwc = nonnegative(liquid_water_content.value(), "liquid_water_content")?;
        let e = fraction(collection_efficiency.value(), "collection_efficiency")?;
        let r0 = nonnegative(self.radius.value(), "radius")?;
        let rho = positive(self.density.value(), "density")?;
        let mass_before = mass_from_radius(Length::new(r0), Density::new(rho))?;

        let dr = e * v * lwc * dt / (4.0 * rho);
        let r1 = r0 + dr;
        let h1 = self.height.value() + (u - v) * dt;
        if !r1.is_finite() || !h1.is_finite() {
            return Err(IceError::NonFinite("HailParticle::advance_collection"));
        }
        self.radius = Length::new(r1);
        self.height = Length::new(h1);
        let mass_after = mass_from_radius(self.radius, self.density)?;
        Ok(Mass::new(mass_after.value() - mass_before.value()))
    }
}

/// Classifies hail growth as dry or wet.
///
/// Terms: PH-09-046
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HailGrowthRegime {
    /// All captured water freezes; surface below 0 °C.
    Dry,
    /// Surface at 0 °C with a liquid film; only part of the capture freezes.
    Wet,
}

/// Result of the hail surface heat balance.
///
/// Terms: PH-09-046
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HailGrowthState {
    /// Dry or wet growth.
    pub regime: HailGrowthRegime,
    /// Surface temperature (K).
    pub surface_temperature: Temperature,
    /// Frozen fraction of the captured water (1 in dry growth).
    pub freezing_fraction: Dimensionless,
    /// Rate at which captured water is incorporated as ice (kg s^-1).
    pub ice_mass_rate: MassRate,
    /// Rate at which excess liquid water runs off (kg s^-1).
    pub liquid_runoff_rate: MassRate,
    /// Captured water mass rate used in the balance (kg s^-1).
    pub captured_mass_rate: MassRate,
}

/// Critical captured mass rate at the dry/wet boundary (Schumann–Ludlam).
///
/// `m_dot_crit = h A (T_0 - T_a) / [L_f - c_w (T_0 - T_a)]`.
/// The air temperature must be below the melting temperature `T_0`; the heat
/// transfer coefficient and water specific heat must be non-negative.
///
/// Terms: PH-09-046
pub fn wet_growth_limit_mass_rate(
    surface_area: Area,
    heat_transfer_coefficient: HeatTransferCoefficient,
    air_temperature: Temperature,
    melting_temperature: Temperature,
    latent_heat_fusion: SpecificEnergy,
    water_specific_heat: SpecificHeat,
) -> IceResult<MassRate> {
    let area = positive(surface_area.value(), "surface_area")?;
    let h = nonnegative(
        heat_transfer_coefficient.value(),
        "heat_transfer_coefficient",
    )?;
    let t_air = positive(air_temperature.value(), "air_temperature")?;
    let t_melt = positive(melting_temperature.value(), "melting_temperature")?;
    let lf = positive(latent_heat_fusion.value(), "latent_heat_fusion")?;
    let cw = nonnegative(water_specific_heat.value(), "water_specific_heat")?;
    if t_air >= t_melt {
        return Err(IceError::InvalidArgument("air_temperature"));
    }
    let delta = t_melt - t_air;
    // Below about -80 C the supercooled water could freeze completely by its own cold; the
    // balance has no wet limit there, and liquid drops do not exist.
    let net = lf - cw * delta;
    if net <= 0.0 {
        return Err(IceError::InvalidArgument("air_temperature"));
    }
    let rate = h * area * delta / net;
    if !rate.is_finite() || rate < 0.0 {
        return Err(IceError::NonFinite("wet_growth_limit_mass_rate"));
    }
    Ok(MassRate::new(rate))
}

/// Liquid water content at the wet-growth limit for a spherical hailstone.
///
/// Uses the whole-sphere surface `A = 4 pi r^2` and collection cross section
/// `pi r^2`; requires positive radius, terminal speed and collection
/// efficiency.
///
/// Terms: PH-09-046
#[allow(clippy::too_many_arguments)]
pub fn wet_growth_limit_lwc(
    radius: Length,
    terminal_speed: Velocity,
    collection_efficiency: Dimensionless,
    heat_transfer_coefficient: HeatTransferCoefficient,
    air_temperature: Temperature,
    melting_temperature: Temperature,
    latent_heat_fusion: SpecificEnergy,
    water_specific_heat: SpecificHeat,
) -> IceResult<Density> {
    let r = positive(radius.value(), "radius")?;
    let v = positive(terminal_speed.value(), "terminal_speed")?;
    let e = positive(collection_efficiency.value(), "collection_efficiency")?;
    if e > 1.0 {
        return Err(IceError::InvalidArgument("collection_efficiency"));
    }
    let area = 4.0 * PI * r * r;
    let mdot_crit = wet_growth_limit_mass_rate(
        Area::new(area),
        heat_transfer_coefficient,
        air_temperature,
        melting_temperature,
        latent_heat_fusion,
        water_specific_heat,
    )?
    .value();
    let cross_section = PI * r * r;
    let lwc = mdot_crit / (e * cross_section * v);
    if !lwc.is_finite() || lwc < 0.0 {
        return Err(IceError::NonFinite("wet_growth_limit_lwc"));
    }
    Ok(Density::new(lwc))
}

/// Solves the hail surface heat balance for a captured water mass rate.
///
/// The balance is
/// `m_dot_c [L_f - c_w (T_s - T_a)] = h A (T_s - T_a)` in dry growth, with
/// `T_s < T_0`; when the left side cannot be balanced below `T_0`, the surface
/// is pinned at `T_0` (wet growth) and the frozen fraction is
/// `(h A + m_dot_c c_w) (T_0 - T_a) / (m_dot_c L_f)`.
///
/// Terms: PH-09-046
#[allow(clippy::too_many_arguments)]
pub fn hail_surface_heat_balance(
    captured_mass_rate: MassRate,
    surface_area: Area,
    heat_transfer_coefficient: HeatTransferCoefficient,
    air_temperature: Temperature,
    melting_temperature: Temperature,
    latent_heat_fusion: SpecificEnergy,
    water_specific_heat: SpecificHeat,
) -> IceResult<HailGrowthState> {
    let mdot = nonnegative(captured_mass_rate.value(), "captured_mass_rate")?;
    let area = positive(surface_area.value(), "surface_area")?;
    let h = nonnegative(
        heat_transfer_coefficient.value(),
        "heat_transfer_coefficient",
    )?;
    let t_air = positive(air_temperature.value(), "air_temperature")?;
    let t_melt = positive(melting_temperature.value(), "melting_temperature")?;
    let lf = positive(latent_heat_fusion.value(), "latent_heat_fusion")?;
    let cw = nonnegative(water_specific_heat.value(), "water_specific_heat")?;
    if t_air >= t_melt {
        return Err(IceError::InvalidArgument("air_temperature"));
    }
    let delta_max = t_melt - t_air;
    let mdot_crit = wet_growth_limit_mass_rate(
        Area::new(area),
        HeatTransferCoefficient::new(h),
        Temperature::new(t_air),
        Temperature::new(t_melt),
        crate::ice::units::SpecificEnergy::new(lf),
        crate::ice::units::SpecificHeat::new(cw),
    )?
    .value();

    if mdot <= mdot_crit {
        // Dry growth: delta (h A + mdot c_w) = mdot L_f. Without cooling nothing can freeze and
        // mdot_crit is 0, so only mdot = 0 reaches this branch with h = 0.
        let conductance = h * area + mdot * cw;
        let delta = if mdot > 0.0 {
            (mdot * lf / conductance).min(delta_max)
        } else {
            0.0
        };
        let t_s = t_air + delta;
        Ok(HailGrowthState {
            regime: HailGrowthRegime::Dry,
            surface_temperature: Temperature::new(t_s),
            freezing_fraction: Dimensionless::new(1.0),
            ice_mass_rate: MassRate::new(mdot),
            liquid_runoff_rate: MassRate::new(0.0),
            captured_mass_rate: MassRate::new(mdot),
        })
    } else {
        let frozen = ((h * area + mdot * cw) * delta_max / (mdot * lf)).clamp(0.0, 1.0);
        Ok(HailGrowthState {
            regime: HailGrowthRegime::Wet,
            surface_temperature: Temperature::new(t_melt),
            freezing_fraction: Dimensionless::new(frozen),
            ice_mass_rate: MassRate::new(mdot * frozen),
            liquid_runoff_rate: MassRate::new(mdot * (1.0 - frozen)),
            captured_mass_rate: MassRate::new(mdot),
        })
    }
}
