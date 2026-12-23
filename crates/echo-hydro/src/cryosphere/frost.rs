//! Frost needles and frost heave: in-place volume expansion, segregation-potential
//! ice-lens growth, capillary water supply and an explicit water mass budget.
//!
//! Terms: PH-10-035, PH-10-036

use echo_core::units::{Density, Length, Temperature, Time, Velocity};

use super::{
    ArealEnergy, CryosphereError, SpecificEnergy, TemperatureGradient, finite, non_negative,
    positive,
};

/// Freezing-point of pure water at standard pressure, K (0 °C, exact definition).
///
/// Terms: PH-10-035
pub const WATER_MELTING_K: f64 = 273.15;

/// T0 freezing judgement: surface below the melting point and liquid water present.
///
/// Terms: PH-10-035
pub fn can_freeze(
    surface_temperature: Temperature,
    melt_temperature: Temperature,
    has_water: bool,
) -> bool {
    surface_temperature.value() < melt_temperature.value() && has_water
}

/// Volume expansion ratio of water freezing to ice, `ρ_w/ρ_i - 1` (dimensionless).
///
/// Derived from the two densities; it is not an independent constant.
///
/// Terms: PH-10-035, PH-10-036
pub fn ice_expansion_ratio(
    water_density: Density,
    ice_density: Density,
) -> Result<f64, CryosphereError> {
    let rho_w = positive(water_density.value(), "water density")?;
    let rho_i = positive(ice_density.value(), "ice density")?;
    Ok(rho_w / rho_i - 1.0)
}

/// Closed-system heave `Δh = n S_r h (ρ_w/ρ_i - 1)` (no water supply).
///
/// `porosity` n and `saturation` S_r are volume fractions (saturation relative to the
/// pore volume); `frozen_thickness` h is the thickness of the frozen layer.
///
/// Terms: PH-10-036
pub fn closed_system_heave(
    porosity: f64,
    saturation: f64,
    frozen_thickness: Length,
    water_density: Density,
    ice_density: Density,
) -> Result<Length, CryosphereError> {
    let n = finite(porosity, "porosity")?;
    let sr = finite(saturation, "saturation")?;
    let h = non_negative(frozen_thickness.value(), "frozen thickness")?;
    if !(0.0..=1.0).contains(&n) {
        return Err(CryosphereError::OutOfRange("porosity (0..=1)"));
    }
    if !(0.0..=1.0).contains(&sr) {
        return Err(CryosphereError::OutOfRange("saturation (0..=1)"));
    }
    let ratio = ice_expansion_ratio(water_density, ice_density)?;
    Ok(Length::new(n * sr * h * ratio))
}

/// Latent heat released by freezing a water-equivalent depth, J m^-2.
///
/// `water_depth = ρ_w * volume_water / area` in metres of liquid water; the heat
/// released is `ρ_w * water_depth * L_f`.
///
/// Terms: PH-10-035, PH-10-036
pub fn freezing_latent_heat(
    water_depth: Length,
    water_density: Density,
    latent_heat: SpecificEnergy,
) -> Result<ArealEnergy, CryosphereError> {
    let d = non_negative(water_depth.value(), "water depth")?;
    let rho = positive(water_density.value(), "water density")?;
    let l = positive(latent_heat.value(), "latent heat")?;
    Ok(ArealEnergy::new(d * rho * l))
}

/// Segregation potential SP for ice-lens growth, m^2 s^-1 K^-1.
///
/// Terms: PH-10-035, PH-10-036
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct SegregationPotential(f64);

impl SegregationPotential {
    /// Creates a segregation potential from a value in m^2 s^-1 K^-1.
    ///
    /// Terms: PH-10-036
    #[inline]
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// Returns the value in m^2 s^-1 K^-1.
    ///
    /// Terms: PH-10-036
    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Ice-lens growth velocity `v = SP * dT/dz` (Konrad-Morgenstern form).
///
/// The segregation potential is supplied by the caller; the linear relation is the
/// form quoted in card PH-10-036 and is unverified against the original Konrad and
/// Morgenstern (1980, 1981) text.
///
/// Terms: PH-10-035, PH-10-036
pub fn segregation_lens_growth_rate(
    segregation_potential: SegregationPotential,
    temperature_gradient: TemperatureGradient,
) -> Result<Velocity, CryosphereError> {
    let sp = non_negative(segregation_potential.value(), "segregation potential")?;
    let grad = non_negative(temperature_gradient.value(), "temperature gradient")?;
    Ok(Velocity::new(sp * grad))
}

/// Thickness of an ice lens grown at constant SP and temperature gradient over time.
///
/// Terms: PH-10-036
pub fn ice_lens_thickness(
    segregation_potential: SegregationPotential,
    temperature_gradient: TemperatureGradient,
    time: Time,
) -> Result<Length, CryosphereError> {
    let t = non_negative(time.value(), "time")?;
    let v = segregation_lens_growth_rate(segregation_potential, temperature_gradient)?;
    Ok(Length::new(v.value() * t))
}

/// Darcy capillary supply velocity `q = K_sat * h_cap / L`, in m s^-1.
///
/// `saturated_conductivity` is the saturated hydraulic conductivity (m s^-1),
/// `capillary_head` the suction/rise head (m), and `column_height` the flow path
/// length (m). Positive upward supply for a positive head.
///
/// Terms: PH-10-035
pub fn capillary_supply_velocity(
    saturated_conductivity: Velocity,
    capillary_head: Length,
    column_height: Length,
) -> Result<Velocity, CryosphereError> {
    let k = non_negative(saturated_conductivity.value(), "saturated conductivity")?;
    let head = non_negative(capillary_head.value(), "capillary head")?;
    let height = positive(column_height.value(), "column height")?;
    Ok(Velocity::new(k * head / height))
}

/// Frost-needle height grown from a capillary water supply velocity, assuming all
/// supplied water freezes into a pure-ice column of unit basal area.
///
/// Water volume per area is `q t` (m); the ice volume is `(ρ_w/ρ_i) q t`, so the
/// height is `q t ρ_w/ρ_i`. Water mass `ρ_w q t` equals ice mass `ρ_i h`.
///
/// Terms: PH-10-035
pub fn frost_needle_height(
    supply_velocity: Velocity,
    time: Time,
    water_density: Density,
    ice_density: Density,
) -> Result<Length, CryosphereError> {
    let q = non_negative(supply_velocity.value(), "supply velocity")?;
    let t = non_negative(time.value(), "time")?;
    let rho_w = positive(water_density.value(), "water density")?;
    let rho_i = positive(ice_density.value(), "ice density")?;
    Ok(Length::new(q * t * rho_w / rho_i))
}

/// Water mass budget of a soil column, in liquid-water-equivalent volume fractions
/// (m^3 water per m^3 bulk).
///
/// `liquid`, `ice`, and `drained` are all stored as liquid-water equivalents, so
/// `total() = liquid + ice + drained` is conserved exactly by freezing and drainage.
/// The actual ice volume fraction is `ice * ρ_w/ρ_i`.
///
/// Terms: PH-10-035, PH-10-036
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterBudget {
    /// Liquid water volume fraction in liquid-water equivalent.
    pub liquid: f64,
    /// Ice volume fraction expressed as its liquid-water equivalent.
    pub ice: f64,
    /// Water lost to drainage, in liquid-water equivalent.
    pub drained: f64,
}

impl WaterBudget {
    /// Creates a budget with the given liquid water volume fraction and no ice or
    /// drainage.
    ///
    /// Terms: PH-10-035
    pub fn new(liquid: f64) -> Result<Self, CryosphereError> {
        let l = finite(liquid, "liquid water fraction")?;
        if !(0.0..=1.0).contains(&l) {
            return Err(CryosphereError::OutOfRange("liquid water fraction (0..=1)"));
        }
        Ok(Self {
            liquid: l,
            ice: 0.0,
            drained: 0.0,
        })
    }

    /// Total water conserved across liquid, ice and drainage.
    ///
    /// Terms: PH-10-035, PH-10-036
    pub fn total(&self) -> f64 {
        self.liquid + self.ice + self.drained
    }

    /// Freezes `amount` (liquid-water-equivalent volume fraction) from liquid to ice.
    ///
    /// Returns an error if more is requested than is available as liquid.
    ///
    /// Terms: PH-10-035, PH-10-036
    pub fn freeze(&mut self, amount: f64) -> Result<(), CryosphereError> {
        let a = finite(amount, "freeze amount")?;
        if a < 0.0 || a > self.liquid + 1e-15 {
            return Err(CryosphereError::OutOfRange(
                "freeze amount exceeds liquid water",
            ));
        }
        let a = a.min(self.liquid);
        self.liquid -= a;
        self.ice += a;
        Ok(())
    }

    /// Drains `amount` from liquid to drainage.
    ///
    /// Terms: PH-10-035
    pub fn drain(&mut self, amount: f64) -> Result<(), CryosphereError> {
        let a = finite(amount, "drain amount")?;
        if a < 0.0 || a > self.liquid + 1e-15 {
            return Err(CryosphereError::OutOfRange(
                "drain amount exceeds liquid water",
            ));
        }
        let a = a.min(self.liquid);
        self.liquid -= a;
        self.drained += a;
        Ok(())
    }

    /// Adds supplied water (e.g. from below into an open system) to the liquid pool.
    ///
    /// Terms: PH-10-036
    pub fn supply(&mut self, amount: f64) -> Result<(), CryosphereError> {
        let a = non_negative(amount, "supply amount")?;
        self.liquid += a;
        Ok(())
    }

    /// Heave contribution from the frozen water currently in the ice phase, per unit
    /// thickness of the frozen layer: `ice * (ρ_w/ρ_i - 1) * h`.
    ///
    /// Terms: PH-10-036
    pub fn expansion_heave(
        &self,
        frozen_thickness: Length,
        water_density: Density,
        ice_density: Density,
    ) -> Result<Length, CryosphereError> {
        let h = non_negative(frozen_thickness.value(), "frozen thickness")?;
        let ratio = ice_expansion_ratio(water_density, ice_density)?;
        Ok(Length::new(self.ice * ratio * h))
    }
}
