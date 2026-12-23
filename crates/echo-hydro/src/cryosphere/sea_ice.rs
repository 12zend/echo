//! Sea-ice growth, snow-covered quasi-steady growth, and brine rejection.
//!
//! Terms: PH-10-012, PH-10-027

use echo_core::units::{Density, Length, Temperature, Time, Velocity};

use super::{
    CryosphereError, HeatFlux, SpecificEnergy, ThermalConductivity, finite, non_negative, positive,
};

/// Kelvin offset of 0 °C, K (exact definition of the degree Celsius).
///
/// Terms: PH-10-012, PH-10-027
pub const ZERO_CELSIUS_K: f64 = 273.15;

/// Practical salinity in g kg^-1.
///
/// Terms: PH-10-012, PH-10-027
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Salinity(f64);

impl Salinity {
    /// Creates a salinity from a value in g kg^-1.
    ///
    /// Terms: PH-10-027
    #[inline]
    pub const fn new(g_per_kg: f64) -> Self {
        Self(g_per_kg)
    }

    /// Returns the salinity in g kg^-1.
    ///
    /// Terms: PH-10-027
    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Freezing point of seawater on the UNESCO-style polynomial of PH-10-012.
///
/// `T_f(°C) = -0.0575 S + 1.710523e-3 S^{3/2} - 2.154996e-4 S^2` with `S` in g kg^-1
/// (the coefficients are those tabulated in card PH-10-012; the primary UNESCO 1983
/// / Fofonoff & Millard (1983) text has not been opened here, so the coefficients
/// are **unverified** against the original). Valid for 0 <= S <= 40 g kg^-1.
///
/// Terms: PH-10-012, PH-10-027
pub fn freezing_point(salinity: Salinity) -> Result<Temperature, CryosphereError> {
    let s = finite(salinity.value(), "salinity")?;
    if !(0.0..=40.0).contains(&s) {
        return Err(CryosphereError::OutOfRange(
            "freezing point salinity (0..=40 g/kg)",
        ));
    }
    let t_c = -0.0575 * s + 1.710523e-3 * s.powf(1.5) - 2.154996e-4 * s * s;
    Ok(Temperature::new(ZERO_CELSIUS_K + t_c))
}

/// Linear freezing-point approximation `T_f = -slope * S` used in PH-10-027.
///
/// The slope is an explicit argument (g kg^-1 to K); card PH-10-027 quotes about
/// 0.054 K (g kg^-1)^-1 as its illustrative linear approximation.
///
/// Terms: PH-10-027
pub fn freezing_point_linear(
    salinity: Salinity,
    slope_k_per_g_kg: f64,
) -> Result<Temperature, CryosphereError> {
    let s = non_negative(salinity.value(), "salinity")?;
    let slope = non_negative(slope_k_per_g_kg, "freezing point slope")?;
    Ok(Temperature::new(ZERO_CELSIUS_K - slope * s))
}

/// Stefan ice thickness `h = sqrt(2 k ΔT t / (ρ L))`.
///
/// Uniform ice, constant surface temperature `T_s`, freezing point at the ice/water
/// interface, sensible heat and the heat capacity of ice neglected, and no snow
/// cover. Returns zero thickness for `ΔT <= 0` (no growth; melting is out of scope).
///
/// Terms: PH-10-012
pub fn stefan_ice_thickness(
    thermal_conductivity: ThermalConductivity,
    ice_density: Density,
    latent_heat: SpecificEnergy,
    temperature_difference: Temperature,
    time: Time,
) -> Result<Length, CryosphereError> {
    let k = positive(thermal_conductivity.value(), "thermal conductivity")?;
    let rho = positive(ice_density.value(), "ice density")?;
    let l = positive(latent_heat.value(), "latent heat")?;
    let dt = finite(temperature_difference.value(), "temperature difference")?;
    let t = non_negative(time.value(), "time")?;
    if dt <= 0.0 || t == 0.0 {
        return Ok(Length::new(0.0));
    }
    Ok(Length::new((2.0 * k * dt * t / (rho * l)).sqrt()))
}

/// Quasi-steady growth of ice beneath a snow layer of fixed thickness.
///
/// With snow thickness `h_s` held fixed and linear steady conduction through the
/// ice (`k_i`, thickness `h_i`) and snow (`k_s`), the heat flux is
/// `q = ΔT / (h_i/k_i + h_s/k_s)` and `ρ_i L dh_i/dt = q`. Integrating gives the
/// quadratic
/// `h_i^2/(2 k_i) + h_s h_i/k_s = ΔT t / (ρ_i L)`,
/// solved here for `h_i >= 0`. The snow heat capacity and snow compaction are not
/// modelled (quasi-steady limit).
///
/// Terms: PH-10-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowCoveredIce {
    /// Thermal conductivity of ice, W m^-1 K^-1.
    pub ice_conductivity: ThermalConductivity,
    /// Thermal conductivity of snow, W m^-1 K^-1.
    pub snow_conductivity: ThermalConductivity,
    /// Density of ice, kg m^-3.
    pub ice_density: Density,
    /// Latent heat of fusion of ice, J kg^-1.
    pub latent_heat: SpecificEnergy,
    /// Snow thickness, m.
    pub snow_thickness: Length,
}

impl SnowCoveredIce {
    /// Ice thickness after `time` at temperature difference `ΔT = T_f - T_s`.
    ///
    /// Terms: PH-10-012
    pub fn ice_thickness(
        &self,
        temperature_difference: Temperature,
        time: Time,
    ) -> Result<Length, CryosphereError> {
        let k_i = positive(self.ice_conductivity.value(), "ice conductivity")?;
        let k_s = positive(self.snow_conductivity.value(), "snow conductivity")?;
        let rho = positive(self.ice_density.value(), "ice density")?;
        let l = positive(self.latent_heat.value(), "latent heat")?;
        let hs = non_negative(self.snow_thickness.value(), "snow thickness")?;
        let dt = finite(temperature_difference.value(), "temperature difference")?;
        let t = non_negative(time.value(), "time")?;
        if dt <= 0.0 || t == 0.0 {
            return Ok(Length::new(0.0));
        }
        let a = k_i * hs / k_s;
        let rhs = 2.0 * k_i * dt * t / (rho * l);
        Ok(Length::new((a * a + rhs).sqrt() - a))
    }

    /// Quasi-steady heat flux through the ice and snow for a given ice thickness.
    ///
    /// Terms: PH-10-012
    pub fn heat_flux(
        &self,
        ice_thickness: Length,
        temperature_difference: Temperature,
    ) -> Result<HeatFlux, CryosphereError> {
        let k_i = positive(self.ice_conductivity.value(), "ice conductivity")?;
        let k_s = positive(self.snow_conductivity.value(), "snow conductivity")?;
        let hi = non_negative(ice_thickness.value(), "ice thickness")?;
        let hs = non_negative(self.snow_thickness.value(), "snow thickness")?;
        let dt = finite(temperature_difference.value(), "temperature difference")?;
        if dt <= 0.0 {
            return Ok(HeatFlux::new(0.0));
        }
        let resistance = hi / k_i + hs / k_s;
        if resistance == 0.0 {
            return Err(CryosphereError::OutOfRange("zero thermal resistance"));
        }
        Ok(HeatFlux::new(dt / resistance))
    }

    /// Growth rate `dh_i/dt` for a given ice thickness.
    ///
    /// Terms: PH-10-012
    pub fn growth_rate(
        &self,
        ice_thickness: Length,
        temperature_difference: Temperature,
    ) -> Result<Velocity, CryosphereError> {
        let rho = positive(self.ice_density.value(), "ice density")?;
        let l = positive(self.latent_heat.value(), "latent heat")?;
        let q = self.heat_flux(ice_thickness, temperature_difference)?;
        Ok(Velocity::new(q.value() / (rho * l)))
    }
}

/// Residual brine salinity after freezing a mass fraction `f` of seawater with ice
/// salinity `S_i`: `S_b = (S_0 - f S_i)/(1 - f)` (salt mass conservation).
///
/// `f` is a **mass** fraction (not a volume fraction). Valid for 0 <= f < 1.
///
/// Terms: PH-10-027
pub fn residual_brine_salinity(
    initial_salinity: Salinity,
    ice_salinity: Salinity,
    frozen_mass_fraction: f64,
) -> Result<Salinity, CryosphereError> {
    let s0 = non_negative(initial_salinity.value(), "initial salinity")?;
    let si = non_negative(ice_salinity.value(), "ice salinity")?;
    let f = finite(frozen_mass_fraction, "frozen mass fraction")?;
    if !(0.0..1.0).contains(&f) {
        return Err(CryosphereError::OutOfRange(
            "frozen mass fraction (0 <= f < 1)",
        ));
    }
    let sb = (s0 - f * si) / (1.0 - f);
    if sb < 0.0 {
        return Err(CryosphereError::OutOfRange(
            "negative residual brine salinity",
        ));
    }
    Ok(Salinity::new(sb))
}

/// Sequential freezing of mass fraction `f` in `steps` equal fractional steps of the
/// remaining liquid, removing ice of salinity `S_i` each time.
///
/// Each step removes a fraction `f_step = 1 - (1 - f)^{1/steps}` of the remaining
/// mass. Salt conservation per step yields the same final brine salinity as the
/// single-step formula; this is a cross-check of the salt budget.
///
/// Terms: PH-10-027
pub fn residual_brine_salinity_by_steps(
    initial_salinity: Salinity,
    ice_salinity: Salinity,
    frozen_mass_fraction: f64,
    steps: usize,
) -> Result<Salinity, CryosphereError> {
    let s0 = non_negative(initial_salinity.value(), "initial salinity")?;
    let si = non_negative(ice_salinity.value(), "ice salinity")?;
    let f = finite(frozen_mass_fraction, "frozen mass fraction")?;
    if !(0.0..1.0).contains(&f) {
        return Err(CryosphereError::OutOfRange(
            "frozen mass fraction (0 <= f < 1)",
        ));
    }
    if steps == 0 {
        return Err(CryosphereError::InvalidParameter("steps"));
    }
    let remaining = (1.0 - f).powf(1.0 / steps as f64);
    let f_step = 1.0 - remaining;
    let mut s = s0;
    if f_step == 0.0 {
        return Ok(Salinity::new(s0));
    }
    for _ in 0..steps {
        s = (s - f_step * si) / remaining;
        if !s.is_finite() || s < 0.0 {
            return Err(CryosphereError::OutOfRange("sequential brine salinity"));
        }
    }
    Ok(Salinity::new(s))
}

/// Converts a frozen **mass** fraction to a frozen **volume** fraction using the ice
/// and seawater densities: `f_v = (f/ρ_i) / (f/ρ_i + (1-f)/ρ_sw)`.
///
/// Terms: PH-10-012, PH-10-027
pub fn ice_volume_fraction_from_mass_fraction(
    frozen_mass_fraction: f64,
    ice_density: Density,
    seawater_density: Density,
) -> Result<f64, CryosphereError> {
    let f = finite(frozen_mass_fraction, "frozen mass fraction")?;
    let rho_i = positive(ice_density.value(), "ice density")?;
    let rho_w = positive(seawater_density.value(), "seawater density")?;
    if !(0.0..=1.0).contains(&f) {
        return Err(CryosphereError::OutOfRange("frozen mass fraction (0..=1)"));
    }
    if f == 0.0 {
        return Ok(0.0);
    }
    if f == 1.0 {
        return Ok(1.0);
    }
    let v_i = f / rho_i;
    let v_w = (1.0 - f) / rho_w;
    Ok(v_i / (v_i + v_w))
}
