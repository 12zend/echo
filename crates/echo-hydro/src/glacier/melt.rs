//! Glacier surface melt: degree-day method and surface energy balance.
//!
//! The degree-day method (Hock, 2003, *J. Hydrol.* 282; the text is unverified here)
//! is `M = DDF * max(T_air - T_0, 0)` with `T_0` the melt threshold (273.15 K for
//! the Kelvin scale). `M` is a mass flux in kg m^-2 s^-1; the degree-day factor is
//! converted from the conventional mm w.e. K^-1 d^-1 (1 mm w.e. = 1 kg m^-2).
//!
//! The surface energy balance (Oke, 1987; unverified) is
//! `Q_m = S_net + L_net + Q_H + Q_E + Q_G`, and melt is `max(Q_m, 0) / L_f`
//! with `L_f` the latent heat of fusion passed in as an argument. Refreezing is
//! not treated in the default T1 model (card PH-10-016).
//!
//! Terms: PH-10-016

use echo_core::units::{Density, Dim, Length, Quantity, Temperature, Time, Velocity};
use typenum::{N1, N2, N3, P1, P2, Z0};

use super::GlacierError;

/// Surface mass flux `M`, units kg m^-2 s^-1 (positive loss in the melt functions).
///
/// Terms: PH-10-016
pub type MassFlux<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Heat flux `Q`, units W m^-2 = kg s^-3.
///
/// Terms: PH-10-016
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Specific latent heat, units J kg^-1 = m^2 s^-2.
///
/// Terms: PH-10-016
pub type SpecificLatentHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Degree-day factor stored in SI units (kg m^-2 K^-1 s^-1).
///
/// Terms: PH-10-016
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DegreeDayFactor(f64);

impl DegreeDayFactor {
    /// Builds a degree-day factor from mm w.e. K^-1 d^-1.
    ///
    /// 1 mm w.e. = 1 kg m^-2 and 1 d = 86400 s. Errors unless finite and non-negative.
    ///
    /// Terms: PH-10-016
    pub fn from_mm_per_kelvin_day(value: f64) -> Result<Self, GlacierError> {
        if !value.is_finite() || value < 0.0 {
            return Err(GlacierError::InvalidParameter);
        }
        Ok(Self(value / 86_400.0))
    }

    /// Builds a degree-day factor directly in SI units (kg m^-2 K^-1 s^-1).
    ///
    /// Terms: PH-10-016
    pub fn from_si(value: f64) -> Result<Self, GlacierError> {
        if !value.is_finite() || value < 0.0 {
            return Err(GlacierError::InvalidParameter);
        }
        Ok(Self(value))
    }

    /// Returns the factor in SI units (kg m^-2 K^-1 s^-1).
    ///
    /// Terms: PH-10-016
    pub fn value_si(self) -> f64 {
        self.0
    }

    /// Returns the factor in mm w.e. K^-1 d^-1.
    ///
    /// Terms: PH-10-016
    pub fn value_mm_per_kelvin_day(self) -> f64 {
        self.0 * 86_400.0
    }
}

/// Degree-day melt flux `M = DDF * max(T_air - T_0, 0)` in kg m^-2 s^-1.
///
/// The temperature difference is taken in kelvin (the same interval as in °C).
/// At or below the threshold the returned flux is exactly zero.
///
/// Terms: PH-10-016
pub fn degree_day_melt(
    ddf: DegreeDayFactor,
    air_temperature: Temperature<f64>,
    melt_threshold: Temperature<f64>,
) -> Result<MassFlux<f64>, GlacierError> {
    let air = air_temperature.value();
    let threshold = melt_threshold.value();
    if !air.is_finite() || !threshold.is_finite() {
        return Err(GlacierError::InvalidParameter);
    }
    let excess = (air - threshold).max(0.0);
    Ok(MassFlux::new(ddf.value_si() * excess))
}

/// Converts a melt mass flux to a water-equivalent thickness rate `M / rho_w`.
///
/// Terms: PH-10-016
pub fn water_equivalent_rate(
    melt: MassFlux<f64>,
    water_density: Density<f64>,
) -> Result<Velocity<f64>, GlacierError> {
    let rho = water_density.value();
    if !rho.is_finite() || rho <= 0.0 {
        return Err(GlacierError::NonPositiveDensity);
    }
    Ok(Velocity::new(melt.value() / rho))
}

/// Water-equivalent melt depth accumulated over `duration`.
///
/// Terms: PH-10-016
pub fn water_equivalent_depth(
    melt: MassFlux<f64>,
    water_density: Density<f64>,
    duration: Time<f64>,
) -> Result<Length<f64>, GlacierError> {
    if !duration.value().is_finite() || duration.value() < 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let rate = water_equivalent_rate(melt, water_density)?;
    Ok(Length::new(rate.value() * duration.value()))
}

/// Components of the glacier surface energy balance, all positive into the surface.
///
/// Terms: PH-10-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceEnergyFluxes {
    /// Net shortwave radiation `S_net`.
    pub net_shortwave: HeatFlux<f64>,
    /// Net longwave radiation `L_net`.
    pub net_longwave: HeatFlux<f64>,
    /// Sensible heat flux `Q_H`.
    pub sensible: HeatFlux<f64>,
    /// Latent heat flux `Q_E`.
    pub latent: HeatFlux<f64>,
    /// Ground (conductive) heat flux `Q_G`.
    pub ground: HeatFlux<f64>,
}

impl SurfaceEnergyFluxes {
    /// Returns the net melting energy `Q_m = S_net + L_net + Q_H + Q_E + Q_G`.
    ///
    /// May be negative (net cooling).
    ///
    /// Terms: PH-10-016
    pub fn net_heat(&self) -> HeatFlux<f64> {
        HeatFlux::new(
            self.net_shortwave.value()
                + self.net_longwave.value()
                + self.sensible.value()
                + self.latent.value()
                + self.ground.value(),
        )
    }
}

/// Energy-balance melt flux `M = max(Q_m, 0) / L_f` in kg m^-2 s^-1.
///
/// Errors if the latent heat is not strictly positive.
///
/// Terms: PH-10-016
pub fn energy_balance_melt(
    fluxes: &SurfaceEnergyFluxes,
    latent_heat: SpecificLatentHeat<f64>,
) -> Result<MassFlux<f64>, GlacierError> {
    let lf = latent_heat.value();
    if !lf.is_finite() || lf <= 0.0 {
        return Err(GlacierError::InvalidParameter);
    }
    let q = fluxes.net_heat().value();
    Ok(MassFlux::new(q.max(0.0) / lf))
}

/// Surface mass balance in ice-equivalent thickness per second.
///
/// `b = accumulation - melt / rho_ice`; positive is accumulation. `accumulation`
/// is given as an ice-equivalent velocity (m s^-1).
///
/// Terms: PH-10-016, PH-10-015
pub fn surface_mass_balance(
    accumulation: Velocity<f64>,
    melt: MassFlux<f64>,
    ice_density: Density<f64>,
) -> Result<Velocity<f64>, GlacierError> {
    let rho = ice_density.value();
    if !rho.is_finite() || rho <= 0.0 {
        return Err(GlacierError::NonPositiveDensity);
    }
    Ok(Velocity::new(accumulation.value() - melt.value() / rho))
}
