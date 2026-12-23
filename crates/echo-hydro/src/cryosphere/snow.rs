//! Snowmelt, snow metamorphism and steady snow compaction.
//!
//! Terms: PH-10-033, PH-10-034

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature, Time, Velocity};

use super::{
    AreaPerMass, CryosphereError, DynamicViscosity, HeatFlux, MassFlux, SpecificEnergy, finite,
    non_negative, positive,
};

/// Kelvin offset of 0 °C, K (exact definition of the degree Celsius).
///
/// Terms: PH-10-033
pub const ZERO_CELSIUS_K: f64 = 273.15;

/// Molar gas constant R, J mol^-1 K^-1 (IAPWS/CODATA value 8.314 462 618 ...; the SI
/// value follows from the defined Boltzmann and Avogadro constants; digits beyond the
/// card's 8.314462618 are the exact SI product k_B N_A).
///
/// Terms: PH-10-034
pub const MOLAR_GAS_CONSTANT: f64 = 8.314_462_618_153_24;

/// Degree-day factor in mm K^-1 day^-1.
///
/// Terms: PH-10-033
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DegreeDayFactor(f64);

impl DegreeDayFactor {
    /// Creates a degree-day factor from a value in mm K^-1 day^-1.
    ///
    /// Terms: PH-10-033
    #[inline]
    pub const fn new(mm_per_k_per_day: f64) -> Self {
        Self(mm_per_k_per_day)
    }

    /// Returns the value in mm K^-1 day^-1.
    ///
    /// Terms: PH-10-033
    #[inline]
    pub fn value(self) -> f64 {
        self.0
    }
}

/// Degree-day melt for one day: `M = max(T_a - T_m, 0) * DDF`, returned as liquid
/// water equivalent depth in metres per day.
///
/// Terms: PH-10-033
pub fn degree_day_melt(
    air_temperature: Temperature,
    melt_temperature: Temperature,
    factor: DegreeDayFactor,
) -> Result<Length, CryosphereError> {
    let ta = finite(air_temperature.value(), "air temperature")?;
    let tm = finite(melt_temperature.value(), "melt temperature")?;
    let ddf = non_negative(factor.value(), "degree-day factor")?;
    let mm = (ta - tm).max(0.0) * ddf;
    // 1 mm of water equivalent = 1e-3 m of liquid water depth.
    Ok(Length::new(mm * 1e-3))
}

/// Snow surface energy balance terms, each in W m^-2.
///
/// Sign convention: positive terms add heat to the snow. `net_shortwave` is positive
/// net absorbed shortwave, `net_longwave` is net (down minus up) longwave, and the
/// turbulent and ground/rain terms are positive when they warm the snow.
///
/// Terms: PH-10-033
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowEnergyBalance {
    /// Net absorbed shortwave radiation.
    pub net_shortwave: HeatFlux,
    /// Net longwave radiation.
    pub net_longwave: HeatFlux,
    /// Sensible heat flux from the air.
    pub sensible: HeatFlux,
    /// Latent heat flux (condensation positive, evaporation negative).
    pub latent: HeatFlux,
    /// Ground heat flux into the snow.
    pub ground: HeatFlux,
    /// Heat supplied by rain.
    pub rain: HeatFlux,
}

impl SnowEnergyBalance {
    /// Net heat flux `Q = Q_sn + Q_ln + Q_h + Q_e + Q_g + Q_r`.
    ///
    /// Terms: PH-10-033
    pub fn net_flux(&self) -> HeatFlux {
        HeatFlux::new(
            self.net_shortwave.value()
                + self.net_longwave.value()
                + self.sensible.value()
                + self.latent.value()
                + self.ground.value()
                + self.rain.value(),
        )
    }

    /// Melt rate of snow at the melting point: `max(Q, 0) / (ρ_w L_f)`, as a liquid
    /// water depth rate in m s^-1.
    ///
    /// Terms: PH-10-033
    pub fn melt_rate(
        &self,
        water_density: Density,
        latent_heat: SpecificEnergy,
    ) -> Result<Velocity, CryosphereError> {
        let rho = positive(water_density.value(), "water density")?;
        let l = positive(latent_heat.value(), "latent heat")?;
        let q = finite(self.net_flux().value(), "net heat flux")?;
        Ok(Velocity::new(q.max(0.0) / (rho * l)))
    }

    /// Melt depth over `duration` at the given constant net flux.
    ///
    /// Terms: PH-10-033
    pub fn melt_over(
        &self,
        water_density: Density,
        latent_heat: SpecificEnergy,
        duration: Time,
    ) -> Result<Length, CryosphereError> {
        let dt = non_negative(duration.value(), "duration")?;
        let rate = self.melt_rate(water_density, latent_heat)?;
        Ok(Length::new(rate.value() * dt))
    }
}

/// Converts a water depth (liquid water equivalent) into the latent heat needed to
/// melt it, per unit area, in J m^-2.
///
/// Terms: PH-10-033
pub fn water_depth_latent_heat(
    water_depth: Length,
    water_density: Density,
    latent_heat: SpecificEnergy,
) -> Result<super::ArealEnergy, CryosphereError> {
    let d = non_negative(water_depth.value(), "water depth")?;
    let rho = positive(water_density.value(), "water density")?;
    let l = positive(latent_heat.value(), "latent heat")?;
    Ok(super::ArealEnergy::new(d * rho * l))
}

/// Converts a constant heat flux into a liquid-water melt depth over `duration`.
///
/// Terms: PH-10-033
pub fn melt_depth_from_flux(
    flux: HeatFlux,
    water_density: Density,
    latent_heat: SpecificEnergy,
    duration: Time,
) -> Result<Length, CryosphereError> {
    let rho = positive(water_density.value(), "water density")?;
    let l = positive(latent_heat.value(), "latent heat")?;
    let q = finite(flux.value(), "heat flux")?;
    let dt = non_negative(duration.value(), "duration")?;
    Ok(Length::new(q.max(0.0) * dt / (rho * l)))
}

/// Applies potential melt to a snow water equivalent depth.
///
/// Returns `(remaining_swe, runoff)`. Runoff is limited to the available SWE, so
/// `remaining + runoff == swe` exactly (water mass conservation).
///
/// Terms: PH-10-033
pub fn melt_snowpack(
    swe: Length,
    potential_melt: Length,
) -> Result<(Length, Length), CryosphereError> {
    let snow = non_negative(swe.value(), "snow water equivalent")?;
    let melt = non_negative(potential_melt.value(), "melt depth")?;
    let runoff = melt.min(snow);
    Ok((Length::new(snow - runoff), Length::new(runoff)))
}

/// Arrhenius rate constant `k(T) = k_0 exp(-E_a/(R T))` for isothermal snow grain
/// growth, in m^n s^-1.
///
/// `k0` has units m^n s^-1 and `activation_energy` J mol^-1; `gas_constant` is the
/// molar gas constant in J mol^-1 K^-1.
///
/// Terms: PH-10-034
pub fn arrhenius_rate_constant(
    temperature: Temperature,
    k0: f64,
    activation_energy: f64,
    gas_constant: f64,
) -> Result<f64, CryosphereError> {
    let t = positive(temperature.value(), "temperature")?;
    let k0 = finite(k0, "k0")?;
    let ea = finite(activation_energy, "activation energy")?;
    let r = positive(gas_constant, "gas constant")?;
    let k = k0 * (-ea / (r * t)).exp();
    if k.is_finite() {
        Ok(k)
    } else {
        Err(CryosphereError::OutOfRange("Arrhenius rate constant"))
    }
}

/// Isothermal grain growth `r^n - r_0^n = k t`, solved for the radius.
///
/// `exponent` n > 0, initial radius `r0 > 0`, `rate_constant` k >= 0 in m^n s^-1,
/// `time` >= 0. For k = 0 the radius is unchanged.
///
/// Terms: PH-10-034
pub fn grain_growth_radius(
    initial_radius: Length,
    time: Time,
    exponent: f64,
    rate_constant: f64,
) -> Result<Length, CryosphereError> {
    let r0 = positive(initial_radius.value(), "initial grain radius")?;
    let t = non_negative(time.value(), "time")?;
    let n = positive(exponent, "growth exponent")?;
    let k = non_negative(rate_constant, "rate constant")?;
    let rn = r0.powf(n) + k * t;
    Ok(Length::new(rn.powf(1.0 / n)))
}

/// Specific surface area of spherical grains `SSA = 3 / (ρ_ice r)` in m^2 kg^-1.
///
/// Terms: PH-10-034
pub fn specific_surface_area(
    grain_radius: Length,
    ice_density: Density,
) -> Result<AreaPerMass, CryosphereError> {
    let r = positive(grain_radius.value(), "grain radius")?;
    let rho = positive(ice_density.value(), "ice density")?;
    Ok(AreaPerMass::new(3.0 / (rho * r)))
}

/// Steady one-dimensional snow compaction under constant accumulation.
///
/// Model (derived here, with constant snow viscosity `η` as an idealisation):
/// with depth `z` measured downward from the surface, steady mass conservation gives
/// `ρ u = m` where `m` is the accumulation mass flux and `u` the downward velocity,
/// hydrostatic overburden gives `dp/dz = ρ g`, and viscous compaction gives
/// `du/dz = -p/η`. Combining these,
/// `dρ/dz = ρ^2 p / (η m)`.
/// Eliminating `z` yields `p dp = (η m g / ρ) dρ`, so with `p = 0` and `ρ = ρ_0`
/// at the surface,
/// `p(ρ) = sqrt(2 η m g ln(ρ/ρ_0))`,
/// and integrating `dz/dρ` in closed form gives
/// `z(ρ) = sqrt(η m π / (2 ρ_0^2 g)) erf(sqrt(ln(ρ/ρ_0)))`.
/// The constant-viscosity closure is a simple model, not a fit to snow data; the
/// profile is restricted to densities between the surface density and `ice_density`.
///
/// Terms: PH-10-034
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowCompaction {
    /// Accumulation mass flux `m = ρ_0 b`, kg m^-2 s^-1.
    pub accumulation_flux: MassFlux,
    /// Constant snow viscosity, Pa s.
    pub viscosity: DynamicViscosity,
    /// Density at the surface, kg m^-3.
    pub surface_density: Density,
    /// Upper density bound (density of bubble-free ice), kg m^-3.
    pub ice_density: Density,
    /// Gravitational acceleration, m s^-2.
    pub gravity: Acceleration,
}

impl SnowCompaction {
    fn z_max(&self) -> Result<f64, CryosphereError> {
        let m = positive(self.accumulation_flux.value(), "accumulation flux")?;
        let eta = positive(self.viscosity.value(), "viscosity")?;
        let rho0 = positive(self.surface_density.value(), "surface density")?;
        let g = positive(self.gravity.value(), "gravity")?;
        Ok((eta * m * std::f64::consts::PI / (2.0 * rho0 * rho0 * g)).sqrt())
    }

    fn density_ratio(&self, density: Density) -> Result<f64, CryosphereError> {
        let rho = finite(density.value(), "density")?;
        let rho0 = positive(self.surface_density.value(), "surface density")?;
        let rho_i = positive(self.ice_density.value(), "ice density")?;
        if rho_i < rho0 {
            return Err(CryosphereError::InvalidParameter(
                "ice density below surface density",
            ));
        }
        if rho < rho0 || rho > rho_i {
            return Err(CryosphereError::OutOfRange(
                "density outside surface..ice range",
            ));
        }
        Ok(rho / rho0)
    }

    /// Depth at which the steady profile reaches `density`.
    ///
    /// Terms: PH-10-034
    pub fn depth_for_density(&self, density: Density) -> Result<Length, CryosphereError> {
        let ratio = self.density_ratio(density)?;
        let zmax = self.z_max()?;
        if ratio <= 1.0 {
            return Ok(Length::new(0.0));
        }
        Ok(Length::new(zmax * erf(ratio.ln().sqrt())))
    }

    /// Overburden pressure at which the steady profile has `density`.
    ///
    /// Terms: PH-10-034
    pub fn pressure_at_density(&self, density: Density) -> Result<Pressure, CryosphereError> {
        let ratio = self.density_ratio(density)?;
        if ratio <= 1.0 {
            return Ok(Pressure::new(0.0));
        }
        let m = positive(self.accumulation_flux.value(), "accumulation flux")?;
        let eta = positive(self.viscosity.value(), "viscosity")?;
        let g = positive(self.gravity.value(), "gravity")?;
        Ok(Pressure::new(
            (2.0 * eta * m * g * ratio.ln()).max(0.0).sqrt(),
        ))
    }

    /// Steady density at `depth` below the surface.
    ///
    /// Inverts `z(ρ)` by bisection on `t = sqrt(ln(ρ/ρ_0))`. Returns an error when
    /// the depth would require a density above `ice_density`.
    ///
    /// Terms: PH-10-034
    pub fn density_at_depth(&self, depth: Length) -> Result<Density, CryosphereError> {
        let z = non_negative(depth.value(), "depth")?;
        let rho0 = positive(self.surface_density.value(), "surface density")?;
        let rho_i = positive(self.ice_density.value(), "ice density")?;
        let zmax = self.z_max()?;
        let z_limit = self.depth_for_density(Density::new(rho_i))?.value();
        if z > z_limit {
            return Err(CryosphereError::OutOfRange(
                "depth exceeds density ice_density limit",
            ));
        }
        if z == 0.0 {
            return Ok(Density::new(rho0));
        }
        let target = (z / zmax).clamp(0.0, 1.0);
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while erf(hi) < target {
            hi *= 2.0;
            if hi > 8.0 {
                return Err(CryosphereError::OutOfRange("compaction depth"));
            }
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if erf(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t = 0.5 * (lo + hi);
        let rho = rho0 * (t * t).exp();
        if rho > rho_i {
            return Err(CryosphereError::OutOfRange(
                "density above ice_density limit",
            ));
        }
        Ok(Density::new(rho))
    }

    /// Samples the steady density profile at `samples` cell centres over `depth`.
    ///
    /// Terms: PH-10-034
    pub fn density_profile(
        &self,
        depth: Length,
        samples: usize,
    ) -> Result<Vec<Density>, CryosphereError> {
        let d = positive(depth.value(), "depth")?;
        if samples == 0 {
            return Err(CryosphereError::InvalidParameter("samples"));
        }
        let dz = d / samples as f64;
        let mut out = Vec::with_capacity(samples);
        for i in 0..samples {
            out.push(self.density_at_depth(Length::new((i as f64 + 0.5) * dz))?);
        }
        Ok(out)
    }
}

/// Error function erf(x) by its Maclaurin series; accurate in double precision for the
/// range used here (x <= 4), and returns 1 for x > 4 (erfc < 1.6e-8).
fn erf(x: f64) -> f64 {
    let ax = x.abs();
    if ax > 4.0 {
        return x.signum();
    }
    let mut term = ax;
    let mut sum = ax;
    let x2 = ax * ax;
    for n in 1..200 {
        term *= -x2 / n as f64;
        let add = term / (2 * n + 1) as f64;
        sum += add;
        if add.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    let value = 2.0 / std::f64::consts::PI.sqrt() * sum;
    if x < 0.0 { -value } else { value }
}
