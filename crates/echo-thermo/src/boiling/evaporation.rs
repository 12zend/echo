//! 蒸発冷却・液滴の蒸発・湿球温度（PH-06-039）。
//!
//! - 静止空気中の球形液滴（Sh = 2、Nu = 2）の蒸発質量流束は Stefan 流れを含む
//!   拡散式 `ṁ'' = ρ_g h_m ln[(1 − Y_∞)/(1 − Y_s)]`、`h_m = D/r`。
//!   表面温度一定なら `d² = d_0² − K t`、`K = 8 D ρ_g ln[...] / ρ_l`（d² 則）。
//! - 液滴の温度は、周囲からの対流熱 `h(T_∞ − T_s)`（`h = k_g/r`）と蒸発の潜熱
//!   `ṁ'' L_v(T_s)` の差で変化する（集中熱容量）。自己無撞着な準定常温度は両者の
//!   釣り合いで決まり、半径に依存しない（Nu = Sh = 2 のため）。
//! - 湿球温度は熱・物質の相似（Lewis 数 `Le = α/D`、指数は引数）による湿り面の
//!   熱収支と質量収支の根として求める。Stefan 流れは含めない（乾湿計の式と
//!   同じ線形の質量分率差。近似の範囲は試験で確認）。
//! - 濡れた面の蒸発冷却は既存の `humid` の自然対流・物質伝達の相関式を使い、
//!   放射と対流の熱収入が蒸発の潜熱と釣り合う表面温度を解く。
//!
//! 適用範囲：水の飽和線（273.15 K 〜 647.096 K）、空気の輸送係数の範囲
//! （蒸気拡散 282 K 〜 450 K、空気の熱伝導 250 K 〜 400 K）。範囲外はエラー。
//!
//! Terms: PH-06-039

use echo_core::units::{Area, Density, Length, Pressure, Temperature, Time};

use super::{BoilingError, HeatFlux, HeatTransferCoefficient};
use crate::humid::air::{MoistAir, mass_fraction_from_vapour_pressure, moist_density};
use crate::humid::convection::churchill_chu_nusselt;
use crate::humid::transport::{
    air_dynamic_viscosity, air_thermal_conductivity, vapour_diffusivity,
};
use crate::humid::{
    AIR_HEAT_CAPACITY, GAS_CONSTANT, MOLAR_MASS_WATER, STANDARD_GRAVITY, STEFAN_BOLTZMANN,
};
use crate::water::{SpecificEnergy, SpecificHeat, phase, saturation};

/// Evaporation mass flux, kg/(m² s), positive away from the surface.
///
/// Terms: PH-06-039
pub type MassFlux<T = f64> = echo_core::units::Quantity<
    echo_core::units::Dim<
        typenum::consts::N2,
        typenum::consts::P1,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// d²-law constant, m²/s.
///
/// Terms: PH-06-039
pub type D2LawConstant<T = f64> = echo_core::units::Quantity<
    echo_core::units::Dim<
        typenum::consts::P2,
        typenum::consts::Z0,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Heat flux per surface area of a spherical droplet and its driving terms.
///
/// Terms: PH-06-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropletSurfaceFluxes {
    /// Evaporation mass flux, positive leaving the droplet, kg/(m² s).
    ///
    /// Terms: PH-06-039
    pub mass_flux: MassFlux,
    /// Convective heat flux from the ambient air into the droplet, W/m².
    ///
    /// Terms: PH-06-039
    pub convective_heat_flux: HeatFlux,
    /// Latent heat flux required by evaporation, W/m².
    ///
    /// Terms: PH-06-039
    pub latent_heat_flux: HeatFlux,
    /// Latent heat of vaporisation at the surface temperature, J/kg.
    ///
    /// Terms: PH-06-039
    pub latent_heat: SpecificEnergy,
    /// Mass-transfer coefficient `h_m = D/r`, m/s.
    ///
    /// Terms: PH-06-039
    pub mass_transfer_coefficient: echo_core::units::Velocity,
    /// Heat-transfer coefficient `h = k/r`, W/(m² K).
    ///
    /// Terms: PH-06-039
    pub heat_transfer_coefficient: HeatTransferCoefficient,
    /// Water-vapour mass fraction at the droplet surface.
    ///
    /// Terms: PH-06-039
    pub surface_mass_fraction: f64,
    /// Water-vapour mass fraction in the ambient air.
    ///
    /// Terms: PH-06-039
    pub ambient_mass_fraction: f64,
}

fn check_positive(name: &'static str, value: f64) -> Result<(), BoilingError> {
    if value.is_nan() || value <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: name,
            bound: "value > 0",
        });
    }
    Ok(())
}

fn check_air_and_temperature(
    air: &MoistAir,
    surface_temperature: Temperature,
) -> Result<(), BoilingError> {
    let ts = surface_temperature.value();
    if ts.is_nan() || ts <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "surface temperature",
            bound: "T_s > 0",
        });
    }
    if air.temperature.value() <= 0.0 || air.pressure.value() <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "ambient air state",
            bound: "T > 0 and p > 0",
        });
    }
    if air.relative_humidity < 0.0 || air.relative_humidity > 1.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "relative humidity",
            bound: "0 <= RH <= 1",
        });
    }
    Ok(())
}

/// Surface fluxes of a spherical water droplet in quiescent moist air.
///
/// The transfer coefficients use the sphere limit Nu = Sh = 2 (`h = k/r`,
/// `h_m = D/r`) with film properties at `(T_∞ + T_s)/2`. The mass flux includes
/// the Stefan correction `ln[(1 − Y_∞)/(1 − Y_s)]`.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for non-positive radius or invalid
/// states and propagates the water/humid property range errors.
///
/// Terms: PH-06-039
pub fn droplet_surface_fluxes(
    air: &MoistAir,
    surface_temperature: Temperature,
    radius: Length,
) -> Result<DropletSurfaceFluxes, BoilingError> {
    check_air_and_temperature(air, surface_temperature)?;
    let r = radius.value();
    check_positive("droplet radius", r)?;
    let ts = surface_temperature.value();
    let t_inf = air.temperature.value();
    let film = Temperature::new(0.5 * (t_inf + ts));

    let k_g = air_thermal_conductivity(film)?.value();
    let d = vapour_diffusivity(film, air.pressure)?.value();
    let e_inf = air.vapour_pressure()?.value();
    let e_s = saturation::saturation_pressure(surface_temperature)?.value();
    let p = air.pressure.value();
    if e_s >= p {
        return Err(BoilingError::OutOfRange {
            quantity: "surface vapour pressure",
            bound: "p_sat(T_s) < p",
        });
    }
    let rho_g = moist_density(film.value(), p, e_inf);
    let y_inf = mass_fraction_from_vapour_pressure(e_inf, p);
    let y_s = mass_fraction_from_vapour_pressure(e_s, p);
    if y_s >= 1.0 || y_inf >= 1.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "vapour mass fraction",
            bound: "Y < 1",
        });
    }
    let h_m = d / r;
    let h = k_g / r;
    let stefan_log = ((1.0 - y_inf) / (1.0 - y_s)).ln();
    let mass_flux = rho_g * h_m * stefan_log;
    let latent_heat = phase::vaporization_enthalpy(surface_temperature)?;
    let latent_heat_flux = mass_flux * latent_heat.value();
    let convective_heat_flux = h * (t_inf - ts);
    Ok(DropletSurfaceFluxes {
        mass_flux: MassFlux::new(mass_flux),
        convective_heat_flux: HeatFlux::new(convective_heat_flux),
        latent_heat_flux: HeatFlux::new(latent_heat_flux),
        latent_heat,
        mass_transfer_coefficient: echo_core::units::Velocity::new(h_m),
        heat_transfer_coefficient: HeatTransferCoefficient::new(h),
        surface_mass_fraction: y_s,
        ambient_mass_fraction: y_inf,
    })
}

/// Self-consistent quasi-steady temperature of an evaporating water droplet, K.
///
/// Solves `h (T_∞ − T_s) = ṁ'' L_v(T_s)` with Nu = Sh = 2 in quiescent air.
/// Because both `h` and `h_m` scale as `1/r`, the result is independent of the
/// droplet radius.
///
/// # Errors
///
/// Returns [`BoilingError::NoBracket`] if the balance does not change sign
/// between the dew point (or the triple point) and the ambient temperature,
/// and propagates property range errors.
///
/// Terms: PH-06-039
pub fn quasi_steady_droplet_temperature(air: &MoistAir) -> Result<Temperature, BoilingError> {
    let t_inf = air.temperature.value();
    let e_inf = air.vapour_pressure()?.value();
    if e_inf >= saturation::saturation_pressure(air.temperature)?.value() {
        return Ok(air.temperature);
    }
    let p_triple =
        saturation::saturation_pressure(Temperature::new(crate::water::TRIPLE_POINT_T_K))?.value();
    let lower = if e_inf > p_triple {
        let dew = saturation::saturation_temperature(Pressure::new(e_inf))?;
        dew.value().max(crate::water::TRIPLE_POINT_T_K)
    } else {
        crate::water::TRIPLE_POINT_T_K
    };
    let residual = |ts: f64| -> Result<f64, BoilingError> {
        let f = droplet_surface_fluxes(air, Temperature::new(ts), Length::new(1.0))?;
        Ok(f.convective_heat_flux.value() - f.latent_heat_flux.value())
    };
    let f_lo = residual(lower)?;
    let f_hi = residual(t_inf)?;
    if f_lo < 0.0 || f_hi > 0.0 {
        return Err(BoilingError::NoBracket {
            quantity: "quasi-steady droplet temperature",
        });
    }
    if f_hi == 0.0 {
        return Ok(Temperature::new(t_inf));
    }
    let (mut a, mut b) = (lower, t_inf);
    for _ in 0..120 {
        let m = 0.5 * (a + b);
        let fm = residual(m)?;
        if fm == 0.0 || (b - a) < 1.0e-12 {
            return Ok(Temperature::new(m));
        }
        if fm > 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    Ok(Temperature::new(0.5 * (a + b)))
}

/// d²-law constant `K` at surface temperature `surface_temperature`, m²/s.
///
/// `K = 8 D ρ_g ln[(1 − Y_∞)/(1 − Y_s)] / ρ_l`, so that for a constant surface
/// temperature `d(t)² = d_0² − K t`. Negative `K` means condensation/growth.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for non-positive liquid density and
/// propagates [`droplet_surface_fluxes`].
///
/// Terms: PH-06-039
pub fn d2_law_constant(
    air: &MoistAir,
    surface_temperature: Temperature,
    liquid_density: Density,
) -> Result<D2LawConstant, BoilingError> {
    let rho_l = liquid_density.value();
    check_positive("liquid density", rho_l)?;
    // At radius 1 m, mass_flux equals rho_g * D * ln[...].
    let flux = droplet_surface_fluxes(air, surface_temperature, Length::new(1.0))?;
    let k = 8.0 * flux.mass_flux.value() / rho_l;
    Ok(D2LawConstant::new(k))
}

/// Droplet lifetime under the d² law `4 r_0² / K = d_0² / K`, s.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] when the radius is non-positive or `K <= 0`.
///
/// Terms: PH-06-039
pub fn d2_law_lifetime(
    initial_radius: Length,
    constant: D2LawConstant,
) -> Result<Time, BoilingError> {
    let r0 = initial_radius.value();
    let k = constant.value();
    check_positive("initial radius", r0)?;
    check_positive("d²-law constant", k)?;
    Ok(Time::new(4.0 * r0 * r0 / k))
}

/// Remaining squared diameter `d_0² − K t`, m².
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] when the droplet would have fully
/// evaporated (`d² < 0`) or for negative time.
///
/// Terms: PH-06-039
pub fn squared_diameter_after(
    initial_diameter: Length,
    constant: D2LawConstant,
    time: Time,
) -> Result<Area, BoilingError> {
    let d0 = initial_diameter.value();
    let k = constant.value();
    let t = time.value();
    if d0.is_nan() || d0 <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "initial diameter",
            bound: "d0 > 0",
        });
    }
    if t.is_nan() || t < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "time",
            bound: "t >= 0",
        });
    }
    let d2 = d0 * d0 - k * t;
    if d2 < 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "squared diameter",
            bound: "d^2 >= 0 (the droplet has evaporated)",
        });
    }
    Ok(Area::new(d2))
}

/// State of an evaporating droplet with finite internal thermal inertia.
///
/// Terms: PH-06-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropletState {
    /// Droplet radius, m.
    ///
    /// Terms: PH-06-039
    pub radius: Length,
    /// Droplet temperature, K.
    ///
    /// Terms: PH-06-039
    pub temperature: Temperature,
}

/// Advances a water droplet by `steps` RK4 steps including evaporative cooling.
///
/// The lumped energy balance is
/// `ρ_l c_p,l (4/3 π r³) dT/dt = 4π r² [h(T_∞ − T) − ṁ'' L_v(T)]`,
/// and the radius follows `dr/dt = −ṁ''/ρ_l`. The mass flux is
/// [`droplet_surface_fluxes`] with the Stefan correction.
///
/// # Errors
///
/// Returns [`BoilingError::OutOfRange`] for non-positive radius, density,
/// specific heat, time step or steps, when the droplet vanishes during a step,
/// or when a property call leaves its range.
///
/// Terms: PH-06-039
pub fn evolve_droplet(
    air: &MoistAir,
    initial_radius: Length,
    initial_temperature: Temperature,
    liquid_density: Density,
    liquid_specific_heat: SpecificHeat,
    delta_t: Time,
    steps: usize,
) -> Result<DropletState, BoilingError> {
    let rho_l = liquid_density.value();
    let cp_l = liquid_specific_heat.value();
    let dt = delta_t.value();
    check_positive("initial radius", initial_radius.value())?;
    check_positive("liquid density", rho_l)?;
    check_positive("liquid specific heat", cp_l)?;
    check_positive("time step", dt)?;
    if steps == 0 {
        return Err(BoilingError::OutOfRange {
            quantity: "step count",
            bound: "steps > 0",
        });
    }
    let rates = |r: f64, t_k: f64| -> Result<(f64, f64), BoilingError> {
        if r <= 0.0 {
            return Err(BoilingError::OutOfRange {
                quantity: "droplet radius",
                bound: "r > 0",
            });
        }
        let flux = droplet_surface_fluxes(air, Temperature::new(t_k), Length::new(r))?;
        let dr_dt = -flux.mass_flux.value() / rho_l;
        let d_t = 3.0 * (flux.convective_heat_flux.value() - flux.latent_heat_flux.value())
            / (rho_l * cp_l * r);
        Ok((dr_dt, d_t))
    };
    let mut r = initial_radius.value();
    let mut t_k = initial_temperature.value();
    for _ in 0..steps {
        let (k1r, k1t) = rates(r, t_k)?;
        let (k2r, k2t) = rates(r + 0.5 * dt * k1r, t_k + 0.5 * dt * k1t)?;
        let (k3r, k3t) = rates(r + 0.5 * dt * k2r, t_k + 0.5 * dt * k2t)?;
        let (k4r, k4t) = rates(r + dt * k3r, t_k + dt * k3t)?;
        r += dt / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
        t_k += dt / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        if r <= 0.0 {
            return Err(BoilingError::OutOfRange {
                quantity: "droplet radius",
                bound: "r > 0 (droplet evaporated within the step)",
            });
        }
    }
    Ok(DropletState {
        radius: Length::new(r),
        temperature: Temperature::new(t_k),
    })
}

/// Lewis number `Le = α_g / D` of moist air at `film` temperature and `pressure`.
///
/// `α_g = k_g / (ρ_g c_p,air)` with the dry-air specific heat of `humid`.
///
/// # Errors
///
/// Propagates [`air_thermal_conductivity`], [`vapour_diffusivity`] and checks
/// the thermodynamic state.
///
/// Terms: PH-06-039
pub fn lewis_number(air: &MoistAir, film: Temperature) -> Result<f64, BoilingError> {
    let k = air_thermal_conductivity(film)?.value();
    let d = vapour_diffusivity(film, air.pressure)?.value();
    let e = air.vapour_pressure()?.value();
    let rho = moist_density(film.value(), air.pressure.value(), e);
    check_positive("air density", rho)?;
    check_positive("vapour diffusivity", d)?;
    let alpha = k / (rho * AIR_HEAT_CAPACITY);
    Ok(alpha / d)
}

/// Wet-bulb temperature of moist air from the heat/mass balance, K.
///
/// Solves
/// `c_p Le^e (T_∞ − T_w) = L_v(T_w) [Y_sat(T_w) − Y_∞]`,
/// where `Le = α_g/D` is evaluated at the film temperature `(T_∞ + T_w)/2`
/// and `e` is the supplied Lewis exponent (`2/3` for the Chilton-Colburn
/// wet-bulb relation; the caller selects it).
///
/// # Errors
///
/// Returns [`BoilingError::NoBracket`] if the balance does not change sign,
/// and propagates property range errors.
///
/// Terms: PH-06-039
pub fn wet_bulb_temperature(
    air: &MoistAir,
    lewis_exponent: f64,
) -> Result<Temperature, BoilingError> {
    if lewis_exponent.is_nan() || !lewis_exponent.is_finite() {
        return Err(BoilingError::OutOfRange {
            quantity: "Lewis exponent",
            bound: "finite",
        });
    }
    let t_inf = air.temperature.value();
    let e_inf = air.vapour_pressure()?.value();
    let e_sat_ambient = saturation::saturation_pressure(air.temperature)?.value();
    if e_inf >= e_sat_ambient {
        return Ok(air.temperature);
    }
    let p_triple =
        saturation::saturation_pressure(Temperature::new(crate::water::TRIPLE_POINT_T_K))?.value();
    let lower = if e_inf > p_triple {
        let dew = saturation::saturation_temperature(Pressure::new(e_inf))?;
        dew.value().max(crate::water::TRIPLE_POINT_T_K)
    } else {
        crate::water::TRIPLE_POINT_T_K
    };
    let residual = |tw: f64| -> Result<f64, BoilingError> {
        let film = Temperature::new(0.5 * (t_inf + tw));
        let le = lewis_number(air, film)?;
        let e_s = saturation::saturation_pressure(Temperature::new(tw))?.value();
        let y_w = mass_fraction_from_vapour_pressure(e_s, air.pressure.value());
        let y_inf = mass_fraction_from_vapour_pressure(e_inf, air.pressure.value());
        let latent = phase::vaporization_enthalpy(Temperature::new(tw))?.value();
        let lhs = AIR_HEAT_CAPACITY * le.powf(lewis_exponent) * (t_inf - tw);
        let rhs = latent * (y_w - y_inf);
        Ok(lhs - rhs)
    };
    let f_lo = residual(lower)?;
    let f_hi = residual(t_inf)?;
    if f_lo < 0.0 || f_hi > 0.0 {
        return Err(BoilingError::NoBracket {
            quantity: "wet-bulb temperature",
        });
    }
    if f_hi == 0.0 {
        return Ok(Temperature::new(t_inf));
    }
    let (mut a, mut b) = (lower, t_inf);
    for _ in 0..120 {
        let m = 0.5 * (a + b);
        let fm = residual(m)?;
        if fm == 0.0 || (b - a) < 1.0e-12 {
            return Ok(Temperature::new(m));
        }
        if fm > 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    Ok(Temperature::new(0.5 * (a + b)))
}

/// A wetted vertical plate cooled by evaporation, convection and radiation.
///
/// Terms: PH-06-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WetSurface {
    /// Plate height used for natural convection, m.
    ///
    /// Terms: PH-06-039
    pub height: Length,
    /// Hemispherical emissivity of the wet surface, 0 to 1.
    ///
    /// Terms: PH-06-039
    pub emissivity: f64,
    /// Temperature of the radiative surroundings, K.
    ///
    /// Terms: PH-06-039
    pub radiant_temperature: Temperature,
}

/// Solved steady state of a wetted surface.
///
/// Terms: PH-06-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WetSurfaceBalance {
    /// Wet surface temperature, K.
    ///
    /// Terms: PH-06-039
    pub surface_temperature: Temperature,
    /// Evaporation mass flux away from the surface, kg/(m² s).
    ///
    /// Terms: PH-06-039
    pub evaporation_flux: MassFlux,
    /// Convective heat flux from the air into the surface, W/m².
    ///
    /// Terms: PH-06-039
    pub convective_flux: HeatFlux,
    /// Net radiative heat flux into the surface, W/m².
    ///
    /// Terms: PH-06-039
    pub radiative_flux: HeatFlux,
    /// Latent heat flux removed by evaporation, W/m².
    ///
    /// Terms: PH-06-039
    pub latent_flux: HeatFlux,
    /// Energy-balance residual `convective + radiative − latent`, W/m².
    ///
    /// Terms: PH-06-039
    pub residual: HeatFlux,
}

struct WetSurfaceTerms {
    evaporation: f64,
    sensible: f64,
    radiative: f64,
    latent: f64,
}

impl WetSurfaceTerms {
    fn residual(&self) -> f64 {
        self.sensible + self.radiative - self.latent
    }
}

fn wet_surface_terms(
    air: &MoistAir,
    surface: &WetSurface,
    ts: f64,
) -> Result<WetSurfaceTerms, BoilingError> {
    if !(0.0..=1.0).contains(&surface.emissivity) || surface.emissivity.is_nan() {
        return Err(BoilingError::OutOfRange {
            quantity: "emissivity",
            bound: "0 <= epsilon <= 1",
        });
    }
    check_positive("plate height", surface.height.value())?;
    let t_inf = air.temperature.value();
    let p = air.pressure.value();
    let film = Temperature::new(0.5 * (t_inf + ts));
    let mu = air_dynamic_viscosity(film)?.value();
    let k = air_thermal_conductivity(film)?.value();
    let d = vapour_diffusivity(film, air.pressure)?.value();
    let e_inf = air.vapour_pressure()?.value();
    let e_s = saturation::saturation_pressure(Temperature::new(ts))?.value();
    if e_s >= p {
        return Err(BoilingError::OutOfRange {
            quantity: "surface vapour pressure",
            bound: "p_sat(T_s) < p",
        });
    }
    let rho_inf = air.density()?.value();
    let rho_film = moist_density(film.value(), p, e_inf);
    let y_inf = mass_fraction_from_vapour_pressure(e_inf, p);
    let y_s = mass_fraction_from_vapour_pressure(e_s, p);
    let height = surface.height.value();
    let nu = mu / rho_inf;
    let pr = mu * AIR_HEAT_CAPACITY / k;
    let sc = nu / d;
    let buoyancy_scale = if rho_film > 0.0 {
        (rho_inf - rho_film).abs().max(1.0e-12) / rho_inf
    } else {
        return Err(BoilingError::OutOfRange {
            quantity: "film density",
            bound: "rho_film > 0",
        });
    };
    let gr = STANDARD_GRAVITY * buoyancy_scale * height.powi(3) / (nu * nu);
    let nu_c = churchill_chu_nusselt(gr * pr, pr)?;
    let sh = churchill_chu_nusselt(gr * sc, sc)?;
    let h_c = nu_c * k / height;
    let h_m = sh * d / height;
    let delta_y = ((1.0 - y_inf) / (1.0 - y_s)).ln();
    // h_m * rho_film * delta_y is the evaporation mass flux (outward positive).
    let evaporation = rho_film * h_m * delta_y;
    let latent_heat = phase::vaporization_enthalpy(Temperature::new(ts))?.value();
    let t_r = surface.radiant_temperature.value();
    let radiative = surface.emissivity * STEFAN_BOLTZMANN * (t_r.powi(4) - ts.powi(4));
    Ok(WetSurfaceTerms {
        evaporation,
        sensible: h_c * (t_inf - ts),
        radiative,
        latent: evaporation * latent_heat,
    })
}

/// Solves the steady surface temperature of a wetted vertical plate.
///
/// Energy balance: `h_c (T_∞ − T_s) + ε σ_SB (T_r⁴ − T_s⁴) = ṁ'' L_v(T_s)`,
/// with `h_c` and the mass-transfer coefficient from the Churchill-Chu
/// natural-convection correlation and its heat/mass similarity (as in
/// `humid::condensation`). The bracket is `[T_∞ − 30 K, T_∞]` clamped to the
/// saturation line.
///
/// # Errors
///
/// Returns [`BoilingError::NoBracket`] if the balance has no root in the
/// bracket, and propagates property range errors.
///
/// Terms: PH-06-039
pub fn solve_wet_surface_balance(
    air: &MoistAir,
    surface: &WetSurface,
) -> Result<WetSurfaceBalance, BoilingError> {
    let t_inf = air.temperature.value();
    let e_inf = air.vapour_pressure()?.value();
    if e_inf >= saturation::saturation_pressure(air.temperature)?.value() {
        let ts = t_inf;
        let terms = wet_surface_terms(air, surface, ts)?;
        return Ok(WetSurfaceBalance {
            surface_temperature: Temperature::new(ts),
            evaporation_flux: MassFlux::new(terms.evaporation),
            convective_flux: HeatFlux::new(terms.sensible),
            radiative_flux: HeatFlux::new(terms.radiative),
            latent_flux: HeatFlux::new(terms.latent),
            residual: HeatFlux::new(terms.residual()),
        });
    }
    let lo = (t_inf - 30.0).max(crate::water::TRIPLE_POINT_T_K);
    let f_lo = wet_surface_terms(air, surface, lo)?.residual();
    let f_hi = wet_surface_terms(air, surface, t_inf)?.residual();
    if f_lo < 0.0 || f_hi > 0.0 {
        return Err(BoilingError::NoBracket {
            quantity: "wet surface temperature",
        });
    }
    let (mut a, mut b) = (lo, t_inf);
    if f_hi == 0.0 {
        a = t_inf;
        b = t_inf;
    }
    for _ in 0..160 {
        if b - a < 1.0e-12 {
            break;
        }
        let m = 0.5 * (a + b);
        let fm = wet_surface_terms(air, surface, m)?.residual();
        if fm > 0.0 {
            a = m;
        } else {
            b = m;
        }
    }
    let ts = 0.5 * (a + b);
    let terms = wet_surface_terms(air, surface, ts)?;
    Ok(WetSurfaceBalance {
        surface_temperature: Temperature::new(ts),
        evaporation_flux: MassFlux::new(terms.evaporation),
        convective_flux: HeatFlux::new(terms.sensible),
        radiative_flux: HeatFlux::new(terms.radiative),
        latent_flux: HeatFlux::new(terms.latent),
        residual: HeatFlux::new(terms.residual()),
    })
}

/// Vapour partial pressure predicted by the psychrometric equation, Pa.
///
/// `e = e_sat(T_w) − γ (T − T_w)`, with the psychrometric constant `gamma`
/// (Pa/K) supplied by the caller. Used to check [`wet_bulb_temperature`]
/// against the classical wet-and-dry-bulb relation.
///
/// Terms: PH-06-039
pub fn psychrometric_vapour_pressure(
    dry_bulb: Temperature,
    wet_bulb: Temperature,
    wet_bulb_saturation_pressure: Pressure,
    gamma: f64,
) -> Result<Pressure, BoilingError> {
    if gamma < 0.0 || gamma.is_nan() {
        return Err(BoilingError::OutOfRange {
            quantity: "psychrometric constant",
            bound: "gamma >= 0",
        });
    }
    let e = wet_bulb_saturation_pressure.value() - gamma * (dry_bulb.value() - wet_bulb.value());
    Ok(Pressure::new(e))
}

/// Psychrometric constant `γ = p M_a c_p /(M_w L_v) Le^e`, Pa/K.
///
/// `lewis_factor` is `Le^e`. `latent_heat` is evaluated by the caller at the
/// wet-bulb state.
///
/// Terms: PH-06-039
pub fn psychrometric_constant(
    pressure: Pressure,
    latent_heat: SpecificEnergy,
    lewis_factor: f64,
) -> Result<f64, BoilingError> {
    check_positive("pressure", pressure.value())?;
    check_positive("latent heat", latent_heat.value())?;
    if lewis_factor.is_nan() || lewis_factor <= 0.0 {
        return Err(BoilingError::OutOfRange {
            quantity: "Lewis factor",
            bound: "Le^e > 0",
        });
    }
    Ok(
        pressure.value() * crate::humid::MOLAR_MASS_DRY_AIR * AIR_HEAT_CAPACITY
            / (MOLAR_MASS_WATER * latent_heat.value())
            * lewis_factor,
    )
}

/// Ideal-gas vapour pressure from vapour density, Pa.
///
/// Used by tests and diagnostics: `p_v = ρ_v R T / M_w`.
///
/// Terms: PH-06-039
pub fn vapour_pressure_from_density(density: Density, temperature: Temperature) -> Pressure {
    Pressure::new(density.value() * GAS_CONSTANT * temperature.value() / MOLAR_MASS_WATER)
}
