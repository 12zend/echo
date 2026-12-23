//! Wegener–Bergeron–Findeisen mixed-phase air parcel.
//!
//! The parcel contains water vapour, liquid droplets and ice crystals per unit
//! mass of dry air. Droplets and crystals exchange vapour through the
//! capacitance growth equation; because `e_si < e_sw` below 0 °C, droplets
//! evaporate while ice grows when the parcel is near water saturation. The
//! liquid–vapour and ice–vapour latent heats and both saturation curves are
//! supplied as functions of temperature (PH-09-016, PH-09-020).
//!
//! The thermodynamic state is represented by `(q_v, q_l, q_i, T)` per unit
//! dry-air mass. Total water `q_t = q_v + q_l + q_i` is conserved exactly by
//! construction. The moist enthalpy
//!
//! ```text
//! h = c_pd (T - T_ref)
//!     + (q_v + q_l + q_i) c_w (T - T_ref)
//!     + q_v L_v(T) - q_i (L_s(T) - L_v(T))
//! ```
//!
//! is derived from liquid water enthalpy `h_l = c_w (T - T_ref)`,
//! vapour `h_v = h_l + L_v(T)` and ice `h_i = h_l - (L_s(T) - L_v(T))`, so
//! `h_v - h_l = L_v`, `h_v - h_i = L_s` and `h_l - h_i = L_s - L_v = L_f`.
//! The time integration is fourth-order Runge–Kutta for `q_v` and `q_l`
//! (with `q_i = q_t - q_v - q_l`) and projects `T` from conserved `h` at every
//! stage by a bracketed root solve. Thus total water and moist enthalpy are
//! conserved to the root tolerance regardless of the latent-heat form.
//!
//! Terms: PH-09-016, PH-09-020

use core::f64::consts::PI;

use echo_core::units::{Density, Dimensionless, Pressure, Temperature, Time};

use crate::ice::CELSIUS_ZERO_K;
use crate::ice::error::{IceError, IceResult, finite, nonnegative, positive};
use crate::ice::units::{Diffusivity, NumberPerMass, SpecificHeat, ThermalConductivity};

/// Temperature-dependent thermodynamic inputs supplied by the caller.
///
/// Every physical property that depends on temperature, and the gas constants
/// of the air, are explicit fields; no saturation curve or latent heat is
/// embedded in the module.
///
/// Terms: PH-09-016, PH-09-020
pub struct PhaseThermodynamics<'a> {
    /// Saturation vapour pressure over liquid water `e_sw(T)` (Pa).
    pub saturation_over_water: &'a dyn Fn(Temperature) -> Pressure,
    /// Saturation vapour pressure over ice `e_si(T)` (Pa).
    pub saturation_over_ice: &'a dyn Fn(Temperature) -> Pressure,
    /// Latent heat of vaporization `L_v(T)` (J kg^-1).
    pub latent_heat_vaporization: &'a dyn Fn(Temperature) -> crate::ice::units::SpecificEnergy,
    /// Latent heat of sublimation `L_s(T)` (J kg^-1).
    pub latent_heat_sublimation: &'a dyn Fn(Temperature) -> crate::ice::units::SpecificEnergy,
    /// Specific gas constant of water vapour `R_v` (J kg^-1 K^-1).
    pub vapor_gas_constant: SpecificHeat,
    /// Ratio of molar masses `M_w / M_d` (about 0.622 for moist air).
    pub water_to_dry_air_mass_ratio: Dimensionless,
    /// Specific heat of liquid water `c_w` (J kg^-1 K^-1).
    pub water_specific_heat: SpecificHeat,
    /// Specific heat of dry air at constant pressure `c_pd` (J kg^-1 K^-1).
    pub dry_air_specific_heat: SpecificHeat,
    /// Thermal conductivity of air `K` (W m^-1 K^-1).
    pub thermal_conductivity: ThermalConductivity,
    /// Diffusivity of water vapour in air `D` (m^2 s^-1).
    pub vapor_diffusivity: Diffusivity,
    /// Density of liquid water (kg m^-3), for droplet capacitance.
    pub liquid_water_density: Density,
    /// Density of ice (kg m^-3), for crystal equivalent radius.
    pub ice_density: Density,
}

impl PhaseThermodynamics<'_> {
    fn validate(&self) -> IceResult<()> {
        positive(self.vapor_gas_constant.value(), "vapor_gas_constant")?;
        positive(
            self.water_to_dry_air_mass_ratio.value(),
            "water_to_dry_air_mass_ratio",
        )?;
        positive(self.water_specific_heat.value(), "water_specific_heat")?;
        positive(self.dry_air_specific_heat.value(), "dry_air_specific_heat")?;
        positive(self.thermal_conductivity.value(), "thermal_conductivity")?;
        positive(self.vapor_diffusivity.value(), "vapor_diffusivity")?;
        positive(self.liquid_water_density.value(), "liquid_water_density")?;
        positive(self.ice_density.value(), "ice_density")?;
        Ok(())
    }

    /// Liquid-vapour and ice-vapour latent heats at `temperature`.
    fn latent_heats(&self, temperature: Temperature) -> IceResult<(f64, f64)> {
        let t = positive(temperature.value(), "temperature")?;
        let lv = (self.latent_heat_vaporization)(Temperature::new(t)).value();
        let ls = (self.latent_heat_sublimation)(Temperature::new(t)).value();
        positive(lv, "latent_heat_vaporization")?;
        positive(ls, "latent_heat_sublimation")?;
        if ls <= lv {
            return Err(IceError::InvalidArgument(
                "latent_heat_sublimation_must_exceed_vaporization",
            ));
        }
        Ok((lv, ls))
    }

    /// Saturation pressures over water and ice at `temperature`.
    fn saturation_pressures(&self, temperature: Temperature) -> IceResult<(f64, f64)> {
        let t = positive(temperature.value(), "temperature")?;
        let esw = (self.saturation_over_water)(Temperature::new(t)).value();
        let esi = (self.saturation_over_ice)(Temperature::new(t)).value();
        positive(esw, "saturation_over_water")?;
        positive(esi, "saturation_over_ice")?;
        Ok((esw, esi))
    }

    /// Wet enthalpy per unit dry-air mass (J kg^-1) for the parcel masses.
    fn wet_enthalpy(&self, t_k: f64, q_v: f64, q_l: f64, q_i: f64) -> IceResult<f64> {
        let t = positive(t_k, "temperature")?;
        nonnegative(q_v, "vapor_mass_fraction")?;
        nonnegative(q_l, "liquid_mass_fraction")?;
        nonnegative(q_i, "ice_mass_fraction")?;
        let (lv, ls) = self.latent_heats(Temperature::new(t))?;
        let c_w = self.water_specific_heat.value();
        let c_pd = self.dry_air_specific_heat.value();
        let dt = t - CELSIUS_ZERO_K;
        let h_l = c_w * dt;
        let h_v = h_l + lv;
        let h_i = h_l - (ls - lv);
        let h = c_pd * dt + q_v * h_v + q_l * h_l + q_i * h_i;
        finite(h, "wet_enthalpy")
    }
}

/// State of a mixed-phase air parcel per unit mass of dry air.
///
/// `liquid_number_per_mass` and `ice_number_per_mass` are particle number
/// densities per unit dry-air mass, while the mass fractions follow the same
/// per-dry-air normalisation. The total capacitance per mass used in the
/// growth law is reconstructed from the phase mass and number as
/// `Lambda = N * r_eq` for spherical droplets (number per mass times radius),
/// and `Lambda = f_C * N * r_eq` for ice, where `f_C = C / r_eq` is the shape
/// factor supplied by the caller (1 for a sphere; see
/// [`crate::ice::capacitance`] for spheroids).
///
/// Terms: PH-09-016, PH-09-020
#[derive(Debug, Clone, PartialEq)]
pub struct MixedPhaseParcel {
    /// Temperature (K).
    pub temperature: Temperature,
    /// Total air pressure (Pa), treated as constant during the evolution.
    pub total_pressure: Pressure,
    /// Water vapour mass per dry-air mass.
    pub vapor_mass_fraction: Dimensionless,
    /// Liquid droplet mass per dry-air mass.
    pub liquid_mass_fraction: Dimensionless,
    /// Ice crystal mass per dry-air mass.
    pub ice_mass_fraction: Dimensionless,
    /// Number of liquid droplets per dry-air mass.
    pub liquid_number_per_mass: NumberPerMass,
    /// Number of ice crystals per dry-air mass.
    pub ice_number_per_mass: NumberPerMass,
    /// Capacitance shape factor `C / r_eq` of each ice crystal (1 = sphere).
    pub ice_capacitance_factor: Dimensionless,
}

impl MixedPhaseParcel {
    /// Builds a parcel after checking the basic domains of all fields.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        temperature: Temperature,
        total_pressure: Pressure,
        vapor_mass_fraction: Dimensionless,
        liquid_mass_fraction: Dimensionless,
        ice_mass_fraction: Dimensionless,
        liquid_number_per_mass: NumberPerMass,
        ice_number_per_mass: NumberPerMass,
        ice_capacitance_factor: Dimensionless,
    ) -> IceResult<Self> {
        let parcel = Self {
            temperature,
            total_pressure,
            vapor_mass_fraction,
            liquid_mass_fraction,
            ice_mass_fraction,
            liquid_number_per_mass,
            ice_number_per_mass,
            ice_capacitance_factor,
        };
        parcel.validate()?;
        Ok(parcel)
    }

    /// Total water mass fraction `q_v + q_l + q_i`.
    ///
    /// Terms: PH-09-016
    pub fn total_water(&self) -> Dimensionless {
        Dimensionless::new(
            self.vapor_mass_fraction.value()
                + self.liquid_mass_fraction.value()
                + self.ice_mass_fraction.value(),
        )
    }

    fn validate(&self) -> IceResult<()> {
        positive(self.temperature.value(), "temperature")?;
        positive(self.total_pressure.value(), "total_pressure")?;
        let qv = nonnegative(self.vapor_mass_fraction.value(), "vapor_mass_fraction")?;
        let ql = nonnegative(self.liquid_mass_fraction.value(), "liquid_mass_fraction")?;
        let qi = nonnegative(self.ice_mass_fraction.value(), "ice_mass_fraction")?;
        if qv + ql + qi <= 0.0 {
            return Err(IceError::InvalidArgument("total_water"));
        }
        let nl = nonnegative(
            self.liquid_number_per_mass.value(),
            "liquid_number_per_mass",
        )?;
        let ni = nonnegative(self.ice_number_per_mass.value(), "ice_number_per_mass")?;
        if ql > 0.0 && nl <= 0.0 {
            return Err(IceError::InvalidArgument(
                "liquid_number_per_mass_zero_with_liquid_mass",
            ));
        }
        if qi > 0.0 && ni <= 0.0 {
            return Err(IceError::InvalidArgument(
                "ice_number_per_mass_zero_with_ice_mass",
            ));
        }
        positive(
            self.ice_capacitance_factor.value(),
            "ice_capacitance_factor",
        )?;
        Ok(())
    }
}

fn vapor_pressure_from(q_v: f64, total_pressure: f64, epsilon: f64) -> IceResult<f64> {
    let p = positive(total_pressure, "total_pressure")?;
    let qv = nonnegative(q_v, "vapor_mass_fraction")?;
    let eps = positive(epsilon, "water_to_dry_air_mass_ratio")?;
    let e = p * qv / (eps + qv);
    finite(e, "vapor_pressure")
}

fn capacitance_per_mass(
    q: f64,
    number_per_mass: f64,
    density: f64,
    shape_factor: f64,
) -> IceResult<f64> {
    let q = nonnegative(q, "mass_fraction")?;
    let n = nonnegative(number_per_mass, "number_per_mass")?;
    let rho = positive(density, "density")?;
    let f = positive(shape_factor, "shape_factor")?;
    if q == 0.0 {
        return Ok(0.0);
    }
    if n <= 0.0 {
        return Err(IceError::InvalidArgument("number_per_mass"));
    }
    let r_eq = (3.0 * q / (4.0 * PI * rho * n)).cbrt();
    finite(f * n * r_eq, "capacitance_per_mass")
}

fn growth_denominator(
    latent_heat: f64,
    temperature: f64,
    saturation_pressure: f64,
    thermal_conductivity: f64,
    vapour_diffusivity: f64,
    vapor_gas_constant: f64,
) -> IceResult<f64> {
    let heat_term = (latent_heat / (thermal_conductivity * temperature))
        * (latent_heat / (vapor_gas_constant * temperature) - 1.0);
    let vapour_term = vapor_gas_constant * temperature / (saturation_pressure * vapour_diffusivity);
    let denom = heat_term + vapour_term;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(IceError::InvalidArgument("growth_denominator"));
    }
    Ok(denom)
}

fn solve_temperature_for_enthalpy(
    target_h: f64,
    q_v: f64,
    q_l: f64,
    q_i: f64,
    guess: f64,
    thermo: &PhaseThermodynamics<'_>,
) -> IceResult<f64> {
    let enthalpy = |t: f64| thermo.wet_enthalpy(t, q_v, q_l, q_i);
    let mut step = 5.0_f64;
    let mut lo = (guess - step).max(1.0);
    let mut hi = guess + step;
    let mut h_lo = enthalpy(lo)?;
    let mut h_hi = enthalpy(hi)?;
    let mut iterations = 0;
    while h_lo > target_h {
        step *= 2.0;
        lo = (lo - step).max(1.0);
        h_lo = enthalpy(lo)?;
        if lo <= 1.0 {
            return Err(IceError::NonFinite("enthalpy_lower_bracket"));
        }
        iterations += 1;
        if iterations > 80 {
            return Err(IceError::NonFinite("enthalpy_lower_bracket"));
        }
    }
    while h_hi < target_h {
        step *= 2.0;
        hi += step;
        h_hi = enthalpy(hi)?;
        iterations += 1;
        if iterations > 80 || hi > 2000.0 {
            return Err(IceError::NonFinite("enthalpy_upper_bracket"));
        }
    }
    if h_hi <= h_lo {
        return Err(IceError::InvalidArgument(
            "wet_enthalpy_not_increasing_with_temperature",
        ));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let h_mid = enthalpy(mid)?;
        if h_mid < target_h {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1.0e-12 {
            break;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Derivatives `(dq_v/dt, dq_l/dt, T)` of the reduced state.
///
/// The temperature is obtained from the conserved enthalpy at every stage; the
/// ice mass follows from `q_i = q_t - q_v - q_l`.
fn state_derivatives(
    q_v: f64,
    q_l: f64,
    q_total: f64,
    target_h: f64,
    guess_t: f64,
    parcel: &MixedPhaseParcel,
    thermo: &PhaseThermodynamics<'_>,
) -> IceResult<(f64, f64, f64)> {
    let q_i_raw = q_total - q_v - q_l;
    if q_v < -1.0e-14 || q_l < -1.0e-14 || q_i_raw < -1.0e-14 {
        return Err(IceError::InvalidArgument("negative_phase_mass"));
    }
    let q_v = q_v.max(0.0);
    let q_l = q_l.max(0.0);
    let q_i = q_i_raw.max(0.0);

    let t = solve_temperature_for_enthalpy(target_h, q_v, q_l, q_i, guess_t, thermo)?;
    let t_q = Temperature::new(t);
    let (esw, esi) = thermo.saturation_pressures(t_q)?;
    let (lv, ls) = thermo.latent_heats(t_q)?;
    let e = vapor_pressure_from(
        q_v,
        parcel.total_pressure.value(),
        thermo.water_to_dry_air_mass_ratio.value(),
    )?;
    let k = thermo.thermal_conductivity.value();
    let d = thermo.vapor_diffusivity.value();
    let rv = thermo.vapor_gas_constant.value();
    let denom_w = growth_denominator(lv, t, esw, k, d, rv)?;
    let denom_i = growth_denominator(ls, t, esi, k, d, rv)?;
    let cap_l = capacitance_per_mass(
        q_l,
        parcel.liquid_number_per_mass.value(),
        thermo.liquid_water_density.value(),
        1.0,
    )?;
    let cap_i = capacitance_per_mass(
        q_i,
        parcel.ice_number_per_mass.value(),
        thermo.ice_density.value(),
        parcel.ice_capacitance_factor.value(),
    )?;

    let dq_l = 4.0 * PI * cap_l * (e / esw - 1.0) / denom_w;
    let dq_i = 4.0 * PI * cap_i * (e / esi - 1.0) / denom_i;
    let dq_v = -(dq_l + dq_i);
    if !dq_v.is_finite() || !dq_l.is_finite() {
        return Err(IceError::NonFinite("mixed_phase_derivative"));
    }
    Ok((dq_v, dq_l, t))
}

/// Advances a mixed-phase parcel by one RK4 step of length `dt`.
///
/// The step keeps total water exactly (subject to the RK4 update of q_v and
/// q_l with q_i reconstructed) and re-projects temperature from the conserved
/// wet enthalpy. A step that would make any phase mass negative returns
/// [`IceError::InvalidArgument`]; reduce `dt` when the evaporation timescale is
/// shorter than the step.
///
/// Terms: PH-09-016, PH-09-020
pub fn step_mixed_phase(
    parcel: &mut MixedPhaseParcel,
    dt: Time,
    thermo: &PhaseThermodynamics<'_>,
) -> IceResult<()> {
    let h = positive(dt.value(), "dt")?;
    parcel.validate()?;
    thermo.validate()?;

    let q_v0 = parcel.vapor_mass_fraction.value();
    let q_l0 = parcel.liquid_mass_fraction.value();
    let q_i0 = parcel.ice_mass_fraction.value();
    let q_total = q_v0 + q_l0 + q_i0;
    let t0 = parcel.temperature.value();
    let target_h = thermo.wet_enthalpy(t0, q_v0, q_l0, q_i0)?;

    let (k1v, k1l, _) = state_derivatives(q_v0, q_l0, q_total, target_h, t0, parcel, thermo)?;
    let (k2v, k2l, _) = state_derivatives(
        q_v0 + 0.5 * h * k1v,
        q_l0 + 0.5 * h * k1l,
        q_total,
        target_h,
        t0,
        parcel,
        thermo,
    )?;
    let (k3v, k3l, _) = state_derivatives(
        q_v0 + 0.5 * h * k2v,
        q_l0 + 0.5 * h * k2l,
        q_total,
        target_h,
        t0,
        parcel,
        thermo,
    )?;
    let (k4v, k4l, _) = state_derivatives(
        q_v0 + h * k3v,
        q_l0 + h * k3l,
        q_total,
        target_h,
        t0,
        parcel,
        thermo,
    )?;

    let q_v_new = q_v0 + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
    let q_l_new = q_l0 + h / 6.0 * (k1l + 2.0 * k2l + 2.0 * k3l + k4l);
    let q_i_new = q_total - q_v_new - q_l_new;
    if q_v_new < 0.0 || q_l_new < 0.0 || q_i_new < 0.0 {
        return Err(IceError::InvalidArgument("step_drove_phase_mass_negative"));
    }
    let t_new = solve_temperature_for_enthalpy(target_h, q_v_new, q_l_new, q_i_new, t0, thermo)?;

    parcel.temperature = Temperature::new(t_new);
    parcel.vapor_mass_fraction = Dimensionless::new(q_v_new);
    parcel.liquid_mass_fraction = Dimensionless::new(q_l_new);
    parcel.ice_mass_fraction = Dimensionless::new(q_i_new);
    Ok(())
}

/// Evolves a mixed-phase parcel over `duration` with time steps of at most `dt`.
///
/// The final step is shortened so the exact duration is reached. Total water
/// and moist enthalpy are conserved across the whole evolution.
///
/// Terms: PH-09-016, PH-09-020
pub fn evolve_mixed_phase(
    parcel: &mut MixedPhaseParcel,
    duration: Time,
    dt: Time,
    thermo: &PhaseThermodynamics<'_>,
) -> IceResult<()> {
    let total = nonnegative(duration.value(), "duration")?;
    let step = positive(dt.value(), "dt")?;
    if total == 0.0 {
        parcel.validate()?;
        thermo.validate()?;
        return Ok(());
    }
    let steps = (total / step).ceil() as usize;
    if steps == 0 || steps > 100_000_000 {
        return Err(IceError::InvalidArgument("dt"));
    }
    let h = total / steps as f64;
    for _ in 0..steps {
        step_mixed_phase(parcel, Time::new(h), thermo)?;
    }
    Ok(())
}
