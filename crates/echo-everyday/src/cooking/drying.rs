//! Surface drying of food: the constant-rate wet-bulb surface, a boiling-capped wet layer
//! with heat and water balance, and the quasi-steady receding drying front.
//!
//! Literature constants below are marked *unverified* where the source text has not been
//! checked against the value. Callers pass material data (conductivity, latent heat at the
//! surface, water content) as typed arguments.
//!
//! Terms: PH-27-009, PH-27-012

use echo_core::units::{Dim, Dimensionless, Length, Pressure, Quantity, Temperature, Time};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

use super::{CookingError, positive};

/// Mass per unit area, kg m^-2.
///
/// Terms: PH-27-009
pub type AreaDensity<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Heat flux, W m^-2.
///
/// Terms: PH-27-009
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Specific heat capacity, J kg^-1 K^-1.
///
/// Terms: PH-27-009
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Specific energy (latent heat), J kg^-1.
///
/// Terms: PH-27-009
pub type SpecificEnergy<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Specific heat of dry air at constant pressure, J kg^-1 K^-1 (about 1006).
///
/// Source: standard textbook value, unverified against a specific edition.
///
/// Terms: PH-27-012
pub const CP_DRY_AIR: f64 = 1006.0;

/// Ratio of molar masses of water and dry air, M_w / M_a (about 0.622).
///
/// Source: computed from standard atomic masses; the rounded value 0.62198 is unverified.
///
/// Terms: PH-27-012
pub const MOLAR_MASS_RATIO_WATER_AIR: f64 = 0.621_98;

/// Saturation vapour pressure of water over liquid at temperature `T`.
///
/// Magnus-type form `610.94 exp(17.625 T_c / (T_c + 243.04))` Pa (Alduchov and Eskridge, 1996,
/// J. Appl. Meteor. 35, 601). The coefficients are unverified against the source text; the
/// form is accurate to a few per cent between about 0 and 60 °C. Outside -45 to 60 °C the
/// function returns an error.
///
/// Terms: PH-27-012
pub fn saturation_vapour_pressure(temperature: Temperature) -> Result<Pressure, CookingError> {
    let tc = temperature.value() - 273.15;
    if !(-45.0..=60.0).contains(&tc) {
        return Err(CookingError::OutOfDomain {
            what: "saturation pressure outside -45 to 60 degC",
        });
    }
    Ok(Pressure::new(610.94 * (17.625 * tc / (tc + 243.04)).exp()))
}

/// Latent heat of vaporisation of water, J kg^-1, near 0 to 100 °C.
///
/// Linear fit `2.501e6 - 2361 T_c` (unverified; a common approximation, error below 1 % in
/// the range). The IAPWS-IF97 value is used by `echo-thermo`.
///
/// Terms: PH-27-009
#[must_use]
pub fn latent_heat_of_vaporisation(temperature: Temperature) -> SpecificEnergy {
    SpecificEnergy::new(2.501e6 - 2361.0 * (temperature.value() - 273.15))
}

/// Wet-bulb temperature of air from the psychrometric energy balance.
///
/// Solves `c_p (T_air - T_w) = h_fg(T_w) Le^{2/3} (ω_s(T_w) - ω_air)` for `T_w` by bisection,
/// where `ω` is the humidity ratio. This is the constant-rate-period surface temperature of
/// a wet surface exposed to the air (heat and mass transfer analogy, Lewis number `Le`).
///
/// This function is an independent implementation. It does not share code with
/// `echo-thermo` and is checked in the tests against an empirical fit.
///
/// Terms: PH-27-012, PH-27-009
pub fn wet_bulb_temperature(
    air: Temperature,
    relative_humidity: Dimensionless,
    pressure: Pressure,
    lewis_number: Dimensionless,
) -> Result<Temperature, CookingError> {
    let rh = relative_humidity.value();
    if !(rh.is_finite() && rh > 0.0 && rh < 1.0) {
        return Err(CookingError::InvalidParameter {
            name: "relative_humidity",
            value: rh,
        });
    }
    let p = positive("pressure", pressure.value())?;
    let le = positive("lewis_number", lewis_number.value())?;
    let le_factor = le.powf(2.0 / 3.0);
    let t_air = air.value();
    let e_air = rh * saturation_vapour_pressure(air)?.value();
    let omega_air = MOLAR_MASS_RATIO_WATER_AIR * e_air / (p - e_air);

    // f(T_w) > 0 at the low end and < 0 at T_air (since rh < 1), so bisection brackets the root.
    let residual = |tw: f64| -> Result<f64, CookingError> {
        let es = saturation_vapour_pressure(Temperature::new(tw))?.value();
        let omega_s = MOLAR_MASS_RATIO_WATER_AIR * es / (p - es);
        Ok(CP_DRY_AIR * (t_air - tw)
            - latent_heat_of_vaporisation(Temperature::new(tw)).value()
                * le_factor
                * (omega_s - omega_air))
    };
    // Keep the lower end inside the saturation-pressure fit (-45 degC); the residual is positive there.
    let mut lo = (t_air - 60.0).max(228.15);
    let mut hi = t_air;
    if residual(lo)? <= 0.0 {
        return Err(CookingError::OutOfDomain {
            what: "wet-bulb bracket",
        });
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if residual(mid)? > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-12 {
            break;
        }
    }
    Ok(Temperature::new(0.5 * (lo + hi)))
}

/// Surface temperature of a wet surface in the constant-rate period.
///
/// This is the wet-bulb temperature, capped at the boiling point at the ambient pressure.
/// Above the boiling point the surface cannot stay wet at that temperature.
///
/// Terms: PH-27-009, PH-27-012
pub fn constant_rate_surface_temperature(
    air: Temperature,
    relative_humidity: Dimensionless,
    pressure: Pressure,
    lewis_number: Dimensionless,
    boiling: Temperature,
) -> Result<Temperature, CookingError> {
    let tw = wet_bulb_temperature(air, relative_humidity, pressure, lewis_number)?;
    Ok(Temperature::new(tw.value().min(boiling.value())))
}

/// A wet layer of food (per unit area) with heat and water balance and a boiling cap.
///
/// Heat input `q` (W m^-2) raises the temperature of the solids and of the water. While water is
/// present, the temperature cannot exceed the boiling point; further heat goes to evaporation at
/// rate `q / L_v`. When the water is gone, the temperature rises as a dry layer.
///
/// Energy bookkeeping relative to the initial temperature `T0`: the heat input equals the
/// change in stored sensible heat plus the latent heat of the evaporated water (carrying its
/// sensible heat above `T0`). [`WetLayer::energy_residual`] reports the mismatch.
///
/// Terms: PH-27-009
#[derive(Debug, Clone, PartialEq)]
pub struct WetLayer {
    dry_mass: f64,
    dry_c: f64,
    water: f64,
    water_c: f64,
    latent: f64,
    boiling: f64,
    temperature: f64,
    t0: f64,
    evaporated: f64,
    heat_in: f64,
}

/// Parameters of a [`WetLayer`]. All values are SI and typed.
///
/// Terms: PH-27-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WetLayerParams {
    /// Dry solids per unit area.
    pub dry_mass: AreaDensity,
    /// Specific heat of the dry solids.
    pub dry_specific_heat: SpecificHeat,
    /// Water per unit area at the start.
    pub water_mass: AreaDensity,
    /// Specific heat of water.
    pub water_specific_heat: SpecificHeat,
    /// Latent heat of vaporisation at the boiling point (use the value from the water data source).
    pub latent_heat: SpecificEnergy,
    /// Boiling point at the ambient pressure (373.15 K at 101 325 Pa, standard value).
    pub boiling_temperature: Temperature,
    /// Initial temperature (also the reference for the energy bookkeeping).
    pub initial_temperature: Temperature,
}

impl WetLayer {
    /// Creates a wet layer after validating the parameters.
    ///
    /// Terms: PH-27-009
    pub fn new(params: WetLayerParams) -> Result<Self, CookingError> {
        let dry_mass = positive("dry_mass", params.dry_mass.value())?;
        let dry_c = positive("dry_specific_heat", params.dry_specific_heat.value())?;
        let water = params.water_mass.value();
        if !(water.is_finite() && water >= 0.0) {
            return Err(CookingError::InvalidParameter {
                name: "water_mass",
                value: water,
            });
        }
        let water_c = positive("water_specific_heat", params.water_specific_heat.value())?;
        let latent = positive("latent_heat", params.latent_heat.value())?;
        let boiling = positive("boiling_temperature", params.boiling_temperature.value())?;
        let t0 = positive("initial_temperature", params.initial_temperature.value())?;
        Ok(Self {
            dry_mass,
            dry_c,
            water,
            water_c,
            latent,
            boiling,
            temperature: t0,
            t0,
            evaporated: 0.0,
            heat_in: 0.0,
        })
    }

    /// Advances the layer by `dt` under a heat input `flux` (non-negative, W m^-2).
    ///
    /// Terms: PH-27-009
    pub fn step(&mut self, flux: HeatFlux, dt: Time) -> Result<(), CookingError> {
        let q_w = flux.value();
        let dt_s = dt.value();
        if !(q_w.is_finite() && q_w >= 0.0) {
            return Err(CookingError::InvalidParameter {
                name: "heat_flux",
                value: q_w,
            });
        }
        if !(dt_s.is_finite() && dt_s >= 0.0) {
            return Err(CookingError::InvalidParameter {
                name: "dt",
                value: dt_s,
            });
        }
        let mut q = q_w * dt_s;
        self.heat_in += q;
        while q > 0.0 {
            if self.water > 0.0 && self.temperature < self.boiling {
                // Sensible heating of solids and water up to the boiling point.
                let c_total = self.heat_capacity();
                let q_to_boil = c_total * (self.boiling - self.temperature);
                if q <= q_to_boil {
                    self.temperature += q / c_total;
                    q = 0.0;
                } else {
                    q -= q_to_boil;
                    self.temperature = self.boiling;
                }
            } else if self.water > 0.0 {
                // Boiling plateau: all heat goes to evaporation, limited by the water left.
                let needed = q / self.latent;
                if needed >= self.water {
                    let m = self.water;
                    q -= m * self.latent;
                    self.evaporated += m;
                    self.water = 0.0;
                } else {
                    self.water -= needed;
                    self.evaporated += needed;
                    q = 0.0;
                }
            } else {
                // Dry layer: the temperature rises with the dry heat capacity.
                self.temperature += q / (self.dry_mass * self.dry_c);
                q = 0.0;
            }
        }
        Ok(())
    }

    /// Current temperature of the layer (uniform in this lumped model).
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn temperature(&self) -> Temperature {
        Temperature::new(self.temperature)
    }

    /// Water per unit area still in the layer.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn water_mass(&self) -> AreaDensity {
        AreaDensity::new(self.water)
    }

    /// Cumulative water evaporated per unit area.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn evaporated_mass(&self) -> AreaDensity {
        AreaDensity::new(self.evaporated)
    }

    /// Cumulative heat input per unit area, J m^-2.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn heat_input(&self) -> f64 {
        self.heat_in
    }

    /// Energy bookkeeping residual, J m^-2. Zero up to rounding when the balance holds.
    ///
    /// `heat_in - [C (T - T0) + M_evap (c_w (T_b - T0) + L_v)]`, where `C` is the current heat
    /// capacity of solids and water per unit area.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn energy_residual(&self) -> f64 {
        let stored = self.heat_capacity() * (self.temperature - self.t0);
        let leaving = self.evaporated * (self.water_c * (self.boiling - self.t0) + self.latent);
        self.heat_in - (stored + leaving)
    }

    fn heat_capacity(&self) -> f64 {
        self.dry_mass * self.dry_c + self.water * self.water_c
    }
}

/// Quasi-steady receding drying front.
///
/// Behind a dry crust of thickness `s`, the heat flux `q = k ΔT / s` reaches the front and is
/// used to evaporate water of content `φ` (kg m^-3) with latent heat `L`. The front moves
/// inward at `ds/dt = q / (φ L)`. Integrating gives `s(t)² = s0² + 2 c t`, `c = k ΔT / (φ L)`.
///
/// Validity: sensible heat in the crust is small (Stefan number `c_p ΔT / L` ≪ 1) and the
/// crust is thin compared with the diffusion length `sqrt(α t)`.
///
/// Terms: PH-27-009, PH-27-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DryingFront {
    conductivity: f64,
    temperature_drop: f64,
    water_per_volume: f64,
    latent: f64,
}

impl DryingFront {
    /// Creates a front model.
    ///
    /// `conductivity` is the crust thermal conductivity (W m^-1 K^-1), `temperature_drop` is
    /// `T_surface - T_front` (K), `water_per_volume` is the water removed per unit volume (kg m^-3),
    /// and `latent` is the latent heat (J kg^-1).
    ///
    /// Terms: PH-27-009
    pub fn new(
        conductivity: f64,
        temperature_drop: f64,
        water_per_volume: f64,
        latent: SpecificEnergy,
    ) -> Result<Self, CookingError> {
        Ok(Self {
            conductivity: positive("conductivity", conductivity)?,
            temperature_drop: positive("temperature_drop", temperature_drop)?,
            water_per_volume: positive("water_per_volume", water_per_volume)?,
            latent: positive("latent", latent.value())?,
        })
    }

    /// The constant `c = k ΔT / (φ L)` in m² s^-1.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn growth_constant(&self) -> f64 {
        self.conductivity * self.temperature_drop / (self.water_per_volume * self.latent)
    }

    /// Front depth `s(t)` after time `t` from an initial depth `s0`, quasi-steady solution.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn depth(&self, s0: Length, t: Time) -> Length {
        let s = s0.value();
        Length::new((s * s + 2.0 * self.growth_constant() * t.value()).sqrt())
    }

    /// Front speed `ds/dt` at depth `s`, from the flux balance `φ L ds/dt = k ΔT / s`.
    ///
    /// Terms: PH-27-009
    #[must_use]
    pub fn speed(&self, depth: Length) -> f64 {
        self.growth_constant() / depth.value()
    }
}

/// Stefan-type front depth by classical RK4 on `ds/dt = c / s`, for convergence checks.
///
/// Returns the depth after `t` with `steps` steps.
///
/// Terms: PH-27-009
pub fn integrate_front_rk4(
    front: &DryingFront,
    s0: Length,
    t: Time,
    steps: usize,
) -> Result<Length, CookingError> {
    if steps == 0 {
        return Err(CookingError::InvalidParameter {
            name: "steps",
            value: 0.0,
        });
    }
    let s_start = positive("s0", s0.value())?;
    let c = front.growth_constant();
    let h = t.value() / steps as f64;
    let f = |s: f64| c / s;
    let mut s = s_start;
    for _ in 0..steps {
        let k1 = f(s);
        let k2 = f(s + 0.5 * h * k1);
        let k3 = f(s + 0.5 * h * k2);
        let k4 = f(s + h * k3);
        s += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    Ok(Length::new(s))
}
