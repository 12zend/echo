//! Freezing probabilities for supercooled droplets.
//!
//! The T1 model treats freezing of a droplet of volume `V` exposed to a
//! nucleation-rate coefficient `J` as a Poisson process:
//!
//! ```text
//! P(t) = 1 - exp(-J V t),    survival S(t) = exp(-J V t),
//! mean freezing time = 1 / (J V).
//! ```
//!
//! For heterogeneous freezing on surface active sites the card's form is
//! `P = 1 - exp(-n_s(T) A)`. Rate coefficients and active-site densities are
//! supplied by the caller as functions of temperature; no unverified values
//! are embedded here.
//!
//! Terms: PH-09-019, PH-09-020

use core::f64::consts::PI;

use echo_core::units::{Area, Dimensionless, Energy, Temperature, Time, Volume};

use crate::ice::error::{IceResult, finite, nonnegative, positive};
use crate::ice::units::{ActiveSiteDensity, EnergyPerTemperature, NucleationRate, SurfaceEnergy};

/// Survival probability of the Poisson freezing process at constant rate:
/// `S = exp(-J V t)`.
///
/// `nucleation_rate` is `J` in m^-3 s^-1, `volume` is the droplet volume and
/// `duration` the exposure time. All three must be non-negative; a zero rate,
/// volume or duration gives survival 1.
///
/// Terms: PH-09-019
pub fn poisson_survival(
    nucleation_rate: NucleationRate,
    volume: Volume,
    duration: Time,
) -> IceResult<Dimensionless> {
    let j = nonnegative(nucleation_rate.value(), "nucleation_rate")?;
    let v = nonnegative(volume.value(), "volume")?;
    let t = nonnegative(duration.value(), "duration")?;
    let exponent = j * v * t;
    let value = (-exponent).exp();
    if !value.is_finite() {
        return Err(crate::ice::IceError::NonFinite("poisson_survival"));
    }
    Ok(Dimensionless::new(value))
}

/// Freezing probability `P = 1 - S = 1 - exp(-J V t)`.
///
/// Terms: PH-09-019, PH-09-020
pub fn poisson_freezing_probability(
    nucleation_rate: NucleationRate,
    volume: Volume,
    duration: Time,
) -> IceResult<Dimensionless> {
    let s = poisson_survival(nucleation_rate, volume, duration)?;
    Ok(Dimensionless::new(1.0 - s.value()))
}

/// Homogeneous survival probability where the rate coefficient is a function
/// of temperature: `S = exp(-J(T) V t)`.
///
/// Terms: PH-09-019, PH-09-020
pub fn homogeneous_survival_at_temperature(
    temperature: Temperature,
    volume: Volume,
    duration: Time,
    rate_coefficient: &dyn Fn(Temperature) -> NucleationRate,
) -> IceResult<Dimensionless> {
    positive(temperature.value(), "temperature")?;
    let rate = rate_coefficient(temperature);
    poisson_survival(rate, volume, duration)
}

/// Survival probability of heterogeneous freezing on active sites of density
/// `n_s`: `S = exp(-n_s A)`, where `A` is the droplet surface area.
///
/// Terms: PH-09-019
pub fn heterogeneous_survival(
    active_site_density: ActiveSiteDensity,
    surface_area: Area,
) -> IceResult<Dimensionless> {
    let n_s = nonnegative(active_site_density.value(), "active_site_density")?;
    let a = nonnegative(surface_area.value(), "surface_area")?;
    let value = (-n_s * a).exp();
    if !value.is_finite() {
        return Err(crate::ice::IceError::NonFinite("heterogeneous_survival"));
    }
    Ok(Dimensionless::new(value))
}

/// Heterogeneous survival probability with the active-site density supplied as
/// a function of temperature: `S = exp(-n_s(T) A)`.
///
/// Terms: PH-09-019
pub fn heterogeneous_survival_at_temperature(
    temperature: Temperature,
    surface_area: Area,
    active_site_density: &dyn Fn(Temperature) -> ActiveSiteDensity,
) -> IceResult<Dimensionless> {
    positive(temperature.value(), "temperature")?;
    heterogeneous_survival(active_site_density(temperature), surface_area)
}

/// Time integration of the Poisson freezing process as a product of exact
/// step survivals.
///
/// Each equal step multiplies the survival by `exp(-J V dt)`. A product of
/// such factors equals `exp(-J V sum(dt))`, so the result is independent of the
/// number and size of time steps (up to floating-point rounding).
///
/// Terms: PH-09-019, PH-09-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreezingAccumulator {
    log_survival: f64,
}

impl Default for FreezingAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

impl FreezingAccumulator {
    /// Starts with all droplets liquid (`S = 1`).
    ///
    /// Terms: PH-09-019
    pub fn new() -> Self {
        Self { log_survival: 0.0 }
    }

    /// Advances by one interval `dt`. The update is the exact solution of
    /// `dS/dt = -J V S` on the interval, not an Euler step.
    ///
    /// Terms: PH-09-019
    pub fn advance(
        &mut self,
        nucleation_rate: NucleationRate,
        volume: Volume,
        dt: Time,
    ) -> IceResult<()> {
        let j = nonnegative(nucleation_rate.value(), "nucleation_rate")?;
        let v = nonnegative(volume.value(), "volume")?;
        let t = nonnegative(dt.value(), "dt")?;
        let increment = j * v * t;
        if !increment.is_finite() {
            return Err(crate::ice::IceError::NonFinite(
                "FreezingAccumulator::advance",
            ));
        }
        self.log_survival -= increment;
        if !self.log_survival.is_finite() {
            return Err(crate::ice::IceError::NonFinite(
                "FreezingAccumulator::advance",
            ));
        }
        Ok(())
    }

    /// Current survival probability `S(t)`.
    ///
    /// Terms: PH-09-019
    pub fn survival(&self) -> Dimensionless {
        Dimensionless::new(self.log_survival.exp())
    }

    /// Current freezing probability `1 - S(t)`.
    ///
    /// Terms: PH-09-019
    pub fn probability(&self) -> Dimensionless {
        Dimensionless::new(1.0 - self.survival().value())
    }

    /// Log of survival probability (a non-positive number).
    ///
    /// Terms: PH-09-019
    pub fn log_survival(&self) -> f64 {
        self.log_survival
    }
}

/// Classical nucleation barrier
/// `Delta G* = 16 pi sigma^3 v^2 / (3 (k_B T ln S)^2)`.
///
/// `interfacial_energy` is the liquid–ice interfacial energy (J m^-2),
/// `molecular_volume` the volume per molecule in the ice lattice (m^3),
/// `saturation_ratio` `S > 1` (for example `e_sw / e_si` for immersion
/// freezing), and `boltzmann_constant` in J K^-1. The constants are explicit
/// arguments; this module embeds no unverified value of sigma or `v`.
///
/// Terms: PH-09-019
pub fn classical_nucleation_barrier(
    interfacial_energy: SurfaceEnergy,
    molecular_volume: Volume,
    temperature: Temperature,
    saturation_ratio: Dimensionless,
    boltzmann_constant: EnergyPerTemperature,
) -> IceResult<Energy> {
    let sigma = positive(interfacial_energy.value(), "interfacial_energy")?;
    let v = positive(molecular_volume.value(), "molecular_volume")?;
    let t = positive(temperature.value(), "temperature")?;
    let s = positive(saturation_ratio.value(), "saturation_ratio")?;
    let k_b = positive(boltzmann_constant.value(), "boltzmann_constant")?;
    if s <= 1.0 {
        return Err(crate::ice::IceError::InvalidArgument(
            "saturation_ratio_must_exceed_one",
        ));
    }
    let ln_s = s.ln();
    let barrier = 16.0 * PI * sigma.powi(3) * v * v / (3.0 * (k_b * t * ln_s).powi(2));
    let barrier = finite(barrier, "classical_nucleation_barrier")?;
    Ok(Energy::new(barrier))
}

/// Arrhenius nucleation rate `J = J0 exp(-Delta G* / (k_B T))`.
///
/// `prefactor` is the frequency factor J0 (m^-3 s^-1); all values are caller
/// supplied, so an unverified J0 is never assumed by the module.
///
/// Terms: PH-09-019
pub fn classical_nucleation_rate(
    rate_prefactor: NucleationRate,
    barrier: Energy,
    temperature: Temperature,
    boltzmann_constant: EnergyPerTemperature,
) -> IceResult<NucleationRate> {
    let j0 = nonnegative(rate_prefactor.value(), "rate_prefactor")?;
    let g = nonnegative(barrier.value(), "barrier")?;
    let t = positive(temperature.value(), "temperature")?;
    let k_b = positive(boltzmann_constant.value(), "boltzmann_constant")?;
    let exponent = -g / (k_b * t);
    let value = j0 * exponent.exp();
    let value = finite(value, "classical_nucleation_rate")?;
    Ok(NucleationRate::new(value))
}
