//! Energy balance of reacting systems: adiabatic constant-pressure reactors and the heat of
//! neutralisation.
//!
//! For a closed system at constant pressure with no work other than `P dV`, the energy
//! balance is enthalpy conservation: `H_products(T_ad, equilibrium) = H_feed(T_0)`, where
//! `H = Σ n_i H_i°(T)` (constant `C_p` data from [`super::gibbs`]). The composition at each trial
//! temperature is the Gibbs-minimised equilibrium at `(T, P)`. The adiabatic temperature is the
//! root of `H_eq(T) − H_feed` by bisection.
//!
//! Terms: PH-11-033, PH-11-015

use echo_core::units::{AmountOfSubstance, Pressure, Temperature};

use super::gibbs::{SpeciesThermo, equilibrium};
use super::{KineticsError, KineticsResult};
use crate::electrochemistry::units::{HeatCapacity, MolarEnergy};

/// Result of an adiabatic constant-pressure reactor calculation.
///
/// Terms: PH-11-033
#[derive(Debug, Clone, PartialEq)]
pub struct AdiabaticState {
    /// Adiabatic (flame) temperature.
    pub temperature: Temperature,
    /// Equilibrium amounts at that temperature, in the species order of the input.
    pub moles: Vec<AmountOfSubstance>,
    /// Enthalpy residual `H_eq(T_ad) − H_feed` in J (should be ~0 at the root).
    pub enthalpy_residual: f64,
}

/// Total enthalpy `Σ n_i H_i°(T)` in J.
///
/// Terms: PH-11-033
#[must_use]
pub fn total_enthalpy(
    species: &[SpeciesThermo],
    moles: &[AmountOfSubstance],
    t: Temperature,
) -> f64 {
    species
        .iter()
        .zip(moles)
        .map(|(s, n)| n.value() * s.enthalpy(t).value())
        .sum()
}

/// Adiabatic constant-pressure equilibrium temperature of `feed` (at `t_feed`) with the
/// energy balance above. The search is bracketed in `[t_feed, t_max]`.
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] when the enthalpy residual has no sign change in the
/// bracket, and propagates the equilibrium solver errors.
///
/// Terms: PH-11-033
pub fn adiabatic_temperature(
    species: &[SpeciesThermo],
    elements: usize,
    feed: &[AmountOfSubstance],
    t_feed: Temperature,
    pressure: Pressure,
    t_max: Temperature,
) -> KineticsResult<AdiabaticState> {
    let h_feed = total_enthalpy(species, feed, t_feed);
    let residual_at = |t: f64| -> KineticsResult<(f64, Vec<AmountOfSubstance>)> {
        let temperature = Temperature::new(t);
        let sol = equilibrium(species, elements, feed, temperature, pressure)?;
        Ok((
            total_enthalpy(species, &sol.moles, temperature) - h_feed,
            sol.moles,
        ))
    };
    let (mut lo, mut hi) = (t_feed.value(), t_max.value());
    let (f_lo, _) = residual_at(lo)?;
    let (f_hi, _) = residual_at(hi)?;
    if !(f_lo.is_finite() && f_hi.is_finite() && f_lo * f_hi < 0.0) {
        return Err(KineticsError::InvalidInput(
            "enthalpy residual has no sign change in the bracket",
        ));
    }
    let f_lo_sign = f_lo.signum();
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let (f_mid, _) = residual_at(mid)?;
        if f_mid.signum() == f_lo_sign {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1.0e-10 * hi.max(1.0) {
            break;
        }
    }
    let t_ad = 0.5 * (lo + hi);
    let (residual, moles) = residual_at(t_ad)?;
    Ok(AdiabaticState {
        temperature: Temperature::new(t_ad),
        moles,
        enthalpy_residual: residual,
    })
}

/// Temperature rise of a heat-capacity-controlled batch when `moles` of reaction with the
/// molar enthalpy `heat_of_reaction` (negative for heat release) go to completion adiabatically:
/// `ΔT = n |ΔH| / C`. The heat capacity `C` includes the solvent and the vessel.
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] for a non-positive heat capacity or a negative amount.
///
/// Terms: PH-11-015
pub fn adiabatic_temperature_rise(
    heat_of_reaction: MolarEnergy,
    moles: AmountOfSubstance,
    heat_capacity: HeatCapacity,
) -> KineticsResult<Temperature> {
    if heat_capacity.value().is_nan() || heat_capacity.value() <= 0.0 || moles.value() < 0.0 {
        return Err(KineticsError::InvalidInput(
            "heat capacity must be positive and moles non-negative",
        ));
    }
    let heat = moles.value() * heat_of_reaction.value().abs();
    Ok(Temperature::new(heat / heat_capacity.value()))
}
