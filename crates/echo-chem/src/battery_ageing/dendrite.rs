//! Metal dendrite onset at the negative electrode (PH-24-005).
//!
//! Sign convention (PH-24-001): charging has `I < 0` and the negative electrode is the
//! reducing (cathodic) side. Plating starts when the negative-electrode potential `E_neg`
//! falls below the metal deposition potential `E_M` (plus the counterfactual shift
//! `chem.plating.potential.shift`).
//!
//! Under a constant current density magnitude `j` in a stagnant electrolyte, the surface
//! cation concentration reaches zero at Sand's time (Sand 1901; form as in card PH-24-005)
//!
//! ```text
//! tau = pi D (n F c_0)^2 / (4 (j (1 - t_+))^2).
//! ```
//!
//! For a finite gap `L` the concentration profile reaches a steady linear profile and
//! depletion happens only above the limiting current density
//!
//! ```text
//! j_lim = n F D c_0 / ((1 - t_+) L).
//! ```
//!
//! (The card PH-24-005 printed a factor 2 in `j_lim`; the steady linear profile
//! `D (c_0 - 0) / L` gives the form above. See the card correction noted in the report.)
//!
//! Terms: PH-24-005

use super::{
    BatteryError, BatteryResult, Concentration, CurrentDensity, Diffusivity, Length, Time, Voltage,
    non_empty_electrons, non_negative, positive,
};
use crate::electrochemistry::constants::FARADAY;

/// Sand's time `tau = pi D (n F c_0)^2 / (4 (j (1 - t_+))^2)` (s).
///
/// # Errors
///
/// `InvalidInput` for a non-positive diffusivity, concentration or current density, a
/// transference number outside `[0, 1)`, or a zero electron count.
///
/// Terms: PH-24-005
pub fn sand_time(
    diffusivity: Diffusivity,
    initial_concentration: Concentration,
    current_density: CurrentDensity,
    transference_number: f64,
    electrons: u32,
) -> BatteryResult<Time> {
    let d = positive(diffusivity.value(), "diffusivity must be > 0")?;
    let c0 = positive(
        initial_concentration.value(),
        "initial concentration must be > 0",
    )?;
    let j = positive(current_density.value(), "current density must be > 0")?;
    let n = non_empty_electrons(electrons)?;
    if !(transference_number.is_finite() && (0.0..1.0).contains(&transference_number)) {
        return Err(BatteryError::InvalidInput(
            "transference number must lie in [0, 1)",
        ));
    }
    let flux_current = j * (1.0 - transference_number);
    let numerator = std::f64::consts::PI * d * (n * FARADAY.value() * c0).powi(2);
    Ok(Time::new(numerator / (4.0 * flux_current * flux_current)))
}

/// Limiting current density of a finite gap `L`, `j_lim = n F D c_0 / ((1 - t_+) L)`
/// (A m⁻²).
///
/// # Errors
///
/// `InvalidInput` for a non-positive diffusivity, concentration or gap, a transference
/// number outside `[0, 1)`, or a zero electron count.
///
/// Terms: PH-24-005
pub fn limiting_current(
    diffusivity: Diffusivity,
    initial_concentration: Concentration,
    transference_number: f64,
    gap: Length,
    electrons: u32,
) -> BatteryResult<CurrentDensity> {
    let d = positive(diffusivity.value(), "diffusivity must be > 0")?;
    let c0 = positive(
        initial_concentration.value(),
        "initial concentration must be > 0",
    )?;
    let l = positive(gap.value(), "gap must be > 0")?;
    let n = non_empty_electrons(electrons)?;
    if !(transference_number.is_finite() && (0.0..1.0).contains(&transference_number)) {
        return Err(BatteryError::InvalidInput(
            "transference number must lie in [0, 1)",
        ));
    }
    Ok(CurrentDensity::new(
        n * FARADAY.value() * d * c0 / ((1.0 - transference_number) * l),
    ))
}

/// Whether metal plating is thermodynamically favourable: `E_neg < E_M`.
///
/// # Errors
///
/// `InvalidInput` for non-finite potentials.
///
/// Terms: PH-24-005
pub fn plating_favourable(
    electrode_potential: Voltage,
    deposition_potential: Voltage,
) -> BatteryResult<bool> {
    if !(electrode_potential.value().is_finite() && deposition_potential.value().is_finite()) {
        return Err(BatteryError::InvalidInput("potentials must be finite"));
    }
    Ok(electrode_potential.value() < deposition_potential.value())
}

/// Dendrite onset criteria (T0/T1): plating requires `E_neg < E_M`; dendritic growth
/// additionally requires `j > j_lim` and `t >= tau`.
///
/// Terms: PH-24-005
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DendriteCriterion {
    /// Metal deposition is favourable (`E_neg < E_M`).
    pub plating: bool,
    /// Current exceeds the finite-gap limiting value.
    pub above_limit: bool,
    /// Elapsed time has reached Sand's time.
    pub beyond_sand: bool,
}

impl DendriteCriterion {
    /// True when the three conditions for dendritic growth hold.
    ///
    /// Terms: PH-24-005
    #[must_use]
    pub fn dendritic(&self) -> bool {
        self.plating && self.above_limit && self.beyond_sand
    }
}

/// Evaluates the dendrite onset criteria at time `elapsed`.
///
/// # Errors
///
/// Propagates the input checks of [`sand_time`] and [`limiting_current`]; `InvalidInput`
/// for a negative elapsed time.
///
/// Terms: PH-24-005
#[allow(clippy::too_many_arguments)]
pub fn dendrite_criterion(
    electrode_potential: Voltage,
    deposition_potential: Voltage,
    current_density: CurrentDensity,
    diffusivity: Diffusivity,
    initial_concentration: Concentration,
    transference_number: f64,
    gap: Length,
    electrons: u32,
    elapsed: Time,
) -> BatteryResult<DendriteCriterion> {
    let t = non_negative(elapsed.value(), "elapsed time must be >= 0")?;
    let tau = sand_time(
        diffusivity,
        initial_concentration,
        current_density,
        transference_number,
        electrons,
    )?;
    let j_lim = limiting_current(
        diffusivity,
        initial_concentration,
        transference_number,
        gap,
        electrons,
    )?;
    Ok(DendriteCriterion {
        plating: plating_favourable(electrode_potential, deposition_potential)?,
        above_limit: current_density.value() > j_lim.value(),
        beyond_sand: t >= tau.value(),
    })
}
