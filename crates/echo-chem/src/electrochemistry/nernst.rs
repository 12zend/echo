//! Nernst equation and reversible (equilibrium) cell voltages.
//!
//! For the reduction `Ox + n e⁻ → Red`, `E = E° + (RT/nF) ln(a_Ox / a_Red)`.
//! Activities are replaced by concentrations or partial pressures divided by the
//! standard state (ideal dilute solution or ideal gas), as stated in each function.
//!
//! Terms: PH-24-002, PH-24-008, PH-24-009

use echo_core::units::{Pressure, Temperature};

use super::constants::{FARADAY, STANDARD_PRESSURE, thermal_voltage};
use super::units::{Concentration, MolarEnergy, Voltage};
use super::{ElectrochemError, ElectrochemResult};

/// Equilibrium voltage from the Gibbs energy of the overall cell reaction.
///
/// `E = −ΔG_rxn / (nF)`, where `ΔG_rxn` is the Gibbs energy change of the cell
/// reaction written with `n` electrons transferred. A negative `ΔG_rxn` (a
/// spontaneous reaction) gives a positive voltage. The input Gibbs energy is
/// taken as given by the caller (for example from a thermochemical table).
///
/// Terms: PH-24-008, PH-24-009
pub fn reversible_voltage_from_gibbs(delta_g: MolarEnergy, n: u32) -> ElectrochemResult<Voltage> {
    if n == 0 {
        return Err(ElectrochemError::InvalidInput(
            "electron number must be >= 1",
        ));
    }
    let dg = delta_g.value();
    if !dg.is_finite() {
        return Err(ElectrochemError::InvalidInput(
            "Gibbs energy must be finite",
        ));
    }
    Ok(Voltage::new(-dg / (f64::from(n) * FARADAY.value())))
}

/// Nernst potential of a reduction couple.
///
/// `E = E° + (RT/nF) ln(c_Ox / c_Red)`. Both concentrations must be positive.
///
/// Terms: PH-24-002
pub fn nernst_potential(
    standard_potential: Voltage,
    n: u32,
    t: Temperature,
    c_ox: Concentration,
    c_red: Concentration,
) -> ElectrochemResult<Voltage> {
    if n == 0 {
        return Err(ElectrochemError::InvalidInput(
            "electron number must be >= 1",
        ));
    }
    let (ox, red) = (c_ox.value(), c_red.value());
    if !(ox > 0.0 && red > 0.0 && ox.is_finite() && red.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "concentrations must be positive",
        ));
    }
    let rt_nf = thermal_voltage(t).value() / f64::from(n);
    Ok(Voltage::new(
        standard_potential.value() + rt_nf * (ox / red).ln(),
    ))
}

/// Equilibrium voltage of the H₂/O₂ cell at given partial pressures.
///
/// Cell reaction `H₂ + ½ O₂ → H₂O(l)`, `n = 2`, water activity taken as 1:
/// `E = E° + (RT/2F) ln( (p_H2/p°) (p_O2/p°)^{1/2} )`, with `E° = −ΔG/(2F)` from
/// the given Gibbs energy of the cell reaction.
///
/// Terms: PH-24-008
pub fn h2_o2_reversible_voltage(
    delta_g_cell_reaction: MolarEnergy,
    t: Temperature,
    p_h2: Pressure,
    p_o2: Pressure,
) -> ElectrochemResult<Voltage> {
    let e0 = reversible_voltage_from_gibbs(delta_g_cell_reaction, 2)?;
    let (h2, o2) = (p_h2.value(), p_o2.value());
    if !(h2 > 0.0 && o2 > 0.0 && h2.is_finite() && o2.is_finite()) {
        return Err(ElectrochemError::InvalidInput(
            "partial pressures must be positive",
        ));
    }
    let q_h2 = h2 / STANDARD_PRESSURE;
    let q_o2 = o2 / STANDARD_PRESSURE;
    let log_term = q_h2.ln() + 0.5 * q_o2.ln();
    let rt_2f = thermal_voltage(t).value() / 2.0;
    Ok(Voltage::new(e0.value() + rt_2f * log_term))
}
