//! Water electrolysis voltage curve and heat balance (PH-24-009 T1).
//!
//! Cell reaction `H₂O → H₂ + ½ O₂` driven by a current. The anode (oxygen evolution,
//! water oxidation) carries oxidation current `+i`, and the cathode (hydrogen
//! evolution, reduction) carries `−i`, with the sign convention of the module.
//! Equation (16) of the card, with `i > 0` in the electrolysis direction:
//!
//! `V_cell(i) = E_rev + η_a(i) − η_c(−i) + i R_ohm`
//!
//! where `η_a > 0` and `η_c < 0`, so both overpotentials raise the voltage.
//!
//! Terms: PH-24-009

use super::kinetics::ButlerVolmer;
use super::units::{CurrentDensity, MolarEnergy, PowerDensity, ResistanceArea, Voltage};
use super::{ElectrochemError, ElectrochemResult};

/// Water electrolysis cell at one temperature, with the Butler–Volmer electrode kinetics.
///
/// Terms: PH-24-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Electrolyzer {
    e_rev: Voltage,
    e_tn: Voltage,
    anode: ButlerVolmer,
    cathode: ButlerVolmer,
    r_ohm: ResistanceArea,
}

impl Electrolyzer {
    /// Builds the electrolyzer.
    ///
    /// `e_rev` is the reversible voltage of `H₂O → H₂ + ½O₂` (for example `E° = 1.229 V`),
    /// and `e_tn` is the thermoneutral voltage (`E_tn = −ΔH/(nF)`, for example `1.481 V`).
    ///
    /// Terms: PH-24-009
    pub fn new(
        e_rev: Voltage,
        e_tn: Voltage,
        anode: ButlerVolmer,
        cathode: ButlerVolmer,
        r_ohm: ResistanceArea,
    ) -> ElectrochemResult<Self> {
        if !(r_ohm.value() >= 0.0 && r_ohm.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "ohmic resistance must be >= 0",
            ));
        }
        if e_tn.value().is_nan() || e_tn.value() <= e_rev.value() {
            return Err(ElectrochemError::InvalidInput(
                "thermoneutral voltage must exceed the reversible voltage",
            ));
        }
        Ok(Self {
            e_rev,
            e_tn,
            anode,
            cathode,
            r_ohm,
        })
    }

    /// Cell voltage at electrolysis current density `i` (A m⁻², `i > 0` for electrolysis).
    ///
    /// Terms: PH-24-009
    pub fn voltage(&self, i: CurrentDensity) -> ElectrochemResult<Voltage> {
        let i_val = i.value();
        let eta_a = self
            .anode
            .overpotential(CurrentDensity::new(i_val))?
            .value();
        let eta_c = self
            .cathode
            .overpotential(CurrentDensity::new(-i_val))?
            .value();
        Ok(Voltage::new(
            self.e_rev.value() + eta_a - eta_c + i_val * self.r_ohm.value(),
        ))
    }

    /// Heat generated per unit area by the cell at voltage `v` and current density `i`,
    /// `q̇ = i (V − E_tn)` (positive: exothermic; negative: the cell absorbs heat).
    ///
    /// Terms: PH-24-009
    #[must_use]
    pub fn heat_generation(&self, i: CurrentDensity, v: Voltage) -> PowerDensity {
        PowerDensity::new(i.value() * (v.value() - self.e_tn.value()))
    }

    /// Thermoneutral voltage of the cell.
    ///
    /// Terms: PH-24-009
    #[must_use]
    pub fn thermoneutral_voltage(&self) -> Voltage {
        self.e_tn
    }

    /// Reversible voltage of the cell.
    ///
    /// Terms: PH-24-009
    #[must_use]
    pub fn reversible_voltage(&self) -> Voltage {
        self.e_rev
    }
}

/// Thermoneutral voltage `E_tn = −ΔH/(nF)` for an enthalpy change `ΔH` of the cell reaction.
///
/// Terms: PH-24-009
pub fn thermoneutral_voltage(delta_h: MolarEnergy, n: u32) -> ElectrochemResult<Voltage> {
    if n == 0 {
        return Err(ElectrochemError::InvalidInput(
            "electron number must be >= 1",
        ));
    }
    if !delta_h.value().is_finite() {
        return Err(ElectrochemError::InvalidInput(
            "enthalpy change must be finite",
        ));
    }
    Ok(Voltage::new(
        -delta_h.value() / (f64::from(n) * super::constants::FARADAY.value()),
    ))
}

/// Electrical power per unit area, `P = i V`.
///
/// Terms: PH-24-009
#[must_use]
pub fn electrical_power(i: CurrentDensity, v: Voltage) -> PowerDensity {
    PowerDensity::new(i.value() * v.value())
}
