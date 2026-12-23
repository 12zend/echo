//! H₂/O₂ fuel cell voltage–current curve with the overpotential breakdown (PH-24-008 T1).
//!
//! Cell reaction `H₂ + ½ O₂ → H₂O`. At the anode H₂ is oxidized (current density
//! `i > 0`); at the cathode O₂ is reduced (oxidation-positive current `−i`). The
//! cell voltage is
//!
//! `V(i) = E − η_a(i) − |η_c(−i; r)| − i R_ohm`, with `r = c_O₂(0)/c_O₂* = 1 − i/i_L`.
//!
//! `η_a` and `η_c` come from Butler–Volmer. The oxygen concentration at the cathode surface
//! falls with the current and enters the cathode kinetics, so `η_c` includes the concentration
//! polarization. (Adding a separate Nernst term would miss that the exchange current falls too.)
//!
//! Terms: PH-24-008

use echo_core::units::Dimensionless;

use super::kinetics::ButlerVolmer;
use super::units::{CurrentDensity, MolarEnergy, ResistanceArea, Voltage};
use super::{ElectrochemError, ElectrochemResult};

/// Parameters of the H₂/O₂ fuel cell at one operating point of temperature and pressure.
///
/// Terms: PH-24-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FuelCell {
    e_rev: Voltage,
    anode: ButlerVolmer,
    cathode: ButlerVolmer,
    r_ohm: ResistanceArea,
    i_limit: CurrentDensity,
}

impl FuelCell {
    /// Builds the fuel cell.
    ///
    /// `e_rev` is the reversible voltage (for example from
    /// `nernst::h2_o2_reversible_voltage`). `anode` is H₂ oxidation and `cathode` is O₂
    /// reduction, both written per H₂ (n = 2).
    /// `i_limit` is the gas-supply limiting current density, and `r_ohm` is the
    /// area-specific ohmic resistance.
    ///
    /// Terms: PH-24-008
    pub fn new(
        e_rev: Voltage,
        anode: ButlerVolmer,
        cathode: ButlerVolmer,
        r_ohm: ResistanceArea,
        i_limit: CurrentDensity,
    ) -> ElectrochemResult<Self> {
        if !(r_ohm.value() >= 0.0 && r_ohm.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "ohmic resistance must be >= 0",
            ));
        }
        if !(i_limit.value() > 0.0 && i_limit.value().is_finite()) {
            return Err(ElectrochemError::InvalidInput(
                "limiting current density must be > 0",
            ));
        }
        Ok(Self {
            e_rev,
            anode,
            cathode,
            r_ohm,
            i_limit,
        })
    }

    /// Cell voltage at discharge current density `i` (A m⁻², `i > 0` for the cell delivering
    /// power; the anode current is `+i`).
    ///
    /// Returns an error for a negative `i` (electrolysis, see [`super::electrolysis`]) and for `i` at
    /// or above the gas-supply limiting current.
    ///
    /// Terms: PH-24-008
    pub fn voltage(&self, i: CurrentDensity) -> ElectrochemResult<Voltage> {
        let i_val = i.value();
        if !(i_val.is_finite() && i_val >= 0.0) {
            return Err(ElectrochemError::InvalidInput(
                "discharge current density must be finite and >= 0",
            ));
        }
        let surface_o2 = 1.0 - i_val / self.i_limit.value();
        if surface_o2 <= 0.0 {
            return Err(ElectrochemError::OutsideValidity(
                "current density at or above the limiting current",
            ));
        }
        let eta_a = self.anode.overpotential(i)?.value();
        let eta_c = self
            .cathode
            .overpotential_with_surface(
                CurrentDensity::new(-i_val),
                Dimensionless::new(1.0),
                Dimensionless::new(surface_o2),
            )?
            .value();
        Ok(Voltage::new(
            self.e_rev.value() - eta_a + eta_c - i_val * self.r_ohm.value(),
        ))
    }

    /// Voltage efficiency `V / E_tn` relative to the thermoneutral voltage. At `V = E_rev`
    /// this is `ΔG/ΔH`, the thermodynamic limit.
    ///
    /// Terms: PH-24-008
    #[must_use]
    pub fn voltage_efficiency(&self, v: Voltage, thermoneutral: Voltage) -> Dimensionless {
        Dimensionless::new(v.value() / thermoneutral.value())
    }
}

/// Thermodynamic efficiency limit `ΔG/ΔH` of the cell reaction (both with the same sign).
///
/// Terms: PH-24-008
pub fn thermodynamic_efficiency_limit(
    delta_g: MolarEnergy,
    delta_h: MolarEnergy,
) -> ElectrochemResult<Dimensionless> {
    if delta_h.value() == 0.0 || !delta_h.value().is_finite() {
        return Err(ElectrochemError::InvalidInput(
            "enthalpy change must be non-zero and finite",
        ));
    }
    Ok(Dimensionless::new(delta_g.value() / delta_h.value()))
}
