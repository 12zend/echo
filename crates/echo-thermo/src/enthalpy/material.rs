//! Phase-change material properties, supplied through a trait.
//!
//! Terms: PH-06-002, PH-06-008, PH-06-009, PH-06-018

use core::ops::{Div, Mul};

use echo_core::units::{Density, Energy, Length, Mass, Power, Temperature};

use super::table::PropertyTable;

/// Specific heat capacity, J/(kg K).
///
/// Terms: PH-06-008
pub type SpecificHeat = <Energy as Div<<Mass as Mul<Temperature>>::Output>>::Output;

/// Thermal conductivity, W/(m K).
///
/// Terms: PH-06-002
pub type ThermalConductivity = <Power as Div<<Length as Mul<Temperature>>::Output>>::Output;

/// Specific latent heat, J/kg.
///
/// Terms: PH-06-009
pub type SpecificEnergy = <Energy as Div<Mass>>::Output;

/// Material properties of one phase-change material.
///
/// The solver takes these values as input. Each implementation states its own
/// sources. Tests use [`ConstantMaterial`] with test-only constants.
///
/// Terms: PH-06-002, PH-06-008, PH-06-009, PH-06-018
pub trait PhaseMaterial {
    /// Mass density. One value for both phases (volume change is not modelled).
    fn density(&self) -> Density;
    /// Specific heat of the solid phase.
    fn specific_heat_solid(&self) -> SpecificHeat;
    /// Specific heat of the liquid phase.
    fn specific_heat_liquid(&self) -> SpecificHeat;
    /// Thermal conductivity of the solid phase.
    fn conductivity_solid(&self) -> ThermalConductivity;
    /// Thermal conductivity of the liquid phase.
    fn conductivity_liquid(&self) -> ThermalConductivity;
    /// Melting temperature at the working pressure.
    ///
    /// Terms: PH-06-018
    fn melting_temperature(&self) -> Temperature;
    /// Specific latent heat of fusion. Zero means no phase change.
    ///
    /// Terms: PH-06-009
    fn latent_heat(&self) -> SpecificEnergy;
    /// Optional tabulated enthalpies and conductivities of both phases. `None` (the default) uses
    /// the constant values above. With a table, the enthalpy, the phase relation and the
    /// conductivities come from the table, the density is still [`Self::density`], and the melting
    /// temperature is [`Self::melting_temperature`]. The latent heat is then the table difference
    /// h_l(T_m) − h_s(T_m), and the constant specific heats and conductivities are not used.
    ///
    /// Terms: PH-06-008, PH-06-009
    fn property_table(&self) -> Option<PropertyTable> {
        None
    }
}

/// A material with constant properties. Used in tests.
///
/// Terms: PH-06-008, PH-06-009
#[derive(Clone, Copy, Debug)]
pub struct ConstantMaterial {
    /// Mass density.
    pub density: Density,
    /// Solid specific heat.
    pub cp_solid: SpecificHeat,
    /// Liquid specific heat.
    pub cp_liquid: SpecificHeat,
    /// Solid conductivity.
    pub k_solid: ThermalConductivity,
    /// Liquid conductivity.
    pub k_liquid: ThermalConductivity,
    /// Melting temperature.
    pub t_melt: Temperature,
    /// Specific latent heat.
    pub latent: SpecificEnergy,
}

impl PhaseMaterial for ConstantMaterial {
    fn density(&self) -> Density {
        self.density
    }
    fn specific_heat_solid(&self) -> SpecificHeat {
        self.cp_solid
    }
    fn specific_heat_liquid(&self) -> SpecificHeat {
        self.cp_liquid
    }
    fn conductivity_solid(&self) -> ThermalConductivity {
        self.k_solid
    }
    fn conductivity_liquid(&self) -> ThermalConductivity {
        self.k_liquid
    }
    fn melting_temperature(&self) -> Temperature {
        self.t_melt
    }
    fn latent_heat(&self) -> SpecificEnergy {
        self.latent
    }
}

/// Material values in SI units, cached for the inner loops.
#[derive(Clone, Debug)]
pub(crate) struct PhaseValues {
    pub rho: f64,
    pub cs: f64,
    pub cl: f64,
    pub ks: f64,
    pub kl: f64,
    pub tm: f64,
    pub lh: f64,
    /// Tabulated properties; when present, the methods below use it instead of the constants.
    table: Option<PropertyTable>,
}

impl PhaseValues {
    pub(crate) fn from_material<M: PhaseMaterial>(m: &M) -> Self {
        Self {
            rho: m.density().value(),
            cs: m.specific_heat_solid().value(),
            cl: m.specific_heat_liquid().value(),
            ks: m.conductivity_solid().value(),
            kl: m.conductivity_liquid().value(),
            tm: m.melting_temperature().value(),
            lh: m.latent_heat().value(),
            table: m.property_table(),
        }
    }

    /// Volumetric enthalpy at the solid edge of the melting plateau, J/m³.
    fn h_solidus(&self) -> f64 {
        match &self.table {
            Some(t) => self.rho * t.h_solid(self.tm),
            None => self.rho * self.cs * self.tm,
        }
    }

    /// Volumetric enthalpy at the liquid edge of the melting plateau, J/m³.
    fn h_liquidus(&self) -> f64 {
        match &self.table {
            Some(t) => self.rho * t.h_liquid(self.tm),
            None => self.h_solidus() + self.rho * self.lh,
        }
    }

    /// Volumetric enthalpy (J/m³) from temperature (K). The reference is 0 K for the solid.
    pub(crate) fn enthalpy(&self, t: f64) -> f64 {
        match &self.table {
            Some(tab) => {
                if t <= self.tm {
                    self.rho * tab.h_solid(t)
                } else {
                    self.rho * tab.h_liquid(t)
                }
            }
            None => {
                if t <= self.tm {
                    self.rho * self.cs * t
                } else {
                    self.h_liquidus() + self.rho * self.cl * (t - self.tm)
                }
            }
        }
    }

    /// Returns (temperature K, liquid fraction, dT/dH) for enthalpy `h` (J/m³).
    pub(crate) fn state(&self, h: f64) -> (f64, f64, f64) {
        if let Some(tab) = &self.table {
            let hs = self.h_solidus();
            let hl = self.h_liquidus();
            return if h <= hs {
                let t = tab.temperature_solid(h / self.rho);
                (t, 0.0, 1.0 / (self.rho * tab.cp_solid(t)))
            } else if h < hl {
                (self.tm, (h - hs) / (hl - hs), 0.0)
            } else {
                let t = tab.temperature_liquid(h / self.rho);
                (t, 1.0, 1.0 / (self.rho * tab.cp_liquid(t)))
            };
        }
        let hs = self.h_solidus();
        let hl = self.h_liquidus();
        if h <= hs {
            (h / (self.rho * self.cs), 0.0, 1.0 / (self.rho * self.cs))
        } else if h < hl {
            (self.tm, (h - hs) / (hl - hs), 0.0)
        } else {
            (
                self.tm + (h - hl) / (self.rho * self.cl),
                1.0,
                1.0 / (self.rho * self.cl),
            )
        }
    }

    /// Conductivity of a cell at temperature `t` with liquid fraction `liquid_fraction`.
    /// Constant materials: linear in the liquid fraction. With a table: the phase conductivity
    /// at `t` for a pure phase, and the mixture of the two melting-point values in the plateau.
    pub(crate) fn conductivity(&self, t: f64, liquid_fraction: f64) -> f64 {
        match &self.table {
            Some(tab) => {
                if liquid_fraction <= 0.0 {
                    tab.k_solid(t)
                } else if liquid_fraction >= 1.0 {
                    tab.k_liquid(t)
                } else {
                    let ks = tab.k_solid(self.tm);
                    let kl = tab.k_liquid(self.tm);
                    ks * (1.0 - liquid_fraction) + kl * liquid_fraction
                }
            }
            None => self.ks * (1.0 - liquid_fraction) + self.kl * liquid_fraction,
        }
    }
}
