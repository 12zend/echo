//! Phase-change material properties, supplied through a trait.
//!
//! Terms: PH-06-002, PH-06-008, PH-06-009, PH-06-018

use core::ops::{Div, Mul};

use echo_core::units::{Density, Energy, Length, Mass, Power, Temperature};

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
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhaseValues {
    pub rho: f64,
    pub cs: f64,
    pub cl: f64,
    pub ks: f64,
    pub kl: f64,
    pub tm: f64,
    pub lh: f64,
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
        }
    }

    /// Volumetric enthalpy at the solid edge of the melting plateau, J/m³.
    fn h_solidus(&self) -> f64 {
        self.rho * self.cs * self.tm
    }

    /// Volumetric enthalpy at the liquid edge of the melting plateau, J/m³.
    fn h_liquidus(&self) -> f64 {
        self.h_solidus() + self.rho * self.lh
    }

    /// Volumetric enthalpy (J/m³) from temperature (K). The reference is 0 K for the solid.
    pub(crate) fn enthalpy(&self, t: f64) -> f64 {
        if t <= self.tm {
            self.rho * self.cs * t
        } else {
            self.h_liquidus() + self.rho * self.cl * (t - self.tm)
        }
    }

    /// Returns (temperature K, liquid fraction, dT/dH) for enthalpy `h` (J/m³).
    pub(crate) fn state(&self, h: f64) -> (f64, f64, f64) {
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

    /// Conductivity of a mixed cell, linear in the liquid fraction.
    pub(crate) fn conductivity(&self, liquid_fraction: f64) -> f64 {
        self.ks * (1.0 - liquid_fraction) + self.kl * liquid_fraction
    }
}
