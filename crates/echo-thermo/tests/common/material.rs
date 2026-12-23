//! Test-only material constructor. The values are test constants, not physical defaults.

use echo_core::units::{Density, Temperature};
use echo_thermo::enthalpy::material::SpecificEnergy;
use echo_thermo::enthalpy::{ConstantMaterial, SpecificHeat, ThermalConductivity};

/// Builds a constant material from SI values.
pub fn material(
    rho: f64,
    cp_solid: f64,
    cp_liquid: f64,
    k_solid: f64,
    k_liquid: f64,
    t_melt: f64,
    latent: f64,
) -> ConstantMaterial {
    ConstantMaterial {
        density: Density::new(rho),
        cp_solid: SpecificHeat::new(cp_solid),
        cp_liquid: SpecificHeat::new(cp_liquid),
        k_solid: ThermalConductivity::new(k_solid),
        k_liquid: ThermalConductivity::new(k_liquid),
        t_melt: Temperature::new(t_melt),
        latent: SpecificEnergy::new(latent),
    }
}
