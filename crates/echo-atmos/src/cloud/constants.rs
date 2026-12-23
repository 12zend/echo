//! Water and moist-air constants for the cloud models.
//!
//! Terms: PH-09-013, PH-09-014, PH-09-015
//!
//! Sources. A value marked `unverified` has not been checked against the source text in
//! this work; it must be confirmed before it is registered as a parameter default.
//! Values marked `exact` are defined by the SI 2019 redefinition or by the standard.

use echo_core::units::{Acceleration, Density, Dim, Dimensionless, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Surface tension (N m⁻¹ = kg s⁻²).
pub type SurfaceTension = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>>;
/// Specific energy such as the latent heat (J kg⁻¹ = m² s⁻²).
pub type SpecificEnergy = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>>;
/// Specific heat or specific gas constant (J kg⁻¹ K⁻¹).
pub type SpecificHeat = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>>;
/// Vapour diffusivity in air (m² s⁻¹).
pub type DiffusivityCoefficient = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>>;
/// Molar gas constant (J mol⁻¹ K⁻¹).
pub type MolarGasConstant = Quantity<Dim<P2, P1, N2, Z0, N1, N1, Z0>>;
/// Molar mass (kg mol⁻¹).
pub type MolarMass = Quantity<Dim<Z0, P1, Z0, Z0, Z0, N1, Z0>>;
/// Thermal conductivity (W m⁻¹ K⁻¹ = kg m s⁻³ K⁻¹).
pub type ThermalConductivity = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>>;

/// Physical constants for water, dry air and moist-air thermodynamics.
///
/// Use [`CloudConstants::reference`] for the real values. The fields are public so that
/// a counterfactual setting (for example a different surface tension) can be given
/// explicitly; the defaults stay at the real values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CloudConstants {
    /// Standard gravity, 9.80665 m s⁻² (exact by definition, CGPM 1901 / ISO 80000-3).
    pub gravity: Acceleration,
    /// Universal gas constant, 8.314 462 618 J mol⁻¹ K⁻¹ (exact, SI 2019 with N_A k_B).
    pub gas_constant: MolarGasConstant,
    /// Molar mass of water, 0.018 015 28 kg mol⁻¹ (IUPAC atomic weights; unverified).
    pub water_molar_mass: MolarMass,
    /// Molar mass of dry air, 0.028 964 7 kg mol⁻¹ (US Standard Atmosphere 1976 value;
    /// unverified against the source text).
    pub dry_air_molar_mass: MolarMass,
    /// Specific heat of dry air at constant pressure, 1004.6 J kg⁻¹ K⁻¹ (Rogers & Yau 1989;
    /// unverified).
    pub dry_air_cp: SpecificHeat,
    /// Latent heat of vaporization, 2.501 × 10⁶ J kg⁻¹ at 0 °C (IAPWS; unverified).
    /// The model holds it constant; its temperature dependence (about 2 % over 0 to 20 °C)
    /// is not included. This is a stated limit.
    pub latent_heat: SpecificEnergy,
    /// Density of liquid water, 1000 kg m⁻³ (approximately, 4 °C; unverified).
    pub liquid_density: Density,
    /// Surface tension of water against air, 0.0756 N m⁻¹ at 0 °C (unverified; the value
    /// at 20 °C is 0.0728 N m⁻¹). The temperature dependence is not included.
    pub surface_tension: SurfaceTension,
    /// Thermal conductivity of air, 0.0240 W m⁻¹ K⁻¹ near 0 °C (unverified). The
    /// temperature dependence is not included.
    pub air_thermal_conductivity: ThermalConductivity,
}

impl CloudConstants {
    /// Reference values (see the field docs for sources and what is unverified).
    #[must_use]
    pub fn reference() -> Self {
        Self {
            gravity: Acceleration::new(9.806_65),
            gas_constant: MolarGasConstant::new(8.314_462_618),
            water_molar_mass: MolarMass::new(0.018_015_28),
            dry_air_molar_mass: MolarMass::new(0.028_964_7),
            dry_air_cp: SpecificHeat::new(1004.6),
            latent_heat: SpecificEnergy::new(2.501e6),
            liquid_density: Density::new(1000.0),
            surface_tension: SurfaceTension::new(0.0756),
            air_thermal_conductivity: ThermalConductivity::new(0.0240),
        }
    }

    /// Gas constant of water vapour, R_v = R / M_w (J kg⁻¹ K⁻¹).
    #[must_use]
    pub fn vapor_gas_constant(&self) -> SpecificHeat {
        SpecificHeat::new(self.gas_constant.value() / self.water_molar_mass.value())
    }

    /// Gas constant of dry air, R_d = R / M_d (J kg⁻¹ K⁻¹).
    #[must_use]
    pub fn dry_air_gas_constant(&self) -> SpecificHeat {
        SpecificHeat::new(self.gas_constant.value() / self.dry_air_molar_mass.value())
    }

    /// Ratio of molar masses, ε = M_w / M_d (dimensionless, about 0.622).
    #[must_use]
    pub fn epsilon(&self) -> Dimensionless {
        Dimensionless::new(self.water_molar_mass.value() / self.dry_air_molar_mass.value())
    }
}

#[cfg(test)]
mod tests {
    use super::CloudConstants;

    #[test]
    fn derived_gas_constants_match_their_definitions() {
        let c = CloudConstants::reference();
        // R_v = R / M_w; the card value 461.5 is a derived check value.
        let rv = c.vapor_gas_constant().value();
        assert!((rv - 461.5).abs() < 0.1, "R_v = {rv}");
        let rd = c.dry_air_gas_constant().value();
        assert!((rd - 287.05).abs() < 0.05, "R_d = {rd}");
        assert!((c.epsilon().value() - 0.622).abs() < 1e-3);
    }
}
