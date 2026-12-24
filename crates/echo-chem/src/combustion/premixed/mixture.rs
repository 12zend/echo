//! Stoichiometry, mass-based equivalence ratio and flammability of a hydrocarbon in air.
//!
//! Molar masses are from the IUPAC 2013 standard atomic weights (C 12.011, H 1.008,
//! O 15.999, N 14.007 g mol⁻¹). Unverified against the source text in this run.
//! Air is taken as 1 O₂ + 3.76 N₂ per mole of O₂ (the usual combustion convention).
//! The flammability limits of methane in air (5 vol% to 15 vol%) are from NFPA 325
//! and Coward & Jones (1952), US Bureau of Mines Bulletin 503. Unverified.
//!
//! Terms: PH-12-003

use echo_core::units::{AmountOfSubstance, Dim, Dimensionless, Mass, Quantity};
use typenum::consts::{N1, P1, Z0};

/// Molar mass, kg mol⁻¹ (mass per amount of substance).
pub type MolarMass<T = f64> = Quantity<Dim<Z0, P1, Z0, Z0, Z0, N1, Z0>, T>;

/// Molar mass of the carbon atom, kg mol⁻¹ (IUPAC 2013; unverified text).
///
/// Terms: PH-12-003
pub const MOLAR_MASS_C: MolarMass = Quantity::new(12.011e-3);
/// Molar mass of the hydrogen atom, kg mol⁻¹ (IUPAC 2013; unverified text).
///
/// Terms: PH-12-003
pub const MOLAR_MASS_H: MolarMass = Quantity::new(1.008e-3);
/// Molar mass of the oxygen atom, kg mol⁻¹ (IUPAC 2013; unverified text).
///
/// Terms: PH-12-003
pub const MOLAR_MASS_O: MolarMass = Quantity::new(15.999e-3);
/// Molar mass of the nitrogen atom, kg mol⁻¹ (IUPAC 2013; unverified text).
///
/// Terms: PH-12-003
pub const MOLAR_MASS_N: MolarMass = Quantity::new(14.007e-3);

/// Moles of N₂ per mole of O₂ in air (usual combustion convention, unverified).
///
/// Terms: PH-12-003
pub const AIR_N2_PER_O2: f64 = 3.76;

/// A hydrocarbon fuel C_x H_y, burned in air.
///
/// Terms: PH-12-003
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hydrocarbon {
    /// Number of carbon atoms x.
    pub carbon: u32,
    /// Number of hydrogen atoms y.
    pub hydrogen: u32,
}

/// Methane, CH₄.
///
/// Terms: PH-12-003
pub const METHANE: Hydrocarbon = Hydrocarbon {
    carbon: 1,
    hydrogen: 4,
};

/// Molar mass of the fuel, kg mol⁻¹.
///
/// Terms: PH-12-003
pub fn fuel_molar_mass(fuel: Hydrocarbon) -> MolarMass {
    MOLAR_MASS_C * f64::from(fuel.carbon) + MOLAR_MASS_H * f64::from(fuel.hydrogen)
}

/// Stoichiometric mass of air per unit mass of fuel, `(m_O / m_F)_st`.
///
/// Computed from the balanced reaction
/// `C_x H_y + (x + y/4)(O₂ + 3.76 N₂) → x CO₂ + (y/2) H₂O + (x + y/4)·3.76 N₂`.
///
/// Terms: PH-12-003
pub fn stoichiometric_air_fuel_ratio(fuel: Hydrocarbon) -> Dimensionless {
    let o2_moles = f64::from(fuel.carbon) + f64::from(fuel.hydrogen) / 4.0;
    let air_mass_per_o2 = MOLAR_MASS_O * 2.0 + (MOLAR_MASS_N * 2.0) * AIR_N2_PER_O2;
    let air_mass = air_mass_per_o2 * o2_moles;
    let fuel_mass = fuel_molar_mass(fuel);
    Quantity::new((air_mass / fuel_mass).value())
}

/// Mass-based equivalence ratio `φ = (m_F / m_O) / (m_F / m_O)_st`.
///
/// `air_mass` is the mass of the oxidizer (air). Returns `None` when a mass is not positive.
///
/// Terms: PH-12-003
pub fn equivalence_ratio(
    fuel: Hydrocarbon,
    fuel_mass: Mass,
    air_mass: Mass,
) -> Option<Dimensionless> {
    if fuel_mass.value() <= 0.0 || air_mass.value() <= 0.0 {
        return None;
    }
    let afr_st = stoichiometric_air_fuel_ratio(fuel).value();
    Some(Quantity::new(afr_st * fuel_mass.value() / air_mass.value()))
}

/// Flammability range of a fuel in air, as a volume fraction of fuel (0 to 1).
///
/// Terms: PH-12-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlammabilityRange {
    /// Lower flammability limit (fraction).
    pub lower: f64,
    /// Upper flammability limit (fraction).
    pub upper: f64,
}

/// Methane in air at 298 K and 0.1 MPa: 5.0 vol% to 15 vol% (unverified text).
///
/// Terms: PH-12-003
pub const METHANE_IN_AIR: FlammabilityRange = FlammabilityRange {
    lower: 0.05,
    upper: 0.15,
};

impl FlammabilityRange {
    /// Returns true when the fuel volume fraction lies strictly inside the range.
    ///
    /// Terms: PH-12-003
    pub fn is_flammable(&self, fuel_volume_fraction: f64) -> bool {
        fuel_volume_fraction > self.lower && fuel_volume_fraction < self.upper
    }
}

/// Amount of substance (mol) for a mass and a molar mass.
///
/// Terms: PH-12-003
pub fn moles_from_mass(mass: Mass, molar_mass: MolarMass) -> AmountOfSubstance {
    Quantity::new(mass.value() / molar_mass.value())
}
