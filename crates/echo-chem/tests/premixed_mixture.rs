//! Stoichiometry and flammability of methane in air.
//!
//! The expected values are computed here from the molar masses listed in the card
//! (independent of the crate's constants), and mass conservation is checked on the
//! balanced reaction equation.
//!
//! Terms: PH-12-003

use echo_chem::combustion::premixed::mixture::{
    METHANE, METHANE_IN_AIR, equivalence_ratio, fuel_molar_mass, stoichiometric_air_fuel_ratio,
};
use echo_core::units::{Mass, Quantity};

/// Molar masses in g mol⁻¹, typed in this file (not taken from the crate).
const M_CH4: f64 = 16.043;
const M_O2: f64 = 31.998;
const M_N2: f64 = 28.014;
const M_CO2: f64 = 44.009;
const M_H2O: f64 = 18.015;

#[test]
fn stoichiometric_ratio_matches_hand_value() {
    // AFR = 2 (M_O2 + 3.76 M_N2) / M_CH4 = 17.1194 (computed by hand from the molar masses above).
    let expected = 2.0 * (M_O2 + 3.76 * M_N2) / M_CH4;
    let got = stoichiometric_air_fuel_ratio(METHANE).value();
    assert!(
        (got - expected).abs() < 1e-9,
        "AFR got {got}, expected {expected}"
    );
    assert!((got - 17.1194).abs() < 1e-3, "AFR got {got}");
}

#[test]
fn mass_is_conserved_by_the_balanced_equation() {
    // CH4 + 2 (O2 + 3.76 N2) -> CO2 + 2 H2O + 7.52 N2
    let reactants = M_CH4 + 2.0 * (M_O2 + 3.76 * M_N2);
    let products = M_CO2 + 2.0 * M_H2O + 7.52 * M_N2;
    assert!(
        (reactants - products).abs() / reactants < 1e-12,
        "reactants {reactants}, products {products}"
    );
    // The crate's molar mass of methane agrees with the card value.
    let crate_m = fuel_molar_mass(METHANE).value() * 1e3;
    assert!((crate_m - M_CH4).abs() < 1e-9, "fuel molar mass {crate_m}");
}

#[test]
fn equivalence_ratio_is_mass_based() {
    let afr = 2.0 * (M_O2 + 3.76 * M_N2) / M_CH4;
    let fuel = Mass::new(1.0);
    // Stoichiometric air: phi = 1.
    let phi_st = equivalence_ratio(METHANE, fuel, Quantity::new(afr)).expect("valid masses");
    assert!(
        (phi_st.value() - 1.0).abs() < 1e-9,
        "phi {}",
        phi_st.value()
    );
    // Twice the air: lean, phi = 0.5.
    let phi_lean = equivalence_ratio(METHANE, fuel, Quantity::new(2.0 * afr)).expect("valid");
    assert!(
        (phi_lean.value() - 0.5).abs() < 1e-9,
        "phi {}",
        phi_lean.value()
    );
    // Half the air: rich, phi = 2.
    let phi_rich = equivalence_ratio(METHANE, fuel, Quantity::new(0.5 * afr)).expect("valid");
    assert!(
        (phi_rich.value() - 2.0).abs() < 1e-9,
        "phi {}",
        phi_rich.value()
    );
    // Zero or negative masses are rejected.
    assert!(equivalence_ratio(METHANE, Mass::new(0.0), Quantity::new(afr)).is_none());
}

#[test]
fn flammability_range_is_open_interval() {
    assert!(METHANE_IN_AIR.is_flammable(0.095));
    assert!(!METHANE_IN_AIR.is_flammable(0.04));
    assert!(!METHANE_IN_AIR.is_flammable(0.16));
    assert!(!METHANE_IN_AIR.is_flammable(0.05));
    assert!(!METHANE_IN_AIR.is_flammable(0.15));
}
