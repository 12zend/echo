//! H₂/O₂ fuel cell and water electrolysis voltage curves, the heat balance across the
//! thermoneutral voltage, and Faraday's law for gas production.
//!
//! Values: ΔG_f(H₂O, l) = −237.13 kJ mol⁻¹ and ΔH_f(H₂O, l) = −285.83 kJ mol⁻¹ are the
//! values quoted by the card (unverified against the thermochemical table text).
//! All kinetic parameters (i₀, α, R_ohm, i_L) are 試験用.
//!
//! Terms: PH-24-008, PH-24-009

use echo_chem::electrochemistry::constants::{FARADAY, REFERENCE_TEMPERATURE, STANDARD_PRESSURE};
use echo_chem::electrochemistry::electrolysis::{Electrolyzer, thermoneutral_voltage};
use echo_chem::electrochemistry::faraday::{ideal_gas_volume, molar_rate, moles_from_charge};
use echo_chem::electrochemistry::fuel_cell::{FuelCell, thermodynamic_efficiency_limit};
use echo_chem::electrochemistry::kinetics::ButlerVolmer;
use echo_chem::electrochemistry::nernst::{
    h2_o2_reversible_voltage, reversible_voltage_from_gibbs,
};
use echo_chem::electrochemistry::units::{CurrentDensity, MolarEnergy, ResistanceArea, Voltage};
use echo_core::units::{
    AmountOfSubstance, Dimensionless, ElectricCharge, ElectricCurrent, Pressure, Temperature,
};

/// 試験用 ΔG_f(H₂O, l) at 298.15 K (unverified).
const DELTA_G: f64 = -237_130.0;
/// 試験用 ΔH_f(H₂O, l) at 298.15 K (unverified).
const DELTA_H: f64 = -285_830.0;

fn t() -> Temperature {
    REFERENCE_TEMPERATURE
}

fn e_rev() -> Voltage {
    h2_o2_reversible_voltage(
        MolarEnergy::new(DELTA_G),
        t(),
        Pressure::new(STANDARD_PRESSURE),
        Pressure::new(STANDARD_PRESSURE),
    )
    .expect("valid")
}

fn fuel_cell() -> FuelCell {
    // 試験用: anode H₂ oxidation (α 0.3/0.7), cathode O₂ reduction (α 0.6/0.4), asymmetric.
    let anode = ButlerVolmer::new(CurrentDensity::new(10.0), 0.3, 0.7, 2, t()).expect("valid");
    let cathode = ButlerVolmer::new(CurrentDensity::new(0.1), 0.6, 0.4, 2, t()).expect("valid");
    FuelCell::new(
        e_rev(),
        anode,
        cathode,
        ResistanceArea::new(1.0e-4),
        CurrentDensity::new(1.0e4),
    )
    .expect("valid")
}

fn electrolyzer() -> Electrolyzer {
    // 試験用: anode O₂ evolution (α 0.5/0.5, i₀ 1e-2), cathode H₂ evolution (α 0.4/0.6, i₀ 10).
    let anode = ButlerVolmer::new(CurrentDensity::new(1.0e-2), 0.5, 0.5, 2, t()).expect("valid");
    let cathode = ButlerVolmer::new(CurrentDensity::new(10.0), 0.4, 0.6, 2, t()).expect("valid");
    let e_tn = thermoneutral_voltage(MolarEnergy::new(DELTA_H), 2).expect("valid");
    Electrolyzer::new(e_rev(), e_tn, anode, cathode, ResistanceArea::new(1.0e-4)).expect("valid")
}

/// Reversible voltage: E = −ΔG/(2F) ≈ 1.2288 V, and the thermoneutral voltage ≈ 1.4812 V.
#[test]
fn reversible_and_thermoneutral_voltages_match_thermodynamic_values() {
    let e0 = reversible_voltage_from_gibbs(MolarEnergy::new(DELTA_G), 2)
        .expect("n=2")
        .value();
    assert!((e0 - 1.2288).abs() < 1.0e-4, "E° = {e0}");
    let e_tn = thermoneutral_voltage(MolarEnergy::new(DELTA_H), 2)
        .expect("valid")
        .value();
    assert!((e_tn - 1.4812).abs() < 1.0e-4, "E_tn = {e_tn}");
}

/// Fuel cell: V(0) = E_rev, and the voltage falls monotonically with current.
#[test]
fn fuel_cell_voltage_starts_at_reversible_and_falls_monotonically() {
    let fc = fuel_cell();
    let v0 = fc.voltage(CurrentDensity::new(0.0)).expect("valid").value();
    assert!((v0 - e_rev().value()).abs() < 1.0e-9, "V(0) = {v0}");
    let mut last = v0;
    for &i in &[1.0_f64, 10.0, 100.0, 1000.0, 5000.0, 9000.0] {
        let v = fc.voltage(CurrentDensity::new(i)).expect("valid").value();
        assert!(v < last, "V({i}) = {v} not below {last}");
        last = v;
    }
}

/// Small-current slope equals −(R_ct,anode + R_ct,cathode + R_ohm). The concentration
/// term is zero to first order at i → 0, so the slope isolates the linear resistances.
#[test]
fn fuel_cell_small_current_slope_is_charge_transfer_plus_ohmic_resistance() {
    let fc = fuel_cell();
    let anode = ButlerVolmer::new(CurrentDensity::new(10.0), 0.3, 0.7, 2, t()).expect("valid");
    let cathode = ButlerVolmer::new(CurrentDensity::new(0.1), 0.6, 0.4, 2, t()).expect("valid");
    let expected = anode.charge_transfer_resistance().value()
        + cathode.charge_transfer_resistance().value()
        + 1.0e-4;
    let h = 1.0e-6;
    let v0 = fc.voltage(CurrentDensity::new(0.0)).expect("valid").value();
    // One-sided slope at a tiny current; the concentration term is O(i/i_L) and negligible.
    let v_p = fc.voltage(CurrentDensity::new(h)).expect("valid").value();
    let slope = (v_p - v0) / h;
    assert!(
        ((-slope - expected) / expected).abs() < 2.0e-3,
        "slope {slope} expected {}",
        -expected
    );
}

/// Limiting current: at or above i_L the model refuses to give a voltage.
#[test]
fn fuel_cell_refuses_current_at_or_above_the_limit() {
    let fc = fuel_cell();
    assert!(fc.voltage(CurrentDensity::new(1.0e4)).is_err());
    assert!(fc.voltage(CurrentDensity::new(2.0e4)).is_err());
}

/// Efficiency limit ΔG/ΔH = 0.8297 (card: 0.830), equal to V_rev/E_tn at the reversible point.
#[test]
fn efficiency_limit_equals_reversible_over_thermoneutral_voltage() {
    let limit =
        thermodynamic_efficiency_limit(MolarEnergy::new(DELTA_G), MolarEnergy::new(DELTA_H))
            .expect("valid")
            .value();
    assert!((limit - 0.8297).abs() < 1.0e-3, "η = {limit}");
    let e_tn = thermoneutral_voltage(MolarEnergy::new(DELTA_H), 2).expect("valid");
    let ratio = e_rev().value() / e_tn.value();
    assert!(
        (ratio - limit).abs() < 1.0e-12,
        "V_rev/E_tn {ratio} vs ΔG/ΔH {limit}"
    );
    let eff = fuel_cell().voltage_efficiency(e_rev(), e_tn).value();
    assert!((eff - limit).abs() < 1.0e-12);
}

/// Electrolysis: V(0) = E_rev and the voltage rises monotonically with current, with
/// both electrode overpotentials raising it (η_a > 0 and −η_c > 0).
#[test]
fn electrolysis_voltage_rises_from_reversible_with_both_overpotentials_positive() {
    let el = electrolyzer();
    let v0 = el.voltage(CurrentDensity::new(0.0)).expect("valid").value();
    assert!((v0 - e_rev().value()).abs() < 1.0e-9);
    let mut last = v0;
    for &i in &[0.1_f64, 1.0, 10.0, 100.0, 1000.0] {
        let v = el.voltage(CurrentDensity::new(i)).expect("valid").value();
        assert!(v > last, "V({i}) = {v} not above {last}");
        last = v;
    }
    // Component signs at i > 0: anode overpotential positive, cathode overpotential negative.
    let anode = ButlerVolmer::new(CurrentDensity::new(1.0e-2), 0.5, 0.5, 2, t()).expect("valid");
    let cathode = ButlerVolmer::new(CurrentDensity::new(10.0), 0.4, 0.6, 2, t()).expect("valid");
    let eta_a = anode
        .overpotential(CurrentDensity::new(5.0))
        .expect("valid")
        .value();
    let eta_c = cathode
        .overpotential(CurrentDensity::new(-5.0))
        .expect("valid")
        .value();
    assert!(eta_a > 0.0 && eta_c < 0.0);
}

/// Heat: above the thermoneutral voltage the cell releases heat, between the reversible and
/// thermoneutral voltages it absorbs heat (card: endothermic region).
#[test]
fn heat_sign_changes_at_thermoneutral_voltage() {
    let el = electrolyzer();
    let i = CurrentDensity::new(100.0);
    let v_mid = Voltage::new(
        0.5 * (e_rev().value()
            + thermoneutral_voltage(MolarEnergy::new(DELTA_H), 2)
                .expect("valid")
                .value()),
    );
    let v_high = Voltage::new(1.6);
    assert!(el.heat_generation(i, v_mid).value() < 0.0);
    assert!(el.heat_generation(i, v_high).value() > 0.0);
    // Zero exactly at the thermoneutral voltage.
    let e_tn = el.thermoneutral_voltage();
    assert!(el.heat_generation(i, e_tn).value().abs() < 1.0e-9);
}

/// Faraday's law: 1 A·h gives 0.018656 mol H₂ (2 e⁻) and half as much O₂ (4 e⁻ per O₂ count
/// as in the card), and the ideal-gas volume at 298.15 K and 1 atm is 0.456 L.
#[test]
fn faraday_gas_production_and_ideal_gas_volume_match_card() {
    let charge = ElectricCharge::new(3600.0);
    let h2 = moles_from_charge(charge, 2, Dimensionless::new(1.0))
        .expect("valid")
        .value();
    let expected_h2 = 3600.0 / (2.0 * FARADAY.value());
    assert!((h2 - expected_h2).abs() / expected_h2 < 1.0e-12);
    assert!((h2 - 0.018656).abs() < 1.0e-5, "H2 {h2} mol");
    let o2 = moles_from_charge(charge, 4, Dimensionless::new(1.0))
        .expect("valid")
        .value();
    assert!((o2 - 0.009328).abs() < 1.0e-5, "O2 {o2} mol");

    let vol = ideal_gas_volume(
        AmountOfSubstance::new(h2),
        REFERENCE_TEMPERATURE,
        Pressure::new(101_325.0),
    )
    .expect("valid")
    .value();
    // Card: 0.456 L at 25 °C and 1 atm.
    assert!(
        (vol * 1000.0 - 0.456).abs() < 1.0e-3,
        "volume {} L",
        vol * 1000.0
    );
}

/// Efficiency scales the gas output linearly, and the rate form agrees with the charge form.
#[test]
fn faraday_efficiency_and_rate_are_consistent() {
    let i = ElectricCurrent::new(2.0);
    let rate = molar_rate(i, 2, Dimensionless::new(0.9))
        .expect("valid")
        .value();
    let charge_one_hour = ElectricCharge::new(i.value() * 3600.0);
    let total = moles_from_charge(charge_one_hour, 2, Dimensionless::new(0.9))
        .expect("valid")
        .value();
    assert!((rate * 3600.0 - total).abs() / total < 1.0e-12);
    let full = moles_from_charge(charge_one_hour, 2, Dimensionless::new(1.0))
        .expect("valid")
        .value();
    assert!((total / full - 0.9).abs() < 1.0e-12);
}

/// Decomposition of the electrolysis voltage: V − (E_rev + iR) = η_a(i) + |η_c(−i)|, with both
/// overpotentials taken from the Butler–Volmer inverse directly (not from the cell code).
#[test]
fn electrolysis_voltage_decomposes_into_anode_and_cathode_magnitudes() {
    let el = electrolyzer();
    let anode = ButlerVolmer::new(CurrentDensity::new(1.0e-2), 0.5, 0.5, 2, t()).expect("valid");
    let cathode = ButlerVolmer::new(CurrentDensity::new(10.0), 0.4, 0.6, 2, t()).expect("valid");
    for &i in &[2.0_f64, 50.0, 500.0] {
        let v = el.voltage(CurrentDensity::new(i)).expect("valid").value();
        let eta_a = anode
            .overpotential(CurrentDensity::new(i))
            .expect("valid")
            .value();
        let eta_c = cathode
            .overpotential(CurrentDensity::new(-i))
            .expect("valid")
            .value();
        let expected = e_rev().value() + eta_a + eta_c.abs() + i * 1.0e-4;
        assert!(
            ((v - expected) / expected).abs() < 1.0e-12,
            "i {i}: V {v} expected {expected}"
        );
    }
}

/// The fuel-cell voltage satisfies the kinetic equations: from `V`, the cathode overpotential is
/// recovered, and putting it into the Butler–Volmer equation with the depleted oxygen
/// concentration gives back the current. Near the limiting current the concentration loss is
/// `(RT/αnF) |ln r|`, i.e. `1/α` times the Nernst shift.
#[test]
fn fuel_cell_voltage_satisfies_the_depleted_cathode_kinetics() {
    let fc = fuel_cell();
    let anode = ButlerVolmer::new(CurrentDensity::new(10.0), 0.3, 0.7, 2, t()).expect("valid");
    let (i0, aa, ac) = (0.1_f64, 0.6_f64, 0.4_f64);
    let f = 2.0 * 96_485.332_12 / (8.314_462_618 * t().value());
    let eta_c = |i: f64| {
        let v = fc.voltage(CurrentDensity::new(i)).expect("valid").value();
        assert!(v < e_rev().value());
        let eta_a = anode.overpotential(CurrentDensity::new(i)).expect("valid");
        v - e_rev().value() + eta_a.value() + i * 1.0e-4
    };
    for i in [10.0_f64, 300.0, 3000.0, 9900.0] {
        let (r, eta) = (1.0 - i / 1.0e4, eta_c(i));
        let current = i0 * ((aa * f * eta).exp() - r * (-ac * f * eta).exp());
        assert!((current / -i - 1.0).abs() < 1.0e-9, "i {i}: {current}");
    }
    let without_depletion = |i: f64| -(i / i0).ln() / (ac * f);
    let r: f64 = 1.0 - 9900.0 / 1.0e4;
    let loss = eta_c(9900.0) - without_depletion(9900.0);
    assert!(
        (loss / (r.ln() / (ac * f)) - 1.0).abs() < 1.0e-6,
        "loss {loss}"
    );
    assert!(fc.voltage(CurrentDensity::new(-1.0)).is_err());
    assert!(fc.voltage(CurrentDensity::new(1.0e4)).is_err());
}
