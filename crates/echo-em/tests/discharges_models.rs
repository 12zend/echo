//! Model tests for T-0350 discharges (card examples, invariants and convergence).
//!
//! Terms: PH-07-048, PH-07-049, PH-07-050, PH-07-051, PH-07-052, PH-07-053,
//! PH-07-054, PH-07-055

use echo_core::units::{Energy, Length, Pressure, Temperature};
use echo_em::discharges::arc::solve_arc_column;
use echo_em::discharges::breakdown::{
    ambipolar_diffusion_mode, paschen_minimum_numeric, paschen_voltage, spark_rlc_discharge,
    townsend_breakdown_voltage, weibull_probability,
};
use echo_em::discharges::corona::{peek_onset_field, space_charge_limited_current_numeric};
use echo_em::discharges::emission::{
    fn_t, fn_v, fowler_nordheim_current_density, fowler_nordheim_exponent, richardson_constant,
    secondary_yield, thermionic_current_density,
};
use echo_em::discharges::spark::{rasterise_branches, spark_branches};
use echo_em::discharges::{
    Capacitance, Conductivity, ElectricField, Inductance, Mobility, RadiationCoefficient,
    Resistance, ThermalConductivity, Voltage,
};
use echo_em::plasma::constants::ELEMENTARY_CHARGE;

#[test]
fn paschen_and_townsend_match_the_card() {
    let torr = 101_325.0 / 760.0;
    let a = 15.0 / (0.01 * torr);
    let b = 365.0 / (0.01 * torr);
    let gamma = 0.01;
    let d = Length::new(0.01);
    let p = Pressure::new(101_325.0);
    let v = paschen_voltage(p, d, a, b, gamma).unwrap();
    // Card PH-07-051 numerical example: about 3.55e4 V at 1 cm, 760 Torr.
    let card = 365.0 * 760.0 / ((15.0 * 760.0_f64).ln() - 101.0_f64.ln().ln());
    assert!((v.value() - card).abs() / card < 1e-10);
    assert!((v.value() - 3.55e4).abs() / 3.55e4 < 0.01);

    let vt = townsend_breakdown_voltage(p, d, a, b, gamma).unwrap();
    assert!((vt.value() - v.value()).abs() / v.value() < 1e-8);

    // Below pd = K/A the Paschen formula has no positive branch.
    let too_low = Pressure::new(10.0);
    assert!(paschen_voltage(too_low, d, a, b, gamma).is_err());

    let (pd, vmin) = paschen_minimum_numeric(a, b, gamma).unwrap();
    let k = (1.0 + 1.0 / gamma).ln();
    let pd_c = std::f64::consts::E * k / a;
    let v_c = std::f64::consts::E * b * k / a;
    assert!((pd - pd_c).abs() / pd_c < 1e-6);
    assert!((vmin.value() - v_c).abs() / v_c < 1e-6);

    // Card PH-07-052 example: d = 1 cm, p = 0.836 Torr gives about 305 V.
    let p_min = Pressure::new(0.836 * torr);
    let v_052 = paschen_voltage(p_min, d, a, b, gamma).unwrap();
    assert!((v_052.value() - 305.0).abs() / 305.0 < 0.01);
}

#[test]
fn weibull_matches_the_card_and_integrates_to_one() {
    let e0 = ElectricField::new(100.0e6);
    let p = weibull_probability(ElectricField::new(80.0e6), e0, 10.0).unwrap();
    assert!((p - 0.1018104766).abs() < 1e-9);
    let p0 = weibull_probability(ElectricField::new(0.0), e0, 10.0).unwrap();
    assert_eq!(p0, 0.0);
    let p_inf = weibull_probability(ElectricField::new(1.0e12), e0, 10.0).unwrap();
    assert!((p_inf - 1.0).abs() < 1e-12);
    // Monotonic increase.
    let mut prev = 0.0;
    for i in 0..=50 {
        let e = ElectricField::new(1.0e8 * i as f64 / 50.0);
        let cur = weibull_probability(e, e0, 10.0).unwrap();
        assert!(cur >= prev);
        prev = cur;
    }
}

#[test]
fn spark_rlc_conserves_energy() {
    let trace = spark_rlc_discharge(
        Voltage::new(35_000.0),
        Capacitance::new(1.0e-9),
        Resistance::new(10.0),
        Inductance::new(1.0e-6),
        300,
        4,
    )
    .unwrap();
    let total = trace.final_energy.value() + trace.dissipated_energy.value();
    assert!((total - trace.initial_energy.value()).abs() / trace.initial_energy.value() < 1e-8);
    assert!(trace.dissipated_energy.value() > 0.0);
    assert!(trace.current.iter().any(|i| i.value().abs() > 500.0));
}

#[test]
fn glow_eigenvalue_converges_to_the_analytic_mode() {
    let d = 0.05_f64;
    let r = 0.01_f64;
    let exact = d * (std::f64::consts::PI / (2.0 * r)).powi(2);
    let mut errors = Vec::new();
    for cells in [100usize, 200, 400] {
        let mode = ambipolar_diffusion_mode(d, Length::new(r), cells).unwrap();
        errors.push((mode.ionization_rate - exact).abs() / exact);
        assert!((mode.density[0] - 1.0).abs() < 1e-9);
    }
    assert!(errors[2] < 2e-5);
    assert!(errors[2] < errors[1] && errors[1] < errors[0]);
    assert!(errors[0] / errors[1] > 3.0 && errors[1] / errors[2] > 3.0);
}

#[test]
fn corona_peek_and_space_charge_match_cards() {
    // Card PH-07-049: delta = 1, r = 1e4 cm -> shift 3.08e-3.
    let r_large = Length::new(100.0);
    let e_large = peek_onset_field(r_large, 1.0).unwrap();
    let shift = e_large.value() / (31.0e5) - 1.0;
    assert!((shift - 3.08e-3).abs() / 3.08e-3 < 1e-6);

    // 100 times the radius gives 1/10 of the shift.
    let e_100 = peek_onset_field(Length::new(1.0), 1.0).unwrap();
    let shift_100 = e_100.value() / (31.0e5) - 1.0;
    assert!((shift_100 / (10.0 * shift) - 1.0).abs() < 1e-12);

    // Card PH-07-049: mu = 2e-4, V = 10 kV, d = 1 cm -> J = 0.199 A m^-2.
    let mu = 2.0e-4;
    let v = 10_000.0;
    let d = 0.01;
    let eps0 = echo_em::plasma::constants::EPSILON_0;
    let expected = 9.0 * eps0 * mu * v * v / (8.0 * d * d * d);
    assert!((expected - 0.199).abs() / 0.199 < 1e-2);
    let sol = space_charge_limited_current_numeric(
        Voltage::new(v),
        Length::new(d),
        Mobility::new(mu),
        eps0,
    )
    .unwrap();
    assert!((sol.current_density.value() - expected).abs() / expected < 1e-3);
    assert!((sol.dimensionless_current - 1.125).abs() / 1.125 < 1e-3);
}

#[test]
fn arc_analytic_limit_and_wall_condition() {
    // Card PH-07-050: P_rad = 0, sigma = 1e4, E = 1e3, kappa = 1, R = 1 mm -> 2500 K.
    let sol = solve_arc_column(
        Conductivity::new(1.0e4),
        ElectricField::new(1.0e3),
        ThermalConductivity::new(1.0),
        RadiationCoefficient::new(0.0),
        Temperature::new(300.0),
        Length::new(1.0e-3),
        400,
    )
    .unwrap();
    let rise = sol.temperature[0].value() - 300.0;
    assert!((rise - 2500.0).abs() / 2500.0 < 2e-6);
    let last = sol.temperature.last().unwrap().value();
    assert_eq!(last, 300.0);
    // With radiation on the centre is cooler.
    let sol_rad = solve_arc_column(
        Conductivity::new(1.0e4),
        ElectricField::new(1.0e3),
        ThermalConductivity::new(1.0),
        RadiationCoefficient::new(1.0e6),
        Temperature::new(300.0),
        Length::new(1.0e-3),
        400,
    )
    .unwrap();
    assert!(sol_rad.temperature[0].value() < sol.temperature[0].value());
}

#[test]
fn thermionic_and_field_emission_match_cards() {
    let w = Energy::new(4.5 * ELEMENTARY_CHARGE);
    let j = thermionic_current_density(Temperature::new(2500.0), w).unwrap();
    // Card PH-07-053: about 0.64 A cm^-2.
    assert!((j.value() / 1.0e4 - 0.64).abs() / 0.64 < 1e-2);
    assert!((richardson_constant() / 1.0e4 - 120.2).abs() / 120.2 < 1e-3);

    let f = ElectricField::new(5.0e9);
    let jf = fowler_nordheim_current_density(f, w).unwrap();
    // Card PH-07-054: about 3.8e9 A m^-2.
    assert!((jf.value() - 3.8e9).abs() / 3.8e9 < 5e-3);
    assert!(fowler_nordheim_current_density(ElectricField::new(2.0e10), w).is_err());
    assert!((fn_v(1e-12).unwrap() - 1.0).abs() < 1e-9);
    assert!((fn_t(1e-12).unwrap() - 1.0).abs() < 1e-9);
    assert!(fowler_nordheim_exponent(f, w).is_ok());
}

#[test]
fn secondary_yield_matches_the_card() {
    let em = Energy::new(500.0 * ELEMENTARY_CHARGE);
    let dmax = 1.5;
    let d2 = secondary_yield(Energy::new(2.0 * 500.0 * ELEMENTARY_CHARGE), em, dmax).unwrap();
    // Card PH-07-055: delta(2 E_max) = 1.5 * 2 * exp(-1) = 1.10.
    assert!((d2 - 1.5 * 2.0 * (-1.0_f64).exp()).abs() < 1e-12);
    let peak = secondary_yield(em, em, dmax).unwrap();
    assert!((peak - dmax).abs() < 1e-12);
    let eps = 1.0;
    let plus = secondary_yield(Energy::new(500.0 + eps), em, dmax).unwrap();
    let minus = secondary_yield(Energy::new(500.0 - eps), em, dmax).unwrap();
    assert!((plus - minus).abs() < 1e-9);
    let tiny = Energy::new(500.0 * ELEMENTARY_CHARGE * 1e-6);
    let ratio = secondary_yield(tiny, em, dmax).unwrap() / 1e-6;
    assert!((ratio - dmax * std::f64::consts::E).abs() / (dmax * std::f64::consts::E) < 1e-5);
}

#[test]
fn spark_branches_are_deterministic_and_nonempty() {
    let a = spark_branches(1234, 4, 60);
    let b = spark_branches(1234, 4, 60);
    assert_eq!(a, b);
    let field = rasterise_branches(&a, 64, 64, 1.0);
    assert_eq!(field.len(), 64 * 64);
    assert!(field.iter().any(|&v| v > 0.0));
    assert!(field.iter().all(|v| v.is_finite()));
    let c = spark_branches(4321, 4, 60);
    assert_ne!(a, c);
}
