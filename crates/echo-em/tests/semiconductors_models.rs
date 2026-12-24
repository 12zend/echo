//! Model tests for the semiconductor module (T-0351).

use echo_core::units::{Length, Temperature};
use echo_em::semiconductors::{
    BOLTZMANN, CarrierDensity, CurrentDensity, ELEMENTARY_CHARGE, Mobility, PLANCK,
    SILICON_BANDGAP_J, SPEED_OF_LIGHT, Voltage, conduction, junction, magnetotransport,
};

#[test]
fn conduction_respects_mass_action_and_neutrality_for_both_polarities() {
    let t = Temperature::new(300.0);
    for (nd, na) in [(1.0e22, 0.0), (0.0, 1.0e22), (1.0e21, 1.0e22), (0.0, 0.0)] {
        let (n, p) = conduction::carrier_densities(
            t,
            SILICON_BANDGAP_J,
            CarrierDensity::new(nd),
            CarrierDensity::new(na),
        )
        .unwrap();
        let ni = conduction::intrinsic_carrier_density(t, SILICON_BANDGAP_J)
            .unwrap()
            .value();
        assert!((n.value() * p.value() - ni * ni).abs() / (ni * ni) < 1e-12);
        assert!((n.value() - p.value() - (nd - na)).abs() <= 1e-9 * (nd + na + ni));
    }
}

#[test]
fn conduction_silicon_intrinsic_ratio_matches_temperature_scaling() {
    let ni300 = conduction::intrinsic_carrier_density(Temperature::new(300.0), SILICON_BANDGAP_J)
        .unwrap()
        .value();
    let ni350 = conduction::intrinsic_carrier_density(Temperature::new(350.0), SILICON_BANDGAP_J)
        .unwrap()
        .value();
    let expected = (350.0_f64 / 300.0).powf(1.5)
        * (SILICON_BANDGAP_J / (2.0 * BOLTZMANN) * (1.0 / 300.0 - 1.0 / 350.0)).exp();
    assert!((ni350 / ni300 - expected).abs() / expected < 1e-12);
    assert!(ni350 / ni300 > 27.0 && ni350 / ni300 < 29.0);
}

#[test]
fn conductivity_sums_electron_and_hole_terms() {
    let sigma = conduction::conductivity(
        CarrierDensity::new(1.0e16),
        CarrierDensity::new(2.0e16),
        Mobility::new(0.14),
        Mobility::new(0.045),
    )
    .unwrap()
    .value();
    let expected = ELEMENTARY_CHARGE * (1.0e16 * 0.14 + 2.0e16 * 0.045);
    assert!((sigma - expected).abs() / expected < 1e-12);
}

#[test]
fn quantum_hall_plateaus_and_landau_levels() {
    let r1 = magnetotransport::hall_resistance(1.0).unwrap().value();
    let r2 = magnetotransport::hall_resistance(2.0).unwrap().value();
    let rk = PLANCK / (ELEMENTARY_CHARGE * ELEMENTARY_CHARGE);
    assert!((r1 - rk).abs() / rk < 1e-12);
    assert!((r2 - rk / 2.0).abs() / (rk / 2.0) < 1e-12);

    let b = echo_em::semiconductors::MagneticFluxDensity::new(10.0);
    let e0 = magnetotransport::landau_level(0, b, 0.067).unwrap().value();
    let e1 = magnetotransport::landau_level(1, b, 0.067).unwrap().value();
    assert!((e1 - 3.0 * e0).abs() / e1 < 1e-12);
    assert!(e0 > 0.0);
}

#[test]
fn magnetoresistance_endpoints_and_single_carrier_limit() {
    let rp = echo_em::semiconductors::Resistivity::new(2.0e-7);
    let rl = echo_em::semiconductors::Resistivity::new(2.06e-7);
    let at0 = magnetotransport::amr_resistivity(0.0, rp, rl)
        .unwrap()
        .value();
    let at90 = magnetotransport::amr_resistivity(core::f64::consts::FRAC_PI_2, rp, rl)
        .unwrap()
        .value();
    assert!((at0 - 2.06e-7).abs() < 1e-18);
    assert!((at90 - 2.0e-7).abs() < 1e-18);

    let factor = magnetotransport::two_carrier_low_field_factor(
        echo_em::semiconductors::MagneticFluxDensity::new(1.0),
        CarrierDensity::new(1.0e16),
        CarrierDensity::new(0.0),
        Mobility::new(0.14),
        Mobility::new(0.045),
    )
    .unwrap();
    assert!((factor - 1.0).abs() < 1e-15);
}

#[test]
fn julliere_tmr_matches_state_counting_and_angle_endpoints() {
    assert!((magnetotransport::julliere_tmr(0.5, 0.5).unwrap() - 2.0 / 3.0).abs() < 1e-12);
    let g_ap =
        magnetotransport::tunnel_conductance_normalized(core::f64::consts::PI, 0.5, 0.5).unwrap();
    let g_half =
        magnetotransport::tunnel_conductance_normalized(core::f64::consts::FRAC_PI_2, 0.5, 0.5)
            .unwrap();
    assert!((g_ap - 0.6).abs() < 1e-12);
    assert!((g_half - 0.8).abs() < 1e-12);
}

#[test]
fn junction_models_match_closed_forms_and_domains() {
    let j_plus =
        junction::diode_current_density(Voltage::new(0.1), CurrentDensity::new(1.0e-8), 1.0, 300.0)
            .unwrap()
            .value();
    let j_minus = junction::diode_current_density(
        Voltage::new(-0.1),
        CurrentDensity::new(1.0e-8),
        1.0,
        300.0,
    )
    .unwrap()
    .value();
    let vt = BOLTZMANN * 300.0 / ELEMENTARY_CHARGE;
    let expected_ratio = (0.1 / vt).exp();
    assert!(((j_plus / j_minus).abs() - expected_ratio).abs() / expected_ratio < 1e-9);

    let jsc = junction::short_circuit_current_density(Length::new(532e-9), 10.0, SILICON_BANDGAP_J)
        .unwrap()
        .value();
    let expected_jsc = ELEMENTARY_CHARGE * 10.0 * 532e-9 / (PLANCK * SPEED_OF_LIGHT);
    assert!((jsc - expected_jsc).abs() / expected_jsc < 1e-12);
    assert_eq!(
        junction::ideal_eqe(Length::new(1200e-9), SILICON_BANDGAP_J).unwrap(),
        0.0
    );

    let m =
        junction::avalanche_multiplication(Voltage::new(50.0), Voltage::new(100.0), 4.0).unwrap();
    assert!((m - 16.0 / 15.0).abs() < 1e-12);
    assert!(
        junction::avalanche_multiplication(Voltage::new(100.0), Voltage::new(100.0), 4.0).is_err()
    );
}
