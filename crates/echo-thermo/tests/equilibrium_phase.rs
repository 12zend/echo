//! Critical point, van der Waals coexistence and the water triple point (PH-06-021, 022).

use echo_core::units::{Pressure, Temperature};
use echo_thermo::equilibrium::phase_points::{VanDerWaals, WaterTriplePoint};
use echo_thermo::kinetic::GAS_CONSTANT;
use echo_thermo::water::{meltsub, saturation};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn van_der_waals_critical_point_matches_closed_form_and_mean_field_exponents() {
    let a = 0.5537;
    let b = 3.049e-5;
    let vdw = VanDerWaals {
        a,
        b,
        gas_constant: GAS_CONSTANT,
    };
    let c = vdw.critical_point().expect("critical point");
    let tc = 8.0 * a / (27.0 * GAS_CONSTANT * b);
    let pc = a / (27.0 * b * b);
    assert!(rel(c.temperature.value(), tc) < 1e-9);
    assert!(rel(c.pressure.value(), pc) < 1e-9);
    assert!(rel(c.molar_volume.value(), 3.0 * b) < 1e-7);
    let z = c.pressure.value() * c.molar_volume.value() / (GAS_CONSTANT * c.temperature.value());
    assert!(rel(z, 0.375) < 1e-6);
    // The textbook van der Waals constants reproduce water's critical point within a few K.
    assert!((c.temperature.value() - 647.1).abs() < 5.0);
    let ex = vdw.critical_exponents().expect("exponents");
    eprintln!("vdW fitted beta = {:.5}, gamma = {:.5}", ex.beta, ex.gamma);
    assert!((ex.beta - 0.5).abs() < 0.03);
    assert!((ex.gamma - 1.0).abs() < 1e-3);
}

#[test]
fn van_der_waals_coexistence_brackets_the_critical_volume() {
    let vdw = VanDerWaals {
        a: 0.5537,
        b: 3.049e-5,
        gas_constant: GAS_CONSTANT,
    };
    let c = vdw.critical_point().expect("critical");
    for frac in [0.9, 0.98] {
        let co = vdw
            .coexistence(Temperature::new(frac * c.temperature.value()))
            .expect("coexistence");
        assert!(co.liquid.value() < c.molar_volume.value());
        assert!(co.vapour.value() > c.molar_volume.value());
        assert!(co.pressure.value() < c.pressure.value());
        assert!(co.pressure.value() > 0.0);
        // Equal pressure at both volumes.
        let pl = vdw
            .pressure(co.liquid, Temperature::new(frac * c.temperature.value()))
            .expect("p")
            .value();
        let pg = vdw
            .pressure(co.vapour, Temperature::new(frac * c.temperature.value()))
            .expect("p")
            .value();
        assert!(rel(pl, co.pressure.value()) < 1e-8);
        assert!(rel(pg, co.pressure.value()) < 1e-8);
    }
    assert!(vdw.coexistence(c.temperature).is_err());
}

#[test]
fn triple_point_clapeyron_curves_match_iapws_near_273_k() {
    let triple = WaterTriplePoint::water(1.0, 1.0).expect("triple");
    let t_tp = 273.16;
    assert_eq!(triple.temperature.value(), t_tp);
    assert_eq!(triple.pressure.value(), 611.657);
    let (vap_slope, sub_slope, fus_slope) = triple.slopes_at_triple().expect("slopes");
    assert!(vap_slope > 0.0 && sub_slope > 0.0);
    assert!(fus_slope < 0.0, "water's fusion curve has negative slope");
    assert!(sub_slope > vap_slope);
    let h = 1e-5;
    let p_vp = triple
        .vaporization_pressure(Temperature::new(t_tp + h))
        .expect("p")
        .value();
    let p_vm = triple
        .vaporization_pressure(Temperature::new(t_tp - h))
        .expect("p")
        .value();
    assert!(rel((p_vp - p_vm) / (2.0 * h), vap_slope) < 3e-5);
    let p_sp = triple
        .sublimation_pressure(Temperature::new(t_tp + h))
        .expect("p")
        .value();
    let p_sm = triple
        .sublimation_pressure(Temperature::new(t_tp - h))
        .expect("p")
        .value();
    assert!(rel((p_sp - p_sm) / (2.0 * h), sub_slope) < 3e-5);
    let p_fm = triple
        .melting_pressure(Temperature::new(t_tp - 0.01))
        .expect("p")
        .value();
    assert!(rel((triple.pressure.value() - p_fm) / 0.01, fus_slope) < 1e-9);

    let iws_sub = meltsub::sublimation_pressure(Temperature::new(260.0))
        .expect("IAPWS")
        .value();
    let model_sub = triple
        .sublimation_pressure(Temperature::new(260.0))
        .expect("model")
        .value();
    assert!(rel(model_sub, iws_sub) < 1e-2, "{model_sub} vs {iws_sub}");
    let iws_vap = saturation::saturation_pressure(Temperature::new(280.0))
        .expect("IAPWS")
        .value();
    let model_vap = triple
        .vaporization_pressure(Temperature::new(280.0))
        .expect("model")
        .value();
    assert!(rel(model_vap, iws_vap) < 1e-2, "{model_vap} vs {iws_vap}");
    assert_eq!(WaterTriplePoint::phase_rule_freedom(1, 3).expect("rule"), 0);
    assert_eq!(WaterTriplePoint::phase_rule_freedom(1, 2).expect("rule"), 1);
    assert!(WaterTriplePoint::phase_rule_freedom(0, 3).is_err());
    assert!(triple.sublimation_pressure(Temperature::new(10.0)).is_err());
    let scaled = WaterTriplePoint::water(1.1, 0.5).expect("scaled");
    assert!(rel(scaled.temperature.value(), t_tp * 1.1) < 1e-12);
    assert!(rel(scaled.pressure.value(), 611.657 * 0.5) < 1e-12);
    let _ = Pressure::new(0.0);
    let _ = Temperature::new(1.0);
}
