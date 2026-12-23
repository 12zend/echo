//! 飽和圧（IF97 領域 4）と氷の融解圧・昇華圧（R14-08）の検査。
//!
//! 比較対象は IF97 Table 35（飽和圧 3 点）、R14-08 Table 3（式 (1)、(6) の検査値）、
//! 三重点の圧力（611.657 Pa、式 (30) が再現する条件）。

use echo_core::units::{Pressure, Temperature};
use echo_thermo::water::{WaterError, meltsub, saturation};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// IF97 Table 35: `(T K, p_s MPa)` as printed (9 significant digits).
const TABLE35: [(f64, f64); 3] = [
    (300.0, 0.353_658_941e-2),
    (500.0, 0.263_889_776e1),
    (600.0, 0.123_443_146e2),
];

#[test]
fn saturation_pressure_matches_table35() {
    let mut worst: f64 = 0.0;
    for &(t, ps_mpa) in TABLE35.iter() {
        let ps = saturation::saturation_pressure(Temperature::new(t))
            .expect("in range")
            .value()
            / 1e6;
        let e = rel(ps, ps_mpa);
        worst = worst.max(e);
        assert!(
            e < 1e-8,
            "T={t}: p_s = {ps:.12e} MPa, printed {ps_mpa:e}, rel {e:e}"
        );
    }
    eprintln!("IF97 Table 35: worst relative error = {worst:e}");
}

/// Eq. (30) reproduces the triple point pressure (IF97 Eq. (9)).
#[test]
fn saturation_pressure_at_triple_point() {
    let ps = saturation::saturation_pressure(Temperature::new(273.16))
        .expect("in range")
        .value();
    eprintln!("p_s(273.16 K) = {ps:.6} Pa (triple point 611.657 Pa)");
    assert!(rel(ps, 611.657) < 1e-5, "p_s(tt) = {ps}");
}

/// The inverse: T_s(p_s(T)) = T to 1e-9 K.
#[test]
fn saturation_temperature_inverts_pressure() {
    for &t in &[280.0, 300.0, 373.15, 500.0, 600.0] {
        let p = saturation::saturation_pressure(Temperature::new(t)).expect("in range");
        let back = saturation::saturation_temperature(p)
            .expect("in range")
            .value();
        assert!((back - t).abs() < 1e-9, "T={t}: back {back}");
    }
}

#[test]
fn saturation_range_is_enforced() {
    assert!(matches!(
        saturation::saturation_pressure(Temperature::new(273.0)),
        Err(WaterError::OutOfRange { .. })
    ));
    assert!(matches!(
        saturation::saturation_temperature(Pressure::new(1.0e9)),
        Err(WaterError::OutOfRange { .. })
    ));
}

/// R14-08 Table 3: melting pressure of ice Ih at 260 K = 138.268 MPa (6 decimals printed).
#[test]
fn melting_pressure_matches_r14_08_table3() {
    let p = meltsub::melting_pressure(Temperature::new(260.0))
        .expect("in range")
        .value()
        / 1e6;
    eprintln!("R14-08 Eq. (1) at 260 K: {p:.9} MPa (printed 138.268)");
    assert!((p - 138.268).abs() <= 5e-4, "p_melt = {p}");
}

/// R14-08 Table 3: sublimation pressure of ice Ih at 230 K = 8.94735e-6 MPa (6 digits printed).
#[test]
fn sublimation_pressure_matches_r14_08_table3() {
    let p = meltsub::sublimation_pressure(Temperature::new(230.0))
        .expect("in range")
        .value()
        / 1e6;
    eprintln!("R14-08 Eq. (6) at 230 K: {p:.9e} MPa (printed 8.94735e-6)");
    assert!(rel(p, 8.947_35e-6) < 5e-6, "p_subl = {p:e}");
}

/// At the triple point both curves give the triple-point pressure.
#[test]
fn curves_meet_at_triple_point() {
    let pm = meltsub::melting_pressure(Temperature::new(273.16))
        .expect("in range")
        .value();
    let ps = meltsub::sublimation_pressure(Temperature::new(273.16))
        .expect("in range")
        .value();
    assert!((pm - 611.657).abs() < 1e-6, "melting at tt = {pm}");
    assert!((ps - 611.657).abs() < 1e-6, "sublimation at tt = {ps}");
}

#[test]
fn melting_and_sublimation_range_is_enforced() {
    assert!(matches!(
        meltsub::melting_pressure(Temperature::new(240.0)),
        Err(WaterError::OutOfRange { .. })
    ));
    assert!(matches!(
        meltsub::sublimation_pressure(Temperature::new(280.0)),
        Err(WaterError::OutOfRange { .. })
    ));
}
