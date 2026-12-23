//! Tests for the planar elastica and post-buckling elliptic-integral solutions.
//!
//! Independent references: composite Simpson quadrature of the elliptic
//! integrals, the standard table values at `k = 1/√2`, the small-`k` series
//! limits, and the elastica shape integrated directly from the parametric
//! equations.
//!
//! Terms: PH-04-012, PH-04-013

use core::f64::consts::{FRAC_PI_2, PI};

use echo_continuum::elastic::BeamSection;
use echo_continuum::elastic::{
    EndCondition, FlexuralRigidity, complete_elliptic_e, complete_elliptic_k, elastica_shape,
    euler_buckling_load, pinned_elastica_from_k, pinned_elastica_from_load,
    pinned_elastica_from_shortening,
};
use echo_core::units::{Force, Length, Pressure};

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

fn assert_rel(a: f64, b: f64, tol: f64, what: &str) {
    let e = rel_err(a, b);
    assert!(
        e <= tol,
        "{what}: actual {a:e}, expected {b:e}, rel err {e:e} > {tol:e}"
    );
}

fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, intervals: usize) -> f64 {
    assert!(intervals % 2 == 0);
    let h = (b - a) / intervals as f64;
    let mut sum = f(a) + f(b);
    for i in 1..intervals {
        let x = a + h * i as f64;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
    }
    sum * h / 3.0
}

fn quadrature_k(k: f64) -> f64 {
    simpson(
        |phi| 1.0 / (1.0 - k * k * phi.sin().powi(2)).sqrt(),
        0.0,
        FRAC_PI_2,
        100_000,
    )
}

fn quadrature_e(k: f64) -> f64 {
    simpson(
        |phi| (1.0 - k * k * phi.sin().powi(2)).sqrt(),
        0.0,
        FRAC_PI_2,
        100_000,
    )
}

#[test]
fn complete_elliptic_integrals_match_quadrature_and_table_values() {
    for k in [0.0, 0.3, 0.5, 0.8, 0.9] {
        let kk = complete_elliptic_k(k).unwrap();
        let ee = complete_elliptic_e(k).unwrap();
        assert_rel(kk, quadrature_k(k), 1e-8, "K(k) vs quadrature");
        assert_rel(ee, quadrature_e(k), 1e-8, "E(k) vs quadrature");
    }
    // Standard values at k = sin(π/4) = 1/√2.
    let k = 1.0 / 2.0f64.sqrt();
    let kk = complete_elliptic_k(k).unwrap();
    let ee = complete_elliptic_e(k).unwrap();
    assert_rel(kk, 1.854_074_677_301_371_9, 1e-12, "K(1/sqrt2)");
    assert_rel(ee, 1.350_643_881_047_675_5, 1e-12, "E(1/sqrt2)");
    assert!(complete_elliptic_k(1.0).is_err());
    assert!(complete_elliptic_k(-0.1).is_err());
    assert!(complete_elliptic_e(1.0).is_err());
}

#[test]
fn small_modulus_limits_recover_euler_load_and_sine_shape() {
    let bending = FlexuralRigidity::new(1.5e4);
    let length = Length::new(2.0);
    let k = 1.0e-3;
    let state = pinned_elastica_from_k(k, bending, length).unwrap();
    let p_cr = PI * PI * bending.value() / (length.value() * length.value());
    // P/P_cr = 1 + k²/2 + O(k⁴).
    assert_rel(
        state.load.value() / p_cr,
        1.0 + 0.5 * k * k,
        1e-10,
        "small-k load expansion",
    );
    // y_mid = (2 k L / π)(1 − k²/4 + ...).
    let y_series = 2.0 * k * length.value() / PI;
    assert_rel(
        state.midspan_deflection.value(),
        y_series,
        1e-6,
        "small-k midspan deflection",
    );
    // End shortening Δ = L k² + O(k⁴).
    assert_rel(
        state.end_shortening.value(),
        length.value() * k * k,
        1e-5,
        "small-k end shortening",
    );
    // The critical load agrees with the Euler beam formula.
    let sec = BeamSection::rectangular(
        Pressure::new(200.0e9),
        0.3,
        Length::new(0.05),
        Length::new(0.1),
    )
    .unwrap();
    let euler = euler_buckling_load(&sec, Length::new(2.0), EndCondition::PinnedPinned)
        .unwrap()
        .value();
    let tiny = pinned_elastica_from_k(1e-6, sec.flexural_rigidity(), Length::new(2.0)).unwrap();
    assert_rel(tiny.load.value(), euler, 1e-10, "elastica load -> Euler");
}

#[test]
fn post_buckling_relations_and_inverse_solves_agree() {
    let bending = FlexuralRigidity::new(2.0e4);
    let length = Length::new(1.5);
    let p_cr = PI * PI * bending.value() / (length.value() * length.value());
    for k in [0.2f64, 0.5, 0.8] {
        let state = pinned_elastica_from_k(k, bending, length).unwrap();
        // Independent quadrature check of the load relation.
        let kk = quadrature_k(k);
        let expected_load = 4.0 * kk * kk * bending.value() / (length.value() * length.value());
        assert_rel(
            state.load.value(),
            expected_load,
            1e-8,
            "load from quadrature K",
        );
        assert_rel(
            state.load.value() / p_cr,
            (2.0 * kk / PI).powi(2),
            1e-8,
            "P/P_cr = (2K/pi)^2",
        );
        assert_rel(
            state.midspan_deflection.value(),
            k * length.value() / kk,
            1e-8,
            "midspan deflection",
        );
        // Inverse load solve recovers k.
        let from_load = pinned_elastica_from_load(state.load, bending, length).unwrap();
        assert_rel(from_load.parameter, k, 1e-8, "k from load");
        // Inverse shortening solve recovers k.
        let from_short =
            pinned_elastica_from_shortening(state.end_shortening, bending, length).unwrap();
        assert_rel(from_short.parameter, k, 1e-7, "k from shortening");
        // Load increases with amplitude (stable post-buckling branch).
        assert!(state.load.value() > p_cr);
        assert!(state.end_shortening.value() > 0.0);
    }
    // Below the Euler load there is no post-buckling elastica state.
    let below = pinned_elastica_from_load(Force::new(0.99 * p_cr), bending, length);
    assert!(below.is_err());
    // Zero load is not allowed as an initial zero-stress state.
    assert!(pinned_elastica_from_load(Force::new(0.0), bending, length).is_err());
}

#[test]
fn elastica_shape_has_length_end_shortening_and_parametric_profile() {
    let k = 0.5;
    let bending = FlexuralRigidity::new(1.0e5);
    let length = Length::new(3.0);
    let state = pinned_elastica_from_k(k, bending, length).unwrap();
    let samples = 401usize;
    let points = elastica_shape(&state, samples).unwrap();
    assert_eq!(points.len(), samples);
    let l = length.value();
    // Endpoints.
    assert!(points[0].0.value().abs() < 1e-14);
    assert!(points[0].1.value().abs() < 1e-12);
    assert!(points[samples - 1].1.value().abs() < 1e-12);
    let chord_expected = l - state.end_shortening.value();
    assert_rel(
        points[samples - 1].0.value(),
        chord_expected,
        1e-7,
        "chord length = L - delta",
    );
    // Midspan deflection and symmetry.
    let mid = samples / 2;
    assert_rel(
        points[mid].1.value(),
        state.midspan_deflection.value(),
        1e-10,
        "midspan y",
    );
    assert!((points[mid].0.value() - 0.5 * chord_expected).abs() < 1e-3);
    for i in 0..samples {
        let j = samples - 1 - i;
        assert!((points[i].0.value() + points[j].0.value() - chord_expected).abs() < 1e-6);
        assert!((points[i].1.value() - points[j].1.value()).abs() < 1e-6);
    }
    // Arc length from the polyline approaches L.
    let mut arc = 0.0;
    for i in 1..samples {
        let dx = points[i].0.value() - points[i - 1].0.value();
        let dy = points[i].1.value() - points[i - 1].1.value();
        arc += (dx * dx + dy * dy).sqrt();
    }
    assert_rel(arc, l, 1e-4, "polyline arc length");
    // Every interior point lies above the chord and below the midspan.
    for p in points.iter().take(samples - 1).skip(1) {
        assert!(p.1.value() > 0.0);
        assert!(p.1.value() <= state.midspan_deflection.value() + 1e-9);
    }

    // Independent integration of the parametric x(phi) at sample phi = 0
    // (midspan) and phi = pi/4.
    let kk = quadrature_k(k);
    let inv_omega = l / (2.0 * kk);
    let integrand = |phi: f64| -> f64 {
        let s = phi.sin();
        let denom = (1.0 - k * k * s * s).sqrt();
        (1.0 - 2.0 * k * k * s * s) / denom
    };
    let phi_mid = -FRAC_PI_2 + PI / (samples - 1) as f64 * mid as f64;
    let x_mid_ref = inv_omega * simpson(integrand, -FRAC_PI_2, phi_mid, 10_000);
    assert_rel(
        points[mid].0.value(),
        x_mid_ref,
        1e-8,
        "midspan x from independent quadrature",
    );
    let idx = 1 + 3 * (samples - 1) / 8;
    let phi = -FRAC_PI_2 + PI / (samples - 1) as f64 * idx as f64;
    let x_ref = inv_omega * simpson(integrand, -FRAC_PI_2, phi, 10_000);
    assert_rel(points[idx].0.value(), x_ref, 1e-8, "x(phi) quadrature");
}
