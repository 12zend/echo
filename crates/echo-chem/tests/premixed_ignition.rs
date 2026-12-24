//! Constant-volume ignition delay: Semenov asymptote against two independent numerical methods.
//!
//! - Asymptote: `τ = (T₀²/T_a) exp(T_a/T₀) / (ΔT A)`.
//! - Quadrature of `∫ dT / k(T)` (composite Simpson). Its asymptotic series in
//!   `ε = T₀/T_a` is `1 + 2ε + 6ε² + 24ε³ + …`, so the first-order term is `2ε` and the
//!   second-order term `6ε²`.
//! - Time march of `dT/dt = k(T)` (RK4 in time, no change of variables). It must agree with the
//!   quadrature, which is the same ODE solved another way.
//!
//! Terms: PH-12-030

use echo_chem::combustion::premixed::ignition::ConstantVolumeHeating;
use echo_core::units::{Frequency, Temperature};

const T0: f64 = 1000.0;
const RISE: f64 = 1000.0;
const PREFACTOR: f64 = 1.0e7;

fn model(activation: f64, prefactor: f64) -> ConstantVolumeHeating {
    ConstantVolumeHeating::new(
        Frequency::new(prefactor),
        Temperature::new(activation),
        Temperature::new(RISE),
    )
    .expect("valid inputs")
}

#[test]
fn quadrature_matches_semenov_asymptote_with_second_order_correction() {
    for &ta in &[20000.0_f64, 40000.0, 80000.0] {
        let m = model(ta, PREFACTOR);
        let t0 = Temperature::new(T0);
        // The rise must end the decay layer T0²/T_a. Ten layers leave a tail of about 1e-4 in
        // the quadrature (exp(T_a/T) decays more slowly than the linear estimate), so use 25.
        let layer = T0 * T0 / ta;
        let rise = Temperature::new(25.0 * layer);
        let quad = m
            .delay_by_quadrature(t0, rise, 20000)
            .expect("even intervals");
        let asym = m.semenov_delay(t0).value();
        let deviation = quad.value() / asym - 1.0;
        let eps = T0 / ta;
        // Asymptotic series 2ε + 6ε² (the next term is 24ε³).
        let predicted = 2.0 * eps + 6.0 * eps * eps;
        let residual = deviation - predicted;
        println!(
            "T_a {ta}: quad/asym - 1 = {deviation}, 2ε + 6ε² = {predicted}, residual {residual}, 24ε³ = {}",
            24.0 * eps.powi(3)
        );
        // The first-order term alone must be wrong by about 6ε², which this test resolves.
        assert!(
            (deviation - 2.0 * eps).abs() > 3.0 * eps * eps,
            "the second-order term must be visible at T_a {ta}"
        );
        // The residual must agree with the next two series terms, 24ε³ + 120ε⁴, within 20 % of 24ε³.
        let next = 24.0 * eps.powi(3) + 120.0 * eps.powi(4);
        assert!(
            (residual - next).abs() < 0.2 * 24.0 * eps.powi(3),
            "T_a {ta}: residual {residual} vs next terms {next}"
        );
    }
}

#[test]
fn time_march_agrees_with_quadrature() {
    let ta = 20000.0;
    let m = model(ta, PREFACTOR);
    let t0 = Temperature::new(T0);
    let rise = Temperature::new(10.0 * T0 * T0 / ta);
    let quad = m
        .delay_by_quadrature(t0, rise, 20000)
        .expect("even intervals");
    let march = m.delay_by_time_march(t0, rise, 1e-5).expect("valid eps");
    let rel = (march.value() / quad.value() - 1.0).abs();
    println!(
        "time march {}, quadrature {}, relative {rel}",
        march.value(),
        quad.value()
    );
    assert!(rel < 1e-5, "march and quadrature differ by {rel}");
}

#[test]
fn delay_scales_inversely_with_prefactor() {
    let t0 = Temperature::new(T0);
    let rise = Temperature::new(10.0 * T0 * T0 / 20000.0);
    let base = model(20000.0, PREFACTOR)
        .delay_by_quadrature(t0, rise, 4000)
        .expect("even");
    let doubled = model(20000.0, 2.0 * PREFACTOR)
        .delay_by_quadrature(t0, rise, 4000)
        .expect("even");
    let ratio = doubled.value() / base.value();
    assert!((ratio - 0.5).abs() < 1e-12, "ratio {ratio}");
}

#[test]
fn invalid_inputs_are_rejected() {
    let m = model(20000.0, PREFACTOR);
    let t0 = Temperature::new(T0);
    let rise = Temperature::new(500.0);
    assert!(
        m.delay_by_quadrature(t0, rise, 3).is_none(),
        "odd interval count"
    );
    assert!(
        m.delay_by_quadrature(t0, Temperature::new(0.0), 10)
            .is_none()
    );
    assert!(m.delay_by_time_march(t0, rise, 0.0).is_none());
    assert!(
        ConstantVolumeHeating::new(
            Frequency::new(-1.0),
            Temperature::new(20000.0),
            Temperature::new(RISE)
        )
        .is_err()
    );
}
