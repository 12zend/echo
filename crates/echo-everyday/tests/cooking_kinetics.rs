//! Tests for the first-order Arrhenius reactions (PH-27-001, PH-27-004, PH-27-005, PH-27-007).
//!
//! Reference values are independent of `FirstOrderReaction::integrate`:
//! - the constant-temperature solution `1 - exp(-k t)`,
//! - a Simpson-rule quadrature of `exp(-∫k dt)` for a varying temperature,
//! - the convergence order of the midpoint-exponent scheme (must be 2),
//! - the activation-energy ratio from the card example (E_a = 100 kJ/mol, 130 to 150 °C, ≈ 4.1).

use echo_core::units::{Dimensionless, Frequency, Temperature, Time};
use echo_everyday::cooking::GAS_CONSTANT;
use echo_everyday::cooking::kinetics::{Arrhenius, FirstOrderReaction, MolarEnergy};

/// Test-only parameters (hypothetical values, not material data).
// A is chosen so that the reaction stays in the interior of (0, 1) over the test windows;
// with A = 1e13 the degree saturates at 1 and the order check sees only rounding.
const A_PER_S: f64 = 1.0e10;
const EA_J_PER_MOL: f64 = 100_000.0;

fn reaction(onset: Option<f64>) -> FirstOrderReaction {
    let arrhenius =
        Arrhenius::new(Frequency::new(A_PER_S), MolarEnergy::new(EA_J_PER_MOL)).unwrap();
    FirstOrderReaction::new(arrhenius, onset.map(Temperature::new))
}

/// Rate written out from the defining formula, used only as the reference in these tests.
fn k_reference(t_kelvin: f64) -> f64 {
    A_PER_S * (-EA_J_PER_MOL / (GAS_CONSTANT * t_kelvin)).exp()
}

#[test]
fn arrhenius_ratio_matches_card_example() {
    // Card PH-27-004 §10: k(150 °C)/k(130 °C) with E_a = 100 kJ/mol is about 4.1.
    let ratio = k_reference(423.15) / k_reference(403.15);
    assert!((ratio - 4.10).abs() < 0.02, "ratio = {ratio}");
    // The same ratio from the module's rate function must agree.
    let r = reaction(None);
    let module_ratio =
        r.rate(Temperature::new(423.15)).value() / r.rate(Temperature::new(403.15)).value();
    assert!((module_ratio - ratio).abs() / ratio < 1e-12);
}

#[test]
fn constant_temperature_matches_analytic_solution() {
    let r = reaction(None);
    let t = 430.0;
    let duration = 600.0;
    let k = k_reference(t);
    let analytic = 1.0 - (-k * duration).exp();
    // A single step at constant temperature must be exact.
    let one_step = r
        .integrate(Dimensionless::new(0.0), Time::new(duration), 1, |_| {
            Temperature::new(t)
        })
        .unwrap()
        .value();
    assert!(
        (one_step - analytic).abs() < 1e-12,
        "{one_step} vs {analytic}"
    );
    // The single-step advance must agree as well.
    let advanced = r
        .advance(
            Dimensionless::new(0.0),
            Temperature::new(t),
            Time::new(duration),
        )
        .unwrap()
        .value();
    assert!((advanced - analytic).abs() < 1e-12);
}

#[test]
fn onset_gates_reaction_below_threshold() {
    let r = reaction(Some(400.0));
    let x = r
        .integrate(Dimensionless::new(0.0), Time::new(3600.0), 100, |_| {
            Temperature::new(399.99)
        })
        .unwrap()
        .value();
    assert_eq!(x, 0.0);
    // Just above the onset the reaction runs.
    let y = r
        .integrate(Dimensionless::new(0.0), Time::new(3600.0), 100, |_| {
            Temperature::new(400.01)
        })
        .unwrap()
        .value();
    assert!(y > 0.0);
}

/// Simpson-rule reference for `X = 1 - exp(-∫k dt)` on a linear temperature ramp.
fn ramp_reference(t0: f64, rate_k_per_s: f64, duration: f64) -> f64 {
    let n = 200_000usize; // even, fine enough that quadrature error is far below the tolerance
    let h = duration / n as f64;
    let f = |t: f64| k_reference(t0 + rate_k_per_s * t);
    let mut s = f(0.0) + f(duration);
    for i in 1..n {
        let t = i as f64 * h;
        s += if i % 2 == 1 { 4.0 * f(t) } else { 2.0 * f(t) };
    }
    let integral = s * h / 3.0;
    1.0 - (-integral).exp()
}

#[test]
fn ramp_temperature_matches_independent_quadrature() {
    let r = reaction(None);
    let t0 = 380.0;
    let slope = 0.02; // K/s, a heating ramp
    let duration = 900.0;
    let reference = ramp_reference(t0, slope, duration);
    let x = r
        .integrate(Dimensionless::new(0.0), Time::new(duration), 900, |t| {
            Temperature::new(t0 + slope * t.value())
        })
        .unwrap()
        .value();
    // The scheme is second order; with 900 steps the error is a few parts in 1e-6 here.
    assert!((x - reference).abs() < 1e-5, "{x} vs {reference}");
}

#[test]
fn midpoint_scheme_is_second_order() {
    let r = reaction(None);
    let t0 = 380.0;
    let slope = 0.02;
    let duration = 900.0;
    let reference = ramp_reference(t0, slope, duration);
    let err = |steps: usize| {
        let x = r
            .integrate(Dimensionless::new(0.0), Time::new(duration), steps, |t| {
                Temperature::new(t0 + slope * t.value())
            })
            .unwrap()
            .value();
        (x - reference).abs()
    };
    let e1 = err(50);
    let e2 = err(100);
    let e3 = err(200);
    // Halving the step should divide the error by about 4 (order 2).
    let order1 = (e1 / e2).log2();
    let order2 = (e2 / e3).log2();
    assert!((order1 - 2.0).abs() < 0.2, "order {order1}");
    assert!((order2 - 2.0).abs() < 0.2, "order {order2}");
}

#[test]
fn degree_is_monotone_in_time_and_bounded() {
    let r = reaction(None);
    let mut prev = 0.0;
    for k in 1..=20 {
        let t = 60.0 * k as f64;
        let x = r
            .integrate(Dimensionless::new(0.0), Time::new(t), 20, |_| {
                Temperature::new(450.0)
            })
            .unwrap()
            .value();
        assert!(x >= prev && x <= 1.0, "x = {x}, prev = {prev}");
        prev = x;
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(Arrhenius::new(Frequency::new(-1.0), MolarEnergy::new(1.0)).is_err());
    assert!(Arrhenius::new(Frequency::new(1.0), MolarEnergy::new(f64::NAN)).is_err());
    let r = reaction(None);
    assert!(
        r.advance(
            Dimensionless::new(1.5),
            Temperature::new(400.0),
            Time::new(1.0)
        )
        .is_err()
    );
    assert!(
        r.integrate(Dimensionless::new(0.0), Time::new(1.0), 0, |_| {
            Temperature::new(400.0)
        })
        .is_err()
    );
}
