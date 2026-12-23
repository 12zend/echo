//! Self-discharge: the first-order analytic decay checked against explicit Euler with
//! first-order convergence, the card's 20 %-per-year example, and the Arrhenius rate.
//!
//! 試験用: E_a = 50 kJ mol⁻¹ (test-only; not a cited value).
//!
//! Terms: PH-24-011

use echo_chem::electrochemistry::constants::{GAS_CONSTANT, REFERENCE_TEMPERATURE};
use echo_chem::electrochemistry::self_discharge::SelfDischarge;
use echo_chem::electrochemistry::units::MolarEnergy;
use echo_core::units::{ElectricCharge, Temperature, Time};

const YEAR: f64 = 365.0 * 86_400.0;

fn model_20_percent_per_year() -> SelfDischarge {
    // τ such that q(1 yr)/q₀ = 0.8 exactly: τ = 1 yr / (−ln 0.8).
    let tau = YEAR / (-(0.8_f64).ln());
    SelfDischarge::new(Time::new(tau), REFERENCE_TEMPERATURE, MolarEnergy::new(0.0)).expect("valid")
}

/// The card's example: 20 % in one year means 1 − 0.8^{1/12} ≈ 1.84 % per month.
#[test]
fn twenty_percent_per_year_gives_about_one_point_eight_four_percent_per_month() {
    let m = model_20_percent_per_year();
    let q0 = ElectricCharge::new(1000.0);
    let after_year = m
        .charge_after(q0, REFERENCE_TEMPERATURE, Time::new(YEAR))
        .value();
    assert!(
        (after_year / 1000.0 - 0.8).abs() < 1.0e-12,
        "after one year {after_year}"
    );
    let month = m
        .charge_after(q0, REFERENCE_TEMPERATURE, Time::new(YEAR / 12.0))
        .value();
    let monthly_loss = 1.0 - month / 1000.0;
    let expected = 1.0 - 0.8_f64.powf(1.0 / 12.0);
    assert!((monthly_loss - expected).abs() < 1.0e-12);
    assert!(
        (monthly_loss - 0.0184).abs() < 1.0e-4,
        "monthly loss {monthly_loss}"
    );
}

/// Explicit Euler approaches the analytic exponential with first-order error: halving the
/// step halves the error, and the analytic value is the limit.
#[test]
fn explicit_euler_converges_first_order_to_the_analytic_decay() {
    let m = model_20_percent_per_year();
    let q0 = ElectricCharge::new(1.0);
    let duration = YEAR;
    let exact = m
        .charge_after(q0, REFERENCE_TEMPERATURE, Time::new(duration))
        .value();
    let run = |steps: usize| -> f64 {
        let dt = Time::new(duration / steps as f64);
        let mut q = q0;
        for _ in 0..steps {
            q = m.euler_step(q, REFERENCE_TEMPERATURE, dt);
        }
        q.value()
    };
    let e1 = (run(1000) - exact).abs();
    let e2 = (run(2000) - exact).abs();
    let ratio = e1 / e2;
    assert!(
        ratio > 1.9 && ratio < 2.1,
        "order ratio {ratio} (e1 {e1}, e2 {e2})"
    );
    assert!(e2 < 1.0e-3 * exact);
}

/// Arrhenius: k(T) = k_ref exp[−(E_a/R)(1/T − 1/T_ref)]. With E_a = 50 kJ mol⁻¹ the rate at
/// 35 °C over 25 °C is exp(6013 × (1/298.15 − 1/308.15)) ≈ 1.92.
#[test]
fn arrhenius_rate_ratio_matches_formula_and_reference_is_exact() {
    let e_a = 50_000.0; // 試験用
    let m = SelfDischarge::new(
        Time::new(1000.0),
        REFERENCE_TEMPERATURE,
        MolarEnergy::new(e_a),
    )
    .expect("valid");
    let k_ref = m.rate(REFERENCE_TEMPERATURE).value();
    assert!((k_ref - 1.0 / 1000.0).abs() < 1.0e-15);
    let t_hot = Temperature::new(308.15);
    let ratio = m.rate(t_hot).value() / k_ref;
    let expected = (e_a / GAS_CONSTANT.value() * (1.0 / 298.15 - 1.0 / 308.15)).exp();
    assert!(
        (ratio - expected).abs() / expected < 1.0e-12,
        "ratio {ratio} expected {expected}"
    );
    assert!((ratio - 1.924).abs() < 2.0e-3, "ratio {ratio}");
}

/// Zero activation energy makes the rate temperature independent.
#[test]
fn zero_activation_energy_is_temperature_independent() {
    let m = SelfDischarge::new(
        Time::new(500.0),
        REFERENCE_TEMPERATURE,
        MolarEnergy::new(0.0),
    )
    .expect("valid");
    let k1 = m.rate(Temperature::new(280.0)).value();
    let k2 = m.rate(Temperature::new(330.0)).value();
    assert!((k1 - k2).abs() < 1.0e-15 * k1.max(1.0));
}

/// The parasitic current is I_sd = k q, which is the decay rate times the remaining charge.
#[test]
fn parasitic_current_is_rate_times_remaining_charge() {
    let m = model_20_percent_per_year();
    let q = ElectricCharge::new(3600.0);
    let i = m.parasitic_current(q, REFERENCE_TEMPERATURE).value();
    let k = m.rate(REFERENCE_TEMPERATURE).value();
    assert!((i - k * 3600.0).abs() < 1.0e-18);
    // Forward difference over 1 ms: the relative error is k·dt/2 ≈ 1.3e-5, so 1e-4 is the bound.
    let dq = m
        .charge_after(q, REFERENCE_TEMPERATURE, Time::new(1.0e-3))
        .value()
        - q.value();
    assert!(
        (dq / 1.0e-3 + i).abs() / i < 1.0e-4,
        "dq/dt {} vs −I_sd {}",
        dq / 1.0e-3,
        -i
    );
}
