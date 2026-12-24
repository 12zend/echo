//! Tests of the oxide and rust growth laws and the mass balance (PH-27-017, PH-11-012,
//! PH-11-050). Expected values are analytic solutions, numerical integrations of the
//! growth ODEs by an independent RK4, or hand-computed numbers.

use echo_core::units::{Density, Dimensionless, Length, Time, Velocity};
use echo_everyday::ageing::oxide::{
    check_rust_balance, consumed_metal_thickness, log_law_growth_rate, log_law_thickness,
    parabolic_growth_rate, parabolic_thickness, pilling_bedworth_thickness, rust_mass_balance,
};
use echo_everyday::ageing::units::Diffusivity;
use echo_everyday::ageing::units::{ArealMass, MolarMass};

/// Classical RK4 for `dy/dt = f(t, y)` over `[0, t_end]` with `n` steps.
fn rk4(f: impl Fn(f64, f64) -> f64, y0: f64, t_end: f64, n: usize) -> f64 {
    let h = t_end / n as f64;
    let mut y = y0;
    let mut t = 0.0;
    for _ in 0..n {
        let k1 = f(t, y);
        let k2 = f(t + 0.5 * h, y + 0.5 * h * k1);
        let k3 = f(t + 0.5 * h, y + 0.5 * h * k2);
        let k4 = f(t + h, y + h * k3);
        y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t += h;
    }
    y
}

/// The parabolic law `x² = x_0² + k_p t` solves `dx/dt = k_p / (2x)`. RK4 with n and 2n
/// steps must converge at 4th order (error ratio near 16).
#[test]
fn parabolic_law_is_the_solution_of_its_rate_equation_at_fourth_order() {
    // Time scale τ = x0² / k_p = 1e4 s equals t_end, so h/τ = 0.25 and 0.125 with the
    // coarse steps below: truncation error is measurable and the order is observable.
    let kp: f64 = 1.0e-14;
    let x0: f64 = 1.0e-5;
    let t_end: f64 = 1.0e4;
    let exact = (x0 * x0 + kp * t_end).sqrt();
    let f = |_t: f64, x: f64| kp / (2.0 * x);
    // Coarse steps (4 and 8) so the truncation error is well above round-off.
    let e1 = (rk4(f, x0, t_end, 4) - exact).abs();
    let e2 = (rk4(f, x0, t_end, 8) - exact).abs();
    let ratio = e1 / e2;
    assert!(ratio > 12.0 && ratio < 20.0, "order ratio {ratio}");
    let fine = (rk4(f, x0, t_end, 100) - exact).abs();
    assert!(fine / exact < 1e-12, "rk4 error {fine}");
}

/// The analytic function from the implementation matches the analytic formula.
#[test]
fn parabolic_thickness_matches_the_closed_form() {
    let x = parabolic_thickness(
        Length::new(1.0e-7),
        Diffusivity::new(1.0e-14),
        Time::new(1.0e4),
    )
    .unwrap();
    let exact = (1.0e-14_f64 + 1.0e-10).sqrt();
    assert!(((x.value() - exact) / exact).abs() < 1e-12);
}

/// From a clean surface, the parabolic film doubles in thickness when time quadruples.
#[test]
fn parabolic_film_from_clean_surface_doubles_when_time_quadruples() {
    let kp = Diffusivity::new(3.0e-16);
    let x1 = parabolic_thickness(Length::new(0.0), kp, Time::new(1.0e5))
        .unwrap()
        .value();
    let x4 = parabolic_thickness(Length::new(0.0), kp, Time::new(4.0e5))
        .unwrap()
        .value();
    assert!(((x4 / x1) - 2.0).abs() < 1e-12);
}

/// The growth rate `k_p / (2 x)` must match the central difference of the analytic
/// thickness (second order, so the step is small).
#[test]
fn parabolic_growth_rate_matches_numerical_derivative() {
    let kp = Diffusivity::new(1.0e-14);
    let x0 = Length::new(1.0e-7);
    let t = 1.0e4;
    let h = 1.0;
    let xp = parabolic_thickness(x0, kp, Time::new(t + h))
        .unwrap()
        .value();
    let xm = parabolic_thickness(x0, kp, Time::new(t - h))
        .unwrap()
        .value();
    let numerical = (xp - xm) / (2.0 * h);
    let x = parabolic_thickness(x0, kp, Time::new(t)).unwrap();
    let v: Velocity = parabolic_growth_rate(x, kp).unwrap();
    assert!(((v.value() - numerical) / numerical).abs() < 1e-6);
}

/// The logarithmic law `x = a ln(1 + t/τ)` with `τ = a / A` solves `dx/dt = A exp(−x/a)`.
/// The numerical RK4 integration must match the closed form and converge at 4th order.
#[test]
fn log_law_is_the_solution_of_its_rate_equation() {
    let a: f64 = 2.0e-9;
    let big_a: f64 = 1.0e-12;
    let tau = a / big_a;
    let t_end: f64 = 3.0e3;
    let exact = a * (1.0 + t_end / tau).ln();
    let f = |_t: f64, x: f64| big_a * (-x / a).exp();
    let e1 = (rk4(f, 0.0, t_end, 40) - exact).abs();
    let e2 = (rk4(f, 0.0, t_end, 80) - exact).abs();
    let ratio = e1 / e2;
    assert!(ratio > 12.0 && ratio < 20.0, "order ratio {ratio}");
    assert!(e2 / exact < 1e-8, "rk4 error {e2}");
}

/// The implemented closed form agrees with the rate equation's closed form.
#[test]
fn log_law_thickness_matches_the_closed_form() {
    let a = 2.0e-9;
    let big_a = 1.0e-12;
    let tau = a / big_a;
    let t = 3.0e3;
    let x = log_law_thickness(Length::new(a), Time::new(tau), Time::new(t)).unwrap();
    let exact = a * (1.0_f64 + t / tau).ln();
    assert!(((x.value() - exact) / exact).abs() < 1e-12);
}

/// For t ≫ τ the film grows by a·ln(10) per decade of time (a logarithmic signature).
#[test]
fn log_law_grows_by_a_ln10_per_decade_at_long_times() {
    let a = 2.0e-9;
    let tau = 10.0;
    let x1 = log_law_thickness(Length::new(a), Time::new(tau), Time::new(1.0e7))
        .unwrap()
        .value();
    let x2 = log_law_thickness(Length::new(a), Time::new(tau), Time::new(1.0e8))
        .unwrap()
        .value();
    let per_decade = x2 - x1;
    let expected = a * 10f64.ln();
    assert!(((per_decade - expected) / expected).abs() < 1e-6);
}

/// The log-law rate is exp(−x/a) scaled by A: at x = 0 it equals A, and it decays with x.
#[test]
fn log_law_rate_starts_at_prefactor_and_decays() {
    let a = Length::new(2.0e-9);
    let big_a = Velocity::new(1.0e-12);
    let v0 = log_law_growth_rate(Length::new(0.0), a, big_a)
        .unwrap()
        .value();
    assert!((v0 - 1.0e-12).abs() < 1e-24);
    let v1 = log_law_growth_rate(Length::new(2.0e-9), a, big_a)
        .unwrap()
        .value();
    assert!(((v1 / 1.0e-12) - (-1.0_f64).exp()).abs() < 1e-12);
}

/// Hand value: 91.318 g/m² of iron gives 0.091318 / 7874 = 1.15970e-5 m of consumed metal.
#[test]
fn consumed_metal_thickness_matches_hand_value() {
    let h = consumed_metal_thickness(ArealMass::new(0.091_318), Density::new(7874.0)).unwrap();
    let expected = 1.159_70e-5;
    assert!(
        ((h.value() - expected) / expected).abs() < 1e-4,
        "{}",
        h.value()
    );
}

/// With PBR = 2 the rust is twice the consumed metal thickness (card §6: "約 2 倍").
#[test]
fn rust_thickness_scales_with_the_pilling_bedworth_ratio() {
    let h = Length::new(1.159_70e-5);
    let x = pilling_bedworth_thickness(h, Dimensionless::new(2.0)).unwrap();
    assert!(((x.value() / h.value()) - 2.0).abs() < 1e-12);
}

/// Stoichiometric mass balance per mole of iron: Fe + ½ O₂ + H₂O → Fe(OH)₂.
/// Atom counts: Fe 1 = 1; O ½·2 + 1 = 2; H 2 = 2. The masses are Fe 55.845,
/// O 15.999, H 1.008 (IUPAC), so the reactant sum is 55.845 + 15.999 + 18.015 = 89.859,
/// which must equal M(Fe(OH)₂) = 55.845 + 2 × 17.007 = 89.859.
#[test]
fn rust_formation_balances_mass() {
    let balance = rust_mass_balance();
    check_rust_balance(&balance, 1e-6).unwrap();
    let reactants: f64 = 0.055_845 + 0.015_999 + 0.018_015;
    assert!(((reactants - 0.089_859) / 0.089_859).abs() < 1e-6);
    assert!(((balance.product.value() - 0.089_859) / 0.089_859).abs() < 1e-6);
}

/// A deliberately broken balance (missing water) must be reported as not conserved.
#[test]
fn rust_balance_check_detects_a_missing_reactant() {
    let mut balance = rust_mass_balance();
    balance.water = MolarMass::new(0.0);
    assert!(check_rust_balance(&balance, 1e-6).is_err());
}
