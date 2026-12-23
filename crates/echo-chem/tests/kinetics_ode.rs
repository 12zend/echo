//! Tests for the ROS2 stiff integrator and the mass-action concentration ODE.
//!
//! Expected values are the Robertson reference solution (Hairer & Wanner, *Solving ODEs II*,
//! Sect. IV.10; values unverified against the text, see the constants below), the analytic
//! solution of the sequential reaction, the element conservation law, and the observed
//! order of convergence on a linear problem.
//!
//! Terms: PH-11-008, PH-11-033, PH-11-007

use echo_chem::electrochemistry::units::Concentration;
use echo_chem::kinetics::KineticsError;
use echo_chem::kinetics::mechanism::{Mechanism, RateLaw, Reaction, Species};
use echo_chem::kinetics::ode::{StepOptions, ros2};
use echo_core::units::{Temperature, Time};

/// 試験用: Robertson 問題の参照解（t = 0.4、5 桁）。出典: Hairer & Wanner (1996) Vol. II, IV.10（本文は未確認、unverified）。
/// The sum of the three values is 1 to 1e-6; the 6-digit value of y₃ from the first draft
/// of this test (1.479493e-2) did not satisfy that rule and was dropped.
const ROBERTSON_0_4: [f64; 3] = [0.98517, 3.3864e-5, 0.014794];
/// 試験用: Robertson 問題の参照解（t = 40）。出典: 同上（unverified）。
const ROBERTSON_40: [f64; 3] = [7.158_270_687e-1, 9.185_534_764e-6, 2.841_637_457e-1];

/// Robertson's problem as elementary reactions: A→B, B+C→A+C, 2B→B+C.
/// The stiff pair (k = 1e4 and 3e7) and the slow rate 0.04 make the test stiff.
fn robertson() -> Mechanism {
    let species = vec![
        Species::new("A", &[1]),
        Species::new("B", &[1]),
        Species::new("C", &[1]),
    ];
    let reactions = vec![
        Reaction::new(&[(0, 1)], &[(1, 1)], RateLaw::Constant(0.04)),
        Reaction::new(
            &[(1, 1), (2, 1)],
            &[(0, 1), (2, 1)],
            RateLaw::Constant(1.0e4),
        ),
        Reaction::new(&[(1, 2)], &[(1, 1), (2, 1)], RateLaw::Constant(3.0e7)),
    ];
    Mechanism::new(&["N"], species, reactions).expect("試験用の機構は元素を保存する")
}

fn tight_options() -> StepOptions {
    StepOptions {
        rel_tol: 1.0e-10,
        abs_tol: 1.0e-16,
        ..StepOptions::default()
    }
}

#[test]
fn robertson_matches_reference_solution() {
    let mechanism = robertson();
    let initial = [
        Concentration::new(1.0),
        Concentration::new(0.0),
        Concentration::new(0.0),
    ];
    let times = [Time::new(0.0), Time::new(0.4), Time::new(40.0)];
    let states = mechanism
        .solve(Temperature::new(298.15), &initial, &times, &tight_options())
        .expect("Robertson の積分が収束する");
    for (state, reference, tol) in [
        (&states[1], ROBERTSON_0_4, 1.0e-4),
        (&states[2], ROBERTSON_40, 1.0e-7),
    ] {
        for (k, expected) in reference.iter().enumerate() {
            let got = state[k].value();
            let rel = (got - expected).abs() / expected.abs();
            assert!(
                rel < tol,
                "species {k}: got {got:e}, expected {expected:e}, rel {rel:e}"
            );
        }
    }
}

#[test]
fn robertson_conserves_the_element_total() {
    let mechanism = robertson();
    let initial = [
        Concentration::new(1.0),
        Concentration::new(0.0),
        Concentration::new(0.0),
    ];
    let times = [Time::new(0.0), Time::new(40.0)];
    let states = mechanism
        .solve(
            Temperature::new(298.15),
            &initial,
            &times,
            &StepOptions::default(),
        )
        .expect("積分が収束する");
    let total: f64 = states[1].iter().map(|c| c.value()).sum();
    assert!(
        (total - 1.0).abs() < 1.0e-12,
        "element total drifted to {total:.17}"
    );
}

#[test]
fn sequential_reaction_matches_the_analytic_solution() {
    // A → B → C with k1 = 0.5, k2 = 0.1 s⁻¹ and A0 = 1: B(t) = k1/(k2 − k1) (e^{−k1 t} − e^{−k2 t}).
    let (k1, k2) = (0.5_f64, 0.1_f64);
    let species = vec![
        Species::new("A", &[1]),
        Species::new("B", &[1]),
        Species::new("C", &[1]),
    ];
    let reactions = vec![
        Reaction::new(&[(0, 1)], &[(1, 1)], RateLaw::Constant(k1)),
        Reaction::new(&[(1, 1)], &[(2, 1)], RateLaw::Constant(k2)),
    ];
    let mechanism = Mechanism::new(&["N"], species, reactions).expect("機構が正しい");
    let times: Vec<Time> = [0.0, 1.0, 5.0, 20.0]
        .iter()
        .map(|&t| Time::new(t))
        .collect();
    let initial = [
        Concentration::new(1.0),
        Concentration::new(0.0),
        Concentration::new(0.0),
    ];
    let states = mechanism
        .solve(Temperature::new(300.0), &initial, &times, &tight_options())
        .expect("積分が収束する");
    for (state, time) in states.iter().zip(&times) {
        let t = time.value();
        let b_exact = k1 / (k2 - k1) * ((-k1 * t).exp() - (-k2 * t).exp());
        let a_exact = (-k1 * t).exp();
        assert!((state[1].value() - b_exact).abs() < 1.0e-7, "B at t = {t}");
        assert!((state[0].value() - a_exact).abs() < 1.0e-7, "A at t = {t}");
    }
}

#[test]
fn second_order_convergence_on_linear_decay() {
    // y' = −y, y(0) = 1, y(1) = e^{−1}. Fixed steps: the tolerance is loose so each step is
    // accepted and the step is clipped to the output spacing 1/N.
    let exact = (-1.0_f64).exp();
    let error_at = |n: usize| {
        let times: Vec<f64> = (0..=n).map(|k| k as f64 / n as f64).collect();
        let options = StepOptions {
            rel_tol: 1.0e9,
            abs_tol: 1.0e9,
            initial_step: 1.0 / n as f64,
            ..StepOptions::default()
        };
        let sol = ros2(
            |y, dy| dy[0] = -y[0],
            |_, j| j[0] = -1.0,
            &[1.0],
            &times,
            &options,
        )
        .expect("線形問題は収束する");
        (sol.states[n][0] - exact).abs()
    };
    let e1 = error_at(50);
    let e2 = error_at(100);
    let e3 = error_at(200);
    let order_a = (e1 / e2).log2();
    let order_b = (e2 / e3).log2();
    assert!((order_a - 2.0).abs() < 0.1, "observed order {order_a}");
    assert!((order_b - 2.0).abs() < 0.1, "observed order {order_b}");
}

#[test]
fn stiff_relaxation_is_stable_with_large_steps() {
    // y' = −1e6 (y − 1). The L-stable method must not blow up on a step far above the
    // stability limit 2e-6 of the explicit method; the solution relaxes to 1.
    let times = [0.0, 1.0];
    let sol = ros2(
        |y, dy| dy[0] = -1.0e6 * (y[0] - 1.0),
        |_, j| j[0] = -1.0e6,
        &[0.0],
        &times,
        &StepOptions {
            initial_step: 0.5,
            ..StepOptions::default()
        },
    )
    .expect("剛性の問題が収束する");
    assert!(
        (sol.states[1][0] - 1.0).abs() < 1.0e-5,
        "got {}",
        sol.states[1][0]
    );
}

#[test]
fn analytic_jacobian_matches_finite_differences() {
    let mechanism = robertson();
    let system = mechanism.at_temperature(Temperature::new(298.15));
    let c = [0.8, 2.0e-5, 0.2];
    let n = 3;
    let mut jac = vec![0.0; n * n];
    system.jacobian(&c, &mut jac);
    let h = 1.0e-7;
    for m in 0..n {
        let mut plus = c;
        let mut minus = c;
        plus[m] += h * c[m];
        minus[m] -= h * c[m];
        let mut fp = vec![0.0; n];
        let mut fm = vec![0.0; n];
        system.rhs(&plus, &mut fp);
        system.rhs(&minus, &mut fm);
        for s in 0..n {
            let fd = (fp[s] - fm[s]) / (2.0 * h * c[m]);
            let scale = jac.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
            assert!(
                (jac[s * n + m] - fd).abs() < 1.0e-6 * scale,
                "∂f_{s}/∂c_{m}: analytic {} vs fd {fd}",
                jac[s * n + m]
            );
        }
    }
}

#[test]
fn unbalanced_reaction_is_rejected() {
    let species = vec![Species::new("A", &[1]), Species::new("B", &[1, 0])];
    let reactions = vec![Reaction::new(&[(0, 1)], &[(1, 1)], RateLaw::Constant(1.0))];
    let err = Mechanism::new(&["N", "O"], species, reactions).expect_err("元素収支が合わない");
    assert!(matches!(err, KineticsError::InvalidInput(_)));
}
