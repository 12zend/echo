//! Tests for local bifurcations (normal forms and equilibrium continuation).

use echo_complex::dynamics::bifurcation::{
    continue_scalar_equilibrium, hopf_limit_cycle, hopf_rhs, pitchfork_equilibria,
    saddle_node_equilibria,
};
use echo_complex::dynamics::ode::{
    CrossingDirection, PoincareSection, integrate_rk4, mean_section_period, poincare_section,
};
use echo_core::units::{Dimensionless, Time};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

#[test]
fn saddle_node_and_pitchfork_equilibria_and_rates() {
    // Saddle-node dx/dt = mu + x^2.
    let sn = saddle_node_equilibria(d(-0.25));
    assert_eq!(sn.len(), 2);
    let expected_x = 0.5;
    assert!((sn[0].state.value() + expected_x).abs() < 1.0e-15);
    assert!((sn[1].state.value() - expected_x).abs() < 1.0e-15);
    assert!((sn[0].linear_rate.value() + 1.0).abs() < 1.0e-15);
    assert!((sn[1].linear_rate.value() - 1.0).abs() < 1.0e-15);
    assert!(sn[0].is_stable() && !sn[1].is_stable());

    let sn_zero = saddle_node_equilibria(d(0.0));
    assert_eq!(sn_zero.len(), 1);
    assert_eq!(sn_zero[0].state.value(), 0.0);
    assert_eq!(sn_zero[0].linear_rate.value(), 0.0);
    assert!(saddle_node_equilibria(d(0.25)).is_empty());

    // Pitchfork dx/dt = mu x - x^3.
    let pf_sub = pitchfork_equilibria(d(-0.25));
    assert_eq!(pf_sub.len(), 1);
    assert_eq!(pf_sub[0].state.value(), 0.0);
    assert!((pf_sub[0].linear_rate.value() + 0.25).abs() < 1.0e-15);
    assert!(pf_sub[0].is_stable());

    let pf_super = pitchfork_equilibria(d(0.25));
    assert_eq!(pf_super.len(), 3);
    assert_eq!(pf_super[0].state.value(), 0.0);
    assert!((pf_super[0].linear_rate.value() - 0.25).abs() < 1.0e-15);
    assert!(!pf_super[0].is_stable());
    for e in &pf_super[1..] {
        assert!((e.state.value().abs() - 0.5).abs() < 1.0e-15);
        assert!((e.linear_rate.value() + 0.5).abs() < 1.0e-15);
        assert!(e.is_stable());
    }

    let pf_zero = pitchfork_equilibria(d(0.0));
    assert_eq!(pf_zero.len(), 1);
    assert_eq!(pf_zero[0].linear_rate.value(), 0.0);
}

#[test]
fn hopf_limit_cycle_matches_normal_form_and_numerical_orbit() {
    let mu = 0.5;
    let omega = 2.0_f64;
    let cycle = hopf_limit_cycle(d(mu), d(omega))
        .expect("hopf")
        .expect("cycle for mu > 0");
    assert!((cycle.radius.value() - mu.sqrt()).abs() < 1.0e-15);
    assert!((cycle.period.value() - std::f64::consts::PI).abs() < 1.0e-15);
    assert!(hopf_limit_cycle(d(0.0), d(omega)).expect("hopf").is_none());
    assert!(hopf_limit_cycle(d(-0.5), d(omega)).expect("hopf").is_none());
    assert!(hopf_limit_cycle(d(mu), d(0.0)).is_err());

    // Integrate the Cartesian normal form from inside the cycle: the radius
    // should converge to sqrt(mu), and crossings of x=0 (y>0) have spacing 2 pi/omega.
    let rhs = |s: &[f64; 2]| {
        let out = hopf_rhs([d(s[0]), d(s[1])], d(mu), d(omega));
        [out[0].value(), out[1].value()]
    };
    let states =
        integrate_rk4(rhs, [0.1, 0.0], Time::new(0.005), Time::new(40.0)).expect("hopf trajectory");
    let last = states[states.len() - 1];
    let r = (last[0] * last[0] + last[1] * last[1]).sqrt();
    assert!(
        (r - mu.sqrt()).abs() < 1.0e-6,
        "limit cycle radius {r}, expected {}",
        mu.sqrt()
    );

    let section = PoincareSection {
        coordinate: 0,
        value: 0.0,
        direction: CrossingDirection::Increasing,
    };
    let points = poincare_section(rhs, [0.1, 0.0], Time::new(0.005), Time::new(40.0), &section)
        .expect("hopf poincare");
    assert!(points.len() >= 3, "crossings: {}", points.len());
    let measured = mean_section_period(&points).expect("period");
    let expected = 2.0 * std::f64::consts::PI / omega;
    let rel = (measured.value() - expected).abs() / expected;
    assert!(
        rel < 1.0e-3,
        "Hopf period={} expected={expected} rel={rel}",
        measured.value()
    );
    println!(
        "hopf: radius={r} period={} expected={expected} rel={rel:.3e}",
        measured.value()
    );
}

#[test]
fn pitchfork_branch_continuation_tracks_analytic_branch() {
    let rhs = |mu: Dimensionless, x: Dimensionless| d(mu.value() * x.value() - x.value().powi(3));
    let jac = |mu: Dimensionless, x: Dimensionless| d(mu.value() - 3.0 * x.value() * x.value());
    let mu0 = 0.2;
    let mu1 = 1.0;
    let branch = continue_scalar_equilibrium(rhs, jac, d(mu0), d(mu1), 16, d(mu0.sqrt()))
        .expect("continuation");
    assert_eq!(branch.len(), 17);
    for (k, point) in branch.iter().enumerate() {
        let mu = mu0 + (mu1 - mu0) * k as f64 / 16.0;
        let x = mu.sqrt();
        let rel_x = (point.state.value() - x).abs() / x;
        let rel_rate = (point.linear_rate.value() + 2.0 * mu).abs() / (2.0 * mu);
        assert!(
            rel_x < 1.0e-10,
            "mu={mu} x={} rel={rel_x}",
            point.state.value()
        );
        assert!(
            rel_rate < 1.0e-10,
            "mu={mu} rate={} rel={rel_rate}",
            point.linear_rate.value()
        );
        // Equilibrium residual independent of the analytic formula.
        let f = rhs(point.parameter, point.state).value();
        assert!(f.abs() < 1.0e-12, "mu={mu} residual={f}");
        assert!(point.linear_rate.value() < 0.0, "stable branch expected");
    }
    println!("continuation branch end: {:?}", branch[branch.len() - 1]);
}
