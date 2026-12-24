//! Series RLC: the transient network against the analytic free response in the
//! three damping regimes (with second-order convergence), and the AC resonance
//! width and quality factor against closed forms.
//!
//! Terms: PH-07-014, PH-07-066

use echo_core::units::{ElectricCurrent, Time};
use echo_em::circuits::network::{Circuit, Phasor, Transient, solve_ac};
use echo_em::circuits::rlc::{Damping, damping, free_capacitor_voltage, quality_factor};
use echo_em::circuits::{Capacitance, Inductance, Resistance, Voltage};

const L: f64 = 0.1;
const C: f64 = 1e-4;
const V0: f64 = 10.0;

/// Loop: capacitor (node 1 to ground), inductor (node 1 to node 2), resistor (node 2 to ground).
fn free_loop(r: f64) -> Circuit {
    let mut c = Circuit::new(2);
    c.add_capacitor(1, 0, Capacitance::new(C)).unwrap();
    c.add_inductor(1, 2, Inductance::new(L)).unwrap();
    c.add_resistor(2, 0, Resistance::new(r)).unwrap();
    c
}

/// Largest error of the simulated capacitor voltage against the analytic
/// solution for resistance `r_sim` (simulated) and `r_exact` (analytic), relative to V0.
fn relative_error(r_sim: f64, r_exact: f64, dt: f64, t_end: f64) -> f64 {
    let circuit = free_loop(r_sim);
    let mut sim = Transient::new(
        &circuit,
        Time::new(dt),
        &[Voltage::new(V0), Voltage::new(0.0)],
        &[ElectricCurrent::new(0.0)],
        &[ElectricCurrent::new(0.0)],
    )
    .unwrap();
    let steps = (t_end / dt).round() as usize;
    let mut worst = 0.0f64;
    for _ in 0..steps {
        sim.step().unwrap();
        let exact = free_capacitor_voltage(
            Resistance::new(r_exact),
            Inductance::new(L),
            Capacitance::new(C),
            Voltage::new(V0),
            sim.time(),
        )
        .unwrap();
        worst = worst.max((sim.capacitor_voltage(0).value() - exact.value()).abs());
    }
    worst / V0
}

#[test]
fn three_damping_regimes_match_the_analytic_response_to_second_order() {
    // ω₀ = 316.23 rad/s; critical R = 2√(L/C) = 63.246 Ω.
    let cases = [
        (20.0, Damping::Under),
        (2.0 * (L / C).sqrt(), Damping::Critical),
        (200.0, Damping::Over),
    ];
    let t_end = 0.05;
    for (r, expected) in cases {
        assert_eq!(
            damping(Resistance::new(r), Inductance::new(L), Capacitance::new(C)).unwrap(),
            expected
        );
        let e1 = relative_error(r, r, 1e-5, t_end);
        let e2 = relative_error(r, r, 5e-6, t_end);
        // Trapezoidal rule: the error scales with the square of the step.
        let order = (e1 / e2).log2();
        assert!(
            (order - 2.0).abs() < 0.2,
            "{expected:?}: order {order:.3} (errors {e1:.3e}, {e2:.3e})"
        );
        assert!(e2 < 1e-4, "{expected:?}: error {e2:.3e} above 1e-4 of V0");
    }
}

#[test]
fn a_halved_resistance_is_detected_by_the_comparison() {
    // Mutation check: a wrong factor of 2 in R must change the response clearly.
    let e = relative_error(20.0, 40.0, 1e-5, 0.05);
    assert!(e > 1e-2, "a factor 2 in R was not detected (error {e:.3e})");
}

/// Series RLC driven by a source: source (node 1 to ground), R (1 to 2), L (2 to 3), C (3 to ground).
fn driven_series(r: f64) -> Circuit {
    let mut c = Circuit::new(3);
    c.add_voltage_source(
        1,
        0,
        None,
        Phasor {
            re: Voltage::new(1.0),
            im: Voltage::new(0.0),
        },
    )
    .unwrap();
    c.add_resistor(1, 2, Resistance::new(r)).unwrap();
    c.add_inductor(2, 3, Inductance::new(L)).unwrap();
    c.add_capacitor(3, 0, Capacitance::new(C)).unwrap();
    c
}

/// Magnitude of the source current (A) at angular frequency `omega`, from the network.
fn current_at(r: f64, omega: f64) -> f64 {
    solve_ac(&driven_series(r), omega)
        .unwrap()
        .source_current_abs(0)
        .value()
}

/// Bisection for `f(x) = 0` on `[lo, hi]` with a sign change at the ends.
fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    let flo = f(lo);
    assert!(flo * f(hi) < 0.0, "no sign change on the bracket");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if f(mid) * flo > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo < 1e-12 * mid {
            break;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn the_network_current_matches_the_closed_form() {
    let r = 5.0;
    for omega in [50.0, 200.0, 316.0, 400.0, 1000.0] {
        let exact = 1.0 / (r * r + (omega * L - 1.0 / (omega * C)).powi(2)).sqrt();
        let got = current_at(r, omega);
        assert!(
            (got - exact).abs() <= 1e-9 * exact,
            "ω = {omega}: {got} vs {exact}"
        );
    }
}

#[test]
fn half_power_bandwidth_is_r_over_l_and_q_is_recovered() {
    // R = 5 Ω: ω₀ = 316.23 rad/s, Q = 6.3246, half-power bandwidth Δω = R/L = 50 rad/s.
    let r = 5.0;
    let w0 = 1.0 / (L * C).sqrt();
    let i_max = current_at(r, w0);
    let half = i_max / 2f64.sqrt();
    let lo = bisect(0.9 * w0, w0, |w| current_at(r, w) - half);
    let hi = bisect(w0, 1.1 * w0, |w| current_at(r, w) - half);
    let bandwidth = hi - lo;
    let expected = r / L;
    assert!(
        ((bandwidth - expected) / expected).abs() < 1e-6,
        "bandwidth {bandwidth:.6} rad/s, expected {expected} rad/s"
    );

    // Q from the capacitor voltage at resonance: |V_C| = Q · V_source.
    let sol = solve_ac(&driven_series(r), w0).unwrap();
    let vc = sol.node_voltage_abs(3).value();
    let q = quality_factor(Resistance::new(r), Inductance::new(L), Capacitance::new(C)).unwrap();
    assert!(((vc - q) / q).abs() < 1e-9, "|V_C| = {vc}, Q = {q}");
    assert!(((q - w0 * L / r) / q).abs() < 1e-12);
}
