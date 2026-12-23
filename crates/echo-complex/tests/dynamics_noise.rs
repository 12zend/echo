//! Double-well noise tests: Kramers' escape rate (low noise) against
//! Euler–Maruyama Monte Carlo, deterministic counter-based noise, and the
//! zero-noise limit of the stepper.

use echo_complex::dynamics::noise::{DoubleWell, EscapeSettings, standard_normal};
use echo_complex::dynamics::ode::{integrate_rk4, rk4_step};
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Time};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

#[test]
fn double_well_potential_and_kramers_formula() {
    let well = DoubleWell::new(d(1.0), d(1.0)).expect("well");
    let x_min = well.minimum_position();
    assert!((x_min.value() - 1.0).abs() < 1.0e-15);
    assert!((well.barrier_height().value() - 0.25).abs() < 1.0e-15);
    assert!((well.potential(x_min).value() + 0.25).abs() < 1.0e-15);
    assert!(well.potential(d(1.0)).value() < well.potential(d(0.0)).value());
    assert!((well.force(x_min).value()).abs() < 1.0e-15);

    // Force is minus the derivative of the potential (central difference).
    let h = 1.0e-6;
    for &x in &[-1.3, -0.4, 0.2, 0.9] {
        let dv = (well.potential(d(x + h)).value() - well.potential(d(x - h)).value()) / (2.0 * h);
        let f = well.force(d(x)).value();
        assert!((f + dv).abs() < 1.0e-8, "x={x} force={f} -dV={}", -dv);
    }

    // Overdamped Kramers rate = sqrt(|V''(min)| |V''(barrier)|)/(2 pi) exp(-dV/D).
    let noise = d(0.05);
    let rate = well.kramers_escape_rate(noise).expect("rate");
    let prefactor = (2.0_f64 * 1.0 * 1.0).sqrt() / (2.0 * std::f64::consts::PI);
    let expected = prefactor * (-0.25 / 0.05_f64).exp();
    let rel = (rate.value() - expected).abs() / expected;
    assert!(rel < 1.0e-14, "rate={} expected={expected}", rate.value());
    assert!(well.kramers_escape_rate(d(0.0)).is_err());
}

#[test]
fn double_well_euler_maruyama_kramers_rate_low_noise() {
    let well = DoubleWell::new(d(1.0), d(1.0)).expect("well");
    let noise = d(0.05);
    let rate = well.kramers_escape_rate(noise).expect("rate").value();
    let mean_expected = 1.0 / rate;

    let dt = Time::new(0.01);
    let max_time = Time::new(6.0 * mean_expected);
    let settings = EscapeSettings {
        // Escape from the left well to the right minimum across the barrier.
        initial_x: d(-1.0),
        absorbing_x: d(1.0),
        dt,
        noise_intensity: noise,
        max_time,
        trials: 300,
        seed: 0x5eed_1234_u64,
    };
    let measured = well
        .measure_escape_time(&settings)
        .expect("escape measurement");
    let rel = (measured.mean_time.value() - mean_expected).abs() / mean_expected;
    assert!(
        measured.censored <= settings.trials / 20,
        "too many censored trials: {}/{}",
        measured.censored,
        settings.trials
    );
    assert!(
        rel < 0.20,
        "mean escape time={} Kramers mean={mean_expected} rel={rel}",
        measured.mean_time.value()
    );
    println!(
        "Kramers: predicted mean={mean_expected:.2}, EM mean={:.2}, completed={}, censored={}, rel={rel:.4}",
        measured.mean_time.value(),
        measured.completed,
        measured.censored
    );

    // Same seed and work items reproduce the same result exactly.
    let small = EscapeSettings {
        trials: 8,
        max_time: Time::new(2.0 * mean_expected),
        ..settings
    };
    let a = well.measure_escape_time(&small).expect("deterministic a");
    let b = well.measure_escape_time(&small).expect("deterministic b");
    assert_eq!(a, b);
    // A different seed must not give the identical mean by accident.
    let c = well
        .measure_escape_time(&EscapeSettings {
            seed: small.seed + 1,
            ..small
        })
        .expect("different seed");
    assert_ne!(a.mean_time, c.mean_time);
}

#[test]
fn counter_based_standard_normal_has_unit_variance_and_is_deterministic() {
    let rng = Rng::new(12345, 7);
    let rng2 = Rng::new(12345, 7);
    assert_eq!(
        standard_normal(&rng, 3, 9, 4),
        standard_normal(&rng2, 3, 9, 4)
    );
    assert_ne!(
        standard_normal(&rng, 3, 9, 4),
        standard_normal(&rng, 3, 10, 4)
    );

    let n = 100_000_u32;
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    let mut positive = 0_u32;
    for k in 0..n {
        let z = standard_normal(&rng, k, 0, 0);
        sum += z;
        sum2 += z * z;
        if z > 0.0 {
            positive += 1;
        }
    }
    let mean = sum / n as f64;
    let variance = sum2 / n as f64 - mean * mean;
    assert!(mean.abs() < 0.02, "normal mean={mean}");
    assert!((variance - 1.0).abs() < 0.02, "normal variance={variance}");
    let frac_pos = positive as f64 / n as f64;
    assert!(
        (frac_pos - 0.5).abs() < 0.01,
        "positive fraction={frac_pos}"
    );
}

#[test]
fn zero_noise_euler_maruyama_matches_rk4_equilibrium_relaxation() {
    let well = DoubleWell::new(d(1.0), d(1.0)).expect("well");
    let dt = Time::new(1.0e-4);
    let x0 = d(1.0 + 0.1);
    // Deterministic force relaxation with EM (no noise).
    let mut em = x0;
    let steps = 10_000_usize;
    for _ in 0..steps {
        em = well.euler_maruyama_step(em, dt, d(0.0), 0.0).expect("EM");
    }
    // RK4 trajectory of the same deterministic ODE.
    let rhs = |s: &[f64; 1]| [well.force(d(s[0])).value()];
    let rk =
        integrate_rk4(rhs, [x0.value()], dt, Time::new(steps as f64 * dt.value())).expect("RK4");
    let rk_end = rk[rk.len() - 1][0];
    let diff = (em.value() - rk_end).abs();
    assert!(
        diff < 1.0e-4,
        "EM zero-noise={} RK4={rk_end} diff={diff}",
        em.value()
    );
    // It relaxes towards the minimum at +1 (the finite-time tail is ~0.012).
    assert!(em.value() < 1.02 && em.value() > 1.0);

    // A single RK4 step helper is exercised here too (compile/behaviour check).
    let one = rk4_step(&rhs, &[1.1], 1.0e-4);
    assert!(one[0] < 1.1);
}
