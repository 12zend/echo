//! Model tests for relaxation times and linear impulse response (T-0331).
//!
//! Terms: PH-01-044, PH-01-045

use std::f64::consts::TAU;

use echo_core::units::{Length, Mass, Momentum, Time};
use echo_validate::foundations_b::response::{
    damped_impulse_response, fit_relaxation_time, integrate_relaxation,
};

#[test]
fn first_order_relaxation_matches_exponential_and_fit_recovers_tau() {
    let tau = Time::new(0.5);
    let t_end = Time::new(1.5);
    let (times, values) = integrate_relaxation(tau, 1.0, 0.0, t_end, 200).unwrap();
    for (&t, &x) in times.iter().zip(&values) {
        let expected = (-t.value() / tau.value()).exp();
        assert!(
            (x - expected).abs() < 1e-9,
            "x({})={} vs {expected}",
            t.value(),
            x
        );
    }
    let fitted = fit_relaxation_time(&times, &values, 0.0).unwrap();
    assert!(
        (fitted.value() - tau.value()).abs() / tau.value() < 1e-3,
        "fitted {} vs {}",
        fitted.value(),
        tau.value()
    );
    assert!(integrate_relaxation(Time::new(0.0), 1.0, 0.0, Time::new(1.0), 10).is_err());
    assert!(fit_relaxation_time(&times, &values, 1.0).is_err());
}

#[test]
fn damped_impulse_response_matches_closed_form_amplitude_and_envelope() {
    let mass = Mass::new(1.0);
    let gamma = 0.5;
    let omega0 = TAU;
    let impulse = Momentum::new(1.0);
    let dt = Time::new(0.001);
    let steps = 4000usize;
    let (times, xs) = damped_impulse_response(mass, gamma, omega0, impulse, dt, steps).unwrap();
    let omega_d = (omega0 * omega0 - gamma * gamma).sqrt();
    for i in (0..=steps).step_by(250) {
        let t = times[i].value();
        let expected =
            impulse.value() * (-gamma * t).exp() * (omega_d * t).sin() / (mass.value() * omega_d);
        assert!(
            (xs[i].value() - expected).abs() < 1e-8,
            "t={t}: {} vs {expected}",
            xs[i].value()
        );
    }

    // Amplitude linearity of the same linear oscillator.
    let (_, xs2) =
        damped_impulse_response(mass, gamma, omega0, Momentum::new(2.0), dt, steps).unwrap();
    let peak = |v: &[Length]| v.iter().map(|x| x.value().abs()).fold(0.0, f64::max);
    let ratio = peak(&xs2) / peak(&xs);
    assert!((ratio - 2.0).abs() < 1e-10, "amplitude ratio {ratio}");

    // Envelope decay over one damped period: |x(t+T_d)| / |x(t)| = exp(-gamma T_d).
    let t_d = TAU / omega_d;
    let index = ((0.2 / dt.value()) as usize).min(steps);
    let t = times[index].value();
    // sample at a time where sin is comfortably nonzero and one damped period later
    let t0 = 0.25;
    let idx0 = (t0 / dt.value()).round() as usize;
    let idx1 = ((t0 + t_d) / dt.value()).round() as usize;
    assert!(idx1 <= steps);
    let ratio_env = xs[idx1].value() / xs[idx0].value();
    let expected_ratio = (-gamma * t_d).exp();
    assert!(
        (ratio_env - expected_ratio).abs() / expected_ratio < 1e-4,
        "envelope ratio {ratio_env} vs {expected_ratio} at t={t}"
    );

    assert!(damped_impulse_response(Mass::new(0.0), gamma, omega0, impulse, dt, 10).is_err());
    assert!(damped_impulse_response(mass, gamma, omega0, impulse, Time::new(0.0), 10).is_err());
}
