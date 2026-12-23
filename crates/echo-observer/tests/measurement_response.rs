//! Tests for instrument response (PH-20-013, T-0235).
//!
//! Expected values are the closed-form step and sinusoidal responses of
//! first-order and two-stage systems (independent analytic formulas written
//! here), and the RK4 discretization error is checked to converge at the
//! theoretical fourth order as the time step is refined.
//!
//! Terms: PH-20-013

use std::f64::consts::TAU;

use echo_core::units::{Dimensionless, Frequency, Time};
use echo_observer::measurement::response::{FirstOrderResponse, SecondOrderResponse};

const TOL: f64 = 1e-12;

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn t(x: f64) -> Time {
    Time::new(x)
}

#[test]
fn first_order_step_matches_analytic_and_delay() {
    let tau = 0.4;
    let resp = FirstOrderResponse::new(t(tau)).unwrap();
    let x0 = 1.3;
    let x1 = -0.7;
    for &time in &[0.0, 0.05, 0.4, 1.0, 3.5] {
        let got = resp.step(t(time), d(x0), d(x1)).unwrap().value();
        let want = x1 + (x0 - x1) * (-time / tau).exp();
        assert!(
            (got - want).abs() <= TOL * want.abs().max(1.0),
            "t={time}: got {got}, want {want}"
        );
    }

    let delay = 0.25;
    let delayed = FirstOrderResponse::with_delay(t(tau), t(delay)).unwrap();
    assert!(delayed.step(t(0.1), d(x0), d(x1)).unwrap().value() == x0);
    let time = delay + 0.7;
    let got = delayed.step(t(time), d(x0), d(x1)).unwrap().value();
    let want = x1 + (x0 - x1) * (-(time - delay) / tau).exp();
    assert!((got - want).abs() < 1e-14, "got {got}, want {want}");
}

#[test]
fn first_order_rise_time_is_ln9_tau_and_bandwidth() {
    let tau = 0.37;
    let resp = FirstOrderResponse::new(t(tau)).unwrap();
    let t10 = -tau * (1.0 - 0.1f64).ln();
    let t90 = -tau * (1.0 - 0.9f64).ln();
    let y10 = resp.step(t(t10), d(0.0), d(1.0)).unwrap().value();
    let y90 = resp.step(t(t90), d(0.0), d(1.0)).unwrap().value();
    assert!((y10 - 0.1).abs() < 1e-13);
    assert!((y90 - 0.9).abs() < 1e-13);
    let rise = (t90 - t10) / tau;
    assert!((rise - 9f64.ln()).abs() < 1e-12, "rise/tau = {rise}");

    let bw = resp.bandwidth().unwrap().value();
    assert!((bw - 1.0 / (TAU * tau)).abs() < 1e-15);
    // The gain at the -3 dB frequency is 1/sqrt(2).
    let (gain, _) = resp.sine_gain_phase(Frequency::new(TAU * bw)).unwrap();
    assert!((gain.value() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
}

#[test]
fn first_order_rk4_converges_at_fourth_order() {
    let tau = 0.5;
    let resp = FirstOrderResponse::new(t(tau)).unwrap();
    let x0 = -0.4;
    let x1 = 1.6;
    let end = 1.3;
    let analytic = resp.step(t(end), d(x0), d(x1)).unwrap().value();
    let input = |time: Time| if time.value() < 0.0 { d(x0) } else { d(x1) };

    let mut previous_err = None;
    let mut ratios = Vec::new();
    for &steps in &[64usize, 128, 256] {
        let dt = end / steps as f64;
        let values = resp.simulate_rk4(input, t(dt), d(x0), steps).unwrap();
        let got = values[steps].value();
        let err = (got - analytic).abs();
        assert!(err > 0.0, "exact zero error would hide the discretization");
        if let Some(prev) = previous_err {
            ratios.push(prev / err);
        }
        previous_err = Some(err);
    }
    println!(
        "first-order RK4: final error {:.3e}, ratios {:?}",
        previous_err.unwrap(),
        ratios
    );
    assert!(ratios.len() == 2);
    for (i, r) in ratios.iter().enumerate() {
        assert!(
            *r > 10.0 && *r < 22.0,
            "refinement {i}: error ratio {r} is not ~16 (fourth order)"
        );
    }
    assert!(previous_err.unwrap() < 1e-7, "final RK4 error too large");
}

#[test]
fn first_order_sine_response_matches_analytic_and_rk4() {
    let tau = 0.3;
    let delay = 0.07;
    let omega = TAU * 1.7;
    let resp = FirstOrderResponse::with_delay(t(tau), t(delay)).unwrap();

    let gain_test = 1.0 / (1.0 + (omega * tau).powi(2)).sqrt();
    let lag_test = (omega * tau).atan() + omega * delay;
    let (gain, lag) = resp.sine_gain_phase(Frequency::new(omega)).unwrap();
    assert!((gain.value() - gain_test).abs() < 1e-14);
    assert!((lag.value() - lag_test).abs() < 1e-14);

    // The delayed input is still smooth (a shifted sine), so the RK4 error
    // shows fourth-order convergence; start on the steady-state orbit.
    let plain = resp;
    let y0 = gain_test * (-lag_test).sin();
    let input = |time: Time| d((omega * time.value()).sin());
    let end = 2.0 * TAU / omega;
    let exact = |time: f64| gain_test * (omega * time - lag_test).sin();

    let mut previous_err = None;
    let mut ratios = Vec::new();
    for &steps in &[64usize, 128, 256] {
        let dt = end / steps as f64;
        let values = plain.simulate_rk4(input, t(dt), d(y0), steps).unwrap();
        let max_err = values
            .iter()
            .enumerate()
            .map(|(i, v)| (v.value() - exact(i as f64 * dt)).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err > 0.0);
        if let Some(prev) = previous_err {
            ratios.push(prev / max_err);
        }
        previous_err = Some(max_err);
    }
    for (i, r) in ratios.iter().enumerate() {
        assert!(
            *r > 10.0 && *r < 22.0,
            "sine refinement {i}: error ratio {r} is not ~16"
        );
    }
    assert!(previous_err.unwrap() < 1e-6);
}

#[test]
fn second_order_step_and_bandwidth_match_analytic() {
    let (t1, t2) = (1.0, 0.25);
    let resp = SecondOrderResponse::new(t(t1), t(t2)).unwrap();
    let x0 = 0.5;
    let x1 = 2.0;
    for &time in &[0.0, 0.1, 0.5, 2.0, 6.0] {
        let got = resp.step(t(time), d(x0), d(x1)).unwrap().value();
        let kernel = (t1 * (-time / t1).exp() - t2 * (-time / t2).exp()) / (t1 - t2);
        let want = x1 + (x0 - x1) * kernel;
        assert!(
            (got - want).abs() <= 1e-13 * want.abs().max(1.0),
            "t={time}: got {got}, want {want}"
        );
    }

    // Equal time constants approach the critically damped limit.
    let tau = 0.6;
    let equal = SecondOrderResponse::new(t(tau), t(tau)).unwrap();
    let time = 0.9;
    let got = equal.step(t(time), d(0.0), d(1.0)).unwrap().value();
    let want = 1.0 - (1.0 + time / tau) * (-time / tau).exp();
    assert!((got - want).abs() < 1e-13);
    // Nearly equal time constants should agree with the equal limit.
    let nearly = SecondOrderResponse::new(t(tau), t(tau * (1.0 + 1e-11))).unwrap();
    let got_nearly = nearly.step(t(time), d(0.0), d(1.0)).unwrap().value();
    assert!(
        (got_nearly - want).abs() < 1e-9,
        "got {got_nearly} vs {want}"
    );

    // -3 dB bandwidth: gain at f_b must be 1/sqrt(2).
    let fb = resp.bandwidth().unwrap().value();
    let (gain_at_fb, _) = resp.sine_gain_phase(Frequency::new(TAU * fb)).unwrap();
    assert!(
        (gain_at_fb.value() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-13,
        "gain at bandwidth {}",
        gain_at_fb.value()
    );
    // Equal-tau analytic bandwidth formula.
    let fb_equal = equal.bandwidth().unwrap().value();
    let want_fb = (2f64.sqrt() - 1.0).sqrt() / (TAU * tau);
    assert!((fb_equal - want_fb).abs() < 1e-14);
}

#[test]
fn second_order_sine_response_matches_analytic_and_rk4() {
    let (t1, t2) = (0.5, 0.18);
    let omega = TAU * 1.3;
    let resp = SecondOrderResponse::new(t(t1), t(t2)).unwrap();

    let real = 1.0 - omega * omega * t1 * t2;
    let imag = omega * (t1 + t2);
    let gain_test = 1.0 / real.hypot(imag);
    let lag_test = imag.atan2(real);
    let (gain, lag) = resp.sine_gain_phase(Frequency::new(omega)).unwrap();
    assert!((gain.value() - gain_test).abs() < 1e-14);
    assert!((lag.value() - lag_test).abs() < 1e-14);

    // Stage 1 steady state for the periodic orbit.
    let g1 = 1.0 / (1.0 + (omega * t1).powi(2)).sqrt();
    let l1 = (omega * t1).atan();
    let u0 = g1 * (-l1).sin();
    let y0 = gain_test * (-lag_test).sin();
    let input = |time: Time| d((omega * time.value()).sin());
    let end = 2.0 * TAU / omega;
    let exact = |time: f64| gain_test * (omega * time - lag_test).sin();

    let mut previous_err = None;
    let mut ratios = Vec::new();
    for &steps in &[64usize, 128, 256] {
        let dt = end / steps as f64;
        let values = resp
            .simulate_rk4(input, t(dt), d(u0), d(y0), steps)
            .unwrap();
        let max_err = values
            .iter()
            .enumerate()
            .map(|(i, v)| (v.value() - exact(i as f64 * dt)).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err > 0.0);
        if let Some(prev) = previous_err {
            ratios.push(prev / max_err);
        }
        previous_err = Some(max_err);
    }
    for (i, r) in ratios.iter().enumerate() {
        assert!(
            *r > 10.0 && *r < 22.0,
            "second-order sine refinement {i}: ratio {r}"
        );
    }
    assert!(previous_err.unwrap() < 1e-6);
}

#[test]
fn second_order_step_rk4_converges() {
    let resp = SecondOrderResponse::new(t(0.4), t(0.15)).unwrap();
    let x0 = 0.2;
    let x1 = 1.1;
    let end = 1.0;
    let analytic = resp.step(t(end), d(x0), d(x1)).unwrap().value();
    let input = |time: Time| if time.value() < 0.0 { d(x0) } else { d(x1) };
    let mut previous_err = None;
    let mut ratios = Vec::new();
    for &steps in &[64usize, 128, 256] {
        let dt = end / steps as f64;
        let values = resp
            .simulate_rk4(input, t(dt), d(x0), d(x0), steps)
            .unwrap();
        let err = (values[steps].value() - analytic).abs();
        assert!(err > 0.0);
        if let Some(prev) = previous_err {
            ratios.push(prev / err);
        }
        previous_err = Some(err);
    }
    for (i, r) in ratios.iter().enumerate() {
        assert!(
            *r > 10.0 && *r < 22.0,
            "second-order RK4 refinement {i}: ratio {r}"
        );
    }
    assert!(previous_err.unwrap() < 1e-6);
}

#[test]
fn invalid_response_parameters_are_rejected() {
    assert!(FirstOrderResponse::new(t(0.0)).is_err());
    assert!(FirstOrderResponse::new(t(-1.0)).is_err());
    assert!(FirstOrderResponse::new(t(f64::NAN)).is_err());
    assert!(FirstOrderResponse::with_delay(t(1.0), t(-0.1)).is_err());
    assert!(SecondOrderResponse::new(t(0.0), t(1.0)).is_err());
    assert!(SecondOrderResponse::new(t(1.0), t(-1.0)).is_err());
    let resp = FirstOrderResponse::new(t(1.0)).unwrap();
    assert!(resp.step(t(-0.1), d(0.0), d(1.0)).is_err());
    assert!(resp.sine_gain_phase(Frequency::new(-1.0)).is_err());
    assert!(resp.simulate_rk4(|_| d(0.0), t(0.0), d(0.0), 4).is_err());
    assert!(resp.simulate_rk4(|_| d(0.0), t(0.1), d(0.0), 0).is_err());
}
