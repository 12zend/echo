//! Tests for the Adler equation (PH-19-032).
//!
//! Analytic references:
//! - stable fixed point φ* = arcsin(Δω/K) for |Δω| ≤ K (Jacobian −K cos φ* < 0);
//! - slip period T = 2π / √(Δω² − K²) for |Δω| > K, from
//!   ∫₀^{2π} dφ / (Δω − K sin φ) = 2π/√(Δω² − K²).

use std::f64::consts::{PI, TAU};

use echo_complex::collective::adler::{Adler, AdlerError};
use echo_core::units::{Frequency, Time};

fn adler(dw: f64, k: f64) -> Adler {
    Adler::new(Frequency::new(dw), Frequency::new(k)).expect("valid Adler parameters")
}

fn wrap_angle(x: f64) -> f64 {
    (x + PI).rem_euclid(TAU) - PI
}

#[test]
fn rejects_invalid_parameters() {
    assert_eq!(
        Adler::new(Frequency::new(1.0), Frequency::new(0.0)),
        Err(AdlerError::NonPositiveCoupling)
    );
    let a = adler(1.0, 1.0);
    assert_eq!(
        a.step_rk4(0.0, Time::new(0.0)),
        Err(AdlerError::NonPositiveTimeStep)
    );
}

#[test]
fn fixed_point_is_stable_for_both_detuning_signs() {
    let dt = Time::new(0.005);
    for &dw in &[0.5_f64, -0.5_f64] {
        let a = adler(dw, 1.0);
        let phi_star = (dw / 1.0_f64).asin();
        assert_eq!(a.fixed_point(), Some(phi_star));
        assert!(
            a.derivative(phi_star).value().abs() < 1e-15,
            "derivative must vanish at the fixed point"
        );
        // Start far from the fixed point on both sides of the circle.
        for &phi0 in &[2.0_f64, -2.0_f64, phi_star + 0.5] {
            let final_phi = a.integrate(phi0, dt, 10_000).expect("integration");
            let err = wrap_angle(final_phi - phi_star).abs();
            assert!(
                err < 1e-6,
                "dw={dw} phi0={phi0}: final phase {final_phi} vs {phi_star}"
            );
        }
    }
}

#[test]
fn slip_period_matches_analytic_for_both_signs() {
    let k = 1.0;
    let dt = 1e-3;
    for &dw in &[2.0_f64, -2.0_f64] {
        let a = adler(dw, k);
        assert!(!a.is_locked());
        assert!(a.fixed_point().is_none());
        let expected = TAU / (dw * dw - k * k).sqrt();
        assert_eq!(a.slip_period(), Some(Time::new(expected)));
        let expected_rate = dw.signum() * (dw * dw - k * k).sqrt();
        assert!((a.mean_rate().value() - expected_rate).abs() < 1e-12);

        // March forward until the unwrapped phase has advanced by 2π.
        let mut phi = 0.0;
        let mut t = 0.0;
        let mut steps = 0usize;
        let (t_cross, phi_prev, phi_new) = loop {
            let next = a.step_rk4(phi, Time::new(dt)).expect("step");
            if dw > 0.0 && next >= TAU {
                break (t, phi, next);
            }
            if dw < 0.0 && next <= -TAU {
                break (t, phi, next);
            }
            phi = next;
            t += dt;
            steps += 1;
            assert!(steps < 1_000_000, "phase did not slip");
        };
        let target = if dw > 0.0 { TAU } else { -TAU };
        let frac = (target - phi_prev) / (phi_new - phi_prev);
        let period = t_cross + frac * dt;
        let rel = (period - expected).abs() / expected;
        assert!(
            rel < 1e-4,
            "dw={dw}: measured period {period} vs analytic {expected} (rel {rel})"
        );
    }
}

#[test]
fn lock_boundary_is_at_abs_detuning_equal_k() {
    let k = 1.0;
    // Just inside: locked, converges to the fixed point and does not wind.
    let inside = adler(0.99 * k, k);
    assert!(inside.is_locked());
    let phi_star = inside.fixed_point().expect("locked");
    let final_phi = inside
        .integrate(0.0, Time::new(0.01), 10_000)
        .expect("integration");
    assert!((final_phi - phi_star).abs() < 1e-5);
    assert_eq!(inside.mean_rate().value(), 0.0);
    assert!(inside.slip_period().is_none());

    // Just outside: slips with the analytic period (measured at the first crossing).
    let outside = adler(1.01 * k, k);
    assert!(!outside.is_locked());
    let expected = TAU / ((1.01_f64).powi(2) - k * k).sqrt();
    let dt = 1e-3;
    let mut phi = 0.0;
    let mut t = 0.0;
    let mut steps = 0usize;
    let (t_prev, phi_prev, phi_new) = loop {
        let next = outside.step_rk4(phi, Time::new(dt)).expect("step");
        if next >= TAU {
            break (t, phi, next);
        }
        phi = next;
        t += dt;
        steps += 1;
        assert!(steps < 1_000_000);
    };
    let period = t_prev + (TAU - phi_prev) / (phi_new - phi_prev) * dt;
    let rel = (period - expected).abs() / expected;
    assert!(rel < 1e-3, "outside lock: period {period} vs {expected}");
}

#[test]
fn rk4_shows_fourth_order_convergence() {
    let a = adler(2.0, 1.0);
    let duration = 2.0;
    let reference_dt = 0.00625;
    let reference = a
        .integrate(
            0.0,
            Time::new(reference_dt),
            (duration / reference_dt).round() as usize,
        )
        .expect("reference");
    let mut errors = Vec::new();
    for &dt in &[0.2_f64, 0.1, 0.05] {
        let phi = a
            .integrate(0.0, Time::new(dt), (duration / dt).round() as usize)
            .expect("step");
        errors.push((phi - reference).abs());
    }
    assert!(errors[0] > errors[1] && errors[1] > errors[2]);
    assert!(errors[2] < 1e-4, "error at dt=0.05: {}", errors[2]);
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (8.0..=24.0).contains(&ratio),
            "expected ~2^4 = 16 error reduction, got {ratio} ({:?})",
            errors
        );
    }
}
