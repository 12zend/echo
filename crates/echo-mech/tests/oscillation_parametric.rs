//! Tests for parametric excitation (Mathieu equation):
//!
//! - At primary resonance `gamma = 2 omega0`, the Floquet growth rate is
//!   compared with the perturbation result `s ~ h omega0 / 4` for small `h`.
//! - Away from resonance (`gamma = 3 omega0`, small `h`) the monodromy is
//!   symplectic and stable (`|trace| <= 2`), growth rate zero.
//! - The primary instability boundaries are computed independently by a
//!   truncated Hill determinant over odd Fourier harmonics
//!   (`(a - n^2) c_n - q (c_{n-2} + c_{n+2}) = 0`, `a = 4/rho^2`,
//!   `q = -2 h / rho^2`) and compared with the monodromy trace (`|trace| = 2`)
//!   and with bisected monodromy boundaries.
//! - The physical RK4 `step` reproduces the dimensionless monodromy.
//!
//! Terms: PH-03-047

use std::f64::consts::TAU;

use echo_core::units::{Dimensionless, Length, Time, Velocity};
use echo_mech::oscillation::AngularFrequency;
use echo_mech::oscillation::parametric::MathieuOscillator;

/// Hill determinant for the odd (anti-periodic in z) Fourier subspace of
/// `x_zz + (a - 2 q cos 2z) x = 0`, truncated at odd harmonics
/// `|n| <= 2 M - 1`.
fn hill_determinant(a: f64, q: f64, half_order: usize) -> f64 {
    let count = 2 * half_order;
    let mut previous_two = 1.0_f64;
    let mut previous_one = 1.0_f64;
    for index in 0..count {
        let n = -(2 * half_order as i64 - 1) + 2 * index as i64;
        let diagonal = a - (n * n) as f64;
        let current = if index == 0 {
            diagonal
        } else {
            diagonal * previous_one - q * q * previous_two
        };
        previous_two = previous_one;
        previous_one = current;
    }
    previous_one
}

/// Solves `Hill(a, q = -h a / 2) = 0` for the two primary boundaries near a = 1.
fn hill_primary_boundaries(h: f64) -> [f64; 2] {
    let function = |a: f64| hill_determinant(a, -0.5 * h * a, 12);
    let mut roots = Vec::new();
    let samples = 6000usize;
    let mut x_prev = 0.7;
    let mut f_prev = function(x_prev);
    for index in 1..=samples {
        let x = 0.7 + 0.6 * index as f64 / samples as f64;
        let f = function(x);
        if f_prev == 0.0 || f_prev * f < 0.0 {
            let mut lo = x_prev;
            let mut hi = x;
            let mut f_lo = f_prev;
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let f_mid = function(mid);
                if f_lo * f_mid <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    f_lo = f_mid;
                }
            }
            roots.push(0.5 * (lo + hi));
        }
        x_prev = x;
        f_prev = f;
    }
    assert_eq!(
        roots.len(),
        2,
        "expected two primary Mathieu boundaries, got {roots:?}"
    );
    [roots[0], roots[1]]
}

fn oscillator(omega0: f64, h: f64, gamma: f64) -> MathieuOscillator {
    MathieuOscillator::new(
        AngularFrequency::new(omega0),
        Dimensionless::new(h),
        AngularFrequency::new(gamma),
    )
    .unwrap()
}

#[test]
fn primary_resonance_growth_rate_matches_perturbation_for_small_h() {
    let omega0 = 2.5_f64;
    let gamma = 2.0 * omega0;
    for h in [0.04_f64, 0.1] {
        let osc = oscillator(omega0, h, gamma);
        let analysis = osc.floquet().unwrap();
        assert!(
            analysis.unstable,
            "h {h}: primary resonance should be unstable"
        );
        assert!(
            (analysis.determinant - 1.0).abs() < 1e-10,
            "h {h}: monodromy determinant {}",
            analysis.determinant
        );
        let expected = 0.25 * h * omega0;
        let rel = (analysis.growth_rate.value() - expected).abs() / expected;
        let tolerance = if h <= 0.04 { 1e-4 } else { 5e-4 };
        assert!(
            rel < tolerance,
            "h {h}: growth {} vs h omega0 / 4 = {expected}, rel {rel}",
            analysis.growth_rate.value()
        );
        // Growth rate must be positive and scale linearly with omega0 at fixed h.
        let omega_double = oscillator(2.0 * omega0, h, 4.0 * omega0);
        let doubled = omega_double.floquet().unwrap().growth_rate.value();
        assert!((doubled / analysis.growth_rate.value() - 2.0).abs() < 1e-3);
    }
}

#[test]
fn off_resonance_is_stable_with_unit_circle_multipliers() {
    let omega0 = 1.9_f64;
    let h = 0.05;
    let osc = oscillator(omega0, h, 3.0 * omega0);
    let analysis = osc.floquet().unwrap();
    assert!(!analysis.unstable);
    assert_eq!(analysis.growth_rate.value(), 0.0);
    assert!(analysis.trace.abs() < 2.0);
    assert!((analysis.determinant - 1.0).abs() < 1e-10);

    // Direct integration remains bounded over 20 drive periods.
    let period = TAU / (3.0 * omega0);
    let dt = period / 1024.0;
    let mut x = Length::new(0.1);
    let mut v = Velocity::new(0.0);
    let mut t = 0.0;
    let mut max_abs = 0.0_f64;
    for _ in 0..(20 * 1024) {
        (x, v) = osc.step(x, v, Time::new(t), Time::new(dt)).unwrap();
        t += dt;
        max_abs = max_abs.max(x.value().abs());
    }
    assert!(
        max_abs < 0.1 * 1.5,
        "off-resonance amplitude grew to {max_abs}"
    );
}

#[test]
fn primary_boundaries_match_independent_hill_determinant() {
    let omega0 = 2.2_f64;
    let h = 0.12_f64;
    let [a_low, a_high] = hill_primary_boundaries(h);
    // a = 4 / rho^2, rho = gamma / omega0  =>  gamma = 2 omega0 / sqrt(a).
    let gamma_low = 2.0 * omega0 / a_high.sqrt();
    let gamma_high = 2.0 * omega0 / a_low.sqrt();

    for gamma in [gamma_low, gamma_high] {
        let osc = oscillator(omega0, h, gamma);
        let analysis = osc.floquet().unwrap();
        let boundary_residual = (analysis.trace.abs() - 2.0).abs();
        assert!(
            boundary_residual < 1e-8,
            "gamma {gamma}: |trace| = {}, residual {boundary_residual}",
            analysis.trace.abs()
        );
    }

    let middle = 0.5 * (gamma_low + gamma_high);
    assert!(oscillator(omega0, h, middle).floquet().unwrap().unstable);
    assert!(
        !oscillator(omega0, h, 0.95 * gamma_low)
            .floquet()
            .unwrap()
            .unstable
    );
    assert!(
        !oscillator(omega0, h, 1.05 * gamma_high)
            .floquet()
            .unwrap()
            .unstable
    );

    // Bisect the monodromy boundary (trace = -2 for the primary tongue) on
    // both sides and compare with the Hill determinant frequency.
    let trace_at = |gamma: f64| {
        let analysis = oscillator(omega0, h, gamma).floquet().unwrap();
        analysis.trace
    };
    let bisect_boundary = |stable_gamma: f64, unstable_gamma: f64| -> f64 {
        let mut lo = stable_gamma;
        let mut hi = unstable_gamma;
        let mut f_lo = trace_at(lo) + 2.0; // positive outside the tongue
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let f_mid = trace_at(mid) + 2.0;
            if f_lo * f_mid <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
                f_lo = f_mid;
            }
        }
        0.5 * (lo + hi)
    };
    let lower_numeric = bisect_boundary(0.97 * gamma_low, middle);
    let upper_numeric = bisect_boundary(1.03 * gamma_high, middle);
    let rel_lower = (lower_numeric - gamma_low).abs() / gamma_low;
    let rel_upper = (upper_numeric - gamma_high).abs() / gamma_high;
    assert!(rel_lower < 1e-8, "lower boundary rel {rel_lower}");
    assert!(rel_upper < 1e-8, "upper boundary rel {rel_upper}");
}

#[test]
fn physical_step_reproduces_dimensionless_monodromy() {
    let omega0 = 1.3_f64;
    let h = 0.1_f64;
    let gamma = 2.0 * omega0;
    let osc = oscillator(omega0, h, gamma);
    let analysis = osc.floquet().unwrap();
    let period = TAU / gamma;
    let substeps = 2048usize;
    let dt = period / substeps as f64;
    // Column 1: x(0) = 1 m, v(0) = 0.
    let mut x = Length::new(1.0);
    let mut v = Velocity::new(0.0);
    // Column 2: x(0) = 0, v(0) = omega0 m/s (normalised v / omega0 = 1).
    let mut x_b = Length::new(0.0);
    let mut v_b = Velocity::new(omega0);
    for step in 0..substeps {
        let t = Time::new(step as f64 * dt);
        (x, v) = osc.step(x, v, t, Time::new(dt)).unwrap();
        (x_b, v_b) = osc.step(x_b, v_b, t, Time::new(dt)).unwrap();
    }
    let m = analysis.monodromy;
    assert!((x.value() - m[0][0]).abs() < 1e-8);
    assert!((v.value() / omega0 - m[1][0]).abs() < 1e-8);
    assert!((x_b.value() - m[0][1]).abs() < 1e-8);
    assert!((v_b.value() / omega0 - m[1][1]).abs() < 1e-8);
}

#[test]
fn invalid_mathieu_parameters_are_rejected() {
    assert!(
        MathieuOscillator::new(
            AngularFrequency::new(0.0),
            Dimensionless::new(0.1),
            AngularFrequency::new(1.0)
        )
        .is_err()
    );
    assert!(
        MathieuOscillator::new(
            AngularFrequency::new(1.0),
            Dimensionless::new(0.1),
            AngularFrequency::new(0.0)
        )
        .is_err()
    );
    assert!(
        MathieuOscillator::new(
            AngularFrequency::new(1.0),
            Dimensionless::new(f64::NAN),
            AngularFrequency::new(1.0)
        )
        .is_err()
    );
    let osc = oscillator(1.0, 0.1, 2.0);
    assert!(osc.monodromy_with_substeps(0).is_err());
}
