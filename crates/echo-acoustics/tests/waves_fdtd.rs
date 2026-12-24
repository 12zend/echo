//! Tests for the 2-D staggered FDTD (`waves::fdtd`).
//!
//! Reference values are independent of the solver:
//! - rigid box, mode `p = cos(πx/L)`: exact period `2L/c`,
//! - energy conservation (diagnostic, bounded drift),
//! - stability limit `S ≤ 1/√2`,
//! - the sponge absorbs an outgoing pulse.
//!
//! Terms: PH-17-001, PH-17-002, PH-17-004, PH-17-005

use core::f64::consts::PI;

use echo_acoustics::waves::Medium;
use echo_acoustics::waves::fdtd::{FdtdError, Grid2d};
use echo_core::units::{Density, Length, Pressure, Velocity};

fn air() -> Medium {
    Medium::new(Density::new(1.2), Velocity::new(343.0))
}

/// Measures the period of the first rigid-box mode `p = cos(πx/L)` with the
/// time of `half_periods` sign changes at the probe (linear interpolation).
fn measured_period(n: usize, half_periods: usize) -> f64 {
    let len = 1.0;
    let h = len / n as f64;
    let medium = air();
    let mut g = Grid2d::new(n, 4, Length::new(h), medium, 0.5).unwrap();
    g.set_initial_pressure(|x, _y| Pressure::new((PI * x.value() / len).cos()));
    let probe = n / 4; // x ≈ L/4, where the mode is nonzero
    let mut prev = g.pressure(probe, 1).value();
    let mut t_prev = 0.0;
    let mut crossings = Vec::new();
    let max_steps = 200_000u64;
    let mut taken = 0u64;
    while crossings.len() < half_periods + 1 {
        assert!(
            taken < max_steps,
            "too few zero crossings within {max_steps} steps"
        );
        taken += 1;
        g.step();
        let now = g.pressure(probe, 1).value();
        let t_now = g.time().value();
        if prev * now < 0.0 {
            // Linear interpolation of the zero crossing between the two steps.
            let frac = prev / (prev - now);
            crossings.push(t_prev + frac * (t_now - t_prev));
        }
        prev = now;
        t_prev = t_now;
    }
    let m = crossings.len() - 1;
    2.0 * (crossings[m] - crossings[0]) / m as f64
}

#[test]
fn rigid_box_mode_period_converges_second_order() {
    // The exact period of the first mode of a rigid box of length L is 2L/c.
    let exact = 2.0 * 1.0 / 343.0;
    let mut errors = Vec::new();
    for n in [16usize, 32, 64, 128] {
        let t = measured_period(n, 20);
        errors.push((t - exact).abs() / exact);
    }
    eprintln!("period relative errors for n=16,32,64,128: {errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (3.5..4.5).contains(&ratio),
            "error ratio {ratio} is not second order; errors {errors:?}"
        );
    }
    // The error must also be small in absolute terms at the finest grid.
    assert!(errors[3] < 1e-4, "finest error {}", errors[3]);
}

#[test]
fn stability_limit_is_enforced() {
    let err = Grid2d::new(8, 8, Length::new(0.1), air(), 0.8).unwrap_err();
    assert!(matches!(err, FdtdError::UnstableCourant(_)));
    assert!(Grid2d::new(8, 8, Length::new(0.1), air(), 0.70).is_ok());
}

#[test]
fn energy_is_nearly_conserved_in_a_rigid_box() {
    let n = 48;
    let h = 0.02;
    let mut g = Grid2d::new(n, n, Length::new(h), air(), 0.5).unwrap();
    let c = 0.5 * (n as f64) * h;
    g.set_initial_pressure(|x, y| {
        let r2 = (x.value() - c).powi(2) + (y.value() - c).powi(2);
        Pressure::new(10.0 * (-r2 / (2.0 * 0.05f64.powi(2))).exp())
    });
    // Reference after one step: the leapfrog energy is exact from there on.
    g.step();
    let e0 = g.energy().value();
    let mut max_dev: f64 = 0.0;
    for _ in 0..2000 {
        g.step();
        let dev = (g.energy().value() - e0).abs() / e0;
        max_dev = max_dev.max(dev);
    }
    // Staggered leapfrog conserves a modified energy; the diagnostic drifts by
    // O(S²) at the half-step offset. The bound is measured, not claimed exact.
    eprintln!("max relative energy deviation over 2000 steps: {max_dev:e}");
    assert!(max_dev < 2e-2, "max relative energy deviation {max_dev}");
}

/// Energy fraction left after a 2-D pulse has been run for 600 steps on a square
/// domain. A sponge of width `width` (cells) and rate `sigma_max` is used, or no
/// sponge when `sigma_max` is zero.
fn pulse_residual(width: usize, sigma_max: f64) -> f64 {
    let n = 120usize;
    let h = 0.01;
    let mut g = Grid2d::new(n, n, Length::new(h), air(), 0.5).unwrap();
    if sigma_max > 0.0 {
        g = g.with_sponge(width, sigma_max);
    }
    let c = 0.5 * n as f64 * h;
    g.set_initial_pressure(|x, y| {
        let r2 = (x.value() - c).powi(2) + (y.value() - c).powi(2);
        Pressure::new(10.0 * (-r2 / (2.0 * 0.03f64.powi(2))).exp())
    });
    g.step();
    let e0 = g.energy().value();
    g.run(600);
    g.energy().value() / e0
}

#[test]
fn sponge_absorbs_an_outgoing_pulse() {
    let with_sponge = pulse_residual(20, 2000.0);
    let without = pulse_residual(20, 0.0);
    eprintln!("residual energy: with sponge {with_sponge:e}, rigid box control {without:e}");
    // The control keeps almost all energy (rigid walls); the sponge removes it.
    assert!(
        without > 0.9,
        "control should conserve energy, got {without}"
    );
    assert!(with_sponge < 0.05, "sponge residual fraction {with_sponge}");
}
