//! Tests for brake squeal one- and two-degree-of-freedom models.
//! Terms: PH-25-010

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use echo_core::units::{Dimensionless, Force, Mass};
use echo_mech::oscillation::DampingCoefficient;
use echo_mech::oscillator::SpringConstant;
use echo_mech::wear::squeal::{
    FrictionVelocitySlope, effective_damping, slider_growth_rate, two_dof_critical_friction,
    two_dof_eigenvalues_squared, two_dof_flutter,
};

fn rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err <= tol,
        "{label}: {actual:e} vs {expected:e} (rel {err:e})"
    );
}

#[test]
fn one_dof_effective_damping_and_growth_rate() {
    let c = DampingCoefficient::new(10.0);
    let n = Force::new(1000.0);
    let slope = FrictionVelocitySlope::new(-0.01);
    let c_eff = effective_damping(c, n, slope).unwrap().value();
    rel(c_eff, 0.0, 1e-12, "card c_eff zero threshold");
    let slope2 = FrictionVelocitySlope::new(-0.02);
    let c_eff2 = effective_damping(c, n, slope2).unwrap().value();
    rel(c_eff2, -10.0, 1e-12, "card c_eff negative");
    let growth = slider_growth_rate(Mass::new(1.0), c, n, slope2)
        .unwrap()
        .value();
    rel(growth, 5.0, 1e-12, "growth rate -c_eff/(2m)");
    let stable = slider_growth_rate(Mass::new(1.0), c, n, slope)
        .unwrap()
        .value();
    rel(stable, 0.0, 1e-12, "stable threshold growth");
    // Frequency of the oscillator.
    let freq = echo_mech::wear::squeal::slider_natural_frequency(
        Mass::new(2.0),
        SpringConstant::new(50.0),
    )
    .unwrap()
    .value();
    rel(freq, 5.0, 1e-12, "sqrt(k/m)");
}

#[test]
fn two_dof_mode_coupling_threshold_and_closed_form() {
    let m = 1.0;
    let k = 5.0e9;
    let masses = [Mass::new(m), Mass::new(m)];
    let stiffnesses = [SpringConstant::new(k), SpringConstant::new(k)];
    let coupling = SpringConstant::new(k);
    let mu_c = two_dof_critical_friction(masses, stiffnesses, coupling)
        .unwrap()
        .value();
    rel(mu_c, 0.5, 1e-12, "equal-system critical friction");
    // Below threshold: real lambda^2 roots, no growth.
    let below = two_dof_flutter(masses, stiffnesses, coupling, Dimensionless::new(0.49)).unwrap();
    assert!(!below.unstable, "below threshold must be stable");
    rel(below.growth_rate.value(), 0.0, 1e-12, "stable growth rate");
    // Above threshold: complex roots, positive real part of lambda.
    let mu = 0.6;
    let above = two_dof_flutter(masses, stiffnesses, coupling, Dimensionless::new(mu)).unwrap();
    assert!(above.unstable, "above threshold must be unstable");
    let w0 = (k / m).sqrt();
    let growth_expected = w0 * (((2.0 * mu).sqrt() - 1.0) / 2.0).sqrt();
    let freq_expected = w0 * (((2.0 * mu).sqrt() + 1.0) / 2.0).sqrt();
    rel(
        above.growth_rate.value(),
        growth_expected,
        1e-12,
        "flutter growth rate",
    );
    rel(
        above.frequency.value(),
        freq_expected,
        1e-12,
        "flutter frequency",
    );
    // Card example: dmu/dv = 0 but mu > mu_c still gives complex conjugate roots.
    let roots =
        two_dof_eigenvalues_squared(masses, stiffnesses, coupling, Dimensionless::new(mu)).unwrap();
    assert!((roots[0].im).abs() > 0.0);
    rel(roots[0].re, roots[1].re, 1e-12, "conjugate real parts");
    rel(
        (roots[0].im + roots[1].im).abs(),
        0.0,
        1e-12,
        "conjugate imaginary parts",
    );
    let _ = (FRAC_1_SQRT_2, PI);
}
