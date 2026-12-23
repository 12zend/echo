//! Tests for coupled linear oscillators:
//!
//! - Normal frequencies for a two-mass chain with unequal masses and three
//!   different springs are compared with the roots of the analytic quadratic
//!   determinant `det(K - omega^2 M) = 0`.
//! - Mode shapes satisfy `K phi = omega^2 M phi` and mass-weighted orthogonality.
//! - Equal masses and springs reproduce `sqrt(k/m)` and `sqrt(3k/m)`.
//! - Two weakly coupled equal oscillators show beats; velocity Verlet
//!   trajectories agree with the closed-form beat solution, including the
//!   energy-transfer time `pi / (omega_2 - omega_1)`.
//!
//! Terms: PH-03-046, PH-03-057

use std::f64::consts::TAU;

use echo_core::units::{Length, Mass, Time, Velocity};
use echo_mech::oscillation::coupled::CoupledOscillator;
use echo_mech::oscillator::SpringConstant;

fn spring(value: f64) -> SpringConstant {
    SpringConstant::new(value)
}

#[test]
fn unequal_masses_and_springs_match_analytic_quadratic() {
    let masses = vec![Mass::new(1.0), Mass::new(3.0)];
    let (k1, k2, k3) = (2.0_f64, 5.0, 1.5);
    let stiffness = vec![
        vec![spring(k1 + k2), spring(-k2)],
        vec![spring(-k2), spring(k2 + k3)],
    ];
    let system = CoupledOscillator::new(masses.clone(), stiffness.clone()).unwrap();
    let modes = system.modes().unwrap();

    let (m1, m2) = (masses[0].value(), masses[1].value());
    // det([[k1+k2 - m1 λ, -k2], [-k2, k2+k3 - m2 λ]]) = 0
    let a = m1 * m2;
    let b = -(m1 * (k2 + k3) + m2 * (k1 + k2));
    let c = (k1 + k2) * (k2 + k3) - k2 * k2;
    let discriminant = (b * b - 4.0 * a * c).sqrt();
    let lambda1 = (-b - discriminant) / (2.0 * a);
    let lambda2 = (-b + discriminant) / (2.0 * a);
    let expected = [lambda1.sqrt(), lambda2.sqrt()];
    for (index, omega) in modes.frequencies.iter().enumerate() {
        let rel = (omega.value() - expected[index]).abs() / expected[index];
        assert!(
            rel < 1e-9,
            "mode {index}: got {}, expected {}, rel {rel}",
            omega.value(),
            expected[index]
        );
    }

    // Eigen-equation residual and mass-weighted orthogonality.
    for (mode_index, shape) in modes.shapes.iter().enumerate() {
        let omega2 = modes.frequencies[mode_index].value().powi(2);
        let mut lhs = [0.0_f64; 2];
        for i in 0..2 {
            for j in 0..2 {
                lhs[i] += stiffness[i][j].value() * shape[j].value();
            }
            let rhs = omega2 * masses[i].value() * shape[i].value();
            let scale = lhs[i].abs().max(rhs.abs()).max(1e-12);
            assert!(
                (lhs[i] - rhs).abs() / scale < 1e-9,
                "mode {mode_index} component {i}: K phi = {}, omega^2 M phi = {rhs}",
                lhs[i]
            );
        }
    }
    let inner = |a: &[echo_core::units::Dimensionless], b: &[echo_core::units::Dimensionless]| {
        (0..masses.len())
            .map(|i| masses[i].value() * a[i].value() * b[i].value())
            .sum::<f64>()
    };
    let norm0 = inner(&modes.shapes[0], &modes.shapes[0]);
    let norm1 = inner(&modes.shapes[1], &modes.shapes[1]);
    let dot = inner(&modes.shapes[0], &modes.shapes[1]);
    assert!(
        dot.abs() / (norm0 * norm1).sqrt() < 1e-9,
        "mass-weighted orthogonality: dot {dot}, norms {norm0}, {norm1}"
    );
}

#[test]
fn equal_masses_and_springs_match_sqrt_k_over_m_and_sqrt_3k_over_m() {
    let m = 0.7_f64;
    let k = 2.5_f64;
    let stiffness = vec![
        vec![spring(2.0 * k), spring(-k)],
        vec![spring(-k), spring(2.0 * k)],
    ];
    let system = CoupledOscillator::new(vec![Mass::new(m), Mass::new(m)], stiffness).unwrap();
    let modes = system.modes().unwrap();
    let omega1 = (k / m).sqrt();
    let omega2 = (3.0 * k / m).sqrt();
    assert!((modes.frequencies[0].value() - omega1).abs() / omega1 < 1e-9);
    assert!((modes.frequencies[1].value() - omega2).abs() / omega2 < 1e-9);
    // Symmetric and antisymmetric mode shapes.
    assert!((modes.shapes[0][0].value() - modes.shapes[0][1].value()).abs() < 1e-9);
    assert!((modes.shapes[1][0].value() + modes.shapes[1][1].value()).abs() < 1e-9);
}

#[test]
fn beats_match_closed_form_and_transfer_energy_on_half_beat_period() {
    let m = 1.0_f64;
    let k0 = 4.0_f64;
    let coupling = 0.25_f64;
    let stiffness = vec![
        vec![spring(k0 + coupling), spring(-coupling)],
        vec![spring(-coupling), spring(k0 + coupling)],
    ];
    let system = CoupledOscillator::new(vec![Mass::new(m), Mass::new(m)], stiffness).unwrap();
    let modes = system.modes().unwrap();
    let omega1 = modes.frequencies[0].value();
    let omega2 = modes.frequencies[1].value();
    assert!((omega1 - (k0 / m).sqrt()).abs() < 1e-9);
    assert!((omega2 - ((k0 + 2.0 * coupling) / m).sqrt()).abs() < 1e-9);
    let delta = omega2 - omega1;
    let beat_period = TAU / delta;
    let amplitude = 0.2_f64;

    let dt = 0.002_f64;
    let steps = (2.0 * beat_period / dt).round() as usize;
    let mut x = vec![Length::new(amplitude), Length::new(0.0)];
    let mut v = vec![Velocity::new(0.0), Velocity::new(0.0)];
    let initial_energy = system.energy(&x, &v).unwrap().value();
    let mut max_abs_x2 = 0.0_f64;
    let mut min_abs_x1_near_half_beat = f64::INFINITY;
    let mut max_energy_error = 0.0_f64;
    let half_beat = 0.5 * beat_period;

    for step in 0..=steps {
        let t = step as f64 * dt;
        let x1_exact = 0.5 * amplitude * ((omega1 * t).cos() + (omega2 * t).cos());
        let x2_exact = 0.5 * amplitude * ((omega1 * t).cos() - (omega2 * t).cos());
        let scale = amplitude;
        assert!(
            (x[0].value() - x1_exact).abs() < 5e-4 * scale,
            "step {step}, t {t}: x1 {} vs {x1_exact}",
            x[0].value()
        );
        assert!(
            (x[1].value() - x2_exact).abs() < 5e-4 * scale,
            "step {step}, t {t}: x2 {} vs {x2_exact}",
            x[1].value()
        );
        max_abs_x2 = max_abs_x2.max(x[1].value().abs());
        if (t - half_beat).abs() <= 0.5 * dt {
            min_abs_x1_near_half_beat = min_abs_x1_near_half_beat.min(x[0].value().abs());
        }
        let energy_error =
            (system.energy(&x, &v).unwrap().value() - initial_energy).abs() / initial_energy;
        max_energy_error = max_energy_error.max(energy_error);
        if step < steps {
            system.verlet_step(&mut x, &mut v, Time::new(dt)).unwrap();
        }
    }

    assert!(
        min_abs_x1_near_half_beat < 5e-4 * amplitude,
        "x1 envelope should vanish near half beat period {half_beat}, got {min_abs_x1_near_half_beat}"
    );
    assert!(
        max_abs_x2 > (1.0 - 2e-3) * amplitude,
        "maximum |x2| {max_abs_x2} should approach {amplitude}"
    );
    assert!(
        max_energy_error < 1e-4,
        "energy relative error {max_energy_error} over two beat periods"
    );
}

#[test]
fn invalid_coupled_system_is_rejected() {
    let masses = vec![Mass::new(1.0), Mass::new(1.0)];
    let asymmetric = vec![
        vec![spring(2.0), spring(-1.0)],
        vec![spring(-0.5), spring(2.0)],
    ];
    assert!(CoupledOscillator::new(masses.clone(), asymmetric).is_err());
    let wrong_shape = vec![vec![spring(1.0)]];
    assert!(CoupledOscillator::new(masses, wrong_shape).is_err());
    assert!(CoupledOscillator::new(vec![Mass::new(0.0)], vec![vec![spring(1.0)]]).is_err());
    // Indefinite stiffness matrix cannot support oscillations.
    let negative = CoupledOscillator::new(vec![Mass::new(1.0)], vec![vec![spring(-1.0)]]).unwrap();
    assert!(negative.modes().is_err());
}
