//! Reference-model tests for action, phase space, Noether charges, time reversal,
//! inertial frames and similarity (T-0331 mechanics).
//!
//! Terms: PH-01-030, PH-01-031, PH-01-032, PH-01-034, PH-01-036, PH-01-037,
//! PH-01-041

use std::f64::consts::{PI, TAU};

use echo_core::units::{Acceleration, Length, Mass, Time, Velocity};
use echo_validate::foundations_b::mechanics::{
    TwoBodyState, angular_momentum_z, continuum_action, dimensionless_period,
    discrete_euler_lagrange_residual, euler_round_trip_error, inertial_free,
    integrate_central_pair, integrate_inertial_free, integrate_rotating_free,
    pendulum_period_analytic, pendulum_period_numeric, phase_space_area, rotating_frame_initial,
    round_trip_error, total_energy, total_momentum, variational_integrator,
};

#[test]
fn variational_integrator_matches_analytic_oscillator_and_phase_area() {
    let mass = Mass::new(1.0);
    let stiffness = 4.0_f64;
    let amp = Length::new(0.5);
    let omega = (stiffness / mass.value()).sqrt();
    let period = TAU / omega;
    let dt = Time::new(period / 2000.0);
    let steps = 2000usize;
    let path = variational_integrator(mass, stiffness, dt, steps, amp, Velocity::new(0.0));

    // Analytic solution q(t) = A cos(omega t) (independent closed form).
    let max_pos_err = path
        .times
        .iter()
        .zip(&path.positions)
        .map(|(t, q)| (q.value() - amp.value() * (omega * t.value()).cos()).abs())
        .fold(0.0f64, f64::max);
    assert!(max_pos_err < 1e-5, "max position error {max_pos_err}");

    // Discrete Euler-Lagrange stationarity at every interior point.
    let p_scale = mass.value() * omega * amp.value();
    let mut max_res = 0.0f64;
    for k in 1..steps {
        let r = discrete_euler_lagrange_residual(
            mass,
            stiffness,
            dt,
            path.positions[k - 1],
            path.positions[k],
            path.positions[k + 1],
        );
        max_res = max_res.max(r.abs());
    }
    assert!(max_res / p_scale < 1e-9, "residual {max_res}");

    // Action over T/8: integral_0^{T/8} (-E cos 2 omega t) dt = -E/(2 omega).
    let energy = 0.5 * stiffness * amp.value() * amp.value();
    let short = variational_integrator(mass, stiffness, dt, steps / 8, amp, Velocity::new(0.0));
    let action = continuum_action(mass, stiffness, &short);
    let expected_action = -energy / (2.0 * omega);
    assert!(
        (action - expected_action).abs() / expected_action.abs() < 1e-4,
        "action {action} expected {expected_action}"
    );

    // Phase-space area equals 2 pi E / omega.
    let area = phase_space_area(&path).value();
    let expected_area = 2.0 * PI * energy / omega;
    assert!(
        (area - expected_area).abs() / expected_area.abs() < 1e-4,
        "area {area} expected {expected_area}"
    );
}

#[test]
fn noether_charges_of_two_body_central_system_are_conserved() {
    let m1 = Mass::new(2.0);
    let m2 = Mass::new(1.0);
    let stiffness = 2.0_f64;
    let total = m1.value() + m2.value();
    let mu = m1.value() * m2.value() / total;
    let d = 1.0;
    let omega_rel = (stiffness / mu).sqrt();
    let v_rel = omega_rel * d;
    let v_cm = [0.1, 0.05];
    let r1 = [d * m2.value() / total, 0.0];
    let r2 = [-d * m1.value() / total, 0.0];
    let v1 = [v_cm[0], v_cm[1] + m2.value() / total * v_rel];
    let v2 = [v_cm[0], v_cm[1] - m1.value() / total * v_rel];
    let initial = TwoBodyState {
        positions: [
            [Length::new(r1[0]), Length::new(r1[1])],
            [Length::new(r2[0]), Length::new(r2[1])],
        ],
        velocities: [
            [Velocity::new(v1[0]), Velocity::new(v1[1])],
            [Velocity::new(v2[0]), Velocity::new(v2[1])],
        ],
    };
    let period = TAU / omega_rel;
    let dt = Time::new(period / 4000.0);
    let path = integrate_central_pair(m1, m2, stiffness, dt, 4000, &initial);
    let final_state = TwoBodyState {
        positions: *path.positions.last().unwrap(),
        velocities: *path.velocities.last().unwrap(),
    };

    // Translation and rotation symmetry give analytic conserved values.
    let p = total_momentum(m1, m2, &final_state);
    let p_expected = total * (v_cm[0] * v_cm[0] + v_cm[1] * v_cm[1]).sqrt();
    let p_now = (p[0].value().powi(2) + p[1].value().powi(2)).sqrt();
    assert!(
        (p_now - p_expected).abs() / p_expected < 1e-10,
        "momentum {p_now} vs {p_expected}"
    );

    let lz = angular_momentum_z(m1, m2, &final_state).value();
    let lz_expected = mu * d * v_rel;
    assert!(
        (lz - lz_expected).abs() / lz_expected.abs() < 1e-8,
        "Lz {lz} vs {lz_expected}"
    );

    let energy = total_energy(m1, m2, stiffness, &final_state).value();
    let e_expected = 0.5 * total * (v_cm[0] * v_cm[0] + v_cm[1] * v_cm[1])
        + 0.5 * mu * v_rel * v_rel
        + 0.5 * stiffness * d * d;
    assert!(
        (energy - e_expected).abs() / e_expected.abs() < 1e-6,
        "energy {energy} vs {e_expected}"
    );
}

#[test]
fn velocity_verlet_is_time_reversible_while_explicit_euler_is_not() {
    let mass = Mass::new(1.0);
    let period = 1.0;
    let omega = TAU / period;
    let stiffness = mass.value() * omega * omega;
    let dt = Time::new(period / 200.0);
    let steps = 2000usize;
    let amp = Length::new(0.5);

    let verlet = round_trip_error(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    assert!(
        verlet.position.value().abs() < 1e-10,
        "verlet position error {}",
        verlet.position.value()
    );
    assert!(
        verlet.velocity.value().abs() < 1e-10,
        "verlet velocity error {}",
        verlet.velocity.value()
    );

    let euler = euler_round_trip_error(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    assert!(
        euler.position.value().abs() > 1e-2,
        "explicit Euler should show a large round-trip error, got {}",
        euler.position.value()
    );
}

#[test]
fn rotating_frame_apparent_forces_reproduce_inertial_free_motion() {
    let r0 = [Length::new(0.6), Length::new(0.8)];
    let v0 = [Velocity::new(1.0), Velocity::new(0.0)];
    let omega = 0.05;
    let t_end = 10.0;
    let dt = Time::new(0.01);
    let steps = 1000usize;
    let scale = 1.0;

    let initial = echo_validate::foundations_b::mechanics::FrameState2 {
        position: r0,
        velocity: v0,
    };
    let inertial_num = integrate_inertial_free(initial, dt, steps);
    let inertial_exact = inertial_free(r0, v0, Time::new(t_end));
    let inertial_err = ((inertial_num.position[0].value() - inertial_exact[0].value()).powi(2)
        + (inertial_num.position[1].value() - inertial_exact[1].value()).powi(2))
    .sqrt()
        / scale;
    assert!(inertial_err < 1e-12, "inertial error {inertial_err}");

    let initial_rot = rotating_frame_initial(r0, v0, omega);
    let rotated_num = integrate_rotating_free(initial_rot, omega, dt, steps);
    let rotated_exact = echo_validate::foundations_b::mechanics::analytic_rotating_free(
        r0,
        v0,
        omega,
        Time::new(t_end),
    );
    let rotating_err = ((rotated_num.position[0].value() - rotated_exact.position[0].value())
        .powi(2)
        + (rotated_num.position[1].value() - rotated_exact.position[1].value()).powi(2))
    .sqrt()
        / scale;
    assert!(rotating_err < 1e-9, "rotating error {rotating_err}");

    // Coriolis/centrifugal signs would be wrong if omega flipped; check velocity too.
    let v_err = ((rotated_num.velocity[0].value() - rotated_exact.velocity[0].value()).powi(2)
        + (rotated_num.velocity[1].value() - rotated_exact.velocity[1].value()).powi(2))
    .sqrt();
    assert!(v_err < 1e-9, "rotating velocity error {v_err}");
}

#[test]
fn pendulum_period_and_pi_group_similarity_hold() {
    // L=1, g=pi^2 gives T=2 s exactly.
    let t_known = pendulum_period_analytic(Length::new(1.0), Acceleration::new(PI * PI));
    assert!((t_known.value() - 2.0).abs() / 2.0 < 1e-14);

    let length = Length::new(1.0);
    let gravity = Acceleration::new(9.80665);
    let analytic = pendulum_period_analytic(length, gravity);
    let dt = Time::new(analytic.value() / 4000.0);
    let (analytic_num, numeric, _) =
        pendulum_period_numeric(length, gravity, 0.01, dt, 1200).unwrap();
    assert!((analytic_num.value() - analytic.value()).abs() < 1e-15);
    assert!(
        (numeric.value() - analytic.value()).abs() / analytic.value() < 1e-6,
        "numeric period {} vs analytic {}",
        numeric.value(),
        analytic.value()
    );

    let scaled_length = Length::new(4.0 * length.value());
    let analytic_scaled = pendulum_period_analytic(scaled_length, gravity);
    let dt_scaled = Time::new(analytic_scaled.value() / 4000.0);
    let (_, numeric_scaled, _) =
        pendulum_period_numeric(scaled_length, gravity, 0.01, dt_scaled, 1200).unwrap();
    assert!(
        (numeric_scaled.value() / numeric.value() - 2.0).abs() < 1e-5,
        "period should scale as sqrt(4)=2"
    );
    let pi_base = dimensionless_period(numeric, length, gravity);
    let pi_scaled = dimensionless_period(numeric_scaled, scaled_length, gravity);
    assert!(
        (pi_scaled - pi_base).abs() / pi_base < 1e-12,
        "Pi groups {pi_scaled} vs {pi_base}"
    );
}
