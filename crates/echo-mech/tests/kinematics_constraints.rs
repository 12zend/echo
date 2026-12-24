//! Model tests of centre-of-mass and constrained motion (PH-03-012, PH-03-014).

use echo_core::units::{
    Acceleration, Dimensionless, Force, Length, Mass, Momentum, Time, Velocity,
};
use echo_mech::kinematics::Stiffness;
use echo_mech::kinematics::constraints::{
    InclineState, PointMass2, center_of_mass, force_from_impulse, incline_project_step,
    pair_spring_step, total_momentum,
};

#[test]
fn centre_of_mass_and_momentum_of_two_masses() {
    let points = [
        PointMass2 {
            mass: Mass::new(1.0),
            position: [Length::new(0.0), Length::new(2.0)],
            velocity: [Velocity::new(1.0), Velocity::new(0.0)],
        },
        PointMass2 {
            mass: Mass::new(3.0),
            position: [Length::new(4.0), Length::new(0.0)],
            velocity: [Velocity::new(-1.0), Velocity::new(2.0)],
        },
    ];
    let (r, v) = center_of_mass(&points).unwrap();
    assert!((r[0].value() - 3.0).abs() < 1e-14);
    assert!((r[1].value() - 0.5).abs() < 1e-14);
    assert!((v[0].value() + 0.5).abs() < 1e-14);
    assert!((v[1].value() - 1.5).abs() < 1e-14);
    let p = total_momentum(&points).unwrap();
    assert!((p[0].value() + 2.0).abs() < 1e-14);
    assert!((p[1].value() - 6.0).abs() < 1e-14);
    assert!(center_of_mass(&[]).is_err());
}

#[test]
fn internal_spring_does_not_change_centre_of_mass_trajectory() {
    let ma = Mass::new(1.5);
    let mb = Mass::new(0.7);
    let a0 = PointMass2 {
        mass: ma,
        position: [Length::new(-0.4), Length::new(1.2)],
        velocity: [Velocity::new(1.0), Velocity::new(2.0)],
    };
    let b0 = PointMass2 {
        mass: mb,
        position: [Length::new(0.6), Length::new(0.8)],
        velocity: [Velocity::new(-0.5), Velocity::new(-1.0)],
    };
    let g = Acceleration::new(9.8);
    let gravity = [Acceleration::new(0.0), Acceleration::new(-g.value())];
    let stiffness = Stiffness::new(25.0);
    let rest = Length::new(1.0);
    let dt = Time::new(0.001);
    let steps = 1000usize;
    let (r0, v0) = center_of_mass(&[a0, b0]).unwrap();
    let p0 = total_momentum(&[a0, b0]).unwrap();
    let mut a = a0;
    let mut b = b0;
    for _ in 0..steps {
        let (an, bn) = pair_spring_step(a, b, stiffness, rest, gravity, dt).unwrap();
        a = an;
        b = bn;
    }
    let t = Time::new(steps as f64 * dt.value());
    let (r, v) = center_of_mass(&[a, b]).unwrap();
    let p = total_momentum(&[a, b]).unwrap();
    let expected_x = r0[0].value() + v0[0].value() * t.value();
    let expected_y =
        r0[1].value() + v0[1].value() * t.value() - 0.5 * g.value() * t.value() * t.value();
    assert!((r[0].value() - expected_x).abs() < 1e-10);
    assert!((r[1].value() - expected_y).abs() < 1e-10);
    assert!((v[1].value() - (v0[1].value() - g.value() * t.value())).abs() < 1e-10);
    assert!((p[0].value() - p0[0].value()).abs() < 1e-10);
    assert!(
        (p[1].value() - (p0[1].value() - (ma.value() + mb.value()) * g.value() * t.value())).abs()
            < 1e-9
    );
}

#[test]
fn incline_projection_gives_g_sin_theta_and_zero_work() {
    let theta = Dimensionless::new(0.5_f64);
    let g = Acceleration::new(9.8);
    let m = Mass::new(2.0);
    let dt = Time::new(1e-3);
    let mut state = InclineState {
        mass: m,
        position: [Length::new(0.0), Length::new(0.0)],
        velocity: [Velocity::new(0.0), Velocity::new(0.0)],
    };
    let normal = [theta.value().sin(), theta.value().cos()];
    let tangent = [theta.value().cos(), -theta.value().sin()];
    let mut max_violation = 0.0_f64;
    let mut work = 0.0_f64;
    let mut max_force_rel = 0.0_f64;
    let steps = 500usize;
    for _ in 0..steps {
        let out = incline_project_step(state, g, theta, dt).unwrap();
        state = out.state;
        let violation =
            (state.position[0].value() * normal[0] + state.position[1].value() * normal[1]).abs();
        max_violation = max_violation.max(violation);
        work += out.constraint_work.value();
        let force = force_from_impulse(out.constraint_impulse, dt).unwrap();
        let fmag = (force[0].value().powi(2) + force[1].value().powi(2)).sqrt();
        let expected = m.value() * g.value() * theta.value().cos();
        max_force_rel = max_force_rel.max((fmag - expected).abs() / expected);
    }
    let speed_end = state.velocity[0].value() * tangent[0] + state.velocity[1].value() * tangent[1];
    let measured_accel = speed_end / (steps as f64 * dt.value());
    let expected_accel = g.value() * theta.value().sin();
    assert!((measured_accel - expected_accel).abs() / expected_accel < 1e-12);
    assert!(max_violation < 1e-12);
    assert!(work.abs() < 1e-10);
    assert!(max_force_rel < 1e-10);
    let _: Force = force_from_impulse([Momentum::new(1.0), Momentum::new(0.0)], dt).unwrap()[0];
    assert!(incline_project_step(state, g, Dimensionless::new(0.0), dt).is_err());
}
