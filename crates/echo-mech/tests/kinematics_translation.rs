//! Model tests of translational motion (PH-03-001, PH-03-003, PH-03-004, PH-03-011).

use echo_core::units::{Acceleration, Energy, Force, Length, Mass, Momentum, Time, Velocity};
use echo_mech::kinematics::translation::{
    constant_acceleration_position, constant_acceleration_velocity, force_to_acceleration,
    kinetic_energy, momentum, velocity_verlet_step,
};

#[test]
fn constant_acceleration_verlet_is_exact() {
    let mass = Mass::new(2.0);
    let force = Force::new(6.0);
    let accel = force_to_acceleration(force, mass).unwrap();
    assert!((accel.value() - 3.0).abs() < 1e-15);

    let dt = Time::new(0.01);
    let mut x = Length::new(0.5);
    let mut v = Velocity::new(1.0);
    let mut t = Time::new(0.0);
    for _ in 0..100 {
        let (xn, vn) = velocity_verlet_step(x, v, t, dt, |_, _, _| accel);
        x = xn;
        v = vn;
        t = Time::new(t.value() + dt.value());
    }
    let expected_x = constant_acceleration_position(Length::new(0.5), Velocity::new(1.0), accel, t);
    let expected_v = constant_acceleration_velocity(Velocity::new(1.0), accel, t);
    assert!((x.value() - expected_x.value()).abs() < 1e-12);
    assert!((v.value() - expected_v.value()).abs() < 1e-12);
    assert!((momentum(mass, v).value() - 2.0 * v.value()).abs() < 1e-12);

    let ke: Energy = kinetic_energy(mass, v);
    assert!((ke.value() - 0.5 * 2.0 * v.value() * v.value()).abs() < 1e-12);
    let _: Momentum = momentum(mass, v);
}

#[test]
fn zero_force_motion_stays_uniform() {
    let dt = Time::new(0.005);
    let mut x = Length::new(0.0);
    let mut v = Velocity::new(4.0);
    let mut t = Time::new(0.0);
    for _ in 0..200 {
        let (xn, vn) = velocity_verlet_step(x, v, t, dt, |_, _, _| Acceleration::new(0.0));
        x = xn;
        v = vn;
        t = Time::new(t.value() + dt.value());
    }
    assert!((v.value() - 4.0).abs() < 1e-14);
    assert!((x.value() - 4.0 * t.value()).abs() < 1e-12);
}

#[test]
fn linear_drag_matches_exponential_decay() {
    let gamma = 0.7_f64;
    let dt = Time::new(1e-4);
    let mut v = Velocity::new(2.5);
    let x = Length::new(0.0);
    let mut t = Time::new(0.0);
    for _ in 0..10_000 {
        let (_, vn) = velocity_verlet_step(x, v, t, dt, |_, vel, _| {
            Acceleration::new(-gamma * vel.value())
        });
        v = vn;
        t = Time::new(t.value() + dt.value());
    }
    let expected = 2.5 * (-gamma * t.value()).exp();
    assert!((v.value() - expected).abs() / expected < 1e-6);
}

#[test]
fn rejects_bad_inputs() {
    assert!(force_to_acceleration(Force::new(1.0), Mass::new(0.0)).is_err());
    assert!(force_to_acceleration(Force::new(f64::NAN), Mass::new(1.0)).is_err());
}
