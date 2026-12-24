//! Model tests of relative motion (PH-03-013).

use echo_core::units::{Acceleration, Energy, Length, Momentum, Time, Velocity};
use echo_mech::kinematics::AngularVelocity;
use echo_mech::kinematics::relative::{
    galilean_transform, lorentz_boost, rest_energy, rotating_apparent_acceleration,
};

const C: f64 = 299_792_458.0;

#[test]
fn galilean_transform_shifts_position_and_velocity_only() {
    let position = [Length::new(2.0), Length::new(3.0), Length::new(4.0)];
    let velocity = [Velocity::new(5.0), Velocity::new(6.0), Velocity::new(7.0)];
    let accel = [
        Acceleration::new(1.0),
        Acceleration::new(2.0),
        Acceleration::new(3.0),
    ];
    let origin = [Length::new(0.5), Length::new(0.0), Length::new(0.0)];
    let frame_v = [Velocity::new(2.0), Velocity::new(0.0), Velocity::new(0.0)];
    let (r, v, a) = galilean_transform(position, velocity, accel, origin, frame_v, Time::new(1.5));
    assert!((r[0].value() - (2.0 - 0.5 - 3.0)).abs() < 1e-14);
    assert!((r[1].value() - 3.0).abs() < 1e-14);
    assert!((v[0].value() - 3.0).abs() < 1e-14);
    assert!((a[0].value() - 1.0).abs() < 1e-14);
    assert!((a[2].value() - 3.0).abs() < 1e-14);
}

#[test]
fn rotating_frame_terms_have_expected_magnitudes() {
    let omega_z = 1.3_f64;
    let omega = [
        AngularVelocity::new(0.0),
        AngularVelocity::new(0.0),
        AngularVelocity::new(omega_z),
    ];
    let r = 2.0_f64;
    let a_rest = rotating_apparent_acceleration(
        [Length::new(r), Length::new(0.0), Length::new(0.0)],
        [Velocity::new(0.0), Velocity::new(0.0), Velocity::new(0.0)],
        omega,
    );
    assert!((a_rest[0].value() - omega_z * omega_z * r).abs() < 1e-13);
    assert!(a_rest[1].value().abs() < 1e-13);

    let v = 1.7_f64;
    let a_coriolis = rotating_apparent_acceleration(
        [Length::new(0.0), Length::new(0.0), Length::new(0.0)],
        [Velocity::new(v), Velocity::new(0.0), Velocity::new(0.0)],
        omega,
    );
    assert!((a_coriolis[1].value().abs() - 2.0 * omega_z * v).abs() < 1e-13);
    assert!(a_coriolis[0].value().abs() < 1e-13);

    let v_rot = [
        Velocity::new(0.0),
        Velocity::new(-omega_z * r),
        Velocity::new(0.0),
    ];
    let a_inertial = rotating_apparent_acceleration(
        [Length::new(r), Length::new(0.0), Length::new(0.0)],
        v_rot,
        omega,
    );
    assert!((a_inertial[0].value() + omega_z * omega_z * r).abs() < 1e-13);
}

#[test]
fn lorentz_boost_preserves_mass_shell_and_inverts() {
    let mass = 1.0_f64;
    let beta = 0.6_f64;
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    let v = beta * C;
    let e0 = gamma * mass * C * C;
    let p0 = gamma * mass * v;
    let boost = Velocity::new(0.3 * C);
    let c = Velocity::new(C);
    let (e1, p1) = lorentz_boost(Energy::new(e0), Momentum::new(p0), boost, c).unwrap();
    let rest = rest_energy(e1, p1, c).unwrap();
    assert!((rest.value() - mass * C * C).abs() / (mass * C * C) < 1e-12);
    let (e_back, p_back) = lorentz_boost(e1, p1, Velocity::new(-0.3 * C), c).unwrap();
    assert!((e_back.value() - e0).abs() / e0 < 1e-12);
    assert!((p_back.value() - p0).abs() / p0.abs() < 1e-12);
}

#[test]
fn rejects_superluminal_boost_and_invalid_invariant() {
    let c = Velocity::new(C);
    let bad = lorentz_boost(Energy::new(1.0), Momentum::new(0.0), Velocity::new(C), c);
    assert!(bad.is_err());
    let spacelike = rest_energy(Energy::new(1.0), Momentum::new(2.0 * C), c);
    assert!(spacelike.is_err());
}
