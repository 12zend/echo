//! Tests of angular momentum with variable inertia and the Euler top (T-0337, PH-03-051).

use echo_core::units::Time;
use echo_mech::contact_motion::inertia::{simulate_euler_top, simulate_variable_inertia};
use echo_mech::contact_motion::{AngularVelocity, MomentOfInertia, Torque};

#[test]
fn variable_inertia_spin_up_and_free_fall() {
    let i1 = MomentOfInertia::new(4.0);
    let i2 = MomentOfInertia::new(1.0);
    let w0 = AngularVelocity::new(2.0);
    let t = Time::new(0.5);
    let trail = simulate_variable_inertia(i1, i2, w0, t, Torque::new(0.0), 4000).unwrap();
    let expected = w0.value() * i1.value() / i2.value();
    assert!((trail.final_omega.value() - expected).abs() < 1e-8 * expected);
    assert!(trail.max_angular_momentum_drift < 1e-9);
    // Energy increases as the body pulls its mass inward (work by internal actuator).
    let e0 = trail.points.first().unwrap().kinetic_energy.value();
    let e1 = trail.points.last().unwrap().kinetic_energy.value();
    let expected_energy = e0 * i1.value() / i2.value();
    assert!((e1 - expected_energy).abs() < 1e-7 * expected_energy);
    // External torque breaks conservation and raises the final spin.
    let forced = simulate_variable_inertia(i1, i2, w0, t, Torque::new(1.0), 4000).unwrap();
    assert!(forced.final_omega.value() > trail.final_omega.value());
    assert!((forced.final_omega.value() - trail.final_omega.value()).abs() > 1e-3);
    assert_eq!(
        trail,
        simulate_variable_inertia(i1, i2, w0, t, Torque::new(0.0), 4000).unwrap()
    );
}

#[test]
fn euler_top_conserves_angular_momentum_and_energy() {
    let inertia = [
        MomentOfInertia::new(1.0),
        MomentOfInertia::new(2.0),
        MomentOfInertia::new(3.0),
    ];
    let w0 = [
        AngularVelocity::new(1.0),
        AngularVelocity::new(0.5),
        AngularVelocity::new(0.2),
    ];
    let trail = simulate_euler_top(inertia, w0, Time::new(2.0), 1000).unwrap();
    assert!(trail.max_angular_momentum_drift < 1e-9);
    assert!(trail.max_energy_drift < 1e-9);
    let l0 = trail.points[0].angular_momentum.map(|x| x.value());
    let l1 = trail
        .points
        .last()
        .unwrap()
        .angular_momentum
        .map(|x| x.value());
    let norm = |l: [f64; 3]| (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
    assert!((norm(l0) - norm(l1)).abs() < 1e-8 * norm(l0));
}

#[test]
fn invalid_inputs_are_rejected() {
    let i = MomentOfInertia::new(1.0);
    assert!(
        simulate_variable_inertia(
            i,
            i,
            AngularVelocity::new(1.0),
            Time::new(0.0),
            Torque::new(0.0),
            100,
        )
        .is_err()
    );
    assert!(
        simulate_euler_top(
            [i, MomentOfInertia::new(0.0), i],
            [AngularVelocity::new(1.0); 3],
            Time::new(1.0),
            100,
        )
        .is_err()
    );
}
