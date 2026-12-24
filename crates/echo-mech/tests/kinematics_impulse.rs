//! Model tests of impulse and impact (PH-03-040, PH-03-041).

use core::f64::consts::PI;

use echo_core::units::{Force, Mass, Time, Velocity};
use echo_mech::kinematics::impulse::{collide_1d, force_impulse_trapezoid, reduced_mass};

#[test]
fn collision_conserves_momentum_and_matches_energy_loss() {
    let ma = Mass::new(0.2);
    let mb = Mass::new(0.5);
    let ua = Velocity::new(3.0);
    let ub = Velocity::new(-1.0);
    for &e in &[0.0, 0.5, 0.8, 1.0] {
        let r = collide_1d(ma, mb, ua, ub, e).unwrap();
        let p_before = ma.value() * ua.value() + mb.value() * ub.value();
        let p_after = ma.value() * r.velocity_a.value() + mb.value() * r.velocity_b.value();
        assert!(
            (p_after - p_before).abs()
                / (ma.value() * ua.value().abs() + mb.value() * ub.value().abs())
                < 1e-12
        );
        let j_expected = ma.value() * mb.value() * (1.0 + e) * (ua.value() - ub.value())
            / (ma.value() + mb.value());
        assert!((r.impulse.value() - j_expected).abs() / j_expected.abs().max(1e-12) < 1e-12);
        let mu = reduced_mass(ma, mb).unwrap().value();
        let loss_expected = 0.5 * mu * (1.0 - e * e) * (ua.value() - ub.value()).powi(2);
        let loss = r.energy_before.value() - r.energy_after.value();
        assert!((loss - loss_expected).abs() < 1e-12);
        if e == 1.0 {
            assert!((r.energy_after.value() - r.energy_before.value()).abs() < 1e-12);
        }
    }
}

#[test]
fn force_pulse_integral_and_invalid_inputs() {
    let force = |t: Time| {
        let x = PI * t.value() / 0.05;
        Force::new(10.0 * x.sin() * x.sin())
    };
    let impulse = force_impulse_trapezoid(force, Time::new(0.0), Time::new(0.05), 2000).unwrap();
    assert!((impulse.value() - 10.0 * 0.05 / 2.0).abs() < 1e-10);
    assert!(force_impulse_trapezoid(force, Time::new(0.0), Time::new(1.0), 0).is_err());
    assert!(
        collide_1d(
            Mass::new(1.0),
            Mass::new(1.0),
            Velocity::new(1.0),
            Velocity::new(0.0),
            1.1
        )
        .is_err()
    );
    assert!(
        collide_1d(
            Mass::new(0.0),
            Mass::new(1.0),
            Velocity::new(1.0),
            Velocity::new(0.0),
            0.5
        )
        .is_err()
    );
}
