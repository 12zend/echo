//! Tests of box tipping (T-0337, PH-03-053).

use echo_core::units::{Acceleration, Dimensionless, Length, Mass};
use echo_mech::contact_motion::AngularVelocity;
use echo_mech::contact_motion::tipping::{TippingBox, simulate_tip};

fn body(hc: f64) -> TippingBox {
    TippingBox::new(
        Length::new(0.3),
        Length::new(0.4),
        Mass::new(2.0),
        Length::new(hc),
    )
    .unwrap()
}

#[test]
fn critical_angle_and_torque_sign() {
    let g = Acceleration::new(9.8);
    for hc in [0.1, 0.2, 0.3] {
        let b = body(hc);
        let measured = b.critical_incline_angle(g).unwrap().value();
        let expected = (0.3_f64 / (2.0 * hc)).atan();
        assert!((measured - expected).abs() < 1e-12);
        let below = b
            .incline_torque(Dimensionless::new(expected - 1e-4), g)
            .unwrap()
            .value();
        let above = b
            .incline_torque(Dimensionless::new(expected + 1e-4), g)
            .unwrap()
            .value();
        assert!(below > 0.0 && above < 0.0);
    }
}

#[test]
fn fall_conserves_energy_and_rejects_subcritical_start() {
    let g = Acceleration::new(9.8);
    let b = body(0.2);
    let critical = b.critical_incline_angle(g).unwrap().value();
    let trail = simulate_tip(
        &b,
        g,
        Dimensionless::new(critical + 0.02),
        AngularVelocity::new(0.0),
        Dimensionless::new(core::f64::consts::FRAC_PI_2),
    )
    .unwrap();
    assert!(trail.max_energy_drift < 1e-9, "{}", trail.max_energy_drift);
    assert!(trail.fall_time.value() > 0.0);
    assert!(trail.points.len() > 10);
    let last = trail.points.last().unwrap();
    assert!(last.phi.value() >= core::f64::consts::FRAC_PI_2 - 1e-12);
    assert_eq!(
        trail,
        simulate_tip(
            &b,
            g,
            Dimensionless::new(critical + 0.02),
            AngularVelocity::new(0.0),
            Dimensionless::new(core::f64::consts::FRAC_PI_2),
        )
        .unwrap()
    );
    assert!(
        simulate_tip(
            &b,
            g,
            Dimensionless::new(critical - 0.01),
            AngularVelocity::new(0.0),
            Dimensionless::new(core::f64::consts::FRAC_PI_2),
        )
        .is_err()
    );
    assert!(
        simulate_tip(
            &b,
            g,
            Dimensionless::new(critical + 0.02),
            AngularVelocity::new(0.0),
            Dimensionless::new(0.0),
        )
        .is_err()
    );
}
