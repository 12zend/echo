//! Model tests of tension in an ideal string (PH-03-042).

use echo_core::units::{Acceleration, Length, Mass, Time, Velocity};
use echo_mech::kinematics::tension::{
    AtwoodState, atwood_acceleration, atwood_step, atwood_tension,
};

#[test]
fn atwood_analytic_formulas_and_constraint_integration() {
    let ma = Mass::new(3.0);
    let mb = Mass::new(1.0);
    let g = Acceleration::new(9.8);
    let a_expected = atwood_acceleration(ma, mb, g).unwrap();
    let t_expected = atwood_tension(ma, mb, g).unwrap();
    assert!((a_expected.value() - (3.0 - 1.0) * 9.8 / 4.0).abs() < 1e-13);
    assert!((t_expected.value() - 2.0 * 3.0 * 1.0 * 9.8 / 4.0).abs() < 1e-13);

    let mut state = AtwoodState {
        mass_a: ma,
        mass_b: mb,
        length: Length::new(3.0),
        position_a: Length::new(1.5),
        position_b: Length::new(1.5),
        velocity_a: Velocity::new(0.0),
        velocity_b: Velocity::new(0.0),
    };
    let dt = Time::new(1e-3);
    let steps = 1000usize;
    let mut last_tension = 0.0;
    for _ in 0..steps {
        let out = atwood_step(state, g, dt).unwrap();
        state = out.state;
        last_tension = out.tension.value();
        let err =
            (state.position_a.value() + state.position_b.value() - state.length.value()).abs();
        assert!(err < 1e-12);
        assert!((state.velocity_a.value() + state.velocity_b.value()).abs() < 1e-12);
    }
    let measured_a = state.velocity_a.value() / (steps as f64 * dt.value());
    assert!((measured_a - a_expected.value()).abs() / a_expected.value().abs() < 1e-10);
    assert!((last_tension - t_expected.value()).abs() / t_expected.value() < 1e-10);

    let bad = AtwoodState {
        position_a: Length::new(0.0),
        ..state
    };
    assert!(atwood_step(bad, g, dt).is_err());
    assert!(atwood_acceleration(ma, Mass::new(0.0), g).is_err());
}
