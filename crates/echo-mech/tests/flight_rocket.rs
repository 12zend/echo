//! Tests for `echo_mech::flight::variable_mass`: Tsiolkovsky rocket equation,
//! numerical burn integration in field-free space, position integral and
//! momentum balance, plus the Meshchersky acceleration.
//!
//! Terms: PH-03-044, PH-03-045

use echo_core::units::{Acceleration, Force, Length, Mass, Time, Velocity};
use echo_mech::flight::{
    FlightError, IntegrationOptions, MassFlowRate, RocketConfig, RocketState, StepTolerance,
    Vector3, meshchersky_acceleration, simulate_rocket_burn, tsiolkovsky_delta_v,
};

fn rest_state(mass: f64) -> RocketState {
    RocketState {
        position: Vector3::new(Length::new(0.0), Length::new(0.0), Length::new(0.0)),
        velocity: Vector3::new(Velocity::new(0.0), Velocity::new(0.0), Velocity::new(0.0)),
        mass: Mass::new(mass),
    }
}

#[test]
fn tsiolkovsky_formula_and_errors() {
    let ue = Velocity::new(3000.0);
    let m0 = Mass::new(10_000.0);
    let mf = Mass::new(1000.0);
    let dv = tsiolkovsky_delta_v(ue, m0, mf).unwrap();
    let expected = 3000.0 * 10.0_f64.ln();
    assert!((dv.value() - expected).abs() / expected < 1.0e-12);

    let zero = tsiolkovsky_delta_v(ue, m0, m0).unwrap();
    assert!(zero.value().abs() < 1.0e-15);

    assert!(matches!(
        tsiolkovsky_delta_v(ue, m0, Mass::new(0.0)),
        Err(FlightError::InvalidArgument(_))
    ));
    assert!(matches!(
        tsiolkovsky_delta_v(ue, mf, m0),
        Err(FlightError::InvalidArgument(_))
    ));
    assert!(matches!(
        tsiolkovsky_delta_v(Velocity::new(0.0), m0, mf),
        Err(FlightError::InvalidArgument(_))
    ));
}

#[test]
fn meshchersky_acceleration_combines_external_force_and_momentum_flux() {
    // Rocket moving +x, exhaust backwards (-2000 m/s), dm/dt = -5 kg/s, m=800 kg,
    // external gravity force (0,0,-m g). Thrust acceleration = 2000*5/800 = 12.5 m/s^2.
    let mass = Mass::new(800.0);
    let external = Vector3::new(Force::new(0.0), Force::new(0.0), Force::new(-800.0 * 9.81));
    let exhaust = Vector3::new(
        Velocity::new(-2000.0),
        Velocity::new(0.0),
        Velocity::new(0.0),
    );
    let rate = MassFlowRate::new(-5.0);
    let acc = meshchersky_acceleration(external, exhaust, rate, mass).unwrap();
    assert!((acc.x.value() - 12.5).abs() < 1.0e-12);
    assert!(acc.y.value().abs() < 1.0e-15);
    assert!((acc.z.value() + 9.81).abs() < 1.0e-12);
    assert!(matches!(
        meshchersky_acceleration(external, exhaust, rate, Mass::new(0.0)),
        Err(FlightError::InvalidArgument(_))
    ));
}

#[test]
fn numerical_burn_matches_tsiolkovsky_position_and_momentum() {
    let ue = 2000.0_f64;
    let m0 = 1000.0_f64;
    let consumption = 5.0_f64; // positive kg/s removed
    let duration = 100.0_f64;
    let mf = m0 - consumption * duration;
    let config = RocketConfig {
        exhaust_velocity: Vector3::new(Velocity::new(-ue), Velocity::new(0.0), Velocity::new(0.0)),
        mass_flow_rate: MassFlowRate::new(-consumption),
        external_acceleration: Vector3::<Acceleration>::zero(),
    };
    let opts = IntegrationOptions {
        tolerance: StepTolerance::new(1.0e-11, 1.0e-13),
        ..IntegrationOptions::default()
    };
    let out = simulate_rocket_burn(rest_state(m0), &config, Time::new(duration), &opts).unwrap();
    let expected_dv = ue * (m0 / mf).ln();
    assert!((out.mass.value() - mf).abs() < 1.0e-10);
    assert!(
        (out.velocity.x.value() - expected_dv).abs() / expected_dv < 1.0e-8,
        "v={} expected={}",
        out.velocity.x.value(),
        expected_dv
    );
    assert!(out.velocity.y.value().abs() < 1.0e-12);
    assert!(out.velocity.z.value().abs() < 1.0e-12);

    // x(T) = (u_e / r) [ m0 - mf - mf ln(m0/mf) ].
    let expected_x = (ue / consumption) * (m0 - mf - mf * (m0 / mf).ln());
    assert!(
        (out.position.x.value() - expected_x).abs() / expected_x < 1.0e-8,
        "x={} expected={expected_x}",
        out.position.x.value()
    );

    // Momentum balance in field-free space: the rocket gains mf * v_f forwards;
    // the exhaust carries the opposite momentum. Integrate exhaust momentum
    // r * (v(t) - u_e) dt with analytic v(t) using Simpson's rule.
    let n = 10_000;
    let h = duration / f64::from(n);
    let v_at = |t: f64| ue * (m0 / (m0 - consumption * t)).ln();
    let mut exhaust_momentum = 0.0;
    for i in 0..=n {
        let t = f64::from(i) * h;
        let f = v_at(t) - ue;
        let weight = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        exhaust_momentum += weight * f;
    }
    exhaust_momentum *= h / 3.0 * consumption;
    let rocket_momentum = mf * out.velocity.x.value();
    let total = rocket_momentum + exhaust_momentum;
    assert!(
        (total).abs() / rocket_momentum < 1.0e-8,
        "rocket={rocket_momentum} exhaust={exhaust_momentum} total={total}"
    );
}

#[test]
fn burn_with_constant_gravity_superposes_vertical_motion() {
    let g = 9.81;
    let config = RocketConfig {
        exhaust_velocity: Vector3::new(
            Velocity::new(-1000.0),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ),
        mass_flow_rate: MassFlowRate::new(-2.0),
        external_acceleration: Vector3::new(
            Acceleration::new(0.0),
            Acceleration::new(0.0),
            Acceleration::new(-g),
        ),
    };
    let opts = IntegrationOptions {
        tolerance: StepTolerance::new(1.0e-11, 1.0e-13),
        ..IntegrationOptions::default()
    };
    let out = simulate_rocket_burn(rest_state(100.0), &config, Time::new(10.0), &opts).unwrap();
    let mf: f64 = 100.0 - 2.0 * 10.0;
    let expected_vx = 1000.0 * (100.0 / mf).ln();
    assert!((out.velocity.x.value() - expected_vx).abs() / expected_vx < 1.0e-8);
    assert!((out.velocity.z.value() + g * 10.0).abs() / (g * 10.0) < 1.0e-8);
    assert!((out.position.z.value() + 0.5 * g * 100.0).abs() / (0.5 * g * 100.0) < 1.0e-8);
}
