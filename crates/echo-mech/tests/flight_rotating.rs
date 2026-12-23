//! Tests for `echo_mech::flight::rotating`: eastward Coriolis deflection of a
//! dropped body at northern/southern/equatorial latitudes, and agreement
//! between inertial-frame and rotating-frame integrations.
//!
//! Terms: PH-03-031, PH-03-032, PH-03-005, PH-03-030

use echo_core::units::{Acceleration, Dimensionless, Length, Mass, Time, Velocity};
use echo_mech::flight::{
    AngularVelocity, FlightConfig, FlightState, IntegrationOptions, NoWind, RotatingFrame,
    StepTolerance, Vector3, centrifugal_acceleration, coriolis_acceleration,
    inertial_velocity_from_rotating, integrate_flight, rotating_velocity_from_inertial,
    rotation_vector_local, simulate_to_ground,
};

fn gravity_down(g: f64) -> Vector3<Acceleration> {
    Vector3::new(
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    )
}

fn omega_z(omega: f64) -> Vector3<AngularVelocity> {
    Vector3::new(
        AngularVelocity::new(0.0),
        AngularVelocity::new(0.0),
        AngularVelocity::new(omega),
    )
}

fn rot_z_length(v: Vector3<Length>, angle: f64) -> Vector3<Length> {
    let (s, c) = angle.sin_cos();
    Vector3::new(
        Length::new(c * v.x.value() - s * v.y.value()),
        Length::new(s * v.x.value() + c * v.y.value()),
        v.z,
    )
}

fn rot_z_velocity(v: Vector3<Velocity>, angle: f64) -> Vector3<Velocity> {
    let (s, c) = angle.sin_cos();
    Vector3::new(
        Velocity::new(c * v.x.value() - s * v.y.value()),
        Velocity::new(s * v.x.value() + c * v.y.value()),
        v.z,
    )
}

#[test]
fn coriolis_and_centrifugal_directions_and_local_rotation_vector() {
    let omega = omega_z(0.5);
    let v = Vector3::new(Velocity::new(2.0), Velocity::new(0.0), Velocity::new(0.0));
    let cor = coriolis_acceleration(omega, v);
    // -2 (z_hat * Omega) x (v x_hat) = -2 Omega v y_hat.
    assert!((cor.x.value()).abs() < 1.0e-15);
    assert!((cor.y.value() + 2.0 * 0.5 * 2.0).abs() < 1.0e-15);
    assert!((cor.z.value()).abs() < 1.0e-15);

    let r = Vector3::new(Length::new(3.0), Length::new(0.0), Length::new(0.0));
    let cen = centrifugal_acceleration(omega, r);
    // -Omega x (Omega x r) = +Omega^2 r (outward).
    assert!((cen.x.value() - 0.25 * 3.0).abs() < 1.0e-15);
    assert!(cen.y.value().abs() < 1.0e-15 && cen.z.value().abs() < 1.0e-15);

    let spin_axis_rotation = AngularVelocity::new(2.0);
    let equator = rotation_vector_local(Dimensionless::new(0.0), spin_axis_rotation);
    assert!((equator.x.value()).abs() < 1.0e-15);
    assert!((equator.y.value() - 2.0).abs() < 1.0e-12);
    assert!((equator.z.value()).abs() < 1.0e-15);
    let north_pole = rotation_vector_local(
        Dimensionless::new(core::f64::consts::FRAC_PI_2),
        spin_axis_rotation,
    );
    assert!((north_pole.z.value() - 2.0).abs() < 1.0e-12);
    assert!(north_pole.y.value().abs() < 1.0e-12);
    let south = rotation_vector_local(
        Dimensionless::new(-core::f64::consts::FRAC_PI_4),
        spin_axis_rotation,
    );
    assert!(south.y.value() > 0.0 && south.z.value() < 0.0);
    let mag = (south.x.value().powi(2) + south.y.value().powi(2) + south.z.value().powi(2)).sqrt();
    assert!((mag - 2.0).abs() < 1.0e-12);
}

#[test]
fn coriolis_eastward_deflection_on_a_rotating_planet() {
    // Earth rotation rate used only as a test value (IERS conventional value).
    let omega_earth = 7.292_115_0e-5_f64;
    let g = 9.81;
    let z0 = 100.0;
    let opts = IntegrationOptions {
        tolerance: StepTolerance::new(1.0e-12, 1.0e-14),
        ..IntegrationOptions::default()
    };

    let mut results = Vec::new();
    for latitude_deg in [45.0_f64, -45.0, 0.0] {
        let phi = latitude_deg.to_radians();
        let omega =
            rotation_vector_local(Dimensionless::new(phi), AngularVelocity::new(omega_earth));
        let mut config = FlightConfig::new(Mass::new(1.0), Length::new(0.1));
        config.gravity = gravity_down(g);
        config.rotating_frame = Some(RotatingFrame::new(omega));
        let initial = FlightState {
            position: Vector3::new(Length::new(0.0), Length::new(0.0), Length::new(z0)),
            velocity: Vector3::new(Velocity::new(0.0), Velocity::new(0.0), Velocity::new(0.0)),
        };
        let impact = simulate_to_ground(
            &config,
            initial,
            Length::new(0.0),
            Time::new(0.0),
            Time::new(10.0),
            &NoWind,
            &opts,
        )
        .unwrap();
        let t = impact.time.value();
        let x_east = impact.state.position.x.value();
        let y_north = impact.state.position.y.value();
        let predicted = (1.0 / 3.0) * omega_earth * g * phi.cos() * t * t * t;
        let rel = (x_east - predicted).abs() / predicted.abs();
        assert!(
            rel < 1.0e-3,
            "lat={latitude_deg}: x={x_east} predicted={predicted} rel={rel}"
        );
        assert!(
            x_east > 0.0,
            "eastward deflection expected at lat {latitude_deg}"
        );
        // Second-order north/south deflection: equatorward in both hemispheres.
        if latitude_deg > 0.0 {
            assert!(
                y_north < 0.0,
                "north hemisphere should deflect south: {y_north}"
            );
        } else if latitude_deg < 0.0 {
            assert!(
                y_north > 0.0,
                "south hemisphere should deflect north: {y_north}"
            );
        } else {
            assert!(
                y_north.abs() < 1.0e-9,
                "equator should have no N-S deflection: {y_north}"
            );
        }
        let free_fall = (2.0 * z0 / g).sqrt();
        assert!((t - free_fall).abs() / free_fall < 1.0e-5);
        results.push((latitude_deg, x_east));
    }

    // Equatorial eastward deflection is the largest; symmetric latitudes agree.
    let x_north = results[0].1;
    let x_south = results[1].1;
    let x_equator = results[2].1;
    assert!((x_north - x_south).abs() / x_north < 1.0e-3);
    assert!((x_equator / x_north - 2.0_f64.sqrt()).abs() / 2.0_f64.sqrt() < 1.0e-2);
}

#[test]
fn inertial_and_rotating_integrations_agree() {
    let omega = 0.5_f64;
    let omega_vec = omega_z(omega);
    let r0 = Vector3::new(Length::new(1.0), Length::new(0.0), Length::new(2.0));
    let v_rot0 = Vector3::new(Velocity::new(0.0), Velocity::new(2.0), Velocity::new(1.0));
    let g = 9.81_f64;
    let duration = 1.5_f64;
    let opts = IntegrationOptions {
        tolerance: StepTolerance::new(1.0e-11, 1.0e-13),
        ..IntegrationOptions::default()
    };

    // Test both free motion and motion under gravity along the spin axis
    // (gravity is unchanged by rotation about z).
    for gravity_on in [false, true] {
        let g_vec = if gravity_on {
            gravity_down(g)
        } else {
            Vector3::<Acceleration>::zero()
        };
        let mut config = FlightConfig::new(Mass::new(1.0), Length::new(0.1));
        config.gravity = g_vec;
        config.rotating_frame = Some(RotatingFrame::new(omega_vec));

        let initial_rot = FlightState {
            position: r0,
            velocity: v_rot0,
        };
        let out_rot = integrate_flight(
            &config,
            initial_rot,
            Time::new(0.0),
            Time::new(duration),
            &NoWind,
            &opts,
        )
        .unwrap();

        // Inertial-frame analytic solution.
        let v_in0 = inertial_velocity_from_rotating(omega_vec, r0, v_rot0);
        let t = duration;
        let r_in = Vector3::new(
            Length::new(r0.x.value() + v_in0.x.value() * t),
            Length::new(r0.y.value() + v_in0.y.value() * t),
            Length::new(r0.z.value() + v_in0.z.value() * t + 0.5 * g_vec.z.value() * t * t),
        );
        let v_in = Vector3::new(
            Velocity::new(v_in0.x.value()),
            Velocity::new(v_in0.y.value()),
            Velocity::new(v_in0.z.value() + g_vec.z.value() * t),
        );

        // Transform inertial quantities into the rotating frame at time t.
        let angle = -omega * t;
        let r_rot_expected = rot_z_length(r_in, angle);
        let v_in_in_rot_axes = rot_z_velocity(v_in, angle);
        let v_rot_expected =
            rotating_velocity_from_inertial(omega_vec, r_rot_expected, v_in_in_rot_axes);

        let pos_err = ((out_rot.position.x.value() - r_rot_expected.x.value()).powi(2)
            + (out_rot.position.y.value() - r_rot_expected.y.value()).powi(2)
            + (out_rot.position.z.value() - r_rot_expected.z.value()).powi(2))
        .sqrt();
        let vel_err = ((out_rot.velocity.x.value() - v_rot_expected.x.value()).powi(2)
            + (out_rot.velocity.y.value() - v_rot_expected.y.value()).powi(2)
            + (out_rot.velocity.z.value() - v_rot_expected.z.value()).powi(2))
        .sqrt();
        assert!(
            pos_err < 1.0e-8,
            "gravity_on={gravity_on}: position error {pos_err}"
        );
        assert!(
            vel_err < 1.0e-8,
            "gravity_on={gravity_on}: velocity error {vel_err}"
        );
    }
}
