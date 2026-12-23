//! Tests for `echo_mech::flight` ballistics: drag correlation, terminal velocity,
//! vacuum projectile, quadratic-drag tanh solution, adaptive integration order,
//! added mass, Magnus lift, buoyancy and wind.
//!
//! Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030

use std::f64::consts::PI;

use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Length, Mass, Time, Velocity, Volume,
};
use echo_mech::flight::{
    ConstantWind, DragLaw, DynamicViscosity, FlightConfig, FlightState, IntegrationOptions,
    LinearShearWind, NoWind, SPHERE_ADDED_MASS_COEFFICIENT, WindField, added_mass_sphere,
    buoyant_force, flight_acceleration, integrate_flight, lift_force_from_coefficient,
    magnus_force, simulate_to_ground, sphere_cross_section, sphere_drag_coefficient, sphere_volume,
    submerged_sphere_volume,
};

fn gravity_down(g: f64) -> echo_mech::flight::Vector3<Acceleration> {
    echo_mech::flight::Vector3::new(
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    )
}

fn state(x: f64, y: f64, z: f64, vx: f64, vy: f64, vz: f64) -> FlightState {
    FlightState {
        position: echo_mech::flight::Vector3::new(Length::new(x), Length::new(y), Length::new(z)),
        velocity: echo_mech::flight::Vector3::new(
            Velocity::new(vx),
            Velocity::new(vy),
            Velocity::new(vz),
        ),
    }
}

#[test]
fn sphere_drag_correlation_covers_regimes_and_range() {
    // Stokes limit: Re * C_D -> 24.
    let re_small = 1.0e-3;
    let cd = sphere_drag_coefficient(Dimensionless::new(re_small)).unwrap();
    let relative = (cd.value() - 24.0 / re_small).abs() / (24.0 / re_small);
    assert!(relative < 1.0e-4, "Stokes relative error {relative}");

    // Published drag-curve regimes: roughly 0.47 near Re=1e3, 0.40 near 1e4,
    // and a drag crisis around 3e5 dropping below 0.2.
    let cd_1e3 = sphere_drag_coefficient(Dimensionless::new(1.0e3))
        .unwrap()
        .value();
    let cd_1e4 = sphere_drag_coefficient(Dimensionless::new(1.0e4))
        .unwrap()
        .value();
    let cd_1e5 = sphere_drag_coefficient(Dimensionless::new(1.0e5))
        .unwrap()
        .value();
    let cd_3e5 = sphere_drag_coefficient(Dimensionless::new(3.0e5))
        .unwrap()
        .value();
    assert!((0.35..0.55).contains(&cd_1e3), "Cd(1e3) = {cd_1e3}");
    assert!((0.30..0.50).contains(&cd_1e4), "Cd(1e4) = {cd_1e4}");
    assert!((0.35..0.55).contains(&cd_1e5), "Cd(1e5) = {cd_1e5}");
    assert!(cd_3e5 < 0.20, "drag crisis Cd(3e5) = {cd_3e5}");
    assert!(cd_3e5 < cd_1e5);

    // Domain errors.
    assert!(sphere_drag_coefficient(Dimensionless::new(0.0)).is_err());
    assert!(sphere_drag_coefficient(Dimensionless::new(-1.0)).is_err());
    let err = sphere_drag_coefficient(Dimensionless::new(2.0e6)).unwrap_err();
    assert!(matches!(
        err,
        echo_mech::flight::FlightError::ReynoldsOutOfRange { .. }
    ));
}

#[test]
fn stokes_terminal_velocity_matches_analytic_solution() {
    // Glycerin-like fluid, small sphere; Re ~ 4e-8 so Stokes drag applies.
    let radius = Length::new(1.0e-3);
    let fluid_density = Density::new(1000.0);
    let viscosity = DynamicViscosity::new(10.0);
    let body_density = 2000.0_f64;
    let volume = sphere_volume(radius).value();
    let mass = Mass::new(body_density * volume);
    let g = 9.81_f64;
    let mu = viscosity.value();
    let r = radius.value();
    let v_t = (2.0 / 9.0) * (body_density - fluid_density.value()) * g * r * r / mu;

    let mut config = FlightConfig::new(mass, radius);
    config.drag = DragLaw::Stokes;
    config.fluid_density = fluid_density;
    config.dynamic_viscosity = viscosity;
    config.gravity = gravity_down(g);
    config.submerged_volume = Some(sphere_volume(radius));

    // Response time tau = 2 rho_p R^2 / (9 mu).
    let tau = 2.0 * body_density * r * r / (9.0 * mu);
    let opts = IntegrationOptions {
        tolerance: echo_mech::flight::StepTolerance::new(1.0e-11, 1.0e-14),
        ..IntegrationOptions::default()
    };
    let initial = state(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let final_state = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(25.0 * tau),
        &NoWind,
        &opts,
    )
    .unwrap();
    let v_final = final_state.velocity.z.value();
    let rel = (v_final - (-v_t)).abs() / v_t;
    assert!(
        rel < 1.0e-7,
        "Stokes terminal rel error {rel}, v={v_final}, vt={}",
        -v_t
    );
}

#[test]
fn quadratic_drag_fall_matches_tanh_solution_and_terminal_velocity() {
    let radius = Length::new(0.05);
    let fluid_density = Density::new(1.225);
    let cd = Dimensionless::new(0.47);
    let mass = Mass::new(0.1);
    let g = 9.81_f64;
    let area = sphere_cross_section(radius).value();
    let drag_k = 0.5 * fluid_density.value() * cd.value() * area;
    let v_t = (mass.value() * g / drag_k).sqrt();

    let mut config = FlightConfig::new(mass, radius);
    config.drag = DragLaw::Quadratic { coefficient: cd };
    config.fluid_density = fluid_density;
    config.gravity = gravity_down(g);

    let opts = IntegrationOptions {
        tolerance: echo_mech::flight::StepTolerance::new(1.0e-11, 1.0e-13),
        ..IntegrationOptions::default()
    };
    let z0 = 1000.0;
    let initial = state(0.0, 0.0, z0, 0.0, 0.0, 0.0);
    let t = 2.0;
    let out = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(t),
        &NoWind,
        &opts,
    )
    .unwrap();
    let expected_vz = -v_t * (g * t / v_t).tanh();
    let expected_z = z0 - (v_t * v_t / g) * (g * t / v_t).cosh().ln();
    let v_rel = (out.velocity.z.value() - expected_vz).abs() / v_t;
    let z_err = (out.position.z.value() - expected_z).abs();
    assert!(v_rel < 1.0e-8, "tanh velocity rel error {v_rel}");
    assert!(z_err < 1.0e-7, "tanh position error {z_err}");

    // Long-time terminal velocity: v -> -v_t.
    let far = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(80.0),
        &NoWind,
        &opts,
    )
    .unwrap();
    let rel_terminal = (far.velocity.z.value() + v_t).abs() / v_t;
    assert!(
        rel_terminal < 1.0e-8,
        "quadratic terminal rel error {rel_terminal}"
    );
}

#[test]
fn vacuum_projectile_matches_parabola_and_ground_impact_time() {
    let g = 9.81;
    let z0 = 1.5;
    let vx = 3.0;
    let vy = -2.0;
    let vz = 4.0;
    let mut config = FlightConfig::new(Mass::new(0.2), Length::new(0.05));
    config.gravity = gravity_down(g);

    let initial = state(0.0, 0.0, z0, vx, vy, vz);
    let opts = IntegrationOptions {
        tolerance: echo_mech::flight::StepTolerance::new(1.0e-12, 1.0e-14),
        ..IntegrationOptions::default()
    };

    // Parabola at an intermediate time.
    let t_mid = 0.5;
    let mid = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(t_mid),
        &NoWind,
        &opts,
    )
    .unwrap();
    let expected_mid = state(
        vx * t_mid,
        vy * t_mid,
        z0 + vz * t_mid - 0.5 * g * t_mid * t_mid,
        vx,
        vy,
        vz - g * t_mid,
    );
    for (actual, expected) in [
        (mid.position.x.value(), expected_mid.position.x.value()),
        (mid.position.y.value(), expected_mid.position.y.value()),
        (mid.position.z.value(), expected_mid.position.z.value()),
        (mid.velocity.x.value(), expected_mid.velocity.x.value()),
        (mid.velocity.y.value(), expected_mid.velocity.y.value()),
        (mid.velocity.z.value(), expected_mid.velocity.z.value()),
    ] {
        assert!(
            (actual - expected).abs() < 1.0e-10,
            "{actual} vs {expected}"
        );
    }

    // Energy conservation in vacuum: v^2/2 + g z = const (per unit mass).
    let e0 = 0.5 * (vx * vx + vy * vy + vz * vz) + g * z0;
    let e_mid = 0.5
        * (mid.velocity.x.value().powi(2)
            + mid.velocity.y.value().powi(2)
            + mid.velocity.z.value().powi(2))
        + g * mid.position.z.value();
    assert!((e_mid - e0).abs() / e0 < 1.0e-11);

    // Ground impact time t = (vz + sqrt(vz^2 + 2 g z0)) / g.
    let t_hit = (vz + (vz * vz + 2.0 * g * z0).sqrt()) / g;
    let impact = simulate_to_ground(
        &config,
        initial,
        Length::new(0.0),
        Time::new(0.0),
        Time::new(5.0),
        &NoWind,
        &opts,
    )
    .unwrap();
    assert!(
        (impact.time.value() - t_hit).abs() < 1.0e-9,
        "t_hit error {}",
        impact.time.value() - t_hit
    );
    assert!(impact.state.position.z.value().abs() < 1.0e-10);
    assert!((impact.state.position.x.value() - vx * t_hit).abs() < 1.0e-8);
    assert!((impact.state.position.y.value() - vy * t_hit).abs() < 1.0e-8);
}

#[test]
fn quadratic_drag_ground_impact_time_matches_analytic_implicit_solution() {
    let radius = Length::new(0.05);
    let fluid_density = Density::new(1.225);
    let cd = Dimensionless::new(0.47);
    let mass = Mass::new(0.1);
    let g = 9.81;
    let area = sphere_cross_section(radius).value();
    let drag_k = 0.5 * fluid_density.value() * cd.value() * area;
    let v_t = (mass.value() * g / drag_k).sqrt();
    let z0 = 10.0;
    // z(t) = (v_t^2/g) ln cosh(g t / v_t) = z0
    // => t = (v_t/g) acosh(exp(g z0 / v_t^2)).
    let y = g * z0 / (v_t * v_t);
    // acosh(e^y) = ln(e^y + sqrt(e^{2y} - 1)).
    let t_expected = (v_t / g) * (y.exp() + ((2.0 * y).exp() - 1.0).sqrt()).ln();

    let mut config = FlightConfig::new(mass, radius);
    config.drag = DragLaw::Quadratic { coefficient: cd };
    config.fluid_density = fluid_density;
    config.gravity = gravity_down(g);
    let opts = IntegrationOptions {
        tolerance: echo_mech::flight::StepTolerance::new(1.0e-12, 1.0e-14),
        ..IntegrationOptions::default()
    };
    let initial = state(0.0, 0.0, z0, 0.0, 0.0, 0.0);
    let impact = simulate_to_ground(
        &config,
        initial,
        Length::new(0.0),
        Time::new(0.0),
        Time::new(20.0),
        &NoWind,
        &opts,
    )
    .unwrap();
    let rel = (impact.time.value() - t_expected).abs() / t_expected;
    assert!(
        rel < 1.0e-8,
        "impact rel error {rel}: {} vs {}",
        impact.time.value(),
        t_expected
    );
    assert!(impact.state.position.z.value().abs() < 1.0e-9);
}

#[test]
fn adaptive_integrator_fixed_step_limit_is_fourth_order() {
    let radius = Length::new(0.05);
    let fluid_density = Density::new(1.225);
    let cd = Dimensionless::new(0.47);
    let mass = Mass::new(0.1);
    let g = 9.81;
    let area = sphere_cross_section(radius).value();
    let drag_k = 0.5 * fluid_density.value() * cd.value() * area;
    let v_t = (mass.value() * g / drag_k).sqrt();
    let t_end = 1.0;
    let expected_vz = -v_t * (g * t_end / v_t).tanh();

    let mut config = FlightConfig::new(mass, radius);
    config.drag = DragLaw::Quadratic { coefficient: cd };
    config.fluid_density = fluid_density;
    config.gravity = gravity_down(g);
    let initial = state(0.0, 0.0, 100.0, 0.0, 0.0, 0.0);

    let mut errors = Vec::new();
    for h in [0.1_f64, 0.05, 0.025] {
        // Large tolerances force acceptance of every step; max_step fixes h.
        let opts = IntegrationOptions {
            tolerance: echo_mech::flight::StepTolerance::new(1.0, 1.0e9),
            max_step: Some(Time::new(h)),
            max_steps: 100_000,
        };
        let out = integrate_flight(
            &config,
            initial,
            Time::new(0.0),
            Time::new(t_end),
            &NoWind,
            &opts,
        )
        .unwrap();
        errors.push((out.velocity.z.value() - expected_vz).abs());
    }
    let order1 = (errors[0] / errors[1]).log2();
    let order2 = (errors[1] / errors[2]).log2();
    assert!(
        order1 > 3.8 && order1 < 4.2,
        "order1 = {order1}, errors={errors:?}"
    );
    assert!(
        order2 > 3.8 && order2 < 4.2,
        "order2 = {order2}, errors={errors:?}"
    );
    assert!(errors[2] < 1.0e-5, "fine-step error = {}", errors[2]);
}

#[test]
fn added_mass_reduces_acceleration_by_effective_mass_ratio() {
    let mass = Mass::new(2.0);
    let radius = Length::new(0.1);
    let fluid_density = Density::new(1000.0);
    let g = 9.81;
    let volume = sphere_volume(radius);
    let added = added_mass_sphere(fluid_density, radius, SPHERE_ADDED_MASS_COEFFICIENT);
    let expected_added = 0.5 * fluid_density.value() * volume.value();
    assert!((added.value() - expected_added).abs() < 1.0e-15);

    let mut config = FlightConfig::new(mass, radius);
    config.fluid_density = fluid_density;
    config.gravity = gravity_down(g);
    config.added_mass_coefficient = SPHERE_ADDED_MASS_COEFFICIENT;
    let initial = state(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let acc = flight_acceleration(&config, &initial, &NoWind, Time::new(0.0)).unwrap();
    let expected_az = -g * mass.value() / (mass.value() + expected_added);
    assert!((acc.z.value() - expected_az).abs() / g < 1.0e-12);
    assert!(acc.x.value().abs() < 1.0e-15 && acc.y.value().abs() < 1.0e-15);
}

#[test]
fn magnus_force_has_expected_sign_and_curves_the_trajectory() {
    let fluid_density = Density::new(1000.0);
    let radius = Length::new(0.01);
    let rho = fluid_density.value();
    let r = radius.value();
    let omega = 100.0;
    let v = 1.0;
    let spin = echo_mech::flight::Vector3::new(
        echo_mech::flight::AngularVelocity::new(0.0),
        echo_mech::flight::AngularVelocity::new(0.0),
        echo_mech::flight::AngularVelocity::new(omega),
    );
    let v_rel =
        echo_mech::flight::Vector3::new(Velocity::new(v), Velocity::new(0.0), Velocity::new(0.0));
    let f = magnus_force(fluid_density, radius, spin, v_rel);
    let expected = PI * rho * r * r * r * omega * v;
    assert!((f.y.value() - expected).abs() / expected < 1.0e-12);
    assert!(f.x.value().abs() < 1.0e-15 && f.z.value().abs() < 1.0e-15);

    // In zero gravity with no drag the Magnus force is perpendicular to v and
    // gives circular motion with angular rate omega_c = pi rho R^3 omega / m.
    let mass = Mass::new(0.01);
    let mut config = FlightConfig::new(mass, radius);
    config.fluid_density = fluid_density;
    config.spin = spin;
    let initial = state(0.0, 0.0, 0.0, v, 0.0, 0.0);
    let omega_c = PI * rho * r * r * r * omega / mass.value();
    let t = 0.7;
    let opts = IntegrationOptions {
        tolerance: echo_mech::flight::StepTolerance::new(1.0e-12, 1.0e-14),
        ..IntegrationOptions::default()
    };
    let out = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(t),
        &NoWind,
        &opts,
    )
    .unwrap();
    let expected_vx = v * (omega_c * t).cos();
    let expected_vy = v * (omega_c * t).sin();
    let expected_x = (v / omega_c) * (omega_c * t).sin();
    let expected_y = (v / omega_c) * (1.0 - (omega_c * t).cos());
    assert!((out.velocity.x.value() - expected_vx).abs() < 1.0e-9);
    assert!((out.velocity.y.value() - expected_vy).abs() < 1.0e-9);
    assert!((out.position.x.value() - expected_x).abs() < 1.0e-9);
    assert!((out.position.y.value() - expected_y).abs() < 1.0e-9);
}

#[test]
fn lift_coefficient_formula_is_quadratic_in_speed_and_normalised() {
    let rho = Density::new(1.225);
    let area = Area::new(0.2);
    let cl = Dimensionless::new(0.8);
    let v = echo_mech::flight::Vector3::new(
        Velocity::new(10.0),
        Velocity::new(0.0),
        Velocity::new(0.0),
    );
    let dir = echo_mech::flight::Vector3::new(
        Dimensionless::new(0.0),
        Dimensionless::new(2.0),
        Dimensionless::new(0.0),
    );
    let f = lift_force_from_coefficient(rho, area, cl, v, dir);
    let expected = 0.5 * rho.value() * cl.value() * area.value() * 100.0;
    assert!((f.y.value() - expected).abs() / expected < 1.0e-12);
    assert!(f.x.value().abs() < 1.0e-15 && f.z.value().abs() < 1.0e-15);
}

#[test]
fn buoyancy_and_submerged_volume() {
    let radius = Length::new(0.1);
    let full = sphere_volume(radius);
    let v_full = submerged_sphere_volume(radius, Length::new(0.2));
    let v_half = submerged_sphere_volume(radius, Length::new(0.0));
    let v_none = submerged_sphere_volume(radius, Length::new(-0.2));
    assert!((v_full.value() - full.value()).abs() / full.value() < 1.0e-12);
    assert!((v_half.value() - full.value() / 2.0).abs() / full.value() < 1.0e-12);
    assert!(v_none.value() == 0.0);
    // At depth = R/2 the cap has height 3R/2: V = pi h^2 (3R - h)/3.
    let h = 1.5 * radius.value();
    let r = radius.value();
    let expected_q = PI * h * h * (3.0 * r - h) / 3.0;
    let v_q = submerged_sphere_volume(radius, Length::new(0.5 * r));
    assert!((v_q.value() - expected_q).abs() / expected_q < 1.0e-12);

    let fluid_density = Density::new(1000.0);
    let gravity = gravity_down(9.81);
    let fb = buoyant_force(fluid_density, gravity, full);
    let expected_fb = fluid_density.value() * full.value() * 9.81;
    assert!((fb.z.value() - expected_fb).abs() / expected_fb < 1.0e-12);
    assert!(fb.x.value().abs() < 1.0e-15 && fb.y.value().abs() < 1.0e-15);

    // Body lighter than the displaced water rises.
    let mass = Mass::new(1.0);
    let mut config = FlightConfig::new(mass, radius);
    config.fluid_density = fluid_density;
    config.gravity = gravity;
    config.submerged_volume = Some(full);
    let initial = state(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let acc = flight_acceleration(&config, &initial, &NoWind, Time::new(0.0)).unwrap();
    let expected_up = (fluid_density.value() * full.value() - mass.value()) * 9.81 / mass.value();
    assert!(acc.z.value() > 0.0);
    assert!((acc.z.value() - expected_up).abs() / expected_up < 1.0e-12);

    let t = 0.5;
    let opts = IntegrationOptions {
        tolerance: echo_mech::flight::StepTolerance::new(1.0e-11, 1.0e-13),
        ..IntegrationOptions::default()
    };
    let out = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(t),
        &NoWind,
        &opts,
    )
    .unwrap();
    assert!(out.position.z.value() > 0.0);
    assert!(out.velocity.z.value() > 0.0);
    assert!((out.velocity.z.value() - expected_up * t).abs() / (expected_up * t) < 1.0e-9);
}

#[test]
fn wind_fields_and_drag_direction() {
    let radius = Length::new(0.05);
    let rho = Density::new(1.225);
    let cd = Dimensionless::new(0.5);
    let mass = Mass::new(0.1);
    let area = sphere_cross_section(radius).value();

    let wind = ConstantWind {
        velocity: echo_mech::flight::Vector3::new(
            Velocity::new(5.0),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ),
    };
    assert_eq!(
        wind.velocity(
            echo_mech::flight::Vector3::new(Length::new(0.0), Length::new(0.0), Length::new(3.0)),
            Time::new(0.0)
        )
        .x
        .value(),
        5.0
    );

    let mut config = FlightConfig::new(mass, radius);
    config.fluid_density = rho;
    config.drag = DragLaw::Quadratic { coefficient: cd };
    let initial = state(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let acc = flight_acceleration(&config, &initial, &wind, Time::new(0.0)).unwrap();
    let expected_ax = 0.5 * rho.value() * cd.value() * area * 25.0 / mass.value();
    assert!((acc.x.value() - expected_ax).abs() / expected_ax < 1.0e-12);
    assert!(acc.y.value().abs() < 1.0e-15 && acc.z.value().abs() < 1.0e-15);

    // Linear shear: v(z) = base + shear * (z - z_ref).
    let shear_wind = LinearShearWind {
        base_velocity: echo_mech::flight::Vector3::new(
            Velocity::new(2.0),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ),
        shear: echo_mech::flight::Vector3::new(
            echo_mech::flight::AngularVelocity::new(0.1),
            echo_mech::flight::AngularVelocity::new(0.0),
            echo_mech::flight::AngularVelocity::new(0.0),
        ),
        reference_height: Length::new(10.0),
    };
    let high = shear_wind.velocity(
        echo_mech::flight::Vector3::new(Length::new(0.0), Length::new(0.0), Length::new(20.0)),
        Time::new(0.0),
    );
    let low = shear_wind.velocity(
        echo_mech::flight::Vector3::new(Length::new(0.0), Length::new(0.0), Length::new(0.0)),
        Time::new(0.0),
    );
    assert!((high.x.value() - 3.0).abs() < 1.0e-12);
    assert!((low.x.value() - 1.0).abs() < 1.0e-12);
}

#[test]
fn zero_cross_section_and_volume_types_compile_and_are_positive() {
    let r = Length::new(0.02);
    assert!(sphere_cross_section(r).value() > 0.0);
    assert!(sphere_volume(r).value() > 0.0);
    let _: Volume = sphere_volume(r);
}

/// A launch from the ground itself: the start lies on the event surface, so the impact must be
/// the return to the ground, t = 2 v_z / g, not t = 0. A downward start is an impact at once.
#[test]
fn launch_from_ground_level_returns_to_the_ground() {
    let g = 9.8;
    let mut config = FlightConfig::new(Mass::new(0.3), Length::new(0.05));
    config.gravity = gravity_down(g);
    let shoot = |vz: f64| {
        simulate_to_ground(
            &config,
            state(1.0, -2.0, 0.0, 7.0, 1.5, vz),
            Length::new(0.0),
            Time::new(3.0),
            Time::new(20.0),
            &NoWind,
            &IntegrationOptions::default(),
        )
        .unwrap()
    };
    let up = shoot(11.0);
    let flight = 2.0 * 11.0 / g;
    assert!((up.time.value() - 3.0 - flight).abs() < 1e-9);
    assert!((up.state.position.x.value() - 1.0 - 7.0 * flight).abs() < 1e-8);
    assert_eq!(shoot(-11.0).time.value(), 3.0);
}
