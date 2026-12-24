//! G-equation for the flame front: plane and expanding fronts at the laminar speed, and the
//! V-flame cone with `sin θ = S_L / U`.
//!
//! The expected values are analytic: a plane front moves at `S_L`, a circle of radius `R₀` expands
//! to `R₀ + S_L t`, and the stationary V-flame is `G = −a x + β|y|` with `β = a √(U²/S² − 1)`.
//! The residual test uses a wrong speed or the reversed flow to show that the sign conventions
//! are tested, not only the magnitudes.
//!
//! Terms: PH-12-007, PH-12-005

use echo_chem::combustion::premixed::gequation::{LevelSet2d, v_flame_g, v_flame_half_angle};
use echo_core::units::{Length, Time, Velocity};

fn spacing(h: f64) -> Length {
    Length::new(h)
}

#[test]
fn plane_front_moves_into_unburned_gas_at_laminar_speed() {
    let h = 0.01;
    // Unburned gas at x > 1 (G > 0), burned at x < 1: the front moves to +x at S_L.
    let mut field = LevelSet2d::from_fn(
        201,
        5,
        spacing(h),
        (Length::new(0.0), Length::new(0.0)),
        |x, _| x - 1.0,
    )
    .expect("valid grid");
    let speed = Velocity::new(1.0);
    let flow = (Velocity::new(0.0), Velocity::new(0.0));
    let t_end = 0.5;
    let mut t = 0.0;
    while t < t_end - 1e-12 {
        let dt = field.stable_time_step(speed, flow).value().min(t_end - t);
        field.step(speed, flow, Time::new(dt));
        t += dt;
    }
    let x = field
        .zero_crossing_along_row(2)
        .expect("front exists")
        .value();
    let expected = 1.0 + 1.0 * t_end;
    assert!(
        (x - expected).abs() < 1e-9,
        "front at {x}, expected {expected}"
    );
}

#[test]
fn expanding_circle_radius_grows_at_laminar_speed() {
    let h = 0.01;
    let r0 = 0.3;
    // G = r − R₀: unburned outside the circle, burned inside. The centre is the node (100, 100).
    let mut field = LevelSet2d::from_fn(
        201,
        201,
        spacing(h),
        (Length::new(-1.0), Length::new(-1.0)),
        |x, y| (x * x + y * y).sqrt() - r0,
    )
    .expect("valid grid");
    let speed = Velocity::new(1.0);
    let flow = (Velocity::new(0.0), Velocity::new(0.0));
    let t_end = 0.4;
    let mut t = 0.0;
    while t < t_end - 1e-12 {
        let dt = field.stable_time_step(speed, flow).value().min(t_end - t);
        field.step(speed, flow, Time::new(dt));
        t += dt;
    }
    // Along the row through the centre, the first sign change is the left front, at x = −R.
    let left = field
        .zero_crossing_along_row(100)
        .expect("front exists")
        .value();
    let radius = -left;
    let expected = r0 + 1.0 * t_end;
    let rel = (radius / expected - 1.0).abs();
    println!("radius {radius}, expected {expected}, relative {rel}");
    assert!(rel < 2e-3, "radius {radius}, expected {expected}");
}

#[test]
fn v_flame_front_is_stationary_and_its_half_angle_satisfies_sin_theta_equals_s_over_u() {
    let h = 0.01;
    let (speed, flow) = (Velocity::new(1.0), Velocity::new(2.0));
    let a = 1.0;
    let g = v_flame_g(a, speed, flow).expect("U > S");
    let field = LevelSet2d::from_fn(
        121,
        121,
        spacing(h),
        (Length::new(-0.6), Length::new(-0.6)),
        g,
    )
    .expect("valid grid");
    let u = (flow, Velocity::new(0.0));

    // Steady residual of u·∇G + S|∇G| on the grid, away from the kink at y = 0 (row 60).
    let residual = field.steady_residual_max(speed, u, Some((58, 62)), None);
    println!("steady residual {residual}");
    assert!(residual < 1e-9, "steady residual {residual}");

    // Half-angle from the front position: tan θ = |y| / x_f = a / β, and sin θ = S / U.
    let theta_expected = v_flame_half_angle(speed, flow).expect("S < U");
    for j in [70_usize, 80, 90] {
        let (_, y) = field.position(0, j);
        let x_front = field
            .zero_crossing_along_row(j)
            .expect("front exists")
            .value();
        let angle = (y.value() / x_front).atan();
        assert!(
            (angle - theta_expected).abs() < 1e-9,
            "row {j}: half angle {angle}, expected {theta_expected}"
        );
        assert!(((angle).sin() - speed.value() / flow.value()).abs() < 1e-9);
    }
}

#[test]
fn wrong_speed_or_reversed_flow_breaks_the_steady_v_flame() {
    let h = 0.01;
    let a = 1.0;
    let g = v_flame_g(a, Velocity::new(1.0), Velocity::new(2.0)).expect("U > S");
    let field = LevelSet2d::from_fn(
        121,
        121,
        spacing(h),
        (Length::new(-0.6), Length::new(-0.6)),
        g,
    )
    .expect("valid grid");
    let flow = (Velocity::new(2.0), Velocity::new(0.0));
    // A different laminar speed: S = 1.5 m/s with U = 2 m/s is not a steady solution of this G.
    let wrong_speed = field.steady_residual_max(Velocity::new(1.5), flow, Some((58, 62)), None);
    assert!(wrong_speed > 0.5, "residual with S = 1.5 is {wrong_speed}");
    // Reversed flow: the sign convention of u·∇G is tested.
    let reversed = field.steady_residual_max(
        Velocity::new(1.0),
        (Velocity::new(-2.0), Velocity::new(0.0)),
        Some((58, 62)),
        None,
    );
    assert!(reversed > 0.5, "residual with reversed flow is {reversed}");
}
