//! Tests for stratified refraction and the geometric shadow (PH-17-008, PH-17-029).

use echo_acoustics::propagation::refraction::{
    EffectiveSoundSpeed, LinearGradient, RayState, SoundSpeedProfile, WindProfile,
    curvature_radius, shadow_boundary_distance, snell_invariant, snell_refraction_angle, trace_ray,
};
use echo_core::units::{Dimensionless, Frequency, Length, Velocity};

fn deg(x: f64) -> Dimensionless {
    Dimensionless::new(x.to_radians())
}

#[test]
fn two_layer_snell_matches_closed_form() {
    // Card example: 20 °C (343.2 m/s) to 10 °C (337.3 m/s), θ₁ = 30° from the normal.
    let c1 = Velocity::new(343.2);
    let c2 = Velocity::new(337.3);
    let theta2 = snell_refraction_angle(deg(30.0), c1, c2).unwrap();
    assert!(
        (theta2.value().to_degrees() - 29.432932476894365).abs() < 0.01,
        "θ₂ = {} deg",
        theta2.value().to_degrees()
    );
    // Snell's law checked directly as sin θ₁ / c₁ = sin θ₂ / c₂.
    let lhs = 0.5 / c1.value();
    let rhs = theta2.value().sin() / c2.value();
    assert!((lhs - rhs).abs() / lhs < 1.0e-14);

    // Total internal reflection when c₂ is too large.
    assert!(snell_refraction_angle(deg(60.0), Velocity::new(300.0), Velocity::new(500.0)).is_err());
}

#[test]
fn linear_gradient_ray_is_a_circle_with_card_radius() {
    // Standard tropospheric gradient dc/dz = −3.805e-3 s⁻¹, horizontal launch.
    let c0 = Velocity::new(343.2);
    let g = Frequency::new(-3.805e-3);
    let profile = LinearGradient {
        sound_speed_at_zero: c0,
        gradient: g,
    };
    let angle0 = Dimensionless::new(0.0);
    let radius = curvature_radius(c0, g, angle0).unwrap();
    // Card value: 90.2 km.
    assert!(
        (radius.value() - 90_197.109).abs() < 60.0,
        "R = {} m",
        radius.value()
    );
    assert!((radius.value() / 1000.0 - 90.2).abs() < 0.05);

    let start = RayState {
        x: Length::new(0.0),
        height: Length::new(0.0),
        angle: angle0,
    };
    let states = trace_ray(&profile, start, Length::new(50.0), 1000).unwrap();
    // Upward refraction: angle increases when g < 0.
    let last = states.last().unwrap();
    assert!(last.angle.value() > 0.3, "angle {}", last.angle.value());
    // Circle centre is at (0, R) for a horizontal ray curving upward.
    let mut max_err = 0.0_f64;
    for s in &states {
        let d = (s.x.value().powi(2) + (s.height.value() - radius.value()).powi(2)).sqrt();
        max_err = max_err.max((d - radius.value()).abs() / radius.value());
    }
    assert!(max_err < 1.0e-7, "circle deviation {max_err}");
    // Arc length 50 km on radius 90.2 km subtends s/R.
    let expected_angle = 50_000.0 / radius.value();
    let expected_x = radius.value() * expected_angle.sin();
    let expected_z = radius.value() * (1.0 - expected_angle.cos());
    assert!(
        (last.x.value() - expected_x).abs() < 0.2,
        "x {}",
        last.x.value()
    );
    assert!(
        (last.height.value() - expected_z).abs() < 0.2,
        "z {}",
        last.height.value()
    );
}

#[test]
fn snell_invariant_is_conserved_for_oblique_ray() {
    let c0 = Velocity::new(343.2);
    let g = Frequency::new(-3.805e-3);
    let profile = LinearGradient {
        sound_speed_at_zero: c0,
        gradient: g,
    };
    let start = RayState {
        x: Length::new(0.0),
        height: Length::new(100.0),
        angle: deg(20.0),
    };
    let inv0 = snell_invariant(start.angle, profile.sound_speed(start.height)).value();
    let states = trace_ray(&profile, start, Length::new(20.0), 500).unwrap();
    let mut max_rel = 0.0_f64;
    for s in &states {
        let inv = snell_invariant(s.angle, profile.sound_speed(s.height)).value();
        max_rel = max_rel.max((inv - inv0).abs() / inv0.abs());
    }
    assert!(max_rel < 1.0e-6, "invariant drift {max_rel}");
}

fn first_ground_hit(profile: &dyn SoundSpeedProfile, launch_angle: Dimensionless) -> Option<f64> {
    let start = RayState {
        x: Length::new(0.0),
        height: Length::new(100.0),
        angle: launch_angle,
    };
    let states = trace_ray(profile, start, Length::new(5.0), 3000).unwrap();
    for w in states.windows(2) {
        let z0 = w[0].height.value();
        let z1 = w[1].height.value();
        if z0 > 0.0 && z1 <= 0.0 {
            let t = z0 / (z0 - z1);
            return Some(w[0].x.value() + t * (w[1].x.value() - w[0].x.value()));
        }
        if z0 <= 0.0 {
            return Some(w[0].x.value());
        }
    }
    None
}

#[test]
fn shadow_boundary_matches_grazing_ray_and_rays_stop_short() {
    let c0 = Velocity::new(343.2);
    let g = Frequency::new(-3.805e-3);
    let profile = LinearGradient {
        sound_speed_at_zero: c0,
        gradient: g,
    };
    let boundary = shadow_boundary_distance(Length::new(100.0), c0, g).unwrap();
    // Independent analytic value: sqrt(2 z_s c0/|g| + z_s²) = 4248.46 m.
    assert!(
        (boundary.value() - 4248.461).abs() < 0.5,
        "x_s = {}",
        boundary.value()
    );

    // Tangent angle of the grazing ray: sec β = 1 + |g| z_s / c₀.
    let sec = 1.0 + g.value().abs() * 100.0 / c0.value();
    let beta_t = (1.0 / sec).acos();
    let start = RayState {
        x: Length::new(0.0),
        height: Length::new(100.0),
        angle: Dimensionless::new(-beta_t),
    };
    let states = trace_ray(&profile, start, Length::new(5.0), 3000).unwrap();
    let (min_x, min_z) = states.iter().fold((0.0_f64, f64::INFINITY), |(bx, bz), s| {
        if s.height.value() < bz {
            (s.x.value(), s.height.value())
        } else {
            (bx, bz)
        }
    });
    // The grazing ray touches the ground at the shadow boundary.
    assert!(min_z.abs() < 2.0, "grazing ray minimum height {min_z}");
    assert!(
        (min_x - boundary.value()).abs() / boundary.value() < 0.01,
        "grazing touch at x = {min_x} vs boundary {}",
        boundary.value()
    );
    // A slightly shallower ray (above the grazing angle, here horizontal) never
    // reaches the ground: it is refracted upward.
    assert!(first_ground_hit(&profile, Dimensionless::new(0.0)).is_none());
    let shallower = first_ground_hit(&profile, Dimensionless::new(-(beta_t - 0.01))).is_none();
    assert!(shallower);
    // A steeper downward ray hits the ground before the boundary.
    assert!(
        first_ground_hit(&profile, Dimensionless::new(-beta_t - 0.05)).unwrap() < boundary.value()
    );
}

#[test]
fn wind_gradient_creates_downwind_upwind_asymmetry() {
    // Still air with a wind shear of 0.010 s⁻¹ (wind increases with height).
    let base = LinearGradient {
        sound_speed_at_zero: Velocity::new(343.2),
        gradient: Frequency::new(0.0),
    };
    let wind = WindProfile {
        wind_at_zero: Velocity::new(0.0),
        gradient: Frequency::new(0.01),
    };
    let downwind = EffectiveSoundSpeed {
        base: &base,
        wind,
        direction_cosine: 1.0,
    };
    let upwind = EffectiveSoundSpeed {
        base: &base,
        wind,
        direction_cosine: -1.0,
    };
    let start = RayState {
        x: Length::new(0.0),
        height: Length::new(50.0),
        angle: Dimensionless::new(0.0),
    };
    let down = trace_ray(&downwind, start, Length::new(10.0), 100).unwrap();
    let up = trace_ray(&upwind, start, Length::new(10.0), 100).unwrap();
    let z_down = down.last().unwrap().height.value();
    let z_up = up.last().unwrap().height.value();
    // Downwind effective speed increases with height → ray bends down (z < 50);
    // upwind effective speed decreases → bends up (z > 50).
    assert!(z_down < 49.0, "downwind height {z_down}");
    assert!(z_up > 51.0, "upwind height {z_up}");
    // Symmetric in the small-curvature limit (c varies by < 0.5 m/s).
    assert!(
        (z_down + z_up - 100.0).abs() < 0.5,
        "asymmetry {z_down} {z_up}"
    );
    // Effective equilibrium matches c ± U.
    assert!((downwind.sound_speed(Length::new(100.0)).value() - 344.2).abs() < 1.0e-9);
    assert!((upwind.sound_speed(Length::new(100.0)).value() - 342.2).abs() < 1.0e-9);
}
