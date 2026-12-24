//! Tests of the rockfall model: free flight, impact with restitution, friction and spin (T-0285).
//!
//! Reference values are analytic or come from a different method:
//! - the free fall from `h` reaches `√(2 g h)` (for `h = 20 m`, 19.8 m s⁻¹), and the time is `√(2h/g)`;
//! - the flight on a slope is compared with a fourth-order Runge–Kutta integration of the equations
//!   of motion in the slope frame;
//! - with `e = 1`, `μ = 0` the energy is conserved; with `vs = 0`, `ω = 0` and no friction the
//!   energy after one impact is `e²` times the energy before (the card's "e² per bounce");
//! - a rock whose contact slip is small enough to stick loses the slip at the impact (no-slip);
//! - when friction slides, the contact speed changes by the analytic Coulomb impulse, which is
//!   computed here by hand.
//!
//! The solid sphere has `I = 2 m r² / 5`; the contact velocity is `u = v_s − r ω`.
//!
//! Terms: PH-13-029

use echo_core::units::{Acceleration, Frequency, Length, Time, Velocity};
use echo_geo::slope::STANDARD_GRAVITY;
use echo_geo::slope::rockfall::{RockState, Rockfall, free_fall_speed};

fn rock(e: f64, mu: f64) -> Rockfall {
    Rockfall::new(STANDARD_GRAVITY, Length::new(0.5), e, mu).expect("valid model")
}

fn state(vn: f64, vs: f64, omega: f64) -> RockState {
    RockState {
        normal_velocity: Velocity::new(vn),
        slope_velocity: Velocity::new(vs),
        spin: Frequency::new(omega),
    }
}

/// Runge–Kutta 4 integration of `(n, s, v_n, v_s)` until the normal height reaches zero. Returns the
/// time of the crossing (by linear interpolation) and the downslope position at that time.
fn rk4_flight(start: (f64, f64, f64, f64), slope_angle: f64, dt: f64) -> (f64, f64) {
    let g = STANDARD_GRAVITY.value();
    let (gc, gs) = (g * slope_angle.cos(), g * slope_angle.sin());
    let f = |y: [f64; 4]| [y[2], y[3], -gc, gs];
    let mut y = [start.0, start.1, start.2, start.3];
    let mut t = 0.0;
    loop {
        let k1 = f(y);
        let add = |y: [f64; 4], k: [f64; 4], a: f64| {
            [
                y[0] + a * k[0],
                y[1] + a * k[1],
                y[2] + a * k[2],
                y[3] + a * k[3],
            ]
        };
        let k2 = f(add(y, k1, dt / 2.0));
        let k3 = f(add(y, k2, dt / 2.0));
        let k4 = f(add(y, k3, dt));
        let next: [f64; 4] =
            std::array::from_fn(|i| y[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        if next[0] <= 0.0 {
            let frac = y[0] / (y[0] - next[0]);
            return (t + frac * dt, y[1] + frac * (next[1] - y[1]));
        }
        y = next;
        t += dt;
    }
}

#[test]
fn free_fall_from_twenty_metres_gives_the_card_speed_and_time() {
    let v = free_fall_speed(STANDARD_GRAVITY, Length::new(20.0))
        .unwrap()
        .value();
    assert!((v - 19.8).abs() < 0.05, "speed {v}");
    let exact = (2.0 * STANDARD_GRAVITY.value() * 20.0).sqrt();
    assert!((v - exact).abs() <= 1e-12 * exact);
    // Vertical drop (θ = 0): the time to the ground is √(2h/g).
    let r = rock(0.5, 0.0);
    let t = r
        .impact_time(&state(0.0, 0.0, 0.0), Length::new(20.0), 0.0)
        .unwrap()
        .value();
    let t_exact = (2.0 * 20.0 / STANDARD_GRAVITY.value()).sqrt();
    assert!((t - t_exact).abs() <= 1e-12 * t_exact, "t {t} vs {t_exact}");
}

#[test]
fn flight_on_a_slope_matches_a_runge_kutta_integration() {
    let slope = 30.0_f64.to_radians();
    let r = rock(0.5, 0.0);
    let start = state(-1.0, 2.0, 0.0);
    let clearance = 3.0;
    let t_model = r
        .impact_time(&start, Length::new(clearance), slope)
        .unwrap()
        .value();
    let (t_rk, s_rk) = rk4_flight(
        (
            clearance,
            0.0,
            start.normal_velocity.value(),
            start.slope_velocity.value(),
        ),
        slope,
        1.0e-4,
    );
    assert!(
        (t_model - t_rk).abs() <= 1e-6 * t_rk,
        "t {t_model} vs RK4 {t_rk}"
    );
    let (_, s_model) = r
        .position_at(&start, Length::new(clearance), slope, Time::new(t_model))
        .unwrap();
    assert!(
        (s_model.value() - s_rk).abs() <= 1e-6 * s_rk.abs(),
        "s {} vs {s_rk}",
        s_model.value()
    );
}

#[test]
fn elastic_normal_impact_conserves_energy() {
    let r = rock(1.0, 0.0);
    let pre = state(-6.0, 2.0, 1.5);
    let post = r.impact(&pre).unwrap();
    let r_m = 0.5;
    let e_of = |s: &RockState| {
        let (vn, vs, w) = (
            s.normal_velocity.value(),
            s.slope_velocity.value(),
            s.spin.value(),
        );
        0.5 * (vn * vn + vs * vs) + 0.5 * 0.4 * r_m * r_m * w * w
    };
    assert!((e_of(&post) - e_of(&pre)).abs() <= 1e-12 * e_of(&pre));
    assert!(
        (post.normal_velocity.value() - 6.0).abs() < 1e-12,
        "the normal speed reverses"
    );
    assert_eq!(post.slope_velocity.value(), 2.0);
    assert_eq!(post.spin.value(), 1.5);
}

#[test]
fn a_drop_on_a_plane_rebounds_to_e_squared_of_the_height() {
    let e = 0.5;
    let r = rock(e, 0.0);
    let h = 10.0;
    let t_fall = r
        .impact_time(&state(0.0, 0.0, 0.0), Length::new(h), 0.0)
        .unwrap()
        .value();
    let v_in = STANDARD_GRAVITY.value() * t_fall;
    let post = r.impact(&state(-v_in, 0.0, 0.0)).unwrap();
    // Height reached after the bounce: v_out² / (2 g), which is e² h.
    let v_out = post.normal_velocity.value();
    let height = v_out * v_out / (2.0 * STANDARD_GRAVITY.value());
    assert!(
        (height - e * e * h).abs() <= 1e-12 * h,
        "rebound {height} vs e² h {}",
        e * e * h
    );
}

#[test]
fn a_rock_in_rolling_contact_stays_in_no_slip_after_the_impact() {
    // Contact slip before the impact: u = v_s − r ω = 3 − 0.5 · 4 = 1. The stick impulse needed
    // is 2u/7 = 0.29, below the friction limit μ(1+e)|v_n| = 4.16, so the contact must stick and
    // the post-impact contact velocity is zero.
    let r_m = 0.5;
    let r = rock(0.3, 0.8);
    let pre = state(-4.0, 3.0, 4.0);
    let post = r.impact(&pre).unwrap();
    let u_post = post.slope_velocity.value() - r_m * post.spin.value();
    assert!(u_post.abs() < 1e-12, "contact slip after impact: {u_post}");
}

#[test]
fn sliding_friction_changes_the_contact_speed_by_the_coulomb_impulse() {
    // Pre-impact contact speed u = 10, normal speed 10, friction 0.1, e = 0.5. The needed stick
    // impulse is 2 u / 7 = 2.857 > μ(1+e)|v_n| = 1.5, so the contact slides and loses
    // 3.5 · μ(1+e)|v_n| = 5.25 of contact speed (the change of u per unit impulse is 7/2).
    let r_m = 0.5;
    let r = rock(0.5, 0.1);
    let omega = (0.0 - 10.0) / r_m; // u = v_s − r ω = 10 with v_s = 0, so ω = −20
    let pre = state(-10.0, 0.0, omega);
    let post = r.impact(&pre).unwrap();
    let u_post = post.slope_velocity.value() - r_m * post.spin.value();
    assert!(
        (u_post - 4.75).abs() < 1e-12,
        "u after impact {u_post}, expected 4.75"
    );
}

#[test]
fn an_impact_moving_away_from_the_slope_is_rejected() {
    let r = rock(0.5, 0.1);
    assert!(r.impact(&state(1.0, 0.0, 0.0)).is_err());
}

#[test]
fn invalid_parameters_are_rejected() {
    assert!(Rockfall::new(STANDARD_GRAVITY, Length::new(0.5), 1.5, 0.1).is_err());
    assert!(Rockfall::new(STANDARD_GRAVITY, Length::new(0.5), 0.5, -0.1).is_err());
    assert!(Rockfall::new(STANDARD_GRAVITY, Length::new(0.0), 0.5, 0.1).is_err());
    assert!(Rockfall::new(Acceleration::new(0.0), Length::new(0.5), 0.5, 0.1).is_err());
    assert!(free_fall_speed(STANDARD_GRAVITY, Length::new(-1.0)).is_err());
}
