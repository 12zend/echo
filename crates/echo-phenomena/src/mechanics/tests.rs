//! Checks of the main quantities against values found without the code of the entries.

use std::f64::consts::PI;

use super::spin::bucket_surface;
use super::swing::{coupled_swing, kapitza, shaken_spring};

const G: f64 = 9.806_65;

/// The swing passes to the second pendulum after half a beat, `π / (ω₂ − ω₁)`.
#[test]
fn coupled_pendulums_hand_over_after_half_a_beat() {
    let (long, mass, k) = (0.5, 0.26, 0.96);
    let w1 = (G / long).sqrt();
    let w2 = (G / long + 2.0 * k / mass).sqrt();
    let half = PI / (w2 - w1);
    let [x1, x2, ..] = coupled_swing(G, long, mass, k, 0.05, half).unwrap();
    assert!(x1.abs() < 0.008, "{x1}");
    // The second swings with nearly the whole amplitude: its energy is nearly all.
    let [_, _, _, u2] = coupled_swing(G, long, mass, k, 0.05, half).unwrap();
    let energy = 0.5 * (u2 * u2 + (G / long) * x2 * x2);
    let start = 0.5 * (G / long) * 0.05 * 0.05;
    assert!(energy > 0.85 * start, "{energy} {start}");
}

/// Steady swing of a driven spring: `a / √((1 − r²)² + (2ζr)²)`, at resonance `a / (2ζ)`.
#[test]
fn driven_spring_swings_as_the_response_curve() {
    let (m, k, zeta, a): (f64, f64, f64, f64) = (0.15, 20.0, 0.03, 0.004);
    let w = (k / m).sqrt();
    for r in [0.6f64, 1.0, 1.5] {
        let omega = r * w;
        let want = a / ((1.0 - r * r).powi(2) + (2.0 * zeta * r).powi(2)).sqrt();
        // Long after the start; the largest distance over the last periods.
        let t0 = 30.0 / (zeta * w);
        let most = (0..40)
            .map(|i| {
                shaken_spring(
                    m,
                    k,
                    zeta,
                    a,
                    omega,
                    t0 + f64::from(i) * 2.0 * PI / omega / 40.0,
                )
                .unwrap()
                .abs()
            })
            .fold(0.0, f64::max);
        assert!((most / want - 1.0).abs() < 0.05, "{r}: {most} {want}");
    }
}

/// Kapitza: upright when `a² Ω² > 2 g ℓ`, with `ℓ = 2L/3` for a rod.
#[test]
fn inverted_pendulum_stands_above_the_kapitza_limit() {
    let long = 0.2;
    let ell = 2.0 * long / 3.0;
    let a = 0.01;
    let limit = (2.0 * G * ell).sqrt() / a;
    let stands = kapitza(G, long, a, 1.3 * limit, 0.3, 6.0);
    assert!(stands[0].abs() < 0.3, "{stands:?}");
    let falls = kapitza(G, long, a, 0.8 * limit, 0.3, 6.0);
    assert!(falls[0].abs() > 1.5, "{falls:?}");
}

/// Paraboloid: the rim is higher than the middle by `ω² R² / (2g)`, and the volume stays.
#[test]
fn bucket_keeps_its_water() {
    let (big, fill) = (0.045, 0.08);
    let omega = 2.0 * PI * 200.0 / 60.0;
    let rise = bucket_surface(G, big, fill, omega, big) - bucket_surface(G, big, fill, omega, 0.0);
    assert!((rise - omega * omega * big * big / (2.0 * G)).abs() < 1e-12);
    for omega in [omega, 60.0] {
        let n = 4000;
        let volume: f64 = (0..n)
            .map(|i| {
                let r = big * (f64::from(i) + 0.5) / f64::from(n);
                2.0 * PI * r * big / f64::from(n) * bucket_surface(G, big, fill, omega, r)
            })
            .sum();
        assert!(
            (volume / (PI * big * big * fill) - 1.0).abs() < 1e-3,
            "{omega}"
        );
    }
}

use super::flight::pucks;
use super::spin::{TOP, lie, rolling_factor, top_motion, turned_inertia};
use crate::shapes::v;

/// A solid cylinder: mass, centre and both moments as in the books.
#[test]
fn turned_inertia_of_a_cylinder() {
    let (r, h, rho) = (0.03, 0.05, 700.0);
    let [m, arm, axial, across] = turned_inertia(&[(r, 0.0), (r, h)], rho);
    let want = rho * PI * r * r * h;
    assert!((m / want - 1.0).abs() < 1e-9);
    assert!((arm - 0.5 * h).abs() < 1e-9);
    assert!((axial / (0.5 * m * r * r) - 1.0).abs() < 1e-6);
    // About the end: `m (r²/4 + h²/3)`.
    assert!((across / (m * (0.25 * r * r + h * h / 3.0)) - 1.0).abs() < 1e-4);
}

/// A fast top turns its axis at `m g l / (I₃ ω)` on average and keeps its tilt.
#[test]
fn fast_top_precesses_at_the_gyroscopic_rate() {
    let body = turned_inertia(&TOP, 720.0);
    let [m, arm, axial, _] = body;
    let spin = 2.0 * PI * 40.0;
    let want = m * G * arm / (axial * spin);
    let tilt: f64 = 0.4;
    let t = 0.6;
    let (u, _, _) = top_motion(G, body, spin, tilt, lie(), t);
    let turned = u[2].atan2(u[0]).abs();
    // The axis starts at rest and nods; on average it lags a little behind the steady rate.
    assert!(
        (turned / (want * t) - 1.0).abs() < 0.08,
        "{turned} {}",
        want * t
    );
    assert!((u[1].acos() - tilt).abs() < 0.05);
}

/// Without spin the same body falls over: the gyroscopic effect is what keeps it up.
#[test]
fn slow_top_falls() {
    let body = turned_inertia(&TOP, 720.0);
    let (u, _, _) = top_motion(G, body, 2.0, 0.4, lie(), 0.4);
    assert!((u[1] - lie().cos()).abs() < 1e-9, "{u:?}");
    let (u, _, _) = top_motion(G, body, 2.0 * PI * 40.0, 0.4, lie(), 0.4);
    assert!(u[1] > 0.85, "{u:?}");
}

#[test]
fn rolling_factor_of_a_ring_is_near_one() {
    assert!((rolling_factor(2, 1.0, 1e-6) - 1.0).abs() < 1e-5);
    let k = rolling_factor(2, 0.035, 0.004);
    assert!(k > 0.75 && k < 0.85, "{k}");
}

/// Momentum stays, the centre of mass goes straight and evenly, and energy is lost by `1 − e²` of
/// the part along the line of centres.
#[test]
fn pucks_keep_momentum_and_lose_energy() {
    let (ma, mb, r, e) = (0.12, 0.06, 0.035, 0.6);
    let (pa, pb, va) = (v(-0.45, 0.0, 0.0), v(-0.05, 0.0, -0.03), v(0.5, 0.0, 0.0));
    let at = |t: f64| pucks((ma, r, pa, va), (mb, r, pb), e, t).unwrap();
    let centre = |t: f64| {
        let (a, b) = at(t);
        (a * ma + b * mb) * (1.0 / (ma + mb))
    };
    let c0 = (pa * ma + pb * mb) * (1.0 / (ma + mb));
    for t in [0.2, 0.9, 1.7, 2.5] {
        let want = c0 + va * (ma / (ma + mb) * t);
        assert!((centre(t) - want).norm() < 1e-9, "{t}");
    }
    let dt = 1e-3;
    let (a1, b1) = at(2.0);
    let (a2, b2) = at(2.0 + dt);
    let (ua, ub) = ((a2 - a1) * (1.0 / dt), (b2 - b1) * (1.0 / dt));
    let after = 0.5 * ma * ua.dot(ua) + 0.5 * mb * ub.dot(ub);
    let before = 0.5 * ma * va.dot(va);
    // Along the line of centres at the touch.
    let sin = 0.03 / (2.0 * r);
    let normal = va.x * (1.0 - sin * sin).sqrt();
    let mu = ma * mb / (ma + mb);
    let lost = 0.5 * mu * normal * normal * (1.0 - e * e);
    assert!(
        ((before - after) / lost - 1.0).abs() < 1e-6,
        "{before} {after} {lost}"
    );
}

use super::flight::spun_flight;
use super::rub::{IRON, cheek};

/// Without air the ball flies the parabola; topspin makes it land sooner than no spin.
#[test]
fn topspin_brings_the_ball_down() {
    let plain = spun_flight(G, (11.0, 0.1, 0.0), (0.0, 1.0), 0.01, 0.0);
    let spun = spun_flight(G, (11.0, 0.1, 2.0 * PI * 60.0), (0.0, 1.0), 0.01, 0.0);
    let reach = |p: &[(f64, f64)]| p.last().unwrap().0;
    assert!(
        reach(&spun) < 0.8 * reach(&plain),
        "{} {}",
        reach(&spun),
        reach(&plain)
    );
    // Dropped from rest it reaches the speed at which drag bears the weight: `√(2mg/(ρ C_D A))`.
    let fall = spun_flight(G, (0.0, 0.0, 0.0), (0.0, 100.0), 0.01, 0.0);
    let n = fall.len();
    let speed = (fall[n - 2].1 - fall[n - 1].1) / 0.01;
    let want = (2.0 * 2.7e-3 * G / (1.204 * 0.5 * PI * 0.02 * 0.02)).sqrt();
    assert!((speed / want - 1.0).abs() < 0.01, "{speed} {want}");
}

/// A constant flux on the face of a thick plate warms it as a half-space, `2q√(t/π)/e`.
#[test]
fn cheek_warms_as_a_half_space() {
    let q = 1.0e6;
    let t = 0.2;
    let face = cheek(|_| q, 0.011, 300.0, 300.0, 0.0, t)[0] - 300.0;
    let e = (IRON.0 * IRON.1).sqrt();
    let want = 2.0 * q * (t / PI).sqrt() / e;
    assert!((face / want - 1.0).abs() < 0.06, "{face} {want}");
}

use super::sand::foucault_path;

/// The plane of the swing turns clockwise seen from above at `Ω sin φ` in the north.
#[test]
fn swing_plane_turns_with_the_latitude() {
    let lat: f64 = 0.6;
    let spin = 7.292_115e-5;
    let (long, time) = (2.0, 1800.0);
    let path = foucault_path(G, long, 0.2, (lat, spin), 1e9, 0.005, time);
    // Farthest point of the last swing.
    let period = 2.0 * PI * (long / G).sqrt();
    let last = (period / 0.005) as usize + 2;
    let far = path[path.len() - last..]
        .iter()
        .copied()
        .fold((0.0, 0.0), |a: (f64, f64), b| {
            if b.0.hypot(b.1) > a.0.hypot(a.1) {
                b
            } else {
                a
            }
        });
    // A line through the middle: its angle modulo π, measured from east, negative is clockwise.
    let mut angle = far.1.atan2(far.0);
    if angle > 0.5 * PI {
        angle -= PI;
    } else if angle < -0.5 * PI {
        angle += PI;
    }
    let want = -spin * lat.sin() * time;
    assert!((angle / want - 1.0).abs() < 0.05, "{angle} {want}");
}

use super::push::{BOTTLE, water_rocket_flight};

/// Without gravity and drag the bottle and the water thrown out keep their momentum, and the jet
/// starts at `√(2Δp / (ρ (1 − (A_n/A_b)²)))`.
#[test]
fn water_rocket_keeps_momentum() {
    let path = water_rocket_flight(0.0, 0.7e-3, 4e5, false, 1e-5, 0.12).unwrap();
    let (big, _, bore, _) = BOTTLE;
    let ratio = (bore / big).powi(2);
    let first = (2.0 * 4e5 / 998.0 / (1.0 - ratio * ratio)).sqrt();
    assert!((path[0].out / first - 1.0).abs() < 1e-9, "{}", path[0].out);
    let mut thrown = 0.0;
    for w in path.windows(2) {
        let dm = 998.0 * (w[0].water - w[1].water);
        thrown += dm * (w[0].speed - w[0].out);
        let total = w[1].mass * w[1].speed + thrown;
        assert!(
            total.abs() < 2e-3 * w[1].mass * w[1].speed.max(1.0),
            "{total}"
        );
        if w[1].water <= 0.0 {
            break;
        }
    }
    assert!(path.iter().any(|s| s.water <= 0.0));
}

/// With gravity a usual rocket (4 bar, 0.7 L) has thrown its water within some 0.1 s and flies at
/// some tens of m/s (simulations without losses of 2 L rockets give 30–50 m/s; unverified).
#[test]
fn water_rocket_reaches_a_usual_speed() {
    let path = water_rocket_flight(G, 0.7e-3, 4e5, true, 2e-5, 0.3).unwrap();
    let top = path.iter().map(|s| s.speed).fold(0.0, f64::max);
    assert!((25.0..60.0).contains(&top), "{top}");
    let empty = path.iter().find(|s| s.water <= 0.0).unwrap().time;
    assert!((0.05..0.15).contains(&empty), "{empty}");
}

use super::turn::{Train, gear_radius, slider, spin_up, turntable_inertia};

/// Angular momentum: `ω₂ = ω₁ I₁ / I₂`, with the weights as hand-computed cylinders.
#[test]
fn pulled_in_weights_spin_faster() {
    let (m, _) = slider();
    assert!((m - 7850.0 * PI * (0.015f64.powi(2) - 0.005f64.powi(2)) * 0.03).abs() < 1e-12);
    let w0 = 2.0 * PI * 0.5;
    let (_, w, r) = spin_up(w0, (0.25, 0.05), (1.0, 1.0), 3.0).unwrap();
    let want = w0 * turntable_inertia(0.25) / turntable_inertia(0.05);
    assert!((w / want - 1.0).abs() < 1e-3, "{w} {want}");
    assert!((r - 0.05).abs() < 1e-6, "{r}");
    // Most of the inertia is in the weights: the turn is several times faster.
    assert!(w / w0 > 4.0, "{}", w / w0);
}

/// At the pitch circle a tooth is as thick as a gap; the tip and the root are one and 1.25 modules
/// from it.
#[test]
fn gear_tooth_is_half_the_pitch_at_the_pitch_circle() {
    let (n, m) = (60usize, 2e-3);
    let pitch = 0.5 * m * n as f64;
    let half = PI / (2.0 * n as f64);
    assert!(gear_radius(n, m, half * 0.97) > pitch);
    assert!(gear_radius(n, m, half * 1.03) < pitch);
    assert!((gear_radius(n, m, 0.0) - pitch - m).abs() < 1e-12);
    assert!((gear_radius(n, m, 2.0 * half) - pitch + 1.25 * m).abs() < 1e-12);
}

/// The weight falls as energy demands: `m g h = ½ (m r² + I₁ + (N₁/N₂)² I₂) ω²`.
#[test]
fn gear_train_falls_as_energy_demands() {
    let t = Train {
        teeth: (60, 15),
        drum: 0.012,
        weight: 0.2,
        inertia: (4e-4, 2e-3),
    };
    let alpha = t.accel(G);
    let time = 3.0;
    let omega = alpha * time;
    let h = 0.5 * alpha * time * time * t.drum;
    let kinetic = 0.5 * (t.weight * t.drum * t.drum + 4e-4) * omega * omega
        + 0.5 * 2e-3 * (4.0 * omega).powi(2);
    assert!((t.weight * G * h / kinetic - 1.0).abs() < 1e-12);
}

use super::slide::tilted_block;

/// The stone holds until `tan θ = μ_s`, then slides; at a fixed tilt it goes `½ g (sin θ − μ_k cos θ)
/// t²`.
#[test]
fn stone_slips_at_the_static_angle() {
    let rate = 1f64.to_radians();
    let slip = 0.6f64.atan() / rate;
    assert_eq!(
        tilted_block(G, (0.6, 0.45), (rate, 1.0), 1.0, slip - 0.01)
            .unwrap()
            .1,
        0.0
    );
    assert!(
        tilted_block(G, (0.6, 0.45), (rate, 1.0), 1.0, slip + 0.5)
            .unwrap()
            .1
            > 0.0
    );
    // Tilted at once to 40°, held there.
    let most = 40f64.to_radians();
    let (_, s) = tilted_block(G, (0.6, 0.45), (100.0, most), 10.0, 1.0).unwrap();
    let start = 0.6f64.atan() / 100.0;
    let a = G * (most.sin() - 0.45 * most.cos());
    let want = 0.5 * a * (1.0 - start).powi(2);
    assert!((s / want - 1.0).abs() < 0.01, "{s} {want}");
}
