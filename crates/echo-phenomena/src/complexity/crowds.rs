//! Many that move: cars on a ring, people on a crossing, geese on their way.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_complex::collective::traffic::{IdmParams, IdmRing};
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Dimensionless, Length, Time, Velocity};
use echo_light::geometry::{HerdCopy, Mesh};
use echo_light::integrator::Primitive;

use super::kit::{ball, borrowed, copy, dice, glowing, joined, normal, paint, place, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Shell around the `x` axis: at each station `(x, low, high, half width)` a rounded box.
fn loft(stations: &[[f64; 4]], round: f64, around: usize) -> Surf {
    let n = stations.len() - 1;
    let mut s = Surf::grid(around, n, true, |a, b| {
        let [x, lo, hi, w] = stations[(b * n as f64).round() as usize];
        let (sn, cs) = (2.0 * PI * a).sin_cos();
        let p = |t: f64| t.signum() * t.abs().powf(2.0 / round);
        v(x, 0.5 * (lo + hi) + 0.5 * (hi - lo) * p(sn), w * p(cs))
    });
    for (k, first) in [(0, 0), (n, n * around)] {
        let [x, lo, hi, _] = stations[k];
        let c = s.v.len() as u32;
        s.v.push(v(x, 0.5 * (lo + hi), 0.0));
        for i in 0..around {
            let (p, q) = ((first + i) as u32, (first + (i + 1) % around) as u32);
            if k == 0 {
                s.push(c, p, q);
            } else {
                s.push(c, q, p);
            }
        }
    }
    // The angle runs from `z` to `y` while the stations run along `x`: the other way round.
    s.t.iter_mut().for_each(|t| t.swap(1, 2));
    s
}

/// Small car, 4.0 m long, heading along `x`: body, glass, wheels and trim, rims, tail lamps, head lamps.
fn car() -> Result<[Arc<Mesh>; 6], String> {
    let mut body = loft(
        &[
            [-1.99, 0.42, 0.62, 0.62],
            [-1.96, 0.33, 0.86, 0.76],
            [-1.85, 0.26, 0.97, 0.815],
            [-1.4, 0.2, 1.0, 0.84],
            [-0.6, 0.19, 0.99, 0.85],
            [0.2, 0.19, 0.97, 0.85],
            [0.95, 0.19, 0.93, 0.845],
            [1.45, 0.2, 0.86, 0.83],
            [1.8, 0.22, 0.77, 0.79],
            [1.95, 0.27, 0.66, 0.7],
            [2.0, 0.36, 0.55, 0.55],
        ],
        5.0,
        40,
    );
    // Roof on its pillars.
    let roof = |x: f64| 1.475 - 0.045 * ((x + 0.35) / 0.8).powi(2);
    body.add(loft(
        &[-1.32, -1.25, -0.9, -0.35, 0.1, 0.36, 0.42].map(|x| {
            let w = if (-1.3..0.4).contains(&x) { 0.62 } else { 0.55 };
            [x, roof(x) - 0.055, roof(x), w]
        }),
        4.0,
        28,
    ));
    for side in [-1.0, 1.0] {
        for (a, b) in [
            (
                v(0.98, 0.9, 0.73 * side),
                v(0.38, roof(0.38) - 0.03, 0.585 * side),
            ),
            (
                v(-0.42, 0.95, 0.775 * side),
                v(-0.42, roof(-0.42) - 0.03, 0.6 * side),
            ),
            (
                v(-1.72, 0.95, 0.72 * side),
                v(-1.27, roof(-1.27) - 0.03, 0.575 * side),
            ),
        ] {
            body.add(Surf::tube(
                &[a, (a + b) * 0.5 + v(0.0, 0.01, 0.012 * side), b],
                8,
                |_| 0.036,
            ));
        }
        // Mirrors.
        body.add(ball(v(0.62, 0.98, 0.93 * side), v(0.06, 0.07, 0.1), 8));
    }
    let glass = loft(
        &[
            [-1.74, 0.9, 0.97, 0.66],
            [-1.5, 0.9, 1.2, 0.68],
            [-1.27, 0.9, 1.4, 0.655],
            [-0.9, 0.9, 1.44, 0.665],
            [-0.3, 0.9, 1.45, 0.67],
            [0.3, 0.9, 1.41, 0.665],
            [0.68, 0.9, 1.16, 0.69],
            [1.0, 0.88, 0.94, 0.68],
        ],
        3.6,
        36,
    );
    let (mut dark, mut rims) = (Surf::default(), Surf::default());
    for x in [-1.24, 1.26] {
        for side in [-1.0, 1.0] {
            let turned = |profile: &[(f64, f64)]| {
                let mut w = Surf::lathe(profile, 32);
                w.map(|p| v(x + p.x, 0.3 + p.z * side, 0.76 * side + p.y * side));
                w
            };
            dark.add(turned(&[
                (0.0, -0.1),
                (0.27, -0.1),
                (0.3, -0.08),
                (0.3, 0.07),
                (0.27, 0.095),
                (0.2, 0.095),
            ]));
            rims.add(turned(&[
                (0.2, 0.092),
                (0.16, 0.07),
                (0.05, 0.08),
                (0.0, 0.08),
            ]));
        }
    }
    dark.add(Surf::block(
        v(1.93, 0.33, -0.42),
        v(2.004, 0.46, 0.42),
        0.01,
    ));
    dark.add(Surf::block(v(-2.0, 0.3, -0.5), v(-1.9, 0.4, 0.5), 0.01));
    let (mut tail, mut head) = (Surf::default(), Surf::default());
    for side in [-1.0, 1.0] {
        tail.add(ball(v(-1.9, 0.82, 0.66 * side), v(0.075, 0.1, 0.13), 8));
        head.add(ball(v(1.86, 0.63, 0.6 * side), v(0.1, 0.075, 0.13), 8));
    }
    // The third lamp at the top of the rear window.
    tail.add(Surf::block(
        v(-1.345, 1.385, -0.16),
        v(-1.32, 1.41, 0.16),
        0.003,
    ));
    Ok([
        shared(body, true)?,
        shared(glass, true)?,
        shared(dark, false)?,
        shared(rims, true)?,
        shared(tail, true)?,
        shared(head, true)?,
    ])
}

const PAINTS: [[f64; 3]; 6] = [
    [0.72, 0.72, 0.7],
    [0.36, 0.37, 0.38],
    [0.02, 0.021, 0.024],
    [0.4, 0.02, 0.02],
    [0.03, 0.08, 0.22],
    [0.62, 0.6, 0.55],
];

/// Cars at the given places with their heading (rad, from `x` towards `−z`) and whether they brake.
fn cars(at: &[(V, f64, bool)], seed: u64) -> Result<Vec<Primitive>, String> {
    let model = car()?;
    let rng = Rng::new(seed, 0xCA25);
    let mut sets = vec![Vec::new(); PAINTS.len()];
    let (mut all, mut lit, mut unlit) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &(p, turn, braking)) in at.iter().enumerate() {
        let c = HerdCopy {
            mesh: 0,
            rotation: turned(turn),
            scale: 1.0,
            position: p,
        };
        let k = rng.uniform_f64(i as u32, 0, 0).powf(1.4) * PAINTS.len() as f64;
        sets[k as usize].push(c);
        all.push(c);
        if braking { lit.push(c) } else { unlit.push(c) }
    }
    let [body, glass, dark, rims, tail, head] = model;
    let mut parts = Vec::new();
    for (set, c) in sets.into_iter().zip(PAINTS) {
        if !set.is_empty() {
            parts.push(herd(vec![body.clone()], set, paint(c, 0.03)?));
        }
    }
    parts.push(herd(
        vec![glass],
        all.clone(),
        paint([0.018, 0.022, 0.024], 0.0)?,
    ));
    parts.push(herd(vec![dark], all.clone(), matte([0.025, 0.025, 0.026])));
    parts.push(herd(vec![rims], all.clone(), metal("Al", 0.25)?));
    parts.push(herd(vec![head], all, paint([0.6, 0.62, 0.62], 0.02)?));
    if !unlit.is_empty() {
        parts.push(herd(
            vec![tail.clone()],
            unlit,
            paint([0.2, 0.008, 0.006], 0.05)?,
        ));
    }
    if !lit.is_empty() {
        // Brake lamps of some 60 cd from 60 cm² (unverified).
        parts.push(herd(vec![tail], lit, glowing([1.0, 0.03, 0.012], 60_000.0)));
    }
    Ok(parts)
}

/// Turn about `y` that takes `x` to the heading `a`.
fn turned(a: f64) -> Mat3<f64> {
    let (s, c) = a.sin_cos();
    Mat3::from_rows([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
}

/// Drivers of the ring: 30 km/h wanted, one second behind the car in front, two metres at rest.
pub(super) fn drivers(accelerate: f64) -> IdmParams {
    IdmParams {
        desired_speed: Velocity::new(30.0 / 3.6),
        time_headway: Time::new(1.0),
        min_gap: Length::new(2.0),
        max_acceleration: Acceleration::new(accelerate),
        comfortable_deceleration: Acceleration::new(3.0),
        vehicle_length: Length::new(4.0),
        exponent: Dimensionless::new(4.0),
    }
}

/// Places, speeds and changes of speed after `time` of cars that start evenly spaced on a ring.
pub(super) fn ring(
    count: usize,
    long: f64,
    p: IdmParams,
    time: f64,
) -> Result<Vec<(f64, f64, f64)>, String> {
    let gap = long / count as f64;
    // Nobody keeps exactly to the middle: up to 0.6 m to each side.
    let rng = Rng::new(11, 0x21C);
    let at = (0..count)
        .map(|i| Length::new(gap * i as f64 + 1.2 * (rng.uniform_f64(i as u32, 0, 0) - 0.5) + 0.6))
        .collect();
    // Even flow: the speed at which nobody wants to change it.
    let (mut lo, mut hi) = (0.0, p.desired_speed.value());
    for _ in 0..50 {
        let m = 0.5 * (lo + hi);
        let a = p
            .acceleration(
                Velocity::new(m),
                Length::new(gap - p.vehicle_length.value()),
                Velocity::new(0.0),
            )
            .map_err(text)?;
        if a.value() > 0.0 { lo = m } else { hi = m }
    }
    let mut r =
        IdmRing::new(p, Length::new(long), at, vec![Velocity::new(lo); count]).map_err(text)?;
    let dt = 0.05;
    for _ in 0..(time / dt).round() as usize {
        r.step(Time::new(dt)).map_err(text)?;
    }
    let (x, u, g) = (r.positions(), r.speeds(), r.gaps());
    (0..count)
        .map(|i| {
            let lead = u[(i + 1) % count];
            let a = p
                .acceleration(u[i], g[i], Velocity::new(u[i].value() - lead.value()))
                .map_err(text)?;
            Ok((x[i].value(), u[i].value(), a.value()))
        })
        .collect()
}

fn traffic_jam(cx: &Cx) -> Result<Parts, String> {
    let long = cx.get("ring");
    let count = cx.count("cars").max(2);
    if long / (count as f64) < 6.0 {
        return Err("車が多すぎて輪に入らない".into());
    }
    let r = long / (2.0 * PI);
    let now = ring(count, long, drivers(cx.get("accelerate")), cx.time)?;
    let at: Vec<(V, f64, bool)> = now
        .iter()
        .map(|&(x, u, a)| {
            // The middle of the car is half a length behind its nose.
            let t = (x - 2.0) / r + PI;
            // Lamps are on while the brake is pressed: slowing by more than the engine does, or standing.
            (
                v(r * t.cos(), 0.0, -r * t.sin()),
                t + 0.5 * PI,
                a < -0.35 || u < 0.15,
            )
        })
        .collect();
    let mut parts = cars(&at, 2)?;
    // Lines on both sides of the lane.
    let mut lines = Surf::default();
    for side in [-1.0, 1.0] {
        let q = r + 1.75 * side;
        lines.add(Surf::grid(720, 1, true, |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let q = q + 0.06 * (1.0 - 2.0 * b);
            v(q * c, 0.004, -q * s)
        }));
    }
    let half = 58.0;
    let lot = Surf::heights((half, 0.8 * half), (2, 2), |_, _| 0.0);
    // Bays of the parking lot along its edge.
    for i in 0..34 {
        let x = -42.0 + 2.5 * f64::from(i);
        for z in [-0.8 * half + 0.6, 0.8 * half - 5.6] {
            lines.add(moved(
                Surf::heights((0.05, 2.5), (1, 1), |_, _| 0.004),
                v(x, 0.0, z + 2.5),
            ));
        }
    }
    let mut kerb = Surf::default();
    for s in [-1.0, 1.0] {
        kerb.add(Surf::block(
            v(-half - 0.2, -0.05, s * 0.8 * half - 0.1),
            v(half + 0.2, 0.13, s * 0.8 * half + 0.1),
            0.02,
        ));
        kerb.add(Surf::block(
            v(s * half - 0.1, -0.05, -0.8 * half),
            v(s * half + 0.1, 0.13, 0.8 * half),
            0.02,
        ));
    }
    let far = Surf::heights((3000.0, 3000.0), (2, 2), |_, _| -0.02);
    let rng = Rng::new(6, 0x7E3);
    let mut trees = Vec::new();
    for i in 0..46 {
        let u = dice(&rng, i, 0);
        let row = i % 3;
        let x = -95.0 + 12.0 * (i / 3) as f64 + 5.0 * u(0);
        let z = -0.8 * half - 7.0 - 9.0 * row as f64 - 5.0 * u(1);
        trees.push(HerdCopy {
            rotation: turned(6.0 * u(2)),
            ..copy(0, v(x, 0.0, z), 0.7 + 0.5 * u(3))
        });
    }
    // Parked cars at the back.
    let mut rows = Vec::new();
    for i in 0..33 {
        let u = dice(&rng, i, 1);
        if u(0) < 0.55 {
            let turn = if u(1) < 0.5 { 0.5 } else { -0.5 } * PI + 0.03 * (u(2) - 0.5);
            rows.push((
                v(-40.75 + 2.5 * i as f64, 0.0, -0.8 * half + 2.9 + 0.3 * u(3)),
                turn,
                false,
            ));
        }
    }
    parts.extend(cars(&rows, 3)?);
    for (meshes, _, m) in borrowed(cx, "tree", &[])? {
        parts.push(herd(meshes, trees.clone(), m));
    }
    parts.extend([
        lot.with(stuff::asphalt(101)?)?,
        lines.with(stuff::road_paint(102)?)?,
        kerb.with(stuff::concrete(103)?)?,
        far.with(stuff::turf(104)?)?,
    ]);
    Ok(parts.into())
}

/// The surface moved by `by`.
fn moved(mut s: Surf, by: V) -> Surf {
    s.map(|p| p + by);
    s
}

/// Person on foot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Walker {
    pub(super) at: [f64; 2],
    pub(super) speed: [f64; 2],
    /// Way they want to go along `x`: 1 or −1.
    pub(super) way: f64,
    /// Speed they like, m/s.
    pub(super) pace: f64,
    /// Metres walked, for the step.
    pub(super) walked: f64,
}

/// Push (m/s²) away from a walker at the distance `d` who goes with the velocity `u`: Helbing & Molnár (1995),
/// `−∇ V₀ exp(−b/σ)` with `V₀` = 2.1 m²/s² and `σ` = 0.3 m, where `b` is the small half axis of the ellipse
/// that has the place of the other now and in two seconds as its foci.
pub(super) fn shun(d: [f64; 2], u: [f64; 2]) -> [f64; 2] {
    let next = [2.0 * u[0], 2.0 * u[1]];
    let level = |x: f64, y: f64| {
        let sum = x.hypot(y) + (x - next[0]).hypot(y - next[1]);
        let b = 0.5
            * (sum * sum - next[0].powi(2) - next[1].powi(2))
                .max(0.0)
                .sqrt();
        2.1 * (-b / 0.3).exp()
    };
    let e = 1e-4;
    [
        (level(d[0] - e, d[1]) - level(d[0] + e, d[1])) / (2.0 * e),
        (level(d[0], d[1] - e) - level(d[0], d[1] + e)) / (2.0 * e),
    ]
}

/// People who wait on both sides of a street of the width `street` and cross it when the light turns.
/// Helbing & Molnár (1995), Phys. Rev. E 51, 4282, with the push of Helbing, Farkas & Vicsek (2000), Nature
/// 407, 487: `v' = (v₀ − v)/τ + Σ A exp((2R − d)/B)`; what lies behind counts less.
pub(super) fn crossing(count: usize, street: f64, wide: f64, time: f64, seed: u64) -> Vec<Walker> {
    let rng = Rng::new(seed, 0xC205);
    let mut w: Vec<Walker> = Vec::new();
    let mut tries = 0;
    while w.len() < count && tries < 60_000 {
        let u = dice(&rng, tries, 0);
        tries += 1;
        let way = if w.len() % 2 == 0 { 1.0 } else { -1.0 };
        let deep = 0.4 + 5.5 * u(0);
        let at = [-way * (0.5 * street + deep), wide * (u(1) - 0.5) * 0.98];
        if w.iter()
            .all(|q| (q.at[0] - at[0]).hypot(q.at[1] - at[1]) > 0.62)
        {
            w.push(Walker {
                at,
                speed: [0.0; 2],
                way,
                // Free speeds 1.34 ± 0.26 m/s (Weidmann 1993; unverified).
                pace: (1.34 + 0.26 * normal(u(2), u(3))).clamp(0.8, 2.0),
                walked: 3.0 * u(4),
            });
        }
    }
    let dt = 0.02;
    for step in 0..(time / dt).round() as usize {
        let pull: Vec<[f64; 2]> = w
            .iter()
            .enumerate()
            .map(|(i, p)| {
                // The rows behind start a little later.
                let start = 0.35 * (p.at[0].abs() - 0.5 * street).max(0.0);
                let go = step as f64 * dt > start.min(2.0);
                let aim = if go { p.way * p.pace } else { 0.0 };
                let mut f = [(aim - p.speed[0]) / 0.5, -p.speed[1] / 0.5];
                for (k, q) in w.iter().enumerate() {
                    if k == i {
                        continue;
                    }
                    let d = [p.at[0] - q.at[0], p.at[1] - q.at[1]];
                    let l = d[0].hypot(d[1]).max(1e-3);
                    if l > 5.0 {
                        continue;
                    }
                    // Those who come from behind (more than 100° off the way) count half.
                    let ahead = -(d[0] * p.way) / l;
                    let look = if ahead >= 100f64.to_radians().cos() {
                        1.0
                    } else {
                        0.5
                    };
                    let push = 25.0 * ((0.5 - l) / 0.08).exp().min(3.0);
                    let away = shun(d, q.speed);
                    f[0] += push * d[0] / l + look * away[0];
                    f[1] += push * d[1] / l + look * away[1];
                }
                let over = p.at[1].abs() - 0.5 * wide;
                if over > 0.0 {
                    f[1] -= 6.0 * over * p.at[1].signum();
                }
                f
            })
            .collect();
        for (p, f) in w.iter_mut().zip(pull) {
            p.speed = [p.speed[0] + dt * f[0], p.speed[1] + dt * f[1]];
            let s = p.speed[0].hypot(p.speed[1]);
            let most = 1.3 * p.pace;
            if s > most {
                p.speed = p.speed.map(|x| x * most / s);
            }
            for k in 0..2 {
                p.at[k] += dt * p.speed[k];
            }
            p.walked += dt * s.min(most);
        }
    }
    w
}

/// Rows of people: how much more often the nearest person in front goes the same way than by chance, −1 to 1.
#[cfg(test)]
pub(super) fn lanes(w: &[Walker], street: f64) -> f64 {
    let (mut same, mut all) = (0.0, 0.0);
    for p in w.iter().filter(|p| p.at[0].abs() < 0.4 * street) {
        let next = w
            .iter()
            .filter(|q| {
                let d = (q.at[0] - p.at[0]) * p.way;
                d > 0.05 && (q.at[1] - p.at[1]).abs() < 0.35
            })
            .min_by(|a, b| {
                (a.at[0] - p.at[0])
                    .abs()
                    .total_cmp(&(b.at[0] - p.at[0]).abs())
            });
        if let Some(q) = next {
            same += if q.way == p.way { 1.0 } else { -1.0 };
            all += 1.0;
        }
    }
    same / f64::max(all, 1.0)
}

/// Person 1.7 m tall that walks along `x`, at the phase `t` of the stride (0 to 1), with the length of step
/// `stride` over the usual: coat, trousers, skin, hair, shoes, bag.
fn person(t: f64, stride: f64) -> Result<[Arc<Mesh>; 6], String> {
    let (mut legs, mut shoes, mut coat, mut skin) =
        (Vec::new(), Surf::default(), Vec::new(), Vec::new());
    for side in [-1.0, 1.0] {
        let a = 2.0 * PI * t + if side > 0.0 { PI } else { 0.0 };
        let hip = v(0.0, 0.9, 0.085 * side);
        let swing = 0.42 * stride * a.sin();
        // The knee bends while the leg comes forward.
        let bend = (0.12 + 0.75 * a.cos().max(0.0).powi(2)) * stride + 0.03;
        let knee = hip + v(swing.sin(), -swing.cos(), 0.0) * 0.43;
        let low = swing - bend;
        let foot = knee + v(low.sin(), -low.cos(), 0.0) * 0.41;
        let path = [
            hip + v(0.0, 0.05, 0.0),
            hip,
            (hip + knee) * 0.5,
            knee,
            (knee + foot) * 0.5,
            foot,
        ];
        legs.push(Surf::tube(&path, 14, |i| {
            [0.085, 0.092, 0.08, 0.062, 0.06, 0.052][i]
        }));
        let tip = (low * 0.8).clamp(-0.6, 0.35);
        let mut shoe = ball(v(0.0, 0.0, 0.0), v(0.14, 0.045, 0.047), 10);
        shoe.map(|p| {
            let q = v(p.x + 0.06, p.y.max(-0.03), p.z);
            foot + v(
                q.x * tip.cos() - q.y * tip.sin(),
                q.x * tip.sin() + q.y * tip.cos() - 0.02,
                q.z,
            )
        });
        shoes.add(shoe);
        // Arms swing against the legs.
        let arm = -0.45 * stride * a.sin();
        let top = v(0.0, 1.375, 0.185 * side);
        let elbow = top + v(arm.sin(), -arm.cos(), 0.16 * side) * 0.27;
        let fore = arm + 0.35;
        let hand = elbow + v(fore.sin(), -fore.cos(), 0.0) * 0.24;
        coat.push(Surf::tube(
            &[
                top + v(0.0, 0.01, -0.03 * side),
                top,
                (top + elbow) * 0.5,
                elbow,
                hand,
            ],
            12,
            |i| [0.05, 0.062, 0.055, 0.047, 0.038][i],
        ));
        skin.push(ball(
            hand + v(fore.sin(), -fore.cos(), 0.0) * 0.06,
            v(0.035, 0.055, 0.025),
            8,
        ));
    }
    let shape = [
        (0.0, 0.82, 0.1),
        (0.0, 0.83, 0.165),
        (0.0, 0.95, 0.172),
        (0.0, 1.08, 0.16),
        (0.01, 1.22, 0.175),
        (0.01, 1.34, 0.19),
        (0.0, 1.41, 0.165),
        (0.0, 1.455, 0.085),
        (0.0, 1.47, 0.05),
    ];
    let n = shape.len() - 1;
    coat.push(Surf::grid(24, n, true, |a, b| {
        let (x, y, w) = shape[(b * n as f64).round() as usize];
        let (s, c) = (2.0 * PI * a).sin_cos();
        v(x + 0.66 * w * c, y, -w * s)
    }));
    skin.push(Surf::tube(
        &[v(0.0, 1.42, 0.0), v(0.012, 1.55, 0.0)],
        12,
        |_| 0.05,
    ));
    skin.push(ball(v(0.02, 1.6, 0.0), v(0.095, 0.118, 0.077), 14));
    let mut hair = ball(v(-0.004, 1.622, 0.0), v(0.103, 0.114, 0.087), 16);
    // Open in front, down to the nape behind.
    hair.t.retain(|t| {
        let c = t
            .iter()
            .fold(v(0.0, 0.0, 0.0), |m, &i| m + hair.v[i as usize])
            * (1.0 / 3.0);
        c.y > 1.665 + 0.9 * (c.x - 0.02) || c.x < -0.035 && c.y > 1.53
    });
    let mut bag = Surf::block(v(-0.27, 1.0, -0.13), v(-0.1, 1.38, 0.13), 0.03);
    bag.map(|p| v(p.x + 0.04 * ((p.y - 1.2) / 0.2).powi(2), p.y, p.z));
    Ok([
        Arc::new(joined(coat)?),
        Arc::new(joined(legs)?),
        Arc::new(joined(skin)?),
        shared(hair, true)?,
        shared(shoes, true)?,
        shared(bag, false)?,
    ])
}

fn cloth(c: [f64; 3], seed: u32) -> Result<echo_light::integrator::Material, String> {
    stuff::Kit {
        tones: vec![rgb::reflectance(c.map(|x| 0.7 * x)), rgb::reflectance(c)],
        tone: stuff::grain(
            0.6,
            (0.0, 1.0),
            vec![stuff::fractal([0.12; 3], 4, 0.4, seed)],
        ),
        index: 1.0,
        alpha: echo_light::integrator::extended::grain::Grain::even(0.8),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.11, 0.2, 0.11], 3, 0.012, seed + 1)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

fn crowd(cx: &Cx) -> Result<Parts, String> {
    let (street, wide) = (13.0, cx.get("width"));
    let seed = cx.count("seed") as u64;
    let w = crossing(cx.count("people"), street, wide, cx.time, seed);
    let rng = Rng::new(seed, 0xC206);
    let phases = 10;
    let mut models: Vec<Vec<Arc<Mesh>>> = vec![Vec::new(); 6];
    for i in 0..=phases {
        // The last one stands.
        let (t, s) = if i == phases {
            (0.0, 0.0)
        } else {
            (f64::from(i) / f64::from(phases), 1.0)
        };
        for (list, m) in models.iter_mut().zip(person(t, s)?) {
            list.push(m);
        }
    }
    let coats = [
        [0.03, 0.032, 0.04],
        [0.3, 0.3, 0.31],
        [0.62, 0.6, 0.56],
        [0.05, 0.07, 0.12],
        [0.2, 0.05, 0.045],
        [0.3, 0.22, 0.14],
        [0.11, 0.13, 0.1],
        [0.42, 0.34, 0.22],
    ];
    let trousers = [
        [0.03, 0.03, 0.035],
        [0.06, 0.09, 0.17],
        [0.22, 0.17, 0.11],
        [0.13, 0.13, 0.14],
    ];
    let hairs = [
        [0.012, 0.01, 0.009],
        [0.07, 0.035, 0.018],
        [0.33, 0.32, 0.31],
    ];
    let skins = [[0.52, 0.32, 0.22], [0.4, 0.23, 0.14], [0.2, 0.1, 0.06]];
    let mut sets: Vec<(usize, [f64; 3], u32, Vec<HerdCopy>)> = Vec::new();
    let mut add = |part: usize, c: [f64; 3], copy: HerdCopy| match sets
        .iter_mut()
        .find(|s| s.0 == part && s.1 == c)
    {
        Some(s) => s.3.push(copy),
        None => {
            let k = 110 + 2 * sets.len() as u32;
            sets.push((part, c, k, vec![copy]));
        }
    };
    for (i, p) in w.iter().enumerate() {
        let u = dice(&rng, i, 0);
        let s = p.speed[0].hypot(p.speed[1]);
        let turn = if s > 0.15 {
            (-p.speed[1]).atan2(p.speed[0])
        } else if p.way > 0.0 {
            0.5 * (u(0) - 0.5)
        } else {
            PI + 0.5 * (u(0) - 0.5)
        };
        let phase = if s > 0.15 {
            // A stride of two steps is 1.4 m.
            ((p.walked / 1.4).fract() * f64::from(phases)) as u32 % phases as u32
        } else {
            phases as u32
        };
        let c = HerdCopy {
            mesh: phase,
            rotation: turned(turn),
            scale: 0.92 + 0.15 * u(1),
            position: v(
                p.at[0],
                if p.at[0].abs() > 0.5 * street {
                    0.14
                } else {
                    0.012
                },
                p.at[1],
            ),
        };
        let pick = |k: u32, n: usize| (u(k) * n as f64) as usize;
        add(0, coats[pick(2, coats.len())], c);
        add(1, trousers[pick(3, trousers.len())], c);
        add(2, skins[(u(4).powi(3) * 3.0) as usize], c);
        add(3, hairs[(u(5).powi(2) * 3.0) as usize], c);
        add(4, [[0.03, 0.028, 0.026], [0.6, 0.6, 0.58]][pick(6, 2)], c);
        if u(7) < 0.4 {
            add(5, coats[pick(8, 5)], c);
        }
    }
    let mut parts = Vec::new();
    for (part, c, seed, copies) in sets {
        let m = match part {
            2 => paint(c, 0.4)?,
            4 => paint(c, 0.3)?,
            _ => cloth(c, seed)?,
        };
        parts.push(herd(models[part].clone(), copies, m));
    }
    // Street along `z`, with stripes 45 cm wide, stop lines and waiting cars.
    let far = 60.0;
    let mut lines = Surf::default();
    let mut z = -0.5 * wide;
    while z < 0.5 * wide {
        lines.add(moved(
            Surf::heights((0.5 * street - 0.5, 0.225), (12, 1), |_, _| 0.004),
            v(0.0, 0.0, z + 0.225),
        ));
        z += 0.9;
    }
    for s in [-1.0, 1.0] {
        lines.add(moved(
            Surf::heights((0.25 * street - 0.2, 0.2), (4, 1), |_, _| 0.004),
            v(-s * 0.25 * street, 0.0, s * (0.5 * wide + 2.2)),
        ));
        lines.add(moved(
            Surf::heights((0.07, 0.5 * (far - 0.5 * wide - 2.4)), (1, 4), |_, _| 0.004),
            v(0.0, 0.0, s * 0.5 * (far + 0.5 * wide + 2.4)),
        ));
    }
    let mut waiting = Vec::new();
    for s in [-1.0, 1.0] {
        for lane in 0..2 {
            for row in 0..5 {
                let u = dice(&rng, 40 * row + 2 * lane + usize::from(s > 0.0), 3);
                let x = -s * street * (0.125 + 0.25 * lane as f64);
                let z = s * (0.5 * wide + 4.9 + 5.4 * row as f64 + 0.8 * u(0) * row.min(1) as f64);
                // They look towards the crossing.
                waiting.push((v(x, 0.0, z), 0.5 * PI * s, true));
            }
        }
    }
    parts.extend(cars(&waiting, 5)?);
    // Pavements of slabs with a kerb.
    let (mut slabs, mut kerb) = (Vec::new(), Surf::default());
    let slab = shared(
        Surf::block(v(-0.297, -0.06, -0.297), v(0.297, 0.0, 0.297), 0.004),
        false,
    )?;
    for s in [-1.0, 1.0] {
        for i in 0..16 {
            for j in -50..50 {
                let u = dice(&rng, (i * 200 + j + 100) as usize, 4 + u32::from(s > 0.0));
                slabs.push(HerdCopy {
                    rotation: upright(v(0.006 * (u(0) - 0.5), 1.0, 0.006 * (u(1) - 0.5)), 0.0),
                    ..copy(
                        0,
                        v(
                            s * (0.5 * street + 0.48 + 0.6 * f64::from(i)),
                            0.128 + 0.003 * u(2),
                            0.6 * f64::from(j) + 0.3,
                        ),
                        1.0,
                    )
                });
            }
        }
        for j in -30..30 {
            let z = f64::from(j);
            // Lowered where people cross.
            let y = if z.abs() < 0.5 * wide { 0.05 } else { 0.13 };
            kerb.add(Surf::block(
                v(s * (0.5 * street + 0.09) - 0.085, -0.05, z + 0.004),
                v(s * (0.5 * street + 0.09) + 0.085, y, z + 0.996),
                0.012,
            ));
        }
    }
    parts.extend([
        Surf::heights((0.5 * street + 0.1, far), (2, 2), |_, _| 0.0).with(stuff::asphalt(105)?)?,
        lines.with(stuff::road_paint(106)?)?,
        herd(vec![slab], slabs, stuff::concrete(107)?),
        kerb.with(stuff::concrete(108)?)?,
        Surf::heights((80.0, 80.0), (2, 2), |_, _| -0.05).with(stuff::soil(0.0, 109)?)?,
    ]);
    Ok(parts.into())
}

/// Speed (m/s) at which a bird of the mass `m` (kg) and the wing span `b` (m) gets furthest on its fat:
/// induced power `2 k (m g)² / (π b² ρ v)` against drag `½ ρ A v³` (Pennycuick 2008; the numbers of the
/// migration lab, unverified).
pub(super) fn cruise(m: f64, b: f64, g: f64) -> f64 {
    let rho = 1.2;
    let area = 0.1 * 0.00813 * m.powf(0.666) + 0.014 * 0.16 * m.powf(0.72);
    let induced = 2.0 * 1.2 * (m * g).powi(2) / (PI * b * b * rho);
    // Least drag `induced / v² + ½ ρ A v²`.
    (induced / (0.5 * rho * area)).powf(0.25)
}

/// Mean upwash over a wing of the span 1 whose middle flies `y` beside that of the bird in front, for an even
/// strength of its two trailing vortices: they roll up `π/4` apart, with a core of `core`.
pub(super) fn upwash(y: f64, core: f64) -> f64 {
    let half = PI / 8.0;
    let n = 80;
    (0..n)
        .map(|i| {
            let x = y + (f64::from(i) + 0.5) / f64::from(n) - 0.5;
            let one = |d: f64| d / (d * d + core * core);
            one(x - half) - one(x + half)
        })
        .sum::<f64>()
        / f64::from(n)
}

/// Goose with the span 1 heading along `x`, wings at the phase `beat` of the stroke: dark parts, body, belly.
fn goose(beat: f64) -> Result<[Arc<Mesh>; 3], String> {
    let up = 0.42 * beat.sin() + 0.08;
    let tip = 0.42 * (beat - 0.9).sin() + 0.1;
    let mut dark = Surf::tube(
        &[
            v(0.18, 0.0, 0.0),
            v(0.25, 0.008, 0.0),
            v(0.33, 0.018, 0.0),
            v(0.39, 0.022, 0.0),
            v(0.425, 0.022, 0.0),
            v(0.455, 0.018, 0.0),
            v(0.48, 0.013, 0.0),
        ],
        12,
        |i| [0.032, 0.019, 0.014, 0.017, 0.021, 0.013, 0.005][i],
    );
    // Tail.
    dark.add(loft(
        &[
            [-0.33, -0.004, 0.0, 0.05],
            [-0.27, -0.008, 0.004, 0.05],
            [-0.2, -0.02, 0.018, 0.035],
        ],
        2.0,
        12,
    ));
    let body = loft(
        &[
            [-0.24, -0.018, 0.016, 0.022],
            [-0.16, -0.045, 0.034, 0.045],
            [-0.05, -0.062, 0.05, 0.064],
            [0.06, -0.06, 0.052, 0.064],
            [0.15, -0.044, 0.042, 0.048],
            [0.21, -0.025, 0.028, 0.028],
        ],
        2.2,
        20,
    );
    let mut wings = body;
    for side in [-1.0, 1.0] {
        let mut wing = Surf::grid(14, 26, false, |a, b| {
            // From the shoulder to the wrist and on to the hand.
            let s = 0.5 * b;
            let (z, y) = if s < 0.24 {
                (s * up.cos(), s * up.sin())
            } else {
                let q = s - 0.24;
                (
                    0.24 * up.cos() + q * tip.cos(),
                    0.24 * up.sin() + q * tip.sin(),
                )
            };
            let front =
                0.115 - 0.5 * (s - 0.2).max(0.0) * (s - 0.2).max(0.0) * 3.4 + 0.12 * s.min(0.2);
            let chord = 0.165 * (1.0 - (2.0 * s).powf(3.2) * 0.72);
            // Fingers at the end of the wing.
            let notch = if s > 0.38 {
                0.02 * ((s - 0.38) * 330.0).sin().max(0.0) * a
            } else {
                0.0
            };
            let camber = 0.018 * (PI * a).sin();
            v(
                front - chord * a - notch,
                0.028 + y + camber,
                side * (0.03 + 0.94 * z),
            )
        });
        if side < 0.0 {
            wing.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        wings.add(wing);
    }
    // White under the tail.
    let belly = loft(
        &[
            [-0.29, -0.013, -0.004, 0.03],
            [-0.2, -0.042, 0.0, 0.034],
            [-0.13, -0.054, 0.0, 0.04],
        ],
        2.0,
        12,
    );
    Ok([
        shared(dark, true)?,
        shared(wings, true)?,
        shared(belly, true)?,
    ])
}

fn migrating_geese(cx: &Cx) -> Result<Parts, String> {
    let g = super::kit::gravity(cx)?;
    let (mass, span) = (cx.get("mass"), cx.get("span"));
    let speed = cruise(mass, span, g);
    // Best place beside the bird in front.
    let beside = (60..160)
        .map(|i| 0.01 * f64::from(i))
        .max_by(|a, b| upwash(*a, 0.06).total_cmp(&upwash(*b, 0.06)))
        .unwrap_or(0.8)
        * span;
    let rate = 4.4;
    let wave = speed / rate;
    let phases = 16;
    let mut models: Vec<Vec<Arc<Mesh>>> = vec![Vec::new(); 3];
    for i in 0..phases {
        for (list, m) in models
            .iter_mut()
            .zip(goose(2.0 * PI * f64::from(i) / f64::from(phases))?)
        {
            list.push(m);
        }
    }
    let rng = Rng::new(cx.count("seed") as u64, 0x6005E);
    let mut copies = Vec::new();
    let heading: f64 = 0.35;
    for (k, (at, count)) in [
        (v(-2.0, 24.0, -40.0), cx.count("count")),
        (v(60.0, 62.0, -190.0), cx.count("count") + 8),
        (v(-150.0, 85.0, -330.0), cx.count("count") + 14),
        (v(170.0, 96.0, -470.0), cx.count("count") + 4),
    ]
    .into_iter()
    .enumerate()
    {
        let mut back = [0.0, 0.0];
        for i in 0..count {
            let u = dice(&rng, i, k as u32);
            // Leader, then one on each side by turns; one arm is longer.
            let arm = usize::from(i % 5 == 0 || i % 2 == 0);
            let side = if arm == 0 { -1.0 } else { 1.0 };
            let rank = (1..=i)
                .filter(|j| usize::from(j % 5 == 0 || j % 2 == 0) == arm)
                .count() as f64;
            let lag = if i == 0 {
                0.0
            } else {
                back[arm] += span * (0.95 + 0.7 * u(0));
                back[arm]
            };
            let across = side * rank * beside + 0.12 * span * (u(1) - 0.5);
            // The wing follows the path that the wing in front has drawn through the air.
            let beat = (cx.time * rate + lag / wave + 0.12 * (u(2) - 0.5)).rem_euclid(1.0);
            let drift = 0.25 * span * (0.5 * cx.time + 6.0 * u(3)).sin();
            let (s, c) = heading.sin_cos();
            let ahead = speed * (cx.time - 5.0) - lag + 0.2 * drift;
            let p = at
                + v(
                    c * ahead + s * across,
                    0.35 * drift + 0.5 * (u(4) - 0.5),
                    s * -ahead + c * across,
                );
            copies.push(HerdCopy {
                mesh: ((beat * f64::from(phases)) as u32).min(phases as u32 - 1),
                rotation: turned(heading),
                scale: span * (0.95 + 0.1 * u(5)),
                position: p,
            });
        }
    }
    let [dark, body, belly]: [Vec<Arc<Mesh>>; 3] = models.try_into().map_err(|_| "meshes")?;
    let feathers = |a: [f64; 3], b: [f64; 3], seed: u32| {
        stuff::Kit {
            tones: vec![rgb::reflectance(a), rgb::reflectance(b)],
            tone: stuff::grain(
                0.5,
                (0.0, 1.0),
                vec![stuff::fractal([0.05; 3], 3, 0.7, seed)],
            ),
            index: 1.2,
            alpha: echo_light::integrator::extended::grain::Grain::even(0.6),
            relief: None,
            through: 0.06,
            lying: false,
        }
        .made()
    };
    let mut parts = vec![
        herd(
            dark,
            copies.clone(),
            feathers([0.012, 0.011, 0.01], [0.03, 0.028, 0.026], 121)?,
        ),
        herd(
            body,
            copies.clone(),
            feathers([0.07, 0.055, 0.04], [0.2, 0.165, 0.125], 122)?,
        ),
        herd(
            belly,
            copies,
            feathers([0.6, 0.59, 0.56], [0.7, 0.69, 0.66], 123)?,
        ),
    ];
    if cx.get("land") > 0.5 {
        // Field with a row of trees.
        let land = place(cx, "meadow", &[("height", 14.0)])?;
        parts.extend(land.primitives);
        let mut trees = Vec::new();
        for i in 0..70 {
            let u = dice(&rng, i, 20);
            let x = -170.0 + 5.0 * i as f64 + 6.0 * u(0);
            trees.push(HerdCopy {
                rotation: turned(6.0 * u(1)),
                ..copy(
                    0,
                    v(x, -0.5, -120.0 - 0.12 * x - 14.0 * u(2)),
                    0.6 + 0.75 * u(3),
                )
            });
        }
        for (meshes, _, m) in borrowed(cx, "tree", &[("leaves", 40_000.0)])? {
            parts.push(herd(meshes, trees.clone(), m));
        }
    }
    Ok(parts.into())
}

pub(super) const TRAFFIC_JAM: Phenomenon = Phenomenon {
    id: "traffic_jam",
    label: "ひとりでに生まれる渋滞（輪の道）",
    group: Group::Pattern,
    terms: &["PH-19-011"],
    about: "一周 230 m の輪を 22 台が時速 30 km を目標に走る実験（Sugiyama ら 2008）を上空から見る。事故も信号も無いのに、わずかな間隔の乱れ（初めに ±0.6 m、乱数）が後ろの車ほど強いブレーキになり、止まる車の塊が生まれて後ろへ進む。追従の模型 IDM（Treiber ら 2000）で解き、強く減速している車と止まった車のブレーキ灯をつける。運転者の数値は代表値（unverified）で、渋滞が後ろへ進む速さは時速 12 km ほどになり、実験の約 20 km より遅い。車の形と色、周りの木は決まった形",
    inputs: &[
        input("cars", "走る車の数", "台", 22.0, 4.0, 34.0),
        input("ring", "一周の長さ", "m", 230.0, 100.0, 260.0),
        input("accelerate", "加速の強さ", "m/s²", 1.0, 0.2, 3.0),
    ],
    duration: Some(520.0),
    view: View::new(
        [-6.0, 36.0, 60.0],
        [0.0, 0.0, 3.0],
        54.0,
        Light::Bare(42.0, 200.0),
    ),
    build: traffic_jam,
};

pub(super) const CROWD: Phenomenon = Phenomenon {
    id: "crowd",
    label: "横断歩道の人の流れ",
    group: Group::Pattern,
    terms: &["PH-19-037"],
    about: "両側で待っていた人が、信号が変わると一斉に渡る。互いに近づきすぎまいとする力（社会力模型、Helbing と Molnár 1995）で、向かい合う流れが列に分かれながらすれ違う（列のまとまりは実際より弱い）。力の強さと届く距離は同論文の値、体の触れ合いは Helbing ら（2000）の値（どちらも unverified）。後ろの列ほど遅れて歩き出す時間と、道幅から出ない力は仮の値。行きたい速さは 1.34 ± 0.26 m/s（unverified）。人の姿は 10 通りの歩幅の決まった形で、服の色は乱数。車は止まっている",
    inputs: &[
        input("people", "人の数", "人", 150.0, 2.0, 260.0),
        input("width", "横断歩道の幅", "m", 9.0, 3.0, 16.0),
        input("seed", "並びの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(14.0),
    view: View::new(
        [-11.0, 11.0, 14.5],
        [0.4, 0.0, 0.6],
        40.0,
        Light::Bare(48.0, 60.0),
    ),
    build: crowd,
};

pub(super) const MIGRATING_GEESE: Phenomenon = Phenomenon {
    id: "migrating_geese",
    label: "V 字で渡るガン",
    group: Group::Life,
    terms: &["PH-26-011"],
    about: "渡りの途中のカナダガンの群れ。前の鳥の翼の端から出る渦の外側では空気が昇るので、斜め後ろの、翼の幅の約 π/4 だけ横にずれた所が楽に飛べる。そこに並ぶと V 字になる。横の間隔は渦の対の昇る風を翼の幅で平均して最大になる所、速さは同じ脂肪で最も遠くへ行ける速さ（Pennycuick 2008 の式、係数は unverified）。羽ばたきは前の翼の先が通った跡をなぞる（Portugal ら 2014）。前後の間隔とゆらぎは乱数、羽ばたきの速さ（毎秒 4.4 回）と振れ方、渦の芯の太さは仮の値（unverified）",
    inputs: &[
        input("count", "手前の群れの数", "羽", 17.0, 1.0, 60.0),
        input("mass", "体重", "kg", 3.6, 0.5, 8.0),
        input("span", "翼の幅", "m", 1.5, 0.5, 2.5),
        input("land", "野原と木（0 か 1）", "1", 1.0, 0.0, 1.0),
        input("seed", "並びの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(10.0),
    view: View::new(
        [0.0, 1.6, 0.0],
        [-3.0, 19.0, -40.0],
        44.0,
        Light::Bare(24.0, 215.0),
    ),
    build: migrating_geese,
};
