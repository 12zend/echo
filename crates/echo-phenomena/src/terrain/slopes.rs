//! Landslide, debris flow, rockfall and liquefied ground.

use std::f64::consts::PI;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Frequency, Length, Pressure, Quantity, Velocity};
use echo_geo::slope::bingham::BinghamFlow;
use echo_geo::slope::bishop::{CircularSlip, PlaneGround, SlipStrength, factor_of_safety};
use echo_geo::slope::rockfall::{RockState, Rockfall};
use echo_light::geometry::HerdCopy;

use super::common::*;
use super::volcano::haze;
use crate::fields::stretched;
use crate::places::{herd, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Parts, phases, stuff};

pub(super) const SLIDE: ([f64; 3], [f64; 3]) = ([95.0, 62.0, 300.0], [2.0, 48.0, 0.0]);
pub(super) const DEBRIS: ([f64; 3], [f64; 3]) = ([14.5, 1.9, 3.6], [-4.0, 0.7, -0.6]);
pub(super) const FALL: ([f64; 3], [f64; 3]) = ([25.0, 3.5, 42.0], [-13.0, 15.5, -3.0]);
pub(super) const QUAKE: ([f64; 3], [f64; 3]) = ([-9.5, 1.65, 13.0], [1.2, 1.9, 0.0]);

/// The slip surface of the slide: part of a cylinder through the head and the foot of the slope
/// `y = foot + tan(β) (−z)`, of the depth `deep` below the straight line between them.
struct Slip {
    middle: [f64; 2],
    radius: f64,
    ends: [f64; 2],
}

const RISE: f64 = 95.0;
const LONG: f64 = 190.0;

impl Slip {
    /// `z` runs down the hill; the head is at `−LONG/2`.
    fn new(deep: f64) -> Self {
        let half = 0.5 * LONG.hypot(RISE);
        let radius = (half * half + deep * deep) / (2.0 * deep);
        let (s, c) = RISE.atan2(LONG).sin_cos();
        let up = radius - deep;
        Self {
            middle: [up * s, 0.5 * RISE + up * c],
            radius,
            ends: [-0.5 * LONG, 0.5 * LONG],
        }
    }

    fn height(&self, z: f64) -> f64 {
        let d = z - self.middle[0];
        self.middle[1] - (self.radius * self.radius - d * d).max(0.0).sqrt()
    }

    /// Safety against sliding (Bishop) with the share `wet` of the load borne by the water in the pores.
    fn safety(&self, wet: f64, cohesion: f64, friction: f64) -> Result<f64, String> {
        factor_of_safety(
            &CircularSlip {
                center_x: Length::new(self.middle[0]),
                center_y: Length::new(self.middle[1]),
                radius: Length::new(self.radius),
            },
            &PlaneGround {
                intercept: Length::new(0.5 * RISE),
                gradient: RISE / LONG,
            },
            &SlipStrength {
                cohesion: Pressure::new(cohesion),
                friction_angle: friction,
                unit_weight: Quantity::new(1.9e4),
                pore_ratio: wet,
            },
            Length::new(self.ends[0] + 1e-6),
            Length::new(self.ends[1] - 1e-6),
            60,
        )
        .map(|f| f.value())
        .map_err(text)
    }
}

/// Way (m) of the sliding mass at `time`: a block on the arc, pulled by its weight and held by the strength
/// that is left once the soil is broken (half of the cohesion and three quarters of the friction).
pub(super) fn slide(cx: &Cx, time: f64) -> Result<(f64, f64), String> {
    let g = gravity(cx)?;
    let slip = Slip::new(cx.get("deep"));
    let (c, phi) = (1e3 * cx.get("cohesion"), cx.get("friction").to_radians());
    let wet = 0.01 * cx.get("water");
    let safe = slip.safety(wet, c, phi)?;
    if safe >= 1.0 {
        return Ok((safe, 0.0));
    }
    let weak = slip.safety(wet, 0.0, (0.72 * phi.tan()).atan())?;
    let slope = RISE.atan2(LONG);
    let (mut s, mut u) = (0.0, 0.0);
    let dt = 0.02;
    for _ in 0..(time / dt) as usize {
        // The arc flattens towards its foot, and the foot runs out on level ground.
        let tilt = slope - s / slip.radius;
        let a = g * (tilt.sin() - weak * slope.sin() * tilt.cos() / slope.cos());
        u = f64::max(u + dt * a, 0.0);
        s += dt * u;
        if u <= 0.0 && s > 0.0 {
            break;
        }
    }
    Ok((safe, s))
}

pub(super) fn landslide(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x51D3);
    let slip = Slip::new(cx.get("deep"));
    let (_, way) = slide(cx, cx.time)?;
    let wide = 0.5 * cx.get("wide");
    // Hill before the slide: level fields in front, a rounded top behind.
    let before = move |x: f64, z: f64| {
        let q = z / LONG;
        let line = if q < -0.5 {
            RISE + 26.0 * (1.0 - ((q + 0.5) * LONG / 75.0).exp())
        } else {
            RISE * (0.5 - q)
        };
        // Smooth foot.
        let foot = 9.0 * (1.0 + ((line - 3.0) / 9.0).exp()).ln();
        let p = v(x, 0.0, z);
        let bumps = (3.2 * noise(seed, p * (1.0 / 42.0), 5)
            + 14.0 * noise(seed + 1, p * (1.0 / 170.0), 2))
            * step(0.62 * LONG, 0.2 * LONG, z);
        let far =
            210.0 * step(190.0, 1500.0, -z) * (0.7 + 0.6 * noise(seed + 2, p * (1.0 / 420.0), 5));
        foot + bumps + far + 0.25 * noise(seed + 3, p * 0.05, 3)
    };
    // The cut narrows to a horseshoe at the head.
    let cut = move |x: f64, z: f64| {
        let q = (z / LONG + 0.5).clamp(0.0, 1.0);
        let half = wide * (0.25 + 0.75 * (1.0 - (1.0 - (q * 2.2).min(1.0)).powi(2)).sqrt());
        let ragged = 1.0 + 0.16 * noise(seed + 4, v(x, 0.0, z) * (1.0 / 24.0), 4);
        let side = 1.0 - (x / (half * ragged)).powi(2);
        let top = before(x, z);
        if !(-0.5..=0.5).contains(&(z / LONG)) || side <= 0.0 {
            return (0.0, top);
        }
        let plane = RISE * (0.5 - z / LONG);
        (((plane - slip.height(z)).max(0.0)) * side.powf(0.6), top)
    };
    // The mass moves down as a whole, stretches and breaks into lobes; loosened soil takes a fifth more room.
    let stretch = 1.0 + 0.75 * step(0.0, 90.0, way);
    let from = |z: f64| -0.5 * LONG + (z + 0.5 * LONG - 0.35 * way) / stretch;
    let grow = 1.2 / stretch;
    let after = |x: f64, z: f64| -> (f64, f64) {
        let (gone, top) = cut(x, z);
        if way <= 0.0 {
            return (top, 0.0);
        }
        let bed = top - gone;
        let spread = 1.0 + 0.45 * step(0.2 * LONG, 0.9 * LONG, z);
        let (mass, _) = cut(x / spread, from(z));
        let p = v(x, 0.0, z);
        let lobes = 1.0
            + 0.45 * noise(seed + 5, v(x, 0.0, 1.8 * z) * (1.0 / 19.0), 5)
            + 0.22 * (2.0 * PI * z / 17.0 + 2.0 * noise(seed + 6, p * 0.04, 2)).sin();
        let lying = grow / spread * mass * lobes.max(0.1);
        let y = bed + lying;
        let clods = 0.9 * noise(seed + 7, p * 0.35, 4) * step(0.2, 1.5, lying);
        // Streaks where the mass has scraped along its bed.
        let scars = 0.5 * noise(seed + 8, v(0.45 * x, 0.0, 0.03 * z), 3) * step(1.0, 3.0, gone);
        (
            (y + clods + scars).max(bed),
            if gone > 0.4 || lying > 0.35 {
                1.0 + lying
            } else {
                0.0
            },
        )
    };
    let land = vista(SLIDE, (25.0, 5000.0), (1000, 680), |x, z| after(x, z).0);
    let mut primitives = painted(
        &land,
        |m, n| {
            let (_, bare) = after(m.x, m.z);
            if bare > 0.0 {
                if bare < 1.6 || n.y < 0.66 { 1 } else { 2 }
            } else if m.z > 0.60 * LONG + 8.0 * noise(9, m * 0.03, 2) {
                3
            } else {
                0
            }
        },
        vec![
            stuff::hillside(1401)?,
            earth(
                &[
                    [0.17, 0.105, 0.058],
                    [0.28, 0.185, 0.11],
                    [0.40, 0.295, 0.19],
                ],
                14.0,
                0.5,
                0.12,
                1402,
            )?,
            earth(
                &[
                    [0.11, 0.066, 0.036],
                    [0.21, 0.13, 0.073],
                    [0.33, 0.23, 0.14],
                ],
                7.0,
                0.7,
                0.22,
                1403,
            )?,
            stuff::turf(1404)?,
        ],
    )?;
    // Woods, with the trees of the slope carried down and thrown over.
    let (mut standing, mut fallen) = (Vec::new(), Vec::new());
    for i in 0..11_000u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let (x, z) = (430.0 * (u(0) - 0.5) * 1.6, -330.0 + 445.0 * u(1));
        let high = 9.0 + 9.0 * u(2);
        let open = noise(seed + 9, v(x, 0.0, z) * 0.02, 3) > 0.42;
        let (y, bare) = after(x, z);
        if open || z > 0.56 * LONG {
            continue;
        }
        if bare == 0.0 {
            standing.push((v(x, y - 0.3, z), high));
        } else if u(3) < 0.22 && bare > 1.5 {
            fallen.push((v(x, y - 0.1, z), high));
        }
    }
    primitives.extend(conifers(&rng, 320, &standing, |_| v(0.0, 0.0, 0.0))?);
    let toppled = |p: V| {
        let a = 9.0 * noise(seed + 10, p * 0.21, 2);
        v(a.cos(), -0.75, a.sin()) * 1.5
    };
    primitives.extend(conifers(&rng, 330, &fallen, toppled)?);
    // Blocks of soil on the tongue.
    let blocks: Vec<HerdCopy> = (0..2600u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 2, k);
            let (x, z) = (3.0 * wide * (u(0) - 0.5), LONG * (1.5 * u(1) - 0.45));
            let (y, bare) = after(x, z);
            (bare > 1.5).then(|| tumbled(&rng, i, 3, 6, 0.25 + 1.9 * u(2).powi(5), v(x, y, z)))
        })
        .collect();
    if !blocks.is_empty() {
        primitives.push(herd(
            rocks(&rng, 60, 6, 0.10, 2)?,
            blocks,
            earth(
                &[
                    [0.14, 0.085, 0.045],
                    [0.27, 0.17, 0.095],
                    [0.36, 0.25, 0.155],
                ],
                2.0,
                0.2,
                0.04,
                1405,
            )?,
        ));
    }
    // Two houses of the village for the size.
    for (k, (x, z, turn)) in [(74.0, 128.0, 0.5), (-82.0, 158.0, -0.3), (118.0, 96.0, 1.4)]
        .into_iter()
        .enumerate()
    {
        let mut h = House::new((11.0, 8.0), 2, 0.5);
        let (s, c): (f64, f64) = f64::sin_cos(turn);
        let y = before(x, z);
        h.map(|p| v(c * p.x + s * p.z + x, p.y + y, c * p.z - s * p.x + z));
        let tile = [[0.13, 0.14, 0.155], [0.10, 0.10, 0.105], [0.2, 0.09, 0.06]][k];
        primitives.extend(h.built([0.56, 0.53, 0.46], tile, 1410 + 20 * k as u32)?);
    }
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 4000.0, 5e-5)?],
        ..Parts::default()
    })
}

/// Depth (m) of mud at the distance `s` behind its front, at rest under its own weight: where the pull of
/// the slope and of its own surface equals the strength, `ρ g h (sin θ + cos θ dh/ds) = τ`. Far behind it is
/// the depth that the slope alone just holds, times `more` for the flow.
pub(super) fn snout(s: f64, plug: f64, slope: f64, more: f64) -> f64 {
    if s <= 0.0 {
        return 0.0;
    }
    // Solved for h: s tan θ = −h − H ln(1 − h/H), H the depth of rest.
    let (mut lo, mut hi) = (0.0, plug * (1.0 - 1e-12));
    for _ in 0..60 {
        let h = 0.5 * (lo + hi);
        if -h - plug * (1.0 - h / plug).ln() < s * slope.tan() {
            lo = h;
        } else {
            hi = h;
        }
    }
    more * lo
}

pub(super) fn debris_flow(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xDEB);
    let slope = cx.get("slope").to_radians();
    let flow = BinghamFlow::new(
        Density::new(cx.get("density")),
        Acceleration::new(g),
        slope,
        Pressure::new(cx.get("strength")),
        Quantity::new(cx.get("viscosity")),
    )
    .map_err(text)?;
    let plug = flow.yield_depth().value();
    let depth = cx.get("depth");
    let more = (depth / plug).max(1.0);
    let speed = if depth > plug {
        flow.flux_per_width(Length::new(depth))
            .map_err(text)?
            .value()
            / depth
    } else {
        0.0
    };
    // The channel comes down along −x to +x. The front enters above and leaves below.
    let front = -16.0 + speed * cx.time;
    let line = |x: f64| 2.3 * (0.13 * x).sin() + 0.8 * noise(seed, v(0.12 * x, 0.0, 0.0), 2);
    let fall = |x: f64| -x * slope.tan();
    let half = 0.5 * cx.get("wide");
    let bed = |x: f64, z: f64| {
        let d = (z - line(x)).abs();
        let p = v(x, 0.0, z);
        let e = half * (1.0 + 0.18 * noise(seed + 1, p * 0.33, 3));
        // Steep banks and woods above them.
        let bank = 3.0 * step(0.75 * e, 1.55 * e, d) + 0.42 * (d - 1.5 * e).clamp(0.0, 60.0);
        fall(x) - 0.35 * (1.0 - (d / e).min(1.0).powi(2))
            + bank * (1.0 + 0.25 * noise(seed + 2, p * 0.12, 3))
            + 0.20 * noise(seed + 3, p * 0.7, 4) * step(0.4 * e, 1.2 * e, d)
            + 0.06 * noise(seed + 4, p * 2.0, 3)
    };
    let mud = |x: f64, z: f64| {
        let d = (z - line(x)) / half;
        // The front runs ahead in the middle.
        let s = front - 1.1 * d * d - 0.8 * noise(seed + 5, v(0.0, 0.0, 0.9 * z), 3) - x;
        let h = snout(s, plug, slope, more);
        if h <= 0.0 {
            return None;
        }
        let q = v(x - 0.9 * speed * cx.time, 0.0, z);
        let waves = 0.10 * noise(seed + 6, v(0.8 * q.x + 0.5 * d * d, 0.0, 0.45 * z), 4)
            + 0.028 * noise(seed + 7, q * 4.0, 4);
        // The surface is higher in the middle, where the flow is fastest.
        let bow = 0.30 * h * (1.0 - d * d);
        Some(fall(x) - 0.35 + h + bow + waves * (h / depth).min(1.0))
    };
    let land = vista(DEBRIS, (1.2, 900.0), (900, 560), bed);
    let mut primitives = painted(
        &land,
        |m, _| {
            let d = (m.z - line(m.x)).abs();
            usize::from(d > 1.75 * half + 0.9 * noise(seed + 8, m * 0.6, 3))
        },
        vec![
            stuff::soil(0.55, 1421)?,
            earth(
                &[
                    [0.045, 0.033, 0.02],
                    [0.10, 0.075, 0.042],
                    [0.075, 0.085, 0.035],
                    [0.17, 0.12, 0.065],
                ],
                1.1,
                0.05,
                0.012,
                1422,
            )?,
        ],
    )?;
    let sheet = Surf::heights((46.0, 1.55 * half + 3.2), (1500, 330), |x, z| {
        mud(x, z).unwrap_or(-1e3)
    });
    let mut body = Surf {
        v: sheet.v,
        t: sheet.t,
    };
    body.t.retain(|t| {
        t.iter().all(|&i| {
            let p = body.v[i as usize];
            p.y > -500.0 && p.y > bed(p.x, p.z) - 0.25
        })
    });
    if !body.t.is_empty() {
        primitives.push(body.round(wet_mud(1423)?)?);
    }
    // Stones ride on top and gather at the front; large ones float on mud that is nearly as heavy.
    let stones: Vec<HerdCopy> = (0..5200u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let near = i % 5 < 3;
            let back = if near {
                0.1 + 4.5 * u(0) * u(1)
            } else {
                34.0 * u(0)
            };
            let z0 = 2.0 * half * (u(2) - 0.5) * 1.05;
            let x = front - back - 1.1 * (z0 / half).powi(2);
            let z = z0 + line(x);
            let y = mud(x, z)?;
            if y < bed(x, z) {
                return None;
            }
            let big = if near {
                0.06 + 0.62 * u(3).powi(5)
            } else {
                0.03 + 0.34 * u(3).powi(8)
            };
            Some(tumbled(
                &rng,
                i,
                2,
                10,
                big,
                v(x, y + big * (0.35 - 0.7 * u(4)), z),
            ))
        })
        .collect();
    let loose: Vec<HerdCopy> = (0..5000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 3, k);
            let x = -40.0 + 75.0 * u(0);
            let z = line(x) + 3.4 * half * (u(1) - 0.5);
            let big = 0.02 + 0.30 * u(2).powi(7);
            tumbled(&rng, i, 4, 10, big, v(x, bed(x, z) + 0.2 * big, z))
        })
        .collect();
    let shapes = rocks(&rng, 70, 10, 0.05, 3)?;
    if !stones.is_empty() {
        primitives.push(herd(shapes.clone(), stones, muddy_stone(1424)?));
    }
    primitives.push(herd(shapes, loose, stuff::stone("rock_limestone", 1425)?));
    // Broken stems in the front.
    let mut logs = Surf::default();
    for i in 0..16u32 {
        let u = |k| rng.uniform_f64(i, 5, k);
        let x = front - 0.6 - 9.0 * u(0) * u(5);
        let z = line(x) + 1.5 * half * (u(1) - 0.5);
        let Some(y) = mud(x, z) else { continue };
        let a = PI * u(2);
        let dir = v(a.cos(), 0.35 * (u(3) - 0.35), a.sin()).normalized();
        let long = 1.0 + 2.8 * u(4);
        let r = 0.05 + 0.10 * u(6);
        let path: Vec<V> = (0..=6)
            .map(|k| {
                let t = f64::from(k) / 6.0 - 0.5;
                v(x, y + 0.6 * r, z)
                    + dir * (long * t)
                    + v(0.0, 0.03 * noise(77, v(2.0 * t, f64::from(i), 0.0), 2), 0.0)
            })
            .collect();
        logs.add(Surf::tube(&path, 14, |k| r * (1.0 - 0.05 * k as f64)));
    }
    if !logs.t.is_empty() {
        primitives.push(logs.round(stuff::bark(1426)?)?);
    }
    let woods: Vec<(V, f64)> = (0..900u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 6, k);
            let x = -150.0 + 200.0 * u(0);
            let side = if u(1) < 0.8 { -1.0 } else { 1.0 };
            let z = line(x) + side * (2.0 * half + 1.0 + 70.0 * u(2).powf(1.3));
            let p = v(x, bed(x, z) - 0.2, z);
            let from = (x - DEBRIS.0[0]).hypot(z - DEBRIS.0[2]);
            (from > 24.0 && (side < 0.0 || x < 0.0)).then(|| (p, 8.0 + 11.0 * u(3)))
        })
        .collect();
    primitives.extend(conifers(&rng, 340, &woods, |_| v(0.0, 0.0, 0.0))?);
    Ok(primitives.into())
}

/// Liquid mud: brown and shiny.
fn wet_mud(seed: u32) -> Result<echo_light::integrator::Material, String> {
    let c = |k: f64| crate::rgb::reflectance([0.115 * k, 0.080 * k, 0.050 * k]);
    stuff::Kit {
        tones: vec![c(0.6), c(1.0), c(1.35)],
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![stuff::fractal([0.7, 0.5, 0.3], 7, 0.4, seed)],
        ),
        index: 1.36,
        alpha: stuff::grain(
            0.16,
            (0.05, 0.5),
            vec![stuff::fractal([0.4; 3], 5, 0.14, seed + 1)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.16; 3], 6, 0.010, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Stone under a film of mud.
fn muddy_stone(seed: u32) -> Result<echo_light::integrator::Material, String> {
    let c = |c: [f64; 3]| crate::rgb::reflectance(c);
    stuff::Kit {
        tones: vec![
            c([0.12, 0.083, 0.052]),
            c([0.19, 0.145, 0.10]),
            c([0.27, 0.245, 0.21]),
        ],
        tone: stuff::grain(
            0.3,
            (0.0, 1.0),
            vec![stuff::fractal([0.35; 3], 6, 0.5, seed)],
        ),
        index: 1.4,
        alpha: stuff::grain(
            0.28,
            (0.1, 0.7),
            vec![stuff::fractal([0.2; 3], 4, 0.2, seed + 1)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.1; 3], 6, 0.006, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Middle, spin and contacts of a rock at `time` that comes loose at `start` (way along the slope) and
/// `drop` above it. Slope at `angle` until the way `end`, level ground after that.
pub(crate) struct Path {
    pub(crate) at: [f64; 2],
    pub(crate) turned: f64,
    /// `(time, way)` of the contacts.
    pub(crate) hits: Vec<(f64, f64)>,
    /// Change of the speed across the ground at each of them, m/s.
    pub(crate) blows: Vec<f64>,
}

pub(super) fn tumble(
    law: &Rockfall,
    (angle, end): (f64, f64),
    drop: f64,
    time: f64,
    unevenness: impl Fn(u32) -> f64,
) -> Result<Path, String> {
    let g = law.gravity.value();
    let r = law.radius.value();
    let zero = RockState {
        normal_velocity: Velocity::new(0.0),
        slope_velocity: Velocity::new(0.0),
        spin: Frequency::new(0.0),
    };
    let (mut state, mut gap, mut way) = (zero, drop, 0.0);
    let (mut clock, mut turned) = (0.0, 0.0);
    let mut hits = Vec::new();
    let mut blows = Vec::new();
    let mut tilt = angle;
    for k in 0..400 {
        let t = law
            .impact_time(&state, Length::new(gap), tilt)
            .map_err(text)?
            .value();
        let last = clock + t >= time;
        let dt = if last { time - clock } else { t };
        let (n, s) = law
            .position_at(&state, Length::new(gap), tilt, Quantity::new(dt))
            .map_err(text)?;
        turned += state.spin.value() * dt;
        if last {
            way += s.value();
            gap = n.value();
            break;
        }
        state = law.velocity_at(&state, tilt, Quantity::new(t));
        way += s.value();
        clock += t;
        gap = 0.0;
        hits.push((clock, way));
        // The face that it meets is not quite that of the slope.
        let (e, c) = unevenness(k).sin_cos();
        let (vn, vs) = (state.normal_velocity.value(), state.slope_velocity.value());
        state.normal_velocity = Velocity::new((vn * c - vs * e).min(0.0));
        state.slope_velocity = Velocity::new(vs * c + vn * e);
        let into = state.normal_velocity.value();
        state = law.impact(&state).map_err(text)?;
        let (vn, vs) = (state.normal_velocity.value(), state.slope_velocity.value());
        blows.push(vn - into);
        state.normal_velocity = Velocity::new((vn * c + vs * e).max(0.0));
        state.slope_velocity = Velocity::new(vs * c - vn * e);
        if way > end && tilt > 0.0 {
            // Onto the level: the same velocity in the new frame.
            let (vn, vs) = (state.normal_velocity.value(), state.slope_velocity.value());
            state.slope_velocity = Velocity::new(vs * angle.cos() + vn * angle.sin());
            state.normal_velocity =
                Velocity::new((vn * angle.cos() - vs * angle.sin()).abs() * law.restitution);
            tilt = 0.0;
        }
        if state.normal_velocity.value() < 0.25 && tilt == 0.0 {
            // Rolls on until the ground has stopped it.
            let hold = 0.35 * g;
            let u = state.slope_velocity.value().max(0.0);
            let t = (time - clock).min(u / hold);
            let s = u * t - 0.5 * hold * t * t;
            way += s;
            turned += s / r;
            break;
        }
    }
    let at = if way <= end {
        let (s, c) = angle.sin_cos();
        [way * c + (gap + r) * s, -way * s + (gap + r) * c]
    } else {
        let (s, c) = angle.sin_cos();
        [end * c + way - end, -end * s + gap + r]
    };
    Ok(Path {
        at,
        turned,
        hits,
        blows,
    })
}

/// Height of the slope under the cliff, m.
pub(crate) const FALLS: f64 = 30.0;

/// Rock of the rockfall: radius, time since it came loose, place along the cliff, way.
pub(crate) struct Loose {
    pub(crate) r: f64,
    pub(crate) since: f64,
    pub(crate) z: f64,
    pub(crate) path: Path,
}

/// The rock number `i` at `time`; none before it comes loose.
pub(crate) fn loose(cx: &Cx, i: u32, time: f64) -> Result<Option<Loose>, String> {
    let g = gravity(cx)?;
    let rng = Rng::new(cx.count("seed") as u64, 0x20CF);
    let angle = cx.get("slope").to_radians();
    let end = FALLS / angle.sin();
    let u = |k| rng.uniform_f64(i, 3, k);
    let r = 0.5 * cx.get("size") * (0.35 + 0.65 * u(0));
    let law = Rockfall::new(
        Acceleration::new(g),
        Length::new(r),
        cx.get("bounce"),
        cx.get("grip"),
    )
    .map_err(text)?;
    let since = time - 1.6 * u(1);
    if since <= 0.0 {
        return Ok(None);
    }
    let z = 17.0 * (u(2) - 0.5);
    let path = tumble(&law, (angle, end), 6.0 + 14.0 * u(3), since, |k| {
        0.30 * (rng.uniform_f64(i, 10 + k, 0) - 0.5)
    })?;
    Ok(Some(Loose { r, since, z, path }))
}

pub(super) fn rockfall(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x20CF);
    let angle = cx.get("slope").to_radians();
    let high = FALLS;
    let end = high / angle.sin();
    // The foot of the slope is at x = 0; the cliff stands on top of it.
    let top = -end * angle.cos();
    let ground = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let turn = 5.0 * noise(seed, v(0.0, 0.0, z / 34.0), 3);
        let q = x + turn;
        let base = if q < top {
            high + 42.0 * step(3.0, 5.6, top - q) + 0.35 * (top - q - 5.0).clamp(0.0, 140.0)
        } else if q < 0.0 {
            -q * angle.tan()
        } else {
            0.0
        };
        let soft = 1.3 * (-(q / 4.0).powi(2)).exp();
        let rough = noise(seed + 1, p * 0.22, 5);
        let cliff = step(0.5, 4.0, top - q);
        base + soft
            + rough * (0.10 + 0.55 * step(4.0, -4.0, q) + 1.4 * cliff)
            + 0.9 * step(6.0, 30.0, q) * noise(seed + 2, p * 0.05, 3)
    };
    let land = vista(FALL, (3.0, 2500.0), (900, 600), ground);
    // The face of the cliff as a sheet of its own, with ledges along the beds and steps at the joints.
    let mut face = Surf::grid(1000, 330, false, |a, h| {
        let z = 60.0 * (2.0 * a - 1.0) - 60.0 * (2.0 * a - 1.0).powi(2).max(0.25) + 15.0;
        let y = high - 2.0 + 44.6 * h;
        let bed = y / 2.4 + 0.7 * noise(seed + 3, v(0.0, 0.08 * y, 0.05 * z), 3);
        let k = bed.floor();
        let edge = step(0.86, 1.0, bed - k);
        let slab = |k: f64| {
            let wide = 0.24 * z + 5.1 * k + 0.35 * noise(seed + 4, v(0.5 * z, k, 0.0), 2);
            noise(seed + 5, v(wide.floor() + 0.5, 3.7 * k, 0.0), 1)
        };
        let out = slab(k) * (1.0 - edge) + slab(k + 1.0) * edge;
        let turn = 5.0 * noise(seed, v(0.0, 0.0, z / 34.0), 3);
        let rough = 0.9 * noise(seed + 7, v(0.0, 0.33 * y, 0.33 * z), 6);
        let ends = step(0.0, 0.05, h) * step(1.0, 0.95, h);
        v(
            top - turn - 0.2 - 5.3 * h.powf(1.3) + ends * (0.75 * out + rough),
            y,
            z,
        )
    });
    let mut primitives = painted(
        &land,
        |m, n| {
            let turn = 5.0 * noise(seed, v(0.0, 0.0, m.z / 34.0), 3);
            let q = m.x + turn;
            if n.y < 0.62 || (m.y > high - 1.0 && n.y < 0.8 && q < top + 4.0) {
                0
            } else if q > 7.0 + 5.0 * noise(seed + 6, m * 0.11, 3) || m.y > high + 36.0 {
                2
            } else {
                1
            }
        },
        vec![
            rock_face(1431)?,
            stuff::gravel_bed(0.35, 1432)?,
            stuff::turf(1433)?,
        ],
    )?;
    let out = {
        let [a, b, c] = face.t[face.t.len() / 2].map(|i| face.v[i as usize]);
        (b - a).cross(c - a).x > 0.0
    };
    if !out {
        face.t.iter_mut().for_each(|t| t.swap(1, 2));
    }
    primitives.push(face.round(rock_face(1435)?)?);
    let shapes = rocks(&rng, 80, 10, 0.05, 3)?;
    // Scree: large blocks roll farther, so that they lie at the foot (fall sorting).
    let mut copies: Vec<HerdCopy> = (0..30_000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let big = 0.10 + 1.0 * u(0).powi(9);
            let down = (u(1).powf(0.55) + 0.35 * (big - 0.1)).min(1.10);
            let z = 150.0 * (u(2) - 0.5);
            let x = top * (1.0 - down) - 5.0 * noise(seed, v(0.0, 0.0, z / 34.0), 3)
                + 7.0 * u(3) * u(4) * down;
            tumbled(&rng, i, 2, 10, big, v(x, ground(x, z) + 0.15 * big, z))
        })
        .collect();
    let mut puffs: Vec<(V, f64)> = Vec::new();
    for i in 0..cx.count("count") as u32 {
        let u = |k| rng.uniform_f64(i, 3, k);
        let Some(Loose { r, since, z, path }) = loose(cx, i, cx.time)? else {
            continue;
        };
        let shift = 5.0 * noise(seed, v(0.0, 0.0, z / 34.0), 3);
        let at = |p: [f64; 2]| {
            let x = top + p[0] - shift;
            v(
                x,
                (high + p[1]).max(ground(x, z) + 0.6 * r),
                z + 0.10 * p[0] * (u(4) - 0.5),
            )
        };
        let axis = v(0.3 * (u(5) - 0.5), 0.3 * (u(6) - 0.5), 1.0);
        let (s, c) = path.turned.sin_cos();
        // Turn about z, clockwise seen from +z: down to +x.
        let spin = Mat3::from_rows([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]);
        copies.push(HerdCopy {
            mesh: (u(7) * 10.0) as u32,
            rotation: spin * upright(axis, 6.0 * u(8)),
            scale: r,
            position: at(path.at),
        });
        for (t, way) in path.hits {
            let age = since - t;
            if age < 3.0 && way <= end + 25.0 {
                let p = if way < end {
                    [way * angle.cos(), -way * angle.sin()]
                } else {
                    [end * angle.cos() + way - end, -end * angle.sin()]
                };
                puffs.push((at(p), age + 0.1));
            }
        }
        // Splinters that the blows knock off fly on beside it.
        for k in 0..14u32 {
            let w = |j| rng.uniform_f64(100 * i + k, 4, j);
            let p = [
                path.at[0] - 5.0 * w(0),
                path.at[1] + 3.5 * w(0) * angle.tan() + 1.6 * w(1),
            ];
            copies.push(tumbled(
                &rng,
                100 * i + k,
                5,
                10,
                0.03 + 0.12 * w(2) * w(2),
                at(p) + v(0.0, 0.0, 3.0 * (w(3) - 0.5)),
            ));
        }
    }
    primitives.push(herd(shapes, copies, stuff::stone("rock_limestone", 1434)?));
    let places: Vec<(V, f64)> = (0..700u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 6, k);
            let (x, z) = if i % 3 == 0 {
                (top - 7.0 - 60.0 * u(0), 260.0 * (u(1) - 0.5))
            } else {
                (12.0 + 60.0 * u(0), -30.0 - 170.0 * u(1))
            };
            (v(x, ground(x, z) - 0.2, z), 6.0 + 9.0 * u(2))
        })
        .collect();
    primitives.extend(conifers(&rng, 350, &places, |_| v(0.0, 0.0, 0.0))?);
    let mut volumes = vec![haze(v(0.0, 0.0, 0.0), 2200.0, 6e-5)?];
    if !puffs.is_empty() {
        let (lo, hi) =
            puffs
                .iter()
                .fold((v(1e9, 1e9, 1e9), v(-1e9, -1e9, -1e9)), |(a, b), (p, _)| {
                    (
                        v(a.x.min(p.x), a.y.min(p.y), a.z.min(p.z)),
                        v(b.x.max(p.x), b.y.max(p.y), b.z.max(p.z)),
                    )
                });
        let e = v(5.0, 3.0, 5.0);
        // A blow raises a cloud that spreads as the root of its age and thins out.
        let field = |p: V| {
            puffs
                .iter()
                .map(|&(c, age)| {
                    let w = 0.55 + 1.25 * age.sqrt();
                    let d = p - c - v(0.8 * age, 0.5 * w, 0.0);
                    let q = d.dot(d) / (w * w);
                    if q > 6.0 {
                        return 0.0;
                    }
                    let lump = (0.55 + 1.5 * noise(seed + 9, p * (1.3 / w), 4)).max(0.0);
                    (-1.6 * q).exp() * lump / (1.0 + 2.2 * age).powf(1.4)
                })
                .sum::<f64>()
        };
        let kept = |l: Length| 0.86 + 0.12 * ((l.value() * 1e9 - 400.0) / 300.0).clamp(0.0, 1.0);
        volumes.push(stretched(
            (lo - e, hi + e + v(0.0, 3.0, 0.0)),
            [130, 100, 100],
            field,
            crate::rgb::sampled(|l| 1.4 * (1.0 - kept(l))),
            crate::rgb::sampled(|l| 1.4 * kept(l)),
            phases::hg(0.6)?,
        )?);
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

/// Cliff of limestone from some tens of metres: beds, joints, stains.
pub(super) fn rock_face(seed: u32) -> Result<echo_light::integrator::Material, String> {
    use echo_light::integrator::extended::grain::{Grain, Pattern};
    let c = crate::library::surface("rock_limestone")?;
    let times = |k: f64| crate::rgb::sampled(|l| (c.eval(l) * k).min(1.0));
    stuff::Kit {
        tones: vec![times(0.35), times(0.65), times(0.95)],
        tone: stuff::grain(
            0.55,
            (0.0, 1.0),
            vec![
                stuff::fractal([9.0; 3], 8, 0.35, seed),
                stuff::fractal([1.4, 9.0, 1.4], 4, 0.12, seed + 1),
                stuff::term(Pattern::Cracks { width: 0.04 }, 2.2, -0.35, seed + 2),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.8),
        relief: Some(stuff::grain(
            0.0,
            (-10.0, 10.0),
            vec![
                stuff::fractal([2.0, 0.9, 2.0], 7, 0.16, seed + 3),
                stuff::term(Pattern::Cracks { width: 0.04 }, 2.2, -0.12, seed + 2),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Loose sand under water, shaken: load over strength at the depth `z` (Seed & Idriss 1971), with the water
/// table at `table`. Above one the grains lose hold of each other. Loose sand bears 0.11 (as in the lab of
/// `echo-geo`).
pub(super) fn shaken(z: f64, shaking: f64, table: f64) -> f64 {
    let total = 19.0e3 * z;
    let borne = total - 9.81e3 * (z - table).max(0.0);
    0.65 * shaking * total / borne * (1.0 - 0.007_65 * z) / 0.11
}

/// Depths (m) between which the ground turns to liquid.
pub(super) fn liquid_layer(shaking: f64, table: f64) -> Option<(f64, f64)> {
    let zs = || (0..=300).map(|i| table + 0.05 * f64::from(i) + 0.05);
    let bad: Vec<f64> = zs().filter(|&z| shaken(z, shaking, table) > 1.0).collect();
    Some((*bad.first()?, *bad.last()?))
}

pub(super) fn liquefaction(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x119F);
    let (shaking, table) = (cx.get("shaking"), cx.get("table"));
    let layer = liquid_layer(shaking, table);
    let thick = layer.map_or(0.0, |(a, b)| b - a);
    // The pressure builds up in the first ten seconds; after that the ground settles as water is squeezed out.
    let done = if layer.is_some() {
        step(2.0, 30.0, cx.time)
    } else {
        0.0
    };
    // Liquid soil bears a body as water does: a shaft of concrete with air in it rises until it displaces its
    // own weight, less what the dry crust holds (a third; unverified).
    let (soil, long) = (1.9e3, 3.0);
    let shaft = 0.36 * 2.4e3;
    let rise = (2.0 / 3.0) * f64::min(long * (1.0 - shaft / soil), thick) * done;
    // Loose sand gives up about 3 % of its height (Ishihara & Yoshimine 1992, unverified).
    let settled = 0.03 * thick * done;
    // The house sinks on the side where its load is larger.
    let lean = (cx.get("uneven") * 0.01 * thick * done).min(0.35);
    let street = 3.1;
    let boils: Vec<(V, f64)> = (0..26u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let (x, z) = if i < 3 {
                ([-3.4, 1.5, -6.2][i as usize], [6.5, 7.9, 3.4][i as usize])
            } else {
                (26.0 * (u(0) - 0.5), 15.0 * u(1) - 4.0)
            };
            let r = (0.35 + 1.35 * u(2) * u(2)) * done.sqrt();
            let under_house = x > -1.2 && x < 9.6 && z < 2.4 && z > -6.5;
            (r > 0.05 && !under_house).then(|| (v(x, 0.0, z), r))
        })
        .collect();
    // Height of the sand on the ground: cones with a crater, as steep as wet sand lies where it runs out.
    let sand = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let warp = 0.35 * noise(seed + 1, p * 1.1, 4);
        let mut h: f64 = -0.05;
        for (c, r) in &boils {
            let d = (x - c.x).hypot(z - c.z);
            let q = d / r * (1.0 + warp);
            if q < 3.2 {
                let cone = 0.15 * r * (-(1.15 * q).powi(2)).exp()
                    + 0.022 * (1.0 - (q / 2.6).powi(4)).max(-1.0);
                let hole = 0.13 * r * (-(d / (0.11 * r + 0.02)).powi(2)).exp();
                h = h.max(cone - hole);
            }
        }
        h - 0.012 + 0.006 * noise(seed + 2, p * 5.0, 3)
    };
    let bump = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        // The street has cracked into plates that have sunk by different amounts.
        settled * (0.45 * noise(seed + 3, p * 0.16, 3) - 0.25)
            + 0.16 * done * (-((x + 3.0).hypot(z - street) / 1.5).powi(2)).exp()
    };
    let land = vista(QUAKE, (0.8, 900.0), (900, 560), |x, z| {
        bump(x, z) + 6.0 * step(60.0, 600.0, x.hypot(z))
    });
    let mut primitives = painted(
        &land,
        |m, _| usize::from((m.z - street - 1.8).abs() > 4.4 || m.x.abs() > 120.0),
        vec![cracked_asphalt(1441)?, stuff::soil(0.5, 1442)?],
    )?;
    let mut spread = vista(QUAKE, (0.8, 60.0), (1300, 760), |x, z| {
        bump(x, z) + sand(x, z)
    });
    let level = |p: V| p.y - bump(p.x, p.z);
    spread
        .t
        .retain(|t| t.iter().any(|&i| level(spread.v[i as usize]) > 0.0));
    if !spread.t.is_empty() {
        // Grey sand from below, dark where water still stands on it.
        primitives.extend(painted(
            &spread,
            |m, _| usize::from(level(m) < 0.010 + 0.012 * noise(seed + 4, m * 0.9, 3)),
            vec![
                earth(
                    &[
                        [0.17, 0.16, 0.14],
                        [0.25, 0.235, 0.205],
                        [0.31, 0.295, 0.26],
                    ],
                    0.9,
                    0.002,
                    2.0e-4,
                    1443,
                )?,
                stuff::glaze([0.115, 0.105, 0.09], 0.06, 1444)?,
            ],
        )?);
    }
    // Kerb.
    let mut kerb = Surf::default();
    for i in -45..45 {
        let x = 1.0 * f64::from(i);
        let z = street - 2.72;
        let mut b = Surf::block(
            v(x + 0.004, -0.15, z - 0.09),
            v(x + 0.996, 0.13, z + 0.09),
            0.015,
        );
        let y = bump(x + 0.5, z);
        let tilt = settled * 0.35 * noise(seed + 5, v(0.45 * x, 0.0, 0.0), 2);
        b.map(|p| p + v(0.0, y + tilt * (p.x - x - 0.5), 0.0));
        kerb.add(b);
    }
    primitives.push(kerb.with(stuff::concrete(1445)?)?);
    // The shaft of the sewer with its iron lid.
    let (mx, mz) = (-3.0, street);
    let r = 0.55;
    let base = bump(mx, mz);
    let mut tube = Surf::lathe(
        &[
            (0.0, -1.0),
            (r, -1.0),
            (r, rise - 0.03),
            (r - 0.02, rise),
            (0.33, rise),
            (0.33, rise - 0.03),
            (0.0, rise - 0.03),
        ],
        72,
    );
    // Rings of concrete with joints between them.
    tube.map(|p| p + v(mx, base, mz));
    let mut rings = Surf::default();
    let mut y = rise - 0.45;
    while y > -0.4 {
        let mut ring = Surf::lathe(
            &[
                (r - 0.01, y - 0.012),
                (r + 0.008, y - 0.006),
                (r + 0.008, y + 0.006),
                (r - 0.01, y + 0.012),
            ],
            72,
        );
        ring.map(|p| p + v(mx, base, mz));
        rings.add(ring);
        y -= 0.45;
    }
    primitives.push(tube.round(stuff::concrete(1446)?)?);
    primitives.push(rings.round(stuff::soil(0.8, 1447)?)?);
    let lid = Surf::grid(180, 60, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = 0.32 * (1.0 - b);
        let (x, z) = (q * c, -q * s);
        // Studs against slipping.
        let stud = ((x / 0.022).sin() * (z / 0.022).sin()).powi(2);
        let y = if q > 0.30 {
            0.0
        } else {
            0.005 * step(0.25, 0.45, stud)
        };
        v(mx + x, base + rise - 0.012 + y, mz + z)
    });
    primitives.push(lid.round(crate::surfaces::metal("Fe", 0.35)?)?);
    // House, leaning towards the street and to its side.
    let mut house = House::new((9.0, 7.4), 2, 0.45);
    let (sx, cx_) = lean.sin_cos();
    let (sz, cz) = (0.35 * lean).sin_cos();
    let sink = settled + 0.45 * lean * 3.7;
    house.map(|p| {
        let p = v(p.x, cx_ * p.y - sx * p.z, cx_ * p.z + sx * p.y);
        let p = v(cz * p.x + sz * p.y, cz * p.y - sz * p.x, p.z);
        p + v(4.2, 0.35 - sink, -2.6)
    });
    primitives.extend(house.built([0.60, 0.565, 0.485], [0.105, 0.115, 0.135], 1450)?);
    let mut other = House::new((10.0, 7.0), 2, 0.5);
    other.map(|p| {
        let q = v(p.x - 0.35 * lean * p.y, p.y + 0.35 * lean * p.x, p.z);
        q + v(-9.5, 0.2 - settled, -5.0)
    });
    primitives.extend(other.built([0.42, 0.40, 0.36], [0.16, 0.075, 0.05], 1470)?);
    for (i, (x, z)) in [(17.5, -4.0), (-23.0, -6.0), (29.0, -5.0)]
        .into_iter()
        .enumerate()
    {
        let mut h = House::new((9.0 + i as f64, 7.0), 2, 0.5);
        let a = 0.25 * lean * (i as f64 - 1.0);
        h.map(|p| v(p.x - a * p.y, p.y + a * p.x, p.z) + v(x, 0.1, z));
        primitives.extend(h.built([0.55, 0.54, 0.50], [0.09, 0.09, 0.1], 1500 + 20 * i as u32)?);
    }
    // Poles that lean, with wires.
    let mut poles = Surf::default();
    let mut wires = Surf::default();
    let mut heads: Vec<V> = Vec::new();
    for (i, x) in [-27.0, -1.4, 24.0].into_iter().enumerate() {
        let a = 1.1 * lean * [0.5, -0.9, 0.6][i];
        let foot = v(x, -0.3 - settled, street - 3.2);
        let tip = foot + v(a.sin(), a.cos(), 0.4 * a.abs()) * 9.0;
        poles.add(Surf::tube(&[foot, (foot + tip) * 0.5, tip], 20, |k| {
            0.16 - 0.03 * k as f64
        }));
        let arm = foot + (tip - foot) * 0.94;
        poles.add(Surf::tube(
            &[arm - v(0.0, 0.0, 0.8), arm + v(0.0, 0.0, 0.8)],
            8,
            |_| 0.045,
        ));
        heads.push(arm);
    }
    for w in heads.windows(2) {
        for z in [-0.7, 0.0, 0.7] {
            let path: Vec<V> = (0..=24)
                .map(|k| {
                    let t = f64::from(k) / 24.0;
                    w[0] + (w[1] - w[0]) * t + v(0.0, 0.08 - 2.4 * t * (1.0 - t), z)
                })
                .collect();
            wires.add(Surf::tube(&path, 5, |_| 0.009));
        }
    }
    primitives.push(poles.round(stuff::concrete(1530)?)?);
    primitives.push(wires.with(crate::surfaces::matte([0.02, 0.02, 0.02]))?);
    Ok(primitives.into())
}

/// Asphalt broken into plates.
fn cracked_asphalt(seed: u32) -> Result<echo_light::integrator::Material, String> {
    use echo_light::integrator::extended::grain::Pattern;
    let c = |k: f64| crate::rgb::reflectance([k, 0.985 * k, 0.96 * k]);
    let crack = |w: f64| stuff::term(Pattern::Cracks { width: 0.018 }, 1.7, w, seed + 5);
    stuff::Kit {
        tones: vec![c(0.012), c(0.05), c(0.10), c(0.2)],
        tone: stuff::grain(
            0.22,
            (0.0, 1.0),
            vec![
                stuff::term(Pattern::GrainTone, 0.0105, 0.28, seed),
                stuff::fractal([1.4; 3], 7, 0.2, seed + 1),
                crack(-0.6),
            ],
        ),
        index: 1.5,
        alpha: stuff::grain(
            0.5,
            (0.25, 0.9),
            vec![stuff::fractal([0.6; 3], 5, 0.18, seed + 2)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![
                stuff::term(Pattern::Grains, 0.0105, 1.8e-3, seed),
                stuff::fractal([0.9; 3], 3, 5.0e-3, seed + 4),
                crack(-0.012),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}
