//! Footprints on a wet beach: the sand round them has dilated and swallowed its film of water.

use std::f64::consts::PI;

use echo_continuum::granular_flow::dilatancy::dilatancy_rate;
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::Quantity;
use echo_light::geometry::{HerdCopy, Mesh, TriangleMesh};
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::{Material, Primitive};

use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain, term};
use crate::{Cx, Parts, library, rgb};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Camera on the ground plan; the mesh is finest near it.
const EYE: V = Vec3 {
    x: 0.0,
    y: 0.0,
    z: 0.52,
};
/// Film of water (m) that makes the sand shine, and the drop of the water below the tops of the grains
/// over which it turns from dark to pale (half a grain or so; representative, unverified).
const FILM: f64 = 0.25e-3;
const FADE: f64 = 1.1e-3;

/// Water (m, as a depth) that the sand misses `away` metres from the edge of a foot which sank by
/// `sink`, `time` seconds after the step.
///
/// The sand beside the foot is sheared through a height equal to the sinking; the shear dies off over
/// `reach`. Every unit of shear adds `tan ψ` of pores (Reynolds), which the water of the surface fills.
/// Then water seeps up again with the conductivity `k` (m/s) under a gradient of 1.
pub(super) fn missing(sink: f64, psi: f64, reach: f64, k: f64, away: f64, time: f64) -> f64 {
    let rate = dilatancy_rate(Quantity::new(psi)).map_or(0.0, |r| r.value());
    (rate * sink * (-away.max(0.0) / reach).exp() - k * time.max(0.0)).max(0.0)
}

/// Conductivity (m/s) of clean sand with the grain size `d10` (m): Hazen's `0.01 d²` with `d` in mm.
pub(super) fn hazen(d10: f64) -> f64 {
    0.01 * (1e3 * d10).powi(2)
}

/// Pads of a bare foot of 25 cm: place along (towards the toes) and across (towards the other foot), half
/// axes (m) and the share of the depth.
const PADS: [[f64; 5]; 11] = [
    [-0.088, 0.000, 0.036, 0.030, 1.00],
    [-0.045, -0.012, 0.046, 0.022, 0.66],
    [0.005, -0.015, 0.046, 0.025, 0.60],
    [0.050, -0.008, 0.036, 0.038, 0.80],
    [0.060, 0.020, 0.030, 0.026, 0.95],
    [0.112, 0.027, 0.0185, 0.0145, 0.92],
    [0.121, 0.004, 0.0125, 0.0088, 0.72],
    [0.114, -0.0140, 0.0115, 0.0082, 0.66],
    [0.104, -0.0300, 0.0105, 0.0080, 0.60],
    [0.090, -0.0430, 0.0100, 0.0078, 0.55],
    [0.085, 0.000, 0.012, 0.036, 0.45],
];

struct Step {
    at: V,
    /// Direction of the toes, rad from `−z` towards `+x`.
    turn: f64,
    /// 1 for the left foot, −1 for the right.
    side: f64,
    /// Seconds since the foot left.
    age: f64,
    seed: u64,
}

impl Step {
    /// Depth of the print (0 to 1) and the distance (m) outside of its edge.
    fn press(&self, p: V) -> (f64, f64) {
        let q = p - self.at;
        if q.norm() > 0.5 {
            return (0.0, 1.0);
        }
        let (s, c) = self.turn.sin_cos();
        let (along, across) = (q.x * s - q.z * c, (q.x * c + q.z * s) * self.side);
        let rough =
            0.07 * noise(self.seed, p * 55.0, 2) + 0.03 * noise(self.seed + 1, p * 240.0, 2);
        let (mut deep, mut out) = (0.0f64, 1.0f64);
        for [a, b, ra, rb, share] in PADS {
            let e = ((along - a) / ra).hypot((across - b) / rb) + rough;
            let t = ((1.16 - e) / 0.52).clamp(0.0, 1.0);
            deep = 1.0 - (1.0 - deep) * (1.0 - 0.92 * share * t * t * (3.0 - 2.0 * t));
            out = out.min((e - 1.0) * ra.min(rb));
        }
        (deep, out)
    }
}

/// Line that the last wave reached: `z` at the place `x`.
fn reached(id: u64, x: f64) -> f64 {
    let q = v(x, 0.0, 0.0);
    -0.86 - 0.10 * x + 0.16 * noise(id, q * 1.1, 1) + 0.05 * noise(id + 1, q * 4.0, 2)
}

/// Sand that is `dry` from 0 (a film of water on it) to 1 (its water has sunk between the grains).
fn sand(dry: f64, seed: u32) -> Result<Material, String> {
    let (wet, pale) = (
        library::surface("sand_del2_wet")?,
        library::surface("sand_del2_dry")?,
    );
    // Between the grains there is still water, so the pale sand stays darker than dry sand.
    let share = 0.70 * dry;
    let mix = |k: f64| {
        rgb::sampled(|l| ((wet.eval(l) * (1.0 - share) + pale.eval(l) * share) * k).min(1.0))
    };
    let relief = 0.25 + 0.75 * dry;
    Kit {
        tones: vec![mix(0.45), mix(1.0), mix(1.5)],
        tone: grain(
            0.42,
            (0.0, 1.0),
            vec![
                term(Pattern::GrainTone, 0.0006, 0.36, seed),
                fractal([0.25; 3], 7, 0.16, seed + 1),
            ],
        ),
        index: 1.33,
        alpha: grain(
            0.10 + 0.55 * dry.sqrt(),
            (0.03, 0.8),
            vec![fractal([0.12; 3], 5, 0.09 * (1.0 - dry), seed + 2)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                term(Pattern::Grains, 0.0006, 1.6e-4 * relief, seed),
                fractal([0.02; 3], 4, 2.0e-4, seed + 3),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Splits a surface by kinds, shaded smoothly across their borders.
fn parted(s: &Surf, kinds: &[usize], paints: Vec<Material>) -> Result<Vec<Primitive>, String> {
    let mut normals = vec![v(0.0, 0.0, 0.0); s.v.len()];
    for t in &s.t {
        let [a, b, c] = t.map(|i| s.v[i as usize]);
        let n = (b - a).cross(c - a);
        for &i in t {
            normals[i as usize] = normals[i as usize] + n;
        }
    }
    let mut out = Vec::new();
    for (k, m) in paints.into_iter().enumerate() {
        let mut place = vec![u32::MAX; s.v.len()];
        let (mut points, mut dirs, mut tris) = (Vec::new(), Vec::new(), Vec::new());
        for (t, _) in s.t.iter().zip(kinds).filter(|x| *x.1 == k) {
            tris.push(t.map(|i| {
                let i = i as usize;
                if place[i] == u32::MAX {
                    place[i] = points.len() as u32;
                    points.push(s.v[i]);
                    dirs.push(normals[i].normalized());
                }
                place[i]
            }));
        }
        if !tris.is_empty() {
            let mesh = TriangleMesh::new(points, tris)
                .and_then(|m| m.with_normals(dirs))
                .map_err(text)?;
            out.push(Primitive::new(Mesh::new(mesh), m));
        }
    }
    Ok(out)
}

/// Distance to the border of the cell of scattered points around `p` (cells of the size 1): the walls
/// between the bubbles and holes of foam.
fn wall(rng: &Rng, p: V) -> f64 {
    let (i, j) = (p.x.floor(), p.z.floor());
    let (mut a, mut b) = (9.0f64, 9.0f64);
    for di in -1..=1 {
        for dj in -1..=1 {
            let (x, y) = (i + f64::from(di), j + f64::from(dj));
            let u = |k| rng.uniform_f64((x as i64 as u32) ^ 0x5A5A, y as i64 as u32, k);
            let d = (x + u(0) - p.x).hypot(y + u(1) - p.z);
            if d < a {
                b = a;
                a = d;
            } else {
                b = b.min(d);
            }
        }
    }
    b - a
}

/// Half of a cockle of the radius 1, hollow side down.
fn cockle(seed: u64) -> Surf {
    let half = |down: f64, flip: bool| {
        let mut s = Surf::grid(120, 36, false, |a, b| {
            let t = (a - 0.5) * 2.45;
            let r = 0.03 + 0.97 * b;
            let rib = 1.0 + 0.030 * (44.0 * t).cos() * b.sqrt();
            let edge = (t * 0.62).cos().powf(0.45);
            let rings = 0.010 * (26.0 * b + 2.0 * noise(seed, v(b * 3.0, 0.0, 0.0), 1)).sin();
            let y = 0.62
                * (1.0 - (2.0 * (r - 0.30)).abs().powf(2.0) / 1.96)
                    .max(0.0)
                    .sqrt()
                * rib
                * (1.0 - 0.55 * (t / 1.25).powi(4))
                - 0.30;
            v(
                r * edge * t.sin() * 0.95,
                (y + rings).max(-0.05) - down,
                0.5 - r * edge * t.cos(),
            )
        });
        if flip {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        s
    };
    let mut s = half(0.0, true);
    s.add(half(0.05, false));
    s
}

/// Pebble or chip of the radius 1.
fn pebble(seed: u64, flat: f64, wild: f64) -> Surf {
    let mut s = Surf::lathe(
        &(0..=20)
            .map(|k| {
                let (s, c) = (PI * (f64::from(k) / 20.0 - 0.5)).sin_cos();
                (if k % 20 == 0 { 0.0 } else { c }, s)
            })
            .collect::<Vec<_>>(),
        40,
    );
    s.map(|p| {
        let q = p * (1.0 + wild * noise(seed, p * 1.1, 2));
        v(q.x, q.y * flat, q.z * 0.8)
    });
    s
}

fn lime(tones: [[f64; 3]; 3], size: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
        tone: grain(0.5, (0.0, 1.0), vec![fractal([size; 3], 6, 0.6, seed)]),
        index: 1.5,
        alpha: Grain::even(0.22),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.3 * size; 3], 5, 0.012 * size, seed + 1)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) fn footprints(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let id = 5600 + 100 * seed;
    let rng = Rng::new(seed, 0x0456);
    let sink = 1e-3 * cx.get("sink");
    let psi = cx.get("angle").to_radians();
    let k = hazen(1e-3 * cx.get("grain"));
    let reach = 0.036;
    // Walking up from the water; the nearest print is the newest, and the last wave has washed away
    // those that it reached.
    let steps: Vec<Step> = (0..6)
        .map(|i| {
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let u = |k| rng.uniform_f64(i as u32, 1, k) - 0.5;
            let f = f64::from(i) - 1.0;
            Step {
                at: v(
                    -0.05 + 0.17 * f + 0.062 * side + 0.02 * u(0),
                    0.0,
                    0.10 - 0.53 * f + 0.03 * u(1),
                ),
                turn: PI + 0.30 + 0.10 * side + 0.08 * u(2),
                side,
                age: cx.time + 0.55 * (f + 1.0),
                seed: id + 10 * i as u64,
            }
        })
        .filter(|s| s.at.z > reached(id + 60, s.at.x) + 0.13)
        .collect();
    let flow = |p: V| -> f64 {
        // Backwash combs the sand; a few worms and bubbles of air left marks.
        let q = v(p.x * 1.0 + 0.25 * p.z, 0.0, 0.35 * p.z);
        0.0035 * noise(id + 70, p * 1.6, 2)
            + 0.0009 * noise(id + 71, q * 28.0, 2)
            + 0.0004 * noise(id + 72, p * 90.0, 2)
    };
    let marks: Vec<(V, f64)> = (0..46u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 2, k);
            let z = 0.45 - 1.5 * u(0);
            (v(1.7 * (u(1) - 0.5), 0.0, z), 0.0012 + 0.0022 * u(2))
        })
        .collect();
    let form = |p: V| -> (f64, f64) {
        let mut y = flow(p);
        let mut dry = 0.0f64;
        for s in &steps {
            let (deep, out) = s.press(p);
            if out > 0.4 {
                continue;
            }
            let floor = deep * sink * (1.0 + 0.10 * noise(s.seed + 2, p * 60.0, 3));
            // The sand that was pushed aside, and its rise by the looser packing.
            let x = out.max(0.0) / 0.009;
            let lumps = 0.65 + 0.6 * noise(s.seed + 3, p * 45.0, 3);
            let rim = 0.17 * sink * (0.35 + x) * (-x).exp() * lumps * (1.0 - deep);
            y += rim - floor;
            let edge = out
                * (1.0
                    + 0.45 * noise(s.seed + 4, p * 16.0, 2)
                    + 0.35 * noise(s.seed + 5, p * 70.0, 3));
            let gone = missing(sink, psi, reach, k, edge, s.age);
            // The floor is pressed, not sheared: water wells up there first.
            let here = gone * (1.0 - 0.75 * deep);
            dry = dry.max(((here - FILM) / FADE).clamp(0.0, 1.0));
        }
        for (m, r) in &marks {
            let d = (p - *m).norm() / r;
            if d < 4.0 {
                y += r * (0.45 * (-(d - 1.5).powi(2) * 2.0).exp() - 0.9 * (-d * d * 1.6).exp());
            }
        }
        (y, dry)
    };
    let (nu, nw) = (820, 760);
    let mut dryness = Vec::with_capacity((nu + 1) * (nw + 1));
    let mut ground = Surf::grid(nu, nw, false, |a, b| {
        let away = 0.20 * (7.5f64 / 0.20).powf(b);
        v(EYE.x + (a - 0.5) * 3.2 * away.max(0.30), 0.0, EYE.z - away)
    });
    for p in &mut ground.v {
        let (y, dry) = form(*p);
        p.y = y;
        dryness.push(dry);
    }
    // Sheet of the last wave with its lace of foam.
    let film = |p: V| (reached(id + 60, p.x) - p.z) / 0.5;
    const LEVELS: usize = 8;
    let kinds: Vec<usize> = ground
        .t
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let m = t
                .iter()
                .map(|&i| ground.v[i as usize])
                .fold(v(0.0, 0.0, 0.0), |a, b| a + b)
                * (1.0 / 3.0);
            let dry = t.iter().map(|&i| dryness[i as usize]).sum::<f64>() / 3.0;
            let u = rng.uniform_f64((i / 2) as u32, 3, 0);
            if film(m) > 0.0 && dry < 0.05 {
                return LEVELS;
            }
            ((dry * (LEVELS - 1) as f64 + u).floor() as usize).min(LEVELS - 1)
        })
        .collect();
    let mut paints: Vec<Material> = (0..LEVELS)
        .map(|i| sand(i as f64 / (LEVELS - 1) as f64, 5610))
        .collect::<Result<_, _>>()?;
    let deep_wet = library::surface("sand_del2_wet")?;
    paints.push(
        Kit {
            tones: vec![
                rgb::sampled(|l| 0.7 * deep_wet.eval(l)),
                rgb::sampled(|l| 1.1 * deep_wet.eval(l)),
            ],
            tone: grain(0.5, (0.0, 1.0), vec![fractal([0.3; 3], 7, 0.5, 5620)]),
            index: 1.33,
            alpha: Grain::even(0.03),
            relief: Some(grain(
                0.0,
                (-1.0, 1.0),
                vec![fractal([0.09, 0.09, 0.05], 5, 1.3e-3, 5621)],
            )),
            through: 0.0,
            lying: false,
        }
        .made()?,
    );
    let mut parts = parted(&ground, &kinds, paints)?;

    // Foam: a bead along the edge, and behind it a net of threads that tears as the bubbles burst.
    let mut lace = Surf::grid(900, 520, false, |a, b| {
        let x = (a - 0.5) * 4.6;
        v(x, 0.0, reached(id + 60, x) - 2.3 * b.powf(1.6))
    });
    let thick: Vec<f64> = lace
        .v
        .iter()
        .map(|p| {
            let d = reached(id + 60, p.x) - p.z;
            let swirl = v(
                p.x + 0.05 * noise(id + 62, *p * 7.0, 2),
                0.0,
                p.z + 0.05 * noise(id + 63, *p * 7.0, 2),
            );
            let net = |size: f64| wall(&rng, swirl * (1.0 / size));
            let cover = 0.5 + 0.9 * noise(id + 64, *p * 2.4, 3) + 0.35 * (d - 0.8);
            let bead = 0.9 * (-(d / 0.016).powi(2)).exp() * (0.7 + noise(id + 65, *p * 18.0, 3));
            let threads = (0.20 * cover - net(0.085)).max(0.55 * (0.24 * cover - net(0.030))) * 3.2;
            let bubbles = 0.16 * noise(id + 66, *p * 170.0, 2);
            (bead.max(threads) + bubbles - 0.10) * (d / 0.004).clamp(0.0, 1.0)
        })
        .collect();
    for (p, t) in lace.v.iter_mut().zip(&thick) {
        p.y = flow(*p) + 0.0006 + 0.0075 * t.clamp(0.0, 0.8).sqrt() - 0.0012;
    }
    lace.t
        .retain(|t| t.iter().all(|&i| thick[i as usize] > 0.0));
    let c = |x: [f64; 3]| rgb::reflectance(x);
    let froth = Kit {
        tones: vec![
            c([0.42, 0.40, 0.36]),
            c([0.72, 0.71, 0.68]),
            c([0.86, 0.86, 0.84]),
        ],
        tone: grain(
            0.65,
            (0.0, 1.0),
            vec![
                term(Pattern::GrainTone, 0.0026, 0.35, 5630),
                fractal([0.05; 3], 5, 0.4, 5631),
            ],
        ),
        index: 1.33,
        alpha: Grain::even(0.25),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![term(Pattern::Grains, 0.0026, 9.0e-4, 5630)],
        )),
        through: 0.2,
        lying: false,
    }
    .made()?;
    parts.push(lace.round(froth)?);

    // Shells and pebbles that the water dropped, each pressed a little into the sand.
    let lie = |p: V, up: f64| v(p.x, form(p).0 + up, p.z);
    let mut shells = Vec::new();
    for (i, (x, z, r, spin, tilt)) in [
        (0.20, 0.10, 0.017, 0.8, 0.12),
        (-0.42, -0.28, 0.021, 2.9, -0.15),
        (0.46, -0.42, 0.013, 4.4, 0.2),
        (-0.62, -0.62, 0.016, 5.2, 0.1),
        (0.07, -0.70, 0.012, 1.9, -0.1),
    ]
    .into_iter()
    .enumerate()
    {
        shells.push(HerdCopy {
            mesh: i as u32 % 2,
            rotation: upright(v(tilt, 1.0, 0.4 * tilt), spin),
            scale: r,
            position: lie(v(x, 0.0, z), 0.10 * r),
        });
    }
    parts.push(herd(
        vec![
            shared(cockle(id + 80), true)?,
            shared(cockle(id + 81), true)?,
        ],
        shells,
        lime(
            [[0.38, 0.24, 0.15], [0.66, 0.54, 0.41], [0.82, 0.77, 0.69]],
            0.012,
            5640,
        )?,
    ));
    let scatter = |from: u32, n: u32, small: f64, big: f64| -> Vec<HerdCopy> {
        (from..from + n)
            .filter_map(|i| {
                let u = |k| rng.uniform_f64(i, 5, k);
                let away = 0.35 + 2.4 * u(0).powf(1.2);
                let p = v((u(1) - 0.5) * 1.9 * away, 0.0, EYE.z - away);
                // They gather in bands where earlier waves turned.
                let band = noise(id + 90, v(p.x * 0.8, 0.0, p.z * 5.0), 3);
                if band < 0.55 * u(2) - 0.10 || steps.iter().any(|s| s.press(p).1 < 0.01) {
                    return None;
                }
                let r = small + (big - small) * u(3).powi(5);
                Some(HerdCopy {
                    mesh: i % 5,
                    rotation: upright(v(0.3 * (u(4) - 0.5), 1.0, 0.3 * (u(5) - 0.5)), 6.3 * u(6)),
                    scale: r,
                    position: lie(p, 0.12 * r),
                })
            })
            .collect()
    };
    let stones = |flat: f64, wild: f64| {
        (0..5u64)
            .map(|k| shared(pebble(id + 95 + k, flat, wild), true))
            .collect::<Result<Vec<_>, _>>()
    };
    parts.push(herd(
        stones(0.55, 0.3)?,
        scatter(0, 260, 0.0007, 0.0075),
        lime(
            [[0.10, 0.09, 0.08], [0.27, 0.24, 0.20], [0.52, 0.48, 0.42]],
            0.02,
            5650,
        )?,
    ));
    parts.push(herd(
        stones(0.16, 0.7)?,
        scatter(10_000, 650, 0.0008, 0.0065),
        lime(
            [[0.45, 0.36, 0.28], [0.70, 0.63, 0.55], [0.84, 0.81, 0.76]],
            0.008,
            5660,
        )?,
    ));
    Ok(parts.into())
}
