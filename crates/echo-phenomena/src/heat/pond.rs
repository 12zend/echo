//! Lake under clear black ice, with stacks of frozen bubbles and fish in the denser water below.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Density, Length, Pressure, Quantity, Temperature, Time};
use echo_hydro::cryosphere::sea_ice::SnowCoveredIce;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::{Material, Primitive};
use echo_optmat::ocean::water_body::WaterBody;
use echo_thermo::water::{ice, liquid, phase};

use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain, term};
use crate::surfaces::with_medium;
use crate::{Cx, Parts, rgb};

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

const ATMOSPHERE: f64 = 101_325.0;

/// Where the photographer stands; the meshes are finest there.
const EYE: V = V {
    x: 0.0,
    y: 1.5,
    z: 3.2,
};

/// Thickness (m) of bare lake ice after `days` at `air` °C (Stefan, no snow, no heat from the water).
pub(super) fn grown(days: f64, air: f64) -> Result<f64, String> {
    let p = Pressure::new(ATMOSPHERE);
    let melt = phase::melting_temperature(p).map_err(text)?;
    let density = ice::properties(Temperature::new(268.15), p)
        .map_err(text)?
        .density;
    SnowCoveredIce {
        ice_conductivity: Quantity::new(2.2),
        snow_conductivity: Quantity::new(0.31),
        ice_density: Density::new(density.value()),
        latent_heat: Quantity::new(phase::latent_heat_of_fusion(p).map_err(text)?.value()),
        snow_thickness: Length::new(0.0),
    }
    .ice_thickness(
        Temperature::new(melt.value() - 273.15 - air),
        Time::new(86_400.0 * days),
    )
    .map(|h| h.value())
    .map_err(|e| format!("{e:?}"))
}

/// Temperature (°C) at which water is densest, and its density there and at 0 °C (kg/m³).
pub(super) fn densest() -> Result<[f64; 3], String> {
    let p = Pressure::new(ATMOSPHERE);
    let t = phase::density_maximum_temperature(p).map_err(text)?;
    let rho = |t| {
        liquid::properties(t, p)
            .map(|w| w.density.value())
            .map_err(text)
    };
    let zero = rho(Temperature::new(273.16))?;
    Ok([t.value() - 273.15, rho(t)?, zero])
}

/// Thickness (m) of a wide bubble that lies under ice: `2 a sin(θ/2)` with `a = √(γ / (ρ g))` and the
/// contact angle of the gas, taken as 90° (unverified; ice is wet by water, but gas pins on it).
pub(super) fn pancake(g: f64) -> f64 {
    let a = (0.0756 / (999.8 * g)).sqrt();
    2.0 * a * (0.25 * PI).sin()
}

/// Ground around the photographer from `near` to `far` metres.
fn rings(near: f64, far: f64, n: (usize, usize), height: impl Fn(V) -> f64) -> Surf {
    Surf::grid(n.0, n.1, true, |u, w| {
        let r = if w <= 0.0 {
            0.0
        } else {
            near * (far / near).powf(w)
        };
        let (s, c) = (2.0 * PI * u).sin_cos();
        let p = v(EYE.x + r * c, 0.0, EYE.z + r * s);
        v(p.x, height(p), p.z)
    })
}

/// Flat bubble of the radius 1 and the height `high`: level roof, rounded side, uneven outline.
fn disc(seed: u64, high: f64, wild: f64) -> Surf {
    let ring = 60;
    let profile: Vec<(f64, f64)> = (0..=16)
        .map(|k| {
            let a = PI * (f64::from(k) / 16.0 - 0.5);
            let (s, c) = a.sin_cos();
            // Nearly level faces with a round side.
            let e = 0.5 * high;
            let r = if k == 0 || k == 16 {
                0.0
            } else {
                (1.0 - e.min(0.45)) * c.powf(0.25) + e.min(0.45) * c
            };
            (r, e * s.signum() * s.abs().powf(0.6))
        })
        .collect();
    let mut d = Surf::lathe(&profile, ring);
    d.map(|p| {
        let r = p.x.hypot(p.z);
        if r < 1e-9 {
            return p;
        }
        let q = v(p.x / r, 0.0, p.z / r);
        let out = 1.0 + wild * noise(seed, q * 0.9, 2) + 0.12 * wild * noise(seed + 1, q * 4.0, 2);
        v(
            p.x * out,
            p.y + 0.10 * high * noise(seed + 2, v(p.x, 0.0, p.z) * 2.2, 3),
            p.z * out,
        )
    });
    d
}

/// Hoar on the walls of the bubbles and the crushed ice of the cracks.
fn frost(size: f64, seed: u32) -> Result<Material, String> {
    let c = |x: [f64; 3]| rgb::reflectance(x);
    Kit {
        tones: vec![
            c([0.50, 0.55, 0.57]),
            c([0.82, 0.85, 0.86]),
            c([0.91, 0.93, 0.94]),
        ],
        tone: grain(
            0.50,
            (0.0, 1.0),
            vec![
                term(Pattern::GrainTone, 0.0022, 0.34, seed),
                term(Pattern::Cracks { width: 0.05 }, 0.055, -0.30, seed + 3),
                fractal([size; 3], 6, 0.45, seed + 1),
            ],
        ),
        index: 1.2,
        alpha: Grain::even(0.7),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![term(Pattern::Grains, 0.002, 4.0e-4, seed + 2)],
        )),
        through: 0.25,
        lying: false,
    }
    .made()
}

/// Line of a crack: `x` at the depth `z` of the picture.
fn crack(seed: u64, base: f64, slope: f64, z: f64) -> f64 {
    let s = v(0.0, 0.0, z);
    base + slope * z
        + 0.42 * noise(seed, s * 0.35, 1)
        + 0.10 * noise(seed + 1, s * 1.3, 2)
        + 0.022 * noise(seed + 2, s * 7.0, 3)
}

/// Carp of the length 1, head towards `+x`, back up, bent to the side by `bend`.
fn carp(bend: f64) -> (Surf, Surf) {
    let sway = |s: f64| bend * (s - 0.35).max(0.0).powi(2) * (1.0 + 0.4 * s);
    // Half height and half width along the body, from the snout to the root of the tail.
    let shape = [
        (0.00, 0.012, 0.012),
        (0.03, 0.040, 0.034),
        (0.09, 0.072, 0.056),
        (0.18, 0.108, 0.074),
        (0.30, 0.138, 0.084),
        (0.42, 0.140, 0.080),
        (0.55, 0.118, 0.064),
        (0.68, 0.082, 0.043),
        (0.78, 0.055, 0.026),
        (0.84, 0.050, 0.016),
    ];
    let at = |s: f64| {
        let k = shape
            .windows(2)
            .position(|w| s <= w[1].0)
            .unwrap_or(shape.len() - 2);
        let (a, b) = (shape[k], shape[k + 1]);
        let t = (s - a.0) / (b.0 - a.0);
        let t = t * t * (3.0 - 2.0 * t) * 0.4 + 0.6 * t;
        (a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t)
    };
    let body = Surf::grid(36, 70, true, |u, w| {
        let s = 0.84 * w;
        let (h, b) = at(s);
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        // The back is arched more than the belly.
        let y = if sin > 0.0 {
            1.08 * h * sin
        } else {
            0.86 * h * sin
        };
        v(
            0.5 - s,
            y,
            b * cos.signum() * cos.abs().powf(0.85) + sway(s),
        )
    });
    // Fins: thin plates given by their outline between two edges.
    let mut fins = Surf::default();
    let mut plate = |f: &dyn Fn(f64, f64) -> V| {
        let front = Surf::grid(14, 14, false, f);
        let mut back = front.clone();
        back.t.iter_mut().for_each(|t| t.swap(1, 2));
        fins.add(front);
        fins.add(back);
    };
    // Forked tail.
    for side in [-1.0, 1.0] {
        plate(&|a, b| {
            let s = 0.82 + a * (0.09 + 0.10 * b);
            v(
                0.5 - s,
                side * b * (0.045 + 0.105 * a),
                sway(s) + 0.006 * (9.0 * b).sin() * a,
            )
        });
        // Breast and belly fins, spread.
        plate(&|a, b| {
            let s = 0.22 + 0.055 * b + a * 0.085;
            v(
                0.5 - s,
                -0.065 - 0.03 * a,
                side * (0.060 + a * (0.115 - 0.045 * b)) + sway(s),
            )
        });
        plate(&|a, b| {
            let s = 0.47 + 0.045 * b + a * 0.06;
            v(
                0.5 - s,
                -0.085 - 0.03 * a,
                side * (0.045 + a * (0.075 - 0.03 * b)) + sway(s),
            )
        });
    }
    // Long fin of the back.
    plate(&|a, b| {
        let s = 0.33 + 0.33 * b + 0.05 * a;
        let (h, _) = at(s.min(0.84));
        v(
            0.5 - s,
            1.04 * h + a * (0.075 - 0.04 * b),
            sway(s) + 0.01 * a,
        )
    });
    (body, fins)
}

/// Snow that the wind left in thin patches: its thickness (m).
fn dusting(seed: u64, p: V) -> f64 {
    let far = (p - EYE).norm();
    let q = v(p.x * 0.55 + p.z * 0.25, 0.0, p.z - 0.25 * p.x);
    let patch = noise(seed, q * 0.55, 5) + 0.35 * noise(seed + 1, q * 3.1, 4);
    let more = 0.52 - 0.34 * ((far - 5.0) / 22.0).clamp(0.0, 1.0);
    (0.03 * (patch - more)).min(0.012)
}

pub(super) fn frozen_lake(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0654);
    let id = 5400 + 100 * seed;
    let (days, air) = (cx.get("days"), cx.get("air"));
    let thick = grown(days, air)?;
    let flour = cx.get("flour") * 1e-3;
    let mut parts = Vec::new();
    // Place, heading, length and bend of the fish.
    let fish = [
        (-0.35, 1.05, 0.5, 0.58, 0.55),
        (0.22, 0.05, 2.7, 0.46, -0.5),
    ];

    // Ice and the water below, which bend light almost alike (1.31 and 1.33): one body with one face
    // that only swallows light. What the deep water scatters back, `0.33 b_b / (a + b_b)` (Morel &
    // Prieur 1977), comes from a face below the fish. Rock flour of 0.5 m²/g sends back 2 % of what it
    // scatters (representative, unverified).
    let water =
        |l: Length| WaterBody::pure_water(l, 1.0).map_or([0.0; 2], |w| [w.c() - w.b(), w.b()]);
    let swallows =
        |l: Length| water(l)[0] + 14.0 * flour * (-0.010 * (l.value() * 1e9 - 443.0)).exp();
    let clear = with_medium("ice", swallows, |_| 0.0, 0.0)?;
    // The face lies `deep` below; what the way there and back swallows is given back to it, so that the
    // colour seen from above is that of the formula.
    let deep = thick + 10.0;
    let body = Material::lambertian(rgb::sampled(|l| {
        let back = 0.5 * water(l)[1] + 500.0 * 0.02 * flour;
        (0.33 * back / (swallows(l) + back) * (2.2 * deep * swallows(l)).exp()).min(0.9)
    }));
    // Skaters' ice is level, but not a mirror: thaw, wind and sublimation leave shallow dishes.
    let level = |p: V| {
        let far = (p - v(EYE.x, 0.0, EYE.z)).norm();
        let calm = (-far / 60.0).exp();
        calm * (0.0011 * noise(id, p * 2.3, 2) + 0.00022 * noise(id + 1, p * 11.0, 2))
    };
    parts.push(rings(0.2, 6000.0, (720, 340), level).round(clear)?);
    parts.push(rings(0.2, 6000.0, (90, 60), |_| -deep).with(body)?);

    // Bubbles: marsh gas rises at the same places day after day, lies under the ice and is frozen in.
    // The ice grows as the root of the time, so the discs of a stack lie closer the deeper they are.
    let g = cx.si("env.planet.surface_gravity")?;
    let high = pancake(g);
    let classes = [0.012, 0.030, 0.075, 0.17];
    let mut kinds = Vec::new();
    for (c, r) in classes.iter().enumerate() {
        for k in 0..6u64 {
            let wild = [0.10, 0.20, 0.30, 0.55][c];
            kinds.push(shared(
                disc(id + 20 + 10 * c as u64 + k, high / r, wild),
                true,
            )?);
        }
    }
    let every = cx.get("every") / 24.0;
    let layers = (days / every).floor() as u32;
    let mut discs = Vec::new();
    for i in 0..520u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        // Vents come in groups.
        let group = rng.uniform_f64(i / 9, 2, 0);
        let away = 1.2 + 13.0 * group.powf(1.5);
        let across = (rng.uniform_f64(i / 9, 2, 1) - 0.5) * (1.6 + 1.5 * away);
        let spread = 0.10 + 0.07 * away;
        let at = v(
            across + spread * 2.2 * (u(0) - 0.5),
            0.0,
            EYE.z - away - spread * 2.6 * (u(1) - 0.5),
        );
        // The photographer chose a place where the fish can be seen.
        let hides = fish.iter().any(|f| {
            let (a, b) = (v(EYE.x, 0.0, EYE.z), v(f.0, 0.0, f.1));
            let t = ((at - a).dot(b - a) / (b - a).dot(b - a)).clamp(0.72, 1.05);
            (at - a - (b - a) * t).norm() < 0.30
        });
        if hides {
            continue;
        }
        let strong = 0.008 + 0.050 * u(2).powi(3) + if u(3) > 0.95 { 0.11 } else { 0.0 };
        let lean = v(u(4) - 0.5, 0.0, u(5) - 0.5) * 0.10;
        let steady = 0.25 + 0.7 * u(6);
        for n in 0..layers {
            let w = |k| rng.uniform_f64(i * 256 + n, 3, k);
            if w(0) > steady {
                continue;
            }
            let day = every * (f64::from(n) + 0.55 + 0.5 * w(1));
            let r = strong * (0.45 + 0.85 * w(2));
            let class = classes
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    let d = |x: f64| (x / r).ln().abs();
                    d(*a.1).total_cmp(&d(*b.1))
                })
                .map_or(0, |c| c.0);
            // Thickness of the class stays that of a sessile bubble within the step of the classes.
            let y = -grown(day, air)? - 0.5 * high * r / classes[class];
            discs.push(HerdCopy {
                mesh: class as u32 * 6 + (6.0 * w(3)) as u32 % 6,
                rotation: upright(v(0.03 * (w(4) - 0.5), 1.0, 0.03 * (w(5) - 0.5)), 6.3 * w(6)),
                scale: r,
                position: at
                    + lean * (-y)
                    + v(w(7) - 0.5, 0.0, w(8) - 0.5) * (0.35 * strong)
                    + v(0.0, y, 0.0),
            });
        }
    }
    parts.push(herd(kinds, discs, frost(0.05, 5420)?));

    // Fine bubbles, and threads of air drawn out as the ice grew down.
    let ball = Surf::lathe(
        &(0..=8)
            .map(|k| {
                let (s, c) = (PI * (f64::from(k) / 8.0 - 0.5)).sin_cos();
                (if k % 8 == 0 { 0.0 } else { c }, s)
            })
            .collect::<Vec<_>>(),
        10,
    );
    let mut thread = ball.clone();
    thread.map(|p| v(p.x * 0.018, p.y, p.z * 0.018));
    let small = (0..60_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 4, k);
            let away = 1.0 + 11.0 * u(0).powf(1.4);
            let p = v((u(1) - 0.5) * (1.2 + 1.7 * away), 0.0, EYE.z - away);
            let cloud = noise(id + 80, p * 0.9, 4);
            let y = -thick * (0.02 + 0.95 * u(2));
            (cloud > 0.9 * u(3) - 0.35).then(|| {
                let long = u(4) < 0.10;
                HerdCopy {
                    mesh: u32::from(long),
                    rotation: upright(v(0.5 * (u(5) - 0.5), 1.0, 0.5 * (u(6) - 0.5)), 0.0),
                    scale: if long {
                        0.010 + 0.030 * u(7)
                    } else {
                        0.0004 + 0.0016 * u(7).powi(4)
                    },
                    position: p + v(0.0, y, 0.0),
                }
            })
        })
        .collect();
    parts.push(herd(
        vec![shared(ball, true)?, shared(thread, true)?],
        small,
        frost(0.02, 5430)?,
    ));

    // Cracks: the face of each goes down through the ice and is white where it did not heal; the great
    // one has opened, and snow and crushed ice froze in it.
    let lines = [
        (0.95, 0.10, 0.62, 1.0, 60_000u32),
        (-2.3, 0.42, -0.35, 0.6, 50_000),
        (-0.4, -0.85, 0.20, 0.5, 40_000),
        (3.6, 0.65, 0.30, 0.6, 36_000),
    ];
    // Healed face of the great crack: a lace of white where air stayed between its sides.
    let (s, (base, slope, dip, ..)) = (id + 90, lines[0]);
    let mut veil = Surf::grid(1700, 60, false, |a, b| {
        let z = EYE.z - 0.9 * (16.0f64 / 0.9).powf(a);
        let q = v(0.0, b * 3.0, z * 3.0);
        v(
            crack(s, base, slope, z) - dip * thick * b + 0.03 * b * noise(s + 8, q, 3),
            -0.002 - thick * b,
            z,
        )
    });
    let points = veil.v.clone();
    veil.t.retain(|t| {
        let [a, b, c] = t.map(|i| points[i as usize]);
        let m = (a + b + c) * (1.0 / 3.0);
        let down = -m.y / thick;
        // Streaks run down the face, along the way it tore.
        let q = v(0.0, m.y, m.z);
        let clouds = 0.75 * noise(s + 3, v(0.0, down * 0.9, m.z * 0.8), 3)
            + 0.45 * noise(s + 9, v(0.0, q.y * 9.0, q.z * 26.0), 3);
        let fine = noise(s + 10, q * 330.0, 2);
        clouds + 0.75 * fine > 0.12 + 0.5 * (down - 0.55).max(0.0)
    });
    parts.push(veil.with(frost(0.04, 5445)?)?);
    let mut flakes = Vec::new();
    let mut filling = Surf::default();
    for (j, (base, slope, dip, share, n)) in lines.into_iter().enumerate() {
        let s = id + 90 + 5 * j as u64;
        for i in 0..n {
            let u = |k| rng.uniform_f64(i, 10 + j as u32, k);
            let away = 1.0 + 13.0 * u(0).powf(1.5);
            let z = EYE.z - away;
            let down = u(1).powf(0.8) * share;
            let p = v(
                crack(s, base, slope, z) - dip * thick * down,
                -thick * down,
                z,
            );
            let lace = noise(s + 3, v(0.0, down * 0.9, z * 1.8), 5)
                + 0.5 * noise(s + 4, v(0.0, down * 9.0, z * 7.0), 3);
            if lace < 0.9 * u(2) - 0.36 + 0.35 * down {
                continue;
            }
            let normal = v(1.0, -dip, -slope) + v(u(3) - 0.5, u(4) - 0.5, u(5) - 0.5) * 0.7;
            flakes.push(HerdCopy {
                mesh: (4.0 * u(6)) as u32 % 4,
                rotation: upright(normal, 6.3 * u(7)),
                scale: 0.0007 + 0.0042 * u(8).powi(4),
                position: p,
            });
        }
        let wide = if j == 0 { 0.0085 } else { 0.0016 };
        let path: Vec<V> = (0..1500)
            .map(|k| {
                let away = 0.8 * (60.0f64 / 0.8).powf(f64::from(k) / 1499.0);
                let z = EYE.z - away;
                v(crack(s, base, slope, z), 0.10 * wide, z)
            })
            .collect();
        let mut rope = Surf::tube(&path, 10, |k| {
            let z = path[k].z;
            wide * (1.0 + 0.55 * noise(s + 5, v(0.0, 0.0, z * 9.0), 4)).max(0.15)
        });
        rope.map(|p| {
            let n = v(noise(s + 6, p * 160.0, 2), noise(s + 7, p * 160.0, 2), 0.0);
            let q = p + n * (0.22 * wide);
            v(q.x, (0.55 * q.y).max(-0.004), q.z)
        });
        filling.add(rope);
    }
    let chips = (0..4u64)
        .map(|k| shared(disc(id + 120 + k, 0.10, 0.8), true))
        .collect::<Result<Vec<_>, _>>()?;
    parts.push(herd(chips, flakes, frost(0.03, 5440)?));

    // Snow on the ice.
    let mut snow = Surf::grid(600, 700, false, |u, w| {
        let away = 0.7 * (900.0f64 / 0.7).powf(w);
        let p = v(EYE.x + (u - 0.5) * 2.6 * away, 0.0, EYE.z - away);
        v(p.x, dusting(id + 130, p).max(-0.0005), p.z)
    });
    let heights: Vec<f64> = snow.v.iter().map(|p| p.y).collect();
    snow.t
        .retain(|t| t.iter().any(|&i| heights[i as usize] > 0.0));
    let grit = (0..70_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 20, k);
            let away = 1.0 + 9.0 * u(0).powf(1.3);
            let p = v((u(1) - 0.5) * 2.4 * away, 0.0, EYE.z - away);
            let h = dusting(id + 130, p);
            (h > -0.012 * u(2).powi(2)).then(|| HerdCopy {
                mesh: 0,
                rotation: upright(v(u(3) - 0.5, 1.0, u(4) - 0.5), 6.0 * u(5)),
                scale: 0.0004 + 0.0012 * u(6).powi(2),
                position: p + v(0.0, h.max(0.0) + 0.0003, 0.0),
            })
        })
        .collect();
    let lump = shared(disc(id + 140, 0.9, 0.5), true)?;
    parts.push(herd(vec![lump], grit, stuff::snow(5450)?));
    filling.add(snow);
    parts.push(filling.round(stuff::snow(5451)?)?);

    // Fish keep to the warmest water, which is the densest and lies below: under the ice it is 0 °C, and
    // within some decimetres it reaches 4 °C (thickness of the layer representative, unverified).
    let [warm, ..] = densest()?;
    let below = -0.35 * (1.0 - 3.0 / warm).ln();
    let scale = |c: [f64; 3]| rgb::reflectance(c);
    for (k, (x, z, turn, size, bend)) in fish.into_iter().take(cx.count("fish")).enumerate() {
        let (mut body, mut fins) = carp(bend);
        let y = -(thick + below + 0.12 * k as f64);
        let turn = upright(v(0.05, 1.0, 0.0), turn);
        let place = |p: V| turn.mul_vec(p * size) + v(x, y, z);
        body.map(place);
        fins.map(place);
        let skin = Kit {
            tones: vec![
                scale([0.10, 0.075, 0.035]),
                scale([0.30, 0.21, 0.09]),
                scale([0.52, 0.38, 0.17]),
            ],
            tone: grain(
                0.42,
                (0.0, 1.0),
                vec![
                    term(Pattern::GrainTone, 0.011, 0.25, 5460),
                    fractal([0.10; 3], 5, 0.35, 5461),
                ],
            ),
            index: 1.45,
            alpha: Grain::even(0.3),
            relief: Some(grain(
                0.0,
                (-1.0, 1.0),
                vec![term(Pattern::Grains, 0.011, 1.2e-3, 5460)],
            )),
            through: 0.0,
            lying: false,
        }
        .made()?;
        parts.push(body.round(skin.clone())?);
        parts.push(fins.round(skin)?);
    }
    parts.extend(shore(id)?);
    Ok(parts.into())
}

/// Hills beyond the lake: firs up to the tree line, snow and rock above.
fn shore(id: u64) -> Result<Vec<Primitive>, String> {
    let hill = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let far = -z;
        let ridge = |size: f64, k: u64| 1.0 - noise(id + k, p * (1.0 / size), 2).abs() * 1.9;
        let up = ((far - 1500.0) / 2600.0).clamp(0.0, 1.0);
        let up = up * up * (3.0 - 2.0 * up);
        let shape = 0.42 + 0.55 * noise(id + 150, v(x / 1700.0, 0.0, 0.0), 2);
        up * (760.0 * shape
            + 260.0 * ridge(1100.0, 151)
            + 110.0 * ridge(380.0, 152)
            + 40.0 * ridge(120.0, 153))
            + 25.0 * up.sqrt()
            - 4.0
    };
    let s = Surf::grid(600, 180, false, |u, w| {
        let z = -1450.0 - 4600.0 * w;
        let x = (u - 0.5) * 2.4 * -z;
        v(x, hill(x, z), z)
    });
    let mut woods = Surf {
        v: s.v.clone(),
        t: Vec::new(),
    };
    let mut bare = woods.clone();
    for t in &s.t {
        let [a, b, c] = t.map(|i| s.v[i as usize]);
        let m = (a + b + c) * (1.0 / 3.0);
        let line = 330.0 + 150.0 * noise(id + 160, m * (1.0 / 420.0), 5);
        let gap = noise(id + 161, m * (1.0 / 160.0), 4) > 0.42;
        if m.y < line && !gap {
            woods.t.push(*t);
        } else {
            bare.t.push(*t);
        }
    }
    // The firs give the woods a rough edge.
    let high: Vec<bool> = {
        let mut used = vec![false; woods.v.len()];
        woods
            .t
            .iter()
            .flatten()
            .for_each(|&i| used[i as usize] = true);
        used
    };
    for (i, p) in woods.v.iter_mut().enumerate() {
        if high[i] {
            p.y += 9.0 + 9.0 * noise(id + 162, *p * (1.0 / 14.0), 2);
        }
    }
    let c = |x: [f64; 3]| rgb::reflectance(x);
    let firs = Kit {
        tones: vec![
            c([0.012, 0.018, 0.014]),
            c([0.035, 0.050, 0.036]),
            c([0.16, 0.18, 0.18]),
        ],
        tone: grain(
            0.35,
            (0.0, 1.0),
            vec![
                fractal([9.0, 22.0, 9.0], 5, 0.45, 5470),
                fractal([300.0; 3], 5, 0.3, 5471),
            ],
        ),
        index: 1.2,
        alpha: Grain::even(0.9),
        relief: Some(grain(
            0.0,
            (-100.0, 100.0),
            vec![fractal([14.0; 3], 4, 5.0, 5472)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    let heights = Kit {
        tones: vec![
            c([0.09, 0.09, 0.09]),
            c([0.24, 0.24, 0.25]),
            c([0.78, 0.80, 0.82]),
            c([0.84, 0.85, 0.86]),
        ],
        tone: grain(
            0.72,
            (0.0, 1.0),
            vec![fractal([170.0, 260.0, 170.0], 8, 0.8, 5473)],
        ),
        index: 1.2,
        alpha: Grain::even(0.8),
        relief: Some(grain(
            0.0,
            (-100.0, 100.0),
            vec![fractal([120.0; 3], 7, 10.0, 5474)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    Ok(vec![woods.round(firs)?, bare.round(heights)?])
}
