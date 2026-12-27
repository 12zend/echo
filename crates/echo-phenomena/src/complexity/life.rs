//! Living things together: a lake full of algae, a field that becomes a wood, a log that rots, duckweed on a
//! basin.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::grain::{Grain, Pattern, Term};
use rayon::prelude::*;

use super::kit::{borrowed, copy, dice, image, laid, mix, pictured, place, smooth};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

const DAY: f64 = 86_400.0;
const YEAR: f64 = 365.25 * DAY;

/// Chlorophyll (mg/m³) in summer that the phosphorus `tp` (mg/m³) feeds: `0.073 P^1.449` (Dillon & Rigler
/// 1974, as in the lab of the lakes; unverified), reached from a hundredth of it by logistic growth.
pub(super) fn chlorophyll(tp: f64, days: f64, rate: f64) -> f64 {
    let full = 0.073 * tp.powf(1.449);
    full / (1.0 + 99.0 * (-rate * days).exp())
}

/// Reflectance of deep water with `c` mg/m³ of chlorophyll at `nm`: `0.33 b/(a + b)` with the absorption of
/// water, of dissolved matter and of algae, as in the lab.
pub(super) fn lake(c: f64, nm: f64) -> f64 {
    // Pure water, rounded values of Pope and Fry 1997 (1/m).
    const A: [(f64, f64); 8] = [
        (380.0, 0.011),
        (440.0, 0.0064),
        (500.0, 0.0204),
        (550.0, 0.0565),
        (600.0, 0.222),
        (650.0, 0.34),
        (700.0, 0.624),
        (750.0, 2.47),
    ];
    let i = A
        .iter()
        .rposition(|a| a.0 <= nm)
        .unwrap_or(0)
        .min(A.len() - 2);
    let f = ((nm - A[i].0) / (A[i + 1].0 - A[i].0)).clamp(0.0, 1.0);
    let water = A[i].1 * (1.0 - f) + A[i + 1].1 * f;
    let algae = 0.035 * (-((nm - 440.0) / 32.0).powi(2)).exp()
        + 0.018 * (-((nm - 675.0) / 12.0).powi(2)).exp()
        + 0.004;
    let a = water + 0.1 * (-0.015 * (nm - 440.0)).exp() + c * algae;
    let b = 0.0015 * (nm / 500.0).powf(-4.3) + 0.005 * c.powf(0.62);
    0.33 * b / (a + b)
}

/// The same as a colour (linear sRGB): means over the three thirds of the spectrum.
fn lake_colour(c: f64) -> [f64; 3] {
    let mean = |lo: f64, hi: f64| {
        (0..10)
            .map(|i| lake(c, lo + (hi - lo) * (f64::from(i) + 0.5) / 10.0))
            .sum::<f64>()
            / 10.0
    };
    [mean(590.0, 660.0), mean(510.0, 580.0), mean(430.0, 490.0)]
}

/// Slow currents in the plane that carry what floats without piling it up: velocity from a stream function.
fn stir(p: [f64; 2], t: f64) -> [f64; 2] {
    let psi = |x: f64, y: f64| {
        2.6 * noise(501, v(x / 5.5, 0.07 * t, y / 5.5), 1)
            + 0.8 * noise(502, v(x / 2.1, 0.13 * t, y / 2.1), 1)
    };
    let e = 0.02;
    [
        (psi(p[0], p[1] + e) - psi(p[0], p[1] - e)) / (2.0 * e),
        -(psi(p[0] + e, p[1]) - psi(p[0] - e, p[1])) / (2.0 * e),
    ]
}

fn algae_bloom(cx: &Cx) -> Result<Parts, String> {
    let tp = cx.get("phosphorus");
    let days = cx.time / DAY;
    let c = chlorophyll(tp, days, cx.get("rate"));
    // Blue-green algae float up on calm days: what is in the upper two metres gathers at the surface.
    // 1 mg of chlorophyll goes with some 100 mg of dry algae, 1 g/m² of which hides the water by about
    // `1 − exp(−m/40)` (both unverified).
    let mass = c * 2.0 * 0.1 * cx.get("calm");
    let far = 900.0;
    let near = 34.0;
    let n = 640usize;
    // Scum on a square of 68 m: patches drawn out by the currents. Followed back to where they started.
    let floating: Vec<f64> = (0..n * n)
        .into_par_iter()
        .map(|i| {
            let q = |k: usize| near * (2.0 * (k as f64 + 0.5) / n as f64 - 1.0);
            let mut p = [q(i % n), q(i / n)];
            let steps = 34;
            for k in 0..steps {
                let u = stir(p, days * 3.0 - 0.35 * f64::from(k));
                p = [p[0] - 0.35 * u[0], p[1] - 0.35 * u[1]];
            }
            let a = noise(503, v(p[0] / 4.0, 0.0, p[1] / 4.0), 4);
            smooth(-0.12, 0.42, a)
        })
        .collect();
    let mean = floating.iter().sum::<f64>() / (n * n) as f64;
    let shore = |x: f64| 1.0 + 0.7 * noise(510, v(x / 3.0, 0.0, 0.0), 3) + 0.004 * x * x;
    let deep = lake_colour(c);
    let scum_dark = [0.05, 0.135, 0.012];
    let scum_light = [0.2, 0.36, 0.05];
    let colour = |x: f64, z: f64| {
        // Between the points of the table.
        let float = |x: f64, z: f64| {
            let at =
                |t: f64| ((t / near + 1.0) * 0.5 * n as f64 - 0.5).clamp(0.0, n as f64 - 1.001);
            let (p, q) = (at(x), at(z));
            let (i, j) = (p as usize, q as usize);
            let (a, b) = (p.fract(), q.fract());
            let row = |j: usize| floating[j * n + i] * (1.0 - a) + floating[j * n + i + 1] * a;
            row(j) * (1.0 - b) + row(j + 1) * b
        };
        // Wind heaps it on the shore.
        let bank = 1.0 + 3.5 * (-(shore(x) - z).max(0.0) / 1.6).exp();
        let m = if x.abs() < near && z.abs() < near {
            mass * bank * float(x, z) / mean
        } else {
            mass
        };
        let hidden = 1.0 - (-m / 40.0).exp();
        let grain = 0.5 + 0.8 * noise(504, v(x * 9.0, 0.0, z * 9.0), 3);
        let top = mix(
            scum_dark,
            scum_light,
            smooth(15.0, 160.0, m) * 0.75 + 0.25 * grain,
        );
        (mix(deep, top, hidden), hidden)
    };
    let water = |seed: u32, relief: f64, alpha: f64| {
        stuff::Kit {
            tones: vec![rgb::reflectance([0.99; 3])],
            tone: Grain::even(0.0),
            index: 1.333,
            alpha: Grain::even(alpha),
            relief: Some(stuff::grain(
                0.0,
                (-1.0, 1.0),
                vec![
                    stuff::fractal([0.6, 0.6, 0.34], 4, relief, seed),
                    stuff::fractal([4.0, 4.0, 2.2], 2, 3.0 * relief, seed + 1),
                ],
            )),
            through: 0.0,
            lying: false,
        }
        .made()
    };
    // Near water, then the far one of one colour.
    let sheet = Surf::heights((near, near), (2, 2), |_, _| 0.0);
    let mut parts = vec![pictured(
        sheet,
        [2400, 2400],
        |a, b| colour(near * (2.0 * a - 1.0), near * (2.0 * b - 1.0)).0,
        |p| [0.5 + 0.5 * p.x / near, 0.5 + 0.5 * p.z / near],
        water(131, 0.0026, 0.03)?,
    )?];
    let hidden = 1.0 - (-mass / 40.0).exp();
    let even = mix(deep, mix(scum_dark, scum_light, 0.4), 0.8 * hidden);
    let wide = Surf::heights((far, far), (2, 2), |_, _| -0.004);
    parts.push(pictured(
        wide,
        [600, 600],
        |a, b| {
            let (x, z) = (far * (2.0 * a - 1.0), far * (2.0 * b - 1.0));
            let s = 0.75 + 0.7 * noise(505, v(x / 60.0, 0.0, z / 14.0), 4);
            mix(deep, even, s)
        },
        |p| [0.5 + 0.5 * p.x / far, 0.5 + 0.5 * p.z / far],
        water(133, 0.004, 0.08)?,
    )?);
    // Bank of mud and stones in front, with reeds.
    let bank = |x: f64, z: f64| {
        let d = z - shore(x);
        0.11 * d - 0.012 * d * d.clamp(0.0, 3.0)
            + 0.05 * noise(511, v(x, 0.0, z) * 1.3, 4) * smooth(-0.5, 1.0, d)
    };
    let mut ground = Surf::heights((24.0, 6.0), (620, 220), |_, _| 0.0);
    ground.map(|p| v(p.x, bank(p.x, p.z + 4.0).max(-0.4), p.z + 4.0));
    parts.push(ground.round(stuff::soil(0.65, 135)?)?);
    let rng = Rng::new(12, 0xA19A);
    let find = |i: usize, set: u32, spread: f64, from: f64, to: f64| {
        let u = dice(&rng, i, set);
        let x = spread * (2.0 * u(0) - 1.0);
        let z = shore(x) + from + (to - from) * u(1);
        (x, z, u(2), u(3), u(4))
    };
    let mut tufts = Vec::new();
    for i in 0..900 {
        let (x, z, a, b, c) = find(i, 0, 11.0, 0.1, 4.5);
        if noise(512, v(x * 0.7, 0.0, z * 0.7), 2) > -0.15 {
            tufts.push(HerdCopy {
                rotation: upright(v(0.2 * (a - 0.5), 1.0, 0.2 * (b - 0.5)), 6.0 * c),
                ..copy((10.0 * a) as usize, v(x, bank(x, z), z), 0.9 + 1.2 * b)
            });
        }
    }
    // Reeds stand in the water at both sides of the view.
    for i in 0..420 {
        let (x, z, a, b, c) = find(i, 1, 12.0, -1.6, 0.5);
        if x.abs() > 2.6 + 1.5 * c {
            tufts.push(HerdCopy {
                rotation: upright(v(0.14 * (a - 0.5), 1.0, 0.14 * (b - 0.5)), 6.0 * c),
                ..copy(
                    (10.0 * b) as usize,
                    v(x, bank(x, z).max(-0.25), z),
                    7.0 + 5.0 * a,
                )
            });
        }
    }
    let meadow = borrowed(cx, "meadow", &[("density", 0.05)])?;
    let (blades, _, green) = &meadow[0];
    let (stones, _, rock) = &meadow[1];
    parts.push(herd(blades.clone(), tufts, green.clone()));
    let pebbles = (0..700)
        .map(|i| {
            let (x, z, a, b, c) = find(i, 2, 9.0, -0.5, 1.6);
            HerdCopy {
                rotation: upright(v(0.3 * (a - 0.5), 1.0, 0.3 * (b - 0.5)), 6.0 * c),
                ..copy(
                    (6.0 * a) as usize,
                    v(x, bank(x, z), z),
                    0.012 + 0.07 * b.powi(4),
                )
            }
        })
        .collect();
    parts.push(herd(stones.clone(), pebbles, rock.clone()));
    // Woods on the other side.
    let far_bank = Surf::grid(160, 6, false, |a, b| {
        let x = 1400.0 * (2.0 * a - 1.0);
        let z = -330.0 - 0.00008 * x * x - 400.0 * b;
        let y = 70.0 * smooth(0.0, 1.0, b) * (0.7 + noise(515, v(x / 260.0, 0.0, 0.0), 3));
        v(x, y - 0.5, z)
    });
    parts.push(far_bank.round(stuff::hillside(136)?)?);
    let trees: Vec<HerdCopy> = (0..260)
        .map(|i| {
            let u = dice(&rng, i, 3);
            let x = 260.0 * (2.0 * u(0) - 1.0);
            HerdCopy {
                rotation: upright(v(0.0, 1.0, 0.0), 6.0 * u(1)),
                ..copy(0, v(x, 0.0, -331.0 - 45.0 * u(2)), 0.9 + 0.9 * u(3))
            }
        })
        .collect();
    for (m, _, look) in borrowed(cx, "tree", &[("leaves", 40_000.0)])? {
        parts.push(herd(m, trees.clone(), look));
    }
    Ok(parts.into())
}

/// Cover of grass, shrubs and trees on a plot `years` after the last ploughing, when their seeds arrive at
/// `come`: each grows into what it finds free, and the taller ones take the light of the lower ones
/// (Lotka and Volterra's competition with one-sided coefficients).
pub(super) fn plot(years: f64, come: [f64; 3]) -> [f64; 3] {
    const RATE: [f64; 3] = [2.5, 0.45, 0.16];
    // Row: who suffers; column: from whom.
    const TAKES: [[f64; 3]; 3] = [[1.0, 1.25, 1.5], [0.15, 1.0, 1.35], [0.05, 0.25, 1.0]];
    let mut n = [0.0f64; 3];
    let dt = 0.05;
    for step in 0..(years / dt) as usize {
        let t = step as f64 * dt;
        for k in 0..3 {
            if t >= come[k] {
                n[k] = n[k].max(0.02);
            }
        }
        let old = n;
        for k in 0..3 {
            let used: f64 = (0..3).map(|j| TAKES[k][j] * old[j]).sum();
            n[k] += dt * RATE[k] * old[k] * (1.0 - used);
        }
    }
    n
}

fn forest_succession(cx: &Cx) -> Result<Parts, String> {
    let years = cx.time / YEAR;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF0E1);
    let shrub_rate = cx.si("bio.ecology_cycles.succession_rate")? * YEAR;
    let side = 4.0;
    let m = 26;
    let ground = |x: f64, z: f64| {
        // Furrows fade away.
        let old = (-years / 3.0).exp();
        0.45 * noise(seed + 1, v(x / 26.0, 0.0, z / 26.0), 3)
            + 0.09 * old * (2.0 * PI * x / 0.75).sin()
            + 0.03 * noise(seed + 2, v(x, 0.0, z) * 1.4, 3)
    };
    let (mut grass, mut shrubs) = (Vec::new(), Vec::new());
    let mut trees = Vec::new();
    for j in 0..m {
        for i in 0..m {
            let u = dice(&rng, j * m + i, 0);
            // Waiting times of the lab: half a year for herbs, 1/rate for shrubs, some thirty years for
            // trees; seeds of trees arrive early near the old wood at the back.
            let wait = |k: u32, rate: f64| -(1.0 - u(k)).max(1e-9).ln() / rate;
            let z0 = -side * (j as f64 + 0.5) + 2.0;
            let x0 = side * (i as f64 + 0.5 - 0.5 * m as f64);
            let near = 1.0 + 2.2 * (-(z0 + side * m as f64) / 25.0).exp();
            let herbs = wait(0, 2.0);
            let come = [
                herbs,
                herbs + wait(1, shrub_rate),
                herbs + 3.0 + wait(2, 0.035 * near),
            ];
            let n = plot(years, come);
            let spot = |a: f64, b: f64| {
                let (x, z) = (x0 + side * (a - 0.5), z0 + side * (b - 0.5));
                v(x, ground(x, z), z)
            };
            let tufts = (230.0 * n[0].clamp(0.0, 1.0)) as u32;
            for k in 0..tufts {
                let w = |c: u32| rng.uniform_f64((j * m + i) as u32, 100 + k, c);
                grass.push(HerdCopy {
                    rotation: upright(v(0.3 * (w(2) - 0.5), 1.0, 0.3 * (w(3) - 0.5)), 6.0 * w(4)),
                    ..copy((w(5) * 10.0) as usize, spot(w(0), w(1)), 2.2 + 2.6 * w(6))
                });
            }
            for k in 0..3u32 {
                let w = |c: u32| rng.uniform_f64((j * m + i) as u32, 50 + k, c);
                let s = n[1].clamp(0.0, 1.0);
                if s > 0.06 + 0.25 * f64::from(k) {
                    // Shrubs have no stem: the lowest part is in the ground.
                    let size = (0.45 + 0.75 * s) * (0.6 + 0.6 * w(2));
                    shrubs.push(HerdCopy {
                        rotation: upright(
                            v(0.2 * (w(3) - 0.5), 1.0, 0.2 * (w(4) - 0.5)),
                            6.0 * w(5),
                        ),
                        ..copy(0, spot(w(0), w(1)) - v(0.0, 0.62 * size, 0.0), size)
                    });
                }
            }
            if n[2] > 0.03 {
                // Height follows the cover and the age (site curve of a broad-leaved tree, unverified).
                let age = (years - come[2]).max(0.0);
                let high = 21.0 * (1.0 - (-age / 38.0).exp()) * (0.8 + 0.35 * u(4));
                if high > 0.5 {
                    trees.push(HerdCopy {
                        rotation: upright(
                            v(0.05 * (u(5) - 0.5), 1.0, 0.05 * (u(6) - 0.5)),
                            6.3 * u(7),
                        ),
                        ..copy(
                            (u(8) * 3.0) as usize,
                            spot(0.2 + 0.6 * u(9), 0.2 + 0.6 * u(10)),
                            high / 11.0,
                        )
                    });
                }
            }
        }
    }
    // The strip in front of the plots was never ploughed.
    for i in 0..30_000 {
        let u = dice(&rng, i, 2);
        let (x, z) = (62.0 * (2.0 * u(0) - 1.0), 2.0 + 17.0 * u(1));
        grass.push(HerdCopy {
            rotation: upright(v(0.3 * (u(2) - 0.5), 1.0, 0.3 * (u(3) - 0.5)), 6.0 * u(4)),
            ..copy(
                (u(5) * 10.0) as usize,
                v(x, ground(x, z), z),
                1.6 + 1.8 * u(6),
            )
        });
    }
    // The old wood behind the field.
    for i in 0..300 {
        let u = dice(&rng, i, 1);
        let x = 190.0 * (2.0 * u(0) - 1.0);
        let z = -side * m as f64 - 2.0 - 34.0 * u(1);
        trees.push(HerdCopy {
            rotation: upright(v(0.05 * (u(2) - 0.5), 1.0, 0.05 * (u(3) - 0.5)), 6.3 * u(4)),
            ..copy(
                (u(5) * 3.0) as usize,
                v(x, ground(x, z), z),
                1.5 + 0.6 * u(6),
            )
        });
    }
    let mut parts = Vec::new();
    let mut woods: Vec<(Vec<Arc<echo_light::geometry::Mesh>>, _)> = Vec::new();
    for k in 0..3 {
        for (i, (mesh, _, look)) in borrowed(
            cx,
            "tree",
            &[("seed", 3.0 + f64::from(k)), ("leaves", 60_000.0)],
        )?
        .into_iter()
        .enumerate()
        {
            match woods.get_mut(i) {
                Some(w) => w.0.extend(mesh),
                None => woods.push((mesh, look)),
            }
        }
    }
    for (mesh, look) in woods {
        parts.push(herd(mesh, trees.clone(), look));
    }
    if !shrubs.is_empty() {
        for (mesh, _, look) in borrowed(
            cx,
            "tree",
            &[("seed", 9.0), ("height", 2.4), ("leaves", 9000.0)],
        )? {
            parts.push(herd(mesh, shrubs.clone(), look));
        }
    }
    let meadow = borrowed(cx, "meadow", &[("density", 0.05), ("height", 12.0)])?;
    if !grass.is_empty() {
        let (mesh, _, look) = &meadow[0];
        parts.push(herd(mesh.clone(), grass, look.clone()));
    }
    let half = 0.5 * side * m as f64 + 16.0;
    let deep = side * m as f64;
    let mut soil = Surf::heights((half, 0.5 * deep + 22.0), (1400, 380), |_, _| 0.0);
    soil.map(|p| {
        let z = p.z - 0.5 * deep + 6.0;
        v(p.x, ground(p.x, z), z)
    });
    parts.push(soil.round(stuff::soil(0.3, 141)?)?);
    parts.push(Surf::heights((4000.0, 4000.0), (2, 2), |_, _| -0.9).with(stuff::turf(142)?)?);
    Ok(parts.into())
}

/// What is left of the wood of a log after `years`, as a share of the mass, and what went into the soil as
/// humus: the rest is breathed out as carbon dioxide. Rates double with 10 K.
pub(super) fn rotted(years: f64, rate: f64, kelvin: f64) -> (f64, f64) {
    let k = rate * 2f64.powf((kelvin - 288.15) / 10.0);
    let left = (-k * years).exp();
    // 15 % of what decays stays as humus, which decays at 0.02 a year.
    let h = 0.02 * 2f64.powf((kelvin - 288.15) / 10.0);
    let humus = if (k - h).abs() < 1e-9 {
        0.15 * k * years * left
    } else {
        0.15 * k / (k - h) * ((-h * years).exp() - left)
    };
    (left, humus)
}

fn rotting_log(cx: &Cx) -> Result<Parts, String> {
    let years = cx.time / YEAR;
    let (left, humus) = rotted(
        years,
        cx.get("rate"),
        cx.si("bio.ecology_cycles.soil_temperature")?,
    );
    let gone = 1.0 - left;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x106);
    let (long, r) = (2.3, cx.get("radius") * 1e-2);
    // Soft wood gives way under its own weight: the log becomes flat as it loses its mass.
    let flat = 1.0 - 0.45 * gone;
    let broad = 1.0 + 0.18 * gone;
    // Wood of 500 kg/m³ against humus of 250 kg/m³ (unverified): volume along the foot of the log.
    let heap = humus * 500.0 / 250.0 * PI * r * r;
    let foot = 1.9 * r;
    let mound = 1.5 * heap / foot;
    let lift = r * flat - 0.03 - 0.3 * gone * r;
    let shell = |a: f64, x: f64, deep: f64| {
        let (s, c) = a.sin_cos();
        let way = v(x, c * r, s * r);
        // Buttresses, knots and dents.
        let bump =
            1.0 + 0.10 * noise(seed + 3, way * 2.6, 3) + 0.05 * noise(seed + 4, way * 11.0, 3);
        let q = r * bump * (1.0 - 0.10 * (x / long)) - deep;
        let sag = -0.05 * gone * (1.0 - (2.0 * x / long).powi(2));
        v(x, lift + q * c * flat + sag, q * s * broad)
    };
    // Bark falls off in plates, first where the log is wet and old.
    let bare = |a: f64, x: f64| {
        let way = v(x, a.cos() * r, a.sin() * r);
        let n = 0.5 + 0.9 * noise(seed + 5, v(way.x * 2.2, way.y * 5.0, way.z * 5.0), 4);
        smooth(-0.012, 0.012, 1.5 * gone - 0.12 - n)
    };
    let (na, nx) = (420, 900);
    let body = Surf::grid(na, nx, true, |u, w| {
        let (a, x) = (2.0 * PI * u, long * (w - 0.5));
        shell(a, x, 0.017 * bare(a, x))
    });
    let mut bark = Surf {
        v: body.v.clone(),
        t: Vec::new(),
    };
    let mut wood = Surf {
        v: body.v.clone(),
        t: Vec::new(),
    };
    let angle = |k: u32| {
        let k = k as usize;
        (
            2.0 * PI * (k % na) as f64 / na as f64,
            long * ((k / na) as f64 / nx as f64 - 0.5),
        )
    };
    for t in &body.t {
        let (a, x) = angle(t[0]);
        if bare(a, x) > 0.5 {
            wood.t.push(*t)
        } else {
            bark.t.push(*t)
        }
    }
    // Broken ends: splinters and a hollow where the heart has gone.
    let mut ends = Surf::default();
    for e in [-1.0, 1.0] {
        let mut cap = Surf::grid(na / 2, 40, true, |u, w| {
            let a = 2.0 * PI * u * -e;
            let x = 0.5 * long * e;
            let rim = shell(a, x, 0.0);
            let mid = v(x, lift - 0.02 * gone, 0.0);
            let p = rim + (mid - rim) * w;
            let q = 1.0 - w;
            let hollow = 0.22 * gone * smooth(0.75, 0.1, q);
            let rough = 0.035 * noise(seed + 6, v(0.0, p.y, p.z) * 55.0, 3) * smooth(0.0, 0.1, w);
            v(p.x - e * hollow + rough, p.y, p.z)
        });
        cap.t.retain(|t| t[0] != t[1]);
        ends.add(cap);
    }
    let bark_look = {
        // The stem of the pattern stands along `y`; the log lies along `x`.
        let ridge = |weight: f64| Term {
            pattern: Pattern::Cracks { width: 0.45 },
            size: [0.14, 0.03, 0.03],
            weight,
            seed: 151,
        };
        stuff::Kit {
            tones: [
                [0.15, 0.115, 0.085],
                [0.085, 0.062, 0.044],
                [0.02, 0.015, 0.011],
            ]
            .map(rgb::reflectance)
            .to_vec(),
            tone: stuff::grain(
                0.18,
                (0.0, 1.0),
                vec![ridge(0.62), stuff::fractal([0.3, 0.12, 0.12], 6, 0.2, 152)],
            ),
            index: 1.4,
            alpha: Grain::even(0.7),
            relief: Some(stuff::grain(
                0.0,
                (-1.0, 1.0),
                vec![ridge(-6.0e-3), stuff::fractal([0.02; 3], 5, 1.4e-3, 153)],
            )),
            through: 0.0,
            lying: false,
        }
        .made()?
    };
    // Brown rot leaves lignin, which breaks into cubes.
    let rot = |c: [[f64; 3]; 3]| {
        let cubes = |weight: f64| {
            stuff::term(
                Pattern::Cracks { width: 0.10 },
                0.028,
                weight * (0.25 + gone),
                154,
            )
        };
        stuff::Kit {
            tones: c
                .map(|c| rgb::reflectance(mix(c, c.map(|x| 0.45 * x), 0.6 * gone)))
                .to_vec(),
            tone: stuff::grain(
                0.55,
                (0.0, 1.0),
                vec![
                    cubes(-0.7),
                    stuff::fractal([0.25, 0.012, 0.012], 4, 0.3, 155),
                    stuff::fractal([0.2; 3], 4, 0.2, 156),
                ],
            ),
            index: 1.35,
            alpha: Grain::even(0.75),
            relief: Some(stuff::grain(
                0.0,
                (-1.0, 1.0),
                vec![
                    cubes(-4.0e-3),
                    stuff::fractal([0.12, 0.006, 0.006], 4, 1.2e-3, 157),
                ],
            )),
            through: 0.0,
            lying: false,
        }
        .made()
    };
    let mut parts = Vec::new();
    if !bark.t.is_empty() {
        parts.push(bark.round(bark_look)?);
    }
    if !wood.t.is_empty() {
        parts.push(wood.round(rot([
            [0.1, 0.05, 0.025],
            [0.27, 0.14, 0.065],
            [0.42, 0.27, 0.14],
        ])?)?);
    }
    parts.push(ends.round(rot([
        [0.12, 0.065, 0.035],
        [0.3, 0.18, 0.09],
        [0.45, 0.31, 0.18],
    ])?)?);
    // Humus and crumbs of wood along the foot.
    let heap = Surf::heights((0.5 * long + 0.12, foot + 0.1), (300, 120), |x, z| {
        let e = (1.0 - (x / (0.5 * long + 0.1)).powi(4)).max(0.0);
        let q = (1.0 - (z / foot).powi(2)).max(0.0);
        mound * 1.4 * q * e * (1.0 + 0.5 * noise(seed + 8, v(x, 0.0, z) * 9.0, 4)) - 0.012
    });
    parts.push(heap.round(stuff::soil(0.55, 158)?)?);
    // Moss: small shoots on the upper side, where the log is damp. It spreads over some ten years.
    let cover = 1.0 / (1.0 + 60.0 * (-0.2 * years).exp());
    let shoots = (0..6u32)
        .map(|k| {
            let mut s = Surf::default();
            for i in 0..16 {
                let u = |c| rng.uniform_f64(i, 900 + k, c);
                let at = v(0.0065 * (u(0) - 0.5), 0.0, 0.0065 * (u(1) - 0.5));
                let lean = v(0.7 * (u(2) - 0.5), 1.0, 0.7 * (u(3) - 0.5)).normalized();
                let high = 0.007 + 0.009 * u(4);
                // Whorls of narrow leaves around the stem.
                for j in 0..12 {
                    let t = f64::from(j) / 12.0;
                    let a = 2.4 * f64::from(j) + 6.0 * u(5);
                    let p = at + lean * (high * t);
                    let out = (v(a.cos(), 0.55 + t, a.sin())).normalized();
                    let side = out.cross(lean).normalized() * 0.00042;
                    let b = s.v.len() as u32;
                    let l = 0.0036 * (1.0 - 0.45 * t);
                    s.v.extend([p - side, p + side, p + out * l]);
                    s.t.push([b, b + 1, b + 2]);
                }
            }
            shared(s, false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mossy = |a: f64, x: f64| {
        let way = v(x, a.cos() * r, a.sin() * r);
        a.cos() * 0.55 + 0.75 * noise(seed + 9, way * 5.0, 3) - 1.25 + 0.95 * cover
    };
    let moss: Vec<HerdCopy> = (0..70_000usize)
        .into_par_iter()
        .filter_map(|i| {
            let u = dice(&rng, i, 2);
            let (a, x) = (2.0 * PI * u(0), long * (u(1) - 0.5) * 0.995);
            let m = mossy(a, x);
            if m < 0.35 * u(2) {
                return None;
            }
            let p = shell(a, x, 0.017 * bare(a, x) + 0.001);
            let out = v(0.0, a.cos() / flat, a.sin() / broad).normalized();
            let up = out * 0.75 + v(0.5 * (u(3) - 0.5), 0.45, 0.5 * (u(4) - 0.5));
            Some(HerdCopy {
                rotation: upright(up, 6.3 * u(5)),
                ..copy(
                    (u(6) * 6.0) as usize,
                    p,
                    0.75 + 0.8 * m.clamp(0.0, 1.0) + 0.5 * u(7),
                )
            })
        })
        .collect();
    if !moss.is_empty() {
        parts.push(herd(
            shoots,
            moss,
            stuff::leaf(
                &[
                    [0.035, 0.07, 0.012],
                    [0.075, 0.14, 0.02],
                    [0.16, 0.24, 0.045],
                ],
                159,
            )?,
        ));
    }
    // Brackets of a wood-rotting fungus: a new pale margin each season, so bands from the foot to the rim.
    let count = (34.0 * smooth(0.04, 0.45, gone)) as usize;
    let fan = Surf::grid(60, 26, false, |u, w| {
        let a = PI * (u - 0.5) * 1.15;
        let edge = 1.0 + 0.06 * (9.0 * a).sin() + 0.04 * (17.0 * a + 1.0).sin();
        let q = w * edge;
        v(
            q * a.sin(),
            0.10 * (q * 7.0).sin() * q * 0.35 + 0.22 * q * q,
            q * a.cos(),
        )
    });
    let mut thick = fan.clone();
    let below: Vec<V> = fan
        .v
        .iter()
        .map(|p| *p - v(0.0, 0.05 * (1.02 - p.norm().min(1.0)) + 0.012, 0.0))
        .collect();
    let n = thick.v.len() as u32;
    thick.v.extend(below);
    thick
        .t
        .extend(fan.t.iter().map(|t| [t[0] + n, t[2] + n, t[1] + n]));
    let bands = |c: [[f64; 3]; 4]| {
        image([8, 256], move |_, w| {
            let k = w * 5.0;
            let f = k.fract();
            let i = k as usize % 3;
            let c = mix(c[i], c[(i + 1) % 3], smooth(0.55, 1.0, f));
            if w > 0.93 {
                [0.62, 0.55, 0.42]
            } else {
                mix(
                    c,
                    [0.05, 0.035, 0.025],
                    0.4 * smooth(0.14, 0.0, (f - 0.05).abs()),
                )
            }
        })
    };
    let picture = bands([
        [0.1, 0.065, 0.045],
        [0.32, 0.22, 0.13],
        [0.2, 0.2, 0.19],
        [0.0; 3],
    ])?;
    let map = laid(picture, &thick, |p| [0.5, p.norm().min(1.0)]);
    let velvet = super::kit::canvas(0.004, 1.0, 0.7, 1.0e-4, 161).made()?;
    let mesh = thick.round(velvet.with_reflectance_map(map))?;
    let mut fungi: Vec<Primitive> = Vec::new();
    let groups = 5;
    for i in 0..count {
        let u = dice(&rng, i, 3);
        let g = dice(&rng, i % groups, 4);
        // Shelves above each other on the side towards the light.
        let a = 0.5 * PI + 0.75 * (g(0) - 0.5) + 0.55 * (u(0) - 0.5);
        let x = long * 0.84 * ((i % groups) as f64 + 0.25 + 0.5 * g(1)) / groups as f64
            - 0.42 * long
            + 0.20 * (u(1) - 0.5);
        let size = (0.022 + 0.034 * u(2)) * (0.6 + 0.5 * smooth(0.0, 0.5, gone));
        let p = shell(a, x, 0.017 * bare(a, x) + 0.006);
        let turn = 0.7 * (u(3) - 0.5);
        let tip = 0.25 * (u(4) - 0.3);
        let (st, ct) = turn.sin_cos();
        let mut moved = match &mesh.shape {
            echo_light::integrator::PrimitiveShape::Mesh(m) => Surf {
                v: m.mesh().vertices.clone(),
                t: m.mesh().triangles.clone(),
            },
            _ => return Err("fan".into()),
        };
        moved.map(|q| {
            let q = v(q.x, q.y + tip * q.z, q.z) * size;
            p + v(q.x * ct + q.z * st, q.y, q.z * ct - q.x * st)
        });
        fungi.push(moved.round(mesh.material.clone())?);
    }
    parts.extend(fungi);
    // Seedlings live on what the wood gives back.
    let young = (26.0 * smooth(0.25, 0.8, gone)) as usize;
    if young > 0 {
        let copies = (0..young)
            .map(|i| {
                let u = dice(&rng, i, 5);
                let (a, x) = (0.9 * (u(0) - 0.5), long * 0.9 * (u(1) - 0.5));
                HerdCopy {
                    rotation: upright(v(0.2 * (u(2) - 0.5), 1.0, 0.2 * (u(3) - 0.5)), 6.0 * u(4)),
                    ..copy(0, shell(a, x, 0.012), 0.06 + 0.12 * u(5))
                }
            })
            .collect::<Vec<_>>();
        for (mesh, _, look) in borrowed(
            cx,
            "tree",
            &[("height", 1.0), ("leaves", 260.0), ("seed", 5.0)],
        )? {
            parts.push(herd(mesh, copies.clone(), look));
        }
    }
    // The wood around it: litter everywhere, grass only away from the log.
    if cx.get("woods") > 0.5 {
        let given = [("clearing", 2.6), ("gap", 4.6)];
        let mut herds = borrowed(cx, "woods", &given)?.into_iter().enumerate();
        for p in place(cx, "woods", &given)?.primitives {
            if !matches!(p.shape, echo_light::integrator::PrimitiveShape::Many(_)) {
                parts.push(p);
                continue;
            }
            let Some((i, (meshes, mut copies, look))) = herds.next() else {
                continue;
            };
            copies.retain(|c| {
                let q = c.position;
                match i {
                    // Nothing pokes through the log.
                    2 => q.x.abs() > 0.5 * long || q.z.abs() > 0.8 * r,
                    3 => {
                        (q.x * 0.6).hypot(q.z) > 1.9 || q.x.abs() < 1.4 && q.z < -0.35 && q.z > -0.9
                    }
                    _ => true,
                }
            });
            parts.push(herd(meshes, copies, look));
        }
    }
    Ok(parts.into())
}

/// Fronds of duckweed that bud: each new one lies against its mother where there is room. Places and turns
/// after `days` with the growth `rate` (1/day) on a round basin of the radius `r`, for fronds of the length
/// `long`.
pub(super) fn budding(
    start: usize,
    days: f64,
    rate: f64,
    r: f64,
    long: f64,
    seed: u64,
) -> Vec<[f64; 3]> {
    let rng = Rng::new(seed, 0xD0C3);
    let cell = long;
    let side = (2.0 * r / cell) as usize + 3;
    let mut boxes: Vec<Vec<u32>> = vec![Vec::new(); side * side];
    let slot = |x: f64, z: f64| {
        let c = |t: f64| (((t + r) / cell).max(0.0) as usize + 1).min(side - 2);
        c(z) * side + c(x)
    };
    let mut all: Vec<[f64; 3]> = Vec::new();
    let free = |all: &[[f64; 3]], boxes: &[Vec<u32>], x: f64, z: f64| {
        let k = slot(x, z);
        x.hypot(z) < r - 0.4 * long
            && [
                k - side - 1,
                k - side,
                k - side + 1,
                k - 1,
                k,
                k + 1,
                k + side - 1,
                k + side,
                k + side + 1,
            ]
            .iter()
            .flat_map(|&b| &boxes[b])
            .all(|&i| {
                let q = all[i as usize];
                (q[0] - x).hypot(q[1] - z) > 0.72 * long
            })
    };
    let mut tries = 0u32;
    while all.len() < start {
        let u = |k| rng.uniform_f64(tries, 0, k);
        let (q, a) = (r * u(0).sqrt() * 0.9, 2.0 * PI * u(1));
        let (x, z) = (q * a.cos(), q * a.sin());
        if free(&all, &boxes, x, z) {
            boxes[slot(x, z)].push(all.len() as u32);
            all.push([x, z, 2.0 * PI * u(2)]);
        }
        tries += 1;
    }
    let dt = 0.1;
    for step in 0..(days / dt).round() as u32 {
        for i in 0..all.len() {
            let u = |k| rng.uniform_f64(i as u32, step + 1, k);
            if u(0) >= rate * dt {
                continue;
            }
            let [x, z, _] = all[i];
            // Colonies of a few fronds break up, and the parts drift away over the water.
            let adrift = u(8) < 0.45;
            for t in 0..5 {
                let a = 2.0 * PI * u(1 + t);
                let way = if adrift { 1.0 + 14.0 * u(10 + t) } else { 0.78 } * long;
                let (p, q) = (x + way * a.cos(), z + way * a.sin());
                if free(&all, &boxes, p, q) {
                    boxes[slot(p, q)].push(all.len() as u32);
                    all.push([p, q, a + 0.8 * (u(9) - 0.5)]);
                    break;
                }
            }
        }
    }
    all
}

fn duckweed(cx: &Cx) -> Result<Parts, String> {
    let r = 0.29;
    let long = 0.0052;
    let fronds = budding(
        cx.count("start"),
        cx.time / DAY,
        cx.get("rate"),
        r,
        long,
        cx.count("seed") as u64,
    );
    let level = 0.30;
    let rng = Rng::new(8, 0xD0C4);
    let copies: Vec<HerdCopy> = fronds
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let u = dice(&rng, i, 0);
            HerdCopy {
                rotation: upright(v(0.10 * (u(0) - 0.5), 1.0, 0.10 * (u(1) - 0.5)), -p[2]),
                ..copy(
                    (u(2) * 4.0) as usize,
                    v(p[0], level + 2e-4, p[1]),
                    long * (0.8 + 0.3 * u(3)),
                )
            }
        })
        .collect();
    let leaf = |k: u32| {
        // Oval, domed, with a notch at the bud.
        let wide = 0.33 + 0.03 * f64::from(k);
        let top = Surf::grid(24, 7, true, |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let q = 1.0 - b;
            let e = 1.0 - 0.10 * (0.5 + 0.5 * c).powi(12);
            v(
                0.5 * q * c * e,
                0.07 * (1.0 - q * q) + 0.012,
                -wide * q * s * (1.0 - 0.13 * c),
            )
        });
        shared(top, true)
    };
    let leaves = (0..4).map(leaf).collect::<Result<Vec<_>, _>>()?;
    let green = stuff::Kit {
        tones: [
            [0.07, 0.15, 0.018],
            [0.13, 0.25, 0.03],
            [0.22, 0.34, 0.05],
            [0.4, 0.4, 0.12],
        ]
        .map(rgb::reflectance)
        .to_vec(),
        tone: stuff::grain(
            0.42,
            (0.0, 1.0),
            vec![
                stuff::term(Pattern::GrainTone, 0.006, 0.5, 171),
                stuff::fractal([0.09; 3], 3, 0.4, 172),
                stuff::term(Pattern::GrainTone, 0.006, -0.3, 173),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.22),
        relief: None,
        through: 0.12,
        lying: false,
    }
    .made()?;
    // Stone basin with a worn rim, filled with dark water.
    let mut basin = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.30, 0.0),
            (0.355, 0.03),
            (0.385, 0.15),
            (0.39, 0.3),
            (0.382, 0.335),
            (0.36, 0.345),
            (0.325, 0.344),
            (0.303, 0.335),
            (0.292, 0.31),
            (0.288, 0.25),
            (0.26, 0.1),
            (0.0, 0.07),
        ],
        256,
    );
    basin.map(|p| {
        let n = 1.0 + 0.02 * noise(31, p * 9.0, 3);
        v(
            p.x * n,
            p.y + 0.004 * noise(32, p * 14.0, 3) * smooth(0.02, 0.1, p.y),
            p.z * n,
        )
    });
    // Water over a dark ground of mud: the way down is not followed.
    let water = stuff::Kit {
        tones: vec![
            rgb::reflectance([0.012, 0.012, 0.008]),
            rgb::reflectance([0.03, 0.028, 0.016]),
        ],
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![stuff::fractal([0.12; 3], 4, 0.6, 175)],
        ),
        index: 1.333,
        alpha: Grain::even(0.01),
        relief: None,
        through: 0.0,
        lying: false,
    }
    .made()?;
    let mut top = Surf::grid(200, 30, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = 0.297 * (1.0 - b);
        v(q * c, level, -q * s)
    });
    top.map(|p| v(p.x, p.y + 8e-5 * noise(33, p * 22.0, 2), p.z));
    let mut parts = vec![
        herd(leaves, copies, green),
        basin.round(stuff::stone("rock_basalt_fresh", 174)?)?,
        top.round(water)?,
    ];
    // Gravel around it, and grass behind.
    let yard = place(cx, "gravel", &[("grain", 14.0)])?;
    parts.extend(yard.primitives);
    let meadow = borrowed(cx, "meadow", &[("density", 0.05), ("height", 16.0)])?;
    let tufts: Vec<HerdCopy> = (0..2600)
        .map(|i| {
            let u = dice(&rng, i, 1);
            let x = 3.2 * (2.0 * u(0) - 1.0);
            let z = -0.75 - 0.25 * noise(41, v(x * 1.5, 0.0, 0.0), 2) - 2.6 * u(1);
            HerdCopy {
                rotation: upright(v(0.3 * (u(2) - 0.5), 1.0, 0.3 * (u(3) - 0.5)), 6.0 * u(4)),
                ..copy((u(5) * 10.0) as usize, v(x, 0.0, z), 0.8 + 1.1 * u(6))
            }
        })
        .collect();
    let (mesh, _, look) = &meadow[0];
    parts.push(herd(mesh.clone(), tufts, look.clone()));
    Ok(parts.into())
}

pub(super) const ALGAE_BLOOM: Phenomenon = Phenomenon {
    id: "algae_bloom",
    label: "藻類で緑になった湖（アオコ）",
    group: Group::Life,
    terms: &["PH-26-014"],
    about: "リンの多い湖で、夏に植物プランクトンが増えて水が緑になり、浮く性質の藍藻が静かな日に水面へ集まって緑の膜になる。クロロフィルの量は全リンから（0.073 P^1.449、Dillon と Rigler 1974）決まる上限へロジスティックに増え、水の色は水・溶存物・藻の吸収と散乱から求める。膜の筋は、発散の無い緩い流れで藻の濃い所を引き延ばして作る。流れと初めのむらは乱数で、膜が水を隠す量、膜の色、風で岸に寄る量は仮の値（unverified）",
    inputs: &[
        input("phosphorus", "全リン濃度", "µg/L", 90.0, 2.0, 500.0),
        input("rate", "増える速さ", "1/日", 0.5, 0.05, 2.0),
        input("calm", "水面に浮く割合", "1", 0.8, 0.0, 1.0),
    ],
    duration: Some(40.0 * DAY),
    view: View::new(
        [0.3, 2.1, 5.6],
        [-0.4, 0.0, -4.5],
        48.0,
        Light::Bare(42.0, 120.0),
    ),
    build: algae_bloom,
};

pub(super) const FOREST_SUCCESSION: Phenomenon = Phenomenon {
    id: "forest_succession",
    label: "放棄された畑が林になるまで",
    group: Group::Life,
    terms: &["PH-26-008", "PH-26-003"],
    about: "耕すのをやめた畑の 100 年。裸の土に草が生え、低木が入り、やがて木が覆う。4 m の区画ごとに種の届く時刻を乱数で引き、届いた後の草・低木・木の広がりを、背の高いものが低いものの光を奪う競争の式（ロトカ・ヴォルテラ型）で解く。低木の来る速さはパラメータ succession_rate、ほかの速さ、競争の係数、木の高さの伸びは仮の値（unverified）。奥は初めからある林で、近い所ほど木の種が早く届く",
    inputs: &[input("seed", "種の届き方の種", "1", 1.0, 0.0, 999.0)],
    duration: Some(100.0 * YEAR),
    view: View::new(
        [-22.0, 8.5, 21.0],
        [3.0, 1.0, -36.0],
        46.0,
        Light::Bare(40.0, 150.0),
    ),
    build: forest_succession,
};

pub(super) const ROTTING_LOG: Phenomenon = Phenomenon {
    id: "rotting_log",
    label: "朽ちていく倒木",
    group: Group::Life,
    terms: &["PH-26-007", "PH-26-005"],
    about: "林の中の倒木が菌に分解されていく 50 年。残った木の質量は指数で減り、土の温度が 10 K 上がると 2 倍速い。減った分の 85 % は二酸化炭素として空気へ、15 % は腐植として倒木の足元の土になる（その体積を盛り土で示す）。質量が減ると樹皮がはがれ、つぶれて平たくなり、褐色腐朽の四角い割れ目が出る。苔、きのこ、若木は量だけを経過に合わせ、位置と形は乱数か決まった形。分解の速さ、つぶれ方、樹皮のはがれ方、苔・きのこ・若木の増え方は仮の値（unverified）",
    inputs: &[
        input("rate", "15 °C での分解の速さ", "1/年", 0.035, 0.0, 0.5),
        input("radius", "倒木の半径", "cm", 17.0, 8.0, 40.0),
        input("woods", "まわりの林（0 か 1）", "1", 1.0, 0.0, 1.0),
        input("seed", "形の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(50.0 * YEAR),
    view: View::new([-0.75, 0.95, 1.45], [0.0, 0.07, 0.0], 40.0, Light::Overcast),
    build: rotting_log,
};

pub(super) const DUCKWEED: Phenomenon = Phenomenon {
    id: "duckweed",
    label: "水鉢を覆うウキクサ",
    group: Group::Life,
    terms: &["PH-26-001"],
    about: "ウキクサの葉状体が芽を出して増え、水鉢を覆っていく。はじめは数に比例して増え（倍になるのに約 2 日、unverified）、隣が空いていないと芽の場所が無いので、水面が埋まると頭打ちになる。一枚ごとに芽を出す時と向きを乱数で引く。芽の 45 % は離れて、葉の長さの 15 倍までの所へ漂うとする（unverified）。枯れることは入れない",
    inputs: &[
        input("start", "初めの枚数", "枚", 40.0, 1.0, 500.0),
        input("rate", "増える速さ", "1/日", 0.33, 0.0, 0.7),
        input("seed", "乱数の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(28.0 * DAY),
    view: View::new(
        [0.12, 0.98, 0.86],
        [0.0, 0.29, 0.02],
        40.0,
        Light::Bare(50.0, 150.0),
    ),
    build: duckweed,
};
