//! Plants that follow the seasons: a flower that opens, seeds that germinate, leaves that turn and fall.
//!
//! The day-level models (thermal time, pigments of a leaf) are those of the laboratory `bio.seasons` of
//! `echo-bio` with its parameters; the shapes come from growth and bending.
//!
//! Terms: PH-14-059, PH-14-064, PH-14-065

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_light::geometry::{HerdCopy, Mesh, TriangleMesh};
use echo_light::integrator::{Material, Primitive, PrimitiveShape};

use crate::gallery::{Light, View};
use crate::places::{boards, herd, shared, upright};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

const DAY: f64 = 86_400.0;
const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Normal deviate from two even numbers (Box & Muller), cut at 2.5.
fn bell(a: f64, b: f64) -> f64 {
    let r = (-2.0 * (1.0 - a).max(1e-12).ln()).sqrt();
    (r * (2.0 * PI * b).cos()).clamp(-2.5, 2.5)
}

// ---------------------------------------------------------------------------------------------------------
// Colour

/// Amounts of the pigments of a leaf or petal, in the units of the laboratory `bio.seasons`: 1 is the
/// chlorophyll of a summer leaf.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pigments {
    chlorophyll: f64,
    carotenoid: f64,
    anthocyanin: f64,
    /// Brown products of the oxidation of tannins in a dead leaf.
    brown: f64,
}

impl Pigments {
    /// Autumn leaf `days` after the chlorophyll began to go at the rate `loss` (1/s). Carotenoids last four
    /// times as long. Anthocyanin is made from the sugar that light gives, `light` from 0 to 1.
    fn autumn(days: f64, loss: f64, light: f64) -> Self {
        let t = days.max(0.0) * DAY * loss;
        let late = (days - 8.0).max(0.0) * DAY * loss;
        Self {
            chlorophyll: (-t).exp(),
            carotenoid: 0.25 * (-0.25 * t).exp(),
            anthocyanin: 0.8 * light * (1.0 - (-0.8 * late).exp()),
            brown: 0.0,
        }
    }

    /// Reflectance of a thick stack at `nm`: Kubelka-Munk with the absorption bands of the laboratory
    /// (rounded from leaf optics) and a scattering of 1.2 in the same units. Colourless
    /// phenols (flavonols) of every leaf take the violet, and brown takes more of the short waves, as humic
    /// matter does (both exponents unverified). Red anthocyanin (glycosides of cyanidin in the acid sap) also
    /// absorbs at 440 nm, 0.24 of its peak (ratio after Harborne, from memory, unverified).
    fn reflectance(&self, nm: f64) -> f64 {
        let band = |c: f64, w: f64| (-((nm - c) / w).powi(2)).exp();
        let k = 0.02
            + 3.0 * (-(nm - 400.0) / 45.0).exp()
            + self.chlorophyll
                * (6.0 * band(435.0, 35.0)
                    + 2.0 * band(620.0, 45.0)
                    + 5.0 * band(675.0, 16.0)
                    + 0.9)
            + self.carotenoid * 16.0 * band(455.0, 38.0)
            + self.anthocyanin * 6.0 * (band(535.0, 42.0) + 0.24 * band(440.0, 60.0))
            + self.brown * 1.6 * (-(nm - 550.0) / 90.0).exp();
        let q = k / 1.2;
        0.9 * (1.0 + q - (q * q + 2.0 * q).sqrt())
    }

    fn spectrum(&self, share: f64) -> Spectrum {
        rgb::sampled(|l| (share * self.reflectance(l.value() * 1e9)).clamp(0.0, 1.0))
    }
}

/// Leaf or petal with the pigments `p`. `streak` is the size of its pattern along the axes of the mesh.
fn blade(
    p: Pigments,
    streak: [f64; 3],
    relief: f64,
    alpha: f64,
    seed: u32,
) -> Result<Material, String> {
    let more = |k: f64| Pigments {
        chlorophyll: k * p.chlorophyll,
        carotenoid: k * p.carotenoid,
        anthocyanin: k * p.anthocyanin,
        brown: k * p.brown,
    };
    Kit {
        tones: vec![
            more(1.7).spectrum(0.93),
            p.spectrum(1.0),
            more(0.6).spectrum(1.0),
        ],
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal(streak, 3, 0.32, seed),
                fractal([0.02; 3], 3, 0.16, seed + 1),
            ],
        ),
        index: 1.45,
        alpha: grain(
            alpha,
            (0.15, 0.8),
            vec![fractal([0.01; 3], 3, 0.06, seed + 2)],
        ),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                fractal(streak, 2, relief, seed + 3),
                fractal([0.012; 3], 2, 2.0 * relief, seed + 4),
            ],
        )),
        through: 0.42,
        lying: false,
    }
    .made()
}

/// Splits a surface by `share` (0 to 1, at the middle of each triangle) into meshes that keep the normals
/// of the whole.
fn split(
    s: &Surf,
    bands: usize,
    share: impl Fn(V) -> f64,
) -> Result<Vec<Option<Arc<Mesh>>>, String> {
    let mut n = vec![v(0.0, 0.0, 0.0); s.v.len()];
    let mut parts: Vec<Vec<[u32; 3]>> = vec![Vec::new(); bands];
    for t in &s.t {
        let [a, b, c] = t.map(|i| s.v[i as usize]);
        let m = (b - a).cross(c - a);
        t.iter().for_each(|&i| n[i as usize] = n[i as usize] + m);
        let k = (share((a + b + c) * (1.0 / 3.0)).clamp(0.0, 1.0) * bands as f64) as usize;
        parts[k.min(bands - 1)].push(*t);
    }
    let n: Vec<V> = n
        .into_iter()
        .map(|n| {
            if n.norm() > 0.0 {
                n.normalized()
            } else {
                v(0.0, 1.0, 0.0)
            }
        })
        .collect();
    parts
        .into_iter()
        .map(|t| {
            if t.is_empty() {
                return Ok(None);
            }
            // Only the points in use.
            let mut new = BTreeMap::new();
            let (mut p, mut q) = (Vec::new(), Vec::new());
            let t = t
                .into_iter()
                .map(|t| {
                    t.map(|i| {
                        *new.entry(i).or_insert_with(|| {
                            p.push(s.v[i as usize]);
                            q.push(n[i as usize]);
                            p.len() as u32 - 1
                        })
                    })
                })
                .collect();
            let m = TriangleMesh::new(p, t)
                .and_then(|m| m.with_normals(q))
                .map_err(|e| format!("{e:?}"))?;
            Ok(Some(Arc::new(Mesh::new(m))))
        })
        .collect()
}

fn turned(angle: f64) -> Mat3<f64> {
    let (s, c) = angle.sin_cos();
    Mat3::from_rows([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
}

// ---------------------------------------------------------------------------------------------------------
// Flower

/// Thermal time from the green bud to the day on which it opens, °C d (order of forced tulips; unverified).
const TO_OPEN: f64 = 50.0;
/// Below this mean temperature nothing grows, °C (unverified).
const FLOWER_BASE: f64 = 5.0;
/// Thickness of a tepal, m (unverified).
const TEPAL_THICK: f64 = 0.9e-3;
/// Largest excess of the growth of the inner face over the outer.
const TEPAL_EXCESS: f64 = 0.0155;

/// Curvature (1/m) of a sheet of the thickness `h` whose one half has grown by `excess` more than the
/// other: Timoshenko (1925), *J. Opt. Soc. Am.* 11, 233, for equal halves.
fn bilayer(excess: f64, h: f64) -> f64 {
    1.5 * excess / h
}

/// Midrib of a tepal in the plane (distance from the axis, height), with its direction above the horizontal,
/// at even steps of the length. `opening` is the curvature that the growth took away.
fn midrib(length: f64, opening: f64, n: usize) -> Vec<(f64, f64, f64)> {
    let ds = length / n as f64;
    let (mut r, mut y) = (0.0035, 0.0);
    // The closed cup: out of the stem, round the bottom, upright and in again at the tip.
    let closed = |s: f64| (12.0 + 84.0 * (1.0 - (-s / 0.13).exp()) + 14.0 * s * s).to_radians();
    (0..=n)
        .map(|i| {
            let s = i as f64 / n as f64;
            let a = closed(s) - opening * s * length;
            let here = (r, y, a);
            let mid = closed(s + 0.5 / n as f64) - opening * (s + 0.5 / n as f64) * length;
            r += ds * mid.cos();
            y += ds * mid.sin();
            here
        })
        .collect()
}

/// Tepal: `layer` moves it outwards, `seed` makes its edge. Its frame has `y` from the base to the tip and
/// `z` inwards; returned with the rotation back to the frame of the flower (axis `y`, tepal towards `+x`).
fn tepal(length: f64, opening: f64, layer: f64, seed: u64) -> (Surf, Mat3<f64>, V) {
    let (nw, ns) = (44, 72);
    let rib = midrib(length, opening, ns);
    let cup = midrib(length, 0.0, ns);
    let mut s = Surf::grid(nw, ns, false, |a, b| {
        let i = (b * ns as f64).round() as usize;
        let (r, y, up) = rib[i];
        // Width of the blade, widest a little below the middle, with a short point.
        let wide = 0.33
            * length
            * (1.0 - (1.0 - (b / 0.42).min(1.0)).powi(2)).sqrt().max(0.16)
            * (1.0 - ((b - 0.42).max(0.0) / 0.58).powf(2.6))
                .max(0.0)
                .sqrt();
        let x = 2.0 * a - 1.0;
        // Across, the tepal keeps the curve of the closed cup: only its length has bent.
        let round = (cup[i].0 + 0.0008).max(0.004) * 1.12;
        let turn = (x * wide / round).clamp(-2.2, 2.2);
        let inward = v(-up.sin(), up.cos(), 0.0);
        let edge = noise(seed, v(3.0 * b, 1.6 * x, 0.0), 3) * 0.0022 * x * x * smooth(0.2, 0.8, b);
        // One edge lies over the next tepal, the other under it.
        let over = 0.0011 * x + layer;
        let rib = 0.0007 * (-(x / 0.07).powi(2)).exp() * smooth(1.0, 0.5, b);
        v(r, y, 0.0)
            + v(0.0, 0.0, 1.0) * (round * turn.sin())
            + inward * (round * (1.0 - turn.cos()) + edge - over - rib)
    });
    let foot = v(rib[0].0, rib[0].1, 0.0);
    let tip = v(rib[ns].0, rib[ns].1, 0.0);
    let y = (tip - foot).normalized();
    let x = v(0.0, 0.0, 1.0);
    let z = x.cross(y);
    s.map(|p| {
        let q = p - foot;
        v(q.dot(x), q.dot(y), q.dot(z))
    });
    let m = Mat3::from_rows([[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]]);
    (s, m, foot)
}

/// Skin of a petal in the frame of [`tepal`]: rows of long cells and fine veins along `y` make the sheen
/// of silk, and the veins hold more colour (sizes representative, unverified).
fn petal(p: Pigments, length: f64) -> Result<Material, String> {
    let more = |k: f64| Pigments {
        chlorophyll: k * p.chlorophyll,
        carotenoid: k.sqrt() * p.carotenoid,
        anthocyanin: k * p.anthocyanin,
        brown: 0.0,
    };
    let vein = |w: f64| fractal([0.0011, 0.45 * length, 0.03], 3, w, 700);
    Kit {
        tones: vec![
            more(1.9).spectrum(0.95),
            p.spectrum(1.0),
            more(0.45).spectrum(1.0),
        ],
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![vein(0.5), fractal([0.012, 0.03, 0.02], 3, 0.3, 701)],
        ),
        index: 1.42,
        alpha: grain(0.3, (0.18, 0.6), vec![vein(0.16)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                vein(1.6e-4),
                fractal([0.00035, 0.004, 0.004], 1, 2.0e-5, 702),
                fractal([0.009, 0.02, 0.02], 2, 5.0e-4, 703),
            ],
        )),
        through: 0.45,
        lying: false,
    }
    .made()
}

/// State of a flower at the thermal time `u` (1: it opens) and the noon temperature.
#[derive(Debug, Clone, Copy)]
struct Bloom {
    length: f64,
    opening: f64,
    green: f64,
    red: f64,
}

fn bloom(u: f64, noon: f64) -> Bloom {
    // Cells of the inner face grow best at about 10 °C more than those of the outer (Wood 1953, J. Exp. Bot.
    // 4, 65; the range here is unverified), so the flower opens in the warm part of the day.
    let warm = smooth(7.0, 19.0, noon);
    Bloom {
        length: 0.07 * (0.42 + 0.58 * smooth(-0.4, 1.15, u)),
        opening: bilayer(TEPAL_EXCESS * smooth(0.85, 2.4, u) * warm, TEPAL_THICK),
        green: 1.1 * (1.0 - smooth(0.15, 1.05, u)),
        red: smooth(0.2, 1.1, u),
    }
}

fn thermal_time(days: f64, mean: f64) -> f64 {
    (mean - FLOWER_BASE).max(0.0) * days / TO_OPEN
}

fn opening_flower(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0xF10E);
    let u0 = thermal_time(cx.time / DAY, cx.get("mean"));
    let noon = cx.get("noon");
    let bands = 9;
    // Buds differ in their age: three groups share their shapes.
    let groups = [0.0, -0.22, 0.2];
    let count = cx.count("count").max(1);
    let mut plants: Vec<(V, usize, f64, f64, V)> = Vec::new();
    for i in 0..count as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let at = if i == 0 {
            v(0.0, 0.0, 0.0)
        } else {
            // Rows behind and beside the first.
            let place = |k: f64| {
                v(
                    -0.62 + 0.21 * (k % 7.0),
                    0.0,
                    -0.2 - 0.2 * (k / 7.0).floor(),
                )
            };
            place(f64::from(i - 1)) + v(0.13 * (u(0) - 0.5), 0.0, 0.13 * (u(1) - 0.5))
        };
        let lean = v(0.16 * (u(2) - 0.5), 1.0, 0.16 * (u(3) - 0.5)).normalized();
        plants.push((
            at,
            if i == 0 { 0 } else { (3.0 * u(4)) as usize },
            0.86 + 0.24 * u(5),
            2.0 * PI * u(6),
            lean,
        ));
    }
    plants[0].2 = 1.0;
    let mut out = Vec::new();
    let mut heads: Vec<(V, Mat3<f64>, usize)> = Vec::new();
    let (mut stems, mut leaves) = (Surf::default(), Surf::default());
    for (i, &(at, group, size, spin, lean)) in plants.iter().enumerate() {
        let d = |k| rng.uniform_f64(i as u32, 1, k);
        let u = u0 + groups[group];
        let high = 0.36 * size * (0.55 + 0.45 * smooth(-0.3, 1.2, u));
        let sway = v(d(0) - 0.5, 0.0, d(1) - 0.5) * 0.05;
        let path: Vec<V> = (0..=24)
            .map(|k| {
                let t = f64::from(k) / 24.0;
                at + lean * (high * t) + sway * (4.0 * t * (1.0 - t))
            })
            .collect();
        let up = (path[24] - path[22]).normalized();
        stems.add(Surf::tube(
            &path,
            14,
            |k| if k > 22 { 0.0042 } else { 0.0036 },
        ));
        heads.push((path[24], upright(up, spin), group));
        for k in 0..3u32 {
            let w = |c| rng.uniform_f64(i as u32, 10 + k, c);
            let turn = spin + 2.2 * f64::from(k) + 0.6 * w(0);
            let long = high * (0.92 - 0.2 * f64::from(k)) * (0.9 + 0.2 * w(1));
            let half = 0.031 * (1.0 - 0.2 * f64::from(k)) * (0.8 + 0.4 * w(2));
            let bend = 0.5 + 0.9 * w(3);
            let foot = at + lean * (0.035 * f64::from(k));
            let (sn, cs) = turn.sin_cos();
            let (away, side) = (v(cs, 0.0, sn), v(-sn, 0.0, cs));
            // Curvature grows towards the tip, which hangs over.
            let mut line = vec![(foot + away * 0.004, 0.14)];
            for j in 0..40 {
                let (p, _) = line[j];
                let t = (j as f64 + 0.5) / 40.0;
                let a = 0.14 + bend * t * t;
                line.push((
                    p + (away * a.sin() + v(0.0, a.cos(), 0.0)) * (long / 40.0),
                    a,
                ));
            }
            let seed = u64::from(k) + 50 * i as u64;
            leaves.add(Surf::grid(16, 40, false, |x, t| {
                let (p, a) = line[(t * 40.0).round() as usize];
                let x = 2.0 * x - 1.0;
                let w = half
                    * (0.25 + 0.75 * smooth(0.0, 0.4, t))
                    * (1.0 - t.powi(3)).max(0.0).powf(0.8);
                let face = away * -a.cos() + v(0.0, a.sin(), 0.0);
                let fold = 0.5 * (1.0 - 0.6 * t);
                let wave = 0.006 * noise(seed, v(5.0 * t, x, 0.0), 2) * x.abs();
                p + side * (w * x * (1.0 - 0.3 * fold * x * x)) + face * (w * fold * x * x + wave)
            }));
        }
    }
    for (g, late) in groups.iter().enumerate() {
        let b = bloom(u0 + late, noon);
        let mut sets: Vec<(Vec<Arc<Mesh>>, Vec<HerdCopy>)> = vec![Default::default(); bands];
        for k in 0..6u64 {
            let outer = k % 2 == 0;
            let layer = if outer { 0.0016 } else { -0.0004 };
            let length = b.length * if outer { 1.0 } else { 0.97 };
            // The outer three open a little further.
            let opening = b.opening
                * (if outer { 1.08 } else { 0.86 }
                    + 0.1 * noise(9, v(k as f64 * 1.7, 0.0, 0.0), 1));
            let (s, frame, foot) = tepal(length, opening, layer, 40 + k + 10 * g as u64);
            // 0 at the foot and along the rib, 1 at the edge and the tip.
            let share = |p: V| {
                let t = p.y / length;
                let x = (p.x / (0.33 * length)).abs();
                let fringe = 0.05 * noise(77 + k, v(p.x * 900.0, p.y * 90.0, 0.0), 3);
                1.3 * t + 0.2 * x * smooth(0.0, 0.3, t) - 0.2 * (1.0 - x).powi(4) * t + fringe
            };
            for (set, mesh) in sets.iter_mut().zip(split(&s, bands, share)?) {
                let Some(mesh) = mesh else { continue };
                set.0.push(mesh);
                for (at, turn, _) in heads.iter().filter(|h| h.2 == g) {
                    let r = *turn * turned(k as f64 * PI / 3.0);
                    set.1.push(HerdCopy {
                        mesh: set.0.len() as u32 - 1,
                        rotation: r * frame,
                        scale: 1.0,
                        position: *at + r.mul_vec(foot),
                    });
                }
            }
        }
        for (k, (meshes, copies)) in sets.into_iter().enumerate() {
            if copies.is_empty() {
                continue;
            }
            let x = (k as f64 + 0.5) / bands as f64;
            // Red comes from the edges and the tip; the foot stays yellow.
            let p = Pigments {
                chlorophyll: b.green * (1.25 - 0.9 * x),
                carotenoid: 0.3 + 0.7 * b.red,
                anthocyanin: 2.2
                    * b.red
                    * smooth(0.1, 0.36, x)
                    * smooth(1.0 - 1.15 * b.red, 1.2 - 1.15 * b.red, x + 0.2),
                brown: 0.0,
            };
            out.push(herd(meshes, copies, petal(p, b.length)?));
        }
    }
    // Pistil and six stamens.
    let (mut pale, mut dark) = (Surf::default(), Surf::default());
    for (at, turn, g) in &heads {
        let size = bloom(u0 + groups[*g], noon).length / 0.07;
        let p = |x: f64, y: f64, z: f64| *at + turn.mul_vec(v(x, y, z) * size);
        let body: Vec<V> = (0..=12)
            .map(|k| p(0.0, 0.021 * f64::from(k) / 12.0, 0.0))
            .collect();
        pale.add(Surf::tube(&body, 14, |k| {
            size * (0.0036 - 0.0011 * k as f64 / 12.0)
        }));
        for k in 0..3 {
            let (s, c) = (2.0 * PI * f64::from(k) / 3.0).sin_cos();
            let lobe: Vec<V> = (0..=6)
                .map(|j| {
                    let t = f64::from(j) / 6.0;
                    p(
                        0.0042 * t * c,
                        0.021 + 0.0016 * (PI * t).sin(),
                        0.0042 * t * s,
                    )
                })
                .collect();
            pale.add(Surf::tube(&lobe, 8, |_| 0.0013 * size));
        }
        for k in 0..6 {
            let (s, c) = (2.0 * PI * (f64::from(k) + 0.5) / 6.0).sin_cos();
            let at = |r: f64, y: f64| p(r * c, y, r * s);
            pale.add(Surf::tube(
                &[at(0.004, 0.0), at(0.0065, 0.006), at(0.0078, 0.012)],
                8,
                |_| 0.0009 * size,
            ));
            let sac: Vec<V> = (0..=8)
                .map(|j| {
                    at(
                        0.0078 + 0.0003 * f64::from(j),
                        0.011 + 0.0017 * f64::from(j),
                    )
                })
                .collect();
            dark.add(Surf::tube(&sac, 8, |j| {
                size * 0.0016 * (1.0 - ((j as f64 - 4.0) / 4.4).powi(4)).max(0.05)
            }));
        }
    }
    out.push(pale.round(stuff::leaf(&[[0.42, 0.48, 0.2], [0.55, 0.58, 0.3]], 720)?)?);
    out.push(dark.round(stuff::leaf(
        &[[0.012, 0.008, 0.016], [0.05, 0.03, 0.055]],
        721,
    )?)?);
    // Wax makes tulip leaves a little greyer than grass and dull; the veins run along the blade
    // (representative, unverified).
    let wax = |seed: u32| {
        Kit {
            tones: [
                [0.035, 0.085, 0.022],
                [0.07, 0.145, 0.042],
                [0.13, 0.2, 0.085],
            ]
            .map(rgb::reflectance)
            .to_vec(),
            tone: grain(
                0.45,
                (0.0, 1.0),
                vec![
                    fractal([0.0016, 0.12, 0.0016], 2, 0.3, seed),
                    fractal([0.03, 0.06, 0.03], 4, 0.3, seed + 10),
                ],
            ),
            index: 1.45,
            alpha: grain(
                0.42,
                (0.25, 0.7),
                vec![fractal([0.02, 0.05, 0.02], 3, 0.12, seed + 20)],
            ),
            relief: Some(grain(
                0.0,
                (-1.0, 1.0),
                vec![fractal([0.0016, 0.12, 0.0016], 2, 1.0e-4, seed)],
            )),
            through: 0.35,
            lying: false,
        }
        .made()
    };
    out.push(stems.round(wax(722)?)?);
    out.push(leaves.round(wax(723)?)?);
    // The bed is at the edge of a meadow.
    let mut bed = crate::find("meadow")
        .ok_or("no entry meadow")?
        .build(cx.params, &[], 0.0)?;
    bed.primitives.extend(out);
    Ok(bed)
}

// ---------------------------------------------------------------------------------------------------------
// Seeds

/// Share of the water that a dry sphere of the radius `a` (m) has taken up after `t` seconds in wet soil:
/// Crank, *The Mathematics of Diffusion*, sphere with a constant surface.
fn imbibed(t: f64, a: f64, diffusivity: f64) -> f64 {
    if t <= 0.0 {
        return 0.0;
    }
    let x = PI * PI * diffusivity * t / (a * a);
    let left: f64 = (1..=400)
        .map(|n| {
            let n2 = f64::from(n * n);
            6.0 / (n2 * PI * PI) * (-n2 * x).exp()
        })
        .sum();
    (1.0 - left).clamp(0.0, 1.0)
}

/// Days until the thermal time above `base` reaches `need` (°C d) in soil whose temperature swings by 5 °C
/// about `mean` every day, as in the laboratory `bio.seasons`.
fn days_to(need: f64, mean: f64, base: f64) -> f64 {
    let dt = 1.0 / 96.0;
    let (mut sum, mut t) = (0.0, 0.0);
    while sum < need && t < 400.0 {
        sum += (mean + 5.0 * (2.0 * PI * t).sin() - base).max(0.0) * dt;
        t += dt;
    }
    t
}

/// Root that starts at the angle `a0` from straight down and turns down: each new piece bends by
/// `−sin(a)/reach` for its length, so `tan(a/2)` falls as `exp(−s/reach)`. Points at steps of `ds`.
fn root(from: V, a0: f64, reach: f64, length: f64, ds: f64, wander: impl Fn(f64) -> f64) -> Vec<V> {
    let (mut p, mut a, mut s) = (from, a0, 0.0);
    let mut path = vec![p];
    while s < length {
        let step = ds.min(length - s).max(1e-7);
        let half = a - 0.5 * step * a.sin() / reach;
        let w = half + wander(s);
        p = p + v(w.sin(), -w.cos(), 0.0) * step;
        a -= step * half.sin() / reach;
        s += step;
        path.push(p);
    }
    path
}

/// Kidney shape of the half lengths `half` along `x`, `y`, `z`, hollow at `+y`. `part` −1 and 1 give one
/// half, cut in the plane `z = 0`, and 0 the whole.
fn bean(half: V, part: i32) -> Surf {
    let (n, m) = (48, 32);
    let mut s = Surf::grid(n, m, true, |a, b| {
        let (sa, ca) = (2.0 * PI * a).sin_cos();
        let (sb, cb) = (PI * b).sin_cos();
        // Poles at the ends of the long axis.
        let (x, y, z) = (-cb, sb * ca, sb * sa);
        let dent = 0.3 * (-(x / 0.42).powi(2)).exp() * smooth(-0.2, 1.0, y);
        let bow = 0.22 * (x * x - 0.3);
        v(half.x * x, half.y * (y - dent + bow), half.z * z)
    });
    if part != 0 {
        let sign = f64::from(part);
        s.map(|p| {
            if p.z * sign < 0.0 {
                v(p.x, p.y, 0.0)
            } else {
                p
            }
        });
    }
    s
}

/// Rotation about `z` by `a` that takes `x` towards `y`.
fn about_z(a: f64) -> Mat3<f64> {
    let (s, c) = a.sin_cos();
    Mat3::from_rows([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
}

fn about_x(a: f64) -> Mat3<f64> {
    let (s, c) = a.sin_cos();
    Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
}

/// Heart-shaped young leaf along `y` with its face to `z`, `size` long. `open` 0 (folded) to 1.
fn heart(size: f64, open: f64, seed: u64) -> Surf {
    Surf::grid(28, 40, false, |a, b| {
        let x = 2.0 * a - 1.0;
        let w = 0.44
            * size
            * (1.0 - (1.0 - b / 0.3).max(0.0).powi(2)).sqrt()
            * (1.0 - ((b - 0.3).max(0.0) / 0.7).powf(1.6));
        let fold = (1.0 - open) * 1.35 + 0.12;
        // Side veins press the blade down between them.
        let ribs = 0.012 * size * (22.0 * (b - 0.55 * x.abs())).sin() * (PI * x.abs()).sin();
        let back = -0.16 * size * smooth(0.25, 1.0, x.abs()) * smooth(0.35, 0.0, b);
        v(
            w * x * fold.cos(),
            size * b + back,
            w * x.abs() * fold.sin() + ribs - 0.28 * size * b * b * open
                + 0.03 * size * noise(seed, v(3.0 * x, 4.0 * b, 0.0), 2) * open,
        )
    })
}

/// Parts of the seedlings by their material.
#[derive(Default)]
struct Sown {
    coat: Surf,
    root: Surf,
    hair: Surf,
    stem: Surf,
    leaf: Surf,
}

fn germination(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x5EED);
    let days = cx.time / DAY;
    let mean = cx.get("temperature");
    let base = cx.si("bio.plants_animals.base_temperature")? - 273.15;
    let need = cx.get("need");
    // Growth follows the temperature like the thermal time; rates at 18 °C above the limit (order of a
    // bean at room temperature, unverified).
    let pace = ((mean - base) / 18.0).max(0.0);
    let top = 0.17;
    let (half, deep) = (0.115, 0.05);
    let count = cx.count("count").clamp(1, 5);
    let mut sown = Sown::default();
    let mut lobes = Vec::new();
    let mut bumps = Vec::new();
    for i in 0..count as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let x = 2.0 * half * ((f64::from(i) + 0.5) / count as f64 - 0.5) + 0.012 * (u(0) - 0.5);
        let at = v(x, top - 0.036 - 0.01 * u(1), 0.0015);
        // Seeds differ: thermal time spread by 15 % (Bradford's population model; width unverified).
        let start = days_to(need * (1.0 + 0.15 * bell(u(2), u(3))), mean, base);
        let age = (days - start) * pace;
        // Water first: the seed swells by its own volume, whether it lives or not.
        let wet = imbibed(cx.time, 0.004, cx.get("uptake") * 1e-11);
        let swell = (0.55 + 0.45 * wet).cbrt();
        let size = v(0.0088, 0.0056, 0.0045) * swell;
        let side = if u(4) < 0.5 { -1.0 } else { 1.0 };
        let tilt = 0.5 * (u(5) - 0.5);
        let lay = about_z(tilt);
        // The root breaks out near the end of the hollow side.
        let gate = at + lay.mul_vec(v(side * 0.55 * size.x, 0.62 * size.y, 0.002));
        let shell = bean(size * 1.03, 0);
        let mut coat = shell;
        if age > 0.0 {
            // Torn open at the gate.
            let hole = 0.0045 * smooth(0.0, 2.5, age);
            let g = v(side * 0.55 * size.x, 0.62 * size.y, 0.0);
            let rough = |p: V| 1.0 + 0.4 * noise(31 + u64::from(i), p * 700.0, 2);
            let keep = |p: V| (p - g).norm() > hole * rough(p);
            coat.t = coat
                .t
                .iter()
                .copied()
                .filter(|t| keep(coat.v[t[0] as usize]))
                .collect();
        }
        // An empty coat falls in.
        let left = smooth(2.2, 4.0, age);
        coat.map(|p| at + lay.mul_vec(v(p.x, p.y * (1.0 - 0.45 * left), p.z * (1.0 - 0.3 * left))));
        if age > 0.0 {
            let wander = |s: f64| 0.55 * noise(60 + u64::from(i), v(s * 55.0, 0.0, 0.0), 3);
            let room = gate.y - 0.012;
            let long = (0.026 * age).min(1.15 * room);
            let first = side * (0.9 + 0.6 * u(6));
            let path: Vec<V> = root(gate, first, 0.009, long, 0.001, |s| {
                wander(s) * smooth(0.0, 0.02, s)
            })
            .into_iter()
            .map(|p| v(p.x, p.y.max(0.0125), p.z + 0.001))
            .collect();
            let n = path.len();
            let thick = |k: usize| {
                let tip = (n - 1 - k) as f64 * 0.001;
                0.0015
                    * (0.55 + 0.45 * (-(k as f64) / 35.0).exp())
                    * (0.25 + 0.75 * smooth(0.0, 0.003, tip))
            };
            sown.root.add(Surf::tube(&path, 12, thick));
            // Side roots appear about 3 cm behind the tip.
            for j in 0..42u32 {
                let w = |c| rng.uniform_f64(i, 20 + j, c);
                let s = 0.006 + 0.0026 * f64::from(j) + 0.002 * w(0);
                let old = (long - s - 0.028) / 0.026;
                if old <= 0.0 || (s / 0.001) as usize + 1 >= n {
                    continue;
                }
                let from = path[(s / 0.001) as usize];
                let dir = if j % 2 == 0 { 1.0 } else { -1.0 } * (1.25 + 0.3 * (w(1) - 0.5));
                let grown = (0.011 * old * (0.4 + 0.9 * w(2))).min(0.05);
                let sideways: Vec<V> = root(from, dir, 0.05, grown, 0.001, |s| {
                    0.7 * noise(
                        200 + u64::from(j) + 50 * u64::from(i),
                        v(s * 120.0, 0.0, 0.0),
                        3,
                    )
                })
                .into_iter()
                .map(|p| {
                    v(
                        p.x.clamp(-half + 0.012, half - 0.012),
                        p.y.max(0.012),
                        p.z - 0.0004,
                    )
                })
                .collect();
                let m = sideways.len();
                sown.root.add(Surf::tube(&sideways, 7, |k| {
                    0.00036 * (0.35 + 0.65 * smooth(0.0, 6.0, (m - 1 - k) as f64))
                }));
            }
            // Root hairs from 4 to 30 mm behind the tip.
            for j in 0..900u32 {
                let w = |c| rng.uniform_f64(i, 100 + j, c);
                let back = 0.004 + 0.026 * w(0);
                let Some(k) = (n - 1).checked_sub((back / 0.001) as usize) else {
                    continue;
                };
                if k == 0 {
                    continue;
                }
                let t = (path[k] - path[k - 1]).normalized();
                let a = perpendicular(t);
                let (sn, cs) = (2.0 * PI * w(1)).sin_cos();
                let out = a * cs + t.cross(a) * sn;
                let l = 0.0011 * smooth(0.004, 0.012, back) * (0.5 + 0.7 * w(2));
                let p = path[k] + out * (0.8 * thick(k));
                let q = p + out * l + (t * (w(3) - 0.5)) * (0.5 * l);
                sown.hair
                    .add(Surf::tube(&[p, (p + q) * 0.5, q], 3, |_| 1.1e-5));
            }
        }
        // The stem below the seed leaves pushes up with its tip hooked, and lets go in the light.
        let long = 0.024 * (age - 1.3).max(0.0);
        let long = 0.115 * (1.0 - (-long / 0.115).exp());
        let depth = top - gate.y;
        // Age at which the top of the hook breaks the surface.
        let out = 1.3 - 0.115 / 0.024 * (1.0 - (depth + 0.004) / 0.115).ln();
        let lit = (age - out).max(0.0);
        if age > 1.3 && lit <= 0.0 {
            bumps.push((gate.x, (long / depth).min(1.0)));
        } else if lit > 0.0 {
            bumps.push((gate.x, 1.0));
        }
        let hook = (1.57 + 1.2 * smooth(0.0, 0.03, long)) * (1.0 - 0.96 * smooth(0.1, 1.7, lit));
        // The hooked end carries the seed on the side of the middle of the bean.
        let lean = |s: f64| {
            0.16 * noise(400 + u64::from(i), v(s * 30.0, 0.0, 0.0), 2) * smooth(0.0, 0.03, s)
        };
        let steps = 60;
        let ds = long / f64::from(steps);
        let mut p = gate;
        let mut stem = vec![p];
        let mut a = hook * smooth(0.016, 0.0, long);
        for k in 0..steps {
            let s = (f64::from(k) + 0.5) * ds;
            a = hook * smooth(0.016, 0.0, long - s);
            let w = -side * a + lean(s);
            p = p + v(w.sin(), w.cos(), 0.0) * ds;
            stem.push(p);
        }
        a = if long > 0.0 { a } else { hook };
        let head = -side * a;
        if long > 1e-4 {
            sown.stem
                .add(Surf::tube(&stem, 14, |k| 0.0022 - 0.0004 * k as f64 / 60.0));
        }
        // Seed leaves: two halves that hang on the end of the stem.
        let ahead = v(head.sin(), head.cos(), 0.0);
        let spread = 0.95 * smooth(0.5, 2.4, lit);
        let shrink = 1.0 - 0.18 * smooth(2.0, 5.0, lit);
        let at_rest = smooth(0.004, 0.0, long);
        let hang = about_z(-head - side * PI / 2.0 * 0.0);
        let mut pair = Surf::default();
        for part in [-1, 1] {
            let mut half = bean(size * (0.965 * shrink), part);
            // Long axis along `y`, foot at the origin, faces apart.
            half.map(|p| {
                let q = v(
                    side * -p.y,
                    p.x * -side * side.signum() + size.x * 0.55,
                    p.z,
                );
                hang.mul_vec(
                    about_x(f64::from(part) * spread)
                        .mul_vec(q + v(0.0, 0.0, 0.0002 * f64::from(part))),
                )
            });
            let end = stem[stem.len() - 1];
            half.map(|p| end + p);
            // Before the stem moves, the halves fill the coat.
            let mut rest = bean(size * 0.965, part);
            rest.map(|p| at + lay.mul_vec(p));
            half.v
                .iter_mut()
                .zip(&rest.v)
                .for_each(|(p, q)| *p = *p + (*q - *p) * at_rest);
            pair.add(half);
        }
        lobes.push((pair, smooth(0.0, 2.2, lit)));
        // First true leaves on a short stem of their own.
        let grown = (lit - 1.2).max(0.0);
        if grown > 0.0 {
            let up = 0.05 * (1.0 - (-grown / 2.2).exp());
            let from = stem[stem.len() - 1];
            let dir = (ahead + v(0.0, 0.8, 0.0)).normalized();
            let line: Vec<V> = (0..=10)
                .map(|k| from + dir * (up * f64::from(k) / 10.0))
                .collect();
            sown.stem.add(Surf::tube(&line, 10, |_| 0.001));
            let size = 0.055 * (1.0 - (-grown / 2.4).exp());
            let open = smooth(0.2, 2.6, grown);
            let spin = 0.5 + 0.9 * (u(7) - 0.5);
            for k in 0..2u32 {
                let turn = turned(spin + PI * f64::from(k));
                let down = about_x(0.25 + 0.95 * open);
                let stalk = 0.012 * smooth(0.0, 3.0, grown);
                let base = line[10] + turn.mul_vec(down.mul_vec(v(0.0, stalk, 0.0)));
                sown.stem.add(Surf::tube(
                    &[line[10], (line[10] + base) * 0.5, base],
                    8,
                    |_| 0.0006,
                ));
                let mut l = heart(size, open, 500 + u64::from(k) + 7 * u64::from(i));
                l.map(|p| base + turn.mul_vec(down.mul_vec(v(p.x, p.y, -p.z))));
                sown.leaf.add(l);
            }
        }
        sown.coat.add(coat);
    }
    // Soil behind the glass, which is taken off for the picture: its face is what the glass pressed flat.
    let ridge = |x: f64, z: f64| {
        let lift: f64 = bumps
            .iter()
            .map(|(b, k)| {
                0.006 * k.powi(4) * (-((x - b) / 0.011).powi(2) - (z / 0.014).powi(2)).exp()
            })
            .sum();
        top + lift + 0.005 * noise(5, v(x, 0.0, z) * 45.0, 4)
    };
    let mut soil = Surf::grid(300, 200, false, |a, b| {
        let x = half * (2.0 * a - 1.0);
        let y = 0.01 + (ridge(x, 0.0) - 0.011) * b;
        // Gaps between the crumbs.
        let gap = noise(6, v(x, y, 0.0) * 130.0, 3);
        v(
            x,
            y,
            -0.0065 * smooth(0.12, 0.45, gap) - 0.002 * smooth(0.985, 1.0, b),
        )
    });
    soil.add(Surf::grid(260, 60, false, |a, b| {
        let (x, z) = (half * (2.0 * a - 1.0), -0.002 - (deep - 0.002) * b);
        v(x, ridge(x, z) - 0.001 * smooth(0.06, 0.0, b), z)
    }));
    let moist = cx.get("moisture");
    let mut out = vec![soil.round(stuff::soil(moist, 31)?)?];
    // Loose crumbs and small stones on the face and the top.
    let kinds: Vec<Arc<Mesh>> = (0..6u32)
        .map(|k| {
            let ball = echo_light::geometry::icosphere(1.0, 2).map_err(|e| format!("{e:?}"))?;
            let mut s = Surf {
                v: ball.vertices,
                t: ball.triangles,
            };
            s.map(|p| p * (1.0 + 0.45 * noise(800 + u64::from(k), p * 1.4, 3)));
            shared(s, true)
        })
        .collect::<Result<_, _>>()?;
    let crumbs = |set: u32, n: u32, small: f64, large: f64| -> Vec<HerdCopy> {
        (0..n)
            .map(|j| {
                let w = |c| rng.uniform_f64(j, set, c);
                let x = (half - 0.003) * (2.0 * w(0) - 1.0);
                let size = small + (large - small) * w(1).powi(4);
                let position = if w(2) < 0.72 {
                    v(x, 0.014 + (top - 0.018) * w(3), -0.55 * size)
                } else {
                    let z = -(deep - 0.004) * w(3);
                    v(x, ridge(x, z) + 0.3 * size, z)
                };
                HerdCopy {
                    mesh: (6.0 * w(4)) as u32,
                    rotation: upright(v(w(5) - 0.5, w(6) - 0.5, w(7) - 0.5), 2.0 * PI * w(8)),
                    scale: size,
                    position,
                }
            })
            .collect()
    };
    out.push(herd(
        kinds.clone(),
        crumbs(900, 9000, 0.0005, 0.0032),
        stuff::soil(moist, 32)?,
    ));
    out.push(herd(
        kinds,
        crumbs(901, 260, 0.0005, 0.0036),
        stuff::stone("rock_limestone", 33)?,
    ));
    // On a garden table, in the light of the day.
    let lawn = crate::find("meadow")
        .ok_or("no meadow")?
        .build(cx.params, &[("height".into(), 14.0)], 0.0)?
        .placed(&crate::Placement {
            position: v(0.0, -0.75, 0.0),
            ..crate::Placement::default()
        })?;
    out.extend(lawn.primitives);
    let (planks, laid) = boards(
        &rng,
        950,
        ([-0.8, -0.42], [0.75, 0.3]),
        0.0,
        (0.09, 2.0, 0.028),
    )?;
    out.push(herd(
        planks,
        laid,
        stuff::wood([0.34, 0.27, 0.2], [0.17, 0.125, 0.085], 0.05, 35)?,
    ));
    // Box of thin pine boards.
    let t = 0.011;
    let high = top + 0.012;
    let front = 0.004;
    for (a, b) in [
        (v(-half - t, 0.0, -deep - t), v(half + t, t, front)),
        (v(-half - t, t, -deep), v(-half, high, front)),
        (v(half, t, -deep), v(half + t, high, front)),
        (v(-half - t, t, -deep - t), v(half + t, high, -deep)),
    ] {
        out.push(Surf::block(a, b, 0.0012).with(stuff::pine(0.15, 34)?)?);
    }
    out.push(sown.coat.round(coat_of_bean()?)?);
    let more = |s: Surf, m: Material, out: &mut Vec<Primitive>| -> Result<(), String> {
        if !s.t.is_empty() {
            out.push(s.round(m)?);
        }
        Ok(())
    };
    let white = stuff::leaf(
        &[[0.5, 0.43, 0.3], [0.68, 0.62, 0.47], [0.76, 0.72, 0.6]],
        41,
    )?;
    more(sown.root, white, &mut out)?;
    more(
        sown.hair,
        crate::surfaces::matte([0.8, 0.77, 0.7]),
        &mut out,
    )?;
    // Without light the stem stays white.
    let (mut below, mut above) = (sown.stem.clone(), sown.stem);
    let high = |s: &Surf, t: &[u32; 3]| s.v[t[0] as usize].y > top;
    below.t = below
        .t
        .iter()
        .copied()
        .filter(|t| !high(&below, t))
        .collect();
    above.t = above
        .t
        .iter()
        .copied()
        .filter(|t| high(&above, t))
        .collect();
    let pale = [[0.5, 0.46, 0.3], [0.66, 0.63, 0.45], [0.62, 0.5, 0.4]];
    more(below, stuff::leaf(&pale, 48)?, &mut out)?;
    let green = [[0.3, 0.38, 0.12], [0.42, 0.5, 0.2], [0.42, 0.36, 0.2]];
    more(above, stuff::leaf(&green, 42)?, &mut out)?;
    let young = Pigments {
        chlorophyll: 0.55,
        carotenoid: 0.22,
        anthocyanin: 0.0,
        brown: 0.0,
    };
    more(
        sown.leaf,
        blade(young, [0.004; 3], 5e-5, 0.32, 43)?,
        &mut out,
    )?;
    for (lobe, green) in lobes {
        // Cream in the dark; the seed leaves make chlorophyll in the light.
        let p = Pigments {
            chlorophyll: 0.4 * green,
            carotenoid: 0.03 + 0.12 * green,
            anthocyanin: 0.0,
            brown: 0.05,
        };
        more(lobe, blade(p, [0.003; 3], 3e-5, 0.35, 44)?, &mut out)?;
    }
    Ok(out.into())
}

/// Dark red, shiny coat of a kidney bean (colour representative, unverified).
fn coat_of_bean() -> Result<Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance([0.09, 0.02, 0.013]),
            rgb::reflectance([0.23, 0.05, 0.03]),
            rgb::reflectance([0.4, 0.13, 0.075]),
        ],
        tone: grain(0.45, (0.0, 1.0), vec![fractal([0.004; 3], 4, 0.35, 45)]),
        index: 1.5,
        alpha: grain(0.2, (0.1, 0.5), vec![fractal([0.004; 3], 3, 0.08, 46)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.002; 3], 3, 2.0e-5, 47)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

// ---------------------------------------------------------------------------------------------------------
// Autumn

/// Length of the day in hours at the latitude `lat` (°) on day `n` of the year (Cooper's declination). The
/// day lasts while the middle of the Sun is above `horizon` (°; −0.833 with refraction and its radius).
fn day_length(lat: f64, n: f64, horizon: f64) -> f64 {
    let d = 23.4393f64.to_radians() * (2.0 * PI * (284.0 + n) / 365.0).sin();
    sun_hours(lat.to_radians(), d, horizon.to_radians())
}

/// The same from the latitude and the declination, rad.
fn sun_hours(lat: f64, d: f64, horizon: f64) -> f64 {
    let c = (horizon.sin() - lat.sin() * d.sin()) / (lat.cos() * d.cos());
    24.0 / PI * c.clamp(-1.0, 1.0).acos()
}

/// Day of the year on which half of the green is gone: cold sums up as `(28.5 − T)²` from the day that is
/// shorter than 14.5 h, until it reaches 8268 (form of Delpierre et al. 2009, *Agric. For. Meteorol.* 149,
/// 938, for oaks; numbers from memory, unverified). The year has a sine of temperature, warmest on day 215.
fn turning_day(lat: f64, mean: f64, swing: f64) -> f64 {
    let mut sum = 0.0;
    for n in 172..500 {
        let t = mean + swing * (2.0 * PI * (f64::from(n) - 215.0) / 365.0).cos();
        if day_length(lat, f64::from(n), -0.833) < 14.5 {
            sum += (28.5 - t).max(0.0).powi(2);
        }
        if sum >= 8268.0 {
            return f64::from(n);
        }
    }
    500.0
}

/// Days from the start of the change until a leaf falls: mean and spread (unverified).
const HOLD: (f64, f64) = (25.0, 6.0);

/// Leaf of a Japanese maple, `y` from the stalk to the tip, 1 long, lying about in the plane `x`, `y`.
fn maple(curl: f64, seed: u64) -> Surf {
    let lobes = [(0.0, 1.0), (0.62, 0.9), (1.2, 0.68), (1.8, 0.4)];
    let mut rim: Vec<(f64, f64)> = Vec::new();
    for side in [-1.0, 1.0] {
        for (k, &(a, l)) in lobes.iter().enumerate() {
            for (d, r) in [(-0.09, 0.62), (0.0, 1.0), (0.09, 0.62)] {
                if k > 0 || side > 0.0 {
                    rim.push((side * (a + d), l * r));
                }
            }
            if k + 1 < lobes.len() {
                let (b, m) = lobes[k + 1];
                rim.push((side * 0.5 * (a + b), 0.36 * l.min(m) + 0.02));
            }
        }
    }
    rim.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut s = Surf::default();
    let rings = 4;
    s.v.push(v(0.0, 0.0, 0.0));
    for j in 1..=rings {
        let t = f64::from(j) / f64::from(rings);
        for &(a, r) in &rim {
            let (x, y) = (r * t * a.sin(), r * t * a.cos());
            let q = x.hypot(y);
            let z = curl * q * q + 0.12 * noise(seed, v(x, y, 0.0) * 2.4, 2) * q;
            s.v.push(v(x, y, z));
        }
    }
    let n = rim.len() as u32;
    for i in 0..n - 1 {
        s.push(0, 2 + i, 1 + i);
        for j in 0..rings as u32 - 1 {
            let (a, b) = (1 + j * n + i, 1 + (j + 1) * n + i);
            s.push(a, a + 1, b + 1);
            s.push(a, b + 1, b);
        }
    }
    let stalk: Vec<V> = (0..=4)
        .map(|k| v(0.0, -0.13 * f64::from(k), 0.05 * f64::from(k)))
        .collect();
    s.add(Surf::tube(&stalk, 3, |_| 0.012));
    s
}

fn meshes(p: &Primitive) -> Result<&[Arc<Mesh>], String> {
    match &p.shape {
        PrimitiveShape::Many(h) => Ok(h.meshes()),
        PrimitiveShape::Mesh(m) => Ok(std::slice::from_ref(m)),
        PrimitiveShape::Analytic(_) => Err("no mesh".into()),
    }
}

/// Width of the maples against the entry `tree`.
const BROAD: f64 = 1.45;

/// Maples that turn alike.
struct Sort {
    /// Days by which it is ahead of the mean.
    early: f64,
    /// Anthocyanin that it makes, against the mean maple.
    red: f64,
    /// Places `x`, `z` (m), sizes and turns.
    trees: &'static [([f64; 2], f64, f64)],
}

/// Trees differ by their genes: fixed numbers for a red, a yellow and a late one.
const SORTS: [Sort; 3] = [
    Sort {
        early: 7.0,
        red: 1.15,
        trees: &[
            ([-4.6, -2.4], 0.85, 2.1),
            ([-2.4, 9.4], 1.0, 0.4),
            ([7.4, -7.0], 1.0, 4.0),
            ([-12.0, -9.0], 1.1, 5.2),
            ([-2.5, -17.0], 1.2, 0.9),
            ([15.0, -15.0], 1.2, 2.5),
        ],
    },
    Sort {
        early: 8.0,
        red: 0.06,
        trees: &[
            ([-0.4, -6.4], 0.95, 1.1),
            ([-7.5, -13.0], 1.1, 0.2),
            ([12.5, -10.0], 1.0, 3.0),
            ([4.5, -20.0], 1.3, 4.4),
        ],
    },
    Sort {
        early: 2.0,
        red: 0.5,
        trees: &[
            ([2.7, 1.2], 1.0, 0.0),
            ([3.0, -12.5], 1.1, 2.6),
            ([-16.0, -17.0], 1.2, 1.2),
        ],
    },
];

/// Fate of one leaf.
#[derive(Debug, Clone, Copy)]
struct Fate {
    /// Days since it began to turn (negative: not yet).
    age: f64,
    /// Days since it fell (negative: still on the tree).
    down: f64,
    /// Sunlight that it had, 0 to 1.
    light: f64,
}

fn autumn_leaves(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xFA11);
    let today = 305.0 + cx.time / DAY;
    let loss = cx.si("bio.plants_animals.chlorophyll_loss")?;
    // The green began to go one half-life earlier.
    let turn = turning_day(cx.get("latitude"), cx.get("mean"), cx.get("swing"))
        - std::f64::consts::LN_2 / (loss * DAY);
    let high = cx.get("height");
    let given = |list: &[(&str, f64)]| -> Vec<(String, f64)> {
        list.iter().map(|(k, x)| ((*k).to_string(), *x)).collect()
    };
    let entry = |id: &str| crate::find(id).ok_or_else(|| format!("no entry {id}"));
    let tree = entry("tree")?.build(
        cx.params,
        &given(&[
            ("height", high),
            ("leaves", 0.5 * cx.get("leaves")),
            ("seed", seed as f64),
        ]),
        0.0,
    )?;
    let lawn = entry("meadow")?.build(cx.params, &given(&[("height", 5.0)]), 0.0)?;
    let [wood, crown] = &tree.primitives[..] else {
        return Err("the tree has changed".into());
    };
    // Maples in the open are about as wide as high; that tree is narrower.
    let broad = |p: V| v(BROAD * p.x, p.y, BROAD * p.z);
    let green = meshes(crown)?[0].clone();
    let crown = green.mesh();
    let wood = {
        let m = meshes(wood)?[0].mesh();
        let s = Surf {
            v: m.vertices.iter().map(|&p| broad(p)).collect(),
            t: m.triangles.clone(),
        };
        shared(s, true)?
    };
    // Each leaf of that tree has five corners and four faces.
    let blades = crown.vertices.len() / 5 * 2;
    // Leaves sit on twigs that are too thin to draw, in layers around the shoots of that tree.
    let spot = |i: usize| {
        let u = |k| rng.uniform_f64(i as u32, 2, k);
        let (s, c) = (2.0 * PI * u(0)).sin_cos();
        let r = 0.045 * high * u(1).sqrt();
        broad(crown.vertices[5 * (i / 2) + 2]) + v(r * c, 0.012 * high * (u(2) - 0.5), r * s)
    };
    let leaf = 0.085;
    let middle = v(0.0, 0.62 * high, 0.0);
    let fate = |i: usize, sort: &Sort| {
        let p = spot(i);
        let u = |k| rng.uniform_f64(i as u32, 0, k);
        // Sun reaches the top and the outside.
        let q = p - middle;
        let out = v(q.x / (0.31 * BROAD), q.y / 0.38, q.z / (0.31 * BROAD)).norm() / high;
        let light = (smooth(0.45, 1.05, out) * (0.65 + 0.35 * smooth(-0.3, 0.3, q.y / high))
            + 0.2 * noise(seed + 70, p * (4.0 / high), 2))
        .clamp(0.0, 1.0);
        // Whole branches turn together; leaves in the sun and the cold go first.
        let early = sort.early
            + 7.0 * noise(seed + 71, p * (3.2 / high), 2)
            + 5.0 * (light - 0.5)
            + 2.5 * bell(u(0), u(1));
        let age = today - (turn - early);
        Fate {
            age,
            down: age - (HOLD.0 + HOLD.1 * bell(u(2), u(3))),
            light,
        }
    };
    let (ages, reds) = (7usize, 3usize);
    let step = 5.0;
    let kind = |f: &Fate, still: f64| {
        let a = (still / step).clamp(0.0, ages as f64 - 1.0).round() as usize;
        a * reds + ((f.light * reds as f64) as usize).min(reds - 1)
    };
    let paint = |k: usize, brown: f64, red: f64| Pigments {
        brown,
        ..Pigments::autumn(
            (k / reds) as f64 * step,
            loss,
            1.7 * red * ((k % reds) as f64 + 0.35) / (reds as f64 - 0.65),
        )
    };
    // Fallen leaves by colour and by how brown they have become.
    let browns = 3usize;
    let ground = level(&lawn)?;
    let shapes: Vec<Arc<Mesh>> = (0..6u32)
        .map(|k| shared(maple(-0.35 + 0.16 * f64::from(k), 90 + u64::from(k)), true))
        .collect::<Result<_, _>>()?;
    let mut out = lawn;
    let mut trunks = Vec::new();
    for (n, sort) in SORTS.iter().enumerate() {
        let stand: Vec<HerdCopy> = sort
            .trees
            .iter()
            .map(|&([x, z], scale, spin)| HerdCopy {
                mesh: 0,
                rotation: turned(spin),
                scale,
                position: v(x, ground(x, z), z),
            })
            .collect();
        let mut on: Vec<Surf> = vec![Surf::default(); ages * reds];
        let mut off: Vec<Vec<HerdCopy>> = vec![Vec::new(); 3 * reds * browns];
        for i in 0..blades {
            let f = fate(i, sort);
            let p = spot(i);
            if f.down < 0.0 {
                let u = |k| rng.uniform_f64(i as u32, 3, k);
                let s = &mut on[kind(&f, f.age)];
                let b = s.v.len() as u32;
                // Turned to the sky, more or less, the tips hanging.
                let turn = upright(
                    v(2.2 * (u(0) - 0.5), 1.0, 2.2 * (u(1) - 0.5)),
                    2.0 * PI * u(2),
                );
                let l = leaf * (0.7 + 0.6 * u(3));
                // Five lobes around the stalk, folded a little along the middle.
                let rim: [(f64, f64); 11] = [
                    (-2.0, 0.42),
                    (-1.5, 0.22),
                    (-1.05, 0.8),
                    (-0.7, 0.3),
                    (-0.25, 0.42),
                    (0.0, 1.0),
                    (0.25, 0.42),
                    (0.7, 0.3),
                    (1.05, 0.8),
                    (1.5, 0.22),
                    (2.0, 0.42),
                ];
                s.v.push(p);
                s.v.extend(rim.map(|(a, r)| {
                    let (x, z) = (r * a.sin(), r * a.cos());
                    p + turn.mul_vec(v(x, 0.18 * x.abs() - 0.4 * r * r, z)) * l
                }));
                s.t.extend((1..11).map(|k| [b, b + k, b + k + 1]));
                continue;
            }
            let old = ((f.down / 7.0) as usize).min(browns - 1);
            let colour = (((f.age - f.down) / step - 2.0).round().clamp(0.0, 2.0)) as usize;
            let red = ((f.light * reds as f64) as usize).min(reds - 1);
            // The mesh lies in x, y: its face `z` goes up.
            let flat = Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]);
            let herd = &mut off[(old * 3 + colour) * reds + red];
            for (k, (at, scale, spin)) in sort.trees.iter().enumerate() {
                // Far away every third leaf is enough.
                if at[1] < -11.0 && i % 3 != 0 {
                    continue;
                }
                let u = |j| rng.uniform_f64(i as u32, 10 + k as u32, j);
                // Sinks at about 1 m/s and drifts with weak gusts, mostly to the right: far less often
                // than near.
                let gust = -0.25 * p.y * (1.0 - u(0)).ln();
                let (sn, cs) = (2.0 * PI * u(1)).sin_cos();
                let stray = -0.3 * p.y * (1.0 - u(2)).ln();
                let up = v(1.1 * (u(5) - 0.5), 0.9, 1.1 * (u(6) - 0.5));
                let q = turned(*spin).mul_vec(p) * *scale;
                let (x, z) = (q.x + at[0] + gust + stray * cs, q.z + at[1] + stray * sn);
                // Lies on the blades of the lawn or between them.
                herd.push(HerdCopy {
                    mesh: (6.0 * u(7)) as u32,
                    rotation: upright(up, 2.0 * PI * u(8)) * flat,
                    scale: leaf * (0.7 + 0.6 * u(4)),
                    position: v(x, ground(x, z) + 0.012 + 0.03 * u(3), z),
                });
            }
        }
        for (k, s) in on.into_iter().enumerate() {
            if !s.t.is_empty() {
                let seed = 60 + 7 * (k + 40 * n) as u32;
                let m = blade(paint(k, 0.0, sort.red), [0.05; 3], 1.0e-4, 0.4, seed)?;
                out.primitives
                    .push(herd(vec![shared(s, false)?], stand.clone(), m));
            }
        }
        for (k, copies) in off.into_iter().enumerate() {
            if copies.is_empty() {
                continue;
            }
            let (old, colour, red) = (k / reds / 3, k / reds % 3, k % reds);
            let p = paint((colour + 2) * reds + red, [0.05, 0.35, 1.1][old], sort.red);
            // Patterns of a copy are in units of the leaf.
            let m = blade(p, [0.4; 3], 4.0e-3, 0.45, 1000 + 7 * (k + 40 * n) as u32)?;
            out.primitives.push(herd(shapes.clone(), copies, m));
        }
        trunks.extend(stand);
    }
    out.primitives
        .push(herd(vec![wood], trunks, stuff::bark(51)?));
    // Evergreen trees at the edge of the park: that tree with its own leaves.
    let edge: Vec<HerdCopy> = (0..90u32)
        .map(|k| {
            let u = |j| rng.uniform_f64(k, 40, j);
            let a = PI * (1.02 + 0.96 * (f64::from(k) + 0.8 * u(0)) / 90.0);
            let r = 27.0 + 16.0 * u(1);
            let (x, z) = (r * a.cos(), r * a.sin());
            HerdCopy {
                mesh: 0,
                rotation: turned(2.0 * PI * u(2)),
                scale: (1.6 + 0.9 * u(3)) * 7.0 / high,
                // The lowest boughs reach the ground.
                position: v(x, ground(x, z) - 3.0 - 0.8 * u(4), z),
            }
        })
        .collect();
    out.primitives
        .push(herd(vec![green], edge, stuff::foliage(53)?));
    Ok(out)
}

/// Height of the ground of the meadow, read from its mesh: rings of 360 points from far to near.
fn level(lawn: &Parts) -> Result<impl Fn(f64, f64) -> f64 + use<>, String> {
    let land = meshes(&lawn.primitives[0])?[0].clone();
    let n = 360;
    let rings = land.mesh().vertices.len() / n - 1;
    let radius = |j: usize| {
        let p = land.mesh().vertices[j * n];
        p.x.hypot(p.z)
    };
    let (far, second) = (radius(0), radius(1));
    let fall = (second / far).ln();
    Ok(move |x: f64, z: f64| {
        let r = x.hypot(z).max(0.05);
        let j = ((r / far).ln() / fall).clamp(0.0, rings as f64 - 1.001);
        let a = (-z).atan2(x).rem_euclid(2.0 * PI) / (2.0 * PI) * n as f64;
        let (j0, a0) = (j as usize, a as usize);
        let (s, t) = (j - j0 as f64, a - a0 as f64);
        let y = |j: usize, a: usize| land.mesh().vertices[j * n + a % n].y;
        (y(j0, a0) * (1.0 - t) + y(j0, a0 + 1) * t) * (1.0 - s)
            + (y(j0 + 1, a0) * (1.0 - t) + y(j0 + 1, a0 + 1) * t) * s
    })
}

// ---------------------------------------------------------------------------------------------------------

/// Flower.
pub(crate) const OPENING_FLOWER: Phenomenon = Phenomenon {
    id: "opening_flower",
    label: "開いていくチューリップ",
    group: Group::Life,
    terms: &["PH-14-065"],
    about: "気温の積算（基準 5 ℃ を超えた分の日ごとの和）が進むと、緑のつぼみが伸び、葉緑素が減って赤い色素が増える。花びらは、内側の面が外側よりよく伸びた分だけ反り返る（二層の板の曲げ）。昼の気温が低いと開かない。毎日の昼の姿だけを見せ、夜に閉じる動きは省く。花びらの幅と縁の波、茎と葉は決まった形と乱数。積算と伸びの値は文献と照合していない",
    inputs: &[
        input("mean", "一日の平均気温", "℃", 13.0, 0.0, 25.0),
        input("noon", "昼の気温", "℃", 18.0, 0.0, 30.0),
        input("count", "本数", "1", 43.0, 1.0, 60.0),
        SEED,
    ],
    duration: Some(16.0 * DAY),
    view: View::new(
        // A long lens from a metre away, so that the bed behind is out of focus.
        [0.1, 0.46, 1.03],
        [0.03, 0.36, 0.0],
        8.6,
        Light::Bare(48.0, 140.0),
    ),
    build: opening_flower,
};

/// Seeds.
pub(crate) const GERMINATION: Phenomenon = Phenomenon {
    id: "germination",
    label: "土の中で芽を出す豆",
    group: Group::Life,
    terms: &["PH-14-064", "PH-14-059"],
    about: "庭の机に置いた、前のガラスを外した箱の、土の断面。豆は水を吸って膨らみ（球への拡散）、限界の温度を超えた分の積算が豆ごとのしきい値に届くと根を出す。根は重力の向きへ曲がりながら伸び、茎は先を曲げたまま土を押し上げ、光に当たるとまっすぐになって子葉が緑になり、本葉が開く。豆の向き、しきい値のばらつき、根のうねりは乱数。伸びる速さは代表値（未照合）",
    inputs: &[
        input("temperature", "土の平均の温度", "℃", 22.0, 5.0, 32.0),
        input("need", "発芽に要る温度の積算", "℃·日", 60.0, 10.0, 200.0),
        input(
            "uptake",
            "豆の中の水の拡散係数",
            "10⁻¹¹ m²/s",
            3.0,
            0.1,
            50.0,
        ),
        input("moisture", "土の湿り", "1", 0.55, 0.0, 1.0),
        input("count", "豆の数", "1", 3.0, 1.0, 5.0),
        SEED,
    ],
    duration: Some(16.0 * DAY),
    view: View::new(
        [0.06, 0.25, 0.43],
        [0.0, 0.142, 0.0],
        35.0,
        Light::Bare(40.0, 125.0),
    ),
    build: germination,
};

/// Autumn.
pub(crate) const AUTUMN_LEAVES: Phenomenon = Phenomenon {
    id: "autumn_leaves",
    label: "紅葉と落ち葉",
    group: Group::Life,
    terms: &["PH-14-065"],
    about: "11 月 1 日からの 76 日間。昼の長さ（緯度と日付）が 14.5 時間を切ってからの寒さの積算で、色づき始める日が決まる。葉緑素が減って黄色の色素が見え、日のよく当たる葉ほど赤い色素が増える。色は色素の吸収から計算する。色づいた葉はやがて落ち、地面で茶色になる。赤くなる木、黄色い木、遅い木の三種類で、赤い色素の作りやすさと日のずれは決めた値。木の形はどれも同じ木の写しで、葉をつける細い小枝は描かない。奥は常緑の木。葉ごとの日のずれ、落ちるまでの日数、風で流れる距離は乱数。寒さの積算の式の値は文献と照合していない",
    inputs: &[
        input("latitude", "緯度", "°", 35.0, 20.0, 60.0),
        input("mean", "年の平均気温", "℃", 16.0, 0.0, 25.0),
        input("swing", "夏と平均の気温の差", "℃", 12.0, 0.0, 25.0),
        input("height", "木の高さ", "m", 7.0, 2.0, 20.0),
        input("leaves", "一本の葉の数", "枚", 54_000.0, 1000.0, 60_000.0),
        SEED,
    ],
    duration: Some(76.0 * DAY),
    view: View::new(
        [-0.4, 1.5, 7.8],
        [-0.4, 1.5, 0.0],
        44.0,
        Light::Bare(46.0, 128.0),
    ),
    build: autumn_leaves,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Summer solstice at 35° N with the edge of the day at 0°: `24/π · acos(−tan φ tan ε)`.
    #[test]
    fn days_have_their_length() {
        assert!((day_length(35.0, 172.0, 0.0) - 14.356).abs() < 0.01);
        // At the equinox day and night are even, everywhere.
        for lat in [0.0, 35.0, 60.0] {
            assert!((sun_hours(f64::to_radians(lat), 0.0, 0.0) - 12.0).abs() < 1e-9);
        }
        assert_eq!(day_length(80.0, 172.0, -0.833), 24.0);
        assert_eq!(day_length(80.0, 355.0, -0.833), 0.0);
    }

    /// Maples colour in Kyoto from the middle of November to early December and in Sapporo in the second
    /// half of October (observations of the season; from memory, unverified).
    #[test]
    fn leaves_turn_when_they_are_seen_to() {
        let kyoto = turning_day(35.0, 16.0, 12.0);
        assert!((319.0..342.0).contains(&kyoto), "{kyoto}");
        let sapporo = turning_day(43.0, 9.0, 13.5);
        assert!((283.0..309.0).contains(&sapporo), "{sapporo}");
    }

    /// Red over green (650 and 550 nm) of leaves: about one half in summer, several times one in red leaves.
    #[test]
    fn pigments_give_the_colours_of_leaves() {
        let ratio = |p: Pigments| p.reflectance(650.0) / p.reflectance(550.0);
        assert!((0.25..0.75).contains(&ratio(Pigments::autumn(0.0, 1.5e-6, 1.0))));
        assert!(ratio(Pigments::autumn(40.0, 1.5e-6, 1.0)) > 2.5);
        // Without light there is no anthocyanin and the leaf is yellow. Ginkgo in autumn is about
        // (235, 190, 50) in sRGB (from memory, unverified): 1.6 times as much red as green in linear values,
        // and little blue. A leaf that still is a little greener lies between 1 and that.
        let yellow = Pigments::autumn(40.0, 1.5e-6, 0.0);
        assert!((1.0..1.6).contains(&ratio(yellow)), "{}", ratio(yellow));
        assert!(yellow.reflectance(450.0) < 0.4 * yellow.reflectance(600.0));
    }

    /// Two halves of the thickness `h/2` whose lengths differ by `excess` between their middles, a distance
    /// of `h/2` apart, would lie on circles with the curvature `2 excess/h`; the stretching that is left in
    /// each half takes a quarter off. The length of the midrib does not change.
    #[test]
    fn tepals_bend_like_two_layers() {
        assert!((bilayer(0.01, 1e-3) - 0.75 * 2.0 * 0.01 / 1e-3).abs() < 1e-9);
        let n = 400;
        let tip = |open: f64| midrib(0.07, open, n)[n].2;
        assert!((tip(0.0) - tip(12.0) - 12.0 * 0.07).abs() < 1e-9);
        let long: f64 = midrib(0.07, 12.0, n)
            .windows(2)
            .map(|w| (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1))
            .sum();
        assert!((long - 0.07).abs() < 1e-9);
        // Cold noon: the flower stays shut.
        assert_eq!(bloom(3.0, 5.0).opening, 0.0);
    }

    /// Half of the water after `0.0305 a²/D` (Crank).
    #[test]
    fn seeds_drink_by_diffusion() {
        let (a, d) = (1e-3, 1e-10);
        assert!((imbibed(0.030_54 * a * a / d, a, d) - 0.5).abs() < 2e-3);
        // Early uptake goes as 6 √(D t / π a²).
        let t = 1e-4 * a * a / d;
        assert!((imbibed(t, a, d) / (6.0 * (1e-4 / PI).sqrt() - 3e-4) - 1.0).abs() < 0.01);
    }

    /// 60 °C d at 12 °C above the limit are five days.
    #[test]
    fn warmth_sets_the_day_of_germination() {
        assert!((days_to(60.0, 16.0, 4.0) - 5.0).abs() < 0.15);
    }

    /// `tan(a/2)` falls as `exp(−s/reach)`: the depth follows from it.
    #[test]
    fn roots_turn_down() {
        let (a0, reach, long) = (1.4f64, 0.01, 0.03);
        let path = root(v(0.0, 0.0, 0.0), a0, reach, long, 1e-4, |_| 0.0);
        let n = path.len();
        let d = (path[n - 1] - path[n - 2]).normalized();
        let a = 2.0 * ((0.5 * a0).tan() * (-long / reach).exp()).atan();
        assert!((d.x.asin() - a).abs() < 2e-3, "{} {a}", d.x.asin());
        // ∫ sin a ds = reach (a0 − a).
        assert!((path[n - 1].x - reach * (a0 - a)).abs() < 1e-5);
    }
}
