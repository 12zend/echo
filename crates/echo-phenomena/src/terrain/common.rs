//! Parts that the landscapes share: ground that is fine near the eye, rocks, conifers, houses, water,
//! ash and dust.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_light::geometry::{HerdCopy, Mesh, TriangleMesh, icosphere};
use echo_light::integrator::extended::Volume;
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::{Material, Primitive};
use echo_light::volume::heterogeneous::Lattice;
use echo_optmat::ocean::water_body::WaterBody;
use rayon::prelude::*;

use crate::fields::cloud;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::stuff::{self, Kit, fractal, grain, term};
use crate::{Cx, phases, rgb};

pub(super) const YEAR: f64 = 3.155_76e7;

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn gravity(cx: &Cx) -> Result<f64, String> {
    cx.si("env.planet.surface_gravity")
}

/// Smooth step from 0 at `a` to 1 at `b`.
pub(super) fn step(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Rounded lumps with sharp creases between them, 0 to about 1: the outline of a cloud that mixes with
/// the air around it.
pub(super) fn billow(seed: u64, p: V, octaves: u32) -> f64 {
    let (mut sum, mut a, mut q, mut total) = (0.0, 1.0, p, 0.0);
    for o in 0..octaves {
        sum += a * noise(seed + 31 * u64::from(o), q, 1).abs();
        total += a;
        a *= 0.55;
        q = q * 2.07 + v(3.7, 11.1, 5.9);
    }
    2.0 * sum / total
}

/// Ground around `eye`, out to `far` metres from it. Cells grow with the distance, from `near`, and three
/// quarters of them lie within 45° of the direction to `target`.
pub(super) fn vista(
    (eye, target): ([f64; 3], [f64; 3]),
    (near, far): (f64, f64),
    (nu, nw): (usize, usize),
    height: impl Fn(f64, f64) -> f64 + Sync,
) -> Surf {
    let ahead = -(target[2] - eye[2]).atan2(target[0] - eye[0]);
    let mut s = Surf::grid(nu, nw, true, |u, w| {
        let t = 2.0 * u - 1.0;
        let q = 0.75;
        let turn = if t.abs() < q {
            t / q * 0.25 * PI
        } else {
            t.signum() * (0.25 * PI + (t.abs() - q) / (1.0 - q) * 0.75 * PI)
        };
        let r = if w >= 1.0 {
            0.0
        } else {
            far * (near / far).powf(w * nw as f64 / (nw - 1) as f64)
        };
        let (sin, cos) = (ahead + turn).sin_cos();
        v(eye[0] + r * cos, 0.0, eye[2] - r * sin)
    });
    s.v.par_iter_mut().for_each(|p| p.y = height(p.x, p.z));
    s
}

/// Cuts a surface into the parts of its kinds, by the middle and the upward normal of each triangle. The
/// shading stays smooth across the borders.
pub(super) fn painted(
    s: &Surf,
    kind: impl Fn(V, V) -> usize + Sync,
    paints: Vec<Material>,
) -> Result<Vec<Primitive>, String> {
    let faces: Vec<V> =
        s.t.par_iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| s.v[i as usize]);
                (b - a).cross(c - a)
            })
            .collect();
    let mut normals = vec![v(0.0, 0.0, 0.0); s.v.len()];
    for (t, n) in s.t.iter().zip(&faces) {
        for &i in t {
            normals[i as usize] = normals[i as usize] + *n;
        }
    }
    let kinds: Vec<usize> =
        s.t.par_iter()
            .zip(&faces)
            .map(|(t, n)| {
                let [a, b, c] = t.map(|i| s.v[i as usize]);
                kind((a + b + c) * (1.0 / 3.0), n.normalized())
            })
            .collect();
    let mut out = Vec::new();
    for (k, m) in paints.into_iter().enumerate() {
        let mut place = vec![u32::MAX; s.v.len()];
        let (mut points, mut dirs, mut tris) = (Vec::new(), Vec::new(), Vec::new());
        for (t, _) in s.t.iter().zip(&kinds).filter(|x| *x.1 == k) {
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

/// Broken stones of about the radius 1: a ball cut by planes, with worn edges. `rough` is the height of the
/// unevenness.
pub(super) fn rocks(
    rng: &Rng,
    set: u32,
    kinds: u32,
    rough: f64,
    fine: u32,
) -> Result<Vec<Arc<Mesh>>, String> {
    (0..kinds)
        .map(|k| shared(rock(rng, set + 40 * k, rough, fine)?, true))
        .collect()
}

pub(super) fn rock(rng: &Rng, set: u32, rough: f64, fine: u32) -> Result<Surf, String> {
    let cuts: Vec<(V, f64)> = (0..15u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, set, k);
            let y = 2.0 * u(0) - 1.0;
            let (s, c) = (2.0 * PI * u(1)).sin_cos();
            let r = (1.0 - y * y).sqrt();
            (v(r * c, y, r * s), 0.55 + 0.35 * u(2))
        })
        .collect();
    let u = |k| rng.uniform_f64(99, set, k);
    let shape = v(1.0, 0.55 + 0.3 * u(0), 0.7 + 0.3 * u(1));
    let ball = icosphere(1.0, fine).map_err(text)?;
    let mut s = Surf {
        v: ball.vertices,
        t: ball.triangles,
    };
    let seed = 8000 + u64::from(set);
    s.map(|n| {
        // A sum of high powers rounds the edges between the faces.
        let sum: f64 = cuts
            .iter()
            .map(|(m, d)| (n.dot(*m).max(0.0) / d).powi(14))
            .sum();
        let r = 1.0 / (sum + 1.0).powf(1.0 / 14.0);
        let q = n * (r * (1.0 + rough * noise(seed, n * 2.6, 4)));
        v(q.x * shape.x, q.y * shape.y, q.z * shape.z)
    });
    Ok(s)
}

/// Copy of the shape `mesh`, turned by chance.
pub(super) fn tumbled(rng: &Rng, item: u32, set: u32, kinds: u32, scale: f64, at: V) -> HerdCopy {
    let u = |k| rng.uniform_f64(item, set, k);
    HerdCopy {
        mesh: ((u(20) * f64::from(kinds)) as u32).min(kinds - 1),
        rotation: upright(v(u(21) - 0.5, 0.25 + u(22), u(23) - 0.5), 2.0 * PI * u(24)),
        scale,
        position: at,
    }
}

/// Conifer of the height 1: stem and needles.
fn conifer(rng: &Rng, set: u32) -> (Surf, Surf) {
    let u = |i: u32, k: u32| rng.uniform_f64(i, set, k);
    let slim = 0.15 + 0.06 * u(0, 0);
    let bole: Vec<V> = (0..=8)
        .map(|i| v(0.0, f64::from(i) / 8.0 - 0.02, 0.0))
        .collect();
    let stem = Surf::tube(&bole, 6, |i| 0.011 * (1.0 - 0.115 * i as f64));
    let mut green = Surf::default();
    let layers = 24;
    let mut n = 1;
    for l in 0..layers {
        let q = (f64::from(l) + 0.5) / f64::from(layers);
        let y = 0.10 + 0.89 * q;
        let reach = slim * (1.0 - q).powf(0.85) + 0.008;
        let count = (13.0 - 7.0 * q) as u32;
        for b in 0..count {
            n += 1;
            let a = 2.0 * PI * (f64::from(b) + u(n, 0)) / f64::from(count) + 2.4 * f64::from(l);
            let long = reach * (0.6 + 0.6 * u(n, 1));
            let (s, c) = a.sin_cos();
            let (out, side) = (v(c, 0.0, s), v(-s, 0.0, c));
            let root = v(0.0, y + 0.012 * (u(n, 2) - 0.5), 0.0);
            // Boughs rise a little and hang at their ends; the twigs on them make a fringed fan.
            let at =
                |t: f64| root + out * (long * t) + v(0.0, long * (0.12 * t - 0.62 * t * t), 0.0);
            for j in 0..5u32 {
                let t = 0.15 + 0.19 * f64::from(j);
                let wide = long * 0.42 * (1.15 - t);
                for w in [-1.0, 1.0] {
                    let k = green.v.len() as u32;
                    let p = at(t);
                    let tip = at((t + 0.26).min(1.05)) + side * (w * wide)
                        - v(0.0, 0.25 * wide * (0.4 + u(n, 10 + j)), 0.0);
                    green.v.extend([p, at((t + 0.2).min(1.0)), tip]);
                    green.t.push(if w > 0.0 {
                        [k, k + 1, k + 2]
                    } else {
                        [k, k + 2, k + 1]
                    });
                }
            }
        }
    }
    (stem, green)
}

/// Dark green of spruce and pine.
pub(super) fn needles(seed: u32) -> Result<Material, String> {
    stuff::leaf(
        &[
            [0.014, 0.032, 0.013],
            [0.024, 0.052, 0.018],
            [0.042, 0.078, 0.026],
        ],
        seed,
    )
}

/// Conifers with their feet at `places` and the given heights.
pub(super) fn conifers(
    rng: &Rng,
    set: u32,
    places: &[(V, f64)],
    lean: impl Fn(V) -> V,
) -> Result<Vec<Primitive>, String> {
    let kinds = 5;
    let (mut stems, mut crowns) = (Vec::new(), Vec::new());
    for k in 0..kinds {
        let (s, c) = conifer(rng, set + k);
        stems.push(shared(s, true)?);
        crowns.push(shared(c, false)?);
    }
    let copies: Vec<HerdCopy> = places
        .iter()
        .enumerate()
        .map(|(i, &(p, high))| {
            let u = |k| rng.uniform_f64(i as u32, set + 30, k);
            let up = v(0.05 * (u(0) - 0.5), 1.0, 0.05 * (u(1) - 0.5)) + lean(p);
            HerdCopy {
                mesh: (u(2) * f64::from(kinds)) as u32,
                rotation: upright(up, 2.0 * PI * u(3)),
                scale: high,
                position: p,
            }
        })
        .collect();
    if copies.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![
        herd(stems, copies.clone(), stuff::bark(1201 + set)?),
        herd(crowns, copies, needles(1202 + set)?),
    ])
}

/// Copy that is not turned.
pub(super) fn placed(mesh: u32, scale: f64, position: V) -> HerdCopy {
    HerdCopy {
        mesh,
        rotation: Mat3::identity(),
        scale,
        position,
    }
}

/// House with a gable roof and windows, middle of its foot at the origin, ridge along `x`.
pub(super) struct House {
    pub(super) walls: Surf,
    pub(super) roof: Surf,
    pub(super) frames: Surf,
    pub(super) panes: Surf,
}

impl House {
    pub(super) fn new((a, b): (f64, f64), floors: u32, pitch: f64) -> Self {
        let (a, b) = (0.5 * a, 0.5 * b);
        let eaves = 2.75 * f64::from(floors) + 0.35;
        let ridge = eaves + b * pitch;
        let mut walls = Surf::block(v(-a, -0.5, -b), v(a, eaves, b), 0.01);
        for s in [-1.0, 1.0] {
            let k = walls.v.len() as u32;
            walls.v.extend([
                v(s * a, eaves, -b),
                v(s * a, eaves, b),
                v(s * a, ridge, 0.0),
            ]);
            walls.t.push(if s > 0.0 {
                [k, k + 2, k + 1]
            } else {
                [k, k + 1, k + 2]
            });
        }
        // Slabs of the roof with rows of tiles as steps.
        let mut roof = Surf::default();
        let (over, thick) = (0.45, 0.09);
        let rows = ((b + over) * (1.0 + pitch * pitch).sqrt() / 0.28) as usize;
        for s in [-1.0, 1.0] {
            let at = |q: f64, up: f64| {
                let z = (b + over) * q;
                v(0.0, ridge - z * pitch + up + 0.05, s * z)
            };
            for r in 0..rows {
                let (p, q) = (r as f64 / rows as f64, (r as f64 + 1.12) / rows as f64);
                let (hi, lo) = (at(p, thick), at(q, thick + 0.035));
                let (hi2, lo2) = (at(p, 0.0), at(q, 0.0));
                let x = v(a + 0.35, 0.0, 0.0);
                let k = roof.v.len() as u32;
                roof.v.extend([
                    hi - x,
                    hi + x,
                    lo + x,
                    lo - x,
                    hi2 - x,
                    hi2 + x,
                    lo2 + x,
                    lo2 - x,
                ]);
                let mut quad = |q: [u32; 4]| {
                    let q = if s > 0.0 { q } else { [q[3], q[2], q[1], q[0]] };
                    roof.t.extend([
                        [k + q[0], k + q[2], k + q[1]],
                        [k + q[0], k + q[3], k + q[2]],
                    ]);
                };
                quad([0, 1, 2, 3]);
                quad([3, 2, 6, 7]);
                quad([1, 5, 6, 2]);
                quad([4, 0, 3, 7]);
                quad([7, 6, 5, 4]);
            }
        }
        roof.add(Surf::block(
            v(-a - 0.38, ridge + 0.04, -0.13),
            v(a + 0.38, ridge + 0.24, 0.13),
            0.05,
        ));
        let (mut frames, mut panes) = (Surf::default(), Surf::default());
        let mut window = |c: V, along: V, out: V, (w, h): (f64, f64)| {
            let up = v(0.0, 1.0, 0.0);
            let slab = |lo: [f64; 2], hi: [f64; 2], d: [f64; 2], to: &mut Surf| {
                let mut s = Surf::block(v(lo[0], lo[1], d[0]), v(hi[0], hi[1], d[1]), 0.008);
                s.map(|p| c + along * p.x + up * p.y + out * p.z);
                if along.cross(up).dot(out) < 0.0 {
                    s.t.iter_mut().for_each(|t| t.swap(1, 2));
                }
                to.add(s);
            };
            let e = 0.07;
            for (lo, hi) in [
                ([-w, -h], [w, -h + e]),
                ([-w, h - e], [w, h]),
                ([-w, -h + e], [-w + e, h - e]),
                ([w - e, -h + e], [w, h - e]),
                ([-0.5 * e, -h + e], [0.5 * e, h - e]),
            ] {
                slab(lo, hi, [-0.02, 0.06], &mut frames);
            }
            slab([-w + e, -h + e], [w - e, h - e], [-0.01, 0.025], &mut panes);
        };
        for f in 0..floors {
            let y = 2.75 * f64::from(f) + 1.75;
            let n = (a / 1.45).floor().max(1.0) as i32;
            for i in 0..n {
                let x = 2.0 * a * ((f64::from(i) + 0.5) / f64::from(n) - 0.5);
                for s in [-1.0, 1.0] {
                    let door = f == 0 && i == n / 2 && s > 0.0;
                    let (y, size) = if door {
                        (1.2, (0.48, 1.05))
                    } else {
                        (y, (0.62, 0.62))
                    };
                    window(v(x, y, s * b), v(1.0, 0.0, 0.0), v(0.0, 0.0, s), size);
                }
            }
            for s in [-1.0, 1.0] {
                for z in [-0.45 * b, 0.45 * b] {
                    window(v(s * a, y, z), v(0.0, 0.0, 1.0), v(s, 0.0, 0.0), (0.5, 0.6));
                }
            }
        }
        Self {
            walls,
            roof,
            frames,
            panes,
        }
    }

    pub(super) fn map(&mut self, f: impl Fn(V) -> V + Copy) {
        for s in [
            &mut self.walls,
            &mut self.roof,
            &mut self.frames,
            &mut self.panes,
        ] {
            s.map(f);
        }
    }

    /// Plastered walls of the colour `wall`, tiles of the colour `tile`.
    pub(super) fn built(
        self,
        wall: [f64; 3],
        tile: [f64; 3],
        seed: u32,
    ) -> Result<Vec<Primitive>, String> {
        Ok(vec![
            self.walls.with(stuff::plaster(wall, seed)?)?,
            self.roof.with(tiles(tile, seed + 7)?)?,
            self.frames
                .with(stuff::glaze([0.62, 0.61, 0.58], 0.3, seed + 8)?)?,
            // A room behind a window is dark by day.
            self.panes
                .with(stuff::glaze([0.018, 0.02, 0.022], 0.02, seed + 9)?)?,
        ])
    }
}

/// Fired roof tiles, a hand wide.
fn tiles(c: [f64; 3], seed: u32) -> Result<Material, String> {
    Kit {
        tones: [0.55, 0.9, 1.25]
            .iter()
            .map(|k| rgb::reflectance(c.map(|x| x * k)))
            .collect(),
        tone: grain(
            0.25,
            (0.0, 1.0),
            vec![
                term(Pattern::GrainTone, 0.24, 0.5, seed),
                fractal([0.9; 3], 6, 0.3, seed + 1),
            ],
        ),
        index: 1.45,
        alpha: Grain::even(0.45),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![term(Pattern::Grains, 0.24, 0.02, seed)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Share of the light that deep water sends back, `0.33 b_b / (a + b_b)` (Morel & Prieur 1977), with
/// chlorophyll (mg/m³) and `silt` (kg/m³) in it. Silt of 0.5 m²/g sends back 2 % of what it scatters and
/// swallows blue light (coefficients representative, unverified).
pub(super) fn water_colour(chlorophyll: f64, silt: f64) -> Spectrum {
    let c = chlorophyll.max(1e-3);
    rgb::sampled(|l| {
        let Ok(w) = WaterBody::pure_water(l, 20.0) else {
            return 0.0;
        };
        let nm = l.value() * 1e9;
        let plankton = (-0.5 * ((nm - 440.0) / 40.0).powi(2)).exp()
            + 0.45 * (-0.5 * ((nm - 675.0) / 12.0).powi(2)).exp();
        let a = w.c() - w.b()
            + 0.06 * c.powf(0.65) * (plankton + 0.2 * (-(nm - 440.0) / 70.0).exp())
            + 40.0 * silt * (-0.011 * (nm - 443.0)).exp();
        let back = 0.5 * w.b() + 0.3 * c.powf(0.62) * 0.01 * 550.0 / nm + 500.0 * 0.02 * silt;
        0.33 * back / (a + back)
    })
}

/// Face of water of the reflectance `body` with ripples of the length `size` and the height `high` that the
/// mesh does not show.
pub(super) fn water(
    body: Spectrum,
    size: f64,
    high: f64,
    alpha: f64,
    seed: u32,
) -> Result<Material, String> {
    Kit {
        tones: vec![body.clone(), body],
        tone: Grain::even(0.5),
        index: 1.34,
        alpha: Grain::even(alpha),
        relief: Some(grain(
            0.0,
            (-10.0, 10.0),
            vec![fractal([size; 3], 6, high, seed)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Foam: bubbles that send back most of the light, thin in places.
pub(super) fn foam(c: [f64; 3], size: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance(c.map(|x| 0.45 * x)),
            rgb::reflectance(c.map(|x| 0.8 * x)),
            rgb::reflectance(c),
        ],
        tone: grain(0.72, (0.0, 1.0), vec![fractal([size; 3], 6, 0.6, seed)]),
        index: 1.2,
        alpha: Grain::even(0.6),
        relief: Some(grain(
            0.0,
            (-10.0, 10.0),
            vec![fractal([0.6 * size; 3], 5, 0.08 * size, seed + 1)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Ground of the colours `tones` (dark to light) with patches of the size `patch`, grains of the size
/// `clod` and the height `rough`.
pub(super) fn earth(
    tones: &[[f64; 3]],
    patch: f64,
    clod: f64,
    rough: f64,
    seed: u32,
) -> Result<Material, String> {
    Kit {
        tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
        tone: grain(
            0.4,
            (0.0, 1.0),
            vec![
                fractal([patch; 3], 8, 0.36, seed),
                term(Pattern::GrainTone, clod, 0.2, seed + 1),
            ],
        ),
        index: 1.3,
        alpha: Grain::even(0.8),
        relief: Some(grain(
            0.0,
            (-100.0, 100.0),
            vec![
                term(Pattern::Grains, clod, rough, seed + 1),
                fractal([6.0 * clod; 3], 5, 2.0 * rough, seed + 2),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Ice as it stands in cliffs and crevasses: white where bubbles and cracks are many, blue where light has
/// gone far through clear ice. `[deep, pale, crust]` reflectances from the shape of the absorption of ice.
pub(super) fn glacier_ice(dirt: f64, size: f64, seed: u32) -> Result<Material, String> {
    let clean = |c: [f64; 3]| c.map(|x| x * (1.0 - 0.75 * dirt) + 0.05 * dirt);
    Kit {
        tones: [
            clean([0.17, 0.42, 0.56]),
            clean([0.42, 0.63, 0.72]),
            clean([0.70, 0.79, 0.83]),
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.55,
            (0.0, 1.0),
            vec![
                fractal([size, 0.35 * size, size], 7, 0.45, seed),
                term(Pattern::Cracks { width: 0.05 }, 0.5 * size, 0.2, seed + 1),
            ],
        ),
        index: 1.31,
        alpha: grain(0.35, (0.1, 0.8), vec![fractal([size; 3], 4, 0.2, seed + 2)]),
        relief: Some(grain(
            0.0,
            (-100.0, 100.0),
            vec![
                fractal([0.4 * size; 3], 7, 0.035 * size, seed + 3),
                term(
                    Pattern::Cracks { width: 0.06 },
                    0.5 * size,
                    -0.01 * size,
                    seed + 1,
                ),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Snow over tens of metres, blown by the wind.
pub(super) fn snowfield(size: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: vec![
            rgb::reflectance([0.66, 0.71, 0.75]),
            rgb::reflectance([0.84, 0.86, 0.87]),
        ],
        tone: grain(0.7, (0.0, 1.0), vec![fractal([size; 3], 6, 0.35, seed)]),
        index: 1.2,
        alpha: Grain::even(0.7),
        relief: Some(grain(
            0.0,
            (-100.0, 100.0),
            vec![fractal(
                [size, 0.4 * size, 0.35 * size],
                6,
                0.018 * size,
                seed + 1,
            )],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Ash or dust in the air with the extinction `sigma` (1/m) at the density 1; `kept` is the share of the
/// light that a grain does not swallow, at 400 and at 700 nm.
pub(super) fn ash(density: Lattice, sigma: f64, kept: [f64; 2], g: f64) -> Result<Volume, String> {
    let share = move |nm: f64| {
        kept[0] + (kept[1] - kept[0]) * ((nm - 400.0) / 300.0).clamp(0.0, 1.0).powf(0.7)
    };
    cloud(
        density,
        rgb::sampled(|l| sigma * (1.0 - share(l.value() * 1e9))),
        rgb::sampled(|l| sigma * share(l.value() * 1e9)),
        phases::hg(g)?,
    )
}

/// Pipe along `path` that swells and thins by chance.
pub(super) fn root(path: &[V], sides: usize, r: impl Fn(usize) -> f64) -> Surf {
    Surf::tube(path, sides, r)
}

/// Two directions across `d`.
pub(super) fn across(d: V) -> (V, V) {
    let a = perpendicular(d);
    (a, d.cross(a))
}

/// Plates around scattered points, one to a square of the side 1: number of the nearest point, its place and
/// the distance to the border of its plate.
pub(super) struct Plate {
    pub(super) id: [i64; 2],
    pub(super) site: [f64; 2],
    pub(super) edge: f64,
}

/// Point of the plate `id`, moved from the middle of its square by up to `wild` halves of it.
pub(super) fn site(rng: &Rng, id: [i64; 2], wild: f64) -> [f64; 2] {
    let u = |k| rng.uniform_f64(id[0] as u32, id[1] as u32, k) - 0.5;
    [
        id[0] as f64 + 0.5 + wild * u(0),
        id[1] as f64 + 0.5 + wild * u(1),
    ]
}

pub(super) fn plate(rng: &Rng, x: f64, z: f64, wild: f64) -> Plate {
    let (i, j) = (x.floor() as i64, z.floor() as i64);
    let mut near = [([0i64; 2], [0.0; 2], f64::INFINITY); 25];
    for (k, n) in near.iter_mut().enumerate() {
        let id = [i + k as i64 % 5 - 2, j + k as i64 / 5 - 2];
        let s = site(rng, id, wild);
        *n = (id, s, (s[0] - x).hypot(s[1] - z));
    }
    let own = near
        .iter()
        .min_by(|a, b| a.2.total_cmp(&b.2))
        .copied()
        .unwrap_or(near[0]);
    let edge = near
        .iter()
        .filter(|n| n.0 != own.0)
        .map(|n| {
            let l = (n.1[0] - own.1[0]).hypot(n.1[1] - own.1[1]);
            (n.2 * n.2 - own.2 * own.2) / (2.0 * l)
        })
        .fold(f64::INFINITY, f64::min);
    Plate {
        id: own.0,
        site: own.1,
        edge,
    }
}
