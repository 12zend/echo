//! Folded beds, a fossil, honeycombed rock, a limestone cave, and what rivers lay down.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_light::geometry::{HerdCopy, Shape, Sphere};
use echo_light::integrator::extended::grain::{Grain, Pattern};
use echo_light::integrator::{Material, Primitive};
use rayon::prelude::*;

use super::common::*;
use super::volcano::haze;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Parts, flat, rgb, stuff};

pub(super) const FOLDS: ([f64; 3], [f64; 3]) = ([5.0, 1.7, 31.0], [0.0, 8.2, 0.0]);
pub(super) const TAFONI: ([f64; 3], [f64; 3]) = ([0.75, 1.45, 3.5], [0.05, 0.98, 0.0]);
pub(super) const CAVE: ([f64; 3], [f64; 3]) = ([1.0, 1.7, 10.4], [-0.4, 2.35, 0.0]);
pub(super) const FAN: ([f64; 3], [f64; 3]) = ([1300.0, 1050.0, 3500.0], [0.0, 60.0, 250.0]);
pub(super) const DELTA: ([f64; 3], [f64; 3]) = ([1300.0, 2700.0, 5400.0], [-100.0, 0.0, 700.0]);

/// Pore space of mud at the depth `z` (m), after Athy (1930): 60 % at the top, less by e every 2 km.
fn pores(z: f64) -> f64 {
    0.6 * (-z / 2000.0).exp()
}

/// Thickness that a bed of the thickness `laid` keeps under the load of `z` metres: its grains stay.
pub(super) fn pressed(laid: f64, z: f64) -> f64 {
    laid * (1.0 - pores(0.0)) / (1.0 - pores(z))
}

/// Wavelength of the folds of a stiff bed of the thickness `h` in softer rock, `ratio` times as viscous:
/// Biot (1961).
pub(super) fn fold_length(h: f64, ratio: f64) -> f64 {
    2.0 * PI * h * (ratio / 6.0).cbrt()
}

/// Height of sine folds, over the wavelength, whose beds are as long as before while the land got shorter by
/// the share `short`.
pub(super) fn fold_height(short: f64) -> f64 {
    let want = 1.0 / (1.0 - short);
    let along = |a: f64| {
        let n = 400;
        (0..n)
            .map(|i| {
                let c = (2.0 * PI * (f64::from(i) + 0.5) / f64::from(n)).cos();
                (1.0 + (2.0 * PI * a * c).powi(2)).sqrt()
            })
            .sum::<f64>()
            / f64::from(n)
    };
    let (mut lo, mut hi) = (0.0, 2.0);
    for _ in 0..50 {
        let m = 0.5 * (lo + hi);
        if along(m) < want {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo
}

pub(super) fn folded_strata(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF01D);
    let buried = 1e3 * cx.get("buried");
    let stiff = cx.get("bed");
    let wave = fold_length(stiff, cx.get("ratio"));
    let high = wave * fold_height(0.01 * cx.get("short"));
    // Beds of sand, silt and mud, laid down in turn; mud gives way most under the load.
    let mut beds: Vec<(f64, usize)> = Vec::new();
    let mut s = -45.0;
    let mut i = 0u32;
    while s < 70.0 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let kind = if i % 2 == 0 {
            0
        } else {
            1 + usize::from(u(0) < 0.3)
        };
        let laid = match kind {
            0 => stiff * (0.12 + 0.85 * u(1) * u(1)),
            1 => stiff * (0.12 + 0.75 * u(1) * u(2)),
            _ => stiff * (0.1 + 0.3 * u(1)),
        };
        s += if kind == 0 {
            0.8 * laid
        } else {
            pressed(laid, buried) * 1.6
        };
        beds.push((s, kind));
        i += 1;
    }
    let half = 32.0;
    let bend = |x: f64, y: f64| {
        let p =
            2.0 * PI * (x + 0.20 * y) / wave + 0.8 * noise(seed, v(x / (1.6 * wave), 0.0, 0.0), 2);
        let size = 1.0 + 0.30 * noise(seed + 1, v(x / wave, y / wave, 0.0), 2);
        // Troughs are rounder than crests; a small fold rides on the large ones.
        high * size * (p.sin() + 0.13 * (2.0 * p).cos()) + 0.03 * wave * (3.1 * p + 1.0).sin()
    };
    let layer = |x: f64, y: f64| {
        let e = 0.05;
        let slope = (bend(x + e, y) - bend(x - e, y)) / (2.0 * e);
        // Beds keep about their thickness across the limbs.
        let s = (y - bend(x, y)) / (1.0 + slope * slope).powf(0.28);
        let k = beds.partition_point(|b| b.0 < s).min(beds.len() - 1).max(1);
        let (a, b) = (beds[k - 1].0, beds[k].0);
        ((s - a).min(b - s), b - a, beds[k].1, k, x + slope * s * 0.3)
    };
    let top = |x: f64| 15.5 + 1.3 * noise(seed + 2, v(0.09 * x, 0.0, 0.0), 4);
    let foot = |x: f64| 0.3 + 1.0 * (0.5 + noise(seed + 3, v(0.13 * x, 0.0, 0.0), 3)).max(0.0);
    let face = |x: f64, y: f64| {
        let (edge, thick, kind, k, along) = layer(x, y);
        let round = (edge / (0.25 * thick).min(0.10)).min(1.0);
        let out = match kind {
            // Hard beds stand out, broken by joints across them.
            0 => {
                let q = along / (0.55 + 0.6 * thick) + 7.3 * k as f64;
                let joint = 1.0 - step(0.0, 0.06, (q - q.round()).abs());
                let block = rng.uniform_f64((q.round() as i64 + 4000) as u32, 5, k as u32);
                0.26 * round.sqrt() + 0.20 * (block - 0.5) - 0.14 * joint
            }
            1 => -0.13 * round,
            _ => 0.03,
        };
        let p = v(x, y, 0.0);
        -0.17 * y + out + 0.9 * noise(seed + 4, p * 0.10, 3) + 0.13 * noise(seed + 5, p * 0.8, 5)
    };
    let mut wall = Surf::grid(1150, 440, false, |a, b| {
        let x = half * (2.0 * a - 1.0);
        v(x, foot(x) - 1.2 + (top(x) - foot(x) + 1.2) * b, 0.0)
    });
    wall.v.par_iter_mut().for_each(|p| p.z = face(p.x, p.y));
    let rock =
        |c: [[f64; 3]; 3], size: f64, rough: f64, seed: u32| earth(&c, 1.6, size, rough, seed);
    let mut primitives = painted(
        &wall,
        |m, _| layer(m.x, m.y).2,
        vec![
            rock(
                [[0.24, 0.20, 0.145], [0.38, 0.325, 0.24], [0.50, 0.44, 0.34]],
                0.012,
                0.003,
                1601,
            )?,
            rock(
                [
                    [0.075, 0.072, 0.068],
                    [0.125, 0.118, 0.108],
                    [0.185, 0.17, 0.15],
                ],
                0.03,
                0.007,
                1602,
            )?,
            rock(
                [
                    [0.17, 0.10, 0.055],
                    [0.27, 0.165, 0.09],
                    [0.36, 0.25, 0.155],
                ],
                0.02,
                0.004,
                1603,
            )?,
        ],
    )?;
    // Ground in front, turf on top, and hills on both sides that the cutting goes through.
    let ground = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let front =
            foot(x) * (-(z - 0.4).max(0.0) / 1.7).exp() + 0.10 * noise(seed + 6, p * 0.3, 4);
        let back =
            top(x) + 0.10 * (-z - 2.0).max(0.0).min(45.0) + 0.3 * noise(seed + 7, p * 0.4, 4);
        let edge = face(x.clamp(-half, half), top(x)) - 0.25;
        let inside = step(edge + 0.02, edge - 0.10, z);
        let wing = step(half - 3.0, half + 9.0, x.abs()) * step(7.0, -3.0, z);
        front * (1.0 - inside.max(wing))
            + back * inside.max(wing)
            + 60.0 * step(60.0, 900.0, z.abs()) * step(-20.0, -300.0, z)
    };
    let land = vista(FOLDS, (0.8, 3000.0), (900, 600), ground);
    primitives.extend(painted(
        &land,
        |m, _| {
            if m.z > 0.0 && m.z < 12.0 + 2.5 * noise(seed + 8, m * 0.25, 3) && m.y < 6.0 {
                0
            } else {
                1
            }
        },
        vec![stuff::gravel_bed(0.05, 1604)?, stuff::turf(1605)?],
    )?);
    let stones: Vec<HerdCopy> = (0..9000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 6, k);
            let x = 1.9 * half * (u(0) - 0.5);
            let big = 0.02 + 0.42 * u(1).powi(9);
            let z = 0.2 + (3.0 + 9.0 * u(2)) * u(3).powf(1.6) + big;
            tumbled(&rng, i, 7, 8, big, v(x, ground(x, z) + 0.2 * big, z))
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 90, 8, 0.05, 3)?,
        stones,
        rock(
            [
                [0.17, 0.145, 0.11],
                [0.32, 0.275, 0.205],
                [0.44, 0.39, 0.30],
            ],
            0.012,
            0.003,
            1606,
        )?,
    ));
    primitives.extend(grass_edge(&rng, 1607, |i| {
        let u = |k| rng.uniform_f64(i, 8, k);
        let x = 2.0 * half * (u(0) - 0.5);
        let z = face(x, top(x)) - 0.12 - 2.5 * u(1) * u(1);
        v(x, ground(x, z).max(top(x)) - 0.05, z)
    })?);
    let trees: Vec<(V, f64)> = (0..160u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 9, k);
            let (x, z) = (120.0 * (u(0) - 0.5), -8.0 - 40.0 * u(1));
            (v(x, ground(x, z) - 0.2, z), 6.0 + 7.0 * u(2))
        })
        .collect();
    primitives.extend(conifers(&rng, 360, &trees, |_| v(0.0, 0.0, 0.0))?);
    Ok(primitives.into())
}

/// Tufts of grass at places given by `at`.
pub(super) fn grass_edge(
    rng: &Rng,
    seed: u32,
    at: impl Fn(u32) -> V,
) -> Result<Vec<Primitive>, String> {
    let meshes = (0..6u32)
        .map(|k| {
            let mut s = Surf::default();
            for i in 0..26u32 {
                let u = |j| rng.uniform_f64(i, 700 + k, j);
                let a = 2.0 * PI * u(0);
                let (sn, c) = a.sin_cos();
                let foot = v(0.12 * u(1) * c, 0.0, 0.12 * u(1) * sn);
                let (long, bend) = (0.22 + 0.25 * u(2), 0.3 + 0.9 * u(3));
                let side = v(-sn, 0.0, c) * 0.004;
                let k = s.v.len() as u32;
                for j in 0..4 {
                    let t = f64::from(j) / 3.0;
                    let p = foot
                        + v(c * bend * t * t, 1.0 - 0.35 * bend * t, sn * bend * t * t)
                            * (long * t);
                    let w = side * (1.0 - 0.9 * t);
                    s.v.extend([p - w, p + w]);
                }
                for j in 0..3 {
                    let b = k + 2 * j;
                    s.t.extend([[b, b + 1, b + 3], [b, b + 3, b + 2]]);
                }
            }
            shared(s, true)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let copies = (0..7000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 710, k);
            HerdCopy {
                mesh: (6.0 * u(0)) as u32,
                rotation: upright(
                    v(0.3 * (u(1) - 0.5), 1.0, 0.3 * (u(2) - 0.5)),
                    2.0 * PI * u(3),
                ),
                scale: 0.6 + 0.8 * u(4),
                position: at(i),
            }
        })
        .collect();
    Ok(vec![herd(meshes, copies, stuff::grass(seed)?)])
}

/// Share of a shell that has turned to other minerals after `age` years, when ground water fills it within
/// 10 000 years and dissolves it at the rate `loss` (1/year): `(replaced, dissolved)`.
pub(super) fn replaced(age: f64, loss: f64) -> (f64, f64) {
    let fill = 1.0e-4;
    let gone = 1.0 - (-(fill + loss) * age).exp();
    (gone * fill / (fill + loss), gone * loss / (fill + loss))
}

/// Coiled shell with its middle at the origin, lying in the plane `y = 0`, upper half only: a logarithmic
/// spiral that grows by `growth` per turn (Raup 1966), with ribs. `size` is its radius.
fn ammonite(size: f64, growth: f64, turns: f64, ribs: f64, keep: f64) -> Surf {
    let (n, m) = ((turns * 230.0) as usize, 26);
    let shrink = growth.powf(-1.0);
    Surf::grid(n, m, false, |a, b| {
        let turn = 2.0 * PI * turns * a;
        // Outer edge at this place, and one turn earlier.
        let far = size * growth.powf(turns * (a - 1.0));
        let near = far * shrink;
        let wide = 0.5 * (far - near) * 1.13;
        let middle = far - wide;
        let q = PI * b;
        let (s, c) = q.sin_cos();
        // Ribs lean forward on the flank and are strongest outside.
        let lean = 0.10 * (c * 1.3).powi(2);
        let wave = (ribs * (turn + lean)).sin();
        let rib = 0.075 * wide * wave * (0.35 + 0.65 * s) * (1.0 - 0.35 * (c + 1.0) * 0.5).max(0.0);
        let r = middle - (wide + 0.4 * rib) * c;
        let y = keep * (1.05 * wide + rib) * s.powf(0.85) - 0.10 * wide;
        let (sn, cs) = turn.sin_cos();
        v(r * cs, y, -r * sn)
    })
}

pub(super) fn fossil(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xA330);
    let (stone, _) = replaced(1e6 * cx.get("age"), 1e-4 * cx.get("loss"));
    let size = 0.5e-2 * cx.get("size");
    // What is not replaced leaves a hollow that the weight of the rock closes: a flat print.
    let keep = stone.powf(0.6).max(0.06);
    let shells = [
        (v(0.0, 0.0, 0.004), size, 0.4, 1.0),
        (v(-1.62 * size, 0.0, 0.62 * size), 0.33 * size, 2.0, 0.9),
        (v(1.42 * size, 0.0, 0.92 * size), 0.24 * size, 4.1, 1.1),
        (v(1.50 * size, 0.0, -0.75 * size), 0.17 * size, 5.0, 1.0),
    ];
    // Slab split along its bed: a block with ragged sides and shells of broken stone on its face.
    let (a, b, thick) = (2.35 * size, 1.75 * size, 0.62 * size);
    let outline = |t: f64| {
        let (s, c) = t.sin_cos();
        let sq = (c.abs().powf(3.2) + s.abs().powf(3.2)).powf(-1.0 / 3.2);
        sq * (1.0
            + 0.10 * noise(seed, v(1.2 * c, 1.2 * s, 0.0), 1)
            + 0.035 * noise(seed + 1, v(5.0 * c, 5.0 * s, 0.0), 4))
    };
    let bed = |x: f64, z: f64| {
        let p = v(x, 0.0, z) * (1.0 / size);
        // Steps where the stone broke along finer beds.
        let q = 2.2 * noise(seed + 2, p * 0.8, 4) + 0.5;
        let steps = 0.032 * size * (q.floor() + step(0.86, 1.0, q - q.floor()));
        let mut y = thick + steps + 0.010 * size * noise(seed + 3, p * 5.0, 5);
        for (c, r, _, _) in &shells {
            // The matrix clings to the shell and dips around it, where it was cleaned.
            let d = (x - c.x).hypot(z - c.z) / r;
            let calm = step(1.5, 1.05, d);
            y = y * (1.0 - calm) + calm * (thick + 0.004 * size * noise(seed + 4, p * 9.0, 4));
            y -= 0.10 * r * (-((d - 1.04) / 0.09).powi(2)).exp();
        }
        y
    };
    let slab = Surf::grid(520, 330, true, |u, w| {
        let t = 2.0 * PI * u;
        let (s, c) = t.sin_cos();
        let edge = outline(t);
        // From the foot up the side and over the face to the middle.
        if w < 0.22 {
            let h = w / 0.22;
            let rough = 1.0 + 0.05 * noise(seed + 5, v(3.0 * c, 3.0 * s, 2.5 * h), 5)
                - 0.05 * (1.0 - h) * h * 4.0
                - 0.03 * step(0.85, 1.0, h);
            let (x, z) = (a * edge * rough * c, -b * edge * rough * s);
            v(x, bed(x, z) * h.powf(0.9) - 0.004 * (1.0 - h), z)
        } else {
            let q = 0.97 * (1.0 - (w - 0.22) / 0.78);
            let (x, z) = (a * edge * q * c, -b * edge * q * s);
            v(x, bed(x, z), z)
        }
    });
    let mut primitives = vec![slab.round(matrix(1621)?)?];
    let mut body = Surf::default();
    for (c, r, turn, dir) in shells {
        let mut s = ammonite(r, 2.05 * dir, 4.2, 30.0, keep);
        let (sn, cs) = f64::sin_cos(turn);
        s.map(|p| {
            v(cs * p.x + sn * p.z, p.y, cs * p.z - sn * p.x) + c + v(0.0, thick - 0.012 * r, 0.0)
        });
        s.t.retain(|t| t[0] != t[1]);
        body.add(s);
    }
    // Broken shells and sea lily stems lie around.
    for i in 0..90u32 {
        let u = |k| rng.uniform_f64(i, 3, k);
        let (x, z) = (1.8 * a * (u(0) - 0.5), 1.75 * b * (u(1) - 0.5));
        if (x / a).hypot(z / b) > 0.88
            || shells
                .iter()
                .any(|(c, r, _, _)| (x - c.x).hypot(z - c.z) < 1.15 * r)
        {
            continue;
        }
        let r = size * (0.012 + 0.035 * u(2) * u(2));
        let turn = 2.0 * PI * u(3);
        let y = bed(x, z);
        if i % 3 == 0 {
            // Joints of a stem: a row of discs.
            let dir = v(turn.cos(), 0.0, turn.sin());
            let long = size * (0.08 + 0.3 * u(4));
            let n = (long / (0.35 * r)) as usize;
            let path: Vec<V> = (0..=n.max(6))
                .map(|k| v(x, y, z) + dir * (long * (k as f64 / n.max(6) as f64 - 0.5)))
                .collect();
            body.add(Surf::tube(&path, 12, |k| {
                r * (0.8 + 0.2 * f64::from(u8::from(k % 2 == 0)))
            }));
        } else {
            let mut s = Surf::grid(20, 12, true, |p, q| {
                let (sn, cs) = (2.0 * PI * p).sin_cos();
                let q = 1.0 - q;
                v(
                    1.8 * r * q * cs,
                    0.55 * r * (1.0 - q * q) - 0.1 * r + 0.04 * r * (14.0 * q).sin(),
                    -1.2 * r * q * sn,
                )
            });
            let (sn, cs) = turn.sin_cos();
            s.map(|p| v(cs * p.x + sn * p.z + x, p.y + y, cs * p.z - sn * p.x + z));
            body.add(s);
        }
    }
    primitives.push(body.round(shell_stone(stone, 1622)?)?);
    let up = |p: &mut Primitive| -> Result<(), String> {
        let at = crate::Placement {
            position: v(0.0, 0.012, 0.0),
            rotation: echo_core::math::Mat3::from_rows([
                [1.0, 0.0, 0.0],
                [0.0, 0.985, -0.174],
                [0.0, 0.174, 0.985],
            ]),
            scale: 1.0,
        };
        let moved = Parts::from(vec![p.clone()]).placed(&at)?;
        if let Some(q) = moved.primitives.into_iter().next() {
            *p = q;
        }
        Ok(())
    };
    primitives.iter_mut().try_for_each(up)?;
    Ok(primitives.into())
}

/// Fine grey limestone, freshly split.
fn matrix(seed: u32) -> Result<Material, String> {
    let c = |c: [f64; 3]| rgb::reflectance(c);
    stuff::Kit {
        tones: vec![
            c([0.20, 0.185, 0.155]),
            c([0.34, 0.32, 0.275]),
            c([0.45, 0.425, 0.37]),
        ],
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![
                stuff::fractal([0.06; 3], 8, 0.4, seed),
                stuff::term(Pattern::GrainTone, 0.0011, 0.15, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.7),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![
                stuff::fractal([0.012; 3], 6, 4.0e-4, seed + 2),
                stuff::term(Pattern::Grains, 0.0011, 8.0e-5, seed + 1),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Shell of the share `stone` of minerals from the ground water: chalky while it is shell, brown and glossy
/// calcite with iron when it has been replaced.
fn shell_stone(stone: f64, seed: u32) -> Result<Material, String> {
    let mix = |a: [f64; 3], b: [f64; 3]| {
        rgb::reflectance(std::array::from_fn(|i| a[i] + (b[i] - a[i]) * stone))
    };
    stuff::Kit {
        tones: vec![
            mix([0.45, 0.42, 0.36], [0.045, 0.028, 0.018]),
            mix([0.60, 0.57, 0.50], [0.125, 0.070, 0.036]),
            mix([0.70, 0.67, 0.61], [0.26, 0.165, 0.085]),
        ],
        tone: stuff::grain(
            0.45,
            (0.0, 1.0),
            vec![
                stuff::fractal([0.03; 3], 7, 0.45, seed),
                stuff::term(Pattern::Cracks { width: 0.05 }, 0.011, 0.35, seed + 1),
            ],
        ),
        index: 1.5,
        alpha: stuff::grain(
            0.30,
            (0.12, 0.7),
            vec![stuff::fractal([0.02; 3], 5, 0.18, seed + 2)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.006; 3], 5, 1.3e-4, seed + 3)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Hollows side by side, on `n × n` cells that repeat, eight cells to a hollow: from rest, small bumps of one
/// length grow until they fill the plane (Swift & Hohenberg 1977, with a quadratic term that prefers round
/// cells to stripes). −1 on the walls to 1 in the hollows.
fn hollows(n: usize, seed: u64) -> Vec<f64> {
    let h = 2.0 * PI / 8.0;
    let (gain, bias, dt) = (0.35, 1.0, 0.012);
    let rng = Rng::new(seed, 0x7AF0);
    let mut u: Vec<f64> = (0..n * n)
        .map(|k| 0.3 * (rng.uniform_f64(k as u32, 0, 0) - 0.5))
        .collect();
    let bend = |f: &[f64]| -> Vec<f64> {
        (0..n * n)
            .into_par_iter()
            .map(|k| {
                let (i, j) = (k % n, k / n);
                let at = |a: usize, b: usize| f[(b % n) * n + a % n];
                let near = at(i + 1, j) + at(i + n - 1, j) + at(i, j + 1) + at(i, j + n - 1);
                let far = at(i + 1, j + 1)
                    + at(i + n - 1, j + 1)
                    + at(i + 1, j + n - 1)
                    + at(i + n - 1, j + n - 1);
                (4.0 * near + far - 20.0 * f[k]) / (6.0 * h * h)
            })
            .collect()
    };
    for _ in 0..2600 {
        let a: Vec<f64> = bend(&u).iter().zip(&u).map(|(l, u)| l + u).collect();
        let b = bend(&a);
        u.par_iter_mut().enumerate().for_each(|(k, x)| {
            *x += dt * (gain * *x - (a[k] + b[k]) + bias * *x * *x - *x * *x * *x);
        });
    }
    let (lo, hi) = u
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    u.iter().map(|x| 2.0 * (x - lo) / (hi - lo) - 1.0).collect()
}

/// Depth (m) of hollows after `years` of salt and spray: the growth at the rate `rate` (mm/year) slows down as
/// they reach the depth of the width of a cell, `wide`, where the salt is no longer washed in.
pub(super) fn eaten(years: f64, rate: f64, wide: f64) -> f64 {
    let deepest = 0.9 * wide;
    deepest * (1.0 - (-1e-3 * rate * years / deepest).exp())
}

pub(super) fn tafoni(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7AF1);
    let wide = 1e-2 * cx.get("cell");
    let deep = eaten(cx.time / YEAR, cx.get("rate"), wide);
    let n = 256usize;
    let table = hollows(n, seed);
    let cells = |a: f64, b: f64| {
        let (x, y) = (
            (a / wide * 8.0).rem_euclid(n as f64),
            (b / wide * 8.0).rem_euclid(n as f64),
        );
        let (i, j) = (x as usize % n, y as usize % n);
        let (s, t) = (x.fract(), y.fract());
        let at = |i: usize, j: usize| table[(j % n) * n + i % n];
        (at(i, j) * (1.0 - s) + at(i + 1, j) * s) * (1.0 - t)
            + (at(i, j + 1) * (1.0 - s) + at(i + 1, j + 1) * s) * t
    };
    // Block of sandstone, rounded, with beds.
    let (a, b, high) = (1.75, 1.05, 2.05);
    let round = 2.0 * PI * 1.45;
    let shape = |u: f64, h: f64| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let k = (c.abs().powf(3.0) + s.abs().powf(3.0)).powf(-1.0 / 3.0);
        let up = 1.75 * h;
        // Side below, cap above.
        let (q, y) = if up < 1.0 {
            (1.0 + 0.05 * (PI * up).sin(), 0.78 * up)
        } else {
            let t = 0.5 * PI * (up - 1.0) / 0.75;
            (t.cos().max(0.0).powf(0.75), 0.78 + 0.22 * t.sin().powf(0.9))
        };
        v(a * k * q * c, high * y - 0.12, -b * k * q * s)
    };
    let mut wall = Surf::grid(1250, 480, true, |u, h| {
        // More cells on the side that is looked at (+z, u near 0.75).
        let u = 0.75 + (u - 0.5) + 0.105 * (2.0 * PI * (u - 0.5)).sin() * -1.0;
        shape(u, h)
    });
    let centre = v(0.0, 0.7, 0.0);
    wall.v.par_iter_mut().for_each(|p| {
        let q = *p;
        let out = v(q.x / (a * a), (q.y - centre.y) * 0.45, q.z / (b * b)).normalized();
        let lumps = 0.13 * noise(seed + 1, q * 1.3, 3) + 0.022 * noise(seed + 2, q * 6.0, 4);
        let beds = 0.018
            * noise(
                seed + 3,
                v(0.5 * q.x, 9.0 * (q.y + 0.10 * q.x), 0.5 * q.z),
                3,
            );
        // Hollows are lengthened along the beds and gather in patches that stay damp.
        let turn = q.z.atan2(q.x) / (2.0 * PI) * round;
        let warp = 0.35 * wide * noise(seed + 4, q * (0.5 / wide), 2);
        let c = cells(0.82 * turn + warp, 1.15 * (q.y + 0.10 * q.x) + warp);
        let patch =
            step(-0.42, 0.10, noise(seed + 5, q * 1.15, 3) + 0.22) * step(0.92, 0.55, out.y);
        let size = 0.55 + 0.9 * (0.5 + 0.5 * noise(seed + 6, q * (0.45 / wide), 2));
        let pit = deep * size * patch * step(-0.62, 0.35, c);
        *p = q + out * (lumps + beds - pit);
    });
    let paint = |k: f64, seed: u32| {
        earth(
            &[
                [0.21 * k, 0.135 * k, 0.075 * k],
                [0.36 * k, 0.255 * k, 0.155 * k],
                [0.47 * k, 0.37 * k, 0.25 * k],
            ],
            0.7,
            0.0012,
            1.6e-4,
            seed,
        )
    };
    let mut primitives = vec![wall.round(paint(1.0, 1631)?)?];
    // Smaller blocks around it on the beach.
    let copies: Vec<HerdCopy> = (0..420u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let t = 2.0 * PI * u(0);
            let r = 1.0 + 7.0 * u(1);
            let big = 0.012 + 0.26 * u(2).powi(8);
            tumbled(
                &rng,
                i,
                2,
                8,
                big,
                v(1.85 * r * t.cos(), 0.15 * big, 1.25 * r * t.sin()),
            )
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 100, 8, 0.05, 4)?,
        copies,
        paint(0.8, 1632)?,
    ));
    Ok(primitives.into())
}

/// Calcium (mol/m³) in water that has taken up all the limestone it can under the share `co2` of carbon
/// dioxide in the air: balance of the charges at 25 °C, ideal solution (constants as in the lab of `echo-geo`).
pub(super) fn dissolved(co2: f64) -> f64 {
    let [henry, k1, k2, sp, w] =
        [-1.47, -6.35, -10.33, -8.48, -14.0].map(|e: f64| 10.0_f64.powf(e));
    let ions = |ph: f64| {
        let h = 10.0_f64.powf(-ph);
        let hco = henry * k1 * co2 / h;
        let co = hco * k2 / h;
        (sp / co, 2.0 * sp / co + h - hco - 2.0 * co - w / h)
    };
    let (mut lo, mut hi) = (4.0, 11.0);
    for _ in 0..70 {
        let m = 0.5 * (lo + hi);
        if ions(m).1 > 0.0 {
            lo = m;
        } else {
            hi = m;
        }
    }
    1e3 * ions(lo).0
}

/// Growth (m/year) of dripstone: water with the calcium of the soil gives off carbon dioxide in the cave. The
/// film passes on `α (c − c_eq)` with α = 1.3 × 10⁻⁷ m/s at 10 °C (Dreybrodt 1988, unverified); calcite has
/// 3.69 × 10⁻⁵ m³/mol.
pub(super) fn dripstone(soil: f64, cave: f64) -> f64 {
    1.3e-7 * (dissolved(soil) - dissolved(cave)).max(0.0) * 3.69e-5 * YEAR
}

/// Ideal stalactite of Short et al. (2005, *Phys. Rev. Lett.* 94, 018501): height above the tip for the radius
/// `ρ`, both in units of one length that the film sets (form quoted from memory, unverified).
pub(super) fn ideal(rho: f64) -> f64 {
    0.75 * rho.powf(4.0 / 3.0) - rho.powf(2.0 / 3.0) - rho.ln() / 3.0 + 0.25
}

pub(super) fn limestone_cave(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xCA7E);
    let rate = dripstone(1e-2 * cx.get("soil"), 1e-2 * cx.get("cave"));
    let age = cx.time / YEAR;
    let (a, b) = (9.0, 13.5);
    let gap = |x: f64, z: f64| {
        let q = (x / a).powi(2) + (z / b).powi(2);
        let wob = 0.35 * noise(seed, v(x, 0.0, z) * 0.22, 3);
        (1.0 + wob - q).max(-0.4)
    };
    let floor = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let g = gap(x, z);
        let basin = -0.75 * (-((x + 1.8) / 2.6).powi(2) - ((z - 3.2) / 3.4).powi(2)).exp();
        0.45 + basin
            + 2.4 * step(0.55, -0.1, g)
            + 0.35 * noise(seed + 1, p * 0.45, 4)
            + 0.035 * noise(seed + 2, p * 3.0, 4)
    };
    let roof = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let g = gap(x, z).max(0.0);
        let cracks = 0.9 * (1.0 - (noise(seed + 3, p * 0.33, 1).abs() * 5.0).min(1.0));
        0.35 + 6.1 * g.powf(0.45)
            + cracks * g.min(1.0)
            + 0.5 * noise(seed + 4, p * 0.5, 4)
            + 0.04 * noise(seed + 5, p * 3.5, 4)
    };
    let sheet = |up: bool| {
        let mut s = Surf::heights((1.35 * a, 1.35 * b), (560, 760), |x, z| {
            if up { roof(x, z) } else { floor(x, z) }
        });
        if up {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        s
    };
    let mut lower = sheet(false);
    let mut upper = sheet(true);
    // Where they pass each other the rock is solid.
    lower.v.iter_mut().for_each(|p| {
        let h = roof(p.x, p.z);
        p.y = p.y.min(h + 0.3);
    });
    upper.v.iter_mut().for_each(|p| {
        let h = floor(p.x, p.z);
        p.y = p.y.max(h - 0.3);
    });
    // Water drips where cracks bring it: rows of points.
    let mut drips: Vec<(V, f64)> = Vec::new();
    for i in 0..5200u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let (x, z) = (2.0 * a * (u(0) - 0.5), 2.0 * b * (u(1) - 0.5));
        let crack = noise(seed + 3, v(x, 0.0, z) * 0.33, 1).abs();
        if gap(x, z) < 0.12 || crack > 0.10 + 0.14 * u(2) {
            continue;
        }
        let start = 0.92 * u(3).powf(2.8);
        let own = 0.05 + 0.34 * start;
        if (x - CAVE.0[0]).hypot(z - CAVE.0[2]) < if start > 0.25 { 4.2 } else { 1.8 }
            || (start > 0.45 && (x - 0.2).abs() < 1.7 && z > 0.0)
            || drips
                .iter()
                .any(|d| (d.0.x - x).hypot(d.0.z - z) < 0.12 + 1.1 * (own + 0.34 * d.1))
        {
            continue;
        }
        drips.push((v(x, 0.0, z), start));
    }
    let (mut stone, mut straws) = (Surf::default(), Surf::default());
    for (i, (p, start)) in drips.iter().enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 2, k);
        let (y0, y1) = (floor(p.x, p.z), roof(p.x, p.z));
        let room = y1 - y0;
        if room < 0.4 {
            continue;
        }
        // The film is thickest at the tip: the tip grows several times as fast as the sides.
        let grown = rate * age * start;
        let long = (2.6 * grown).min(room + 0.2);
        if *start < 0.10 {
            // Straws: tubes as wide as a drop, 5 mm.
            let l = (0.05 + 9.0 * grown * u(1)).min(0.6 * room);
            straws.add(Surf::tube(
                &[v(p.x, y1 + 0.05, p.z), v(p.x, y1 - l, p.z)],
                7,
                |_| 0.0027,
            ));
            continue;
        }
        let unit = 0.016 + 0.045 * start;
        // Radius against the height above the tip, from the ideal form.
        let outline: Vec<(f64, f64)> = (0..=60)
            .map(|k| {
                let rho = 0.10 + 5.0 * (f64::from(k) / 60.0).powf(1.5);
                (
                    unit * rho,
                    1.35 * unit * (ideal(rho) - ideal(0.62)).max(0.0) * 2.6,
                )
            })
            .collect();
        let radius = |h: f64| {
            let k = outline
                .partition_point(|o| o.1 < h)
                .clamp(1, outline.len() - 1);
            let (p, q) = (outline[k - 1], outline[k]);
            let t = ((h - p.1) / (q.1 - p.1).max(1e-9)).clamp(0.0, 1.0);
            p.0 + (q.0 - p.0) * t
        };
        let ring = |y: f64, c: f64, s: f64, k: u64| {
            1.0 + 0.10 * noise(seed + 10 + k, v(2.0 * c, 3.0 * y, 2.0 * s) + *p, 3)
                + 0.045 * (2.0 * PI * y / 0.055 + 3.0 * noise(seed + 20, v(c, y, s), 2)).sin()
        };
        let foot = (0.62 * long).min(0.45 * room);
        // A mound grows where the drops land; it is as wide as the water can spread before it has lost its
        // calcium (Curl 1973): 5 to 20 cm.
        let wide = 0.055 + 0.16 * start * (0.7 + 0.6 * u(3));
        let joined = long + foot > 0.97 * room;
        let sides = if *start > 0.3 { 40 } else { 16 };
        if joined {
            let post = Surf::grid(sides, 110, true, |t, h| {
                let (s, c) = (2.0 * PI * t).sin_cos();
                let y = y0 - 0.12 + (room + 0.24) * h;
                let r = radius(0.30 * long.min(2.0) + (y1 - y).min(3.0) * -0.04 + 0.06)
                    .max(wide * 0.9)
                    * (1.0 + 0.9 * (-(y1 - y) / 0.35).exp() + 0.8 * (-(y - y0) / 0.25).exp());
                let r = r * ring(y, c, s, 0);
                v(p.x + r * c, y, p.z - r * s)
            });
            stone.add(post);
            continue;
        }
        let lean = v(0.03 * (u(4) - 0.5), 0.0, 0.03 * (u(5) - 0.5));
        stone.add(Surf::grid(sides, 64, true, |t, h| {
            let (s, c) = (2.0 * PI * t).sin_cos();
            let d = (long + 0.12) * h.powf(1.6);
            let r = if h == 0.0 {
                0.0
            } else {
                radius(d) * ring(d, c, s, 1)
            };
            let r = r * (1.0 + 0.8 * (-(long - d).max(0.0) / 0.18).exp());
            let q = v(p.x, y1 - long, p.z) + lean * (long - d);
            v(q.x + r * c, q.y + d, q.z - r * s)
        }));
        if foot > 0.05 {
            stone.add(Surf::grid(sides, 40, true, |t, h| {
                let (s, c) = (2.0 * PI * t).sin_cos();
                let down = 1.0 - h;
                // Round top, steep sides, spreading foot.
                let y = foot * (1.0 - down.powf(1.7));
                let r = wide
                    * (1.0 - (1.0 - (down / 0.35).min(1.0)).powi(2))
                        .max(0.0)
                        .sqrt()
                    * (1.0 + 0.45 * down + 0.8 * (-(y / 0.10)).exp());
                let r = r * ring(y, c, s, 2);
                v(
                    p.x + r * c,
                    y0 - 0.06 + (foot + 0.06) * y / foot,
                    p.z - r * s,
                )
            }));
        }
    }
    let calcite = |k: f64, wet: f64, seed: u32| -> Result<Material, String> {
        let c = |c: [f64; 3]| rgb::reflectance(c.map(|x| x * k));
        stuff::Kit {
            tones: vec![
                c([0.30, 0.17, 0.085]),
                c([0.55, 0.39, 0.235]),
                c([0.72, 0.60, 0.44]),
                c([0.82, 0.77, 0.67]),
            ],
            tone: stuff::grain(
                0.55,
                (0.0, 1.0),
                vec![
                    stuff::fractal([0.9, 1.6, 0.9], 6, 0.5, seed),
                    // Bands of wetter and drier years.
                    stuff::fractal([0.5, 0.05, 0.5], 3, 0.18, seed + 1),
                ],
            ),
            index: 1.45,
            alpha: stuff::grain(
                wet,
                (0.06, 0.8),
                vec![stuff::fractal([0.5; 3], 5, 0.25, seed + 2)],
            ),
            relief: Some(stuff::grain(
                0.0,
                (-1.0, 1.0),
                vec![stuff::fractal([0.05; 3], 6, 1.8e-3, seed + 3)],
            )),
            through: 0.0,
            lying: false,
        }
        .made()
    };
    let mut primitives = vec![
        lower.round(calcite(0.62, 0.40, 1641)?)?,
        upper.round(calcite(0.60, 0.5, 1645)?)?,
        stone.round(calcite(1.0, 0.27, 1649)?)?,
    ];
    if !straws.t.is_empty() {
        primitives.push(straws.round(calcite(1.08, 0.2, 1653)?)?);
    }
    // The pool stands at the level of the ground water: Dupuit's curve between two valleys 1 km apart.
    let rain = cx.get("rain") * 1e-3 / YEAR;
    let table = (25.0f64 + rain / cx.get("seep") / 1e-4 * 1e6 / 4.0).sqrt();
    let level = (table - 6.65).min(1.4);
    let pool = Surf::heights((1.3 * a, 1.3 * b), (2, 2), |_, _| level);
    primitives.push(pool.with(water(water_colour(0.02, 0.0), 0.8, 1.0e-3, 0.0, 1657)?)?);
    // Lamps of a show cave, hidden: warm white, 3500 K.
    let lamp = |at: V, r: f64, power: f64| {
        let glow = rgb::sampled(|l| {
            let x = 1.4388e-2 / (l.value() * 3500.0);
            let y: f64 = 1.4388e-2 / (0.55e-6 * 3500.0);
            power * (0.55e-6 / l.value()).powi(5) * (y.exp() - 1.0) / (x.exp() - 1.0)
        });
        Primitive::new(
            Shape::Sphere(Sphere::new(at, r)),
            Material::lambertian(flat(0.0)).with_emission_spectrum(glow),
        )
    };
    for (p, k) in [
        (v(4.9, 0.0, 7.6), 1.3),
        (v(-5.4, 0.0, 5.2), 1.2),
        (v(5.6, 0.0, -1.2), 1.3),
        (v(-5.2, 0.0, -5.5), 1.5),
        (v(2.2, 0.0, -9.5), 1.3),
    ] {
        let y = floor(p.x, p.z).max(level) + 0.45;
        primitives.push(lamp(v(p.x, y, p.z), 0.22, 1.2e9 * k));
    }
    // The soft light of the photographer, above and behind the camera.
    primitives.push(lamp(v(0.2, 3.3, 12.0), 0.55, 0.5e9));
    Ok(primitives.into())
}

/// Ground that floods build: `n × n` cells of the size `cell` with the start in the middle of row 0. Each flood
/// runs down the steepest ways, with some chance, and turns away from where it silted up. Where the slope is
/// less than the water needs to carry its load it drops some of it, where it is more it cuts.
pub(super) struct Floods {
    pub(super) n: usize,
    pub(super) h: Vec<f64>,
    /// How recently water has run over a cell, 0 to 1.
    pub(super) wet: Vec<f64>,
    /// When water last ran over a cell, 0 (never) to 1 (now).
    pub(super) last: Vec<f64>,
}

impl Floods {
    pub(super) fn run(
        n: usize,
        cell: f64,
        need: f64,
        sea: Option<f64>,
        floods: usize,
        load: f64,
        seed: u64,
        bed: impl Fn(usize, usize) -> f64,
    ) -> Self {
        let rng = Rng::new(seed, 0xF100);
        let mut h: Vec<f64> = (0..n * n).map(|k| bed(k % n, k / n)).collect();
        let mut wet = vec![0.0f64; n * n];
        let mut last = vec![0.0f64; n * n];
        for f in 0..floods {
            let (mut i, mut j) = (n as i64 / 2, 0i64);
            let (mut left, mut dir) = (load, (0i64, 1i64));
            h[n / 2] = h[n / 2].max(h[n + n / 2] + need * cell);
            // An old bed draws the next flood until it has silted up or stayed dry for long.
            wet.iter_mut().for_each(|w| *w *= 0.94);
            for s in 0..4 * n {
                let k = j as usize * n + i as usize;
                wet[k] = (wet[k] + 0.25).min(1.0);
                last[k] = (f + 1) as f64 / floods as f64;
                let mut best = (f64::NEG_INFINITY, 0i64, 0i64);
                for (a, b) in (0..9).map(|q| (q % 3 - 1, q / 3 - 1)) {
                    let (x, y) = (i + a, j + b);
                    if (a == 0 && b == 0) || x < 0 || x >= n as i64 || y < 0 || y >= n as i64 {
                        continue;
                    }
                    let l = cell * ((a * a + b * b) as f64).sqrt();
                    let drop = (h[k] - h[y as usize * n + x as usize]) / l;
                    let ahead = (a * dir.0 + b * dir.1) as f64;
                    let chance = rng.uniform_f64(f as u32, s as u32, ((a + 1) * 3 + b + 1) as u32);
                    let old = wet[y as usize * n + x as usize];
                    let want = drop / need + 0.55 * ahead + 1.3 * chance + 0.8 * old;
                    if want > best.0 {
                        best = (want, a, b);
                    }
                }
                let (a, b) = (best.1, best.2);
                let next = (j + b) as usize * n + (i + a) as usize;
                let l = cell * ((a * a + b * b) as f64).sqrt();
                let slope = (h[k] - h[next]) / l;
                if let Some(level) = sea
                    && h[k] < level - 0.4
                {
                    // Still water: the load falls out within a few cells and fills the sea up to its level.
                    let give = (0.45 * left).min(level + 0.15 - h[k]);
                    h[k] += give;
                    left -= give;
                } else {
                    let give =
                        (0.35 * (need - slope) * l).clamp((-0.25 * need * cell).max(-left), left);
                    h[k] += give;
                    left -= give;
                }
                if left <= 1e-6 * load || (sea.is_none() && next / n == n - 1) {
                    break;
                }
                dir = (a, b);
                i += a;
                j += b;
                if i <= 0 || i >= n as i64 - 1 || j >= n as i64 - 1 {
                    break;
                }
            }
        }
        Self { n, h, wet, last }
    }

    /// Value of a table between the cells.
    pub(super) fn between(&self, f: &[f64], x: f64, y: f64) -> f64 {
        let n = self.n;
        let (x, y) = (
            x.clamp(0.0, n as f64 - 1.001),
            y.clamp(0.0, n as f64 - 1.001),
        );
        let (i, j) = (x as usize, y as usize);
        let (s, t) = (x - i as f64, y - j as f64);
        (f[j * n + i] * (1.0 - s) + f[j * n + i + 1] * s) * (1.0 - t)
            + (f[(j + 1) * n + i] * (1.0 - s) + f[(j + 1) * n + i + 1] * s) * t
    }
}

pub(super) fn alluvial_fan(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xA1F);
    let need = cx.get("slope").to_radians().tan();
    let (n, cell) = (240usize, 14.0);
    let built = Floods::run(
        n,
        cell,
        need,
        None,
        cx.count("floods"),
        cx.get("load"),
        seed,
        |i, j| {
            let x = (i as f64 - 0.5 * n as f64) * cell;
            let z = j as f64 * cell;
            // Valley floor that slopes away gently, and across.
            -0.006 * z + 1.2 * noise(seed + 1, v(x, 0.0, z) * (1.0 / 220.0), 4)
        },
    );
    let base = built.h.iter().copied().fold(f64::INFINITY, f64::min);
    // The steps from cell to cell have eight directions; real channels wander.
    let spot = |x: f64, z: f64| {
        let p = v(x, 0.0, z) * (1.0 / 150.0);
        let bend = step(0.0, 160.0, z) * 26.0;
        (
            (x + bend * noise(seed + 12, p, 3)) / cell + 0.5 * n as f64,
            (z + bend * noise(seed + 13, p, 3)) / cell,
        )
    };
    let edge = 0.5 * n as f64 * cell;
    let long = n as f64 * cell;
    let fan = |x: f64, z: f64| {
        let (a, b) = spot(
            x.clamp(-edge + 20.0, edge - 20.0),
            z.clamp(0.0, long - 20.0),
        );
        built.between(&built.h, a, b) - base
    };
    let mountain = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        // Steep front of a range that a fault lifts, cut by a gorge that feeds the fan.
        let front = 60.0 * noise(seed + 2, v(x / 420.0, 0.0, 0.0), 3);
        let back = (-(z + 25.0 + front)).max(0.0);
        let gorge_line = 90.0 * noise(seed + 3, v(0.0, 0.0, z / 600.0), 2) * step(0.0, 500.0, back);
        let gorge = ((x - gorge_line).abs() - 28.0).max(0.0);
        let ridge = 1.0
            - 1.3 * noise(seed + 4, p * (1.0 / 780.0), 1).abs()
            - 0.55 * noise(seed + 5, p * (1.0 / 330.0), 1).abs()
            - 0.26 * noise(seed + 6, p * (1.0 / 130.0), 1).abs()
            - 0.10 * noise(seed + 7, p * (1.0 / 50.0), 2).abs();
        let rise = 1150.0 * (1.0 - (-back / 1100.0).exp()) * (0.45 + 0.75 * ridge);
        let wall = 0.85 * gorge + 10.0;
        rise.max(0.0).min(wall + 0.10 * back)
    };
    let ground = |x: f64, z: f64| {
        let far = step(edge - 300.0, edge, x.abs()).max(step(long - 500.0, long - 30.0, z));
        let plain = fan(0.0, long - 60.0) * 0.6;
        let f = fan(x, z.max(0.0)) * (1.0 - far) + plain * far;
        let rough = 0.8 * noise(seed + 8, v(x, 0.0, z) * (1.0 / 24.0), 4);
        let beyond = 420.0
            * step(6000.0, 14_000.0, z.hypot(x))
            * (0.6 + 0.6 * noise(seed + 9, v(x, 0.0, z) * (1.0 / 2400.0), 4));
        f + mountain(x, z) + rough + beyond
    };
    let wet = |x: f64, z: f64| {
        if z < 0.0 {
            let line =
                90.0 * noise(seed + 3, v(0.0, 0.0, z / 600.0), 2) * step(0.0, 500.0, -z - 25.0);
            return step(34.0, 12.0, (x - line).abs());
        }
        let (a, b) = spot(x, z);
        step(0.984, 0.993, built.between(&built.last, a, b))
    };
    let old = |x: f64, z: f64| {
        let (a, b) = spot(x, z.max(0.0));
        built.between(&built.last, a, b)
    };
    let land = vista(FAN, (900.0, 30_000.0), (1050, 760), ground);
    let mut primitives = painted(
        &land,
        |m, up| {
            let on = m.x.abs() < edge && m.z < long;
            let w = if on { wet(m.x, m.z) } else { 0.0 };
            let ragged = 0.18 * noise(seed + 10, m * (1.0 / 30.0), 4);
            if up.y < 0.86 && m.z < 60.0 {
                1
            } else if w + ragged > 0.5 {
                0
            } else if m.z < 0.0 || !on {
                if on { 2 } else { 4 }
            } else if old(m.x, m.z) < 0.08 {
                4
            } else if old(m.x, m.z) + 0.5 * ragged > 0.86 {
                3
            } else {
                2
            }
        },
        vec![
            // Fresh gravel of the last floods.
            earth(
                &[
                    [0.36, 0.33, 0.28],
                    [0.48, 0.445, 0.385],
                    [0.58, 0.545, 0.49],
                ],
                60.0,
                2.0,
                0.25,
                1661,
            )?,
            earth(
                &[
                    [0.12, 0.078, 0.05],
                    [0.20, 0.138, 0.092],
                    [0.30, 0.22, 0.155],
                ],
                180.0,
                6.0,
                1.6,
                1662,
            )?,
            // Older ground, darkened by desert varnish.
            earth(
                &[
                    [0.085, 0.064, 0.046],
                    [0.14, 0.108, 0.078],
                    [0.20, 0.158, 0.116],
                ],
                150.0,
                3.0,
                0.3,
                1663,
            )?,
            earth(
                &[
                    [0.18, 0.145, 0.105],
                    [0.27, 0.225, 0.165],
                    [0.36, 0.31, 0.24],
                ],
                90.0,
                2.5,
                0.3,
                1664,
            )?,
            // Plain with thin grass.
            earth(
                &[
                    [0.10, 0.10, 0.052],
                    [0.165, 0.155, 0.085],
                    [0.26, 0.225, 0.135],
                ],
                260.0,
                4.0,
                0.3,
                1666,
            )?,
        ],
    )?;
    // Bushes, more of them where water passes below ground.
    let bushes: Vec<HerdCopy> = (0..42_000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let (x, z) = (1.9 * edge * (u(0) - 0.5), long * u(1) * 0.95);
            let near = wet(x, z);
            let keep = 0.16 + 0.75 * step(0.10, 0.02, old(x, z)) + 0.5 * near * (1.0 - near);
            (u(2) < keep && near < 0.55).then(|| {
                tumbled(
                    &rng,
                    i,
                    2,
                    5,
                    0.7 + 1.6 * u(3) * u(3),
                    v(x, ground(x, z) + 0.3, z),
                )
            })
        })
        .collect();
    primitives.push(herd(
        rocks(&rng, 110, 5, 0.35, 2)?,
        bushes,
        earth(
            &[
                [0.025, 0.034, 0.015],
                [0.05, 0.062, 0.026],
                [0.085, 0.095, 0.045],
            ],
            40.0,
            0.2,
            0.05,
            1665,
        )?,
    ));
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 25_000.0, 2.2e-5)?],
        ..Parts::default()
    })
}

pub(super) fn delta(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (n, cell) = (260usize, 24.0);
    let need = 1e-3 * cx.get("slope");
    let shore = 40usize;
    let deep = cx.get("deep");
    let built = Floods::run(
        n,
        cell,
        need,
        Some(0.0),
        cx.count("floods"),
        cx.get("load"),
        seed,
        |i, j| {
            let x = (i as f64 - 0.5 * n as f64) * cell;
            let z = (j as f64 - shore as f64) * cell;
            let line = z + 260.0 * noise(seed + 1, v(x / 1500.0, 0.0, 0.0), 3);
            if line < 0.0 {
                1.3 - 0.0011 * line + 0.05 * noise(seed + 2, v(x, 0.0, z) * (1.0 / 260.0), 3)
            } else {
                (-0.02 * line).max(-deep)
            }
        },
    );
    let edge = 0.5 * n as f64 * cell;
    let (near, far) = (-(shore as f64) * cell, (n - shore) as f64 * cell);
    let spot = |x: f64, z: f64| {
        let p = v(x, 0.0, z) * (1.0 / 280.0);
        let bend = step(near, near + 300.0, z) * 55.0;
        (
            (x + bend * noise(seed + 12, p, 3)) / cell + 0.5 * n as f64,
            (z + bend * noise(seed + 13, p, 3)) / cell + shore as f64,
        )
    };
    let at = |f: &[f64], x: f64, z: f64| {
        let (a, b) = spot(x, z);
        built.between(f, a, b)
    };
    // Reaches with water: where the last floods ran.
    let river = |x: f64, z: f64| {
        if z < near + 30.0 {
            let line = 120.0
                * noise(seed + 3, v(0.0, 0.0, (z - near) / 900.0), 2)
                * step(0.0, 900.0, near - z);
            return step(75.0, 25.0, (x - line).abs());
        }
        if x.abs() > edge - 40.0 || z > far - 40.0 {
            return 0.0;
        }
        step(0.9945, 0.9975, at(&built.last, x, z))
    };
    // Silt that the mouths let out: spread from the wet cells at the shore, carried along by the coastal current.
    let mouths: Vec<(f64, f64, f64)> = (0..n * n)
        .filter(|&k| {
            built.last[k] > 0.9985 && built.h[k] < 0.35 && built.h[k] > -6.0 && k / n > shore
        })
        .map(|k| {
            (
                ((k % n) as f64 - 0.5 * n as f64) * cell,
                ((k / n) as f64 - shore as f64) * cell,
                1.0,
            )
        })
        .collect();
    let every = (mouths.len() / 70).max(1);
    let share = every as f64 / 40.0;
    let silt = |x: f64, z: f64| {
        let warp = 230.0 * noise(seed + 4, v(x, 0.0, z) * (1.0 / 700.0), 5);
        mouths
            .iter()
            .step_by(every)
            .map(|m| {
                let (dx, dz) = (x - m.0 + 0.4 * warp, z - m.1 + warp);
                let along = dx - 0.75 * dz.max(0.0);
                w_exp(along / 330.0, dz / 520.0) * m.2 * share
            })
            .sum::<f64>()
    };
    let ground = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let inside = x.abs() < edge - 40.0 && z > near + 30.0 && z < far - 40.0;
        let h = if inside {
            at(&built.h, x, z)
        } else {
            let line = z + 260.0 * noise(seed + 1, v(x / 1500.0, 0.0, 0.0), 3);
            if line < 0.0 {
                1.3 - 0.0011 * line.max(-9000.0)
            } else {
                (-0.02 * line).max(-deep)
            }
        };
        let hills = 260.0
            * step(5000.0, 11_000.0, -z)
            * (0.6 + 0.7 * noise(seed + 5, p * (1.0 / 2100.0), 5)).max(0.0);
        let cut = 2.2
            * step(
                0.30,
                0.62,
                river(x, z) + 0.12 * noise(seed + 6, p * (1.0 / 60.0), 3),
            );
        h.clamp(-deep, 6.0 + h.max(0.0).min(9.0)) + hills - cut
            + 0.35 * noise(seed + 7, p * (1.0 / 90.0), 4)
    };
    let land = vista(DELTA, (1800.0, 60_000.0), (1000, 760), ground);
    let mut primitives = painted(
        &land,
        |m, _| {
            let wetness = river(m.x, m.z);
            if m.y < 0.16 + 0.10 * noise(seed + 8, m * (1.0 / 80.0), 3) || wetness > 0.35 {
                0
            } else if m.y < 0.9 + 0.7 * noise(seed + 9, m * (1.0 / 260.0), 4) {
                1
            } else {
                2
            }
        },
        vec![
            earth(
                &[
                    [0.13, 0.10, 0.068],
                    [0.21, 0.17, 0.115],
                    [0.29, 0.245, 0.175],
                ],
                120.0,
                4.0,
                0.2,
                1671,
            )?,
            earth(
                &[
                    [0.035, 0.055, 0.018],
                    [0.065, 0.088, 0.030],
                    [0.105, 0.115, 0.048],
                ],
                240.0,
                5.0,
                0.8,
                1672,
            )?,
            stuff::hillside(1673)?,
        ],
    )?;
    // The sea in shades from clear to the brown of the river.
    let mut sea = vista(DELTA, (1800.0, 60_000.0), (700, 560), |_, _| 0.0);
    sea.t.retain(|t| {
        t.iter().any(|&i| {
            let p = sea.v[i as usize];
            ground(p.x, p.z) < 0.3
        })
    });
    let shades = 14;
    let load: Vec<f64> = (0..shades).map(|k| 1.2e-4 * 1.7f64.powi(k)).collect();
    let shade = |m: V| {
        if m.z.abs() > 12_000.0 || m.x.abs() > 12_000.0 {
            return 0;
        }
        let s = silt(m.x, m.z).max(1.3 * river(m.x, m.z));
        let q = s * 0.16 * (1.0 + 0.25 * noise(seed + 11, m * (1.0 / 70.0), 3));
        load.iter()
            .position(|&l| q < l * 1.3)
            .unwrap_or(shades as usize - 1)
    };
    let paints = load
        .iter()
        .map(|&l| water(water_colour(1.2, l), 28.0, 0.16, 0.10, 1674))
        .collect::<Result<Vec<_>, _>>()?;
    primitives.extend(painted(&sea, |m, _| shade(m), paints)?);
    Ok(Parts {
        primitives,
        volumes: vec![haze(v(0.0, 0.0, 0.0), 40_000.0, 1.5e-5)?],
        ..Parts::default()
    })
}

/// Spreading of silt around a mouth: to the sides and out to sea.
fn w_exp(a: f64, b: f64) -> f64 {
    if b < -0.5 {
        return 0.0;
    }
    (-(a * a) - b.abs() * 1.3).exp()
}

/// Bare rock of high mountains, grey, with cracks and gullies of the size `size`.
pub(super) fn rock_wall(size: f64, seed: u32) -> Result<Material, String> {
    let c = |k: f64| rgb::reflectance([0.98 * k, 0.94 * k, 0.88 * k]);
    stuff::Kit {
        tones: vec![c(0.05), c(0.12), c(0.21)],
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![
                stuff::fractal([size; 3], 9, 0.4, seed),
                stuff::fractal([0.8 * size, 0.12 * size, 0.8 * size], 4, 0.2, seed + 1),
            ],
        ),
        index: 1.4,
        alpha: Grain::even(0.8),
        relief: Some(stuff::grain(
            0.0,
            (-100.0, 100.0),
            vec![stuff::fractal([0.35 * size; 3], 8, 0.05 * size, seed + 2)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}
