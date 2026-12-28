//! Soft things: milk that sets, foam that dies, bands in a gel, grains under the microscope.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Temperature};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::ScalarField;
use echo_soft::colloid::aggregation::perikinetic_kernel;
use echo_soft::colloid::electrophoresis::electrophoretic_velocity;
use echo_soft::colloid::{DynamicViscosity, ElectricField, Mobility};
use echo_thermo::kinetic::brownian::stokes_einstein_diffusivity;

use super::kit::{BACKDROP, copy, dice, image, laid, normal, paint, smooth, stage, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{bare, metal, soapy};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Time (s) at which clusters of casein fill the milk. Smoluchowski (1917) with equal kernels: the mean number
/// of micelles in a cluster is `1 + k N₀ t / (2 W)`; clusters of the dimension 2.1 take up `φ n^(3/2.1 − 1)`.
pub(super) fn setting_time(
    share: f64,
    radius: f64,
    kelvin: f64,
    slower: f64,
) -> Result<f64, String> {
    let r = Length::new(radius);
    let k = perikinetic_kernel(
        r,
        r,
        Temperature::new(kelvin),
        DynamicViscosity::new(0.8e-3),
    )
    .map_err(text)?
    .value()
        / slower;
    let n0 = share / (4.0 / 3.0 * PI * radius.powi(3));
    let full = share.powf(-1.0 / (3.0 / 2.1 - 1.0));
    Ok((full - 1.0) * 2.0 / (k * n0))
}

fn cheese_curd(cx: &Cx) -> Result<Parts, String> {
    let set = setting_time(
        cx.get("casein") * 1e-2,
        100e-9,
        cx.get("temperature") + 273.15,
        cx.get("slower"),
    )?;
    // Cut when it has become as firm as at twice that time.
    let after = cx.time - 2.0 * set;
    let (r, level) = (0.105, 0.085);
    let size = cx.get("cube") * 1e-3;
    let rng = Rng::new(3, 0xC4EE);
    let curd = stuff::Kit {
        tones: vec![
            crate::rgb::reflectance([0.8, 0.765, 0.65]),
            crate::rgb::reflectance([0.9, 0.875, 0.78]),
        ],
        tone: stuff::grain(
            0.6,
            (0.0, 1.0),
            vec![stuff::fractal([0.008; 3], 4, 0.4, 192)],
        ),
        index: 1.36,
        alpha: stuff::grain(
            0.2,
            (0.05, 0.5),
            vec![stuff::fractal([0.004; 3], 3, 0.1, 193)],
        ),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.003; 3], 4, 1.0e-4, 194)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    let disc = |y: f64| {
        Surf::grid(160, 40, true, |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let q = (r - 0.0005) * (1.0 - b);
            v(q * c, y + 0.0012 * (-(r - q) / 0.0018).exp(), -q * s)
        })
    };
    let mut parts = Vec::new();
    if after <= 0.0 {
        parts.push(disc(level).round(paint([0.88, 0.86, 0.78], 0.02)?)?);
    } else {
        // Whey is squeezed out: up to 45 % of the volume over half an hour or so (unverified).
        let left = 1.0 - 0.45 * (1.0 - (-after / 1500.0).exp());
        let shrink = left.cbrt();
        let slack = 1.0 - shrink;
        let shapes = (0..10u64)
            .map(|k| {
                let mut fine = Surf::default();
                for axis in 0..3 {
                    for side in [-1.0, 1.0] {
                        fine.add(Surf::grid(12, 12, false, |a, c| {
                            let (a, c) = (side * (a - 0.5), c - 0.5);
                            let p = match axis {
                                0 => v(0.5 * side, a, c),
                                1 => v(c, 0.5 * side, a),
                                _ => v(a, c, 0.5 * side),
                            };
                            let e = 0.05 + 0.6 * slack;
                            let core = |t: f64| t.clamp(-0.5 + e, 0.5 - e);
                            let q = v(core(p.x), core(p.y), core(p.z));
                            let d = p - q;
                            let l = d.norm();
                            let p = if l > 1e-9 { q + d * (e / l) } else { p };
                            let w = 0.02 + 0.35 * slack;
                            p + v(
                                noise(700 + 3 * k, p * 1.7, 2),
                                noise(701 + 3 * k, p * 1.7, 2),
                                noise(702 + 3 * k, p * 1.7, 2),
                            ) * w
                        }));
                    }
                }
                shared(fine, true)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut cubes = Vec::new();
        let m = (r / size) as i32 + 1;
        for layer in 0..3 {
            for j in -m..=m {
                for i in -m..=m {
                    let u = dice(&rng, ((j + 50) * 101 + i + 50) as usize, layer as u32);
                    let at = v(f64::from(i) * size, 0.0, f64::from(j) * size);
                    if at.x.hypot(at.z) > r - 0.45 * size {
                        continue;
                    }
                    // Freed cubes sink, turn and drift a little.
                    let free = slack * 5.0;
                    let p = at * (1.0 - 0.35 * slack)
                        + v(u(0) - 0.5, 0.0, u(1) - 0.5) * (size * 0.55 * free);
                    let y =
                        level - size * (0.5 + f64::from(layer)) - size * slack * (0.2 + 1.3 * u(2));
                    let tilt = 0.9 * free * (u(3) - 0.5);
                    cubes.push(HerdCopy {
                        rotation: upright(
                            v(tilt, 1.0, 0.9 * free * (u(4) - 0.5)),
                            0.8 * free * (u(5) - 0.5),
                        ),
                        ..copy(
                            ((10.0 * u(6)) as usize).min(9),
                            v(p.x, y, p.z),
                            size * shrink * 0.985,
                        )
                    });
                }
            }
        }
        parts.push(herd(shapes, cubes, curd));
        // Whey: thin, greenish yellow, cloudy with what is left of the fat.
        parts.push(
            disc(level - 0.5 * size * (5.0 * slack).min(1.0) - 0.0006)
                .round(paint([0.5, 0.51, 0.27], 0.01)?)?,
        );
    }
    let pot = Surf::lathe(
        &[
            (0.0, 0.0),
            (r - 0.008, 0.0),
            (r, 0.008),
            (r + 0.0012, 0.03),
            (r + 0.0012, 0.112),
            (r + 0.005, 0.114),
            (r + 0.0055, 0.1155),
            (r + 0.004, 0.117),
            (r, 0.1155),
            (r - 0.0002, 0.03),
            (r - 0.009, 0.003),
            (0.0, 0.002),
        ],
        200,
    );
    parts.push(pot.round(metal("Fe", 0.16)?)?);
    let mut grips = Surf::default();
    for s in [-1.0, 1.0] {
        let path: Vec<V> = (0..=20)
            .map(|i| {
                let a = PI * (f64::from(i) / 20.0 - 0.5);
                v(s * (r + 0.001 + 0.032 * a.cos()), 0.095, 0.036 * a.sin())
            })
            .collect();
        grips.add(Surf::tube(&path, 14, |_| 0.0042));
    }
    parts.push(grips.round(metal("Fe", 0.12)?)?);
    stage(cx, parts.into(), stuff::oak(0.5, 195)?)
}

/// Bubble of a heap of foam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Bubble {
    pub(super) at: V,
    pub(super) r: f64,
}

/// Heap of `count` bubbles of about the radius `size` (m) after `time`: each wall lasts for a random time with
/// the mean `life`; when it breaks, the bubble joins the one next to it, and the heap settles.
pub(super) fn heap(count: usize, size: f64, life: f64, time: f64, seed: u64) -> Vec<Bubble> {
    let rng = Rng::new(seed, 0xF0A3);
    let wide = size * (count as f64).cbrt() * 1.9;
    let mut b: Vec<Bubble> = (0..count)
        .map(|i| {
            let u = dice(&rng, i, 0);
            let (q, a) = (wide * u(0).sqrt(), 2.0 * PI * u(1));
            Bubble {
                at: v(
                    q * a.cos(),
                    size + wide * 1.1 * u(2) * (1.0 - 0.6 * q / wide),
                    q * a.sin(),
                ),
                r: size * (0.42 * normal(u(3), u(4))).exp().clamp(0.45, 1.9),
            }
        })
        .collect();
    settle(&mut b, size, 500);
    let mut ends: Vec<(f64, usize)> = (0..count)
        .map(|i| {
            (
                -life * (1.0 - rng.uniform_f64(i as u32, 1, 0)).max(1e-12).ln(),
                i,
            )
        })
        .collect();
    ends.sort_by(|p, q| p.0.total_cmp(&q.0));
    let mut alive = vec![true; count];
    for (end, i) in ends {
        if end > time {
            break;
        }
        let next = (0..count).filter(|&k| k != i && alive[k]).min_by(|&p, &q| {
            let d = |k: usize| (b[k].at - b[i].at).norm() - b[k].r;
            d(p).total_cmp(&d(q))
        });
        let Some(k) = next else { break };
        let (p, q) = (b[i].r.powi(3), b[k].r.powi(3));
        b[k].at = (b[i].at * p + b[k].at * q) * (1.0 / (p + q));
        b[k].r = (p + q).cbrt();
        alive[i] = false;
        let mut some: Vec<Bubble> = (0..count).filter(|&k| alive[k]).map(|k| b[k]).collect();
        settle(&mut some, size, 40);
        for (k, s) in (0..count).filter(|&k| alive[k]).zip(some) {
            b[k] = s;
        }
    }
    (0..count).filter(|&k| alive[k]).map(|k| b[k]).collect()
}

/// Lets bubbles push each other away until they overlap a little, and sink on the plate and to the middle.
fn settle(b: &mut [Bubble], size: f64, steps: usize) {
    for _ in 0..steps {
        let move_: Vec<V> = (0..b.len())
            .map(|i| {
                let p = b[i];
                let mut f = v(-0.004 * p.at.x, -0.05 * size, -0.004 * p.at.z);
                for (k, q) in b.iter().enumerate() {
                    if k == i {
                        continue;
                    }
                    let d = p.at - q.at;
                    let l = d.norm().max(1e-9);
                    // Foam of about 5 % water: centres at 0.84 of the sum of the radii.
                    let over = 0.84 * (p.r + q.r) - l;
                    if over > 0.0 {
                        f = f + d * (0.28 * over / l);
                    }
                }
                let low = 0.6 * p.r - p.at.y;
                if low > 0.0 {
                    f.y += 0.5 * low;
                }
                f
            })
            .collect();
        for (p, m) in b.iter_mut().zip(move_) {
            p.at = p.at + m;
        }
    }
}

/// Walls of the foam: flat films where two bubbles meet, caps outside, and the threads of water where films meet.
fn walls(b: &[Bubble]) -> (Surf, Surf) {
    let (mut film, mut thread) = (Surf::default(), Surf::default());
    for (i, p) in b.iter().enumerate() {
        // Planes on which the two spheres meet: normal and distance from the middle.
        let mut near: Vec<(usize, V, f64)> = Vec::new();
        for (k, q) in b.iter().enumerate() {
            let d = q.at - p.at;
            let l = d.norm();
            if k != i && l < p.r + q.r && l > (p.r - q.r).abs() {
                near.push((
                    k,
                    d * (1.0 / l),
                    (l * l + p.r * p.r - q.r * q.r) / (2.0 * l),
                ));
            }
        }
        near.push((usize::MAX, v(0.0, -1.0, 0.0), p.at.y - 2e-4));
        let reach = |n: V| {
            near.iter()
                .filter(|(_, m, d)| n.dot(*m) * p.r > *d)
                .map(|(_, m, d)| d / n.dot(*m))
                .fold(p.r, f64::min)
        };
        let ball = super::kit::ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 26);
        let far: Vec<f64> = ball.v.iter().map(|n| reach(n.normalized())).collect();
        let base = film.v.len() as u32;
        film.v.extend(
            ball.v
                .iter()
                .zip(&far)
                .map(|(n, r)| p.at + n.normalized() * *r),
        );
        film.t.extend(
            ball.t
                .iter()
                .filter(|t| t.iter().any(|&k| far[k as usize] >= p.r - 1e-12))
                .map(|t| t.map(|k| k + base)),
        );
        for (k, n, d) in &near {
            if *k == usize::MAX || *k < i {
                continue;
            }
            let wide = (p.r * p.r - d * d).max(0.0).sqrt();
            let e = crate::shapes::perpendicular(*n);
            let f = n.cross(e);
            let mid = p.at + *n * *d;
            let mut face: Vec<V> = (0..40)
                .map(|s| {
                    let (s, c) = (2.0 * PI * f64::from(s) / 40.0).sin_cos();
                    mid + (e * c + f * s) * wide
                })
                .collect();
            for (o, m, h) in &near {
                if o == k {
                    continue;
                }
                let side = |q: V| (q - p.at).dot(*m) - h;
                let old = std::mem::take(&mut face);
                for (a, b) in old.iter().zip(old.iter().cycle().skip(1)) {
                    let (s, t) = (side(*a), side(*b));
                    if s <= 0.0 {
                        face.push(*a);
                    }
                    if (s < 0.0) != (t < 0.0) && (s - t).abs() > 1e-15 {
                        face.push(*a + (*b - *a) * (s / (s - t)));
                    }
                }
                if face.len() < 3 {
                    break;
                }
            }
            if face.len() < 3 {
                continue;
            }
            let c = face.iter().fold(v(0.0, 0.0, 0.0), |s, q| s + *q) * (1.0 / face.len() as f64);
            let at = film.v.len() as u32;
            film.v.push(c);
            film.v.extend(&face);
            let m = face.len() as u32;
            for s in 0..m {
                film.push(at, at + 1 + s, at + 1 + (s + 1) % m);
            }
            for (a, b) in face.iter().zip(face.iter().cycle().skip(1)) {
                if (*a - *b).norm() > 1e-5 {
                    thread.add(Surf::tube(&[*a, *b], 6, |_| 1.1e-4));
                }
            }
        }
    }
    (film, thread)
}

fn soap_foam(cx: &Cx) -> Result<Parts, String> {
    let b = heap(
        cx.count("bubbles"),
        cx.get("size") * 0.5e-3,
        cx.get("life"),
        cx.time,
        cx.count("seed") as u64,
    );
    let lift = 0.0052;
    let (mut film, mut thread) = walls(&b);
    film.map(|p| p + v(0.0, lift, 0.0));
    thread.map(|p| p + v(0.0, lift, 0.0));
    let top = b.iter().map(|b| b.at.y + b.r).fold(0.01, f64::max) + lift;
    // Water runs down: films are thin at the top.
    let thick = cx.get("film") * 1e-9;
    let field = crate::fields::tabulate(v(-0.1, 0.0, -0.1), v(0.1, top, 0.1), 40, |p| {
        thick * (1.35 - 0.9 * (p.y / top).clamp(0.0, 1.0))
    })?;
    let plate = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.05, 0.0),
            (0.085, 0.009),
            (0.105, 0.0145),
            (0.107, 0.016),
            (0.105, 0.017),
            (0.083, 0.0115),
            (0.055, 0.004),
            (0.0, 0.0035),
        ],
        200,
    );
    let puddle = Surf::lathe(&[(0.064, 0.0045), (0.062, 0.0052), (0.0, 0.0053)], 120);
    let parts = vec![
        film.with(bare(vec![soapy(ScalarField::Grid(std::sync::Arc::new(
            field,
        )))?]))?,
        thread.round(paint([0.5, 0.52, 0.54], 0.02)?)?,
        plate.round(stuff::glaze([0.02, 0.028, 0.05], 0.05, 201)?)?,
        puddle.round(paint([0.02, 0.028, 0.045], 0.0)?)?,
    ];
    stage(cx, parts.into(), stuff::walnut(0.5, 202)?)
}

/// Mobility (m²/(V s)) of DNA of `kbp` thousand pairs in agarose of 1 %: between short pieces that slip through
/// and long ones that are pulled along their length, `1/μ = 1/μ_L − (1/μ_L − 1/μ_S) exp(−L/γ)` (van Winkle,
/// Beheshti & Rill 2002; the three numbers are unverified).
pub(super) fn mobility(kbp: f64) -> f64 {
    let (short, long, gamma) = (3.0e-8, 0.55e-8, 8.0);
    1.0 / (1.0 / long - (1.0 / long - 1.0 / short) * (-kbp / gamma).exp())
}

fn electrophoresis(cx: &Cx) -> Result<Parts, String> {
    let field = cx.get("field") * 100.0;
    let (wide, long) = (0.075, 0.1);
    let from = 0.012;
    // Pieces in each lane: length (kbp) and mass (ng).
    let ladder: Vec<(f64, f64)> = [
        (10.0, 42.0),
        (8.0, 42.0),
        (6.0, 50.0),
        (5.0, 42.0),
        (4.0, 33.0),
        (3.0, 125.0),
        (2.0, 48.0),
        (1.5, 36.0),
        (1.0, 42.0),
        (0.5, 42.0),
    ]
    .to_vec();
    let lanes: Vec<Vec<(f64, f64)>> = vec![
        ladder.clone(),
        vec![(5.4, 140.0)],
        vec![(3.1, 90.0), (2.3, 65.0)],
        vec![(4.2, 60.0), (1.2, 30.0)],
        vec![(5.4, 45.0), (3.1, 45.0), (2.3, 35.0)],
        vec![(0.75, 80.0)],
        vec![(2.7, 130.0), (0.75, 40.0)],
        ladder,
    ];
    let bands: Vec<Vec<(f64, f64, f64)>> = lanes
        .iter()
        .map(|lane| {
            lane.iter()
                .map(|&(kbp, ng)| {
                    let u = electrophoretic_velocity(
                        Mobility::new(mobility(kbp)),
                        ElectricField::new(field),
                    )
                    .map_err(text)?
                    .value();
                    // Width of the well and spreading (some 10⁻¹¹ m²/s, more for short ones; unverified).
                    let w = (4.0e-4f64.powi(2) + 2.0 * 1.6e-11 / kbp.sqrt() * cx.time).sqrt();
                    Ok((from + u * cx.time, w, ng))
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .collect::<Result<_, _>>()?;
    let pitch = wide * 0.88 / lanes.len() as f64;
    let glow = image([900, 1200], |a, b| {
        let (x, y) = (wide * a, long * b);
        let mut s = 0.0025 + 0.001 * noise(211, v(x, 0.0, y) * 60.0, 3);
        let q = (x - 0.06 * wide) / pitch;
        let k = q.floor();
        if q >= 0.0 && (k as usize) < bands.len() {
            let e = q - k - 0.5;
            let edge = smooth(0.39, 0.33, e.abs());
            for &(at, w, ng) in &bands[k as usize] {
                let d = y - at;
                s += edge * ng / 42.0 * 4.0e-4 / w * 0.42 * (-0.5 * (d / w).powi(2)).exp();
            }
            // Slot of the lane.
            if e.abs() < 0.36 && (y - from).abs() < 6.0e-4 {
                s *= 0.6;
            }
        }
        let s = s.min(1.0);
        [0.16 * s * (1.0 + 1.6 * s), s, 0.13 * s]
    })?;
    let lift = 0.0415;
    let mut slab = Surf::grid(60, 80, false, |a, b| {
        v(wide * (a - 0.5), lift + 0.006, long * (0.5 - b))
    });
    slab.map(|p| p + v(0.0, 5e-5 * noise(213, p * 90.0, 2), 0.0));
    let map = laid(glow, &slab, |p| [p.x / wide + 0.5, 0.5 - p.z / long]);
    let shine = super::kit::white(cx.get("glow"));
    let gel = paint([0.02, 0.012, 0.05], 0.03)?;
    let mut parts = vec![
        slab.round(
            gel.clone()
                .with_emission_spectrum(shine)
                .with_emission_map(map),
        )?,
        Surf::block(
            v(-0.5 * wide, lift, -0.5 * long),
            v(0.5 * wide, lift + 0.0059, 0.5 * long),
            4e-4,
        )
        .with(gel)?,
    ];
    // Box with violet lamps under dark glass.
    let half = v(0.085, 0.0, 0.095);
    parts.push(
        Surf::block(
            v(-half.x - 0.025, 0.0, -half.z - 0.025),
            v(half.x + 0.025, 0.039, half.z + 0.055),
            0.004,
        )
        .with(paint([0.05, 0.05, 0.055], 0.35)?)?,
    );
    let tubes = image([64, 512], |_, b| {
        let near = (0..5)
            .map(|i| (-((b - 0.1 - 0.2 * f64::from(i)) / 0.07).powi(2)).exp())
            .fold(0.0, f64::max);
        [(0.35 + 0.65 * near); 3]
    })?;
    let window = Surf::grid(8, 8, false, |a, b| {
        v(half.x * (2.0 * a - 1.0), 0.0402, half.z * (1.0 - 2.0 * b))
    });
    let map = laid(tubes, &window, |p| {
        [0.5 + 0.5 * p.x / half.x, 0.5 - 0.5 * p.z / half.z]
    });
    let violet = super::kit::glowing([0.09, 0.012, 0.55], 0.035 * cx.get("glow"));
    parts.push(window.with(violet.with_emission_map(map))?);
    // Knob and frame.
    let mut knob = Surf::lathe(
        &[(0.009, 0.039), (0.0088, 0.049), (0.0075, 0.05), (0.0, 0.05)],
        48,
    );
    knob.map(|p| p + v(0.07, 0.0, half.z + 0.035));
    parts.push(knob.round(paint([0.09, 0.09, 0.095], 0.3)?)?);
    parts.push(
        Surf::heights((0.8, 0.8), (2, 2), |_, _| 0.0).with(paint([0.16, 0.16, 0.165], 0.25)?)?,
    );
    Ok(parts.into())
}

/// Diffusivity (m²/s) of a ball of the radius `r` in water at `kelvin`.
pub(super) fn diffusivity(r: f64, kelvin: f64) -> Result<f64, String> {
    // Water: Vogel's formula with its usual numbers (unverified).
    let viscosity = 2.414e-5 * 10f64.powf(247.8 / (kelvin - 140.0));
    Ok(stokes_einstein_diffusivity(
        Temperature::new(kelvin),
        DynamicViscosity::new(viscosity),
        Length::new(r),
    )
    .map_err(text)?
    .value())
}

/// Path of the grain `i` from the time `from` to `to` in steps of 1/40 s, in metres from where it began.
pub(super) fn wander(i: usize, d: f64, from: f64, to: f64, seed: u64) -> Vec<[f64; 3]> {
    let rng = Rng::new(seed, 0xB20);
    let dt = 0.025;
    let s = (2.0 * d * dt).sqrt();
    let mut p = [0.0; 3];
    let mut out = Vec::new();
    for k in 0..=(to / dt) as u32 {
        if f64::from(k) * dt >= from - 1e-9 {
            out.push(p);
        }
        let u = |c| rng.uniform_f64(i as u32, k, c);
        for (c, x) in p.iter_mut().enumerate() {
            let c = 2 * c as u32;
            *x += s * normal(u(c), u(c + 1));
        }
    }
    out
}

fn brownian_grains(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("diameter") * 0.5e-6;
    let d = diffusivity(r, cx.get("temperature") + 273.15)?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB21);
    let field = 40.0;
    let open = cx.get("exposure");
    // Spot of green light of 0.55 µm (the Gaussian closest to Airy's disc, 0.21 λ/NA), and the half angle of
    // the cone in water: `sin = NA / 1.33`.
    let aperture = cx.get("aperture");
    let core = 0.21 * 0.55 / aperture;
    let cone = (aperture / 1.33).asin().tan();
    // Picture of the field, 0.05 µm a point.
    let n = 1700usize;
    let step = 2.0 * field / n as f64;
    let mut light = vec![0.0f32; n * n];
    for i in 0..cx.count("grains") {
        let u = dice(&rng, i, 0);
        let start = [
            2.4 * field * (u(0) - 0.5),
            2.4 * field * (u(1) - 0.5),
            6.0 * (u(2) - 0.5),
        ];
        let path = wander(i, d, (cx.time - open).max(0.0), cx.time, seed);
        let strong = (0.5 * normal(u(3), u(4))).exp();
        // Points between the steps, close enough to melt into a line.
        let way =
            |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
        let mut points = Vec::new();
        for w in path.windows(2) {
            let m = (way(&w[0], &w[1]) * 1e6 / 0.12).ceil().max(1.0) as usize;
            for k in 0..m {
                let t = k as f64 / m as f64;
                points.push((
                    std::array::from_fn(|c| start[c] + 1e6 * (w[0][c] + (w[1][c] - w[0][c]) * t)),
                    1.0 / m as f64,
                ));
            }
        }
        let share = 1.0 / path.len().max(2) as f64;
        for (p, part) in points {
            let p: [f64; 3] = p;
            // In focus the spot is as wide as the waves allow; away from the focus it is the cone of light
            // cut across: an even disc with an edge as soft as the spot.
            let disc = cone * p[2].abs();
            let reach = disc + 3.0 * core;
            let wide = (core * core + 0.25 * disc * disc).sqrt();
            let whole = if disc > 2.0 * core {
                PI * disc * disc
            } else {
                2.0 * PI * wide * wide
            };
            let (cx0, cy0) = ((p[0] + field) / step, (field - p[1]) / step);
            let m = reach / step;
            let span = |c: f64| {
                (
                    (c - m).max(0.0) as usize,
                    ((c + m).max(0.0) as usize + 1).min(n),
                )
            };
            let ((x0, x1), (y0, y1)) = (span(cx0), span(cy0));
            for y in y0..y1 {
                for x in x0..x1 {
                    let l = (x as f64 + 0.5 - cx0).hypot(y as f64 + 0.5 - cy0) * step;
                    let e = (l - disc) / core;
                    let f = if disc > 2.0 * core {
                        smooth(1.0, -1.0, e)
                    } else {
                        (-0.5 * (l / wide).powi(2)).exp()
                    };
                    light[y * n + x] += (strong * share * part * f / whole) as f32;
                }
            }
        }
    }
    // Haze of the grains far from the focus, and the edge of the round field.
    let picture = image([n, n], |a, b| {
        let (x, y) = (field * (2.0 * a - 1.0), field * (1.0 - 2.0 * b));
        let q = x.hypot(y);
        let k = |t: f64| ((t * n as f64) as usize).min(n - 1);
        let s = f64::from(light[k(b) * n + k(a)]);
        let haze = 0.0011 * (1.0 + 0.5 * noise(241, v(x / 18.0, y / 18.0, 0.05 * cx.time), 2));
        let edge = smooth(field - 0.5, field - 1.1, q);
        // The camera is full at 1; its gain is set for grains that move.
        let s = (0.45 * s).min(1.0);
        [
            edge * (s + 0.6 * haze),
            edge * (0.94 * s + 0.8 * haze),
            edge * (0.8 * s + haze),
        ]
    })?;
    let screen = Surf::grid(1, 1, false, |a, b| {
        v(field * (2.0 * a - 1.0), field * (2.0 * b - 1.0), 0.0)
    });
    let map = laid(picture, &screen, |p| {
        [0.5 + 0.5 * p.x / field, 0.5 - 0.5 * p.y / field]
    });
    let eyepiece = super::kit::glowing([1.0; 3], 400.0).with_emission_map(map);
    Ok(vec![screen.with(eyepiece)?].into())
}

pub(super) const CHEESE_CURD: Phenomenon = Phenomenon {
    id: "cheese_curd",
    label: "固まる牛乳とカード（チーズ作り）",
    group: Group::Matter,
    terms: &["PH-23-002", "PH-23-003", "PH-23-009"],
    about: "レンネットを入れた温かい牛乳。カゼインの粒が熱運動でぶつかって付き、隙間の多い塊（フラクタル次元 2.1）に育って、塊が全体を満たした時に流れなくなる。その時刻をスモルコフスキーの式で求め、2 倍の時刻に包丁で角切りにする。切られたゲルは縮んで黄緑の乳清（ホエー）を出し、角が丸くなって沈む。付きにくさの倍率、縮む量と速さ、沈む量は、実際の作業時間に合う程度の仮の値（unverified）。角切りの向きとずれは乱数",
    inputs: &[
        input("casein", "カゼインの粒の体積の割合", "%", 10.0, 4.0, 20.0),
        input("temperature", "温度", "°C", 32.0, 5.0, 45.0),
        input("slower", "付きにくさの倍率", "1", 600.0, 50.0, 20_000.0),
        input("cube", "角切りの大きさ", "mm", 14.0, 6.0, 30.0),
        BACKDROP,
    ],
    duration: Some(5400.0),
    view: View::new([0.05, 0.36, 0.27], [0.0, 0.075, 0.0], 38.0, Light::Void),
    build: cheese_curd,
};

pub(super) const SOAP_FOAM: Phenomenon = Phenomenon {
    id: "soap_foam",
    label: "消えていく泡の山",
    group: Group::Water,
    terms: &["PH-05-046"],
    about: "皿に盛った石けんの泡。隣り合う泡は平らな膜で仕切られ、膜の集まる所に水の筋（プラトー境界）ができる。膜は乱数で決まる寿命で破れ、破れた泡は隣と合体して体積の和の大きな泡になるので、時間とともに粗くなる。泡の配置は球の押し合いで決め、膜の面は二つの球の交わる平面、膜の色は厚さによる干渉。寿命の平均、泡の大きさのばらつき、水の筋の太さ、上ほど薄い膜の厚さの分布は仮の値（unverified）。膜の曲がりと気体の拡散による粗大化は入れない",
    inputs: &[
        input("bubbles", "初めの泡の数", "個", 330.0, 1.0, 400.0),
        input("size", "泡の直径", "mm", 10.0, 5.0, 30.0),
        input("life", "膜の平均の寿命", "s", 240.0, 5.0, 5000.0),
        input("film", "膜の厚さ", "nm", 500.0, 20.0, 2000.0),
        input("seed", "乱数の種", "1", 1.0, 0.0, 999.0),
        BACKDROP,
    ],
    duration: Some(300.0),
    view: View::new([0.07, 0.17, 0.27], [0.0, 0.032, 0.0], 32.0, Light::Void),
    build: soap_foam,
};

pub(super) const ELECTROPHORESIS: Phenomenon = Phenomenon {
    id: "electrophoresis",
    label: "ゲルの中を進む DNA の帯",
    group: Group::Electric,
    terms: &["PH-23-014"],
    about: "寒天のゲルに電圧をかけると、負の電気を持つ DNA が＋極へ動く。短いものほど網目をすり抜けて速く進むので、長さごとの帯に分かれる。暗い部屋で青紫の光を当て、色素の蛍光を見る。速さは移動度と電場の積、移動度は長さとの関係の式（van Winkle ら 2002、係数は unverified）。帯は拡散で広がる。両端は長さの分かっている混合物。色素の明るさ、残った色素の地の光、青紫の光の漏れ、帯の量は決めた値。帯の曲がりと尾は入れない",
    inputs: &[
        input("field", "電場", "V/cm", 5.0, 0.0, 12.0),
        input("glow", "蛍光の強さ", "cd/m²", 60.0, 1.0, 500.0),
    ],
    duration: Some(9000.0),
    view: View::new([0.045, 0.27, 0.17], [0.0, 0.035, 0.008], 34.0, Light::Void),
    build: electrophoresis,
};

pub(super) const BROWNIAN_GRAINS: Phenomenon = Phenomenon {
    id: "brownian_grains",
    label: "暗視野顕微鏡で見るブラウン運動",
    group: Group::Matter,
    terms: &["PH-06-015", "PH-19-019", "PH-06-001"],
    about: "水に散らした 0.5 µm の粒を横から照らし、顕微鏡で見た視野（直径 80 µm を 80 m に拡大して置く）。水の分子の熱運動に押されて、粒は次々に向きを変えて歩く。シャッターを開けている間の道が光の筋に写る。動く幅はストークス・アインシュタインの式の拡散係数から決まり、温かいほど、小さいほど大きい。焦点から外れた粒は大きくぼけた円になる。歩みと粒の明るさのばらつきは乱数。視野は、粒ごとの光の広がりを足し合わせた像として出す（ぼけの円は開口数から決まる一様な円で近似）。カメラの感度と背景のかすかな光は決めた値",
    inputs: &[
        input("diameter", "粒の直径", "µm", 0.5, 0.1, 5.0),
        input("temperature", "水の温度", "°C", 25.0, 1.0, 90.0),
        input("exposure", "シャッターの時間", "s", 3.0, 0.025, 10.0),
        input("aperture", "対物レンズの開口数", "1", 0.5, 0.1, 0.9),
        input("grains", "粒の数", "個", 170.0, 1.0, 600.0),
        input("seed", "乱数の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(20.0),
    view: View::new([0.0, 0.0, 200.0], [0.0, 0.0, 0.0], 24.0, Light::Void),
    build: brownian_grains,
};
