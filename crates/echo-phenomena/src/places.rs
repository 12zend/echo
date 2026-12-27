//! Places for things to be in: a room with a window, a meadow, a gravel yard, a road, a wood; and trees.
//!
//! A place brings its own ground up to the horizon and stands on `y = 0`; in the room that is the top of
//! the table. Plants, stones and boards are real shapes, many copies of a few, each turned and sized by
//! chance. The sky and the Sun belong to the scene.
//!
//! Terms: PH-14-048, PH-08-007, PH-31-011

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_light::geometry::{Herd, HerdCopy, Mesh};
use echo_light::integrator::{Material, Portal, Primitive};
use rayon::prelude::*;

use crate::gallery::{Light, View};
use crate::home::{Hanging, curtain};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Numbers of one item.
fn dice(rng: &Rng, item: u32, set: u32) -> impl Fn(u32) -> f64 + '_ {
    move |k| rng.uniform_f64(item, set, k)
}

/// Rotation that takes `y` to `up` after a turn by `spin` about `y`.
pub(crate) fn upright(up: V, spin: f64) -> Mat3<f64> {
    let y = up.normalized();
    let a = perpendicular(y);
    let b = a.cross(y);
    let (s, c) = spin.sin_cos();
    let (x, z) = (a * c + b * s, b * c - a * s);
    // Columns x, y, z.
    Mat3::from_rows([[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]])
}

pub(crate) fn herd(meshes: Vec<Arc<Mesh>>, copies: Vec<HerdCopy>, m: Material) -> Primitive {
    Primitive::new(Herd::new(meshes, copies), m)
}

pub(crate) fn shared(s: Surf, smooth: bool) -> Result<Arc<Mesh>, String> {
    Ok(Arc::new(s.mesh(smooth)?))
}

/// Ground from the origin to `far` metres with rings that grow with the distance, level within `flat`.
fn land(far: f64, height: impl Fn(f64, f64) -> f64 + Sync) -> Surf {
    let (n, rings) = (360, 230);
    let first = 0.03;
    let mut s = Surf::grid(n, rings, true, |u, w| {
        let r = far * (first / far).powf(w);
        let r = if w >= 1.0 { 0.0 } else { r };
        let (sin, cos) = (2.0 * PI * u).sin_cos();
        v(r * cos, 0.0, -r * sin)
    });
    s.v.par_iter_mut().for_each(|p| p.y = height(p.x, p.z));
    s
}

/// Gentle hills that begin away from the origin.
fn hills(seed: u64, bump: f64, hill: f64, level: f64) -> impl Fn(f64, f64) -> f64 + Sync + Clone {
    move |x, z| {
        let r = x.hypot(z);
        let t = ((r - level) / (6.0 * level)).clamp(0.0, 1.0);
        let near =
            bump * noise(seed, v(x, 0.0, z) * 0.35, 4) * ((r - level) / level).clamp(0.0, 1.0);
        let t2 = ((r - 60.0) / 900.0).clamp(0.0, 1.0);
        near * t + hill * t2 * (0.35 + noise(seed + 1, v(x, 0.0, z) * (1.0 / 700.0), 4))
    }
}

/// Blade of the length 1 that bends over, `wide` at its foot, along `x`.
fn blade(wide: f64, bend: f64, turn: f64, foot: V, long: f64) -> Surf {
    let n = 5;
    let (s, c) = turn.sin_cos();
    let (out, side) = (v(c, 0.0, s), v(-s, 0.0, c));
    let mut angle: f64 = 0.1 * bend;
    let (mut p, mut path) = (foot, Vec::new());
    for i in 0..=n {
        let t = f64::from(i) / f64::from(n);
        path.push((p, wide * (1.0 - t.powf(1.7)).max(0.04)));
        p = p + (out * angle.sin() + v(0.0, angle.cos(), 0.0)) * (long / f64::from(n));
        angle += bend * 1.6 / f64::from(n);
    }
    let mut b = Surf::default();
    for (i, (p, w)) in path.iter().enumerate() {
        // The blade is folded along its middle.
        b.v.extend([*p - side * *w, *p + out * (0.35 * w), *p + side * *w]);
        if i > 0 {
            let k = 3 * i as u32;
            for j in 0..2 {
                b.push(k - 3 + j, k - 2 + j, k + 1 + j);
                b.push(k - 3 + j, k + 1 + j, k + j);
            }
        }
    }
    b
}

/// Tufts of grass, `high` metres tall.
fn tufts(rng: &Rng, high: f64) -> Result<Vec<Arc<Mesh>>, String> {
    (0..10u32)
        .map(|t| {
            let mut s = Surf::default();
            for i in 0..34 {
                let u = dice(rng, i, 100 + t);
                let r = 0.055 * u(0).sqrt();
                let a = 2.0 * PI * u(1);
                let foot = v(r * a.cos(), -0.01, r * a.sin());
                let long = high * (0.45 + 0.75 * u(2));
                // Blades lean outwards.
                s.add(blade(
                    0.0011 + 0.0012 * u(3),
                    0.25 + 1.3 * u(4) * u(4),
                    a + 2.2 * (u(5) - 0.5),
                    foot,
                    long,
                ));
            }
            shared(s, true)
        })
        .collect()
}

/// Copies strewn around the origin from `clear` to `far`, denser near it.
fn strewn(
    rng: &Rng,
    set: u32,
    (count, kinds): (u32, u32),
    (clear, far): (f64, f64),
    ground: &(impl Fn(f64, f64) -> f64 + Sync),
    size: impl Fn(&dyn Fn(u32) -> f64, f64) -> f64 + Sync,
    tilt: f64,
) -> Vec<HerdCopy> {
    (0..count)
        .into_par_iter()
        .map(|i| {
            let u = dice(rng, i, set);
            let r = clear + (far - clear) * u(0).powf(1.25);
            let (s, c) = (2.0 * PI * u(1)).sin_cos();
            let (x, z) = (r * c, r * s);
            let e = 0.05;
            let up = v(
                ground(x - e, z) - ground(x + e, z),
                2.0 * e,
                ground(x, z - e) - ground(x, z + e),
            );
            let lean = v(u(4) - 0.5, 0.0, u(5) - 0.5) * (2.0 * tilt);
            HerdCopy {
                mesh: (u(2) * f64::from(kinds)) as u32,
                rotation: upright(up.normalized() + lean, 2.0 * PI * u(3)),
                scale: size(&u, r),
                position: v(x, ground(x, z), z),
            }
        })
        .collect()
}

/// Rounded stones of about the radius 1, lying on their flat side.
fn pebbles(rng: &Rng, kinds: u32, rough: f64) -> Result<Vec<Arc<Mesh>>, String> {
    (0..kinds)
        .map(|k| {
            let u = dice(rng, k, 300);
            let ball = echo_light::geometry::icosphere(1.0, 3).map_err(|e| format!("{e:?}"))?;
            let shape = v(1.0, 0.45 + 0.35 * u(0), 0.65 + 0.35 * u(1));
            let seed = 7000 + u64::from(k);
            let mut s = Surf {
                v: ball.vertices,
                t: ball.triangles,
            };
            s.map(|p| {
                let q = p
                    * (1.0 + 0.22 * noise(seed, p * 0.9, 2) + rough * noise(seed + 50, p * 2.5, 3));
                v(q.x * shape.x, q.y * shape.y, q.z * shape.z)
            });
            shared(s, true)
        })
        .collect()
}

fn meadow(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x6A55);
    let ground = hills(seed, 0.16, 60.0, 1.6);
    let high = cx.get("height") * 1e-2;
    let clear = cx.get("clearing");
    let mut land = land(6000.0, &ground);
    // Bare soil shows in the clearing and between the blades; far away only grass is seen.
    let far: Vec<[u32; 3]> = land
        .t
        .iter()
        .copied()
        .filter(|t| land.v[t[0] as usize].norm() > 26.0)
        .collect();
    let green = Surf {
        v: land.v.clone(),
        t: far,
    };
    land.t.retain(|t| land.v[t[0] as usize].norm() <= 26.0);
    let copies = strewn(
        &rng,
        1,
        ((cx.get("density") * 60_000.0) as u32, 10),
        (clear, 34.0),
        &ground,
        |u, r| (0.75 + 0.5 * u(6)) * (1.0 + r / 14.0),
        0.22,
    );
    let stones = strewn(
        &rng,
        2,
        (500, 6),
        (0.35, 14.0),
        &ground,
        |u, _| 0.006 + 0.03 * u(6).powi(5),
        0.2,
    );
    Ok(Parts {
        primitives: vec![
            land.round(stuff::soil(0.25, 11)?)?,
            green.round(stuff::turf(12)?)?,
            herd(tufts(&rng, high)?, copies, stuff::grass(13)?),
            herd(
                pebbles(&rng, 6, 0.05)?,
                stones,
                stuff::stone("rock_limestone", 14)?,
            ),
        ],
        ..Parts::default()
    })
}

fn gravel(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x67A7);
    let ground = hills(seed, 0.05, 40.0, 2.0);
    let size = 0.5e-3 * cx.get("grain");
    let shapes = pebbles(&rng, 10, 0.06)?;
    let mut primitives = vec![land(6000.0, &ground).round(stuff::gravel_bed(2.0 * size, 21)?)?];
    for (k, id) in ["rock_limestone", "rock_basalt_fresh", "sand_del2_wet"]
        .into_iter()
        .enumerate()
    {
        let copies = strewn(
            &rng,
            10 + k as u32,
            (22_000, 10),
            (0.0, 200.0 * size),
            &ground,
            |u, _| size * (0.45 + 0.9 * u(6) * u(7) + 0.4 * u(8)),
            0.35,
        );
        primitives.push(herd(
            shapes.clone(),
            copies,
            stuff::stone(id, 30 + k as u32)?,
        ));
    }
    Ok(primitives.into())
}

fn road(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x40AD);
    let half = 0.5 * cx.get("width");
    let hill = hills(seed, 0.2, 60.0, 8.0);
    let ground = move |x: f64, z: f64| {
        // Level along the road; the verge lies a little lower.
        let t = ((z.abs() - half) / 1.5).clamp(0.0, 1.0);
        hill(x, z) * ((z.abs() - half - 0.3) / 6.0).clamp(0.0, 1.0) - 0.05 * t
    };
    let mut side = land(6000.0, &ground);
    side.v.iter_mut().for_each(|p| {
        if p.z.abs() < half {
            p.y = -0.08;
        }
    });
    // Crowned for the rain, with a worn edge.
    let edge = |x: f64| half + 0.05 * noise(seed + 3, v(x * 2.0, 0.0, 0.0), 5);
    let mut lane = Surf::grid(900, 60, false, |a, b| {
        let t = 2.0 * a - 1.0;
        let x = 300.0 * t.abs().powf(2.2) * t.signum();
        let z = edge(x) * (1.0 - 2.0 * b);
        v(x, 0.012 * (1.0 - (z / half).powi(2)), z)
    });
    lane.v
        .iter_mut()
        .for_each(|p| p.y += 0.003 * noise(seed + 4, *p * 0.8, 3));
    let mut lines = Surf::default();
    for k in -20..20 {
        let x = 8.0 * f64::from(k) + 1.0;
        lines.add(Surf::grid(40, 2, false, |a, b| {
            let (x, z) = (x + 4.0 * a, 0.075 * (1.0 - 2.0 * b));
            v(
                x,
                0.0145 + 0.003 * noise(seed + 4, v(x, 0.0, z) * 0.8, 3),
                z,
            )
        }));
    }
    let copies = strewn(
        &rng,
        1,
        (45_000, 10),
        (half + 0.05, 34.0),
        &ground,
        |u, r| (0.75 + 0.5 * u(6)) * (1.0 + r / 14.0),
        0.25,
    )
    .into_iter()
    .filter(|c| c.position.z.abs() > half + 0.04)
    .collect();
    Ok(vec![
        side.round(stuff::turf(41)?)?,
        lane.round(stuff::asphalt(42)?)?,
        lines.round(stuff::road_paint(43)?)?,
        herd(tufts(&rng, 0.13)?, copies, stuff::grass(44)?),
    ]
    .into())
}

/// Branches that grow towards free space: points of light strewn in the crown pull the nearest twig, and
/// go out when it arrives (Runions, Lane & Prusinkiewicz 2007, *Eurographics Workshop on Natural
/// Phenomena*, 63). The thickness follows Leonardo's rule: the cross-sections of the branches add up to
/// that of the stem.
///
/// Terms: PH-14-048
fn tree(rng: &Rng, kind: u32, high: f64, leaves: u32) -> Result<(Arc<Mesh>, Arc<Mesh>), String> {
    let d = dice(rng, kind, 500);
    let (bole, wide) = (high * (0.2 + 0.1 * d(0)), high * (0.27 + 0.08 * d(1)));
    let step = high * 0.021;
    let (middle, tall) = (0.5 * (bole + high), 0.5 * (high - bole));
    let mut light: Vec<V> = (0..9000u32)
        .filter_map(|i| {
            let u = dice(rng, i, 510 + kind);
            let p = v(2.0 * u(0) - 1.0, 2.0 * u(1) - 1.0, 2.0 * u(2) - 1.0);
            // Rounded crown, wider below, with gaps.
            let w = p.x.hypot(p.z);
            let edge = (1.0 - p.y * p.y).max(0.0).sqrt() * (1.0 - 0.22 * p.y);
            let q = v(p.x * wide, middle + p.y * tall, p.z * wide);
            let gap = noise(900 + u64::from(kind), q * (5.0 / high), 2);
            (w < edge && gap > -0.18).then_some(q)
        })
        .collect();
    let mut nodes = vec![(v(0.0, -0.05 * high, 0.0), 0usize)];
    let lean = v(d(2) - 0.5, 0.0, d(3) - 0.5) * 0.12;
    while nodes[nodes.len() - 1].0.y < bole {
        let (p, i) = (nodes[nodes.len() - 1].0, nodes.len() - 1);
        let sway = v(
            noise(77, p * (3.0 / high), 2),
            0.0,
            noise(78, p * (3.0 / high), 2),
        ) * 0.1;
        nodes.push((p + (v(0.0, 1.0, 0.0) + lean + sway).normalized() * step, i));
    }
    let (reach, near) = (high * 0.15, step * 1.35);
    for _ in 0..170 {
        let pulls: Vec<(usize, V)> = light
            .par_iter()
            .filter_map(|q| {
                let (i, r) = nodes
                    .iter()
                    .enumerate()
                    .map(|(i, n)| (i, (n.0 - *q).norm()))
                    .min_by(|a, b| a.1.total_cmp(&b.1))?;
                (r < reach || nodes.len() < 60).then(|| (i, (*q - nodes[i].0) * (1.0 / r)))
            })
            .collect();
        if pulls.is_empty() {
            break;
        }
        let mut sum: std::collections::BTreeMap<usize, V> = std::collections::BTreeMap::new();
        for (i, p) in pulls {
            let e = sum.entry(i).or_insert(v(0.0, 0.0, 0.0));
            *e = *e + p;
        }
        let first = nodes.len();
        for (i, p) in sum {
            let u = dice(rng, nodes.len() as u32, 540 + kind);
            let wild = v(u(0) - 0.5, u(1) - 0.4, u(2) - 0.5) * 0.18;
            let q = nodes[i].0 + (p.normalized() + wild).normalized() * step;
            // Points on two sides can pull a twig back and forth for ever.
            if nodes.iter().all(|n| (n.0 - q).norm() > 0.6 * step) {
                nodes.push((q, i));
            }
        }
        if nodes.len() == first {
            break;
        }
        light.retain(|q| nodes[first..].iter().all(|n| (n.0 - *q).norm() > near));
    }
    let mut twigs = vec![0.0f64; nodes.len()];
    let mut tips = Vec::new();
    for i in (1..nodes.len()).rev() {
        if twigs[i] == 0.0 {
            twigs[i] = 1.0;
        }
        twigs[nodes[i].1] += twigs[i];
    }
    let thick = |i: usize| 0.00042 * high * twigs[i].powf(0.5);
    // Every branch runs on along its thickest shoot.
    let mut heir = vec![0usize; nodes.len()];
    for i in 1..nodes.len() {
        let from = nodes[i].1;
        if heir[from] == 0 || twigs[i] > twigs[heir[from]] {
            heir[from] = i;
        }
        if twigs[i] < 9.0 {
            tips.push(i);
        }
    }
    // The stem spreads at its foot.
    let flare = |y: f64| 1.0 + 0.9 * (-(y.max(0.0)) / (0.045 * high)).exp();
    let mut wood = Surf::default();
    for i in 1..nodes.len() {
        let from = nodes[i].1;
        if from != 0 && heir[from] == i {
            continue;
        }
        let mut path = vec![nodes[from].0];
        let mut wide = vec![thick(from).min(1.25 * thick(i)) * flare(nodes[from].0.y)];
        let mut k = i;
        while k != 0 {
            path.push(nodes[k].0);
            wide.push(thick(k) * flare(nodes[k].0.y));
            k = heir[k];
        }
        let sides = if wide[0] > 0.006 * high {
            16
        } else if wide[0] > 0.0018 * high {
            8
        } else {
            4
        };
        wood.add(Surf::tube(&path, sides, |k| wide[k]));
    }
    let mut crown = Surf::default();
    let many = leaves as usize / tips.len().max(1) + 1;
    let size = 0.0085 * high;
    for (n, &i) in tips.iter().enumerate() {
        let (p, q) = (nodes[i].0, nodes[nodes[i].1].0);
        for k in 0..many {
            let u = dice(rng, n as u32, 600 + k as u32 + 1000 * kind);
            let at = q + (p - q) * u(0);
            let a = 2.0 * PI * u(1);
            let away = (p - q).normalized();
            let side = perpendicular(away);
            let out =
                (side * a.cos() + away.cross(side) * a.sin() + away * 0.6 + v(0.0, -0.25, 0.0))
                    .normalized();
            // Blades turn towards the sky.
            let face = (v(u(2) - 0.5, 0.75, u(3) - 0.5) - out * (out.y * 0.75)).normalized();
            let across = out.cross(face).normalized();
            let l = size * (0.6 + 0.7 * u(4));
            let s = at + out * (0.25 * l);
            let b = crown.v.len() as u32;
            let droop = face * (-0.18 * l);
            crown.v.extend([
                s,
                s + out * (0.45 * l) + across * (0.3 * l) + face * (0.06 * l),
                s + out * (0.5 * l),
                s + out * (0.45 * l) - across * (0.3 * l) + face * (0.06 * l),
                s + out * l + droop,
            ]);
            for t in [[0, 1, 2], [0, 2, 3], [1, 4, 2], [2, 4, 3]] {
                crown.t.push(t.map(|x: u32| x + b));
            }
        }
    }
    Ok((shared(wood, true)?, shared(crown, false)?))
}

fn lone_tree(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x74EE);
    let (wood, crown) = tree(&rng, 0, cx.get("height"), cx.count("leaves") as u32)?;
    let one = |_: ()| HerdCopy {
        mesh: 0,
        rotation: Mat3::identity(),
        scale: 1.0,
        position: v(0.0, 0.0, 0.0),
    };
    Ok(vec![
        herd(vec![wood], vec![one(())], stuff::bark(51)?),
        herd(vec![crown], vec![one(())], stuff::foliage(52)?),
    ]
    .into())
}

fn woods(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF0E5);
    let ground = hills(seed, 0.3, 50.0, 2.0);
    let (mut trunks, mut crowns) = (Vec::new(), Vec::new());
    let grown: Vec<_> = (0..4u32)
        .into_par_iter()
        .map(|k| tree(&rng, k, 13.0, 70_000))
        .collect::<Result<_, _>>()?;
    for (w, c) in grown {
        trunks.push(w);
        crowns.push(c);
    }
    // Trees keep their distance from each other and from the clearing.
    let mut places: Vec<(f64, f64)> = Vec::new();
    let gap = cx.get("gap");
    for i in 0..6000u32 {
        let u = dice(&rng, i, 700);
        let r = cx.get("clearing") + 95.0 * u(0);
        let (s, c) = (2.0 * PI * u(1)).sin_cos();
        let p = (r * c, r * s);
        if places.iter().all(|q| (q.0 - p.0).hypot(q.1 - p.1) > gap) {
            places.push(p);
        }
        if places.len() >= 420 {
            break;
        }
    }
    let trees: Vec<HerdCopy> = places
        .iter()
        .enumerate()
        .map(|(i, &(x, z))| {
            let u = dice(&rng, i as u32, 701);
            HerdCopy {
                mesh: (u(0) * 4.0) as u32,
                rotation: upright(
                    v(0.06 * (u(2) - 0.5), 1.0, 0.06 * (u(3) - 0.5)),
                    2.0 * PI * u(1),
                ),
                scale: 0.7 + 0.6 * u(4),
                position: v(x, ground(x, z), z),
            }
        })
        .collect();
    let fallen = {
        // A curled leaf lying on the ground.
        let mut s = Surf::grid(8, 10, false, |a, b| {
            let w = (PI * (0.03 + 0.97 * b)).sin().max(0.0).powf(0.8) * 0.33;
            let (x, z) = ((2.0 * a - 1.0) * w, b - 0.5);
            v(x, 0.05 + 0.9 * x * x + 0.35 * z * z, z)
        });
        s.t.retain(|t| t[0] != t[1]);
        shared(s, true)?
    };
    let litter = strewn(
        &rng,
        2,
        (70_000, 1),
        (0.0, 26.0),
        &ground,
        |u, r| (0.045 + 0.05 * u(6)) * (1.0 + r / 20.0),
        0.5,
    );
    let grass = strewn(
        &rng,
        3,
        (9000, 10),
        (0.6, 30.0),
        &ground,
        |u, r| (0.6 + 0.6 * u(6)) * (1.0 + r / 14.0),
        0.3,
    );
    Ok(vec![
        land(3000.0, &ground).round(stuff::soil(0.4, 61)?)?,
        herd(trunks, trees.clone(), stuff::bark(62)?),
        herd(crowns, trees, stuff::foliage(63)?),
        herd(vec![fallen], litter, stuff::litter(64)?),
        herd(tufts(&rng, 0.16)?, grass, stuff::grass(65)?),
    ]
    .into())
}

/// Boards side by side in the plane `y = top`, along `x`, from `lo` to `hi` (x, z).
pub(crate) fn boards(
    rng: &Rng,
    set: u32,
    (lo, hi): ([f64; 2], [f64; 2]),
    top: f64,
    (wide, long, thick): (f64, f64, f64),
) -> Result<(Vec<Arc<Mesh>>, Vec<HerdCopy>), String> {
    let mut meshes = Vec::new();
    let mut copies = Vec::new();
    let rows = ((hi[1] - lo[1]) / wide).round().max(1.0) as u32;
    let w = (hi[1] - lo[1]) / f64::from(rows);
    for j in 0..rows {
        let z = lo[1] + (f64::from(j) + 0.5) * w;
        let mut x = lo[0];
        let mut i = 0;
        while x < hi[0] - 1e-6 {
            let u = dice(rng, i + 50 * j, set);
            let l = if long >= hi[0] - lo[0] {
                hi[0] - lo[0]
            } else if i == 0 {
                long * (0.35 + 0.65 * u(0))
            } else {
                long * (0.8 + 0.4 * u(0))
            }
            .min(hi[0] - x);
            let half = v(0.5 * l - 2e-4, 0.5 * thick, 0.5 * w - 3e-4);
            meshes.push(shared(Surf::block(half * -1.0, half, 0.0012), false)?);
            copies.push(HerdCopy {
                mesh: meshes.len() as u32 - 1,
                rotation: Mat3::identity(),
                scale: 1.0,
                // No two boards lie at the same height to the hair.
                position: v(x + 0.5 * l, top - 0.5 * thick - 3e-4 * u(1), z),
            });
            x += l;
            i += 1;
        }
    }
    Ok((meshes, copies))
}

fn room(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x400A);
    // The top of the table is the ground of the things on it.
    let floor = -0.74;
    let (lo, hi) = (v(-2.3, floor, -1.5), v(2.1, floor + 2.55, 2.9));
    let t = 0.24;
    let wall = |a: V, b: V| Surf::cuboid(a, b);
    let mut walls = Surf::default();
    // Window in the wall at `−x`.
    let (za, zb) = (-0.95, 0.75);
    let (ya, yb) = (0.12, 1.5);
    walls.add(wall(v(lo.x - t, lo.y, lo.z - t), v(lo.x, ya, hi.z + t)));
    walls.add(wall(v(lo.x - t, yb, lo.z - t), v(lo.x, hi.y, hi.z + t)));
    walls.add(wall(v(lo.x - t, ya, lo.z - t), v(lo.x, yb, za)));
    walls.add(wall(v(lo.x - t, ya, zb), v(lo.x, yb, hi.z + t)));
    walls.add(wall(v(lo.x, lo.y, lo.z - t), v(hi.x, hi.y, lo.z)));
    // Window behind the usual camera.
    let (xa, xb) = (-1.5, 0.5);
    walls.add(wall(v(lo.x, lo.y, hi.z), v(hi.x, ya, hi.z + t)));
    walls.add(wall(v(lo.x, yb, hi.z), v(hi.x, hi.y, hi.z + t)));
    walls.add(wall(v(lo.x, ya, hi.z), v(xa, yb, hi.z + t)));
    walls.add(wall(v(xb, ya, hi.z), v(hi.x, yb, hi.z + t)));
    walls.add(wall(v(hi.x, lo.y, lo.z - t), v(hi.x + t, hi.y, hi.z + t)));
    let ceiling = wall(v(lo.x - t, hi.y, lo.z - t), v(hi.x + t, hi.y + t, hi.z + t));
    let mut frame = Surf::default();
    let bar = |a: V, b: V| Surf::block(a, b, 0.004);
    let x = lo.x - 0.11;
    let d = 0.03;
    for (a, b) in [
        (v(x - d, ya, za), v(x + d, ya + 0.06, zb)),
        (v(x - d, yb - 0.06, za), v(x + d, yb, zb)),
        (v(x - d, ya + 0.06, za), v(x + d, yb - 0.06, za + 0.055)),
        (v(x - d, ya + 0.06, zb - 0.055), v(x + d, yb - 0.06, zb)),
        (
            v(x - d, ya + 0.06, 0.5 * (za + zb) - 0.04),
            v(x + d, yb - 0.06, 0.5 * (za + zb) + 0.04),
        ),
        (
            v(x - 0.6 * d, ya + 0.95, za + 0.055),
            v(x + 0.6 * d, ya + 0.985, 0.5 * (za + zb) - 0.04),
        ),
        (
            v(x - 0.6 * d, ya + 0.95, 0.5 * (za + zb) + 0.04),
            v(x + 0.6 * d, ya + 0.985, zb - 0.055),
        ),
        (v(xa, ya, hi.z + 0.08), v(xb, ya + 0.06, hi.z + 0.14)),
        (v(xa, yb - 0.06, hi.z + 0.08), v(xb, yb, hi.z + 0.14)),
        (
            v(xa, ya + 0.06, hi.z + 0.08),
            v(xa + 0.055, yb - 0.06, hi.z + 0.14),
        ),
        (
            v(xb - 0.055, ya + 0.06, hi.z + 0.08),
            v(xb, yb - 0.06, hi.z + 0.14),
        ),
        (
            v(-0.54, ya + 0.06, hi.z + 0.08),
            v(-0.46, yb - 0.06, hi.z + 0.14),
        ),
        // Sill.
        (
            v(lo.x - 0.09, ya - 0.035, za - 0.05),
            v(lo.x + 0.05, ya, zb + 0.05),
        ),
    ] {
        frame.add(bar(a, b));
    }
    // Skirting.
    let s = 0.014;
    for (a, b) in [
        (v(lo.x, floor, lo.z), v(lo.x + s, floor + 0.09, hi.z)),
        (v(lo.x, floor, lo.z), v(hi.x, floor + 0.09, lo.z + s)),
        (v(hi.x - s, floor, lo.z), v(hi.x, floor + 0.09, hi.z)),
        (v(lo.x, floor, hi.z - s), v(hi.x, floor + 0.09, hi.z)),
    ] {
        frame.add(bar(a, b));
    }
    let (fm, fc) = boards(
        &rng,
        1,
        ([lo.x, lo.z], [hi.x, hi.z]),
        floor,
        (0.115, 1.7, 0.02),
    )?;
    let (tm, tc) = boards(
        &rng,
        2,
        ([-0.85, -0.42], [0.85, 0.48]),
        0.0,
        (0.15, 9.0, 0.034),
    )?;
    let mut legs = Vec::new();
    let leg = shared(
        Surf::block(v(-0.35, -0.03, -0.03), v(0.35, 0.03, 0.03), 0.003),
        false,
    )?;
    for (x, z) in [(-0.78, -0.35), (0.78, -0.35), (-0.78, 0.41), (0.78, 0.41)] {
        legs.push(HerdCopy {
            mesh: 0,
            // The grain runs along the leg.
            rotation: Mat3::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            scale: 1.0,
            position: v(x, -0.034 - 0.35, z),
        });
    }
    let mut parts = vec![
        walls.with(stuff::plaster([0.68, 0.66, 0.61], 71)?)?,
        ceiling.with(stuff::plaster([0.8, 0.79, 0.77], 72)?)?,
        frame.with(stuff::glaze([0.74, 0.73, 0.69], 0.22, 73)?)?,
        herd(fm, fc, stuff::pine(0.55, 74)?),
        herd(tm, tc, stuff::oak(cx.get("varnish"), 75)?),
        herd(vec![leg], legs, stuff::oak(0.4, 76)?),
    ];
    if cx.get("curtain") > 0.5 {
        // Sheer curtains, a little open in the middle, on both windows.
        let hang = |a: f64, b: f64, seed: u64| {
            let middle = 0.5 * (a + b);
            let mut s = Surf::default();
            for (k, top, hem) in [
                (0, (a - 0.12, middle - 0.02), (a - 0.12, middle - 0.09)),
                (1, (middle + 0.02, b + 0.12), (middle + 0.07, b + 0.12)),
            ] {
                s.add(curtain(
                    &Hanging {
                        top,
                        hem,
                        y: (yb + 0.13, ya - 0.10),
                        fullness: 1.7,
                        pleat: 0.13,
                        z: 0.07,
                    },
                    seed + k,
                ));
            }
            s
        };
        let mut veil = hang(za, zb, 301);
        veil.map(|p| v(lo.x + p.z, p.y, p.x));
        let mut near = hang(xa, xb, 311);
        near.map(|p| v(p.x, p.y, hi.z - p.z));
        veil.add(near);
        parts.push(veil.round(stuff::sheer([0.93, 0.93, 0.91], 0.24, 77)?)?);
    }
    if cx.get("shelf") > 0.5 {
        parts.extend(shelf(
            &rng,
            v(0.15, floor + 1.02, lo.z),
            v(1.75, 0.0, 0.24),
        )?);
    }
    Ok(Parts {
        primitives: parts,
        portals: vec![
            Portal::new(
                v(lo.x - 0.5 * t, ya, za),
                v(0.0, yb - ya, 0.0),
                v(0.0, 0.0, zb - za),
            ),
            Portal::new(
                v(xa, ya, hi.z + 0.5 * t),
                v(xb - xa, 0.0, 0.0),
                v(0.0, yb - ya, 0.0),
            ),
        ],
        ..Parts::default()
    })
}

/// Two boards on the wall with books on them. `at` is the left end of the lower board at the wall.
fn shelf(rng: &Rng, at: V, size: V) -> Result<Vec<Primitive>, String> {
    let mut planks = Vec::new();
    let mut copies = Vec::new();
    let mut books: Vec<Vec<(Surf, Surf)>> = vec![Vec::new(); 6];
    for level in 0..2 {
        let y = at.y + 0.38 * f64::from(level);
        let half = v(0.5 * size.x, 0.011, 0.5 * size.z);
        planks.push(shared(Surf::block(half * -1.0, half, 0.0015), false)?);
        copies.push(HerdCopy {
            mesh: planks.len() as u32 - 1,
            rotation: Mat3::identity(),
            scale: 1.0,
            position: v(at.x + half.x, y, at.z + half.z),
        });
        let mut x = at.x + 0.05;
        let mut i = 0;
        while x < at.x + size.x - 0.08 {
            let u = dice(rng, i, 800 + level as u32);
            i += 1;
            if u(0) < 0.07 {
                x += 0.05 + 0.18 * u(1);
                continue;
            }
            let (w, h, d) = (
                0.014 + 0.034 * u(2) * u(2),
                0.17 + 0.12 * u(3),
                0.12 + 0.06 * u(4),
            );
            let front = at.z + 0.2 + 0.02 * u(5);
            let (lo, hi) = (v(x, y + 0.011, front - d), v(x + w, y + 0.011 + h, front));
            let c = 0.0022;
            let mut cover = Surf::block(lo, v(lo.x + c, hi.y, hi.z), 0.0005);
            cover.add(Surf::block(v(hi.x - c, lo.y, lo.z), hi, 0.0005));
            cover.add(Surf::block(v(lo.x, lo.y, hi.z - c), hi, 0.0008));
            let e = 0.003;
            let pages = Surf::cuboid(
                v(lo.x + c, lo.y + e, lo.z + e),
                v(hi.x - c, hi.y - e, hi.z - c),
            );
            books[(u(6) * 6.0) as usize].push((cover, pages));
            x += w + 0.0006;
        }
    }
    let colours = [
        [0.28, 0.05, 0.035],
        [0.03, 0.09, 0.16],
        [0.06, 0.13, 0.06],
        [0.42, 0.33, 0.2],
        [0.045, 0.04, 0.04],
        [0.5, 0.46, 0.38],
    ];
    let mut out = vec![herd(planks, copies, stuff::walnut(0.4, 81)?)];
    let mut pages = Surf::default();
    for (k, list) in books.into_iter().enumerate() {
        let mut all = Surf::default();
        for (c, p) in list {
            all.add(c);
            pages.add(p);
        }
        if !all.t.is_empty() {
            out.push(all.with(stuff::glaze(colours[k], 0.45, 90 + k as u32)?)?);
        }
    }
    if !pages.t.is_empty() {
        out.push(pages.with(stuff::plaster([0.72, 0.67, 0.55], 99)?)?);
    }
    Ok(out)
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "room",
        label: "窓のある部屋と机",
        group: Group::Place,
        terms: &["PH-08-007", "PH-08-085", "PH-08-086"],
        about: "漆喰の壁、松の床、樫の机、本棚。左と手前の窓から、レースのカーテンを通った光が入る。机の上面が高さ 0 で、その上に物を置く。窓のガラスは入れない",
        inputs: &[
            input("varnish", "机のつや", "1", 0.55, 0.0, 1.0),
            input("shelf", "本棚（0 か 1）", "1", 1.0, 0.0, 1.0),
            input("curtain", "レースのカーテン（0 か 1）", "1", 1.0, 0.0, 1.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.55, 0.5, 1.75],
            [-0.15, 0.12, -0.2],
            44.0,
            Light::Bare(28.0, 190.0),
        ),
        build: room,
    },
    Phenomenon {
        id: "meadow",
        label: "草地",
        group: Group::Place,
        terms: &["PH-08-007", "PH-08-011"],
        about: "一本ずつ立つ草の葉が光を透かし、影を落とす。間から土と小石が見える。中央に空き地を作れる",
        inputs: &[
            input("height", "草の高さ", "cm", 9.0, 2.0, 60.0),
            input("density", "草の濃さ", "1", 1.0, 0.0, 3.0),
            input("clearing", "中央の空き地の半径", "m", 0.0, 0.0, 10.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 0.55, 2.6],
            [0.0, 0.25, 0.0],
            40.0,
            Light::Bare(38.0, 150.0),
        ),
        build: meadow,
    },
    Phenomenon {
        id: "gravel",
        label: "砂利の庭",
        group: Group::Place,
        terms: &["PH-08-007", "PH-04-023"],
        about: "形と色の違う小石を敷いた地面",
        inputs: &[input("grain", "石の大きさ", "mm", 24.0, 4.0, 80.0), SEED],
        duration: None,
        view: View::new(
            [0.0, 0.5, 1.4],
            [0.0, 0.05, 0.0],
            40.0,
            Light::Bare(35.0, 160.0),
        ),
        build: gravel,
    },
    Phenomenon {
        id: "road",
        label: "草地を通る道路",
        group: Group::Place,
        terms: &["PH-08-007"],
        about: "石の見える古いアスファルトと白線。道は x の向きに続く",
        inputs: &[input("width", "道の幅", "m", 6.0, 2.0, 20.0), SEED],
        duration: None,
        view: View::new(
            [-7.0, 1.6, 1.4],
            [6.0, 0.6, -0.4],
            46.0,
            Light::Bare(35.0, 200.0),
        ),
        build: road,
    },
    Phenomenon {
        id: "woods",
        label: "林",
        group: Group::Place,
        terms: &["PH-14-048", "PH-08-011", "PH-08-087"],
        about: "光を求めて枝分かれした木が並び、落ち葉の積もる地面に木漏れ日が落ちる",
        inputs: &[
            input("clearing", "中央の空き地の半径", "m", 3.5, 1.0, 30.0),
            input("gap", "木と木の間", "m", 4.2, 2.0, 20.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 1.6, 6.5],
            [0.0, 1.9, 0.0],
            55.0,
            Light::Bare(48.0, 130.0),
        ),
        build: woods,
    },
    Phenomenon {
        id: "tree",
        label: "広葉樹",
        group: Group::Life,
        terms: &["PH-14-048"],
        about: "空いた所へ伸びる枝が木の形を作る。枝の太さは、分かれた先の断面積の和が元と等しくなるように決める",
        inputs: &[
            input("height", "高さ", "m", 11.0, 1.0, 40.0),
            input("leaves", "葉の数", "枚", 90_000.0, 0.0, 300_000.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 1.7, 19.0],
            [0.0, 5.6, 0.0],
            40.0,
            Light::Day(40.0, 140.0),
        ),
        build: lone_tree,
    },
];
