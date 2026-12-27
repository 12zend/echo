//! Flowers: seeds that fly away, and a bee that carries pollen.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_light::geometry::{HerdCopy, Mesh};
use echo_light::integrator::extended::ScalarField;

use super::kit::{ball, borrowed, copy, dice, image, laid, mix, paint, place, smooth};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{bare, soapy};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Petals, leaves and the like: a thin sheet that lets some light through.
fn tissue(
    c: [[f64; 3]; 2],
    size: f64,
    through: f64,
    seed: u32,
) -> Result<echo_light::integrator::Material, String> {
    stuff::Kit {
        tones: c.map(rgb::reflectance).to_vec(),
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![stuff::fractal([size; 3], 4, 0.6, seed)],
        ),
        index: 1.35,
        alpha: echo_light::integrator::extended::grain::Grain::even(0.45),
        relief: None,
        through,
        lying: false,
    }
    .made()
}

/// Place of a seed `t` seconds after it left the head at `from`: it falls at the speed `fall` through wind that
/// grows with height (log law over grass 10 cm high) and has gusts of a fifth of its speed.
pub(super) fn drift(
    from: V,
    t: f64,
    start: f64,
    wind: f64,
    fall: f64,
    u: &dyn Fn(u32) -> f64,
) -> V {
    let dt = 0.02;
    let mut p = from;
    let (z0, d) = (0.012, 0.06);
    for i in 0..(t / dt).ceil() as usize {
        let now = i as f64 * dt;
        let h = dt.min(t - now);
        if p.y <= 0.02 {
            break;
        }
        let speed = wind * ((p.y - d).max(2.0 * z0) / z0).ln() / ((2.0 - d) / z0).ln();
        // Gusts: a few swirls that pass by, the same for neighbours, and a little for each seed alone.
        let clock = start + now;
        let gust = |k: u32, scale: f64| {
            let k0 = f64::from(k);
            0.7 * (clock * (1.3 + 0.9 * k0) + 2.0 * k0 - p.x * 1.7).sin()
                + 0.7 * (clock * (3.1 + 0.7 * k0) + 6.3 * u(20 + k) + p.y * scale).sin()
        };
        let s = 0.2 * speed;
        p = p + v(
            speed + s * gust(0, 2.0),
            -fall + s * gust(1, 3.0) + 0.3 * s,
            s * 1.2 * gust(2, 2.5),
        ) * h;
    }
    p
}

fn dandelion_seeds(cx: &Cx) -> Result<Parts, String> {
    let fall = cx.si("bio.ecology_cycles.seed_fall_speed")?;
    let wind = cx.get("wind");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xDA2D);
    // Seed 3 mm long with a stalk of 9 mm and a brush of a hundred hairs, along `y`.
    let (mut hairs, mut stalk) = (Surf::default(), Surf::default());
    stalk.add(Surf::tube(
        &[
            v(0.0, 0.003, 0.0),
            v(0.0002, 0.007, 0.0),
            v(0.0, 0.0125, 0.0001),
        ],
        5,
        |_| 6.0e-5,
    ));
    let mut grain = Surf::lathe(
        &[
            (0.0, 0.0),
            (2.2e-4, 5e-4),
            (4.6e-4, 1.6e-3),
            (4.0e-4, 2.6e-3),
            (1.0e-4, 3.4e-3),
            (0.0, 3.5e-3),
        ],
        10,
    );
    grain.map(|p| v(p.x, p.y, 0.6 * p.z));
    for i in 0..84 {
        let u = dice(&rng, i, 0);
        let a = 2.0 * PI * (i as f64 * 0.618_034 + 0.02 * u(0));
        let up = 0.18 + 0.42 * u(1);
        let long = 0.0066 * (0.85 + 0.25 * u(2));
        let out = v(a.cos() * up.cos(), up.sin(), a.sin() * up.cos());
        let from = v(0.0, 0.0125, 0.0);
        let bend = v(0.0, 0.0006, 0.0);
        hairs.add(Surf::tube(
            &[from, from + out * (0.5 * long), from + out * long + bend],
            3,
            |k| [3.2e-5, 2.6e-5, 1.8e-5][k],
        ));
    }
    let meshes = [
        shared(hairs, false)?,
        shared(stalk, false)?,
        shared(grain, true)?,
    ];
    // Three heads: a full one in front, others behind.
    let heads = [
        (v(0.0, 0.27, 0.0), 1.0, 0usize),
        (v(-0.20, 0.235, -0.22), 0.95, 1),
        (v(0.17, 0.20, -0.42), 1.0, 2),
        // More of them upwind, out of the picture.
        (v(-0.45, 0.26, 0.02), 1.0, 3),
        (v(-0.60, 0.25, -0.10), 1.0, 4),
        (v(-0.80, 0.29, 0.03), 1.0, 5),
        (v(-0.95, 0.27, -0.06), 1.0, 6),
        (v(-0.50, 0.29, -0.25), 1.0, 7),
    ];
    let mut copies = Vec::new();
    let (mut stems, mut cores) = (Surf::default(), Surf::default());
    let count = 170;
    for (head, scale, k) in heads {
        for i in 0..count {
            // Even over the ball, but for the stem below.
            let y = 1.0 - 1.82 * (i as f64 + 0.5) / f64::from(count as u32);
            let a = 2.0 * PI * 0.618_034 * i as f64;
            let q = (1.0 - y * y).sqrt();
            let out = v(q * a.cos(), y, q * a.sin());
            let id = 1000 * (k + 1) + i;
            let u = dice(&rng, id, 1);
            // Seeds on the side of the wind and at the sides are pulled off first.
            let hold = cx.get("hold") * (1.0 + 0.9 * (out.x + 0.3)).max(0.25);
            let leaves = -(1.0 - u(0)).max(1e-9).ln() * hold;
            let at = head + out * (0.0042 * scale);
            let t = cx.time - leaves;
            if t <= 0.0 {
                copies.push(HerdCopy {
                    rotation: upright(out, 6.0 * u(1)),
                    ..copy(0, at, scale)
                });
                continue;
            }
            let p = drift(at + out * 0.004, t, leaves, wind, fall, &|c| u(c));
            if p.x > 9.0 {
                continue;
            }
            // In the air the seed hangs below its brush and swings a little.
            let blend = smooth(0.0, 0.25, t);
            let hang = v(
                0.35 * (2.3 * t + 6.0 * u(2)).sin(),
                1.0,
                0.35 * (1.9 * t + 6.0 * u(3)).sin(),
            );
            let up = (out * (1.0 - blend) + hang * blend).normalized();
            copies.push(HerdCopy {
                rotation: upright(up, 6.0 * u(1) + 2.0 * t * (u(4) - 0.5)),
                ..copy(0, p, scale)
            });
        }
        cores.add(ball(head, v(0.0046, 0.0042, 0.0046) * scale, 14));
        let foot = v(head.x + 0.03 * (k as f64 - 1.0) - 0.02, 0.0, head.z + 0.02);
        let path: Vec<V> = (0..=12)
            .map(|i| {
                let t = f64::from(i) / 12.0;
                foot + (head - foot) * t + v(0.012 * (PI * t).sin(), 0.0, 0.006 * (PI * t).sin())
            })
            .collect();
        stems.add(Surf::tube(&path, 12, |i| 0.0024 - 0.0006 * i as f64 / 12.0));
        // Bracts turned down under the head.
        for i in 0..14 {
            let (s, c) = (2.0 * PI * f64::from(i) / 14.0).sin_cos();
            let o = v(c, 0.0, s);
            stems.add(Surf::tube(
                &[
                    head - v(0.0, 0.003, 0.0) + o * 0.003,
                    head - v(0.0, 0.004, 0.0) + o * 0.008,
                    head - v(0.0, 0.012, 0.0) + o * 0.0105,
                ],
                5,
                |k| [0.0011, 0.0009, 0.0002][k],
            ));
        }
    }
    let [hairs, stalk, grain] = meshes;
    let mut parts = vec![
        herd(
            vec![hairs],
            copies.clone(),
            tissue([[0.86, 0.86, 0.85], [0.95, 0.95, 0.94]], 0.01, 0.35, 221)?,
        ),
        herd(
            vec![stalk],
            copies.clone(),
            tissue([[0.62, 0.6, 0.5], [0.75, 0.73, 0.64]], 0.01, 0.2, 222)?,
        ),
        herd(
            vec![grain],
            copies,
            tissue([[0.16, 0.1, 0.05], [0.28, 0.19, 0.1]], 0.001, 0.0, 223)?,
        ),
        stems.round(tissue(
            [[0.2, 0.27, 0.08], [0.34, 0.33, 0.15]],
            0.03,
            0.05,
            224,
        )?)?,
        cores.round(tissue(
            [[0.55, 0.52, 0.38], [0.72, 0.7, 0.55]],
            0.0012,
            0.0,
            225,
        )?)?,
    ];
    if cx.get("meadow") > 0.5 {
        parts.extend(lawn(cx, 0.35, 0.75)?);
    }
    Ok(parts.into())
}

/// The meadow without the grass between `z = −near` and `z = open`, where the camera and the flowers are.
fn lawn(cx: &Cx, near: f64, open: f64) -> Result<Vec<echo_light::integrator::Primitive>, String> {
    let whole = place(cx, "meadow", &[("height", 16.0)])?;
    let mut herds = borrowed(cx, "meadow", &[("height", 16.0)])?.into_iter();
    let mut out = Vec::new();
    for p in whole.primitives {
        if !matches!(p.shape, echo_light::integrator::PrimitiveShape::Many(_)) {
            out.push(p);
            continue;
        }
        let Some((meshes, copies, look)) = herds.next() else {
            continue;
        };
        let kept: Vec<HerdCopy> = copies
            .into_iter()
            .filter(|c| c.position.z < -near || c.position.z > open)
            .collect();
        out.push(herd(meshes, kept, look));
    }
    Ok(out)
}

/// Turn that takes `x` to `ahead` and `y` close to `up`.
fn facing(ahead: V, up: V) -> Mat3<f64> {
    let x = ahead.normalized();
    let z = x.cross(up).normalized();
    let y = z.cross(x);
    Mat3::from_rows([[x.x, y.x, z.x], [x.y, y.y, z.y], [x.z, y.z, z.z]])
}

/// Kinds of the flowers that the bee visits, one after another: it stays with the kind of the last one with the
/// share `constancy` and else picks at random (the lab of the ecology).
pub(super) fn visits(n: usize, constancy: f64, seed: u64) -> Vec<usize> {
    let rng = Rng::new(seed, 0xBEE);
    let mut kind = 0;
    (0..n)
        .map(|i| {
            let u = dice(&rng, i, 0);
            if i > 0 && u(0) >= constancy {
                kind = usize::from(u(1) < 0.5);
            }
            kind
        })
        .collect()
}

/// Pollen that comes off on the flower of the visit `k`, by the kind it is from: a quarter of what is carried
/// rubs off at every stop.
pub(super) fn delivered(kinds: &[usize], k: usize) -> [f64; 2] {
    let mut out = [0.0; 2];
    for (i, &kind) in kinds.iter().enumerate().take(k) {
        out[kind] += 0.25 * 0.75f64.powi((k - i - 1) as i32);
    }
    out
}

const DISC: f64 = 0.0095;

/// Middle of the flower: a dome of florets. Point at the turn `a` and the share `q` of its radius.
fn dome(a: f64, q: f64) -> V {
    v(
        DISC * q * a.cos(),
        0.0042 * (1.0 - q * q),
        DISC * q * a.sin(),
    )
}

/// Honeybee 13 mm long that looks along `x`, feet at `y = 0`: dark parts, belly with stripes, hairs, baskets, wings.
fn bee(open: f64, step: f64) -> Result<(Surf, Surf, Vec<HerdCopy>, Surf, Surf), String> {
    let mm = 1e-3;
    let mut dark = ball(v(1.1, 3.4, 0.0) * mm, v(2.0, 1.85, 1.9) * mm, 16);
    // Head with its eyes, feelers and tongue.
    dark.add(ball(v(3.7, 2.9, 0.0) * mm, v(1.0, 1.5, 1.6) * mm, 14));
    for s in [-1.0, 1.0] {
        dark.add(ball(
            v(3.75, 3.1, 1.25 * s) * mm,
            v(0.75, 1.15, 0.5) * mm,
            12,
        ));
        dark.add(Surf::tube(
            &[
                v(4.5, 3.4, 0.35 * s) * mm,
                v(5.3, 4.5, 0.8 * s) * mm,
                v(6.8, 4.1, 1.5 * s) * mm,
            ],
            6,
            |k| [0.14, 0.15, 0.13][k] * mm,
        ));
    }
    dark.add(Surf::tube(
        &[
            v(4.3, 1.9, 0.0) * mm,
            v(4.5, 0.9, 0.0) * mm,
            v(4.4, -0.4, 0.0) * mm,
        ],
        6,
        |_| 0.16 * mm,
    ));
    let mut baskets = Surf::default();
    for (i, (hip, foot)) in [(2.2, 4.2), (1.0, 0.9), (0.0, -3.0)]
        .into_iter()
        .enumerate()
    {
        for s in [-1.0, 1.0] {
            let swing = 0.7 * (step + if (i % 2 == 0) == (s > 0.0) { 0.0 } else { PI }).sin();
            let a = v(hip, 2.2, 0.9 * s);
            let knee = v(hip + 0.55 * (foot - hip) + 0.4 * swing, 2.7, 2.7 * s);
            let shin = v(foot + swing, 0.6, 3.4 * s);
            let toe = v(foot + swing + 0.2 * (foot - 1.0).signum(), 0.05, 4.2 * s);
            let wide = if i == 2 { 0.42 } else { 0.25 };
            dark.add(Surf::tube(
                &[a * mm, knee * mm, shin * mm, toe * mm],
                8,
                |k| [0.3, wide, wide * 0.8, 0.09][k] * mm,
            ));
            if i == 2 {
                baskets.add(ball(
                    (knee * 0.42 + shin * 0.58 + v(0.0, 0.1, 0.3 * s)) * mm,
                    v(0.75, 0.95, 0.5) * mm,
                    12,
                ));
            }
        }
    }
    // Belly: seven rings, bent down to the tip.
    let n = 60;
    let belly = Surf::grid(32, n, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let w = 2.15
            * (PI * (0.10 + 0.9 * b).powf(0.8)).sin().max(0.0).powf(0.62)
            * (1.0 + 0.025 * (2.0 * PI * 6.0 * b).cos());
        let mid = v(-0.7 - 7.0 * b, 3.3 - 1.9 * b * b, 0.0);
        (mid + v(0.0, 0.93 * w * c, w * s)) * mm
    });
    // Hairs: thick on the chest, thin on the belly.
    let rng = Rng::new(4, 0xBEE5);
    let mut fur = Vec::new();
    for i in 0..5200 {
        let u = dice(&rng, i, 1);
        let y = 2.0 * u(0) - 1.0;
        let a = 2.0 * PI * u(1);
        let q = (1.0 - y * y).sqrt();
        let n = v(q * a.cos(), y, q * a.sin());
        let (c, h, long) = if i < 4000 {
            (v(1.1, 3.4, 0.0), v(2.0, 1.85, 1.9), 1.0)
        } else if i < 4500 {
            (v(3.7, 2.9, 0.0), v(1.0, 1.5, 1.4), 0.55)
        } else {
            (v(-2.0, 3.25, 0.0), v(1.7, 1.95, 2.05), 0.6)
        };
        let p = c + v(n.x * h.x, n.y * h.y, n.z * h.z);
        let out = v(n.x / h.x, n.y / h.y, n.z / h.z).normalized()
            + v(u(2) - 0.6, u(3) - 0.5, u(4) - 0.5) * 0.7;
        fur.push(HerdCopy {
            rotation: upright(out.normalized(), 0.0),
            ..copy(0, p * mm, mm * long * (0.8 + 0.5 * u(5)))
        });
    }
    // Wings: folded over the back, or beating.
    let mut wings = Surf::default();
    for s in [-1.0, 1.0] {
        for (long, wide, root, back) in [(8.6, 2.9, 1.6, 0.28), (6.0, 2.1, 0.4, 0.42)] {
            let sweep = (0.5 * PI - back) * (1.0 - open.abs()) + open.abs() * (0.2 + back);
            let lift = 0.9 * open;
            wings.add(Surf::grid(8, 20, false, |a, b| {
                let w = wide * (PI * b.powf(0.75)).sin().max(0.0).powf(0.7);
                let (l, c) = (long * b, w * (a - 0.35));
                // Along the wing and across it, in the plane of the wing.
                let along = v(
                    -sweep.sin(),
                    lift.sin() + 0.06,
                    s * sweep.cos() * lift.cos(),
                );
                let across = v(-sweep.cos(), 0.1, -s * sweep.sin());
                (v(root, 5.1, 0.75 * s) + along * l + across * c) * mm
            }));
        }
    }
    wings
        .t
        .retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);
    Ok((dark, belly, fur, baskets, wings))
}

fn bee_pollination(cx: &Cx) -> Result<Parts, String> {
    let constancy = cx.si("bio.ecology_cycles.visit_constancy")?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF10);
    // Flowers within reach: place, tilt, kind (0 white, 1 violet).
    let flowers: Vec<(V, V, usize)> = [
        (0.0, 0.30, 0.0),
        (0.062, 0.275, -0.035),
        (-0.066, 0.285, -0.03),
        (0.018, 0.315, -0.085),
        (-0.045, 0.25, 0.045),
        (0.10, 0.30, -0.10),
        (-0.115, 0.31, -0.10),
        (0.07, 0.235, 0.04),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (x, y, z))| {
        let u = dice(&rng, i, 0);
        let up = v(0.5 * (u(0) - 0.5), 1.0, 0.22 + 0.35 * u(1)).normalized();
        (v(x, y, z), up, usize::from(matches!(i, 1 | 4 | 6)))
    })
    .collect();
    let (stay, fly) = (3.2, 0.8);
    let whole = stay + fly;
    let kinds = visits(24, constancy, seed);
    // Which flower: the ones of its kind in turn.
    let mut turn = [0usize; 2];
    let order: Vec<usize> = kinds
        .iter()
        .map(|&k| {
            let own: Vec<usize> = (0..flowers.len()).filter(|&i| flowers[i].2 == k).collect();
            turn[k] += 1;
            own[(turn[k] - 1) % own.len()]
        })
        .collect();
    let k = ((cx.time / whole) as usize).min(order.len() - 2);
    let here = cx.time - k as f64 * whole;
    // On the flower the bee walks around the middle.
    let stand = |k: usize, t: f64| {
        let (c, up, _) = flowers[order[k]];
        let turn = upright(up, 0.0);
        let a = 0.6 + 1.9 * k as f64 + 0.55 * t;
        let p = dome(a, 0.42);
        let ahead = v(
            -a.sin() * 0.55 - a.cos() * 0.8,
            0.0,
            a.cos() * 0.55 - a.sin() * 0.8,
        );
        (
            c + turn.mul_vec(p + v(0.0, 0.0008, 0.0)),
            turn.mul_vec(ahead),
            up,
        )
    };
    let beat = 2.0 * PI * 230.0 * cx.time;
    let (at, ahead, up, open) = if here < stay {
        let (p, a, u) = stand(k, here);
        (p, a, u, 0.0)
    } else {
        let t = smooth(0.0, 1.0, (here - stay) / fly);
        let ((p, a, u), (q, b, w)) = (stand(k, stay), stand(k + 1, 0.0));
        let way = q - p;
        let mid = (PI * t).sin();
        let ahead = (a * (1.0 - t) + b * t + way.normalized() * (3.0 * mid)).normalized();
        let up = (u * (1.0 - t) + w * t + v(0.0, 2.0 * mid, 0.0)).normalized();
        (
            p + way * t + v(0.0, 0.035, 0.012) * mid,
            ahead,
            up,
            0.25 + 0.7 * beat.sin().abs(),
        )
    };
    let pose = facing(ahead - up * ahead.dot(up), up);
    let (dark, belly, fur, baskets, wings) = bee(open, 5.0 * here.min(stay))?;
    let set = |mut s: Surf| {
        s.map(|p| at + pose.mul_vec(p));
        s
    };
    let stripes = image([4, 512], |_, b| {
        // Dark edge of each ring behind a pale felt band.
        let f = (b * 6.0).fract();
        let c = mix([0.42, 0.2, 0.06], [0.03, 0.02, 0.014], smooth(0.35, 0.6, f));
        let c = mix(c, [0.5, 0.38, 0.22], smooth(0.12, 0.02, f));
        mix(c, [0.025, 0.018, 0.013], smooth(0.55, 0.95, b))
    })?;
    let map = laid(stripes, &belly, |p| [0.5, (-(p.x / 1e-3) - 0.7) / 7.0]);
    let horn = stuff::Kit {
        tones: vec![rgb::reflectance([0.99; 3])],
        tone: echo_light::integrator::extended::grain::Grain::even(0.0),
        index: 1.5,
        alpha: echo_light::integrator::extended::grain::Grain::even(0.28),
        relief: None,
        through: 0.0,
        lying: false,
    }
    .made()?;
    let hair: Arc<Mesh> = shared(
        Surf::tube(
            &[v(0.0, -0.05, 0.0), v(0.03, 0.4, 0.0), v(0.12, 0.8, 0.0)],
            3,
            |k| [0.022, 0.016, 0.006][k],
        ),
        false,
    )?;
    let fur: Vec<HerdCopy> = fur
        .into_iter()
        .map(|c| HerdCopy {
            rotation: pose * c.rotation,
            position: at + pose.mul_vec(c.position),
            ..c
        })
        .collect();
    let colours = [[0.86, 0.5, 0.03], [0.82, 0.8, 0.62]];
    // Pollen on the fur, by the flowers that it is from.
    let load = delivered(&kinds, k + 1);
    let dust: Vec<Vec<HerdCopy>> = (0..2)
        .map(|kind| {
            (0..(620.0 * load[kind]) as usize)
                .map(|i| {
                    let u = dice(&rng, i, 30 + kind as u32);
                    let c = &fur[((u(0) * 4500.0) as usize).min(4499)];
                    copy(
                        0,
                        c.position + c.rotation.mul_vec(v(0.03e-3, 0.55e-3 * u(1), 0.0)),
                        3.4e-5 + 2.0e-5 * u(2),
                    )
                })
                .collect()
        })
        .collect();
    let mut parts = vec![
        set(dark).round(paint([0.022, 0.017, 0.014], 0.25)?)?,
        set(belly).round(horn.with_reflectance_map(map))?,
        herd(
            vec![hair],
            fur,
            tissue([[0.34, 0.22, 0.09], [0.55, 0.4, 0.2]], 0.002, 0.25, 231)?,
        ),
        set(baskets).round(tissue(
            [[0.75, 0.38, 0.02], [0.88, 0.55, 0.05]],
            2e-4,
            0.0,
            232,
        )?)?,
        set(wings).round(bare(vec![soapy(ScalarField::Uniform(700e-9))?]))?,
    ];
    // Flowers: petals in two rows, florets in the pattern of the golden angle, stems.
    let petal = |kind: usize, m: u64| {
        let (long, wide) = [(0.0205, 0.0034), (0.0185, 0.0024)][kind];
        shared(
            Surf::grid(10, 16, false, |a, b| {
                let w = wide
                    * (0.42 + 0.58 * smooth(0.0, 0.45, b))
                    * (1.0 - smooth(0.82, 1.06, b)).sqrt();
                let x = (2.0 * a - 1.0) * w;
                let r = 0.9 * DISC + long * b;
                // Two grooves along the petal, and a sag towards the tip.
                let y = 0.0006 * (PI * 2.5 * (2.0 * a - 1.0)).cos() + 0.0022 * (PI * b).sin()
                    - 0.0035 * b * b
                    + 0.0012 * noise(60 + m, v(a, 4.0 * b, m as f64), 2);
                v(r, y - 0.0005, x)
            }),
            true,
        )
    };
    let mut petals: [Vec<Arc<Mesh>>; 2] = [Vec::new(), Vec::new()];
    for (kind, set) in petals.iter_mut().enumerate() {
        for m in 0..6 {
            set.push(petal(kind, m)?);
        }
    }
    let mut leaves: [Vec<HerdCopy>; 2] = [Vec::new(), Vec::new()];
    let mut florets = Vec::new();
    let mut pollen: [Vec<HerdCopy>; 2] = [Vec::new(), Vec::new()];
    let mut stems = Surf::default();
    let mut discs = Surf::default();
    for (f, &(c, up, kind)) in flowers.iter().enumerate() {
        let turn = upright(up, 0.9 * f as f64);
        let n = [23, 34][kind];
        for i in 0..n {
            let u = dice(&rng, 100 * f + i, 1);
            let a = 2.0 * PI * (i as f64 + 0.25 * (u(0) - 0.5)) / n as f64;
            let high = 0.10 * f64::from(i as u32 % 2) + 0.22 * (u(1) - 0.5);
            let (s, co) = a.sin_cos();
            let (sh, ch) = high.sin_cos();
            let r = Mat3::from_rows([[co * ch, -co * sh, s], [sh, ch, 0.0], [-s * ch, s * sh, co]]);
            leaves[kind].push(HerdCopy {
                mesh: (6.0 * u(2)) as u32 % 6,
                rotation: turn * r,
                scale: 0.93 + 0.14 * u(3),
                position: c,
            });
        }
        for i in 0..340 {
            let q = ((i as f64 + 0.5) / 340.0).sqrt();
            let a = 2.0 * PI * 0.618_034 * i as f64;
            let p = dome(a, q);
            let out = v(p.x * 0.9 * q, 0.6 * DISC, p.z * 0.9 * q).normalized();
            florets.push(HerdCopy {
                rotation: turn * upright(out, a),
                ..copy(
                    u32::from(q < 0.45) as usize,
                    c + turn.mul_vec(p),
                    1.0 - 0.25 * (1.0 - q),
                )
            });
        }
        // What the bee has left on this flower so far.
        let mut got = [0.0; 2];
        for (j, _) in order
            .iter()
            .enumerate()
            .take(k + 1)
            .filter(|(_, o)| **o == f)
        {
            let share = if j == k { (here / stay).min(1.0) } else { 1.0 };
            let d = delivered(&kinds, j);
            got[0] += share * d[0];
            got[1] += share * d[1];
        }
        for (from, set) in pollen.iter_mut().enumerate() {
            for i in 0..(260.0 * got[from]) as usize {
                let u = dice(&rng, 5000 * f + i, 40 + from as u32);
                let p = dome(2.0 * PI * u(0), 0.95 * u(1).sqrt());
                set.push(copy(
                    0,
                    c + turn.mul_vec(p + v(0.0, 0.0010 + 0.0002 * u(2), 0.0)),
                    4.0e-5 + 2.0e-5 * u(3),
                ));
            }
        }
        let mut base = Surf::lathe(
            &[
                (0.0, -0.004),
                (0.004, -0.0035),
                (0.0088, -0.0005),
                (DISC, 0.0),
                (0.0, 0.0036),
            ],
            40,
        );
        base.map(|p| c + turn.mul_vec(p));
        discs.add(base);
        let foot = v(c.x * 1.5 + 0.03, 0.0, c.z * 1.4 - 0.03);
        let path: Vec<V> = (0..=14)
            .map(|i| {
                let t = f64::from(i) / 14.0;
                let e = c - up * 0.004;
                // Leaves the ground upright and ends along the axis of the flower.
                foot * (1.0 - t) * (1.0 - t) + (e - up * 0.13) * (2.0 * t * (1.0 - t)) + e * (t * t)
            })
            .collect();
        stems.add(Surf::tube(&path, 10, |_| 0.0011));
    }
    let floret = |open: bool| {
        let mm = 1e-3;
        let mut s = Surf::lathe(
            &if open {
                vec![
                    (0.0, -0.4 * mm),
                    (0.24 * mm, -0.3 * mm),
                    (0.26 * mm, 0.5 * mm),
                    (0.4 * mm, 0.8 * mm),
                    (0.2 * mm, 0.62 * mm),
                    (0.0, 0.6 * mm),
                ]
            } else {
                vec![
                    (0.0, -0.4 * mm),
                    (0.25 * mm, -0.2 * mm),
                    (0.3 * mm, 0.25 * mm),
                    (0.16 * mm, 0.5 * mm),
                    (0.0, 0.55 * mm),
                ]
            },
            10,
        );
        if open {
            s.add(Surf::tube(
                &[v(0.0, 0.5 * mm, 0.0), v(0.0, 1.15 * mm, 0.0)],
                6,
                |_| 0.09 * mm,
            ));
        }
        shared(s, true)
    };
    let speck = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 6), true)?;
    let [white, violet] = petals;
    let [w, b] = leaves;
    parts.extend([
        herd(
            white,
            w,
            tissue([[0.8, 0.8, 0.78], [0.92, 0.92, 0.91]], 0.006, 0.3, 233)?,
        ),
        herd(
            violet,
            b,
            tissue([[0.3, 0.2, 0.55], [0.46, 0.34, 0.7]], 0.006, 0.3, 234)?,
        ),
        herd(
            vec![floret(true)?, floret(false)?],
            florets,
            tissue([[0.72, 0.4, 0.01], [0.86, 0.6, 0.03]], 0.0015, 0.1, 235)?,
        ),
        discs.round(tissue(
            [[0.2, 0.24, 0.05], [0.4, 0.36, 0.06]],
            0.002,
            0.0,
            236,
        )?)?,
        stems.round(tissue(
            [[0.1, 0.17, 0.04], [0.17, 0.25, 0.07]],
            0.02,
            0.05,
            237,
        )?)?,
    ]);
    for (set, c) in dust
        .into_iter()
        .zip(colours)
        .chain(pollen.into_iter().zip(colours))
    {
        if !set.is_empty() {
            parts.push(herd(
                vec![speck.clone()],
                set,
                tissue([c.map(|x| 0.85 * x), c], 1e-4, 0.0, 238)?,
            ));
        }
    }
    if cx.get("meadow") > 0.5 {
        parts.extend(lawn(cx, 0.3, 0.9)?);
    }
    Ok(parts.into())
}

pub(super) const DANDELION_SEEDS: Phenomenon = Phenomenon {
    id: "dandelion_seeds",
    label: "風に飛ぶタンポポの綿毛",
    group: Group::Life,
    terms: &["PH-26-010"],
    about: "熟したタンポポの頭から、風に引かれた種が一つずつ離れて流れていく。冠毛のおかげで落ちる速さは毎秒 0.3 m ほどしかなく（パラメータ seed_fall_speed）、その間に草の上の風（高さの対数で強まる）が遠くへ運ぶ。離れる時刻は乱数で、風の当たる側ほど早い。突風は平均の 2 割の揺れを数個の波で与える。離れやすさは仮の値（unverified）。冠毛の毛は実物より数倍太い",
    inputs: &[
        input("wind", "高さ 2 m の風速", "m/s", 1.0, 0.0, 10.0),
        input("hold", "種が付いている平均の時間", "s", 7.0, 0.5, 100.0),
        input("meadow", "草原（0 か 1）", "1", 1.0, 0.0, 1.0),
        input("seed", "乱数の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(14.0),
    view: View::new(
        [0.09, 0.25, 0.24],
        [0.042, 0.262, 0.0],
        36.0,
        Light::Bare(24.0, 200.0),
    ),
    build: dandelion_seeds,
};

pub(super) const BEE_POLLINATION: Phenomenon = Phenomenon {
    id: "bee_pollination",
    label: "花粉を運ぶミツバチ",
    group: Group::Life,
    terms: &["PH-26-009"],
    about: "ミツバチが花から花へ移り、毛に付いた花粉が次の花のめしべに落ちる。ミツバチは同じ種の花を続けて訪れやすい（定花性、パラメータ visit_constancy）ので、花粉の多くが同じ種に届く。橙の粒は白い花、淡い黄の粒は紫の花の花粉。一回の訪問で運んでいる花粉の 4 分の 1 が落ちるとする（unverified）。蜂と花は決まった形で、花粉の粒は実物の約 3 倍の大きさ、訪れる順と粒の位置は乱数",
    inputs: &[
        input("meadow", "草原（0 か 1）", "1", 1.0, 0.0, 1.0),
        input("seed", "乱数の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(42.0),
    view: View::new(
        [0.045, 0.362, 0.088],
        [0.002, 0.3035, 0.0],
        32.0,
        Light::Bare(48.0, 60.0),
    ),
    build: bee_pollination,
};
