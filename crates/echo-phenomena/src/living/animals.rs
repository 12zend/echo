//! A chameleon that changes its colour and a jellyfish that glows.
//!
//! Terms: PH-14-068, PH-14-037

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::VolumeEmission;
use echo_light::integrator::extended::grain::Pattern;
use echo_light::integrator::{Material, Primitive};

use super::tools::{
    SEED, ball, bell, blend, egg, glowing, ground, iso, mix, projected, rod, smooth, times,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal, grain, term};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

// ---------------------------------------------------------------- chameleon

/// Wavelength (m) that a lattice of guanine crystals with the spacing `gap` (centre to centre) throws back
/// straight: Bragg's law for the planes (111) of a cubic close packing, with the mean index of crystals (1.83)
/// that fill a third of the plasma (1.33). Teyssier et al. 2015, Nat. Commun. 6, 6368 (spacing from memory,
/// unverified).
///
/// Terms: PH-14-068
fn bragg(gap: f64) -> f64 {
    let n = (0.33 * 1.83f64.powi(2) + 0.67 * 1.33f64.powi(2)).sqrt();
    2.0 * n * gap * (2.0f64 / 3.0).sqrt()
}

/// Linear sRGB of the skin: light that comes back from the lattice, through a yellow pigment, over a dark
/// layer; `cover` is the share of the surface that black pigment cells have spread over.
fn chrome(wave: f64, yellow: f64, cover: f64) -> [f64; 3] {
    let mut c = [0.0; 3];
    let mut white = [0.0; 3];
    for i in 0..61 {
        let l = 400.0 + 5.0 * f64::from(i);
        // Domains of the lattice differ: a broad band. A little light of all colours is scattered.
        let back = 0.07 + 0.62 * (-0.5 * ((l - wave * 1e9) / 38.0).powi(2)).exp();
        let pigment = (-yellow * 2.6 / (1.0 + ((l - 487.0) / 13.0).exp())).exp();
        let r = back * pigment * (1.0 - cover) + 0.022 * cover;
        // Gaussian fits of the colour matching functions (Wyman et al. 2013).
        let g = |m: f64, a: f64, b: f64| {
            let t = (l - m) * if l < m { a } else { b };
            (-0.5 * t * t).exp()
        };
        let x = 0.362 * g(442.0, 0.0624, 0.0374) + 1.056 * g(599.8, 0.0264, 0.0323)
            - 0.065 * g(501.1, 0.0490, 0.0382);
        let y = 0.821 * g(568.8, 0.0213, 0.0247) + 0.286 * g(530.9, 0.0613, 0.0322);
        let z = 1.217 * g(437.0, 0.0845, 0.0278) + 0.681 * g(459.0, 0.0385, 0.0725);
        let m = [
            3.2406 * x - 1.5372 * y - 0.4986 * z,
            -0.9689 * x + 1.8758 * y + 0.0415 * z,
            0.0557 * x - 0.2040 * y + 1.0570 * z,
        ];
        (0..3).for_each(|k| {
            c[k] += r * m[k];
            white[k] += m[k];
        });
    }
    std::array::from_fn(|k| (c[k] / white[k]).clamp(0.004, 0.95))
}

fn chameleon(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xCAE);
    // Calm, then excited over two minutes.
    let mood = smooth(10.0, 110.0, cx.time);
    let calm = cx.get("calm") * 1e-9;
    let gap = calm * (1.0 + 0.01 * cx.get("widen") * mood);
    // The branch, slightly bent.
    let limb = |x: f64| {
        v(
            x,
            0.150 + 0.10 * x + 0.004 * (x * 30.0).sin(),
            0.003 * (x * 22.0).sin(),
        )
    };
    let b = |x: f64, y: f64, z: f64| v(x, 0.175 + 0.10 * x + y, z);
    // Tail: from the hip down behind the branch and rolled up.
    let mut tail: Vec<(V, f64)> = Vec::new();
    let mut at = b(-0.050, 0.016, 0.0);
    let mut turn = PI + 0.25;
    for i in 0..90 {
        let t = f64::from(i) / 90.0;
        tail.push((at, 0.0086 * (1.0 - t).powf(0.75) + 0.0010));
        let ds = 0.0022;
        // The coil gets tighter towards the tip.
        turn += ds
            * if t < 0.22 {
                6.0
            } else {
                62.0 + 190.0 * (t - 0.22).powf(1.6)
            };
        at = at + v(turn.cos(), turn.sin(), 0.0) * ds;
    }
    let leg =
        |hip: V, knee: V, foot: V| [(hip, knee, 0.0068, 0.0046), (knee, foot, 0.0046, 0.0036)];
    let mut legs = Vec::new();
    for (side, shift) in [(1.0, 0.0), (-1.0, 0.012)] {
        let grip = |x: f64| limb(x) + v(0.0, 0.0065, 0.0055 * side);
        let front = 0.052 - shift;
        let rear = -0.026 - 1.4 * shift;
        legs.extend(leg(
            b(0.034, 0.010, 0.009 * side),
            b(0.030 - shift, -0.006, 0.021 * side),
            grip(front),
        ));
        legs.extend(leg(
            b(-0.036, 0.008, 0.008 * side),
            b(-0.014 - shift, -0.004, 0.021 * side),
            grip(rear),
        ));
        // Toes in two bundles around the branch.
        for x in [front, rear] {
            let p = limb(x);
            for d in [-0.0035, 0.0035] {
                let q = p + v(d, 0.0, 0.0);
                legs.push((
                    q + v(0.0, 0.0085, 0.004 * side),
                    q + v(0.0, 0.001, 0.0092 * side),
                    0.0030,
                    0.0026,
                ));
                legs.push((
                    q + v(0.0, 0.001, 0.0092 * side),
                    q + v(0.0, -0.0065, 0.0058 * side),
                    0.0026,
                    0.0014,
                ));
            }
        }
    }
    let shape = |p: V| {
        let mut d = egg(p, b(-0.004, 0.020, 0.0), v(0.052, 0.0265, 0.0135));
        d = blend(
            d,
            egg(p, b(0.030, 0.022, 0.0), v(0.026, 0.018, 0.0115)),
            0.010,
        );
        // Head with the high casque and the jaw.
        let head = blend(
            egg(p, b(0.060, 0.030, 0.0), v(0.021, 0.0135, 0.0100)),
            rod(
                p,
                b(0.066, 0.027, 0.0),
                b(0.084, 0.0225, 0.0),
                0.0085,
                0.0052,
            ),
            0.006,
        );
        let head = blend(
            head,
            rod(
                p,
                b(0.050, 0.036, 0.0),
                b(0.034, 0.054, 0.0),
                0.0085,
                0.0022,
            ),
            0.010,
        );
        d = blend(d, head, 0.007);
        // Ridge over the eye.
        for s in [-1.0, 1.0] {
            d = blend(
                d,
                rod(
                    p,
                    b(0.040, 0.047, 0.003 * s),
                    b(0.080, 0.0295, 0.0052 * s),
                    0.0014,
                    0.0014,
                ),
                0.003,
            );
        }
        // Mouth line.
        let mouth = 0.0205 + 0.05 * (0.084 - p.x).max(0.0);
        let from = p.y - 0.175 - 0.10 * p.x;
        d -= 0.0010 * bell(from, mouth, 0.0007) * smooth(0.050, 0.056, p.x);
        // Ribs.
        d += 0.0005
            * (p.x * 900.0 + 9.0 * p.y).sin()
            * smooth(-0.045, -0.02, p.x)
            * smooth(0.03, 0.01, p.x);
        for &(a, q, r, s) in &legs {
            d = blend(d, rod(p, a, q, r, s), 0.0025);
        }
        let mut t = f64::NEG_INFINITY;
        for w in tail.windows(2) {
            t = t.max(rod(p, w[0].0, w[1].0, w[0].1, w[1].1));
        }
        d = blend(d, t, 0.004);
        // Crest of small teeth along the back.
        d
    };
    let (lo, hi) = (v(-0.135, 0.075, -0.030), v(0.105, 0.245, 0.030));
    let mut body = iso(lo, hi, 0.00062, shape);
    // Teeth of the crest.
    for i in 0..58 {
        let t = f64::from(i) / 57.0;
        let x = 0.034 - 0.085 * t;
        // Climb onto the back from above.
        let mut y = 0.245;
        while y > 0.10 && shape(v(x, y, 0.0)) < 0.0 {
            y -= 0.0004;
        }
        let h = 0.0021 * (1.0 - 0.5 * t);
        body.add(ball(v(x, y, 0.0), v(0.00075, h, 0.0007), 5));
    }
    let (green, light, hot) = (
        chrome(bragg(gap), 0.75, 0.10 * (1.0 - mood)),
        chrome(bragg(gap * 1.04), 0.45, 0.0),
        chrome(bragg(gap * 1.12), 1.0, 0.0),
    );
    let stripe = chrome(bragg(calm * 0.95), 0.05, 0.05);
    let skin = projected(
        body,
        (lo, hi),
        [2400, 1700],
        |x, y| {
            let p = v(x, y, 0.0);
            let from = y - 0.175 - 0.10 * x;
            let warp = 0.004 * noise(seed + 1, p * 70.0, 3);
            // Upright bands on the body and rings on the tail.
            let band = ((x + warp + 0.25 * (from - 0.02).abs()) * 2.0 * PI / 0.0165).sin();
            let trunk =
                smooth(-0.056, -0.045, x) * smooth(0.040, 0.030, x) * smooth(-0.012, -0.002, from);
            let band = smooth(0.1, 0.7, band) * (0.35 + 0.65 * trunk);
            let side = bell(from, 0.021 + 0.25 * warp, 0.0032)
                * smooth(-0.05, -0.035, x)
                * smooth(0.045, 0.03, x);
            let mut c = mix(green, light, 0.5 + 0.8 * noise(seed + 2, p * 160.0, 3));
            let dark = times(green, 0.42);
            c = mix(c, mix(dark, hot, mood), 0.85 * band);
            c = mix(
                c,
                mix(stripe, [0.80, 0.76, 0.62], 0.4 + 0.5 * mood),
                0.8 * side,
            );
            // Scales: a grain of about a millimetre with dark seams.
            let scale = noise(seed + 3, p * 900.0, 2);
            let c = times(c, 1.0 + 0.35 * scale);
            // Rays around the eye.
            let (ex, ey) = (x - 0.0655, from - 0.0315);
            let r = ex.hypot(ey);
            let ray = (ey.atan2(ex) * 9.0).sin();
            mix(
                c,
                times(hot, 0.5),
                0.55 * smooth(0.2, 0.8, ray) * bell(r, 0.0095, 0.0030),
            )
        },
        ground(
            0.12,
            0.004,
            1.45,
            grain(0.40, (0.15, 0.8), vec![fractal([0.003; 3], 2, 0.1, 1901)]),
            vec![
                term(Pattern::Grains, 0.00125, 2.6e-4, 1902),
                term(Pattern::Grains, 0.0030, 1.6e-4, 1903),
            ],
            1900,
        )
        .made()?,
    )?;
    // Turrets of the eyes: cones of skin with a small opening, looking forward and to the camera.
    let mut lids = Surf::default();
    let mut pupils = Surf::default();
    for s in [-1.0, 1.0] {
        let c = b(0.0655, 0.0315, 0.0082 * s);
        let look = v(0.35, 0.05, s).normalized();
        let e = crate::shapes::perpendicular(look);
        let f = look.cross(e);
        lids.add(Surf::grid(40, 26, true, |u, w| {
            let (sn, cs) = (2.0 * PI * u).sin_cos();
            let t = 0.16 + (0.62 * PI - 0.16) * w;
            let r = 0.0061 * (1.0 + 0.05 * (t * 26.0).cos());
            c + (e * cs + f * sn) * (r * t.sin())
                + look * (r * t.cos() * if s > 0.0 { 1.08 } else { 1.0 })
        }));
        pupils.add(ball(c + look * 0.0050, v(0.0013, 0.0013, 0.0013), 12));
    }
    // Branch and leaves around.
    let path: Vec<V> = (0..=60)
        .map(|i| limb(-0.24 + 0.48 * f64::from(i) / 60.0))
        .collect();
    let mut branch = Surf::tube(&path, 60, |_| 0.0068);
    branch.map(|p| {
        let c = limb(p.x);
        c + (p - c) * (1.0 + 0.22 * noise(seed + 5, v(p.x * 60.0, p.y * 200.0, p.z * 200.0), 3))
    });
    let blade = |seed: u64| {
        Surf::grid(8, 18, false, |u, w| {
            let x = (2.0 * u - 1.0) * 0.21 * (PI * w.powf(0.8)).sin().powf(0.8);
            let droop = 0.42 * w * w;
            v(
                x,
                0.10 * x.abs() - droop + 0.03 * noise(seed, v(3.0 * x, 4.0 * w, 0.0), 2),
                w,
            )
        })
    };
    let meshes = (0..5)
        .map(|k| shared(blade(seed + 50 + k), true))
        .collect::<Result<Vec<_>, _>>()?;
    let mut copies = Vec::new();
    for i in 0..900u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        // A dense wall of foliage behind, a few leaves near by.
        let p = v(
            0.95 * (2.0 * u(0) - 1.0),
            -0.25 + 0.95 * u(1),
            -0.22 - 0.35 * u(2),
        );
        copies.push(HerdCopy {
            mesh: i % 5,
            rotation: upright(
                v(0.9 * (u(3) - 0.5), 0.7, 0.35 + 0.8 * u(4)),
                2.0 * PI * u(5),
            ),
            scale: 0.07 + 0.07 * u(6),
            position: p,
        });
    }
    Ok(vec![
        skin,
        lids.round(stuff::glaze(mix(light, hot, 0.5 * mood), 0.45, 1911)?)?,
        pupils.round(stuff::glaze([0.006, 0.005, 0.004], 0.05, 1912)?)?,
        branch.round(stuff::bark(1914)?)?,
        herd(
            meshes,
            copies,
            stuff::leaf(
                &[[0.035, 0.10, 0.018], [0.07, 0.17, 0.03], [0.13, 0.26, 0.05]],
                1916,
            )?,
        ),
    ]
    .into())
}

pub(super) const CHAMELEON: Phenomenon = Phenomenon {
    id: "chameleon",
    label: "カメレオンの色変わり",
    group: Group::Life,
    terms: &["PH-14-068"],
    about: "落ち着いた緑から、興奮して 2 分ほどで黄や橙に変わる。皮膚の細胞の中の小さな結晶が並ぶ間隔が広がると、跳ね返す光の波長が長くなる（ブラッグの式）。その光が黄色い色素の層を通った色を計算して体に塗る。間隔と広がり方は文献の値の記憶で未照合。向きによる色の変化は入れない。体の形、縞の場所は決めた形",
    inputs: &[
        input(
            "calm",
            "落ち着いたときの結晶の間隔",
            "nm",
            212.0,
            150.0,
            300.0,
        ),
        input("widen", "興奮で広がる割合", "%", 20.0, 0.0, 50.0),
        SEED,
    ],
    duration: Some(120.0),
    view: View::new(
        [0.035, 0.220, 0.42],
        [-0.012, 0.176, 0.0],
        23.0,
        Light::Bare(50.0, 60.0),
    ),
    build: chameleon,
};

// ---------------------------------------------------------------- jellyfish

/// Radius of the bell (m) over its size at the phase of a beat: it closes in the first third and opens slowly.
fn beat(t: f64) -> f64 {
    let p = t.rem_euclid(1.0);
    1.0 - 0.16
        * if p < 0.3 {
            smooth(0.0, 0.3, p)
        } else {
            smooth(1.0, 0.3, p)
        }
}

/// Light of a touch `t` seconds after it: calcium lets aequorin react within 0.1 s, then it fades (1.2 s;
/// unverified).
///
/// Terms: PH-14-037
fn flash(t: f64) -> f64 {
    if t < 0.0 {
        0.0
    } else {
        (1.0 - (-t / 0.1).exp()) * (-t / 1.2).exp()
    }
}

fn jellyfish(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x1E1);
    let size = 0.5e-2 * cx.get("size");
    let k = beat(cx.time);
    let r = size * k;
    // The bell gets higher as it closes and keeps its volume.
    let high = 0.62 * size / (k * k);
    let c = v(0.0, 0.30, 0.0);
    let tilt: f64 = 0.30;
    let (st, ct) = tilt.sin_cos();
    // From the frame of the animal to the world: leaning to the right and towards the camera.
    let out = move |p: V| {
        let q = v(p.x * ct + p.y * st, p.y * ct - p.x * st, p.z);
        c + v(q.x, q.y * 0.94 - q.z * 0.34, q.z * 0.94 + q.y * 0.34)
    };
    let inn = move |p: V| {
        let q = p - c;
        let q = v(q.x, q.y * 0.94 + q.z * 0.34, q.z * 0.94 - q.y * 0.34);
        v(q.x * ct - q.y * st, q.x * st + q.y * ct, q.z)
    };
    // Outer and inner face of the jelly at the distance q from the axis (in units of r).
    let outer = move |q: f64| high * (1.0 - q.powf(2.6)).max(0.0).powf(0.62);
    let inner =
        move |q: f64| 0.55 * high * (1.0 - (q / 0.97).min(1.0).powf(3.0)).max(0.0).powf(0.6);
    let box_of = |a: f64, lo: f64, hi: f64| (c - v(a, -lo, a), c + v(a, hi, a));
    let (lo, hi) = box_of(1.35 * size, -0.75 * size, 1.15 * size);
    // Jelly scatters a little, its faces and the canals more.
    let dens = move |p: V| {
        let p = inn(p);
        let q = p.x.hypot(p.z) / r;
        if q >= 1.02 {
            return 0.0;
        }
        let (a, b) = (outer(q.min(1.0)), inner(q));
        let w = 0.0011;
        let skin = bell(p.y, a, w) + 0.7 * bell(p.y, b, w);
        let body = if p.y < a && p.y > b { 0.05 } else { 0.0 };
        let angle = p.z.atan2(p.x);
        // About a hundred fine canals run from the stomach to the rim.
        let n = 72.0;
        let near = ((angle / (2.0 * PI) * n).fract().abs() - 0.5).abs() * 2.0 * PI / n * q * r;
        let canal = bell(near, 0.0, 0.00055) * bell(p.y, b, 0.0014) * smooth(0.22, 0.35, q) * 6.0;
        let stomach = 1.5 * smooth(0.36, 0.26, q) * bell(p.y, b - 0.0015, 0.0035);
        let rim = 2.0 * bell(q, 0.985, 0.012) * bell(p.y, 0.0, 0.0022);
        skin * 0.55 + body + canal + stomach + rim
    };
    let lattice = tabulate(lo, hi, 230, dens)?;
    let jelly = cloud(
        lattice,
        flat(0.4),
        rgb::sampled(|l| 26.0 * (0.5e-6 / l.value()).powf(0.7)),
        phases::hg(0.55)?,
    )?;
    // Glow in small grains along the rim: blue light of aequorin, sent out again in green by GFP (508 nm).
    let peak = cx.get("wave") * 1e-9;
    let now = flash(cx.time - 0.4) + 0.12;
    let grains = 96.0;
    let ring = Arc::new(tabulate(lo, hi, 230, move |p| {
        let p = inn(p);
        let q = p.x.hypot(p.z) / r;
        if !(0.9..1.08).contains(&q) || p.y.abs() > 0.008 {
            return 0.0;
        }
        let a = (p.z.atan2(p.x) / (2.0 * PI) + 0.5) * grains;
        let own = 0.45 + 0.9 * noise(seed + 3, v(a.floor() * 1.7, 0.0, 0.0), 1).abs();
        let along = ((a.fract() - 0.5) / grains * 2.0 * PI * r / 0.0011).powi(2);
        own * (-along - ((q - 0.985) * r / 0.0010).powi(2) - (p.y / 0.0011).powi(2)).exp()
    })?);
    let power = cx.get("glow") * now;
    let glow = rgb::sampled(move |l| {
        let d = l.value() - peak;
        // GFP falls steeply on the blue side and has a tail in the green.
        let w = if d < 0.0 { 11e-9 } else { 21e-9 };
        power * 6.0e9 * (-0.5 * (d / w).powi(2)).exp()
    });
    let light = cloud((*ring).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(ring, glow));
    // Fine tentacles trail behind.
    let mut threads = Surf::default();
    for i in 0..88u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        let a = 2.0 * PI * (f64::from(i) + 0.3 * u(0)) / 88.0;
        let long = size * (1.4 + 2.4 * u(1));
        let n = 40;
        let path: Vec<V> = (0..=n)
            .map(|j| {
                let t = f64::from(j) / f64::from(n);
                let s = t * long;
                // The beat runs down the threads.
                let wide = 0.985 * size * beat(cx.time - 5.0 * s) * (1.0 - 0.25 * t);
                let w = |m: u64| {
                    0.35 * size
                        * t
                        * noise(
                            seed + m,
                            v(
                                1.6 * a.cos() + 0.3 * u(2),
                                1.6 * a.sin(),
                                9.0 * s - 0.25 * cx.time,
                            ),
                            2,
                        )
                };
                out(v(wide * a.cos() + w(7), -s, wide * a.sin() + w(8)))
            })
            .collect();
        threads.add(Surf::tube(&path, 5, |j| {
            1.9e-4 * (1.0 - 0.8 * j as f64 / f64::from(n))
        }));
    }
    // Water behind: light from above that fades with the depth, and drifting specks.
    let level = cx.get("sea");
    let back = glowing(
        [1, 1],
        |a, b| v(3.0 * (a - 0.5), 0.30 + 2.2 * (b - 0.5), -0.9),
        [1200, 900],
        |a, b| {
            let depth = 1.0 - b;
            let shaft = 1.0 + 0.30 * noise(seed + 11, v(7.0 * a + 1.5 * b, 0.6 * b, 0.0), 3) * b;
            let d = 2.6 * depth;
            [
                0.05 * (-3.2 * d).exp() * shaft,
                0.42 * (-1.35 * d).exp() * shaft,
                0.95 * (-0.95 * d).exp() * shaft,
            ]
        },
        rgb::sampled(move |l| level * 1.1e5 * rgb::d65(l) / 100.0),
    )?;
    // Dim light from the surface falls on the animal.
    let top = Surf::grid(1, 1, false, |a, b| {
        v(1.4 * (a - 0.5), 1.0, 1.4 * (b - 0.5) + 0.3)
    });
    let sky = rgb::sampled(move |l| {
        let x = (l.value() - 0.475e-6) / 0.045e-6;
        level * 1.5e7 * (-0.5 * x * x).exp()
    });
    let mut specks = Surf::default();
    for i in 0..420u32 {
        let u = |c| rng.uniform_f64(i, 3, c);
        let p = v(0.7 * (u(0) - 0.5), 0.02 + 0.56 * u(1), -0.45 + 0.75 * u(2));
        let s = 1.2e-4 + 4.0e-4 * u(3).powi(4);
        specks.add(ball(p, v(s, s * (0.5 + u(4)), s), 4));
    }
    let mut parts: Parts = vec![
        back,
        Primitive::new(
            top.mesh(false)?,
            Material::lambertian(flat(0.0)).with_emission_spectrum(sky),
        ),
        threads.round(stuff::glaze([0.62, 0.62, 0.62], 0.5, 1931)?)?,
        specks.round(crate::surfaces::matte([0.75, 0.72, 0.66]))?,
    ]
    .into();
    parts.volumes.push(jelly);
    parts.volumes.push(light);
    Ok(parts)
}

pub(super) const JELLYFISH: Phenomenon = Phenomenon {
    id: "jellyfish",
    label: "光るオワンクラゲ",
    group: Group::Life,
    terms: &["PH-14-037"],
    about: "暗い海のオワンクラゲ。触れられると縁に並ぶ粒の中でカルシウムがたんぱく質イクオリンに付いて光り、そのエネルギーを受けた緑色のたんぱく質が 508 nm の光を出し、1 秒ほどで弱まる。透明な傘は光をわずかに散らす体積で、光の粒に照らされて見える。泳ぎは決めた周期の動きで水の流れは計算しない。明るさは長い露出の写真に合わせた値で実物より強い（未照合）。傘と触手の形は決めた形",
    inputs: &[
        input("size", "傘の直径", "cm", 11.0, 3.0, 20.0),
        input("wave", "光の中心波長", "nm", 508.0, 420.0, 650.0),
        input("glow", "光の強さ", "1", 1.0, 0.0, 10.0),
        input("sea", "水面からの光", "1", 1.0, 0.0, 10.0),
        SEED,
    ],
    duration: Some(3.0),
    view: View::new([0.0, 0.255, 0.48], [-0.008, 0.272, 0.0], 23.0, Light::Void),
    build: jellyfish,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wider_lattices_turn_the_skin_from_green_to_orange() {
        // Mean index 1.51: a spacing of 212 nm throws back 524 nm.
        assert!(
            (bragg(212e-9) * 1e9 - 524.0).abs() < 4.0,
            "{}",
            bragg(212e-9)
        );
        let green = chrome(bragg(212e-9), 0.75, 0.0);
        let hot = chrome(bragg(254e-9), 1.0, 0.0);
        assert!(
            green[1] > 1.4 * green[0] && green[1] > 1.4 * green[2],
            "{green:?}"
        );
        assert!(hot[0] > 1.5 * hot[1] && hot[1] > hot[2], "{hot:?}");
    }

    #[test]
    fn a_flash_rises_fast_and_fades() {
        assert_eq!(flash(-0.1), 0.0);
        let best = (1..300)
            .max_by(|a, b| flash(f64::from(*a) * 0.01).total_cmp(&flash(f64::from(*b) * 0.01)));
        // The peak of two exponentials lies at τ₁ ln(1 + τ₂/τ₁).
        assert!((f64::from(best.unwrap()) * 0.01 - 0.1 * 13f64.ln()).abs() < 0.011);
    }
}
