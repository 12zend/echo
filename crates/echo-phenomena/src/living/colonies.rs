//! Living things that spread from a point: bacteria on a plate, a fungus under a lawn, lichens on a rock.

use std::f64::consts::PI;

use echo_bio::populations::{bacterial_number, biofilm_thickness};
use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::Pattern;
use echo_light::integrator::{Material, Primitive};

use super::tools::{SEED, bell, ground, mix, sheet, smooth, times};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal, grain, term};
use crate::surfaces::{bare, layer};
use crate::{Cx, Group, Parts, Phenomenon, input, library};

/// Thin wall of a clear plastic that light crosses without a change of direction.
fn pane(thick: f64) -> Result<Material, String> {
    let g = library::clear("N-BK7")?;
    Ok(bare(vec![layer(
        move |l: Length| g.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(thick),
    )]))
}

// ---------------------------------------------------------------- bacteria

/// Radius (m) of a colony `hours` after the streak at 37 °C. One cell doubles every `double` hours until the
/// colony is seen (10⁷ cells); then only its rim is fed and it widens evenly, 50 µm/h.
///
/// Terms: PH-14-053
fn colony(hours: f64, lag: f64, double: f64) -> f64 {
    let t = (hours - lag).max(0.0);
    // Cells of 1 µm³ in a dome three times as wide as high.
    let small = |n: f64| 1.0e-6 * (n * 3.0 / (2.0 * PI) * 3.0).cbrt();
    let seen = 1.0e7f64.log2() * double;
    if t < seen {
        small(bacterial_number(1.0, double, t))
    } else {
        small(1.0e7) + 5.0e-5 * (t - seen)
    }
}

/// Radius of the dish inside, m, and height of the jelly.
const DISH: (f64, f64) = (0.0435, 0.0055);

/// Dish with the jelly whose surface rises by `rise(x, z)` and has the colour `colour(x, z)`.
fn dish(
    at: V,
    rise: impl Fn(f64, f64) -> f64,
    colour: impl Fn(f64, f64) -> [f64; 3] + Sync,
    gloss: f64,
    seed: u32,
) -> Result<Vec<Primitive>, String> {
    let (r, top) = DISH;
    let place = |a: f64, b: f64| {
        // Square to disc, evenly.
        let (x, z) = (2.0 * a - 1.0, 1.0 - 2.0 * b);
        (
            r * x * (1.0 - 0.5 * z * z).sqrt(),
            r * z * (1.0 - 0.5 * x * x).sqrt(),
        )
    };
    let mut k = ground(
        0.06,
        0.004,
        1.40,
        grain(
            gloss,
            (0.03, 0.6),
            vec![fractal([0.002; 3], 3, 0.4 * gloss, seed + 1)],
        ),
        vec![fractal([0.006; 3], 2, 1.5e-5, seed + 2)],
        seed,
    );
    k.through = 0.0;
    let jelly = sheet(
        [620, 620],
        |a, b| {
            let (x, z) = place(a, b);
            // The jelly climbs at the wall.
            let edge = 0.0009 * ((x.hypot(z) - r) / 0.0011).exp();
            at + v(x, top + edge + rise(x, z), z)
        },
        [2048, 2048],
        |a, b| {
            let (x, z) = place(a, b);
            colour(x, z)
        },
        k.made()?,
    )?;
    let wall = 0.0012;
    let mut glass = Surf::lathe(
        &[
            (r, 0.0012),
            (r + 0.001, 0.0004),
            (r + 0.5 * wall + 0.001, 0.0025),
            (r + 0.5 * wall + 0.0012, 0.0150),
        ],
        160,
    );
    glass.map(|p| p + at);
    let mut rim = Surf::grid(160, 10, true, |a, b| {
        let ((s, c), (t, d)) = ((2.0 * PI * a).sin_cos(), (-2.0 * PI * b).sin_cos());
        let q = r + 0.5 * wall + 0.0012 + 0.0007 * d;
        v(q * c, 0.0150 + 0.0007 * t, -q * s)
    });
    rim.map(|p| p + at);
    // Side of the jelly behind the wall.
    let mut side = Surf::lathe(&[(r - 0.0002, 0.0012), (r - 0.0002, top + 0.0006)], 160);
    side.map(|p| p + at);
    Ok(vec![
        jelly,
        side.round(stuff::glaze([0.38, 0.26, 0.11], 0.2, seed + 4)?)?,
        glass.round(pane(wall)?)?,
        rim.round(pane(wall)?)?,
    ])
}

fn agar(seed: u64, x: f64, z: f64) -> [f64; 3] {
    let n = noise(seed, v(x, 0.0, z) * 60.0, 4);
    times([0.46, 0.335, 0.165], 1.0 + 0.10 * n)
}

fn bacteria_colony(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xBAC7);
    let hours = cx.time / 3600.0;
    let double = cx.get("double") * cx.si("bio.populations.bacteria_doubling_time_scale")? / 60.0;
    let r = DISH.0;
    // The loop goes to and fro over four fields; each time it takes a few cells along from the field before.
    // The number of cells left on the way falls exponentially.
    let mut spots: Vec<[f64; 4]> = Vec::new();
    let mut id = 0u32;
    let mut carried = cx.get("cells");
    for field in 0..4u32 {
        let turn = 0.35 + 0.5 * PI * f64::from(field);
        let (s, c) = turn.sin_cos();
        let passes = [20, 10, 7, 5][field as usize];
        let gap = [0.0011, 0.0022, 0.0032, 0.0046][field as usize];
        let way = f64::from(passes) * 0.030;
        let mut gone = 0.0f64;
        for k in 0..passes {
            let y = 0.0125 + gap * f64::from(k);
            let half = (r * r * 0.88 - y * y).max(0.0).sqrt().min(0.021);
            let steps = 400;
            for i in 0..steps {
                let t = (f64::from(i) + 0.5) / f64::from(steps);
                let t = if k % 2 == 0 { t } else { 1.0 - t };
                let share = 3.2 * (-3.2 * gone / way).exp() / way;
                gone += 2.0 * half / f64::from(steps);
                let expect = carried * share * 2.0 * half / f64::from(steps);
                id += 1;
                let u = |d| rng.uniform_f64(id, 0, d);
                if u(0) < 1.0 - (-expect).exp() {
                    let x = half * (2.0 * t - 1.0) + 0.004;
                    let y = y + 0.0006 * noise(seed + 2, v(x * 300.0, f64::from(k), 0.0), 2);
                    spots.push([x * c - y * s, x * s + y * c, 1.0 + 1.5 * u(1), u(2)]);
                }
            }
        }
        carried *= 0.07;
    }
    // Colonies side by side share the food: each stops where the next begins.
    let grown = |p: &[f64; 4]| colony(hours, p[2], double);
    let sizes: Vec<f64> = spots
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let free = grown(p);
            let crowd = spots
                .iter()
                .enumerate()
                .filter(|(j, q)| *j != i && (p[0] - q[0]).hypot(p[1] - q[1]) < 0.0035)
                .count() as f64;
            free / (1.0 + 0.16 * crowd).sqrt()
        })
        .collect();
    let cell = 0.004;
    let mut near: std::collections::HashMap<(i32, i32), Vec<usize>> =
        std::collections::HashMap::new();
    for (i, p) in spots.iter().enumerate() {
        let key = |x: f64| (x / cell).floor() as i32;
        for a in -1..=1 {
            for b in -1..=1 {
                near.entry((key(p[0]) + a, key(p[1]) + b))
                    .or_default()
                    .push(i);
            }
        }
    }
    // Height of the domes and the tone of the highest.
    let dome = |x: f64, z: f64| {
        let key = ((x / cell).floor() as i32, (z / cell).floor() as i32);
        let (mut sum, mut tone) = (0.0f64, 0.0);
        for &i in near.get(&key).into_iter().flatten() {
            let p = &spots[i];
            let q = (x - p[0]).hypot(z - p[1]) / sizes[i].max(1e-9);
            if q < 1.0 {
                let h = 0.30 * sizes[i] * (1.0 - q.powf(2.6)).powf(0.55);
                // Neighbours melt into each other.
                sum += h.powi(3);
                tone = p[3];
            }
        }
        (sum.cbrt(), tone)
    };
    let mut parts = dish(
        v(-0.049, 0.0, 0.006),
        |x, z| dome(x, z).0,
        |x, z| {
            let (h, tone) = dome(x, z);
            let cream = mix([0.74, 0.66, 0.46], [0.80, 0.75, 0.58], tone);
            mix(
                agar(seed + 3, x, z),
                cream,
                smooth(0.0, 9e-5, h) * (0.72 + 0.28 * smooth(5e-5, 3e-4, h)),
            )
        },
        0.10,
        1601,
    )?;
    // Biofilm: the cells are held in slime; the sheet grows faster than it can slide and folds.
    let scale = cx.si("bio.populations.biofilm_roughness_scale")?;
    let thick = biofilm_thickness((cx.time - 6.0 * 3600.0).max(0.0), 6.0e-4, 6.0e-9);
    let wide = (0.0015 + 8.0e-4 / 3600.0 * (cx.time - 6.0 * 3600.0).max(0.0)).min(0.034);
    let film = move |x: f64, z: f64| {
        let (x, z) = (x + 0.002, z - 0.001);
        let (q, a) = (x.hypot(z), z.atan2(x));
        let edge = wide * (1.0 + 0.055 * noise(seed + 5, v(2.2 * a.cos(), 2.2 * a.sin(), 0.0), 3));
        let t = q / edge;
        if t >= 1.0 {
            return (0.0, 0.0, t);
        }
        // Folds: a net in the middle, rays towards the rim, one length of about eight thicknesses apart.
        let warp = 0.0022 * noise(seed + 6, v(x, 0.0, z) * 260.0, 3);
        let net = 1.0
            - (3.4 * noise(seed + 7, v(x + warp, 0.0, z - warp) * 330.0, 2))
                .abs()
                .min(1.0);
        let rays = 1.0
            - (3.2 * noise(seed + 8, v(a.cos() * 9.0, a.sin() * 9.0, q * 40.0), 2))
                .abs()
                .min(1.0);
        let core = smooth(0.62, 0.38, t);
        let folds = net * core + rays * (1.0 - core) * smooth(1.0, 0.85, t) * 0.75;
        let ring = 0.35 * bell(t, 0.62, 0.045);
        let body = smooth(1.0, 0.94, t);
        (
            thick * body * (0.55 + scale * (1.9 * folds + ring)),
            folds,
            t,
        )
    };
    parts.extend(dish(
        v(0.049, 0.0, -0.006),
        move |x, z| film(x, z).0,
        move |x, z| {
            let (h, folds, t) = film(x, z);
            let c = mix([0.50, 0.40, 0.25], [0.80, 0.73, 0.57], 0.25 + 0.75 * folds);
            let c = mix(c, [0.70, 0.62, 0.45], 0.6 * smooth(0.7, 0.95, t));
            mix(agar(seed + 4, x, z), c, smooth(0.0, 1.2e-4, h))
        },
        0.30,
        1611,
    )?);
    Ok(parts.into())
}

pub(super) const BACTERIA_COLONY: Phenomenon = Phenomenon {
    id: "bacteria_colony",
    label: "寒天の上の細菌（コロニーとバイオフィルム）",
    group: Group::Life,
    terms: &["PH-14-053", "PH-14-054"],
    about: "左は輪で線を引いてまいた皿。残る菌の数が道のりとともに指数で減り、後の区画では一つの菌から一つの集まりができる。菌は一定の時間で倍になり、見える大きさになった後は縁だけが育って一定の速さで広がる。右は粘る物質で固まった膜（バイオフィルム）で、厚さは飽和する式、しわは決めた模様と乱数。速さは代表値（未照合）。隣と近い集まりが小さくなる度合い、盛り上がりとしわの高さは決めた値。寒天の透け方は入れない",
    inputs: &[
        input("double", "倍になる時間", "分", 22.0, 10.0, 200.0),
        input(
            "cells",
            "はじめに付ける菌の数",
            "1",
            9000.0,
            10.0,
            100_000.0,
        ),
        SEED,
    ],
    duration: Some(60.0 * 3600.0),
    view: View::new(
        [0.0, 0.155, 0.122],
        [0.0, 0.0, 0.003],
        42.0,
        Light::Bare(28.0, 190.0),
    ),
    build: bacteria_colony,
};

// ---------------------------------------------------------------- fairy ring

/// Cap, gills and stem of a mushroom of the height 1; `open` from 0 (button) to 1 (flat).
fn mushroom(open: f64, seed: u64) -> (Surf, Surf) {
    let (r, high) = (0.24 + 0.24 * open, 0.26 - 0.10 * open);
    let n = 44;
    let cap = Surf::grid(48, n, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let wavy = 1.0 + 0.07 * open * noise(seed, v(2.0 * c, 2.0 * s, 0.0), 2);
        // Upper face with a knob, then under the rim back to the stem.
        let (q, y) = if w < 0.6 {
            let t = 1.0 - w / 0.6;
            let q = 1.0 - t;
            let knob = 0.10 * open * (-(q / 0.28).powi(2)).exp();
            (
                q,
                high * ((1.0 - q.powf(2.2 + open)).max(0.0).powf(0.6)) + knob,
            )
        } else {
            let t = (w - 0.6) / 0.4;
            (
                1.0 - 0.86 * t,
                -0.04 * (PI * t).sin() + 0.10 * t * (1.0 - 0.4 * open),
            )
        };
        // Gills under the cap.
        let gill = if w > 0.64 {
            0.014 * (48.0 * PI * u).cos()
        } else {
            0.0
        };
        v(
            r * q * c * wavy,
            1.0 - high * 0.4 + y + gill,
            -r * q * s * wavy,
        )
    });
    let path: Vec<V> = (0..=14)
        .map(|i| {
            let t = f64::from(i) / 14.0;
            v(
                0.06 * noise(seed + 1, v(t * 1.5, 0.0, 0.0), 1),
                -0.12 + 1.06 * t,
                0.05 * (t * 2.0).sin(),
            )
        })
        .collect();
    let stem = Surf::tube(&path, 14, |i| 0.062 - 0.0015 * i as f64);
    (cap, stem)
}

/// Tuft of short grass of the height 1.
fn tuft(seed: u64) -> Surf {
    let rng = Rng::new(seed, 0x7F);
    let mut s = Surf::default();
    for i in 0..26u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        let a = 2.0 * PI * u(0);
        let (d, side) = (v(a.cos(), 0.0, a.sin()), v(-a.sin(), 0.0, a.cos()));
        let b = 2.0 * PI * u(1);
        let q = 0.55 * u(2).sqrt();
        let foot = v(q * b.cos(), -0.1, q * b.sin());
        let long = 0.55 + 0.6 * u(3);
        let bend = 0.3 + 1.3 * u(4) * u(4);
        let wide = 0.022 + 0.014 * u(5);
        s.add(Surf::grid(2, 4, false, |x, w| {
            let t = bend * w;
            let x = 2.0 * x - 1.0;
            foot + (d * (1.0 - t.cos()) + v(0.0, t.sin(), 0.0)) * (long / bend)
                + side * (x * wide * (1.0 - w.powf(1.8)).max(0.03))
                + d * (0.5 * wide * (1.0 - x.abs()))
        }));
    }
    s
}

fn mycelium(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xFA1);
    let years = cx.time / 31_557_600.0;
    let radius = cx.get("speed") * years;
    // The front does not run at the same speed everywhere.
    let front = move |a: f64| {
        radius * (1.0 + 0.055 * noise(seed + 1, v(2.0 * a.cos(), 2.0 * a.sin(), 0.0), 3))
    };
    let bump = move |x: f64, z: f64| 0.028 * noise(seed + 2, v(x, 0.0, z) * 0.9, 3) - 0.006;
    let count = cx.count("mushrooms") as u32;
    let mut caps = Vec::new();
    let mut stems = Vec::new();
    for k in 0..8u32 {
        let (cap, stem) = mushroom(f64::from(k % 4) / 3.0 * 0.9 + 0.1, seed + 30 + u64::from(k));
        caps.push(shared(cap, true)?);
        stems.push(shared(stem, true)?);
    }
    let mut copies = Vec::new();
    for i in 0..count {
        let u = |c| rng.uniform_f64(i, 0, c);
        // They stand in small groups.
        let group = (u(0) * f64::from(count) / 2.6).floor() as u32;
        let g = |c| rng.uniform_f64(group, 1, c);
        let a = 2.0 * PI * g(0) + 0.05 / radius.max(0.2) * (u(1) - 0.5) * 2.0;
        let q = front(a) + 0.05 * (g(1) - 0.5) + 0.06 * (u(2) - 0.5);
        let (x, z) = (q * a.cos(), q * a.sin());
        copies.push(HerdCopy {
            mesh: (u(3) * 8.0) as u32 % 8,
            rotation: upright(
                v(0.35 * (u(4) - 0.5), 1.0, 0.35 * (u(5) - 0.5)),
                2.0 * PI * u(6),
            ),
            scale: 0.050 + 0.050 * u(7),
            position: v(x, bump(x, z), z),
        });
    }
    // Lawn. Where the fungus has just digested the ground it leaves nitrogen: the grass is taller and greener
    // inside of the front; at the front itself it dries out.
    let tufts: Vec<_> = (0..10)
        .map(|k| shared(tuft(seed + 50 + k), true))
        .collect::<Result<_, _>>()?;
    let (mut plain, mut lush, mut dry) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..150_000u32 {
        let u = |c| rng.uniform_f64(i, 2, c);
        let r = 7.5 * u(0).powf(0.62);
        let a = 2.0 * PI * u(1);
        let (x, z) = (r * a.cos(), r * a.sin());
        let d = r - front(a);
        let green = smooth(-0.34, -0.20, d) * smooth(0.02, -0.06, d);
        let brown = 0.5 * bell(d, 0.045, 0.05);
        let high = 0.036 * (0.75 + 0.5 * u(2)) * (1.0 + 0.75 * green) * (1.0 + r / 14.0);
        let copy = HerdCopy {
            mesh: (u(3) * 10.0) as u32 % 10,
            rotation: upright(
                v(0.3 * (u(4) - 0.5), 1.0, 0.3 * (u(5) - 0.5)),
                2.0 * PI * u(6),
            ),
            scale: high,
            position: v(x, bump(x, z), z),
        };
        if u(7) < green {
            lush.push(copy);
        } else if u(8) < brown + 0.05 {
            dry.push(copy);
        } else {
            plain.push(copy);
        }
    }
    let soil = Surf::heights((8.0, 8.0), (260, 260), |x, z| {
        bump(x, z) - 0.05 * smooth(6.8, 7.8, x.hypot(z))
    });
    let mut parts = vec![
        soil.round(stuff::turf(1621)?)?,
        herd(tufts.clone(), plain, stuff::grass(1623)?),
        herd(tufts.clone(), dry, stuff::litter(1625)?),
        herd(
            tufts,
            lush,
            stuff::leaf(
                &[
                    [0.045, 0.130, 0.022],
                    [0.075, 0.185, 0.034],
                    [0.12, 0.24, 0.05],
                ],
                1627,
            )?,
        ),
    ];
    if count > 0 {
        let mut skin = ground(
            0.22,
            0.35,
            1.35,
            grain(0.5, (0.2, 0.8), vec![fractal([0.1; 3], 3, 0.1, 1631)]),
            vec![fractal([0.05; 3], 3, 0.004, 1632)],
            1630,
        );
        skin.tones = [[0.34, 0.18, 0.08], [0.52, 0.32, 0.16], [0.66, 0.47, 0.28]]
            .map(crate::rgb::reflectance)
            .to_vec();
        parts.push(herd(caps, copies.clone(), skin.made()?));
        parts.push(herd(
            stems,
            copies,
            stuff::plaster([0.72, 0.62, 0.46], 1634)?,
        ));
    }
    Ok(parts.into())
}

pub(super) const MYCELIUM: Phenomenon = Phenomenon {
    id: "mycelium",
    label: "芝生のキノコの輪",
    group: Group::Life,
    terms: &["PH-14-066"],
    about: "土の中の菌糸は先端だけで伸びるので、一点から始まった菌は毎年ほぼ同じ幅ずつ外へ広がり、その縁にキノコの輪が出る。輪の半径は 速さ × 年数。縁のすぐ内側は分解でできた窒素で草が濃く高く、縁の上は乾いて枯れる。輪のゆがみ、キノコの場所と開き方は乱数で、草の伸びの差は代表的な見た目（未照合）",
    inputs: &[
        input("speed", "菌糸の広がる速さ", "m/年", 0.20, 0.03, 0.6),
        input("mushrooms", "キノコの数", "1", 90.0, 0.0, 400.0),
        SEED,
    ],
    duration: Some(14.0 * 31_557_600.0),
    view: View::new(
        [0.4, 0.80, 2.75],
        [0.0, 0.02, 0.35],
        38.0,
        Light::Bare(32.0, 160.0),
    ),
    build: mycelium,
};

// ---------------------------------------------------------------- lichen

/// Numbers of two partners that help each other, over what each reaches alone: `1 / (1 − b)`.
///
/// Terms: PH-14-071
fn partners(help: f64) -> f64 {
    let (mut a, mut b) = (0.1f64, 0.1f64);
    for _ in 0..8000 {
        let (da, db) = (a * (1.0 - a + help * b), b * (1.0 - b + help * a));
        a += 0.02 * da;
        b += 0.02 * db;
    }
    0.5 * (a + b)
}

#[derive(Clone, Copy)]
struct Thallus {
    x: f64,
    z: f64,
    r: f64,
    /// 0 orange leaf-like, 1 grey leaf-like, 2 white crust, 3 yellow-green crust with black lines.
    kind: u32,
    id: u64,
}

/// Height (m), colour and cover of a lichen at a point.
fn thallus(t: &Thallus, x: f64, z: f64) -> Option<(f64, [f64; 3], f64)> {
    let (dx, dz) = (x - t.x, z - t.z);
    let (q, a) = (dx.hypot(dz), dz.atan2(dx));
    if q > 1.5 * t.r {
        return None;
    }
    let seed = 2000 + 17 * t.id;
    let lobe = [0.0024, 0.0042, 0.0030, 0.0040][t.kind as usize];
    let k = (t.r / lobe).max(2.0);
    // Lobes fork outwards: streaks in the direction of the radius.
    let ray = noise(
        seed,
        v(k * 0.55 * a.cos(), k * 0.55 * a.sin(), q / (3.5 * lobe)),
        2,
    );
    let form = noise(seed + 1, v(1.6 * a.cos(), 1.6 * a.sin(), 0.0), 3);
    let leafy = t.kind < 2;
    let edge = t.r * (1.0 + 0.20 * form)
        + if leafy {
            2.6 * lobe * ray
        } else {
            0.8 * lobe * ray
        };
    let w = (edge - q) / lobe;
    if w <= 0.0 {
        return None;
    }
    let s = q / t.r;
    let cells = |f: f64, n: u64| noise(seed + n, v(x, 0.0, z) * f, 2);
    let fine = noise(seed + 2, v(x, 0.0, z) * 900.0, 3);
    Some(match t.kind {
        0 | 1 => {
            let ridge = 1.0 - (2.2 * ray).abs().min(1.0);
            let h = 0.0011 * smooth(0.0, 0.5, w) * (0.55 + 0.75 * (1.0 - ridge))
                + 0.0006 * smooth(0.6, 0.1, s) * (1.0 + cells(420.0, 3));
            // Fruit bodies: small dishes in the middle.
            let cup = smooth(0.30, 0.42, cells(330.0, 4)) * smooth(0.75, 0.45, s);
            let gap = 0.75 * ridge * smooth(2.5, 0.6, w);
            let c = if t.kind == 0 {
                let c = mix(
                    [0.74, 0.36, 0.045],
                    [0.60, 0.50, 0.16],
                    smooth(0.9, 0.3, s) * 0.5 + 0.3 * fine,
                );
                mix(c, [0.62, 0.19, 0.012], cup)
            } else {
                let c = mix(
                    [0.44, 0.50, 0.42],
                    [0.25, 0.29, 0.23],
                    smooth(0.8, 0.2, s) * 0.7 + 0.35 * fine,
                );
                mix(c, [0.16, 0.075, 0.038], cup)
            };
            (
                h + 0.0004 * cup,
                mix(times(c, 1.0 + 0.2 * fine), [0.03, 0.025, 0.02], gap),
                smooth(0.0, 0.18, w),
            )
        }
        2 => {
            // Cracked crust with black fruit dots.
            let crack = smooth(0.09, 0.02, cells(620.0, 5).abs());
            let dot = smooth(0.42, 0.50, cells(560.0, 6)) * smooth(0.95, 0.7, s);
            let c = mix([0.62, 0.61, 0.56], [0.44, 0.44, 0.40], 0.5 + 0.5 * fine);
            let c = mix(c, [0.10, 0.10, 0.09], 0.7 * crack);
            (
                0.0005 * smooth(0.0, 0.6, w) * (1.0 - 0.6 * crack),
                mix(c, [0.018, 0.017, 0.016], dot),
                smooth(0.0, 0.25, w),
            )
        }
        _ => {
            let crack = smooth(0.13, 0.05, cells(500.0, 5).abs());
            let c = mix([0.50, 0.55, 0.10], [0.36, 0.43, 0.09], 0.5 + 0.5 * fine);
            let c = mix(c, [0.022, 0.022, 0.016], crack.max(smooth(0.55, 0.30, w)));
            (
                0.0004 * smooth(0.0, 0.5, w) * (1.0 - crack),
                c,
                smooth(0.0, 0.2, w),
            )
        }
    })
}

fn lichen_symbiosis(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x11C);
    let years = cx.time / 31_557_600.0;
    let help = cx.si("bio.plants_animals.mutualism")?.clamp(0.0, 0.9);
    // Neither partner covers bare rock alone: the speed goes with what they gain together.
    let gain = partners(help) - 1.0;
    let (a, b) = (0.150, 0.125);
    let speeds = [1.6e-3, 2.4e-3, 0.65e-3, 0.45e-3];
    let mut list: Vec<Thallus> = Vec::new();
    for i in 0..2500u32 {
        if list.len() >= cx.count("count") {
            break;
        }
        let u = |c| rng.uniform_f64(i, 0, c);
        let kind = [0, 1, 2, 3, 0, 2, 3, 1][(u(2) * 8.0) as usize % 8];
        // The spores land at any time.
        let age = (years - 26.0 * u(3) * u(3)).max(0.0);
        let r = speeds[kind as usize] * gain * age * (0.7 + 0.6 * u(4));
        let (x, z) = (1.05 * a * (2.0 * u(0) - 1.0), 1.05 * b * (2.0 * u(1) - 1.0));
        // They meet but do not cover each other much.
        let full = |k: u32| speeds[k as usize] * 26.0;
        if list
            .iter()
            .all(|t| (t.x - x).hypot(t.z - z) > 0.52 * (full(kind) + full(t.kind)))
        {
            list.push(Thallus {
                x,
                z,
                r,
                kind,
                id: u64::from(i),
            });
        }
    }
    let rock = |x: f64, z: f64| {
        let p = v(x, 0.0, z);
        let dome = 0.055 * (1.0 - (x / 0.24).powi(2) - (z / 0.21).powi(2));
        let split = noise(seed + 3, v(x * 6.0 + z * 9.0, 0.0, z * 1.5), 2);
        dome + 0.016 * noise(seed + 1, p * 9.0, 5) - 0.010 * bell(split, 0.05, 0.035)
            + 0.0011 * noise(seed + 2, p * 230.0, 4)
    };
    let top = |x: f64, z: f64| {
        let mut out: Option<(f64, [f64; 3], f64)> = None;
        for t in &list {
            if let Some(n) = thallus(t, x, z) {
                if out.is_none_or(|o| n.0 > o.0) {
                    out = Some(n);
                }
            }
        }
        out
    };
    let place = |u: f64, w: f64| (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
    let face = sheet(
        [900, 750],
        |u, w| {
            let (x, z) = place(u, w);
            v(x, rock(x, z) + top(x, z).map_or(0.0, |t| t.0 * t.2), z)
        },
        [2400, 2000],
        |u, w| {
            let (x, z) = place(u, w);
            let p = v(x, 0.0, z);
            // Granite: feldspar, quartz and mica.
            let g = noise(seed + 4, p * 420.0, 3);
            let mica = 0.75 * smooth(0.42, 0.52, noise(seed + 5, p * 1100.0, 2));
            let wash = noise(seed + 6, p * 22.0, 4);
            let stone = mix(
                [0.24, 0.225, 0.205],
                [0.42, 0.385, 0.345],
                0.5 + 0.7 * g + 0.4 * noise(seed + 8, p * 1300.0, 2),
            );
            let stone = mix(times(stone, 1.0 + 0.35 * wash), [0.045, 0.042, 0.040], mica);
            match top(x, z) {
                Some((_, c, cover)) => mix(stone, c, cover),
                None => stone,
            }
        },
        ground(
            0.12,
            0.02,
            1.35,
            grain(0.7, (0.4, 0.9), vec![fractal([0.01; 3], 3, 0.1, 1641)]),
            vec![
                fractal([0.0016; 3], 3, 1.3e-4, 1642),
                term(Pattern::Grains, 0.0009, 6e-5, 1643),
            ],
            1640,
        )
        .made()?,
    )?;
    let mut parts = vec![face];
    // Moss cushions in the crack at the edge.
    let mut moss = Vec::new();
    let mesh = shared(tuft(seed + 90), true)?;
    for i in 0..5200u32 {
        let u = |c| rng.uniform_f64(i, 4, c);
        let (x, z) = (a * (2.0 * u(0) - 1.0), b * (2.0 * u(1) - 1.0));
        let split = noise(seed + 3, v(x * 6.0 + z * 9.0, 0.0, z * 1.5), 2);
        let wet =
            bell(split, 0.05, 0.055) * smooth(-0.25, 0.15, noise(seed + 7, v(x, 0.0, z) * 14.0, 2));
        if u(2) < wet && top(x, z).is_none() {
            moss.push(HerdCopy {
                mesh: 0,
                rotation: upright(v(0.5 * (u(3) - 0.5), 1.0, 0.5 * (u(4) - 0.5)), 6.0 * u(5)),
                scale: 0.0035 + 0.003 * u(6),
                position: v(x, rock(x, z), z),
            });
        }
    }
    if !moss.is_empty() {
        parts.push(herd(
            vec![mesh],
            moss,
            stuff::leaf(
                &[[0.05, 0.10, 0.012], [0.12, 0.20, 0.025], [0.22, 0.28, 0.05]],
                1645,
            )?,
        ));
    }
    Ok(parts.into())
}

pub(super) const LICHEN_SYMBIOSIS: Phenomenon = Phenomenon {
    id: "lichen_symbiosis",
    label: "岩の上の地衣（菌と藻の共生）",
    group: Group::Life,
    terms: &["PH-14-071"],
    about: "菌が藻を包み、藻が作る糖で暮らす地衣が、花崗岩の上を年に 0.5〜2 mm ずつ広がる。広がる速さは、互いに助け合う二つの集まりの式で、単独より増えた分に比例させる。助け合いの強さを 0 にすると裸の岩になる。速さは代表値（未照合）。種類ごとの色、裂片と子器の模様、胞子の着いた場所と年は決めた形と乱数",
    inputs: &[input("count", "着いた数", "1", 42.0, 0.0, 80.0), SEED],
    duration: Some(50.0 * 31_557_600.0),
    view: View::new(
        [0.02, 0.30, 0.215],
        [0.0, 0.035, 0.008],
        34.0,
        Light::Bare(40.0, 205.0),
    ),
    build: lichen_symbiosis,
};

// ---------------------------------------------------------------- coral

/// Reflectance at `nm` of coral with `cells` million algae on each cm² over its white skeleton: light crosses
/// the tissue twice, and even light goes twice as far in a layer as it is thick. Bands of chlorophyll a and c and of peridinin with 0.35 of peak absorbance (ln) for a
/// million cells (order of magnitude, unverified).
///
/// Terms: PH-14-071
fn coral_reflectance(cells: f64, nm: f64) -> f64 {
    let band = |m: f64, w: f64| bell(nm, m, w);
    let algae = band(438.0, 24.0)
        + 0.55 * band(465.0, 18.0)
        + 0.80 * band(500.0, 34.0)
        + 0.25 * band(545.0, 22.0)
        + 0.10 * band(630.0, 16.0)
        + 0.22 * band(600.0, 60.0)
        + 0.60 * band(675.0, 11.0);
    // Clean aragonite throws back about 0.8 of the light.
    0.8 * (-4.0 * 0.35 * cells * algae).exp()
}

fn coral(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC02A);
    let help = cx.si("bio.plants_animals.mutualism")?.clamp(0.0, 0.9);
    // Both partners gain as in the model of mutual help; a gain of one stands for 2 million algae on a cm².
    let cells = 2.0 * (partners(help) - 1.0);
    let tone = |share: f64| super::tissue::colour(|l| coral_reflectance(cells * share, l));
    let r0 = 0.075;
    // Lumpy dome.
    let dome = |d: V| {
        let r = r0 * (1.0 + 0.16 * noise(seed + 1, d * 2.0, 3));
        v(d.x * r * 1.15, d.y * r * 0.80, d.z * r)
    };
    let up = |d: V| {
        let e = crate::shapes::perpendicular(d);
        let f = d.cross(e);
        let h = 0.02;
        let at = |q: V| dome(q.normalized());
        let (a, b) = (at(d + e * h) - at(d - e * h), at(d + f * h) - at(d - f * h));
        let n = a.cross(b).normalized();
        if n.dot(d) < 0.0 { n * -1.0 } else { n }
    };
    let count = cx.count("polyps") as u32;
    let mut parts = Vec::new();
    let spots: Vec<V> = (0..count)
        .map(|i| {
            let u = |c| rng.uniform_f64(i, 0, c);
            let y = 1.0 - 1.08 * (f64::from(i) + 0.5) / f64::from(count) + 0.02 * (u(0) - 0.5);
            let y = y.min(1.0);
            let a = 2.399_963 * f64::from(i) + 0.10 * (u(1) - 0.5);
            let s = (1.0 - y * y).max(0.0).sqrt();
            v(s * a.cos(), y, s * a.sin())
        })
        .collect();
    // Skin between the polyps with a low wall about each.
    let gap = (2.0 * PI * 1.08 / f64::from(count.max(1))).sqrt();
    let around = |a: f64, w: f64| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let t = 1.75 * w.max(1e-4);
        v(t.sin() * c, t.cos(), -t.sin() * s)
    };
    let near = |d: V| {
        spots
            .iter()
            .map(|q| (*q - d).norm())
            .fold(f64::MAX, f64::min)
            / gap
    };
    let table: Vec<[f64; 3]> = (0..=40).map(|i| tone(f64::from(i) / 20.0)).collect();
    let shade = |x: f64| {
        let q = (x * 20.0).clamp(0.0, 39.99);
        mix(table[q as usize], table[q as usize + 1], q.fract())
    };
    parts.push(sheet(
        [420, 200],
        |a, w| {
            let d = around(a, w);
            let q = near(d);
            dome(d) + up(d) * (0.0011 * bell(q, 0.36, 0.10) - 0.0010 * bell(q, 0.0, 0.2))
        },
        [1400, 700],
        |a, w| {
            let d = around(a, w);
            shade(0.55 + 0.35 * noise(seed + 2, d * 30.0, 3) + 0.4 * bell(near(d), 0.0, 0.25))
        },
        ground(
            0.12,
            0.02,
            1.35,
            grain(0.35, (0.2, 0.7), vec![fractal([0.003; 3], 3, 0.1, 1711)]),
            vec![fractal([0.0008; 3], 3, 5e-5, 1712)],
            1710,
        )
        .made()?,
    )?);
    // Polyps: a short stem with a mouth disc and two rings of tentacles, algae inside but few in the tips.
    let arms = 20u32;
    let sort = 6u32;
    let mut stems = Vec::new();
    let mut tips = Vec::new();
    for m in 0..sort {
        let u = |i: u32, c: u32| rng.uniform_f64(i, 10 + m, c);
        let mut s = Surf::lathe(
            &[
                (0.0024, -0.002),
                (0.0021, 0.002),
                (0.0020, 0.005),
                (0.0024, 0.0072),
                (0.0026, 0.0078),
                (0.0020, 0.0082),
                (0.0010, 0.0080),
                (0.0006, 0.0085),
                (0.0003, 0.0080),
                (0.0, 0.0074),
            ],
            28,
        );
        let mut knobs = Surf::default();
        for i in 0..arms {
            let a = 2.0 * PI * (f64::from(i) + 0.35 * (u(i, 0) - 0.5)) / f64::from(arms);
            let out = v(a.cos(), 0.0, a.sin());
            let low = if i % 2 == 0 { 0.75 } else { 0.25 };
            let long = 0.0062 * (0.75 + 0.5 * u(i, 1));
            let n = 9;
            let mut p = out * 0.0023 + v(0.0, 0.0078, 0.0);
            let mut path = vec![p];
            for j in 0..n {
                let t = f64::from(j) / f64::from(n);
                let lift: f64 = 1.15 - low + (0.9 * u(i, 2) - 0.7) * t;
                let side = v(-out.z, 0.0, out.x) * (0.8 * (u(i, 3) - 0.5) * t);
                let d = (out * lift.cos() + v(0.0, lift.sin(), 0.0) + side).normalized();
                p = p + d * (long / f64::from(n));
                path.push(p);
            }
            s.add(Surf::tube(&path, 8, |j| {
                0.00060 * (1.0 - 0.45 * j as f64 / f64::from(n))
            }));
            knobs.add(super::tools::ball(p, v(0.00048, 0.00048, 0.00048), 7));
        }
        stems.push(shared(s, true)?);
        tips.push(shared(knobs, true)?);
    }
    let copies: Vec<HerdCopy> = spots
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let u = |c| rng.uniform_f64(i as u32, 1, c);
            let at = dome(*d);
            // The swell bends them back and forth, a little later farther on.
            let sway = 0.24 * (2.0 * PI * cx.time / 4.0 - 26.0 * at.x - 9.0 * at.z).sin();
            let lean = v(sway + 0.25 * (u(0) - 0.5), 0.0, 0.25 * (u(1) - 0.5));
            HerdCopy {
                mesh: (u(2) * f64::from(sort)) as _,
                rotation: upright((up(*d) + lean).normalized(), 2.0 * PI * u(3)),
                scale: (0.80 + 0.35 * u(4)) * (gap * r0 / 0.0085).clamp(0.6, 1.6),
                position: at,
            }
        })
        .collect();
    parts.push(herd(
        stems,
        copies.clone(),
        stuff::glaze(shade(0.85), 0.45, 1715)?,
    ));
    parts.push(herd(tips, copies, stuff::glaze(shade(0.12), 0.45, 1717)?));
    // Sand and rubble below, blue water behind.
    let floor = Surf::grid(300, 240, false, |a, b| {
        let p = v(1.6 * (a - 0.5), 0.0, 0.5 - 1.3 * b);
        p + v(0.0, -0.012 + 0.018 * noise(seed + 5, p * 7.0, 4), 0.0)
    });
    parts.push(floor.round(stuff::sand("sand_del2_dry", 1719)?)?);
    let mut rubble = Surf::default();
    for i in 0..420u32 {
        let u = |c| rng.uniform_f64(i, 2, c);
        let (x, z) = (0.8 * (u(0) - 0.5), 0.26 - 0.62 * u(1));
        let r = 0.003 + 0.016 * u(2).powi(4);
        let mut b = super::tools::ball(v(0.0, 0.0, 0.0), v(r, 0.6 * r, r * (0.5 + 0.8 * u(3))), 9);
        b.map(|p| {
            super::tools::spun(
                p * (1.0 + 0.5 * noise(seed + 70 + u64::from(i), p * (0.9 / r), 3)),
                2.0 * PI * u(4),
                v(
                    x,
                    0.018 * noise(seed + 5, v(x, 0.0, z) * 7.0, 4) - 0.012 + 0.3 * r,
                    z,
                ),
            )
        });
        rubble.add(b);
    }
    parts.push(rubble.round(stuff::stone("rock_limestone", 1721)?)?);
    parts.push(super::tools::glowing(
        [1, 1],
        |a, b| v(3.0 * (a - 0.5), -0.3 + 1.6 * b, -0.8),
        [600, 400],
        |a, b| {
            let f = 1.0 + 0.10 * noise(seed + 9, v(4.0 * a, 3.0 * b, 0.0), 3);
            [0.02 * f, (0.07 + 0.22 * b) * f, (0.22 + 0.42 * b) * f]
        },
        crate::rgb::sampled(|l| 1.6e6 * crate::rgb::d65(l)),
    )?);
    Ok(parts.into())
}

pub(super) const CORAL: Phenomenon = Phenomenon {
    id: "coral",
    label: "藻と暮らすサンゴ",
    group: Group::Life,
    terms: &["PH-14-071"],
    about: "サンゴの体の中には褐虫藻が住み、光合成の糖を渡し、代わりに住みかと養分を受け取る。互いに助け合う二つの集まりの式から藻の数を求め、葉緑素とペリジニンの吸収で白い骨格の色を茶に変える。助け合いの強さを 0 にすると藻がいなくなり骨格の白になる。藻の数の目安と吸収の強さは桁の代表値（未照合）。ポリプの形と並び、うねりで揺れる角度、後ろの水の明るさは決めた値と乱数。サンゴ自身の蛍光と、水による光の色の変化は入れない",
    inputs: &[input("polyps", "ポリプの数", "1", 520.0, 60.0, 700.0), SEED],
    duration: Some(8.0),
    view: View::new(
        [0.05, 0.098, 0.265],
        [0.0, 0.034, 0.0],
        32.0,
        Light::Bare(55.0, 130.0),
    ),
    build: coral,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colonies_are_millimetres_after_a_day() {
        // Colonies of gut bacteria are 1 to 3 mm wide after a night at 37 °C (textbook).
        let d = 2e3 * colony(24.0, 1.5, 22.0 / 60.0);
        assert!((1.0..3.0).contains(&d), "{d}");
        // 23 doublings make ten million cells; the radius does not jump there.
        let t = 1e7f64.log2() * 0.4;
        assert!((colony(t + 1e-9, 0.0, 0.4) / colony(t - 1e-9, 0.0, 0.4) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn partners_reach_twice_the_number() {
        assert!((partners(0.5) - 2.0).abs() < 1e-6);
        assert!((partners(0.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn algae_turn_the_skeleton_brown() {
        let c = |n: f64| super::super::tissue::colour(|l| coral_reflectance(n, l));
        assert!(c(0.0).iter().all(|x| (x - 0.8).abs() < 1e-9));
        let brown = c(2.0);
        assert!(brown[0] > brown[1] && brown[1] > brown[2]);
        // Four times 0.35 for each million, times the two bands that reach 675 nm.
        assert!(
            (coral_reflectance(1.0, 675.0) / 0.8
                - (-1.4f64 * (0.60 + 0.22 * bell(675.0, 600.0, 60.0))).exp())
            .abs()
                < 0.01
        );
    }
}
