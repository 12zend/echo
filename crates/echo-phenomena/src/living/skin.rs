//! Skin seen from near: veins that fill, a graze that heals, sweat, folds over the knuckles.
//!
//! The colour of the skin comes from the melanin and the blood in it (`echo_body::skin_optics`).
//!
//! Terms: PH-15-010, PH-15-033, PH-15-016, PH-15-042

use std::f64::consts::PI;

use echo_body::circulation::water_vapor_pressure_kpa;
use echo_body::skin_optics::optics::SkinState;
use echo_body::skin_optics::wound::{closed_area, wound_diameter};
use echo_body::skin_optics::wrinkles::wrinkle_wavelength;
use echo_core::rng::Rng;
use echo_core::units::{Area, Length, Pressure, Time};
use echo_light::integrator::Primitive;
use rayon::prelude::*;

use super::tissue::{UnderSkin, WHOLE, blood_colour};
use super::tools::{SEED, Skin, bell, liquid, mix, sheet, skin_ground, smooth, still, times};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::{Cx, Group, Parts, Phenomenon, input};

const MELANIN: crate::Input = input(
    "melanin",
    "肌の色（メラニン、淡い肌を 1）",
    "1",
    1.4,
    0.2,
    8.0,
);

/// Mottled resting skin: share of red and blue blood at a place (m).
fn flush(seed: u64, p: V) -> (f64, f64) {
    let a = noise(seed + 1, p * 45.0, 3);
    let b = noise(seed + 2, p * 260.0, 3);
    let k = (1.0 + 0.45 * a + 0.30 * b).max(0.2);
    (0.014 * k, 0.006 * k)
}

/// Piece of a forearm on the table, along x; `s` from 0 (elbow side) to 1 (wrist), `a` the angle from the top.
/// Returns the point and the outward direction.
fn forearm(s: f64, a: f64) -> (V, V) {
    // Half width and half height near the elbow and at the wrist (m).
    let t = smooth(0.0, 1.0, s);
    let (w, h) = (0.047 - 0.018 * t, 0.040 - 0.018 * t);
    let x = -0.17 + 0.34 * s;
    let (sn, cs) = a.sin_cos();
    // Two tendons near the wrist and the bulge of the muscles.
    let tendon = 0.0013 * smooth(0.62, 0.9, s) * (bell(a, 0.10, 0.10) + bell(a, -0.14, 0.09));
    let muscle = 0.0022 * (1.0 - t) * bell(a, 0.55, 0.4);
    let r = 1.0 + (tendon + muscle) / h;
    let n = v(0.0, cs / h, sn / w).normalized();
    (v(x, h + h * cs * r - 0.002, w * sn * r), n)
}

/// Skin of the forearm with a rise (m) and a colour given at (s, a).
fn arm(
    rise: impl Fn(f64, f64) -> f64,
    colour: impl Fn(f64, f64) -> [f64; 3] + Sync,
    oil: f64,
    seed: u32,
) -> Result<Primitive, String> {
    let at = |u: f64, w: f64| (u, (1.0 - 2.0 * w) * 2.2);
    sheet(
        [900, 640],
        |u, w| {
            let (s, a) = at(u, w);
            let (p, n) = forearm(s, -a);
            p + n * rise(s, -a)
        },
        [2400, 1700],
        |u, w| {
            let (s, a) = at(u, w);
            colour(s, -a)
        },
        skin_ground(oil, 1.0, seed).made()?,
    )
}

/// Short hairs of the arm where `free` allows them.
fn down(seed: u64, count: u32, free: impl Fn(f64, f64) -> bool) -> Result<Primitive, String> {
    let rng = Rng::new(seed, 0xD0);
    let mut s = Surf::default();
    for i in 0..count {
        let u = |c| rng.uniform_f64(i, 0, c);
        let (q, a) = (0.02 + 0.96 * u(0), 1.7 * (2.0 * u(1) - 1.0));
        // Fewer on the soft side and towards the wrist.
        if !free(q, a) || u(2) > 0.15 + 0.85 * smooth(0.3, 1.4, a.abs()) {
            continue;
        }
        let (p, n) = forearm(q, a);
        let along =
            (v(1.0, 0.0, 0.0) + v(0.0, -a.sin(), a.cos()) * (0.5 * (u(3) - 0.2))).normalized();
        let long = 0.004 + 0.006 * u(4);
        let path: Vec<V> = (0..=5)
            .map(|j| {
                let t = f64::from(j) / 5.0;
                p - n * 1e-4 + along * (long * t) + n * (long * 0.38 * t * (1.0 - 0.55 * t))
            })
            .collect();
        s.add(Surf::tube(&path, 4, |j| 1.9e-5 * (1.0 - 0.17 * j as f64)));
    }
    s.round(stuff::glaze([0.16, 0.085, 0.045], 0.35, 1705)?)
}

// ---------------------------------------------------------------- veins

/// Pressure in the veins (mmHg) `seconds` after a cuff of `cuff` mmHg shut them upstream: the arteries go on
/// filling a vessel that gives way, through the resistance before it.
///
/// Terms: PH-15-010
fn vein_pressure(cuff: f64, seconds: f64) -> f64 {
    // At rest 10 mmHg. Inflow 3 ml a minute per 100 ml, compliance 0.06 ml per 100 ml and mmHg (order of
    // magnitude of plethysmography, unverified).
    let (rest, inflow, give) = (10.0, 3.0 / 60.0, 0.06);
    // Arterioles let less through as the pressure behind them rises towards 90 mmHg.
    let tau = give * (90.0 - rest) / inflow;
    let p = 90.0 - (90.0 - rest) * (-seconds / tau).exp();
    p.min(cuff.max(rest))
}

/// Radius of a vein over that at rest, when its section grows in proportion to the pressure.
fn swollen(p: f64) -> f64 {
    (0.55 + 0.45 * p / 10.0).sqrt()
}

/// Courses of the veins as points (s, a) with the radius at rest (mm).
const VEINS: &[(&[[f64; 2]], f64)] = &[
    (
        &[
            [-0.05, 0.62],
            [0.12, 0.50],
            [0.26, 0.58],
            [0.40, 0.38],
            [0.55, 0.42],
            [0.70, 0.60],
            [0.86, 0.66],
            [1.05, 0.90],
        ],
        1.5,
    ),
    (
        &[
            [-0.05, -0.38],
            [0.14, -0.30],
            [0.27, -0.42],
            [0.42, -0.36],
            [0.58, -0.52],
            [0.76, -0.50],
            [1.05, -0.62],
        ],
        1.25,
    ),
    (
        &[[0.40, 0.38], [0.47, 0.16], [0.52, -0.06], [0.58, -0.52]],
        0.72,
    ),
    (
        &[
            [0.55, 0.42],
            [0.66, 0.20],
            [0.80, 0.24],
            [0.92, 0.08],
            [1.05, 0.12],
        ],
        0.62,
    ),
    (
        &[
            [0.12, 0.50],
            [0.20, 0.85],
            [0.36, 1.02],
            [0.55, 1.00],
            [0.80, 1.20],
        ],
        0.70,
    ),
    (
        &[
            [0.27, -0.42],
            [0.36, -0.78],
            [0.52, -0.95],
            [0.74, -0.90],
            [1.05, -1.10],
        ],
        0.72,
    ),
    (&[[0.66, 0.20], [0.72, -0.10], [0.76, -0.50]], 0.45),
];

/// Depths of the top of the veins (mm) in the table of colours, and the numbers of its entries.
const SHALLOW: f64 = 0.5;
const DEEP: f64 = 2.3;
const DEPTHS: usize = 4;
const ASIDE: usize = 13;

/// Rise (m) of the face at the distance `x` from a line at the depth `z` whose section grew by `more` (m²),
/// in soft tissue that keeps its volume (line of dilatation in an elastic half space with ν = 1/2).
fn uplift(more: f64, z: f64, x: f64) -> f64 {
    more / PI * z / (x * x + z * z)
}

fn veins(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let skin = Skin::new();
    let melanin = cx.get("melanin");
    let p = vein_pressure(cx.get("cuff"), cx.time);
    let full = swollen(p);
    // Smooth courses, sampled.
    let courses: Vec<(Vec<[f64; 2]>, f64)> = VEINS
        .iter()
        .map(|(points, r)| {
            let n = points.len();
            let q = |i: i64| points[i.clamp(0, n as i64 - 1) as usize];
            let mut out = Vec::new();
            for i in 0..n as i64 - 1 {
                for j in 0..14 {
                    let t = f64::from(j) / 14.0;
                    let c = |k: usize| {
                        let (a, b, c, d) = (q(i - 1)[k], q(i)[k], q(i + 1)[k], q(i + 2)[k]);
                        0.5 * (2.0 * b
                            + (c - a) * t
                            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                            + (3.0 * b - a - 3.0 * c + d) * t * t * t)
                    };
                    let (s, a) = (c(0), c(1));
                    let wind = 0.035 * noise(seed + 9, v(s * 14.0, *r * 9.0, 0.0), 2);
                    out.push([s, a + wind]);
                }
            }
            (out, r * 1e-3)
        })
        .collect();
    // Colour over each vein for its depth and the distance from it, from walks of photons.
    let under = UnderSkin::new(melanin, 0.01 * cx.get("saturation"), 2500);
    let resting = SkinState {
        melanin,
        ..SkinState::resting()
    };
    let far = 14.0;
    let tints: Vec<Vec<[f64; 3]>> = courses
        .par_iter()
        .map(|(_, r)| {
            (0..DEPTHS * ASIDE)
                .into_par_iter()
                .map(|i| {
                    let x = far * ((i % ASIDE) as f64 / (ASIDE - 1) as f64).powi(2);
                    let deep =
                        SHALLOW + (DEEP - SHALLOW) * (i / ASIDE) as f64 / (DEPTHS - 1) as f64;
                    under.tint(x, deep, r * full * 1e3, |nm| resting.reflectance(nm))
                })
                .collect()
        })
        .collect();
    let tint = |k: usize, d: f64, deep: f64| -> [f64; 3] {
        let x = (d * 1e3 / far).clamp(0.0, 0.9999).sqrt() * (ASIDE - 1) as f64;
        let y = ((deep - SHALLOW) / (DEEP - SHALLOW)).clamp(0.0, 0.9999) * (DEPTHS - 1) as f64;
        let at = |i: usize, j: usize| tints[k][j * ASIDE + i];
        let (i, j) = (x as usize, y as usize);
        let row = |j: usize| mix(at(i, j), at(i + 1, j), x.fract());
        mix(row(j), row(j + 1), y.fract())
    };
    let rest = swollen(10.0);
    // Factors of the colour and the rise of the face on a table over the arm.
    let (wide, tall) = (700usize, 480usize);
    let edge = 2.25;
    let table: Vec<[f64; 4]> = (0..wide * tall)
        .into_par_iter()
        .map(|i| {
            let s = (i % wide) as f64 / (wide - 1) as f64;
            let a = edge * (2.0 * (i / wide) as f64 / (tall - 1) as f64 - 1.0);
            // Depth of the top of the veins under the skin (mm).
            let deep = 1.3 + 0.9 * noise(seed + 5, v(s * 7.0, a * 1.5, 0.0), 2);
            let mut out = [1.0, 1.0, 1.0, 0.0];
            for (k, (path, r)) in courses.iter().enumerate() {
                let mut d = 1.0f64;
                for w in path.windows(2) {
                    let flat = |q: [f64; 2]| [(q[0] - s) * 0.34, (q[1] - a) * 0.036];
                    let (p, q) = (flat(w[0]), flat(w[1]));
                    let e = [q[0] - p[0], q[1] - p[1]];
                    let t = (-(p[0] * e[0] + p[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]))
                        .clamp(0.0, 1.0);
                    d = d.min((p[0] + e[0] * t).hypot(p[1] + e[1] * t));
                }
                let c = tint(k, d, deep);
                (0..3).for_each(|m| out[m] *= c[m]);
                let axis = deep.max(SHALLOW) * 1e-3 + r * rest;
                let more = PI * r * r * (full * full - rest * rest);
                // Where veins meet the higher one counts.
                out[3] = f64::max(out[3], uplift(more, axis, d));
            }
            out
        })
        .collect();
    let field = |s: f64, a: f64| -> [f64; 4] {
        let x = s.clamp(0.0, 0.99999) * (wide - 1) as f64;
        let y = ((a / edge + 1.0) * 0.5).clamp(0.0, 0.99999) * (tall - 1) as f64;
        let (i, j) = (x as usize, y as usize);
        std::array::from_fn(|k| {
            let at = |i: usize, j: usize| table[j * wide + i][k];
            let row = |j: usize| at(i, j) + (at(i + 1, j) - at(i, j)) * x.fract();
            row(j) + (row(j + 1) - row(j)) * y.fract()
        })
    };
    let body = arm(
        |s, a| field(s, a)[3] + 1.2e-4 * noise(seed + 3, forearm(s, a).0 * 90.0, 3),
        |s, a| {
            let at = forearm(s, a).0;
            let (red, blue) = flush(seed, at);
            let c = skin.at(melanin, red, blue);
            let f = field(s, a);
            let freckle = smooth(0.50, 0.62, noise(seed + 6, at * 520.0, 2)) * 0.22;
            std::array::from_fn(|k| c[k] * f[k] * (1.0 - freckle * [0.4, 0.7, 0.9][k]))
        },
        0.25,
        1700,
    )?;
    Ok(vec![body, down(seed, 5200, |_, _| true)?].into())
}

pub(super) const VEINS_ENTRY: Phenomenon = Phenomenon {
    id: "veins",
    label: "腕に浮き出る静脈",
    group: Group::Life,
    terms: &["PH-15-010"],
    about: "上腕に帯を巻いて静脈の出口を止めると、動脈からの流れは続くので、静脈の圧力が上がって太くなり皮膚を持ち上げる。圧力は流れ込む量と血管の伸びやすさから時間で解き、帯の圧力で止まる。静脈の上の色は、皮膚に入った光の道すじを乱数で 1 本ずつたどり、静脈の血（静脈血の酸素の割合）に吸われる分を波長ごとに求めたもの。赤い光は深く入って血に吸われ、青い光は届く前に戻る。ヘモグロビンと皮膚の吸収・散乱は公表された表と式（omlc.org）。皮膚は表皮と一様な真皮だけで、血の散乱は皮膚と同じとした。持ち上がりは太くなった断面の分だけ体積が保たれる式。静脈の走り方、太さ、深さ（0.5〜2.3 mm）は決めた値、血管の伸びやすさは代表値（未照合）",
    inputs: &[
        input("cuff", "帯の圧力", "mmHg", 50.0, 0.0, 80.0),
        input("saturation", "静脈の血の酸素飽和度", "%", 65.0, 0.0, 100.0),
        MELANIN,
        SEED,
    ],
    duration: Some(90.0),
    view: View::new(
        [0.03, 0.31, 0.10],
        [0.025, 0.045, 0.004],
        30.0,
        Light::Day(40.0, 215.0),
    ),
    build: veins,
};

// ---------------------------------------------------------------- graze

/// Middle of the graze on the arm.
const WOUND: [f64; 2] = [0.52, 0.06];

/// Area (m²) that new skin has not yet covered after `days`, 8 mm² a day (so that a graze of 13 mm
/// closes in about two and a half weeks; unverified).
///
/// Terms: PH-15-033
fn open_area(first: f64, days: f64, scale: f64) -> f64 {
    let rate = 8.0e-6 / 86_400.0 * scale;
    // The edge starts to move after a day.
    closed_area(
        Area::new(first),
        rate,
        Time::new((days - 1.0).max(0.0) * 86_400.0),
    )
    .value()
}

fn scab(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let skin = Skin::new();
    let melanin = cx.get("melanin");
    let days = cx.time / 86_400.0;
    let first = PI * (0.5e-3 * cx.get("size")).powi(2);
    let scale = cx.si("body.wound.healing.rate.scale")?;
    let left = open_area(first, days, scale);
    let r0 = 0.5 * wound_diameter(Area::new(first)).value();
    let r = 0.5 * wound_diameter(Area::new(left)).value();
    // The crust falls off when less than a tenth of the area is open.
    let share = left / first;
    let crust = smooth(0.05, 0.6, days) * smooth(0.055, 0.075, share);
    let dry = smooth(0.2, 3.0, days);
    // Fresh blood from its own absorption, thinned by wound fluid here and there.
    let (dense, thin) = (blood_colour(WHOLE, 0.95), blood_colour(0.3 * WHOLE, 0.95));
    let place = |s: f64, a: f64| {
        let at = forearm(s, a).0;
        let (dx, dz) = ((s - WOUND[0]) * 0.34, (a - WOUND[1]) * 0.036);
        // Scraped along the arm: longer than wide, with a ragged edge.
        let d = (dx * 0.80).hypot(dz * 1.25);
        let b = dz.atan2(dx);
        let rag = 1.0
            + 0.20 * noise(seed + 11, v(1.7 * b.cos(), 1.7 * b.sin(), 0.0), 3)
            + 0.05 * noise(seed + 12, at * 900.0, 2);
        (at, d / rag)
    };
    let body = arm(
        |s, a| {
            let (at, d) = place(s, a);
            let mut h = 1.0e-4 * noise(seed + 3, at * 160.0, 3);
            // Swollen rim in the first days, a thick crust with cracks and a lifted edge.
            h += 3.0e-4 * smooth(6.0, 1.0, days) * bell(d, 1.05 * r0, 0.35 * r0);
            let w = (r - d) / 1e-3;
            if w > 0.0 {
                let rough = noise(seed + 13, at * 700.0, 4);
                let crack = smooth(0.10, 0.02, noise(seed + 14, at * 420.0, 2).abs());
                h += crust
                    * smooth(0.0, 0.35, w)
                    * (5.0e-4 + 2.6e-4 * rough + 2.5e-4 * dry * bell(w, 0.4, 0.5)
                        - 2.6e-4 * crack * dry);
                h -= 2.0e-4 * (1.0 - crust) * smooth(0.0, 0.5, w);
            }
            h
        },
        |s, a| {
            let (at, d) = place(s, a);
            let (red, blue) = flush(seed, at);
            // Vessels are wide around it, and stay so for weeks in the new skin.
            let sore = 0.085 * (-days / 9.0).exp() * smooth(2.2 * r0, 1.0 * r0, d);
            let new = smooth(1.05 * r0, 0.95 * r0, d) * smooth(0.0, 2.0, days);
            let speckle = 1.0 + 0.35 * noise(seed + 15, at * 800.0, 3);
            let mut c = skin.at(
                melanin * (1.0 - 0.55 * new),
                red + sore * speckle + 0.055 * new * (-(days - 4.0).max(0.0) / 22.0).exp(),
                blue + 0.004 * new,
            );
            let w = (r - d) / 1e-3;
            if w > 0.0 {
                let n = noise(seed + 16, at * 520.0, 4);
                let wet = mix(thin, dense, 0.5 + n);
                // Dried blood: the haemoglobin has turned into the brown met form.
                let old = mix([0.115, 0.030, 0.014], [0.045, 0.012, 0.007], 0.5 + 0.8 * n);
                let yellow = mix(old, [0.36, 0.20, 0.075], 0.6 * bell(w, 0.25, 0.3) * dry);
                let inner = mix(wet, yellow, crust * smooth(0.0, 1.0, days));
                c = mix(
                    c,
                    inner,
                    smooth(0.0, 0.18, w) * crust.max(smooth(1.0, 0.0, days)),
                );
            }
            c
        },
        0.15,
        1710,
    )?;
    let far = 1.25 * r0;
    Ok(vec![
        body,
        down(seed, 5200, |s, a| place(s, a).1 > far || days > 14.0)?,
    ]
    .into())
}

pub(super) const SCAB: Phenomenon = Phenomenon {
    id: "scab",
    label: "すり傷のかさぶた",
    group: Group::Life,
    terms: &["PH-15-033"],
    about: "腕の浅いすり傷が 3 週間で治る様子。開いた面積は一定の速さで減り（細胞の広がる速さは代表値、未照合）、その上のかさぶたも縁から小さくなって、残りが一割を切ると取れる。周りの赤みと新しい皮膚の桃色は、広がった血管の血の量から計算した肌の色。ぬれた血の色はヘモグロビンの吸収から求める。血の増え方の大きさ、かさぶたの厚さ、ひび、縁の形、乾いた血の色は決めた値と乱数",
    inputs: &[
        input("size", "傷の直径", "mm", 13.0, 3.0, 30.0),
        MELANIN,
        SEED,
    ],
    duration: Some(21.0 * 86_400.0),
    view: View::new(
        [0.02, 0.165, 0.085],
        [0.009, 0.058, 0.003],
        29.0,
        Light::Day(40.0, 215.0),
    ),
    build: scab,
};

// ---------------------------------------------------------------- sweat

/// Sweat (kg/(m² s)) that stays on the skin while the body has to lose `load` W/m² at the temperature `air`
/// (°C) and the humidity `rh`, and the share of the load that drying takes away. Skin at 35 °C, dry exchange
/// 8 W/(m² K), evaporation 16.5 K/kPa times 3 W/(m² K) in still air (Lewis relation).
///
/// Terms: PH-15-015, PH-15-016
fn sweat(load: f64, air: f64, rh: f64) -> Result<(f64, f64), String> {
    let e = |e: echo_body::circulation::ModelError| super::tools::text(e);
    let need = (load - 8.0 * (35.0 - air)).max(0.0);
    let gap = water_vapor_pressure_kpa(35.0).map_err(e)?
        - rh * water_vapor_pressure_kpa(air).map_err(e)?;
    let most = (16.5 * 3.0 * gap).max(0.0);
    let gone = need.min(most);
    // The glands give what is needed over the efficiency, which falls as the skin gets wet (Candas et al. 1979
    // as quoted in ISO 7933: 1 − w²/2; unverified).
    let wet = if most > 0.0 {
        (need / most).min(1.0)
    } else {
        1.0
    };
    let made = need / (1.0 - 0.5 * wet * wet);
    Ok((
        (made - gone) / 2.42e6,
        if need > 0.0 { gone / need } else { 1.0 },
    ))
}

fn sweating_skin(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5E);
    let skin = Skin::new();
    let melanin = cx.get("melanin");
    let (stay, _) = sweat(cx.get("load"), cx.get("air"), 0.01 * cx.get("humidity"))?;
    // 130 glands on a square centimetre.
    let glands = 1.3e6;
    let each = stay / glands / 1000.0 * cx.time;
    // Piece of a brow: a wide curved face, 5 cm across, seen from its side.
    let (a, b) = (0.034, 0.026);
    let base = |x: f64, z: f64| {
        let folds = -4.5e-4
            * (bell(
                z + 0.0015 * noise(seed + 4, v(x * 60.0, 0.0, 0.0), 2),
                -0.010,
                0.0011,
            ) + 0.8
                * bell(
                    z + 0.0015 * noise(seed + 5, v(x * 60.0, 0.0, 0.0), 2),
                    0.006,
                    0.0010,
                ));
        0.02 - x * x / 0.17 - z * z / 0.26
            + folds
            + 7.0e-5 * noise(seed + 3, v(x, 0.0, z) * 420.0, 4)
    };
    // Drops [x, z, volume]; each eats those it touches. The angle of contact is about 70° on oily skin.
    let angle = 70f64.to_radians();
    let shape = PI / 3.0 * (2.0 + angle.cos()) * (1.0 - angle.cos()).powi(2) / angle.sin().powi(3);
    let foot = |v: f64| (v / shape).cbrt();
    let count = (glands * 4.0 * a * b) as u32;
    let mut drops: Vec<[f64; 3]> = (0..count)
        .map(|i| {
            let u = |c| rng.uniform_f64(i, 0, c);
            [
                a * (2.0 * u(0) - 1.0),
                b * (2.0 * u(1) - 1.0),
                // Glands differ widely.
                each * (0.05 + 0.158 * (-(1.0 - u(2)).max(1e-9).ln()).powi(3)),
            ]
        })
        .collect();
    for _ in 0..12 {
        drops.sort_by(|p, q| q[2].total_cmp(&p[2]));
        let mut kept: Vec<[f64; 3]> = Vec::with_capacity(drops.len());
        let mut changed = false;
        for d in &drops {
            let hit = kept
                .iter_mut()
                .find(|k| (k[0] - d[0]).hypot(k[1] - d[1]) < 0.97 * (foot(k[2]) + foot(d[2])));
            if let Some(k) = hit {
                let all = k[2] + d[2];
                (0..2).for_each(|i| k[i] = (k[i] * k[2] + d[i] * d[2]) / all);
                k[2] = all;
                changed = true;
            } else {
                kept.push(*d);
            }
        }
        drops = kept;
        if !changed {
            break;
        }
    }
    let normal = |x: f64, z: f64| v(2.0 * x / 0.17, 1.0, 2.0 * z / 0.26).normalized();
    let mut water = Surf::default();
    for (i, d) in drops.iter().enumerate() {
        let r = foot(d[2]);
        if r < 1.3e-4 {
            continue;
        }
        let n = normal(d[0], d[1]);
        let e = crate::shapes::perpendicular(n);
        let f = n.cross(e);
        let ball = r / angle.sin();
        // A closed cap that dips into the skin; its rim is not quite round.
        let k = (7.0 + 15.0 * (r / 1e-3).min(1.0)) as usize;
        let c = v(d[0], base(d[0], d[1]), d[1]);
        let id = seed + 100 + i as u64;
        water.add(Surf::grid(2 * k, k, true, |u, w| {
            let t = angle * 1.18 * w.min(0.94) / 0.94;
            let t = if w > 0.94 { angle * 1.18 } else { t };
            let q = ball * t.sin() * if w > 0.97 { 0.02 } else { 1.0 };
            let (s, o) = (2.0 * PI * u).sin_cos();
            let bulge = 1.0 + 0.10 * noise(id, v(1.3 * o, 1.3 * s, 0.0), 2);
            c + (e * o + f * s) * (q * bulge) + n * (ball * (t.cos() - angle.cos()))
        }));
    }
    let wetness = smooth(0.0, 2.0e-11, each);
    let body = sheet(
        [760, 600],
        |u, w| {
            let (x, z) = (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
            v(x, base(x, z), z)
        },
        [2200, 1700],
        |u, w| {
            let p = v(a * (2.0 * u - 1.0), 0.0, b * (1.0 - 2.0 * w));
            let (red, blue) = flush(seed, p);
            // Warm skin gets more blood.
            let c = skin.at(melanin, 1.9 * red, blue);
            let pore = smooth(0.55, 0.75, noise(seed + 7, p * 3200.0, 1));
            times(c, 1.0 - 0.16 * pore)
        },
        skin_ground(0.35 + 0.55 * wetness, 1.3, 1720).made()?,
    )?;
    let mut hairs = Surf::default();
    for i in 0..260u32 {
        let u = |c| rng.uniform_f64(i, 7, c);
        let (x, z) = (a * (2.0 * u(0) - 1.0), b * (2.0 * u(1) - 1.0));
        let n = normal(x, z);
        let along = v(0.4 + 0.5 * u(2), 0.0, -0.9 + 0.5 * u(3)).normalized();
        let long = 0.0012 + 0.0022 * u(4);
        let path: Vec<V> = (0..=5)
            .map(|j| {
                let t = f64::from(j) / 5.0;
                v(x, base(x, z) - 5e-5, z)
                    + along * (long * t)
                    + n * (long * 0.5 * t * (1.0 - 0.5 * t))
            })
            .collect();
        hairs.add(Surf::tube(&path, 4, |j| 1.0e-5 * (1.0 - 0.15 * j as f64)));
    }
    let mut parts = vec![
        body,
        hairs.round(stuff::glaze([0.30, 0.19, 0.11], 0.35, 1725)?)?,
    ];
    if !water.t.is_empty() {
        parts.push(water.round(liquid(still("water")?, None))?);
    }
    Ok(parts.into())
}

pub(super) const SWEATING_SKIN: Phenomenon = Phenomenon {
    id: "sweating_skin",
    label: "額の汗の粒",
    group: Group::Life,
    terms: &["PH-15-016", "PH-15-015"],
    about: "体が捨てるべき熱から、空気へ逃げる熱を引いた残りを汗の蒸発でまかなう。蒸し暑いと蒸発に限りがあり、余った汗が 1 cm² に 130 ある汗腺の口で粒になり、触れ合うと一つにまとまる。粒の大きさは残った水の量と接触角 70° から決まる。蒸発の効率と熱の伝わり方は代表値（未照合）。汗腺の場所、出方の差、額のしわは乱数と決めた形で、粒の流れ落ちは入れない",
    inputs: &[
        input("load", "捨てる熱", "W/m²", 190.0, 0.0, 400.0),
        input("air", "気温", "°C", 32.0, 10.0, 34.9),
        input("humidity", "湿度", "%", 75.0, 0.0, 100.0),
        MELANIN,
        SEED,
    ],
    duration: Some(900.0),
    view: View::new(
        [0.004, 0.062, 0.050],
        [0.0, 0.0185, 0.002],
        22.0,
        Light::Overcast,
    ),
    build: sweating_skin,
};

// ---------------------------------------------------------------- folds

/// Lengths of the three bones of a finger (m) over its size, and the half width at the joints.
const BONES: [f64; 3] = [0.044, 0.026, 0.022];

/// Course of a finger from its root: place and heading (angle below the horizontal) at the length `s`; the
/// joints are round bends.
fn course(size: f64, s: f64, bend: [f64; 3]) -> ([f64; 2], f64) {
    let joints = [0.0, BONES[0] * size, (BONES[0] + BONES[1]) * size];
    let heading = |s: f64| {
        (0..3)
            .map(|k| bend[k] * smooth(joints[k] - 0.0065, joints[k] + 0.0065, s))
            .sum::<f64>()
    };
    let start = -0.05;
    let n = 60;
    let ds = (s - start) / f64::from(n);
    let (mut x, mut y) = (start, 0.0);
    for i in 0..n {
        let a = heading(start + (f64::from(i) + 0.5) * ds);
        x += a.cos() * ds;
        y -= a.sin() * ds;
    }
    ([x, y], heading(s))
}

/// Bend (rad) of a finger at rest, where the skin of its back is neither stretched nor pressed (35°; order of
/// magnitude, unverified).
const EASE: f64 = 0.61;
/// Stiffness of the outer and the inner skin, Pa (epidermis with its horny layer and dermis; order of
/// magnitude, unverified).
const STIFF: (f64, f64) = (5.0e6, 1.0e5);

/// Strain of the skin over a knuckle: it lies about 7 mm from the axis of the joint and spans 25 mm.
///
/// Terms: PH-15-042
fn stretch(bend: f64) -> f64 {
    0.007 * (bend - EASE) / 0.025
}

/// Part of a pressing strain that goes into folds: a stiff film on a soft ground stays flat up to
/// (3 Es / Ef)^(2/3) / 4 (Bowden et al. 1998; form recalled, unverified).
fn slack(bend: f64) -> f64 {
    let first = 0.25 * (3.0 * STIFF.1 / STIFF.0).powf(2.0 / 3.0);
    (stretch(bend) + first).min(0.0)
}

/// Depth (m) of folds with the spacing `gap` that take up the strain: a wave of the amplitude A is longer than
/// its chord by (π A / gap)².
fn fold_depth(strain: f64, gap: f64) -> f64 {
    2.0 * gap / PI * (-strain).max(0.0).sqrt()
}

fn wrinkles(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let skin = Skin::new();
    let melanin = cx.get("melanin");
    // The finger goes from straight to bent and back.
    let turn = 0.5 + 0.5 * (2.0 * PI * cx.time / 4.0).cos();
    let bend = (cx.get("bend") * turn).to_radians();
    let gap = wrinkle_wavelength(
        Length::new(1.0e-3 * cx.get("thick")),
        Pressure::new(STIFF.0),
        Pressure::new(STIFF.1),
    )?
    .value();
    let strain = slack(bend);
    let mut parts = Vec::new();
    // Index, middle, ring and little finger [z, size, half width, start].
    let hand = [
        (-0.0335, 0.95, 0.0088, 0.002),
        (-0.0110, 1.06, 0.0091, 0.007),
        (0.0110, 0.99, 0.0087, 0.004),
        (0.0315, 0.78, 0.0077, -0.008),
    ];
    let lift = 0.0165 + 0.030 * bend.sin().max(0.0);
    for (i, &(z0, size, half, x0)) in hand.iter().enumerate() {
        let id = seed + 40 * i as u64;
        let bends = [0.10 + 0.35 * bend, 0.06 + bend, 0.05 + 0.55 * bend];
        let all = BONES.iter().sum::<f64>() * size;
        let joints = [BONES[0] * size, (BONES[0] + BONES[1]) * size];
        // Half width along the finger.
        let wide = move |s: f64| {
            let tip = ((s - (all - 0.0075)) / 0.0080).clamp(0.0, 1.0);
            let round = (1.0 - tip * tip).max(0.0).sqrt();
            half * (1.06 - 0.16 * smooth(0.0, all, s)
                + 0.07 * bell(s, joints[0], 0.006)
                + 0.05 * bell(s, joints[1], 0.005))
                * round.max(0.02)
        };
        let spread = 0.055 * (i as f64 - 1.5);
        let put = move |p: V| {
            let (s, c) = spread.sin_cos();
            v(x0 + p.x * c - p.z * s, lift + p.y, z0 + p.z * c + p.x * s)
        };
        // Skin at the length s and the angle a from the back of the finger.
        let depth = fold_depth(strain, gap);
        let fold = move |s: f64, a: f64| {
            let mut f = 0.0;
            for (k, &j) in joints.iter().enumerate() {
                let reach = [0.0070, 0.0035][k];
                let x = s - j;
                // The folds bow around the knuckle and end at the sides.
                let bow = x - x.signum() * 0.0016 * a * a * smooth(0.0, 0.003, x.abs());
                let warp = 0.00055 * noise(id + 3, v(s * 260.0, a * 1.6, 0.0), 3);
                let q = (bow + warp) / gap;
                let near = (q - q.round()).abs();
                let ditch = (1.0 - near / 0.24).max(0.0).powf(0.8);
                let own = 0.65 + 0.7 * noise(id + 4, v(q.round() * 2.3, a * 0.9, 0.0), 2);
                f +=
                    ditch * own.max(0.0) * bell(x, 0.0, reach) * bell(a, 0.0, 0.95) * [1.0, 0.6][k];
            }
            f
        };
        // The palm side folds when the finger bends.
        let crease = move |s: f64, a: f64| {
            joints
                .iter()
                .map(|j| bell(s, *j, 0.0008) * smooth(1.6, 2.2, a.abs()))
                .sum::<f64>()
        };
        let nail_from = all - 0.0125;
        let point = move |s: f64, a: f64, out: f64| {
            let (c, h) = course(size, s, bends);
            let r = wide(s);
            let (sn, cs) = a.sin_cos();
            let (w, t) = (r * sn, 0.90 * r * cs);
            let n = v(h.sin(), h.cos(), 0.0);
            let side = v(0.0, 0.0, 1.0);
            let e = (n * (cs / 0.9) + side * sn).normalized();
            put(v(c[0], c[1], 0.0) + n * t + side * w + e * out)
        };
        let from = -0.045;
        let at = move |u: f64, w: f64| (from + (all + 0.0004 - from) * w, PI * (2.0 * u - 1.0));
        let colour = |u: f64, w: f64| {
            let (s, a) = at(u, w);
            let p = v(s, 0.01 * a, 0.03 * i as f64);
            let (mut red, blue) = flush(id, p);
            // Knuckles are redder and browner; stretched skin holds less blood on each area.
            let knob = bell(s, joints[0], 0.007) + 0.7 * bell(s, joints[1], 0.005);
            red *= 1.25 + 0.75 * knob + 0.6 * smooth(nail_from - 0.004, all, s);
            let thin = 1.0 + stretch(bend) * knob.min(1.0);
            skin.at(
                melanin * (1.0 + 0.40 * knob) / thin,
                red / thin,
                blue / thin,
            )
        };
        parts.push(sheet(
            [150, 620],
            |u, w| {
                let (s, a) = at(u, w);
                let fine = 5.0e-5 * noise(id + 6, v(s * 700.0, a * 5.0, 0.0), 3);
                // Bed of the nail.
                let bed = -2.5e-4
                    * smooth(nail_from - 0.0003, nail_from + 0.0004, s)
                    * smooth(0.95, 0.80, a.abs());
                point(
                    s,
                    a,
                    fine - 0.5 * depth * fold(s, a) - 5.0e-4 * crease(s, a) * bend.sin().max(0.2)
                        + bed,
                )
            },
            [700, 1500],
            colour,
            skin_ground(0.25, 1.5, 1730 + 10 * i as u32).made()?,
        )?);
        // Nail.
        let nail = |u: f64, w: f64| {
            let round = (1.0 - (2.0 * u - 1.0).powi(2) * 0.28 * (1.0 - w)).max(0.0);
            let s = nail_from + 0.0118 * (w * round + (1.0 - round) * 0.35);
            (s, 0.88 * (2.0 * u - 1.0))
        };
        parts.push(sheet(
            [40, 50],
            |u, w| {
                let (s, a) = nail(u, w);
                let edge = 1.0 - (2.0 * u - 1.0).powi(8);
                // Keeps the width of the finger towards its tip.
                let q = s.min(all - 0.0055);
                let over = s - q;
                let (c, h) = course(size, q, bends);
                let _ = c;
                point(q, a, 1.3e-4 * edge * smooth(0.0, 0.1, w)) + {
                    let (sn, cs) = spread.sin_cos();
                    let d = v(h.cos(), -h.sin(), 0.0);
                    v(d.x * cs, d.y, d.x * sn) * over
                }
            },
            [200, 260],
            |u, w| {
                let moon = smooth(0.24, 0.18, w + 0.5 * (u - 0.5).powi(2));
                let free = smooth(0.90, 0.92, w);
                let c = times(skin.at(0.5 * melanin, 0.045, 0.004), 1.02);
                let c = mix(c, [0.80, 0.64, 0.56], 0.6 * moon);
                times(
                    mix(c, [0.78, 0.72, 0.60], free),
                    1.0 + 0.03 * (90.0 * u).sin(),
                )
            },
            stuff::Kit {
                alpha: stuff::grain(
                    0.17,
                    (0.1, 0.4),
                    vec![stuff::fractal([0.002; 3], 2, 0.03, 1791)],
                ),
                ..skin_ground(1.0, 0.1, 1790 + i as u32)
            }
            .made()?,
        )?);
    }
    Ok(parts.into())
}

pub(super) const WRINKLES: Phenomenon = Phenomenon {
    id: "wrinkles",
    label: "指の関節のしわ",
    group: Group::Life,
    terms: &["PH-15-042"],
    about: "曲げた指を伸ばし、また曲げる。伸ばすと関節の甲側の皮膚が余って折り畳まれ、曲げると伸びてしわが消える。余る長さは、楽に曲げた角度（35°）からの差と関節から皮膚までの距離で決まり、硬い表層が座屈し始めるひずみを引く。しわの間隔は硬い表層が柔らかい真皮の上で座屈する波長、深さは余った長さをちょうど使う波の形から求める。表層の厚さとかたさ、楽な角度は桁の代表値（未照合）で、薄い膜の式は実際の関節には粗い。指の形、しわの曲がり方、赤みと色素の濃い場所は決めた形と乱数",
    inputs: &[
        input("bend", "いちばん曲げた角度", "°", 85.0, 0.0, 100.0),
        input("thick", "硬い表層の厚さ", "mm", 0.1, 0.03, 0.3),
        MELANIN,
        SEED,
    ],
    duration: Some(4.0),
    view: View::new(
        [0.075, 0.160, 0.055],
        [0.052, 0.014, -0.002],
        34.0,
        Light::Day(40.0, 215.0),
    ),
    build: wrinkles,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn veins_fill_within_minutes() {
        // Volume that ran in at first: 3 ml/min per 100 ml over 0.06 ml/mmHg gives 0.83 mmHg/s.
        let slope = (vein_pressure(60.0, 0.1) - vein_pressure(60.0, 0.0)) / 0.1;
        assert!((slope - 3.0 / 60.0 / 0.06).abs() < 0.01, "{slope}");
        assert!((vein_pressure(60.0, 1e4) - 60.0).abs() < 1e-9);
        assert!((swollen(10.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_graze_closes_in_two_weeks() {
        let first = 1.0e-4;
        assert!((open_area(first, 0.5, 1.0) / first - 1.0).abs() < 1e-12);
        assert!((open_area(first, 6.0, 1.0) - (first - 5.0 * 8.0e-6)).abs() < 1e-12);
        assert!(open_area(first, 14.0, 1.0) < 1e-12);
    }

    #[test]
    fn damp_air_leaves_the_sweat_on_the_skin() {
        let dry = sweat(190.0, 32.0, 0.2).unwrap();
        let damp = sweat(190.0, 32.0, 0.75).unwrap();
        assert!(damp.0 > 3.0 * dry.0, "{dry:?} {damp:?}");
        assert_eq!(sweat(20.0, 20.0, 0.5).unwrap().0, 0.0);
    }

    #[test]
    fn folds_use_up_the_spare_skin() {
        // Length of a sine wave of the depth found, against its chord.
        let (gap, strain) = (1.5e-3, -0.05);
        let a = 0.5 * fold_depth(strain, gap);
        let n = 20_000;
        let k = 2.0 * PI / gap;
        let long: f64 = (0..n)
            .map(|i| {
                let x = gap * (f64::from(i) + 0.5) / f64::from(n);
                (1.0 + (a * k * (k * x).cos()).powi(2)).sqrt() / f64::from(n)
            })
            .sum();
        assert!((long - 1.05).abs() < 0.004, "{long}");
        assert_eq!(slack(100f64.to_radians()), 0.0);
        assert!(slack(0.0) < -0.1);
    }
}
