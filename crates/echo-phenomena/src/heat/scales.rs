//! Things that show a temperature: a coil of two metals, the gap between rails, melting ice with a glass
//! thermometer in it, and a pair of thermometers of which one is wet.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Pressure, Temperature};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_thermo::boiling::evaporation::wet_bulb_temperature;
use echo_thermo::equilibrium::expansion::{QuasiHarmonicSolid, steel};
use echo_thermo::humid::air::MoistAir;
use echo_thermo::water::phase::{latent_heat_of_fusion, melting_temperature};

use super::kit::{
    BACKDROP, Desk, Layer, SEED, STEM, Stem, Vessel, Word, ZERO, along, canvas, clear, dice, herd,
    joined, medium, mix, moved, paint, pane, pictured, put, sliced, solid, still, text,
};
use crate::gallery::{Light, View};
use crate::places::upright;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

// ---------------------------------------------------------------- two metals

/// Curvature (1/m) that a strip of two equally thick and equally stiff metals gains when it is warmed by
/// `change` K: `3 Δα ΔT / (2 h)` (Timoshenko 1925, J. Opt. Soc. Am. 11, 233, for m = n = 1).
///
/// Terms: PH-06-006, PH-06-007
pub(super) fn bend(difference: f64, change: f64, thick: f64) -> f64 {
    1.5 * difference * change / thick
}

/// Seconds in which a thin strip closes all but 1/e of its distance to the temperature of the air: heat
/// `ρ c h` for each square metre, that both faces take up at `film` W/(m² K).
///
/// Terms: PH-06-008
pub(super) fn lag(heat: f64, thick: f64, film: f64) -> f64 {
    heat * thick / (2.0 * film)
}

/// Brass and Invar 36: expansion, 1/K; and heat of a cubic metre, J/(m³ K). Handbook values, unverified.
const BRASS: f64 = 19.0e-6;
const INVAR: f64 = 1.3e-6;
const HEAT: f64 = 3.4e6;

fn bimetal_dial(cx: &Cx) -> Result<Parts, String> {
    let thick = cx.get("thick") * 1e-3;
    let long = cx.get("long") * 1e-3;
    let tau = lag(HEAT, thick, 9.0);
    let (from, to) = (cx.get("from"), cx.get("to"));
    let now = to + (from - to) * (-cx.time / tau).exp();
    let turn = |t: f64| bend(BRASS - INVAR, t - 20.0, thick) * long;
    // The middle stands with the pointer up at 20 °C.
    let r = 0.046;
    let mid = v(0.0, 0.0615, 0.0);
    let face_z = 0.0;
    let mut parts: Vec<Primitive> = Vec::new();
    let marks: Vec<(f64, Word)> = (-3..=6)
        .map(|i| f64::from(i) * 10.0)
        .filter(|t| (turn(*t) * 180.0 / PI).abs() < 150.0)
        .map(|t| (turn(t), Word::new(&format!("{t:.0}"), 0.0052)))
        .collect();
    let unit = Word::new("°C", 0.0055);
    let per = turn(21.0);
    let limit = 152.0f64.to_radians();
    let disc = Surf::grid(120, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        mid + v(r * (1.0 - b) * c, r * (1.0 - b) * s, face_z)
    });
    parts.push(pictured(
        disc,
        [2000, 2000],
        |a, b| {
            let (x, y) = (2.0 * r * (a - 0.5), 2.0 * r * (b - 0.5));
            let q = x.hypot(y);
            let angle = x.atan2(y);
            let t = 20.0 + angle / per;
            let near = t.round();
            let inside = angle.abs() < limit;
            let off = (t - near).abs() * per * q;
            let long = if (near % 10.0).abs() < 0.1 {
                0.0055
            } else if (near % 5.0).abs() < 0.1 {
                0.0042
            } else {
                0.0028
            };
            let paper = [0.80, 0.78, 0.70];
            let ink = [0.03, 0.03, 0.035];
            if inside && q < 0.0405 && q > 0.0405 - long && off < 0.00022 {
                return ink;
            }
            if inside && (q - 0.0405).abs() < 0.00016 {
                return ink;
            }
            if marks.iter().any(|(a, w)| {
                let (s, c) = a.sin_cos();
                w.ink(x - 0.0300 * s, y - 0.0300 * c)
            }) || unit.ink(x, y + 0.036)
            {
                return ink;
            }
            paper
        },
        move |p| [0.5 + 0.5 * (p.x - mid.x) / r, 0.5 + 0.5 * (p.y - mid.y) / r],
        canvas(0.01, 1.45, 0.35, 0.0, 311)?,
    )?);
    // Coil: the outer end is held, the inner end turns the pointer. It has the length `long` at any time.
    let (inner, outer) = (0.0045, 0.0165);
    let turns = long / (0.5 * (inner + outer));
    let n = 900;
    let wide = 0.0040;
    let z = face_z + 0.0022;
    let ribbon = |side: f64, half: f64| {
        let line = move |t: f64| {
            // Angle that is left to the held end; the whole coil winds up evenly.
            let a = (turns - turn(now)) * t;
            let q = outer + (inner - outer) * t + side;
            let (s, c) = (0.75 * PI - a).sin_cos();
            v(q * c, q * s, 0.0)
        };
        let mut all = vec![];
        for (dir, off) in [(1.0, half), (-1.0, -half)] {
            all.push(Surf::grid(n, 1, false, |a, b| {
                let q = line(a);
                let out = q.normalized();
                let w = if dir > 0.0 { b } else { 1.0 - b };
                mid + q + out * off + v(0.0, 0.0, z + wide * w)
            }));
        }
        all.push(Surf::grid(n, 1, false, |a, b| {
            let q = line(a);
            mid + q + q.normalized() * (half * (1.0 - 2.0 * b)) + v(0.0, 0.0, z + wide)
        }));
        all
    };
    // The metal that grows more lies outside, so that the coil winds up when it warms.
    parts.push(two_sided(ribbon(0.25 * thick, 0.25 * thick), "brass")?);
    parts.push(two_sided(ribbon(-0.25 * thick, 0.25 * thick), "steel")?);
    // Held end, hub and pointer.
    let (s, c) = (0.75 * PI).sin_cos();
    let hold = mid + v((outer + 0.001) * c, (outer + 0.001) * s, 0.0);
    let iron = metal("Fe", 0.18)?;
    parts.push(solid(
        axial(
            &[
                (0.0, 0.0012),
                (0.0012, 0.0010),
                (0.0012, 0.0070),
                (0.0, 0.0072),
            ],
            hold,
        ),
        iron.clone(),
    )?);
    let angle = turn(now);
    let way = v(angle.sin(), angle.cos(), 0.0);
    let across = v(way.y, -way.x, 0.0);
    let zp = z + wide + 0.0010;
    let mut hand = Surf::default();
    let base = mid + v(0.0, 0.0, zp);
    let outline = [
        base - way * 0.011 + across * 0.0016,
        base - way * 0.011 - across * 0.0016,
        base - across * 0.0011,
        base + way * 0.037,
        base + across * 0.0011,
    ];
    let up = v(0.0, 0.0, 0.0004);
    for p in outline {
        hand.v.push(p + up);
    }
    for p in outline {
        hand.v.push(p);
    }
    for t in [[0, 1, 2], [0, 2, 4], [2, 3, 4]] {
        hand.push(t[0], t[2], t[1]);
        hand.push(t[0] + 5, t[1] + 5, t[2] + 5);
    }
    for i in 0..5u32 {
        let j = (i + 1) % 5;
        hand.push(i, j, j + 5);
        hand.push(i, j + 5, i + 5);
    }
    parts.push(hand.with(paint([0.55, 0.02, 0.015], 0.2)?)?);
    parts.push(solid(
        axial(
            &[
                (0.0032, 0.0012),
                (0.0032, zp + 0.0012),
                (0.0026, zp + 0.0018),
                (0.0, zp + 0.0019),
            ],
            mid,
        ),
        crate::surfaces::metal("Au", 0.25)?,
    )?);
    // Case: a ring of lacquered brass, a pane, a foot of wood.
    let ring = [
        (r + 0.0045, -0.012),
        (r + 0.0052, 0.004),
        (r + 0.0052, 0.0095),
        (r + 0.0046, 0.0118),
        (r + 0.0030, 0.0128),
        (r + 0.0012, 0.0122),
        (r + 0.0004, 0.0105),
        (r, 0.0030),
        (r, 0.0),
    ];
    parts.push(axial(&ring, mid).remove(0).round(metal("Au", 0.12)?)?);
    let back = [(0.0, -0.0125), (r + 0.0045, -0.012)];
    parts.push(axial(&back, mid).remove(0).round(metal("Au", 0.3)?)?);
    let cover = Surf::grid(120, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        mid + v(
            (r + 0.001) * (1.0 - b) * c,
            (r + 0.001) * (1.0 - b) * s,
            0.0112,
        )
    });
    parts.push(cover.with(pane())?);
    let mut foot = Surf::block(v(-0.040, 0.0, -0.022), v(0.040, 0.0125, 0.024), 0.002);
    foot.add(Surf::block(
        v(-0.016, 0.0125, -0.0118),
        v(0.016, 0.0165, 0.0035),
        0.0008,
    ));
    parts.push(foot.with(stuff::walnut(0.7, 312)?)?);
    Desk::new()?.around(cx, parts.into())
}

/// Profile `(r, z)` turned about the axis that goes through `at` towards the viewer.
fn axial(profile: &[(f64, f64)], at: V) -> Vec<Surf> {
    vec![along(Surf::lathe(profile, 96), at, v(0.0, 0.0, 1.0))]
}

fn two_sided(parts: Vec<Surf>, kind: &str) -> Result<Primitive, String> {
    // Brass is copper with a third of zinc; its colour is close to that of pale gold.
    let m = match kind {
        "brass" => metal("Au", 0.22)?,
        _ => metal("Fe", 0.16)?,
    };
    solid(parts, m)
}

pub(super) const BIMETAL_DIAL: Phenomenon = Phenomenon {
    id: "bimetal_dial",
    label: "バイメタルの温度計",
    group: Group::Fire,
    terms: &["PH-06-006", "PH-06-007", "PH-06-008"],
    about: "黄銅とインバーを貼り合わせた渦巻きが、暖まると巻き込み、冷えると戻って針を回す。回る角度は Timoshenko の式の曲がりと帯の長さの積。針の遅れは帯の熱容量と空気からの熱で決まる。膨張率と熱容量は便覧の代表値（unverified）、空気からの熱の伝わりやすさは 9 W/(m²K) と仮定。黄銅の色は金の実測値で代える。箱と文字盤は決まった形",
    inputs: &[
        input("from", "はじめの温度", "°C", 2.0, -30.0, 60.0),
        input("to", "まわりの気温", "°C", 27.0, -30.0, 60.0),
        input("thick", "帯の厚さ", "mm", 0.20, 0.1, 0.5),
        input("long", "帯の長さ", "mm", 380.0, 150.0, 600.0),
        BACKDROP,
    ],
    duration: Some(180.0),
    view: View::new([0.055, 0.105, 0.265], [0.0, 0.056, 0.0], 30.0, Light::Void),
    build: bimetal_dial,
};

// ---------------------------------------------------------------- rails

/// Gap (m) between rails `long` m long, laid at `laid` °C with the gap `open`, at `now` °C. They touch when
/// it is used up.
///
/// Terms: PH-06-006, PH-06-007
pub(super) fn gap(
    steel: &QuasiHarmonicSolid,
    long: f64,
    open: f64,
    laid: f64,
    now: f64,
) -> Result<f64, String> {
    let k = |c: f64| Temperature::new(c + ZERO);
    let strain = steel.linear_strain(k(laid), k(now)).map_err(text)?.value();
    Ok((open - long * strain).max(0.0))
}

/// Half of the profile of a rail (x, y in mm), from the middle of the foot to the middle of the head: near a
/// 60 kg/m rail.
const RAIL: [(f64, f64); 17] = [
    (0.0, 0.0),
    (74.0, 0.0),
    (75.0, 1.5),
    (75.0, 10.5),
    (73.0, 12.5),
    (40.0, 21.5),
    (20.0, 28.0),
    (11.0, 38.0),
    (8.5, 55.0),
    (8.5, 105.0),
    (11.0, 121.0),
    (20.0, 128.0),
    (35.0, 133.5),
    (36.0, 136.0),
    (35.5, 160.0),
    (26.0, 169.5),
    (0.0, 172.0),
];

fn rail_gap(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x4A11);
    let iron = steel();
    let hours = cx.time / 3600.0;
    // From sunrise to the early afternoon.
    let rise = (0.5 * PI * hours / 7.0).sin().clamp(0.0, 1.0);
    let now = cx.get("night") + (cx.get("noon") - cx.get("night")) * rise;
    let open = gap(
        &iron,
        cx.get("long"),
        cx.get("open") * 1e-3,
        cx.get("laid"),
        now,
    )?;
    let (gauge, bed) = (1.435, 0.0);
    let axis = 0.5 * (gauge + 0.072);
    let foot = bed + 0.012;
    let whole: Vec<(f64, f64)> = RAIL
        .iter()
        .map(|p| (p.0 * 1e-3, p.1 * 1e-3))
        .chain(RAIL.iter().rev().map(|p| (-p.0 * 1e-3, p.1 * 1e-3)))
        .collect();
    let (mut rust, mut shine) = (Surf::default(), Surf::default());
    for (side, z) in [(1.0, 0.0), (-1.0, -2.0 * axis)] {
        for way in [-1.0, 1.0] {
            // The rails of the other side of the track lie in step.
            let (near, far) = (way * 0.5 * open, way * 40.0);
            let steps: Vec<f64> = [0.0, 0.004, 0.5, 1.0].to_vec();
            for w in whole.windows(2) {
                let (a, b) = (w[0], w[1]);
                if a == b {
                    continue;
                }
                let top = a.1.min(b.1) > 0.159;
                for s in steps.windows(2) {
                    let x = |t: f64| {
                        if t <= 0.004 && t > 0.0 {
                            near + way * 0.0012
                        } else {
                            near + (far - near) * t
                        }
                    };
                    // Edges of the ends are worn round.
                    let drop = |t: f64| if t == 0.0 && top { 0.0008 } else { 0.0 };
                    let p = |t: f64, q: (f64, f64)| v(x(t), foot + q.1 - drop(t), z + q.0 * side);
                    let s4 = [p(s[0], a), p(s[1], a), p(s[1], b), p(s[0], b)];
                    let to = if top { &mut shine } else { &mut rust };
                    let k = to.v.len() as u32;
                    to.v.extend(s4);
                    let mid = v(s4[0].x, foot + 0.085, z);
                    let out = 0.5 * (a.1 + b.1) * 0.0
                        + (s4[1] - s4[0])
                            .cross(s4[2] - s4[0])
                            .dot(s4[0] + (s4[2] - s4[0]) * 0.5 - mid);
                    if out > 0.0 {
                        to.t.extend([[k, k + 1, k + 2], [k, k + 2, k + 3]]);
                    } else {
                        to.t.extend([[k, k + 2, k + 1], [k, k + 3, k + 2]]);
                    }
                }
            }
            // End face.
            let k = rust.v.len() as u32;
            for p in &RAIL {
                rust.v.push(v(near, foot + p.1 * 1e-3, z - p.0 * 1e-3));
                rust.v.push(v(near, foot + p.1 * 1e-3, z + p.0 * 1e-3));
            }
            for i in 0..RAIL.len() as u32 - 1 {
                let q = [k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2];
                let f = if way > 0.0 {
                    [0, 1, 2, 3]
                } else {
                    [0, 3, 2, 1]
                };
                rust.push(q[f[0]], q[f[1]], q[f[2]]);
                rust.push(q[f[0]], q[f[2]], q[f[3]]);
            }
        }
    }
    // Fishplates with four bolts, on both sides of both rails.
    let (mut plate, mut bolts) = (Surf::default(), Surf::default());
    for z in [0.0, -2.0 * axis] {
        for side in [-1.0, 1.0] {
            let half = 0.30;
            let line = [
                (0.0105, 0.036),
                (0.0245, 0.031),
                (0.0285, 0.040),
                (0.0265, 0.070),
                (0.0285, 0.100),
                (0.0260, 0.119),
                (0.0125, 0.117),
            ];
            let n = line.len() - 1;
            for (a, b) in [(-half, half)] {
                let mut s = Surf::grid(1, n, false, |u, w| {
                    let p = line[(w * n as f64).round() as usize];
                    v(
                        if side > 0.0 {
                            a + (b - a) * u
                        } else {
                            b + (a - b) * u
                        },
                        p.1,
                        side * p.0,
                    )
                });
                for x in [a, b] {
                    let k = s.v.len() as u32;
                    s.v.extend(line.iter().map(|p| v(x, p.1, side * p.0)));
                    for i in 1..line.len() as u32 - 1 {
                        if (x > 0.0) == (side > 0.0) {
                            s.push(k, k + i + 1, k + i);
                        } else {
                            s.push(k, k + i, k + i + 1);
                        }
                    }
                }
                plate.add(moved(s, v(0.0, foot, z)));
            }
            for (i, x) in [-0.215, -0.075, 0.075, 0.215].into_iter().enumerate() {
                let turn = rng.uniform_f64(i as u32, 5, (side > 0.0) as u32) * PI;
                let hex = |r: f64, lo: f64, hi: f64, n: usize| {
                    let mut s =
                        Surf::lathe(&[(r, lo), (r, hi - 0.002), (r - 0.002, hi), (0.0, hi)], n);
                    s = put(s, turn, v(0.0, 0.0, 0.0));
                    along(s, v(x, foot + 0.076, z), v(0.0, 0.0, side))
                };
                bolts.add(hex(0.024, 0.024, 0.029, 40));
                // Nuts and heads take turns.
                if (i % 2 == 0) == (side > 0.0) {
                    bolts.add(hex(0.0205, 0.029, 0.048, 6));
                    bolts.add(hex(0.0115, 0.048, 0.060, 30));
                } else {
                    bolts.add(hex(0.0200, 0.029, 0.045, 30));
                }
            }
        }
    }
    // Sleepers, close together at the joint, with plates and spikes.
    let mut sleepers = Surf::default();
    let mut irons = Surf::default();
    let places: Vec<f64> = (-14..14)
        .map(|i| {
            let x = (f64::from(i) + 0.5) * 0.62;
            x - 0.09 * x.signum() * (-x.abs() / 1.0).exp()
        })
        .collect();
    for (i, x) in places.iter().enumerate() {
        let u = dice(&rng, i, 6);
        let turn = 0.02 * (u(0) - 0.5);
        let s = Surf::block(v(-0.115, bed - 0.14, -1.25), v(0.115, bed, 1.25), 0.008);
        sleepers.add(put(s, turn, v(*x, 0.0, -axis + 0.04 * (u(1) - 0.5))));
        for z in [0.0, -2.0 * axis] {
            irons.add(Surf::block(
                v(x - 0.08, bed, z - 0.165),
                v(x + 0.08, foot, z + 0.165),
                0.002,
            ));
            for (k, side) in [(-1.0, 1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)].into_iter() {
                let c = v(x + k * 0.045, foot, z + side * 0.088);
                irons.add(Surf::block(
                    c - v(0.012, 0.0, 0.011),
                    c + v(0.012, 0.022, 0.011),
                    0.003,
                ));
                irons.add(Surf::block(
                    c + v(-0.015, 0.0155, if side > 0.0 { -0.026 } else { -0.008 }),
                    c + v(0.015, 0.030, if side > 0.0 { 0.008 } else { 0.026 }),
                    0.004,
                ));
            }
        }
    }
    // Broken stone: balls cut by planes.
    let meshes = (0..9u32)
        .map(|k| {
            let u = |i, j| rng.uniform_f64(k, 20 + i, j);
            let cuts: Vec<(V, f64)> = (0..13u32)
                .map(|i| {
                    let (y, a) = (2.0 * u(i, 0) - 1.0, 2.0 * PI * u(i, 1));
                    let q = (1.0 - y * y).max(0.0f64).sqrt();
                    (v(q * a.cos(), y, q * a.sin()), 0.55 + 0.32 * u(i, 2))
                })
                .collect();
            let b = echo_light::geometry::icosphere(1.0, 4).map_err(text)?;
            let mut s = Surf {
                v: b.vertices,
                t: b.triangles,
            };
            s.map(|p| {
                let far = cuts
                    .iter()
                    .map(|(n, d)| if p.dot(*n) > 1e-3 { d / p.dot(*n) } else { 9.0 })
                    .fold(1.0f64, f64::min);
                p * (far * (1.0 + 0.03 * noise(77 + u64::from(k), p * 6.0, 3)))
            });
            crate::places::shared(s, false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut stones = Vec::new();
    for i in 0..52_000usize {
        let u = dice(&rng, i, 7);
        let near = i % 3 != 0;
        let (x, z) = if near {
            (3.4 * (u(0) - 0.5), 2.0 - 3.6 * u(1))
        } else {
            (16.0 * (u(0) - 0.5), 3.0 - 7.0 * u(1))
        };
        let size = 0.017 + 0.017 * u(2);
        // The bed falls off beyond the sleepers.
        let out = ((z + axis).abs() - 1.45).max(0.0);
        let y = bed - 0.045 - 0.02 * u(3) - (0.55 * out).min(0.5)
            + 0.02 * noise(3, v(x * 3.0, 0.0, z * 3.0), 2);
        let on_wood =
            (z + axis).abs() < 1.28 && places.iter().any(|p| (x - p).abs() < 0.115 + 0.8 * size);
        let y = if on_wood { y - 0.10 } else { y };
        stones.push(HerdCopy {
            mesh: (u(4) * 9.0) as u32,
            rotation: upright(v(u(5) - 0.5, u(6) - 0.5, u(7) - 0.5), 2.0 * PI * u(8)),
            scale: size * 1.35,
            position: v(x, y, z),
        });
    }
    let floor = Surf::heights((60.0, 60.0), (300, 300), |x, z| {
        let out = ((z + axis).abs() - 1.45).max(0.0);
        bed - 0.075 - (0.55 * out).min(0.62)
            + 0.03 * noise(5, v(x, 0.0, z), 3) * out.min(1.0)
            + if z < -8.0 {
                ((-8.0 - z) * 0.5).min(6.0)
            } else {
                0.0
            }
    });
    let wet = |c: [f64; 3], d: [f64; 3], a: f64, k: u32| {
        stuff::Kit {
            tones: vec![
                crate::rgb::reflectance(c),
                crate::rgb::reflectance(mix(c, d, 0.5)),
                crate::rgb::reflectance(d),
            ],
            tone: stuff::grain(
                0.45,
                (0.0, 1.0),
                vec![
                    fractal([0.05, 0.02, 0.05], 5, 0.5, k),
                    fractal([0.002, 0.002, 0.002], 3, 0.3, k + 1),
                ],
            ),
            index: 1.6,
            alpha: stuff::grain(a, (0.05, 0.9), vec![fractal([0.01; 3], 3, 0.08, k + 2)]),
            relief: Some(stuff::grain(
                0.0,
                (-0.01, 0.01),
                vec![fractal([0.006; 3], 4, 1.6e-4, k + 3)],
            )),
            through: 0.0,
            lying: false,
        }
        .made()
    };
    let rusty = wet([0.10, 0.042, 0.022], [0.24, 0.115, 0.062], 0.55, 321)?;
    let brown = wet([0.075, 0.040, 0.026], [0.16, 0.085, 0.052], 0.45, 331)?;
    Ok(vec![
        rust.with(rusty.clone())?,
        shine.with(metal("Fe", 0.14)?)?,
        plate.with(brown.clone())?,
        bolts.with(brown)?,
        irons.with(rusty)?,
        sleepers.with(stuff::wood(
            [0.20, 0.155, 0.12],
            [0.075, 0.055, 0.043],
            0.0,
            322,
        )?)?,
        herd(meshes, stones, stuff::stone("rock_limestone", 323)?)?,
        floor.round(stuff::turf(324)?)?,
    ]
    .into())
}

pub(super) const RAIL_GAP: Phenomenon = Phenomenon {
    id: "rail_gap",
    label: "暑い日に閉じるレールの継ぎ目",
    group: Group::Matter,
    terms: &["PH-06-006", "PH-06-007"],
    about: "レールは暖まると伸び、端と端のすき間が狭くなる。朝から昼へ時間が進む。伸びは鋼の準調和モデルの膨張率と、レールの長さから計算する。レールの長さ、敷いた温度、敷いたときのすき間は代表値。レールの断面は 60 kg/m のものに近い形、砕石の形と場所は乱数、朝から昼への温まり方は正弦の仮定",
    inputs: &[
        input("night", "朝のレールの温度", "°C", 5.0, -40.0, 40.0),
        input("noon", "昼のレールの温度", "°C", 48.0, -40.0, 70.0),
        input("laid", "敷いたときの温度", "°C", 25.0, 0.0, 40.0),
        input("open", "敷いたときのすき間", "mm", 6.0, 0.0, 20.0),
        input("long", "レールの長さ", "m", 25.0, 5.0, 50.0),
        SEED,
    ],
    duration: Some(7.0 * 3600.0),
    view: View::new(
        [0.22, 0.46, 0.62],
        [0.0, 0.13, -0.02],
        34.0,
        Light::Bare(42.0, 60.0),
    ),
    build: rail_gap,
};

// ---------------------------------------------------------------- melting ice

/// State of a glass of ice and water in a warm room.
pub(super) struct Melt {
    /// Ice left, kg.
    pub(super) ice: f64,
    /// Temperature of the thermometer, °C.
    pub(super) reading: f64,
}

/// Ice of `ice` kg in `water` kg of water at the melting point, for `seconds`. The room at `room` °C gives
/// `film` W/(m² K) through `area` m². All of the heat melts ice until none is left; then the water warms.
/// The thermometer closes its distance in `tau` seconds.
///
/// Terms: PH-06-009, PH-06-010, PH-06-019
pub(super) fn melt(
    (ice, water): (f64, f64),
    room: f64,
    (film, area): (f64, f64),
    tau: f64,
    seconds: f64,
) -> Result<Melt, String> {
    let p = Pressure::new(101_325.0);
    let zero = melting_temperature(p).map_err(text)?.value() - ZERO;
    let latent = latent_heat_of_fusion(p).map_err(text)?.value();
    let c = echo_thermo::water::liquid::properties(Temperature::new(ZERO + 5.0), p)
        .map_err(text)?
        .isobaric_heat_capacity
        .value();
    let power = film * area * (room - zero);
    let all = ice * latent / power;
    let left = (ice * (1.0 - seconds / all)).max(0.0);
    let warm = if seconds > all {
        room - (room - zero) * (-film * area * (seconds - all) / ((ice + water) * c)).exp()
    } else {
        zero
    };
    Ok(Melt {
        ice: left,
        reading: warm + (room - zero) * (-seconds / tau).exp(),
    })
}

fn ice_water(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x1CE);
    let (r, high, wall) = (0.040, 0.105, 0.0018);
    let beaker = Vessel::beaker(r, high, wall, 0.008);
    let level = 0.078;
    let ice = cx.get("ice") * 1e-3;
    let area = 2.0 * PI * r * level + PI * r * r;
    let full = PI * r * r * (level - wall) * 1000.0;
    let state = melt(
        (ice, full - ice),
        cx.get("room"),
        (9.0, area),
        12.0,
        cx.time,
    )?;
    // Broken pieces of cubes that keep apart at the surface.
    let pieces = 7usize;
    let each = (state.ice / 917.0 / pieces as f64).max(0.0);
    let side = each.cbrt();
    let stem = Stem {
        foot: v(0.006, wall + 0.001, -r + 0.0085),
        long: 0.20,
        reading: state.reading,
        range: (-10.0, 50.0),
        scale: (0.055, 0.180),
        turn: 0.0,
    };
    let mut bodies: Vec<Surf> = Vec::new();
    let mut cores = Surf::default();
    let mut spots: Vec<(V, f64)> = Vec::new();
    if side > 1.5e-3 {
        let reach = 0.74 * side;
        for i in 0..pieces {
            let u = dice(&rng, i, 2);
            // First free place, layer after layer.
            let mut at = None;
            'find: for low in 0..4 {
                for k in 0..400u32 {
                    let w = |j| rng.uniform_f64(k, 10 + i as u32, j);
                    let q = (r - reach - 0.001).max(0.0) * w(0).sqrt();
                    let a = 2.0 * PI * w(1);
                    let p = v(
                        q * a.cos(),
                        level + (0.5 - 0.917) * side - f64::from(low) * 1.05 * side,
                        q * a.sin(),
                    );
                    let clear_of_stem =
                        (p.x - stem.foot.x).hypot(p.z - stem.foot.z) > reach + STEM + 5e-4;
                    if clear_of_stem && spots.iter().all(|s| (s.0 - p).norm() > 1.30 * side) {
                        at = Some(p);
                        break 'find;
                    }
                }
            }
            let Some(p) = at else { continue };
            spots.push((p, side));
            let mut s = super::kit::ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 44);
            // Volume of the rounded cube |x|⁵+|y|⁵+|z|⁵ < 1 is 6.44 of the 8 of its box.
            let half = 0.5 * side * (8.0f64 / 6.44).cbrt();
            s.map(|q| {
                let m = (q.x.abs().powi(5) + q.y.abs().powi(5) + q.z.abs().powi(5)).powf(-0.2);
                q * (half * m * (1.0 + 0.05 * noise(seed + i as u64, q * 1.6, 3)))
            });
            let rot = upright(
                v(0.35 * (u(1) - 0.5), 1.0, 0.35 * (u(2) - 0.5)),
                2.0 * PI * u(3),
            );
            // The middle froze last and holds the air that the water had dissolved.
            let mut core = super::kit::ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 24);
            core.map(|q| {
                let w = 0.55 * half * (1.0 + 0.35 * noise(seed + 40 + i as u64, q * 1.8, 3));
                rot.mul_vec(q * w) + p - v(0.0, 0.06 * side, 0.0)
            });
            cores.add(core);
            s.map(|q| rot.mul_vec(q) + p);
            bodies.push(s);
        }
    }
    let water = still("water")?;
    let icy = medium(|_| 0.0, |_| 14.0, 0.75)?;
    let mut parts = Vec::new();
    if !cores.t.is_empty() {
        let cloudy = medium(|_| 0.0, |_| 260.0, 0.75)?;
        let m = clear(still("ice")?, Some(still("ice")?), Some(cloudy));
        parts.push(cores.round(m.with_exterior(icy.clone()))?);
    }
    let mut tops: Vec<Vec<[V; 3]>> = Vec::new();
    for s in bodies {
        let [below, above] = sliced(s, level)?;
        if let Some(m) = &above {
            // Outline at the water: the lowest points of the part above.
            let t = m.mesh();
            tops.push(t.triangles.iter().map(|t| t.map(|i| t_at(m, i))).collect());
        }
        for (m, outside) in [(below, Some(water.clone())), (above, None)] {
            if let Some(m) = m {
                parts.push(Primitive::new(
                    m,
                    clear(still("ice")?, outside, Some(icy.clone())),
                ));
            }
        }
    }
    let rims: Vec<Vec<(f64, f64)>> = tops.iter().map(|t| outline(t, level)).collect();
    let holes = |x: f64, z: f64| stem.covers(x, z) || rims.iter().any(|r| inside(r, x, z));
    let index = 1.3339;
    parts.extend(beaker.filled(
        &[Layer {
            top: level,
            index,
            medium: None,
        }],
        Some(&holes),
    )?);
    parts.extend(stem.parts(Some((level, index)))?);
    // Clip of sprung steel that holds the stem at the rim.
    let ring: Vec<V> = (0..=40)
        .map(|i| {
            let a = PI * (0.15 + 1.7 * f64::from(i) / 40.0) + 0.5 * PI;
            v(
                stem.foot.x + (STEM + 0.0006) * a.sin(),
                high + 0.006,
                stem.foot.z + (STEM + 0.0006) * a.cos(),
            )
        })
        .collect();
    let mut clip = Surf::tube(&ring, 10, |_| 0.0005);
    let back = -r - wall - 0.0012;
    clip.add(Surf::tube(
        &[
            v(stem.foot.x, high + 0.006, stem.foot.z - STEM - 0.0006),
            v(stem.foot.x, high + 0.006, back + 0.001),
            v(stem.foot.x, high + 0.005, back),
            v(stem.foot.x, high - 0.022, back),
        ],
        10,
        |_| 0.0006,
    ));
    parts.push(clip.round(metal("Fe", 0.12)?)?);
    Desk::new()?.around(cx, parts.into())
}

fn t_at(m: &echo_light::geometry::Mesh, i: u32) -> V {
    m.mesh().vertices[i as usize]
}

/// Points of a mesh that lie on the height `y`, in order around their middle.
fn outline(t: &[[V; 3]], y: f64) -> Vec<(f64, f64)> {
    let mut p: Vec<(f64, f64)> = t
        .iter()
        .flatten()
        .filter(|p| (p.y - y).abs() < 1e-9)
        .map(|p| (p.x, p.z))
        .collect();
    let n = p.len().max(1) as f64;
    let c = p
        .iter()
        .fold((0.0, 0.0), |c, p| (c.0 + p.0 / n, c.1 + p.1 / n));
    p.sort_by(|a, b| {
        let g = |p: &(f64, f64)| (p.1 - c.1).atan2(p.0 - c.0);
        g(a).total_cmp(&g(b))
    });
    p
}

/// Whether the ring goes around the point.
fn inside(ring: &[(f64, f64)], x: f64, z: f64) -> bool {
    let mut odd = false;
    for (i, a) in ring.iter().enumerate() {
        let b = ring[(i + 1) % ring.len()];
        if (a.1 > z) != (b.1 > z) && x < a.0 + (b.0 - a.0) * (z - a.1) / (b.1 - a.1) {
            odd = !odd;
        }
    }
    odd
}

pub(super) const ICE_WATER: Phenomenon = Phenomenon {
    id: "ice_water",
    label: "0 °C にとどまる氷水と温度計",
    group: Group::Water,
    terms: &["PH-06-009", "PH-06-010", "PH-06-019"],
    about: "部屋の熱はすべて氷を溶かすのに使われ、氷がある間は水も温度計も融点の 0 °C にとどまる。なくなると水が暖まり始める。融点・潜熱・比熱は水の状態式から。水と氷は IAPWS の値、部屋から入る熱は 9 W/(m²K)、温度計の遅れは 12 秒と仮定。氷のかけらの形と場所、芯の白いにごりは乱数と代表値で、水面より上に出る割合は密度の比から決まる",
    inputs: &[
        input("room", "部屋の気温", "°C", 24.0, 5.0, 40.0),
        input("ice", "はじめの氷", "g", 80.0, 5.0, 120.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(4800.0),
    view: View::new([0.03, 0.185, 0.36], [0.0, 0.074, 0.0], 25.0, Light::Void),
    build: ice_water,
};

// ---------------------------------------------------------------- wet and dry

/// Temperature (°C) at which a wet surface in moving air of `air` °C and the relative humidity `share` stays:
/// the heat from the air pays for the vapour.
///
/// Terms: PH-06-039
pub(super) fn wet_bulb(air: f64, share: f64) -> Result<f64, String> {
    let air = MoistAir::new(
        Temperature::new(air + ZERO),
        Pressure::new(101_325.0),
        share,
    )
    .map_err(text)?;
    Ok(wet_bulb_temperature(&air, 2.0 / 3.0).map_err(text)?.value() - ZERO)
}

fn wet_and_dry(cx: &Cx) -> Result<Parts, String> {
    let air = cx.get("air");
    let share = cx.get("humidity") * 1e-2;
    let low = wet_bulb(air, share)?;
    // Wet cloth and bulb hold about 0.9 g of water for 6 cm²; the fan gives 40 W/(m² K) and the vapour as
    // much again.
    let tau = 0.9e-3 * 4186.0 / (6.0e-4 * 2.6 * 40.0);
    let wet = low + (air - low) * (-cx.time / tau).exp();
    let mut parts = Vec::new();
    let board = Surf::block(v(-0.052, 0.012, -0.022), v(0.052, 0.300, -0.010), 0.002);
    let foot = Surf::block(v(-0.062, 0.0, -0.050), v(0.062, 0.012, 0.040), 0.002);
    let mut wood = board;
    wood.add(foot);
    let base = 0.066;
    let stems = [(-0.024, air), (0.024, wet)].map(|(x, reading)| Stem {
        foot: v(x, base, 0.0),
        long: 0.220,
        reading,
        range: (-10.0, 50.0),
        scale: (0.045, 0.200),
        turn: 0.0,
    });
    for s in &stems {
        parts.extend(s.parts(None)?);
    }
    // White plates behind the stems and clamps of brass.
    let mut plates = Surf::default();
    let mut clamps = Vec::new();
    for s in &stems {
        plates.add(Surf::block(
            v(s.foot.x - 0.013, base + 0.030, -0.0100),
            v(s.foot.x + 0.013, base + 0.215, -0.0088),
            0.0004,
        ));
        for y in [base + 0.036, base + 0.208] {
            let band = Surf::grid(28, 1, false, |a, b| {
                let g = PI * a;
                let q = STEM + 0.0005;
                v(s.foot.x + q * g.cos(), y + 0.005 * b, q * g.sin())
            });
            let mut band = band;
            band.t.iter_mut().for_each(|t| t.swap(1, 2));
            clamps.push(band);
            for side in [-1.0, 1.0] {
                let x = s.foot.x + side * (STEM + 0.0005);
                clamps.push(Surf::block(
                    v(x - 0.0003, y, -0.0088),
                    v(x + 0.0003, y + 0.005, 0.0004),
                    0.0001,
                ));
                let c = s.foot.x + side * (STEM + 0.0035);
                clamps.push(Surf::block(
                    v(c - 0.0033, y, -0.0088),
                    v(c + 0.0033, y + 0.005, -0.0082),
                    0.0001,
                ));
                clamps.push(along(
                    Surf::lathe(&[(0.0016, 0.0), (0.0013, 0.0008), (0.0, 0.0011)], 24),
                    v(c, y + 0.0025, -0.0082),
                    v(0.0, 0.0, 1.0),
                ));
            }
        }
    }
    parts.push(plates.with(paint([0.74, 0.74, 0.71], 0.2)?)?);
    parts.push(solid(clamps, metal("Au", 0.2)?)?);
    parts.push(wood.with(stuff::walnut(0.6, 341)?)?);
    // Small bottle of water with the wick in it.
    let bottle = Vessel {
        inner: vec![
            (0.0, 0.0015),
            (0.0090, 0.0015),
            (0.0112, 0.0030),
            (0.0118, 0.0050),
            (0.0118, 0.0240),
            (0.0110, 0.0275),
            (0.0085, 0.0300),
            (0.0066, 0.0325),
            (0.0064, 0.0400),
        ],
        wall: 0.0013,
    };
    let to = v(stems[1].foot.x, 0.0121, 0.004);
    let level = 0.021;
    // Wick: a tube of muslin over the bulb that hangs down as a twisted cord.
    let index = 1.333;
    let cord: Vec<V> = (0..=60)
        .map(|i| {
            let t = f64::from(i) / 60.0;
            let y = base + 0.004 - (base + 0.004 - to.y - 0.0045) * t;
            let bow = 0.004 * (PI * t).sin();
            v(
                to.x + 0.0012 * (5.0 * t).sin() * t,
                y,
                to.z * super::kit::smooth(0.0, 0.6, t) + 0.4 * bow * t,
            )
        })
        .collect();
    let folds = |a: f64, y: f64| {
        1.0 + 0.10 * (5.0 * a + 900.0 * y).sin() + 0.05 * (11.0 * a - 500.0 * y).sin()
    };
    let mut rope = Surf::default();
    let (n, m) = (cord.len() - 1, 40);
    rope.add(Surf::grid(m, n * 3, true, |u, w| {
        let t = 1.0 - w;
        let x = (t * n as f64).min(n as f64 - 1e-9);
        let i = x as usize;
        let c = cord[i] + (cord[i + 1] - cord[i]) * (x - i as f64);
        let a = 2.0 * PI * u;
        let q = 0.0026 * folds(a, c.y);
        c + v(q * a.cos(), 0.0, -q * a.sin())
    }));
    let sock = Surf::grid(56, 40, true, |u, w| {
        let y = base - 0.0012 + 0.027 * w;
        let a = 2.0 * PI * u;
        let q = (STEM + 0.0007) * (0.72 + 0.28 * (w * 9.0).min(1.0).sqrt())
            + 0.00025 * (6.0 * a + 3.0 * w).sin()
            + if w > 0.96 { 0.0004 } else { 0.0 };
        v(to.x + q * a.cos(), y, -q * a.sin())
    });
    let tie: Vec<V> = (0..=80)
        .map(|i| {
            let a = 2.0 * PI * 2.0 * f64::from(i) / 80.0;
            let q = STEM + 0.0012;
            v(
                to.x + q * a.cos(),
                base + 0.0215 + 0.0009 * f64::from(i) / 80.0,
                q * a.sin(),
            )
        })
        .collect();
    let muslin = stuff::linen([0.62, 0.61, 0.57], 0.0005, 342)?;
    sock_and_rope(&mut parts, sock, rope, muslin)?;
    parts.push(Surf::tube(&tie, 8, |_| 0.00035).round(matte([0.7, 0.68, 0.6]))?);
    let at = cord
        .iter()
        .min_by(|a, b| {
            (a.y - to.y - level)
                .abs()
                .total_cmp(&(b.y - to.y - level).abs())
        })
        .copied()
        .unwrap_or(to);
    let holes = move |x: f64, z: f64| (x + to.x - at.x).hypot(z + to.z - at.z) < 0.0026;
    let jar = bottle.filled(
        &[Layer {
            top: level,
            index,
            medium: None,
        }],
        Some(&holes),
    )?;
    let jar = Parts::from(jar).placed(&crate::Placement {
        position: to,
        ..crate::Placement::default()
    })?;
    parts.extend(jar.primitives);
    let mut desk = Desk::new()?;
    desk.wood = stuff::pine(0.4, 343)?;
    desk.wall = [0.30, 0.36, 0.36];
    desk.back = 0.5;
    desk.around(cx, parts.into())
}

fn sock_and_rope(
    parts: &mut Vec<Primitive>,
    sock: Surf,
    rope: Surf,
    m: echo_light::integrator::Material,
) -> Result<(), String> {
    parts.push(Primitive::new(joined(vec![sock, rope])?, m));
    Ok(())
}

pub(super) const WET_AND_DRY: Phenomenon = Phenomenon {
    id: "wet_and_dry",
    label: "ぬれた布で冷える湿球の温度計",
    group: Group::Water,
    terms: &["PH-06-039"],
    about: "同じ温度計を二本並べ、右の球だけを水を吸い上げる布で包む。水が蒸発するのに熱を使うので、右は低い所で止まる。止まる温度は空気からの熱と蒸発の釣り合い（湿球温度）で、気温と湿度から計算する。冷えていく速さは布の水の量と風の代表値から。布のしわは決まった形",
    inputs: &[
        input("air", "気温", "°C", 28.0, 5.0, 45.0),
        input("humidity", "湿度", "%", 40.0, 5.0, 100.0),
        BACKDROP,
    ],
    duration: Some(240.0),
    view: View::new([0.03, 0.20, 0.52], [0.0, 0.150, 0.0], 34.0, Light::Void),
    build: wet_and_dry,
};
