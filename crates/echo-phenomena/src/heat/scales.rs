//! Things that show a temperature: a coil of two metals, and a pair of thermometers of which one is wet.

use std::f64::consts::PI;

use echo_core::units::{Pressure, Temperature};
use echo_light::integrator::Primitive;
use echo_thermo::boiling::evaporation::wet_bulb_temperature;
use echo_thermo::humid::air::MoistAir;

use super::kit::{
    BACKDROP, Desk, Layer, STEM, Stem, Vessel, Word, ZERO, along, canvas, joined, paint, pane,
    pictured, solid, text,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self};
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
