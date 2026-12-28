//! Things that stick and mix: charcoal that takes a dye out of water, and beads that no turning back sorts
//! again.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::units::Pressure;
use echo_light::geometry::{HerdCopy, Mesh};
use echo_light::volume::MediumSpec;
use echo_thermo::transitions::adsorption::langmuir_coverage;

use super::kit::{
    BACKDROP, Desk, Layer, SEED, Vessel, ball, dice, herd, mix, moved, paint, solid, text,
};
use crate::gallery::{Light, View};
use crate::places::{shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, rgb, stuff};

// ---------------------------------------------------------------- charcoal

/// Dye left in the liquid (mg/L) when `dye` mg in `litres` meet `coal` g of charcoal that holds at most `most`
/// mg/g: what is missing in the liquid sits on the charcoal, after Langmuir with the affinity `hold` (L/mg).
///
/// Terms: PH-06-046, PH-06-047
pub(super) fn left_over(
    dye: f64,
    litres: f64,
    coal: f64,
    most: f64,
    hold: f64,
) -> Result<f64, String> {
    let (mut lo, mut hi) = (0.0, dye / litres);
    for _ in 0..80 {
        let c = 0.5 * (lo + hi);
        // The law asks for the product of affinity and concentration only.
        let share = langmuir_coverage(1.0, Pressure::new(hold * c)).map_err(text)?;
        if c * litres + coal * most * share < dye {
            lo = c;
        } else {
            hi = c;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Methylene blue of `c` mg/L in water: bands at 664 and 612 nm, 7.4e4 L/(mol cm) at the peak, 319.9 g/mol
/// (typical, unverified).
fn blue(c: f64) -> Result<MediumSpec, String> {
    let molar = c * 1e-3 / 319.9;
    let a = rgb::sampled(|l| {
        let x = l.value() * 1e9;
        let g = |m: f64, s: f64| (-0.5 * ((x - m) / s).powi(2)).exp();
        let e = 7.4e4 * (0.97 * g(666.0, 19.0) + 0.50 * g(614.0, 26.0) + 0.012);
        // Decadic, per centimetre, to natural, per metre.
        e * molar * 100.0 * std::f64::consts::LN_10
    });
    MediumSpec::new(a, flat(0.0), 0.0).map_err(text)
}

fn charcoal_decolour(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC0A1);
    let litres = 0.08;
    let start = cx.get("dye");
    let coal = cx.get("coal");
    let (most, hold) = (cx.get("most"), cx.get("hold"));
    let taken = left_over(start * litres, litres, coal, most, hold)?;
    // The dye needs time to reach the pores.
    let done = 1.0 - (-cx.time / cx.get("pace")).exp();
    let second = start + (taken - start) * done;
    // The third flask: the used charcoal in fresh alcohol, which holds the dye far better than water.
    let on = (start - taken) * litres;
    let given = left_over(on, litres, coal, most, hold * cx.get("wash"))?;
    let third = given * done;
    let flask = Vessel::conical(0.0350, 0.0125, 0.100, 0.0015);
    let level = 0.033;
    let coarse: Vec<Arc<Mesh>> = (0..6u32)
        .map(|k| {
            let u = |i, j| rng.uniform_f64(k, 20 + i, j);
            let cuts: Vec<(V, f64)> = (0..12u32)
                .map(|i| {
                    let (y, a) = (2.0 * u(i, 0) - 1.0, 2.0 * PI * u(i, 1));
                    let q = (1.0 - y * y).max(0.0f64).sqrt();
                    (v(q * a.cos(), y, q * a.sin()), 0.5 + 0.35 * u(i, 2))
                })
                .collect();
            let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 0.8, 0.9), 10);
            s.map(|p| {
                let far = cuts
                    .iter()
                    .map(|(n, d)| if p.dot(*n) > 1e-3 { d / p.dot(*n) } else { 9.0 })
                    .fold(1.0f64, f64::min);
                p * far
            });
            shared(s, false)
        })
        .collect::<Result<_, _>>()?;
    let mut parts = Vec::new();
    let mut grains = Vec::new();
    for (i, (c, index)) in [(start, 1.333), (second, 1.333), (third, 1.361)]
        .into_iter()
        .enumerate()
    {
        let to = v(
            0.088 * (i as f64 - 1.0),
            0.0,
            if i == 1 { 0.010 } else { 0.0 },
        );
        let liquid = Layer {
            top: level + if i == 2 { -0.002 } else { 0.0 },
            index,
            medium: Some(blue(c)?),
        };
        let made = Parts::from(flask.filled(&[liquid], None)?).placed(&crate::Placement {
            position: to,
            ..crate::Placement::default()
        })?;
        parts.extend(made.primitives);
        if i == 0 {
            continue;
        }
        // Grains of 1.3 mm on the bottom; a kilogram of them fills two litres.
        let size = 0.00065;
        let pile = coal * 1e-3 / 480.0;
        let each = 4.0 / 3.0 * PI * f64::powi(size, 3) * 0.5;
        let count = (0.58 * pile / each) as usize;
        let spread: f64 = 0.0275;
        let deep = pile / (PI * spread * spread);
        for g in 0..count.min(60_000) {
            let u = dice(&rng, g, 3 + i as u32);
            let q = spread * u(0).sqrt();
            let a = 2.0 * PI * u(1);
            let hill = deep
                * (1.0
                    + 0.7
                        * noise(
                            seed + i as u64,
                            v(q * a.cos() * 90.0, 0.0, q * a.sin() * 90.0),
                            2,
                        ));
            // The bottom of the flask bends up near its edge.
            let bowl = 0.0016 + (q - 0.0290).max(0.0) * 0.7;
            let y = bowl + size + (hill.max(1.6 * size) - size).max(0.0) * u(2);
            grains.push(HerdCopy {
                mesh: (u(3) * 6.0) as u32,
                rotation: upright(v(u(4) - 0.5, u(5) - 0.5, u(6) - 0.5), 6.3 * u(7)),
                scale: size * (0.7 + 0.9 * u(8) * u(8)),
                position: to + v(q * a.cos(), y, q * a.sin()),
            });
        }
    }
    parts.push(herd(
        coarse,
        grains,
        stuff::glaze([0.018, 0.018, 0.019], 0.45, 701)?,
    )?);
    let mut desk = Desk::new()?;
    desk.wood = stuff::pine(0.4, 702)?;
    desk.wall = [0.62, 0.62, 0.60];
    desk.back = 0.35;
    desk.around(cx, parts.into())
}

pub(super) const CHARCOAL_DECOLOUR: Phenomenon = Phenomenon {
    id: "charcoal_decolour",
    label: "色水の色を取る活性炭",
    group: Group::Water,
    terms: &["PH-06-046", "PH-06-047"],
    about: "左はメチレンブルーの水。中は活性炭を入れたもので、色素が炭の表面に吸いついて水が透明になっていく。右は使った炭をアルコールに移したもので、弱くなった結びつきから色素が離れ、また青くなる。残る濃さは Langmuir の式と色素の量の釣り合いから、色は吸光係数から計算する。吸着の強さ・最大量・アルコール中での弱まり・速さと吸光係数は代表値（unverified）。炭の粒の形は乱数",
    inputs: &[
        input("dye", "はじめの色素", "mg/L", 5.0, 0.1, 50.0),
        input("coal", "活性炭", "g", 2.5, 0.05, 6.0),
        input("most", "炭 1 g が持てる色素", "mg", 250.0, 10.0, 600.0),
        input("hold", "吸着の強さ（水の中）", "L/mg", 0.2, 0.001, 10.0),
        input(
            "wash",
            "アルコールの中での強さの比",
            "1",
            0.0004,
            0.00001,
            1.0,
        ),
        input("pace", "吸着の時定数", "s", 90.0, 1.0, 3600.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(900.0),
    view: View::new([0.0, 0.150, 0.46], [0.0, 0.045, 0.0], 28.0, Light::Void),
    build: charcoal_decolour,
};

// ---------------------------------------------------------------- beads

/// Place (0 at the bottom, 1 at the top) from which the bead came that is now at `now`, after `turns` of the
/// jar in either direction. Every turn shifts a bead by a chance step of the size `step`; the ends turn it back.
///
/// Terms: PH-06-013
pub(super) fn origin(now: f64, chance: f64, step: f64, turns: f64) -> f64 {
    let x = (now + chance * step * turns.sqrt()).rem_euclid(2.0);
    if x > 1.0 { 2.0 - x } else { x }
}

/// Entropy of mixing for one bead in units of `k`, from the share of one colour in each layer:
/// `−x ln x − (1 − x) ln(1 − x)`.
///
/// Terms: PH-06-011
#[cfg(test)]
pub(super) fn disorder(shares: &[f64]) -> f64 {
    let f = |x: f64| if x > 0.0 { -x * x.ln() } else { 0.0 };
    shares.iter().map(|x| f(*x) + f(1.0 - *x)).sum::<f64>() / shares.len() as f64
}

/// Balls of the radius `r` dropped one after another into a can of the radius `wide`: each rolls down over
/// those that lie there until three hold it.
fn poured(rng: &Rng, r: f64, wide: f64, high: f64) -> Vec<V> {
    let cell = 2.0 * r;
    let mut grid: std::collections::HashMap<(i64, i64), Vec<V>> = std::collections::HashMap::new();
    let key = |x: f64, z: f64| (((x + wide) / cell) as i64, ((z + wide) / cell) as i64);
    let mut out: Vec<V> = Vec::new();
    let reach = wide - r;
    for i in 0..20_000usize {
        let u = dice(rng, i, 9);
        // Highest place on which a ball at (x, z) would come to lie.
        let rest = |x: f64, z: f64| {
            let k = key(x, z);
            let mut y = r;
            for a in -1..=1 {
                for b in -1..=1 {
                    for p in grid.get(&(k.0 + a, k.1 + b)).into_iter().flatten() {
                        let d = 4.0 * r * r - (x - p.x).powi(2) - (z - p.z).powi(2);
                        if d > 0.0 {
                            y = f64::max(y, p.y + d.sqrt());
                        }
                    }
                }
            }
            y
        };
        // It falls at the lowest of a few places and rolls to a hollow.
        let mut best = (f64::INFINITY, 0.0, 0.0);
        for k in 0..10u32 {
            let q = reach * u(2 * k).sqrt();
            let a = 2.0 * PI * u(2 * k + 1);
            let (x, z) = (q * a.cos(), q * a.sin());
            let y = rest(x, z);
            if y < best.0 {
                best = (y, x, z);
            }
        }
        let mut step = 0.5 * r;
        while step > 0.004 * r {
            let mut moved = false;
            for k in 0..8 {
                let a = PI * f64::from(k) / 4.0 + 0.3;
                let (x, z) = (best.1 + step * a.cos(), best.2 + step * a.sin());
                if x.hypot(z) > reach {
                    continue;
                }
                let y = rest(x, z);
                if y < best.0 - 1e-9 {
                    best = (y, x, z);
                    moved = true;
                }
            }
            if !moved {
                step *= 0.5;
            }
        }
        if best.0 > high - r {
            break;
        }
        let p = v(best.1, best.0, best.2);
        grid.entry(key(p.x, p.z)).or_default().push(p);
        out.push(p);
    }
    out
}

fn mixed_beads(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xBEAD);
    let r = 0.5e-3 * cx.get("bead");
    let (wide, high, wall) = (0.030, 0.105, 0.0022);
    let fill = 0.078;
    let forward = cx.get("turns") * (cx.time / 30.0).min(1.0);
    let step = cx.get("step");
    let mut parts = Vec::new();
    let bead = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 14), true)?;
    let mut two: [Vec<HerdCopy>; 2] = [Vec::new(), Vec::new()];
    // Before, after the turns, and after as many turns back.
    for (jar, turns) in [0.0, forward, 2.0 * forward].into_iter().enumerate() {
        let to = v(0.082 * (jar as f64 - 1.0), 0.0, 0.0);
        let list = poured(&Rng::new(seed + jar as u64, 0xD20), r, wide - 3e-4, fill);
        for (i, p) in list.iter().enumerate() {
            let u = dice(&rng, i, 4 + jar as u32);
            let normal = (-2.0 * u(0).max(1e-12).ln()).sqrt() * (2.0 * PI * u(1)).cos();
            let from = origin(p.y / fill, normal, step, turns);
            two[usize::from(from > 0.5)].push(HerdCopy {
                mesh: 0,
                rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                scale: r * 0.995,
                position: to + *p + v(0.0, wall + 2e-4, 0.0),
            });
        }
        let vessel = Vessel::beaker(wide, high, wall, 0.0022);
        let made = Parts::from(vessel.filled(&[], None)?).placed(&crate::Placement {
            position: to,
            ..crate::Placement::default()
        })?;
        parts.extend(made.primitives);
        // Screw lid.
        let q = wide + wall + 0.0018;
        let lid = [
            vec![(q - 0.0006, high - 0.012), (q, high - 0.0114)],
            vec![(q, high - 0.0114), (q, high + 0.0030)],
            vec![(q, high + 0.0030), (q - 0.0015, high + 0.0045)],
            vec![(q - 0.0015, high + 0.0045), (q - 0.0060, high + 0.0045)],
            vec![(q - 0.0060, high + 0.0045), (q - 0.0070, high + 0.0038)],
            vec![(q - 0.0070, high + 0.0038), (0.0, high + 0.0038)],
            vec![(q - 0.0012, high + 0.0020), (q - 0.0012, high - 0.012)],
            vec![(q - 0.0012, high - 0.012), (q - 0.0006, high - 0.012)],
        ];
        parts.push(solid(
            lid.iter().map(|l| moved(Surf::lathe(l, 120), to)).collect(),
            metal("Al", 0.22)?,
        )?);
    }
    let [low, up] = two;
    parts.push(herd(
        vec![bead.clone()],
        low,
        paint([0.022, 0.13, 0.50], 0.08)?,
    )?);
    parts.push(herd(vec![bead], up, paint([0.80, 0.78, 0.70], 0.08)?)?);
    let mut desk = Desk::new()?;
    desk.wall = mix([0.40, 0.36, 0.30], [0.5; 3], 0.2);
    desk.back = 0.45;
    desk.around(cx, parts.into())
}

pub(super) const MIXED_BEADS: Phenomenon = Phenomenon {
    id: "mixed_beads",
    label: "逆に回しても分かれないビーズ",
    group: Group::Matter,
    terms: &["PH-06-013", "PH-06-011"],
    about: "左は青と白を重ねて入れた瓶。中は何度も上下に返した後。右はさらに同じ回数だけ逆向きに返した後で、元には戻らず、もっと混ざる。一回ごとに粒が動く向きは偶然なので、混ざり方は拡散と同じに進み、混合のエントロピーは増える一方になる。粒は一つずつ落として、三つに支えられる所まで転がして積む。粒が一回に動く距離は代表値で、粒どうしの力は解いていない",
    inputs: &[
        input("turns", "返す回数", "回", 12.0, 0.0, 400.0),
        input("step", "一回に動く距離（高さとの比）", "1", 0.07, 0.0, 0.5),
        input("bead", "ビーズの直径", "mm", 4.0, 2.5, 8.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(30.0),
    view: View::new([0.0, 0.155, 0.46], [0.0, 0.052, 0.0], 28.0, Light::Void),
    build: mixed_beads,
};
