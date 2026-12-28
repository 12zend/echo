//! Things that settle, stick and mix: charcoal that takes a dye out of water, soot on a cold wall, and beads
//! that no turning back sorts again.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::units::{Pressure, Quantity, Temperature};
use echo_light::geometry::{HerdCopy, Mesh};
use echo_light::volume::MediumSpec;
use echo_thermo::equilibrium::transport::Thermophoresis;
use echo_thermo::transitions::adsorption::langmuir_coverage;

use super::kit::{
    BACKDROP, Desk, Layer, SEED, Vessel, ball, can, canvas, dice, herd, mix, moved, paint,
    pictured, solid, text,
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

// ---------------------------------------------------------------- soot on a wall

/// Dust (kg/m²) that settles on a cold wall in `seconds` from air that holds `load` kg/m³: the particles
/// drift down the temperature in the still layer at the wall, which is `layer` m thick.
///
/// Terms: PH-06-057
pub(super) fn settled(
    kt: f64,
    (air, wall): (f64, f64),
    layer: f64,
    load: f64,
    seconds: f64,
) -> Result<f64, String> {
    if air <= wall {
        return Ok(0.0);
    }
    let model = Thermophoresis::new(
        kt,
        // Air at 25 °C; particles of 0.3 µm hardly diffuse.
        Quantity::new(1.56e-5),
        Quantity::new(1.0e-10),
        Quantity::new(layer),
        Temperature::new(air),
        Temperature::new(wall),
    )
    .map_err(text)?;
    Ok(model.drift_velocity(layer).map_err(text)? * load * seconds)
}

fn sooty_wall(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let kt = cx.si("thermo.equilibrium.thermophoresis_kt")?;
    let years = cx.time / 3.155_76e7;
    let load = cx.get("soot") * 1e-9;
    let room = cx.get("room") + 273.15;
    let hot = cx.get("radiator") + 273.15;
    let (wide, high) = (3.2, 2.6);
    let (left, right, top) = (-0.55, 0.55, 0.72);
    // Air layer: conductivity over the usual 4 W/(m² K).
    let layer = 0.026 / 4.0;
    let cold = cx.get("bridge");
    // Heating runs for 200 days of the year; black carbon takes 7.5 m² per gram (Bond & Bergstrom 2006).
    let seconds = years * 200.0 * 86_400.0;
    let deposit = |x: f64, y: f64| -> f64 {
        // Warm air rises from the radiator, spreads and mixes with the air of the room.
        let above = (y - top).max(0.0);
        let reach = 0.05 + 0.10 * above;
        let across = 0.5 * (((x - left) / reach).tanh() - ((x - right) / reach).tanh());
        let sway = 1.0 + 0.45 * noise(seed, v(x * 5.0, y * 1.1, 0.0), 4);
        let warm = if y > top - 0.02 {
            0.42 * (hot - room) * across * (1.0 + above / 0.35).powf(-0.8) * sway.max(0.0)
        } else {
            0.0
        };
        let air = room + warm;
        // Wall: a little colder than the room, and colder still over the studs, the screws and the corner
        // below the ceiling.
        let stud = |c: f64| (-((x - c) / 0.027).powi(4)).exp();
        let studs: f64 = [-1.20, -0.60, 0.0, 0.60, 1.20]
            .iter()
            .map(|c| stud(*c))
            .sum();
        let mut screw = 0.0;
        for c in [-1.20, -0.60, 0.0, 0.60, 1.20] {
            for k in 0..11 {
                let q = (x - c - 0.004).hypot(y - 0.15 - 0.24 * f64::from(k));
                screw += (-(q / 0.011).powi(2)).exp();
            }
        }
        let corner = (-(high - y) / 0.10).exp();
        let wall = room - 1.2 + 0.45 * warm - cold * (0.8 * studs + 1.1 * screw + 0.7 * corner);
        settled(kt, (air, wall), layer, load, seconds).unwrap_or(0.0)
    };
    // A picture hung here for years.
    let frame = |x: f64, y: f64| {
        let (p, q) = ((x - 0.33).abs() - 0.21, (y - 1.56).abs() - 0.155);
        p.max(q)
    };
    let face = Surf::grid(1, 1, false, |a, b| v(wide * (a - 0.5), high * b, 0.0));
    let wall = pictured(
        face,
        [1920, 1560],
        |a, b| {
            let (x, y) = (wide * (a - 0.5), high * b);
            let d = frame(x, y);
            let guard = if d < 0.0 {
                0.10
            } else {
                1.0 - 0.25 * (-d / 0.012).exp()
            };
            let g = deposit(x, y) * 1e3 * guard;
            // Light crosses the layer twice.
            let t = (-2.0 * 7.5 * g).exp();
            [0.80 * t.powf(0.94), 0.785 * t, 0.735 * t.powf(1.07)]
        },
        |p| [p.x / wide + 0.5, p.y / high],
        canvas(0.012, 1.45, 0.55, 6.0e-5, 711)?,
    )?;
    let mut parts = vec![wall];
    // Nail of the picture.
    parts.push(
        super::kit::along(
            Surf::lathe(
                &[
                    (0.0012, 0.0),
                    (0.0012, 0.018),
                    (0.0030, 0.018),
                    (0.0030, 0.020),
                    (0.0, 0.0203),
                ],
                24,
            ),
            v(0.33, 1.66, 0.0),
            v(0.0, 0.25, 1.0),
        )
        .with(metal("Fe", 0.2)?)?,
    );
    // Panel radiator: pressed sheet with upright channels.
    let (z0, z1) = (0.045, 0.105);
    let (low, up) = (0.14, top);
    let line = |x: f64| {
        let p = ((x - left) / 0.0333).rem_euclid(1.0);
        let t = (p - 0.5).abs() * 2.0;
        let s = super::kit::smooth(0.35, 0.62, t);
        0.008 * (1.0 - s)
    };
    let front = Surf::grid(1400, 60, false, |a, b| {
        let (x, y) = (left + (right - left) * a, low + (up - low) * b);
        let rim = 0.045;
        let e = ((y - low).min(up - y) / rim).clamp(0.0, 1.0);
        let edge = ((x - left).min(right - x) / 0.012).clamp(0.0, 1.0);
        let k = super::kit::smooth(0.55, 1.0, e) * super::kit::smooth(0.2, 1.0, edge);
        let round =
            0.004 * (1.0 - (1.0 - ((y - low).min(up - y) / 0.006).clamp(0.0, 1.0)).powi(2)).sqrt();
        v(x, y, z1 - 0.004 + round + k * line(x))
    });
    let white = stuff::glaze([0.80, 0.80, 0.77], 0.18, 712)?;
    parts.push(front.round(white.clone())?);
    let mut shell = Surf::block(v(left, low, z0), v(right, up, z1 - 0.004), 0.002);
    for i in 0..86 {
        // Grille on top.
        let x = left + 0.012 + f64::from(i) * 0.0125;
        shell.add(Surf::block(
            v(x, up, z0 + 0.004),
            v(x + 0.0045, up + 0.006, z1 - 0.006),
            0.0008,
        ));
    }
    for z in [z0, z1 - 0.007] {
        shell.add(Surf::block(
            v(left, up, z),
            v(right, up + 0.007, z + 0.004),
            0.0008,
        ));
    }
    parts.push(shell.with(white)?);
    // Pipes, valve and skirting board.
    let mut pipes = Surf::default();
    for x in [left + 0.035, right + 0.045] {
        pipes.add(Surf::tube(
            &[v(x, 0.0, 0.075), v(x, 0.10, 0.075), v(x, low + 0.03, 0.075)],
            24,
            |_| 0.0075,
        ));
    }
    pipes.add(Surf::tube(
        &[
            v(right + 0.045, low + 0.03, 0.075),
            v(right + 0.01, low + 0.03, 0.075),
            v(right - 0.01, low + 0.03, 0.075),
        ],
        24,
        |_| 0.0085,
    ));
    parts.push(pipes.round(metal("Cr", 0.12)?)?);
    let mut knob = Vec::new();
    for p in can(0.019, 0.0, 0.052, 0.004, 40) {
        knob.push(moved(p, v(right + 0.045, low + 0.045, 0.075)));
    }
    parts.push(solid(knob, paint([0.72, 0.72, 0.70], 0.2)?)?);
    let board = Surf::block(v(-2.2, 0.0, 0.0), v(2.2, 0.085, 0.014), 0.004);
    parts.push(board.with(stuff::glaze([0.72, 0.71, 0.67], 0.25, 713)?)?);
    let rng = Rng::new(5, 0xF100);
    let (meshes, copies) =
        crate::places::boards(&rng, 2, ([-2.2, 0.0], [2.2, 3.4]), 0.0, (0.13, 2.4, 0.02))?;
    parts.push(herd(meshes, copies, stuff::oak(0.45, 714)?)?);
    // Rest of the room: a window at the left, pale walls behind the viewer.
    let pale = |k| stuff::plaster([0.60, 0.58, 0.54], k);
    let mut rest = Surf::cuboid(v(2.2, 0.0, -0.1), v(2.3, high, 4.0));
    rest.add(Surf::cuboid(v(-2.3, high, -0.1), v(2.3, high + 0.1, 4.0)));
    rest.add(Surf::cuboid(v(-2.3, 0.0, 3.4), v(2.3, high, 3.5)));
    for (x0, x1) in [(-wide, -0.5 * wide), (0.5 * wide, wide)] {
        rest.add(Surf::cuboid(v(x0, 0.0, -0.1), v(x1, high, 0.0)));
    }
    parts.push(rest.with(pale(715)?)?);
    parts.push(super::kit::panel(
        v(-2.2, 1.45, 1.7),
        v(0.0, 0.0, -0.75),
        v(0.0, 0.75, 0.0),
        super::kit::white(cx.get("daylight")),
    )?);
    Ok(parts.into())
}

pub(super) const SOOTY_WALL: Phenomenon = Phenomenon {
    id: "sooty_wall",
    label: "暖房の上の壁につく煤",
    group: Group::Air,
    terms: &["PH-06-057"],
    about: "暖かい空気の中の細かい煤は、分子に熱い側から強く押されて冷たい壁へ流れつく（熱泳動）。壁の裏の柱やねじの所は冷えているので、そこだけ濃く縞や点になる。積もる量は熱泳動の速さ、煤の濃さ、年数の積で、暗さは黒い煤の吸収から計算する。外した額の跡は煤が届かず白い。暖房から昇る空気の温度の分布、柱とねじの冷え方は決まった形と代表値、流れの揺れは乱数",
    inputs: &[
        input("soot", "空気中の黒い煤", "µg/m³", 9.0, 0.0, 100.0),
        input("room", "部屋の気温", "°C", 21.0, 10.0, 30.0),
        input("radiator", "暖房の温度", "°C", 65.0, 25.0, 90.0),
        input("bridge", "柱の所の冷え", "K", 2.2, 0.0, 10.0),
        input("daylight", "窓の輝度", "cd/m²", 3500.0, 0.0, 30000.0),
        SEED,
    ],
    duration: Some(12.0 * 3.155_76e7),
    view: View::new([-0.35, 1.30, 3.05], [0.05, 1.16, 0.0], 42.0, Light::Void),
    build: sooty_wall,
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
