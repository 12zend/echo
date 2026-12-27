//! Things that change their colour and shape in the pan and on the board.

use std::f64::consts::{LN_2, PI};

use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Temperature, Time};
use echo_everyday::cooking::kinetics::{Arrhenius, FirstOrderReaction};
use echo_everyday::food::{
    BrowningParams, ChocolateKinetics, ChocolateState, chocolate_step, integrate_browning,
};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::grain::{Grain, Pattern};

use super::{RGB, ball, charted, ground, mix, over, put, smooth, text};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain, term};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
const ROOM: Light = Light::Bare(28.0, 190.0);

/// Reaction that is half done after `minutes` at `celsius`, with the activation energy `energy` (J/mol).
pub(super) fn law(minutes: f64, celsius: f64, energy: f64) -> Result<Arrhenius, String> {
    let k = LN_2 / (60.0 * minutes);
    Arrhenius::new(
        Quantity::new(k * (energy / (8.314_462_618 * (celsius + 273.15))).exp()),
        Quantity::new(energy),
    )
    .map_err(text)
}

/// Pan of the radius `r` with a flat bottom at `y = 4 mm`, a sloping wall of the height `h`, and a handle.
pub(super) fn pan(r: f64, h: f64, lean: f64) -> Surf {
    let mut s = Surf::lathe(
        &[
            (0.0, 0.0),
            (r - 0.002, 0.0),
            (r + 0.002, 0.003),
            (r + lean, h),
            (r + lean + 0.0005, h + 0.0012),
            (r + lean - 0.0015, h + 0.0016),
            (r + lean - 0.003, h),
            (r + 0.35 * lean - 0.003, 0.4 * h),
            (r - 0.001, 0.0075),
            (r - 0.004, 0.0052),
            (r - 0.009, 0.004),
            (0.0, 0.004),
        ],
        160,
    );
    let from = v(r + lean - 0.002, h - 0.006, 0.0);
    let grip: Vec<V> = (0..=24)
        .map(|i| {
            let q = f64::from(i) / 24.0;
            from + v(0.19 * q, 0.035 * (1.0 - (1.0 - q).powi(2)), 0.0)
        })
        .collect();
    let mut bar = Surf::tube(&grip, 24, |i| {
        let q = i as f64 / 24.0;
        0.0075 + 0.005 * smooth(0.25, 0.6, q) - 0.004 * smooth(0.9, 1.0, q)
    });
    bar.map(|p| v(p.x, h - 0.006 + 0.6 * (p.y - h + 0.006), p.z * 1.25));
    s.add(put(bar, 0.55, 0.0, v(0.0, 0.0, 0.0)));
    s
}

// ---------------------------------------------------------------- egg

/// Setting of egg white between a pan and the air: degree times depth (m) for a layer `deep`.
///
/// Terms: PH-27-001
fn set_white(deep: f64, seconds: f64, pan: f64) -> Result<f64, String> {
    // Ovotransferrin: half set after 10 minutes at 65 °C, 400 kJ/mol (unverified).
    let r = FirstOrderReaction::new(law(10.0, 65.0, 4.0e5)?, None);
    let n = 14usize;
    let dx = deep / n as f64;
    // Heat of the wet layer: water values of the diffusivity; heat lost to the air with evaporation.
    let (alpha, conductivity, loss) = (1.4e-7, 0.55, 40.0);
    // Heat from the pan crosses a film of oil and steam.
    let give = CONTACT * dx / conductivity;
    let dt = 0.3 * dx * dx / alpha;
    let dt = dt.min(0.5).min(seconds.max(1e-3));
    let mut t = vec![20.0f64; n];
    let mut set = vec![0.0f64; n];
    let steps = (seconds / dt).ceil() as usize;
    for _ in 0..steps {
        let old = t.clone();
        for i in 0..n {
            let below = if i == 0 {
                give * (pan - old[0])
            } else {
                old[i - 1] - old[i]
            };
            let above = if i + 1 == n {
                -loss * (old[i] - 20.0) * dx / conductivity
            } else {
                old[i + 1] - old[i]
            };
            // Boiling water keeps the wet foot from getting hotter.
            t[i] = (t[i] + alpha * dt / (dx * dx) * (below + above)).min(100.0);
            let k = r.rate(Temperature::new(t[i] + 273.15)).value();
            set[i] = 1.0 - (1.0 - set[i]) * (-k * dt).exp();
        }
    }
    Ok(set.iter().sum::<f64>() * dx)
}

/// Heat transfer between a hot pan and a wet layer on it, W m⁻² K⁻¹ (order of magnitude, unverified).
const CONTACT: f64 = 300.0;

/// Scattering of set egg white, 1/m (order of magnitude, unverified).
const WHITE: f64 = 2.6e3;

fn fried_egg(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xE66);
    let hot = cx.get("pan");
    let time = cx.time;
    let y0 = 0.004;
    let table: Vec<f64> = (0..=24)
        .map(|i| set_white(4e-4 + 3.2e-4 * f64::from(i), time, hot))
        .collect::<Result<_, _>>()?;
    let set = |deep: f64| {
        let x = ((deep - 4e-4) / 3.2e-4).clamp(0.0, 23.999);
        let i = x as usize;
        let m = table[i] + (table[i + 1] - table[i]) * (x - i as f64);
        m * (deep / 4e-4).min(1.0)
    };
    // The heat that enters above the boiling point dries the foot; the dry part browns.
    let dried = CONTACT * (hot - 100.0).max(0.0) * time / (1000.0 * 2.257e6);
    let brown = law(9.0, 150.0, 1.2e5)?
        .rate(Temperature::new(hot + 273.15))
        .value();
    let browned = |deep: f64| {
        let since = time * (1.0 - deep / dried.max(1e-9)).max(0.0);
        1.0 - (-brown * since).exp()
    };
    // White: a puddle of thin white with the thick white around the yolk; 33 ml in all.
    let yolk = v(0.006, 0.0, -0.004);
    let edge = |a: f64| {
        let q = v(a.cos(), 0.0, a.sin());
        0.052 * (1.0 + 0.20 * noise(seed, q * 1.3, 2) + 0.05 * noise(seed + 1, q * 7.0, 3))
    };
    let blisters: Vec<(f64, f64, f64)> = (0..70u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 3, k);
            let a = 2.0 * PI * u(0);
            let r = edge(a) * (0.55 + 0.45 * u(1).sqrt());
            (r * a.cos(), r * a.sin(), 0.0012 + 0.0042 * u(2).powi(2))
        })
        .collect();
    let cooked = (set(1.5e-3) / 1.5e-3).clamp(0.0, 1.0);
    let depth = |x: f64, z: f64| {
        let r = x.hypot(z);
        let s = (r / edge(z.atan2(x))).min(1.0);
        let d = (x - yolk.x).hypot(z - yolk.z);
        let rim = (1.0 - s.powi(6)).sqrt();
        let mut h = 0.0019 * rim
            + 0.0034 * (-(d / 0.030).powi(4)).exp()
            + 0.0042 * (-((d - 0.0165) / 0.0045).max(0.0)).exp();
        h += rim * 0.0006 * noise(seed + 2, v(x, 0.0, z) * 90.0, 3) * (0.4 + cooked);
        for (a, b, q) in &blisters {
            let e = ((x - a).powi(2) + (z - b).powi(2)) / (q * q);
            if e < 1.0 {
                h += cooked * 0.42 * q * (1.0 - e).powi(2);
            }
        }
        h.max(0.0) * (1.0 - s.powi(40))
    };
    let white = Surf::grid(520, 150, true, |u, w| {
        let a = -2.0 * PI * u;
        let r = edge(a) * w.powf(0.8);
        let (x, z) = (r * a.cos(), r * a.sin());
        v(x, y0 + 5e-5 + depth(x, z), z)
    });
    let at: Vec<[f64; 2]> = white
        .v
        .iter()
        .map(|p| {
            let deep = p.y - y0;
            let sd = WHITE * set(deep);
            [sd / (1.0 + sd), browned(deep)]
        })
        .collect();
    let chart = |a: f64, b: f64| {
        let sd = a / (1.0 - a).max(1e-3);
        std::array::from_fn(|k| {
            // Short waves are scattered more. Raw white is a little yellow.
            let layer = over([0.022, 0.020, 0.018][k], sd * (550.0 / RGB[k]).powf(1.2))
                * [0.93, 0.915, 0.86][k];
            layer * (-1.5 * b * (0.25 + ((560.0 - RGB[k]) / 90.0).exp())).exp()
        })
    };
    let skin = ground(
        0.05,
        0.02,
        1.37,
        grain(0.16, (0.05, 0.4), vec![fractal([0.008; 3], 3, 0.08, 402)]),
        vec![
            fractal([0.005; 3], 4, 1.1e-4, 403),
            fractal([0.0012; 3], 2, 1.2e-5, 404),
        ],
        401,
    );
    let mut parts = charted(white, &at, chart, |_| 0, vec![skin.made()?])?;
    // Yolk under its skin and a film of white.
    let dome = ball(
        yolk + v(0.0, y0 + 0.0045, 0.0),
        v(0.0172, 0.0112, 0.0168),
        60,
    );
    let film = WHITE * set(4e-4) / 4e-4 * 6.0e-5 * smooth(60.0, 200.0, time);
    let gold = Kit {
        tones: [[0.62, 0.24, 0.006], [0.86, 0.42, 0.018]]
            .map(|c| rgb::reflectance(std::array::from_fn(|k| over(c[k], film))))
            .to_vec(),
        tone: grain(0.6, (0.0, 1.0), vec![fractal([0.012; 3], 4, 0.5, 411)]),
        index: 1.37,
        alpha: grain(0.10, (0.04, 0.3), vec![fractal([0.006; 3], 3, 0.05, 412)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.009; 3], 3, 9.0e-5, 413)],
        )),
        through: 0.0,
        lying: false,
    };
    parts.push(dome.round(gold.made()?)?);
    // Seasoned iron with oil that gathers in drops.
    let iron = Kit {
        tones: vec![
            rgb::reflectance([0.012, 0.0115, 0.011]),
            rgb::reflectance([0.036, 0.032, 0.028]),
        ],
        tone: grain(0.35, (0.0, 1.0), vec![fractal([0.05; 3], 6, 0.5, 421)]),
        index: 1.5,
        alpha: grain(0.22, (0.05, 0.6), vec![fractal([0.035; 3], 5, 0.25, 422)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![
                fractal([0.0015; 3], 3, 2.0e-5, 423),
                fractal([0.02; 3], 3, 6.0e-5, 424),
            ],
        )),
        through: 0.0,
        lying: false,
    }
    .made()?;
    parts.push(pan(0.105, 0.038, 0.022).round(iron)?);
    let mut oil = Surf::default();
    for i in 0..420u32 {
        let u = |k| rng.uniform_f64(i, 5, k);
        let (a, r) = (2.0 * PI * u(0), 0.100 * u(1).sqrt());
        let size = 0.0005 + 0.0036 * u(2).powi(4);
        if r < edge(a) + size {
            continue;
        }
        let c = v(r * a.cos(), y0, r * a.sin());
        oil.add(ball(c, v(size, 0.28 * size, size * (0.8 + 0.4 * u(3))), 10));
    }
    parts.push(oil.round(stuff::glaze([0.030, 0.024, 0.014], 0.03, 425)?)?);
    Ok(parts.into())
}

pub(super) const FRIED_EGG: Phenomenon = Phenomenon {
    id: "fried_egg",
    label: "固まる目玉焼き",
    group: Group::Fire,
    terms: &["PH-27-001"],
    about: "フライパンの熱が白身を下から伝わり、65 °C あたりで急に固まって光を散らす。薄い縁は水が抜けて茶色くなる。白身の輪郭と気泡の場所は乱数。黄身の固まりは扱わない",
    inputs: &[
        input("pan", "フライパンの温度", "°C", 155.0, 60.0, 220.0),
        SEED,
    ],
    duration: Some(300.0),
    view: View::new([0.02, 0.17, 0.17], [0.004, 0.006, 0.004], 34.0, ROOM),
    build: fried_egg,
};

// ---------------------------------------------------------------- caramel

/// Sugar at a place whose pan ends at `goal` °C: share that has melted and degree of browning.
///
/// Terms: PH-27-005
fn cook_sugar(goal: f64, seconds: f64) -> Result<(f64, f64), String> {
    // Sugar turns liquid while it decomposes, so its melting takes time: half after 40 s at 186 °C,
    // 250 kJ/mol. Colour: half after 10 minutes at 170 °C, 150 kJ/mol (both unverified).
    let melt = FirstOrderReaction::new(law(0.67, 186.0, 2.5e5)?, None);
    let tan = FirstOrderReaction::new(law(10.0, 170.0, 1.5e5)?, None);
    let warm =
        move |t: Time| Temperature::new(293.15 + (goal - 20.0) * (1.0 - (-t.value() / 90.0).exp()));
    let end = Time::new(seconds.max(1e-3));
    Ok((
        melt.integrate(Quantity::new(0.0), end, 200, warm)
            .map_err(text)?
            .value(),
        tan.integrate(Quantity::new(0.0), end, 200, warm)
            .map_err(text)?
            .value(),
    ))
}

fn caramel(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let hot = cx.get("pan");
    let r0 = 0.0835;
    let y0 = 0.004;
    let table: Vec<(f64, f64)> = (0..=40)
        .map(|i| cook_sugar(hot - 20.0 + f64::from(i), cx.time))
        .collect::<Result<_, _>>()?;
    // The ring of a gas flame, off centre, heats one part of the pan more.
    let state = |x: f64, z: f64| {
        let r = (x + 0.008).hypot(z - 0.005);
        let off = 11.0 * (-((r - 0.050) / 0.024).powi(2)).exp() - 6.0
            + 9.0 * noise(seed, v(x, 0.0, z) * 22.0, 3);
        let q = (off + 20.0).clamp(0.0, 39.999);
        let i = q as usize;
        let f = q - i as f64;
        let (a, b) = (table[i], table[i + 1]);
        (a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)
    };
    let sugar = cx.get("sugar") * 1e-3;
    // Even layer of the syrup, 1550 kg/m³ (unverified); the heap of crystals holds half as much again of air.
    let deep = sugar / (1550.0 * PI * r0 * r0);
    let rng = Rng::new(seed, 0xCA4A);
    let foam: Vec<(f64, f64, f64)> = (0..900u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let a = 2.0 * PI * u(0);
            let r = r0 * u(1).sqrt();
            (r * a.cos(), r * a.sin(), 0.0004 + 0.0022 * u(2).powi(4))
        })
        .collect();
    let cell = 0.006;
    let mut near: std::collections::HashMap<(i32, i32), Vec<usize>> =
        std::collections::HashMap::new();
    for (i, f) in foam.iter().enumerate() {
        for a in -1..=1 {
            for b in -1..=1 {
                let key = (
                    (f.0 / cell).floor() as i32 + a,
                    (f.1 / cell).floor() as i32 + b,
                );
                near.entry(key).or_default().push(i);
            }
        }
    }
    let layer = Surf::grid(720, 230, true, |u, w| {
        let a = -2.0 * PI * u;
        let r = r0 * w.powf(0.7);
        let (x, z) = (r * a.cos(), r * a.sin());
        let p = v(x, 0.0, z);
        let (melted, brown) = state(x, z);
        let solid = 1.0 - smooth(0.35, 0.9, melted);
        let heap =
            0.004 + 0.0075 * (-(r / 0.045).powi(2)).exp() + 0.0022 * noise(seed + 3, p * 55.0, 3);
        let mut h = deep + solid * (heap + 0.0009 * noise(seed + 4, p * 1300.0, 2));
        // Steam and gases of the reaction leave as bubbles.
        let busy = smooth(0.005, 0.08, brown) * (1.0 - solid);
        for &i in near
            .get(&((x / cell).floor() as i32, (z / cell).floor() as i32))
            .into_iter()
            .flatten()
        {
            let f = foam[i];
            let e = ((x - f.0).powi(2) + (z - f.1).powi(2)) / (f.2 * f.2);
            if e < 1.0 {
                h += busy * 0.7 * f.2 * (1.0 - e).sqrt();
            }
        }
        v(x, y0 + h, z)
    });
    let at: Vec<[f64; 2]> = layer
        .v
        .iter()
        .map(|p| {
            let (m, b) = state(p.x, p.z);
            [b.sqrt(), smooth(0.35, 0.9, m)]
        })
        .collect();
    let chart = move |b: f64, melted: f64| {
        std::array::from_fn(|k| {
            // Absorption of the brown grows towards the blue; the light crosses the layer twice.
            let own = 240.0 * b * b * ((560.0 - RGB[k]) / 60.0).exp();
            let syrup = 0.62 * (-2.0 * own * deep).exp();
            let wet = 1.0 - 0.35 * smooth(0.1, 0.7, melted);
            let crystals = 0.92 * wet * (-0.10 * own * deep).exp();
            let m = smooth(0.45, 0.8, melted);
            crystals * (1.0 - m) + syrup * m
        })
    };
    let liquid: Vec<bool> = at.iter().map(|a| a[1] > 0.6).collect();
    let syrup = ground(
        0.03,
        0.03,
        1.5,
        Grain::even(0.035),
        vec![fractal([0.012; 3], 3, 5.0e-5, 432)],
        431,
    );
    let crystals = ground(
        0.12,
        0.002,
        1.4,
        Grain::even(0.45),
        vec![term(Pattern::Grains, 0.0006, 2.2e-4, 434)],
        433,
    );
    let mut parts = charted(
        layer,
        &at,
        chart,
        |i| usize::from(liquid[i]),
        vec![crystals.made()?, syrup.made()?],
    )?;
    parts.push(pan(0.084, 0.055, 0.006).round(metal("Cr", 0.13)?)?);
    // Wooden spoon that leans on the rim.
    let path: Vec<V> = (0..=30)
        .map(|i| {
            let q = f64::from(i) / 30.0;
            v(-0.045, 0.014, 0.012) + v(-0.20, 0.135, -0.075) * q
        })
        .collect();
    let mut spoon = Surf::tube(&path, 20, |i| 0.0052 + 0.0012 * (i as f64 / 30.0));
    spoon.add(put(
        ball(v(0.0, 0.0, 0.0), v(0.030, 0.0055, 0.021), 24),
        -0.36,
        0.0,
        v(-0.030, 0.0125, 0.017),
    ));
    parts.push(spoon.round(stuff::pine(0.1, 436)?)?);
    Ok(parts.into())
}

pub(super) const CARAMEL: Phenomenon = Phenomenon {
    id: "caramel",
    label: "鍋で焦げていく砂糖（カラメル）",
    group: Group::Fire,
    terms: &["PH-27-005"],
    about: "熱い所から砂糖が融け、分解と重合で褐色になる。色は反応の進みと層の厚さから計算する（青いほどよく吸う）。温度のむらは決まった輪と乱数、泡の場所は乱数",
    inputs: &[
        input("pan", "鍋の底の温度", "°C", 176.0, 120.0, 215.0),
        input("sugar", "砂糖", "g", 120.0, 20.0, 300.0),
        SEED,
    ],
    duration: Some(720.0),
    view: View::new([0.02, 0.24, 0.20], [-0.004, 0.012, 0.002], 38.0, ROOM),
    build: caramel,
};

// ---------------------------------------------------------------- apple

/// Outline of an apple about its stem: distance from the axis and height, for `q` from 0 (stem) to 1.
fn apple(q: f64) -> (f64, f64) {
    let (s, c) = (PI * q).sin_cos();
    let size = 0.039;
    let dip = if c > 0.0 { 0.36 } else { 0.22 };
    (
        size * s * (1.0 + 0.07 * c),
        size * 0.90 * c * (1.0 - dip * (-(s / 0.33).powi(2)).exp()),
    )
}

/// Browning of the cut face after `seconds` for an enzyme `active` times as fast as usual: mean over
/// the outer half millimetre, where the light turns round.
///
/// Terms: PH-27-006
fn browned(seconds: f64, active: f64) -> Result<f64, String> {
    if seconds <= 0.0 {
        return Ok(0.0);
    }
    let p = BrowningParams {
        oxygen_diffusivity: 2.0e-9,
        depth: Length::new(2.0e-3),
        oxygen_surface: 0.26,
        substrate_initial: 20.0,
        km_oxygen: 0.05,
        enzyme_rate: 5.0e-3 * active,
        inactivation_rate: 1.0e-4,
    };
    let steps = (seconds / 0.3).ceil() as usize;
    let b = integrate_browning(&p, Time::new(seconds), steps).map_err(text)?;
    let (mut sum, mut n) = (0.0, 0.0);
    for (x, b) in b.depth.iter().zip(&b.browning) {
        if *x < 5.0e-4 {
            sum += b;
            n += 1.0;
        }
    }
    Ok(sum / f64::max(n, 1.0))
}

fn cut_apple(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let outline: Vec<(f64, f64)> = (0..=200).map(|i| apple(f64::from(i) / 200.0)).collect();
    // Closed outline of the face: down the right side and up the left one.
    let mut rim: Vec<(f64, f64)> = outline.clone();
    rim.extend(outline.iter().rev().skip(1).map(|p| (-p.0, p.1)));
    rim.pop();
    let n = rim.len();
    // Seeds lie in two chambers beside the axis.
    let chamber = |x: f64, y: f64| {
        let (a, b) = ((x.abs() - 0.0052) / 0.0040, (y + 0.001) / 0.0098);
        // Pointed at both ends.
        a.abs() + b * b
    };
    let halves = [
        (0.0, 1.0, v(-0.046, 0.0, 0.0), -0.18),
        (1.0, cx.get("lemon"), v(0.054, 0.0, 0.012), -0.50),
    ];
    let mut parts: Vec<Primitive> = Vec::new();
    for (k, lemon, at, turn) in halves {
        let table: Vec<f64> = (0..=10)
            .map(|i| browned(cx.time, lemon * 0.2 * f64::from(i) + 1e-6))
            .collect::<Result<_, _>>()?;
        let place = |s: Surf| put(s, turn, -0.85, at + v(0.0, 0.0205, 0.0));
        let face = Surf::grid(n, 170, true, |u, w| {
            let (x, y) = rim[(u * n as f64).round() as usize % n];
            let (x, y) = (x * w, y * w);
            let c = chamber(x, y);
            let mut z = -0.0045 * (1.0 - c).max(0.0).sqrt();
            z += 6.0e-5 * noise(seed + 20 + k as u64, v(x, y, 0.0) * 600.0, 3);
            // The knife rounds the edge over a hair.
            z -= 0.0005 * w.powi(60);
            v(x, y, z)
        });
        let values: Vec<[f64; 2]> = face
            .v
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let w = (i / n) as f64 / 170.0;
                let q = v(p.x, p.y, k);
                // More enzyme lies in the bundles around the core and under the skin.
                let line =
                    (-((w - 0.50 - 0.05 * noise(seed + 5, q * 90.0, 2)) / 0.022).powi(2)).exp();
                let core = smooth(1.9, 1.0, chamber(p.x, p.y));
                let a = 0.85 + 0.55 * noise(seed + 6, q * 130.0, 4) + 0.7 * line + 0.5 * core;
                let t = (a / 0.2).clamp(0.0, 9.999);
                let i = t as usize;
                let b = table[i] + (table[i + 1] - table[i]) * (t - i as f64);
                let green = 0.35 * line + 0.9 * smooth(0.955, 0.995, w) + 0.25 * core;
                [b, green]
            })
            .collect();
        let chart = |b: f64, green: f64| {
            let flesh = mix([0.84, 0.77, 0.55], [0.60, 0.62, 0.27], green);
            // Pigments like melanin swallow more towards the blue.
            std::array::from_fn(|k| flesh[k] * 10f64.powf(-0.78 * b * (450.0 / RGB[k]).powf(3.5)))
        };
        let wet = ground(
            0.07,
            0.012,
            1.35,
            grain(0.42, (0.2, 0.7), vec![fractal([0.004; 3], 4, 0.2, 442)]),
            vec![fractal([0.0011; 3], 3, 6.0e-5, 443)],
            441,
        );
        parts.extend(charted(
            place(face),
            &values,
            chart,
            |_| 0,
            vec![wet.made()?],
        )?);
        // Skin of the back half.
        let back = Surf::grid(150, 200, false, |u, w| {
            let (r, y) = outline[(w * 200.0).round() as usize];
            let a = PI + PI * u;
            let bulge = 1.0 + 0.018 * (5.0 * a).cos();
            let edge = (a.sin().abs() / 0.2).min(1.0);
            let r = r * (1.0 + (bulge - 1.0) * edge);
            v(r * a.cos(), y, r * a.sin())
        });
        let mut back = place(back);
        // Outwards.
        back.t.iter_mut().for_each(|t| t.swap(1, 2));
        parts.push(back.round(skin()?)?);
        let mut seeds = Surf::default();
        for side in [-1.0, 1.0] {
            seeds.add(put(
                ball(v(0.0, 0.0, 0.0), v(0.0022, 0.0042, 0.0015), 18),
                0.0,
                0.0,
                v(side * 0.0050, -0.0015, -0.0028),
            ));
        }
        parts.push(place(seeds).round(stuff::glaze([0.075, 0.030, 0.012], 0.22, 445)?)?);
        let top = outline[0].1;
        let stem: Vec<V> = (0..=12)
            .map(|i| {
                let q = f64::from(i) / 12.0;
                v(0.0035 * q * q, top - 0.003 + 0.021 * q, -0.0012 - 0.002 * q)
            })
            .collect();
        if k == 0.0 {
            parts.push(
                place(Surf::tube(&stem, 12, |i| {
                    0.0011 + 0.0007 * smooth(8.0, 12.0, i as f64)
                }))
                .round(stuff::bark(446)?)?,
            );
        }
    }
    let board = Surf::block(v(-0.16, 0.0, -0.10), v(0.16, 0.018, 0.085), 0.003);
    for p in &mut parts {
        *p = lifted(p, 0.018)?;
    }
    parts.push(board.with(stuff::pine(0.12, 447)?)?);
    Ok(parts.into())
}

fn lifted(p: &Primitive, by: f64) -> Result<Primitive, String> {
    let at = crate::Placement {
        position: v(0.0, by, 0.0),
        ..crate::Placement::default()
    };
    let moved = Parts::from(vec![p.clone()]).placed(&at)?;
    moved.primitives.into_iter().next().ok_or("empty".into())
}

/// Red skin with streaks and pale dots.
fn skin() -> Result<echo_light::integrator::Material, String> {
    Kit {
        tones: [
            [0.55, 0.46, 0.12],
            [0.42, 0.075, 0.028],
            [0.25, 0.018, 0.016],
        ]
        .map(rgb::reflectance)
        .to_vec(),
        tone: grain(
            0.55,
            (0.0, 1.0),
            vec![
                fractal([0.0022, 0.03, 0.0022], 3, 0.4, 451),
                fractal([0.03; 3], 3, 0.45, 452),
            ],
        ),
        index: 1.46,
        alpha: grain(0.16, (0.06, 0.4), vec![fractal([0.01; 3], 3, 0.08, 453)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.004; 3], 3, 3.0e-5, 454)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) const CUT_APPLE: Phenomenon = Phenomenon {
    id: "cut_apple",
    label: "切り口が茶色くなるリンゴ",
    group: Group::Life,
    terms: &["PH-27-006"],
    about: "切り口から酸素がしみ込み、酵素がポリフェノールを褐色に変える（拡散と反応の式）。左はそのまま、右はレモン汁で酵素を遅くした半分。切り口の形は決まった形、酵素の濃淡は乱数",
    inputs: &[
        input(
            "lemon",
            "レモン汁を付けた側の酵素の速さ",
            "倍",
            0.08,
            0.0,
            1.0,
        ),
        SEED,
    ],
    duration: Some(5400.0),
    view: View::new([0.0, 0.20, 0.22], [0.0, 0.036, 0.0], 36.0, ROOM),
    build: cut_apple,
};

// ---------------------------------------------------------------- chocolate

/// Chocolate after a course of `(seconds, °C)`.
///
/// Terms: PH-27-011, PH-11-057
fn chocolate(start: ChocolateState, course: &[(f64, f64)]) -> Result<ChocolateState, String> {
    let mut s = start;
    // On the first day nothing has passed yet.
    for &(seconds, celsius) in course.iter().filter(|c| c.0 > 0.0) {
        let n = (seconds / 600.0).ceil().max(1.0);
        // Half of form V turns into VI in 3 weeks at 30 °C, 200 kJ/mol (unverified). The model has a factor
        // of its own for the distance from the melting point of VI, 36.5 °C, which is taken out again.
        let rate = law(3.0 * 7.0 * 24.0 * 60.0, 30.0, 2.0e5)?
            .rate(Temperature::new(celsius + 273.15))
            .value();
        let k = ChocolateKinetics {
            transition_rate: rate * ((36.5 - celsius) / 20.0).max(0.0).exp(),
            ..ChocolateKinetics::default()
        };
        for _ in 0..n as usize {
            s = chocolate_step(
                &s,
                Temperature::new(celsius + 273.15),
                Time::new(seconds / n),
                &k,
            )
            .map_err(text)?;
        }
    }
    Ok(s)
}

fn chocolate_bloom(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let weeks = cx.time / (7.0 * 86_400.0);
    let day = 86_400.0;
    // The good bar was tempered to form V and kept cool. The other one was left in a warm place.
    let good = ChocolateState {
        liquid: 0.0,
        forms: [0.0, 0.0, 0.0, 0.05, 0.95, 0.0],
    };
    let cool = chocolate(good, &[(weeks * 7.0 * day, 16.0)])?;
    let mut course = Vec::new();
    for _ in 0..(weeks * 7.0).round() as usize {
        course.extend([(0.35 * day, cx.get("warm")), (0.65 * day, 22.0)]);
    }
    let warm = chocolate(good, &course)?;
    let mut parts = Vec::new();
    let (px, pz, gap) = (0.0245, 0.0215, 0.0022);
    let (nx, nz) = (3, 5);
    let (w, d) = (px * nx as f64, pz * nz as f64);
    for (k, state, at, turn) in [
        (0u64, cool, v(-0.048, 0.0, 0.0), 0.10),
        (1, warm, v(0.050, 0.0, 0.004), -0.16),
    ] {
        // Fat that melted out of the network comes to the surface and freezes there as form VI needles.
        let share = state.forms[5].clamp(0.0, 1.0);
        let slab = Surf::grid(330, 470, false, |a, b| {
            // The last cells of the grid go down the side.
            let edge = |t: f64| (t * 1.03 - 0.015).clamp(0.0, 1.0);
            let (x, z) = ((edge(a) - 0.5) * w, (0.5 - edge(b)) * d);
            let side = a <= 0.013 || b <= 0.013 || a >= 0.987 || b >= 0.987;
            let near = |x: f64, p: f64, n: i32| {
                let q = (x / p + 0.5 * f64::from(n)).rem_euclid(1.0);
                q.min(1.0 - q) * p
            };
            let m = near(x, px, nx).min(near(z, pz, nz));
            let up = smooth(0.0, gap, m - 0.0004);
            let y = if side {
                0.0
            } else {
                0.0042 + 0.0040 * up + 5.0e-5 * noise(seed + k, v(x, 0.0, z) * 120.0, 3)
            };
            v(x, y, z)
        });
        let values: Vec<[f64; 2]> = slab
            .v
            .iter()
            .map(|p| {
                let q = v(p.x, 0.3 * k as f64, p.z);
                let n = 0.5
                    + 0.62 * noise(seed + 7, q * 95.0, 5)
                    + 0.35 * noise(seed + 8, q * 900.0, 3);
                // The mean over the noise follows the share.
                [smooth(1.0 - 1.35 * share, 1.75 - 1.35 * share, n), 0.0]
            })
            .collect();
        // Needles of fat scatter white; a layer of some 10 µm at 2·10⁵ 1/m (unverified).
        let chart = |a: f64, _: f64| {
            let c = [0.062, 0.030, 0.0165];
            std::array::from_fn(|k| 0.80 * over(c[k] / 0.80, 0.85 * a) * [1.0, 0.95, 0.88][k])
        };
        let alpha = 0.17 + 0.5 * share.sqrt();
        let m = ground(
            0.10,
            0.02,
            1.5,
            grain(alpha, (0.1, 0.8), vec![fractal([0.012; 3], 4, 0.06, 462)]),
            vec![
                fractal([0.010; 3], 3, 3.0e-5, 463),
                fractal([0.0009; 3], 2, 3.0e-6 + 1.6e-5 * share, 464),
            ],
            461,
        );
        parts.extend(charted(
            put(slab, turn, 0.0, at),
            &values,
            chart,
            |_| 0,
            vec![m.made()?],
        )?);
    }
    // Foil under both.
    let foil = Surf::heights((0.115, 0.078), (260, 180), |x, z| {
        let p = v(x, 0.0, z);
        let fold = |s: u64, a: f64| (noise(seed + s, p * a, 2)).abs();
        let away = smooth(0.055, 0.075, z.abs()) + smooth(0.085, 0.11, x.abs());
        0.0004 + 0.0011 * (1.0 - fold(31, 60.0)) * (0.10 + away) * 1.6
    });
    let mut foil = foil;
    foil.map(|p| p - v(0.0, 0.0011, 0.0) * (1.0 - smooth(0.05, 0.07, p.z.abs())));
    foil.map(|p| v(p.x, p.y.max(1e-4), p.z));
    parts.push(foil.round(metal("Al", 0.3)?)?);
    Ok(parts.into())
}

pub(super) const CHOCOLATE_BLOOM: Phenomenon = Phenomenon {
    id: "chocolate_bloom",
    label: "白くなったチョコレート",
    group: Group::Matter,
    terms: &["PH-27-011", "PH-11-057"],
    about: "左は涼しい所、右は昼に暖まる所に置いた板。油脂の結晶が V 型から VI 型へ移り、表面に出た針が光を散らして白くつやが消える。まだらの模様は乱数、白さの係数は未照合",
    inputs: &[
        input("warm", "暖かい所の昼の温度", "°C", 30.0, 10.0, 34.5),
        SEED,
    ],
    duration: Some(16.0 * 7.0 * 86_400.0),
    view: View::new([0.02, 0.21, 0.19], [0.0, 0.0, 0.004], 36.0, ROOM),
    build: chocolate_bloom,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Half of the white is set after ten minutes at 65 °C, nearly nothing at 55 °C (Arrhenius by hand), and
    /// a thin layer sets before a thick one.
    #[test]
    fn egg_white_sets_near_65_degrees() {
        let k = law(10.0, 65.0, 4.0e5).unwrap();
        let done = |c: f64| 1.0 - (-k.rate(Temperature::new(c + 273.15)).value() * 600.0).exp();
        assert!((done(65.0) - 0.5).abs() < 1e-6);
        let slower = (4.0e5f64 / 8.314_462_618 * (1.0 / 328.15 - 1.0 / 338.15)).exp();
        assert!((done(55.0) - (1.0 - 0.5f64.powf(1.0 / slower))).abs() < 1e-6);
        let share = |deep: f64| set_white(deep, 15.0, 155.0).unwrap() / deep;
        assert!(
            share(1e-3) > 0.9 && share(6e-3) < 0.6,
            "{} {}",
            share(1e-3),
            share(6e-3)
        );
        assert_eq!(set_white(2e-3, 200.0, 40.0).unwrap().max(1e-6), 1e-6);
    }

    /// The surface is hotter than the melting of sugar at 186 °C long before it is at 150 °C.
    #[test]
    fn sugar_melts_before_it_burns() {
        let (melted, brown) = cook_sugar(186.0, 600.0).unwrap();
        assert!(melted > 0.95 && brown > 0.3, "{melted} {brown}");
        let (cool, pale) = cook_sugar(140.0, 600.0).unwrap();
        assert!(cool < 0.05 && pale < 0.1, "{cool} {pale}");
    }

    /// Without the limit of oxygen the substrate dies away at `E f(O₂)`; the model must stay below that.
    #[test]
    fn a_cut_apple_browns_no_faster_than_its_enzyme() {
        let (t, rate) = (1800.0, 5.0e-3 * 0.26 / 0.31);
        let most = 1.0 - (-rate * (1.0 - (-1.0e-4f64 * t).exp()) / 1.0e-4).exp();
        let b = browned(t, 1.0).unwrap();
        assert!(b > 0.05 && b <= most + 1e-6, "{b} {most}");
        let slow = browned(t, 0.08).unwrap();
        assert!(slow < 0.6 * b, "{slow} {b}");
    }

    /// Three weeks at 30 °C turn half of form V into form VI; in the cool nearly nothing happens.
    #[test]
    fn warm_chocolate_blooms() {
        let good = ChocolateState {
            liquid: 0.0,
            forms: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        };
        let weeks = 3.0 * 7.0 * 86_400.0;
        let warm = chocolate(good, &[(weeks, 30.0)]).unwrap();
        assert!((warm.forms[5] - 0.5).abs() < 0.01, "{:?}", warm.forms);
        let cool = chocolate(good, &[(weeks, 16.0)]).unwrap();
        assert!(cool.forms[5] < 0.02);
        assert!((warm.total() - 1.0).abs() < 1e-9);
    }
}
