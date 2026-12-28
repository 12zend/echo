//! Leaves in a cup of tea that was stirred: the slow water at the bottom carries them to the middle.
//!
//! Terms: PH-05-071

use std::f64::consts::PI;

use echo_atmos::air::Obstacle;
use echo_core::rng::Rng;
use echo_light::volume::MediumSpec;

use crate::air::{Setup, open_water};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{clear, metal};
use crate::{Cx, Parts, flat, rgb, stuff};

/// Kinematic viscosity of water at 70 °C, m²/s (IAPWS, rounded).
const NU: f64 = 4.13e-7;
/// Radius of the flat part of the bottom, and of the cup at the level of the tea, m.
const FLOOR: f64 = 0.0225;
const WALL: f64 = 0.0392;
/// Depth of the tea and height of its bottom above the table, m.
const DEEP: f64 = 0.046;
const FOOT: f64 = 0.0135;

/// Spin of the tea (rad/s) `t` seconds after it was stirred up to `start`. The layer at the bottom, about
/// `√(ν/Ω)` thick, pumps the water through itself and slows all of it: `Ω = Ω₀ / (1 + t/τ)²` with
/// `τ = 2 H / (0.886 √(ν Ω₀))` for the turning of the whole over a floor at rest, whose upflow is
/// `1.35/1.52` of `√(ν Ω)` (Bödewadt; the numbers are from memory, unverified).
pub(super) fn spin(start: f64, t: f64) -> f64 {
    start / (1.0 + t / slowing(start)).powi(2)
}

pub(super) fn slowing(start: f64) -> f64 {
    2.0 * DEEP / (0.886 * (NU * start).sqrt())
}

/// Speed of the water at which a wet leaf begins to slip over the glaze: drag on its edge `½ ρ C u² h`
/// against the friction of its weight under water `μ Δρ g h' ` of the same thickness (`C = 1`, `μ = 0.4`
/// and the excess of 5 % in density are unverified).
fn slip(g: f64, thick: f64) -> f64 {
    (2.0 * 0.4 * 0.05 * g * thick).sqrt()
}

/// Distance from the middle of a leaf that lay at `r` when the stirring ended. Near the floor the water runs
/// inwards at about a third of the speed `Ω r` of the turning, because the pressure of the turning water
/// above pushes it and it turns too slowly itself to resist.
pub(super) fn carried(r: f64, start: f64, seconds: f64, thick: f64, g: f64) -> f64 {
    let dt = 0.02;
    let stop = slip(g, thick);
    let mut r = r;
    for k in 0..(seconds / dt) as u32 {
        let u = spin(start, f64::from(k) * dt) * r;
        if u < stop {
            break;
        }
        // A leaf slides at a part of the speed of the water that is above its threshold.
        r -= dt * 0.33 * (u - stop);
    }
    r
}

/// Profile of the cup from the middle of its foot, up outside, over the rim and down inside.
fn cup() -> [Vec<(f64, f64)>; 2] {
    let inner = |t: f64| {
        // From the flat bottom round into the wall that opens a little to the rim.
        let a = (t * 1.35).min(1.0) * 0.5 * PI;
        let y = 0.021 * (1.0 - a.cos()) + 0.0415 * (t - 0.74).max(0.0) / 0.26;
        let r = FLOOR + 0.0145 * a.sin() + 0.0052 * (t - 0.74).max(0.0) / 0.26;
        (r, FOOT + y)
    };
    let inside: Vec<(f64, f64)> = (0..=60).map(|k| inner(f64::from(k) / 60.0)).collect();
    let wall = 0.0030;
    let mut line = vec![
        (0.0, 0.0095),
        (0.0195, 0.0095),
        (0.0200, 0.0062),
        (0.0225, 0.0060),
        (0.0236, 0.0075),
        (0.0240, 0.0105),
    ];
    line.extend(
        inside
            .iter()
            .skip(6)
            .map(|p| (p.0 + wall, p.1 - 0.0016 * (1.0 - (p.1 - FOOT) / 0.0625))),
    );
    let (r, y) = inside[60];
    for k in 0..=8 {
        let (s, c) = (PI * f64::from(k) / 8.0).sin_cos();
        line.push((r + 0.5 * wall * (1.0 + c), y + 0.5 * wall * s));
    }
    line.extend(inside.iter().rev().copied());
    line.push((0.0, FOOT));
    [line, inside]
}

/// Rolled leaf that lies along `x`, partly open, about `long` metres.
fn leaf(rng: &Rng, i: u32, long: f64, wide: f64) -> Surf {
    let u = |k| rng.uniform_f64(i, 7, k);
    let roll = 0.6 + 3.4 * u(0);
    let bow = 1.6 * (u(1) - 0.5);
    let twist = 1.8 * (u(2) - 0.5);
    let seed = 7600 + u64::from(i);
    let sheet = |side: f64| {
        Surf::grid(16, 7, false, move |a, b| {
            let t = 2.0 * a - 1.0;
            let ragged = 1.0 + 0.35 * noise(seed, v(3.0 * a, 4.0 * b.round(), 0.0), 2);
            let w = wide * (1.0 - t.abs().powf(2.6)).max(0.03) * ragged;
            // Rolled across its width into a scroll.
            let phi = roll * (b - 0.5);
            let rho = w / roll;
            let (s, c) = (phi + twist * t).sin_cos();
            let bend = bow * t;
            let x = 0.5 * long * t * (1.0 - 0.12 * bend * bend);
            let z = 0.22 * long * bend * t + rho * s;
            let y = rho * (1.0 - c)
                + 0.00010 * noise(seed + 1, v(5.0 * a, 3.0 * b, 0.0), 2)
                + side * 0.00006;
            v(x, y, z)
        })
    };
    let mut s = sheet(-1.0);
    let mut back = sheet(1.0);
    back.t.iter_mut().for_each(|t| t.swap(1, 2));
    s.add(back);
    s
}

/// Turned about `y` by `a` and moved.
fn put(mut s: Surf, a: f64, to: V) -> Surf {
    let (sin, cos) = a.sin_cos();
    s.map(|p| v(p.x * cos + p.z * sin, p.y, p.z * cos - p.x * sin) + to);
    s
}

/// Tea spoon, its bowl at the origin and the handle along `−x`.
fn spoon() -> Surf {
    let outline = |s: f64| -> (f64, f64, f64) {
        // Half width, height of the middle line, depth of the bowl, along the length `s` in m.
        if s < 0.046 {
            let t = s / 0.046;
            let w = 0.0148 * (1.0 - (2.0 * t - 0.92).abs().powf(2.3)).max(0.0).sqrt();
            (
                w.max(0.0030 * (t - 0.5).max(0.0) * 2.0),
                0.0022,
                0.0062 * (w / 0.0148).powi(2),
            )
        } else {
            let t = (s - 0.046) / 0.089;
            let neck = 0.0022 + 0.0042 * t.powf(1.6);
            let end = (1.0 - ((t - 0.93) / 0.07).max(0.0).powi(2)).max(0.0).sqrt();
            (neck * end, 0.0022 + 0.012 * (PI * t * 0.8).sin(), -0.0006)
        }
    };
    let face = |under: f64| {
        Surf::grid(120, 14, false, move |a, b| {
            let s = 0.135 * a;
            let (w, mid, deep) = outline(s);
            let q = 2.0 * b - 1.0;
            let thick = 0.0011 * (1.0 - q.abs().powi(6));
            v(
                0.023 - s,
                0.0045 + mid - deep * (1.0 - q * q) - under * thick,
                q * w,
            )
        })
    };
    let mut s = face(0.0);
    let mut low = face(1.0);
    low.t.iter_mut().for_each(|t| t.swap(1, 2));
    s.add(low);
    s
}

pub(super) fn tea_leaves(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let rng = Rng::new(cx.count("seed") as u64, 0x5071);
    let start = 2.0 * PI * cx.get("turns");
    let seconds = cx.get("seconds") + cx.time;
    let [line, inside] = cup();
    let mut china = Surf::lathe(&line, 160);
    // Ear of the cup.
    let ear: Vec<V> = (0..=40)
        .map(|k| {
            let a = PI * (0.60 - 1.18 * f64::from(k) / 40.0);
            v(
                -0.0405 - 0.0195 * a.cos().max(-0.55),
                0.046 + 0.0175 * a.sin(),
                0.0,
            )
        })
        .collect();
    let mut handle = Surf::tube(&ear, 20, |k| {
        0.0026 + 0.0012 * (2.0 * k as f64 / 40.0 - 1.0).powi(2)
    });
    handle.map(|p| v(p.x, p.y, 1.7 * p.z));
    china.add(put(handle, 0.45, v(0.0, 0.0, 0.0)));
    let saucer = [
        (0.0, 0.0012),
        (0.026, 0.0012),
        (0.027, 0.0),
        (0.030, 0.0),
        (0.031, 0.0020),
        (0.045, 0.0050),
        (0.062, 0.0115),
        (0.0735, 0.0158),
        (0.0752, 0.0170),
        (0.0748, 0.0182),
        (0.0730, 0.0181),
        (0.061, 0.0140),
        (0.044, 0.0075),
        (0.032, 0.0052),
        (0.0275, 0.0050),
        (0.0262, 0.0058),
        (0.0, 0.0058),
    ];
    china.add(Surf::lathe(&saucer, 180));
    let mut out = vec![china.round(stuff::glaze([0.80, 0.775, 0.72], 0.03, 7510)?)?];

    // Tea: it turns as a whole, so its face is a shallow bowl, and it climbs the wall by its surface tension
    // (capillary length 2.6 mm; contact angle of some 20°).
    let omega = spin(start, seconds);
    let level = FOOT + DEEP;
    let climb = 0.0026 * (2.0 * (1.0 - 20f64.to_radians().sin())).sqrt();
    let face = |r: f64| {
        level
            + omega * omega / (2.0 * g) * (r * r - 0.5 * WALL * WALL)
            + climb * (-(WALL - r).max(0.0) / 0.0026).exp()
    };
    // The body of the tea reaches into the china, so that no air lies between.
    let mut body: Vec<(f64, f64)> = vec![(0.0, FOOT - 0.0005)];
    body.extend(
        inside
            .iter()
            .filter(|p| p.1 < level - 0.001)
            .map(|p| (p.0 + 0.0008, p.1 - 0.0005)),
    );
    body.push((WALL + 0.0012, face(WALL)));
    let rings = 50;
    body.extend((0..=rings).map(|k| {
        let q = f64::from(k) / f64::from(rings);
        let r = WALL * (1.0 - q * q * (0.4 + 0.6 * q));
        (r, face(r))
    }));
    let last = body.len() - 1;
    body[last].0 = 0.0;
    // Absorption of a strong black tea falls smoothly from the violet to the red (shape after spectra of
    // tea, level by eye; unverified).
    let strong = cx.get("strength");
    let medium = MediumSpec::new(
        rgb::sampled(move |l| strong * (-(l.value() * 1e9 - 450.0) / 52.0).exp()),
        flat(0.0),
        0.8,
    )
    .map_err(|e| format!("{e:?}"))?;
    out.push(Surf::lathe(&body, 160).round(clear("water")?.with_interior(medium))?);

    // Leaves: strewn over the bottom by the spoon, then carried.
    let count = cx.count("leaves") as u32;
    let mut lying: Vec<(f64, f64, f64, f64, u32)> = (0..count)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 1, k);
            let long = 0.0018 + 0.0052 * u(0).powf(1.7);
            let wide = long * (0.30 + 0.35 * u(1));
            let r0 = (FLOOR + 0.008) * u(2).sqrt();
            let thick = 2.0e-4 + 4.0e-4 * u(3) * u(3);
            let r = carried(r0, start, seconds, thick, g);
            (r.min(FLOOR - 0.002), 2.0 * PI * u(4), long, wide, i)
        })
        .collect();
    lying.sort_by(|a, b| a.0.total_cmp(&b.0));
    // They crowd in the middle: a heap some leaves deep, whose edge the next ones cannot pass.
    let mut area = 0.0;
    let mut leaves = Surf::default();
    let layers = 2.6;
    let whole: f64 = lying.iter().map(|l| 0.8 * l.2 * l.3).sum::<f64>() / layers;
    let heap = (whole / PI).sqrt();
    for &(r, a, long, wide, i) in &lying {
        let u = |k| rng.uniform_f64(i, 2, k);
        area += 0.8 * long * wide / layers;
        let lumpy = 1.0 + 0.30 * noise(7550, v(a.cos(), a.sin(), 0.0) * 1.3, 2);
        let r = r.max((area / PI).sqrt() * lumpy).min(FLOOR + 0.002);
        let up = 0.0002 + 0.0016 * u(0) * (1.0 - (r / (1.3 * heap)).powi(2)).max(0.0);
        // The flow turns them along its spiral, loosely.
        let turn = -a + 0.5 * PI + 1.9 * (u(1) - 0.5);
        let mut one = leaf(&rng, i, long, wide);
        let tip = 0.5 * (u(2) - 0.5) * (up / 0.0012).min(1.0);
        one.map(|p| v(p.x, p.y + (p.x * tip).abs(), p.z));
        leaves.add(put(one, turn, v(r * a.cos(), FOOT + up, r * a.sin())));
    }
    // Fine dust of leaves around the heap.
    for i in 0..260u32 {
        let u = |k| rng.uniform_f64(i, 3, k);
        let r = (heap * (0.7 + 1.0 * u(0) * u(0)) + 0.004 * u(5).powi(6)).min(FLOOR);
        let a = 2.0 * PI * u(1);
        let long = 0.0003 + 0.0006 * u(2);
        leaves.add(put(
            leaf(&rng, 5000 + i, long, 0.7 * long),
            6.0 * u(3),
            v(r * a.cos(), FOOT + 0.0001, r * a.sin()),
        ));
    }
    // Some dry ones fell beside the cup.
    let mut dry = Surf::default();
    for i in 0..7u32 {
        let u = |k| rng.uniform_f64(i, 4, k);
        let (a, r) = (1.1 + 1.3 * u(0), 0.083 + 0.03 * u(1));
        dry.add(put(
            leaf(&rng, 9000 + i, 0.0025 + 0.003 * u(2), 0.0014),
            6.0 * u(3),
            v(r * a.cos(), 0.0002, r * a.sin()),
        ));
    }
    let brown = |k: f64, seed| {
        stuff::leaf(
            &[
                [0.020 * k, 0.012 * k, 0.007 * k],
                [0.045 * k, 0.026 * k, 0.014 * k],
                [0.100 * k, 0.058 * k, 0.028 * k],
            ],
            seed,
        )
    };
    out.push(leaves.round(brown(1.0, 7560)?)?);
    out.push(dry.round(brown(0.8, 7570)?)?);
    // The spoon rests with its bowl on the saucer and its handle on the edge.
    let mut silver = spoon();
    let (sin, cos) = 0.17f64.sin_cos();
    silver.map(|p| v(p.x * cos - p.y * sin, p.y * cos + p.x * sin, p.z));
    let (s, c) = 0.5f64.sin_cos();
    out.push(put(silver, 1.07, v(0.056 * c, 0.0130, 0.056 * s)).round(metal("Ag", 0.012)?)?);

    // Steam.
    let hot = cx.get("drink");
    let (room, humidity) = (21.0, 0.45);
    let setup = Setup {
        lo: [-0.11, 0.0, -0.11],
        hi: [0.11, 0.30, 0.11],
        cells: 72,
        celsius: room,
        humidity,
        // Droplets over a cup: a few micrometres (unverified).
        nuclei: 5e10,
        time: 3.0 + cx.time,
        start: (cx.count("seed") as u64, 0.05),
        wind: [0.03, 0.0],
        ..Setup::default()
    };
    let rim = FOOT + 0.0625;
    let source = open_water([0.0, rim, 0.0], WALL, hot, room, humidity);
    let can = Obstacle::Can([0.0; 3], [0.0, rim - 0.004, 0.0], WALL + 0.004);
    let mut air = setup.start(cx.params, &[source], &[can])?;
    air.run(setup.time, 20_000).map_err(|e| e.to_string())?;
    let mut parts = setup.show(&air)?;
    parts.primitives.extend(out);
    Ok(parts)
}
