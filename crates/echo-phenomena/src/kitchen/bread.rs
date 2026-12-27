//! Dough and bread: gas in a net of gluten, boiling oil around a chip, and mould on a slice.

use std::collections::HashMap;
use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Pressure, Quantity, Temperature, Time, Volume};
use echo_everyday::cooking::drying;
use echo_everyday::food::DoughProof;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::Grain;

use super::food::law;
use super::{RGB, ball, charted, ground, mix, pane, put, smooth, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal, grain};
use crate::surfaces::{bare, layer, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
const ROOM: Light = Light::Bare(28.0, 190.0);

/// Circles in a plane, found by place.
struct Holes {
    cell: f64,
    all: Vec<[f64; 3]>,
    near: HashMap<(i32, i32), Vec<u32>>,
}

impl Holes {
    fn new(all: Vec<[f64; 3]>) -> Self {
        let cell = all.iter().map(|h| h[2]).fold(1e-4, f64::max);
        let mut near: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, h) in all.iter().enumerate() {
            let lo = [0, 1].map(|k| ((h[k] - h[2]) / cell).floor() as i32);
            let hi = [0, 1].map(|k| ((h[k] + h[2]) / cell).floor() as i32);
            for a in lo[0]..=hi[0] {
                for b in lo[1]..=hi[1] {
                    near.entry((a, b)).or_default().push(i as u32);
                }
            }
        }
        Self { cell, all, near }
    }

    /// Depth of the deepest ball cut open at a point.
    fn depth(&self, x: f64, y: f64) -> f64 {
        let key = (
            (x / self.cell).floor() as i32,
            (y / self.cell).floor() as i32,
        );
        self.near
            .get(&key)
            .into_iter()
            .flatten()
            .fold(0.0, |d, &i| {
                let [a, b, r] = self.all[i as usize];
                let q = r * r - (x - a).powi(2) - (y - b).powi(2);
                if q > 0.0 { d.max(q.sqrt()) } else { d }
            })
    }
}

/// Circles of bubbles with the mean radius `mean` that take the share `open` of the rectangle.
fn cut_bubbles(rng: &Rng, half: (f64, f64), mean: f64, open: f64, spread: f64) -> Holes {
    let area = 4.0 * half.0 * half.1;
    let mut left = -(1.0 - open).ln() * area;
    let mut all = Vec::new();
    let mut i = 0;
    while left > 0.0 && i < 60_000 {
        let u = |k| rng.uniform_f64(i, 60, k);
        let normal = (-2.0 * u(0).max(1e-12).ln()).sqrt() * (2.0 * PI * u(1)).cos();
        let r = (mean * (spread * normal).exp()).min(6.0 * mean);
        all.push([half.0 * (2.0 * u(2) - 1.0), half.1 * (2.0 * u(3) - 1.0), r]);
        left -= PI * r * r;
        i += 1;
    }
    Holes::new(all)
}

/// Outline of a slice from a tin about its middle, for the direction `a`.
fn loaf(a: f64) -> f64 {
    let (s, c) = a.sin_cos();
    // The top spreads a little over the rim of the tin.
    let t = smooth(-0.10, 0.40, s);
    let (w, h, p) = (0.0500 + 0.0055 * t, 0.0470 + 0.0010 * t, 6.0 - 3.3 * t);
    ((c.abs() / w).powf(p) + (s.abs() / h).powf(p)).powf(-1.0 / p)
}

/// Slice of bread, lying, with its upper face at `y = thick`. `paint` gives the second place on the chart.
fn slice(
    rng: &Rng,
    seed: u64,
    (mean, open): (f64, f64),
    thick: f64,
    paint: impl Fn(f64, f64) -> (f64, f64),
    chart: impl Fn(f64, f64) -> [f64; 3],
) -> Result<Vec<Primitive>, String> {
    let holes = cut_bubbles(rng, (0.056, 0.050), mean, open, 0.55);
    let (n, rings, wall) = (1000, 300, 10);
    let mut at = Vec::new();
    let edge =
        |a: f64| loaf(a) * (1.0 + 0.012 * noise(seed + 40, v(a.cos(), a.sin(), 0.0) * 3.0, 3));
    let face = Surf::grid(n, rings + wall, true, |u, w| {
        let j = w * (rings + wall) as f64;
        let a = -2.0 * PI * u;
        let q = (j / rings as f64).min(1.0);
        let r = edge(a) * q;
        let (x, z) = (r * a.cos(), -r * a.sin());
        let soft = smooth(1.0, 0.95, q);
        let pit = (0.75 * holes.depth(x, z)).min(0.0035) * soft;
        let crumbs = 1.6e-4 * noise(seed + 41, v(x, 0.0, z) * 2200.0, 3);
        let down = ((j - rings as f64).max(0.0) / wall as f64) * thick;
        v(x, thick - pit + crumbs * soft - down, z)
    });
    for (i, p) in face.v.iter().enumerate() {
        let q = ((i / n) as f64 / rings as f64).min(1.0);
        let crust = smooth(0.945, 0.985, q);
        let (a, b) = paint(p.x, p.z);
        at.push(if crust > 0.0 {
            [a.max(crust), b]
        } else {
            [a, b]
        });
    }
    let m = ground(
        0.10,
        0.004,
        1.0,
        Grain::even(0.8),
        vec![fractal([0.0009; 3], 3, 1.1e-4, 472)],
        471,
    );
    charted(face, &at, chart, |_| 0, vec![m.made()?])
}

fn crumb(crust: f64) -> [f64; 3] {
    let c = mix([0.80, 0.69, 0.49], [0.52, 0.27, 0.095], crust / 0.6);
    mix(c, [0.27, 0.115, 0.035], (crust - 0.6) / 0.4)
}

/// Dough of 330 ml after `seconds` of proofing at `celsius`.
///
/// Terms: PH-27-008, PH-14-036
fn proof(seconds: f64, celsius: f64, yeast: f64) -> Result<(f64, f64, f64), String> {
    let kelvin = celsius + 273.15;
    let (volume, first) = (3.3e-4, 0.08);
    // 1 % of dry yeast at 30 °C makes about 1.2 ml of gas per g of dough and hour (order of magnitude,
    // unverified). Its pace doubles every 10 K up to about 36 °C and ends at 48 °C.
    let pace = 2f64.powf((celsius - 30.0) / 10.0) * smooth(48.0, 38.0, celsius);
    let per_second = 1.2e-6 * 370.0 / 3600.0 * yeast * pace * 101_325.0 / (8.314 * kelvin);
    let s = DoughProof {
        dough_volume: Volume::new(volume),
        initial_gas_fraction: first,
        initial_gas_moles: first * volume * 101_325.0 / (8.314 * kelvin),
        gas_rate: per_second,
        dissolved_fraction: 0.12,
        bubble_count: 2.5e5,
        temperature: Temperature::new(kelvin),
        pressure: Pressure::new(101_325.0),
        surface_tension: 0.04,
    }
    .state_at(Time::new(seconds))
    .map_err(text)?;
    let whole = volume * (1.0 - first) + s.gas_volume.value();
    Ok((whole, s.gas_volume.value() / whole, s.bubble_radius.value()))
}

fn bread_dough(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xD0);
    let (whole, share, bubble) = proof(cx.time, cx.get("warmth"), cx.get("yeast"))?;
    let (start, ..) = proof(0.0, cx.get("warmth"), cx.get("yeast"))?;
    let (r, high, wall) = (0.046, 0.165, 0.0025);
    let at = v(0.062, 0.0, -0.020);
    let level = |volume: f64| volume / (PI * r * r) + 0.003;
    let top = level(whole).min(high - 0.006);
    // Bubbles that touch the glass, on the unrolled wall.
    let holes = {
        let h = cut_bubbles(&rng, (PI * r, 0.5 * top), 1.5 * bubble, 0.5 * share, 0.6);
        Holes::new(
            h.all
                .into_iter()
                .map(|b| [b[0], b[1] + 0.5 * top, b[2]])
                .collect(),
        )
    };
    let inner = r - 2e-4;
    let dough = Surf::grid(760, 420, true, |u, w| {
        let a = 2.0 * PI * u;
        let (s, c) = a.sin_cos();
        if w <= 0.66 {
            let y = 0.0032 + (top - 0.010 - 0.0032) * w / 0.66;
            let pit = holes.depth((u - 0.5) * 2.0 * PI * r, y);
            let q = inner - 0.75 * pit.min(0.006);
            return v(q * c, y, -q * s);
        }
        // Dome with a dry skin and blisters.
        let f = (1.0 - (w - 0.66) / 0.34).max(0.0);
        let q = inner * f;
        let p = v(q * c, 0.0, -q * s);
        let y =
            top - 0.010 + 0.014 * (1.0 - f.powi(4)).sqrt() + 0.0011 * noise(seed + 50, p * 70.0, 3);
        let y = y + 0.0010 * share * noise(seed + 51, p * 260.0, 2).max(0.0);
        v(p.x, y, p.z)
    });
    let skin = |s: u32| {
        ground(
            0.07,
            0.01,
            1.35,
            grain(0.42, (0.2, 0.7), vec![fractal([0.01; 3], 3, 0.12, s + 1)]),
            vec![fractal([0.003; 3], 4, 1.2e-4, s + 2)],
            s,
        )
    };
    let mut parts = Vec::new();
    let mut flour = skin(481);
    flour.tones = [[0.70, 0.62, 0.46], [0.80, 0.73, 0.58]]
        .map(crate::rgb::reflectance)
        .to_vec();
    parts.push(put(dough, 0.0, 0.0, at).round(flour.made()?)?);
    let mut jar = Surf::lathe(
        &[
            (0.0, 0.0012),
            (r - 0.006, 0.0012),
            (r - 0.001, 0.0022),
            (r + 0.5 * wall, 0.008),
            (r + 0.5 * wall, high),
        ],
        120,
    );
    jar.map(|p| p + at);
    parts.push(jar.round(pane(wall)?)?);
    let mut lip = Surf::grid(120, 14, true, |a, b| {
        let ((s, c), (t, d)) = ((2.0 * PI * a).sin_cos(), (-2.0 * PI * b).sin_cos());
        let q = r + 0.5 * wall + 0.0019 * d;
        v(q * c, high + 0.0019 * t, -q * s)
    });
    lip.map(|p| p + at);
    parts.push(lip.round(crate::surfaces::clear("N-BK7")?)?);
    // Rubber band at the height where the dough began.
    let mut band = Surf::grid(160, 10, true, |a, b| {
        let ((s, c), (t, d)) = ((2.0 * PI * a).sin_cos(), (-2.0 * PI * b).sin_cos());
        let q = r + wall + 0.0007 + 0.0006 * d;
        v(
            q * c,
            level(start) + 0.0021 * t + 0.0008 * (2.0 * PI * a).sin(),
            -q * s,
        )
    });
    band.map(|p| p + at);
    parts.push(band.round(stuff::glaze([0.52, 0.055, 0.035], 0.45, 484)?)?);
    // Slice of the loaf baked from the dough. In the oven the gas grows by a half: heat and steam.
    let baked = 1.5 * share / (1.0 - share);
    let open = (baked / (1.0 + baked)).min(0.66);
    let mean = 1.2 * bubble * 1.5f64.cbrt();
    let loaf = slice(
        &rng,
        seed,
        (mean, open),
        0.014,
        |_, _| (0.0, 0.0),
        |a, _| crumb(a),
    )?;
    let place = crate::Placement {
        position: v(-0.058, 0.018, 0.016),
        rotation: upright(v(0.0, 1.0, 0.0), 0.25),
        scale: 1.0,
    };
    // `upright` turns the axes by a quarter.
    parts.extend(Parts::from(loaf).placed(&place)?.primitives);
    let board = Surf::block(v(-0.165, 0.0, -0.085), v(0.004, 0.018, 0.095), 0.003);
    parts.push(board.with(stuff::walnut(0.15, 485)?)?);
    Ok(parts.into())
}

pub(super) const BREAD_DOUGH: Phenomenon = Phenomenon {
    id: "bread_dough",
    label: "膨らむパン生地と切った断面",
    group: Group::Life,
    terms: &["PH-27-008", "PH-14-036"],
    about: "酵母が出す二酸化炭素を生地が抱えて膨らむ。輪ゴムは始めの高さ。右は、その気泡のまま焼いた一切れ。ガスの出る速さは代表値、気泡の場所とばらつきは乱数、焼くときの膨らみは 1.5 倍とする",
    inputs: &[
        input("warmth", "生地の温度", "°C", 28.0, 5.0, 50.0),
        input("yeast", "酵母（粉の重さの）", "%", 1.0, 0.1, 4.0),
        SEED,
    ],
    duration: Some(7200.0),
    view: View::new([0.05, 0.24, 0.34], [0.010, 0.066, 0.0], 35.0, ROOM),
    build: bread_dough,
};

// ---------------------------------------------------------------- frying

/// Front of the boiling water in a chip: depth of the dry crust and steam per area (kg m⁻² s⁻¹).
///
/// Terms: PH-27-009
fn crust(oil: f64, seconds: f64) -> Result<(f64, f64), String> {
    let water = 750.0;
    let f = drying::DryingFront::new(
        0.12,
        (oil - 100.0).max(1.0),
        water,
        drying::latent_heat_of_vaporisation(Quantity::new(373.15)),
    )
    .map_err(text)?;
    let s = f.depth(Length::new(5.0e-5), Time::new(seconds));
    Ok((s.value(), f.speed(s) * water))
}

fn deep_fry(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF21);
    let oil = cx.get("oil");
    let (_, steam) = crust(oil, cx.time)?;
    // The dry crust takes the temperature of the oil and browns.
    let tan = 1.0
        - (-law(9.0, 150.0, 1.2e5)?
            .rate(Temperature::new(oil + 273.15))
            .value()
            * cx.time)
            .exp();
    let (r, level) = (0.088, 0.046);
    let count = cx.count("chips") as u32;
    let mut chips = Surf::default();
    let mut at = Vec::new();
    let mut places: Vec<(V, V, f64)> = Vec::new();
    let mut tries = 0;
    while (places.len() as u32) < count && tries < 4000 {
        tries += 1;
        let u = |k| rng.uniform_f64(tries, 7, k);
        let long = 0.052 + 0.026 * u(0);
        let a = 2.0 * PI * u(1);
        let d = v(a.cos(), 0.22 * (u(2) - 0.5), a.sin()).normalized();
        let q = (r - 0.012 - 0.35 * long) * u(3).sqrt();
        let b = 2.0 * PI * u(4);
        let c = v(q * b.cos(), level - 0.0015 - 0.004 * u(5), q * b.sin());
        let free = places.iter().all(|(o, e, l)| {
            (-4..=4).all(|i| {
                let p = c + d * (0.125 * f64::from(i) * long);
                (-4..=4).all(|j| (p - *o - *e * (0.125 * f64::from(j) * l)).norm() > 0.0098)
            })
        });
        let inside = [-0.5, 0.5].iter().all(|t| {
            let p = c + d * (t * long);
            p.x.hypot(p.z) < r - 0.008
        });
        if !(free && inside) {
            continue;
        }
        let k = places.len() as u64;
        places.push((c, d, long));
        let half = 0.0043;
        let side = d.cross(v(0.0, 1.0, 0.0)).normalized();
        let up = side.cross(d);
        let n = 44;
        let bend = 0.003 * (u(6) - 0.5);
        let s = Surf::grid(n, 90, true, |p, w| {
            let ((sn, cs), q) = ((2.0 * PI * p).sin_cos(), 2.0 * w - 1.0);
            // Square bar with rounded edges and ends.
            let m = (cs.abs().powi(7) + sn.abs().powi(7)).powf(-1.0 / 7.0);
            let end = (1.0 - q.abs().powi(26)).max(0.0).sqrt();
            let out = c
                + d * (0.5 * long * q)
                + side * (half * m * cs * end)
                + up * (half * m * sn * end + bend * (1.0 - q * q));
            let rough = 1.0 + 0.4 * tan;
            out + (side * cs + up * sn)
                * (2.6e-4 * rough * noise(seed + 60 + k, out * 700.0, 3) * end)
        });
        for (i, p) in s.v.iter().enumerate() {
            let a = 2.0 * PI * (i % n) as f64 / n as f64;
            let corner = (2.0 * a).sin().abs().powi(3);
            let q = ((i / n) as f64 / 90.0 * 2.0 - 1.0).abs();
            let more = 0.75
                + 0.45 * corner
                + 0.5 * smooth(0.9, 1.0, q)
                + 0.45 * noise(seed + 70, *p * 160.0, 3);
            at.push([1.0 - (1.0 - tan).powf(more.max(0.1)), 0.0]);
        }
        chips.add(s);
    }
    let chart = |b: f64, _: f64| {
        let raw = [0.80, 0.70, 0.40];
        // The brown swallows blue first.
        std::array::from_fn(|k| raw[k] * (-1.15 * b * ((560.0 - RGB[k]) / 85.0).exp()).exp())
    };
    let skin = ground(
        0.08,
        0.003,
        1.47,
        grain(0.3, (0.1, 0.6), vec![fractal([0.003; 3], 3, 0.15, 492)]),
        vec![fractal([0.0014; 3], 3, 1.1e-4, 493)],
        491,
    );
    let mut parts = charted(chips, &at, chart, |_| 0, vec![skin.made()?])?;
    // Oil: refined, a little yellow.
    let bath = Surf::grid(150, 80, true, |u, w| {
        let a = 2.0 * PI * u;
        let q = (r + 0.001) * (1.0 - w);
        let p = v(q * a.cos(), 0.0, -q * a.sin());
        // Rising steam stirs the surface.
        v(
            p.x,
            level + 0.0007 * noise(seed + 80, p * 90.0 + v(0.0, cx.time * 3.0, 0.0), 2),
            p.z,
        )
    });
    parts.push(bath.round(super::liquid(
        super::plain("oil", 1.465),
        None,
        Some(super::medium(
            |l| 0.9 * ((560.0 - l) / 60.0).exp(),
            |_| 0.0,
            0.0,
        )?),
    ))?);
    parts.push(pan(r).round(metal("Cr", 0.16)?)?);
    // Steam leaves in bubbles; at the surface each lives for a moment (0.35 s, unverified).
    let (life, mean) = (0.35, 0.0016);
    let gas = steam / 0.49;
    let ball_volume = 4.0 / 3.0 * PI * mean * mean * mean * 1.75;
    let step = (cx.time / 0.12).floor();
    let mut domes = Vec::new();
    let mut under = Vec::new();
    for (i, (c, d, long)) in places.iter().enumerate() {
        let area = 4.0 * 0.0088 * long;
        let n = (gas * area * life / ball_volume).round().min(900.0) as u32;
        let side = d.cross(v(0.0, 1.0, 0.0)).normalized();
        for j in 0..n {
            let u = |k| rng.uniform_f64(j, 1000 + i as u32, k + 16 * (step as u32 % 4096));
            let size = mean * (0.45 + 1.3 * u(0) * u(0) + 0.35 * u(5));
            let off =
                if u(1) > 0.5 { 1.0 } else { -1.0 } * (0.0046 + size * 0.6 + 0.0075 * u(2) * u(2));
            let p = *c + *d * (long * 1.08 * (u(3) - 0.5)) + side * off;
            if p.x.hypot(p.z) > r - size {
                continue;
            }
            let one = |y: f64, scale: f64| HerdCopy {
                mesh: 0,
                rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                scale,
                position: v(p.x, y, p.z),
            };
            domes.push(one(level, size));
            // As many are on their way up beside the chip: they rise some centimetres in the same time.
            under.push(one(level - 1.05 * size - 0.013 * u(4), 0.85 * size));
        }
    }
    let shell = shared(
        Surf::lathe(
            &(0..=12)
                .map(|i| {
                    let (s, c) = (0.5 * PI * f64::from(i) / 12.0).sin_cos();
                    (if i == 12 { 0.0 } else { c }, 0.85 * s)
                })
                .collect::<Vec<_>>(),
            28,
        ),
        true,
    )?;
    if !domes.is_empty() {
        let film = bare(vec![layer(|_| 1.465, ScalarField::Uniform(6.0e-6))]);
        parts.push(herd(vec![shell], domes, film));
    }
    if !under.is_empty() {
        let b = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 0.85, 1.0), 12), true)?;
        let m = super::liquid(
            super::plain("steam", 1.000_25),
            Some(super::plain("oil", 1.465)),
            None,
        );
        parts.push(herd(vec![b], under, m));
    }
    super::nook(cx, parts.into())
}

fn pan(r: f64) -> Surf {
    super::food::pan(r + 0.0005, 0.066, 0.004)
}

pub(super) const DEEP_FRY: Phenomenon = Phenomenon {
    id: "deep_fry",
    label: "泡を出して揚がるポテト",
    group: Group::Fire,
    terms: &["PH-27-009"],
    about: "油の熱で水が沸き、乾いた皮が内側へ進む。皮が厚くなるほど熱が伝わりにくく、泡は減る。皮は油の温度まで上がって茶色くなる。泡の数は蒸気の量から、泡の寿命は代表値、場所は乱数",
    inputs: &[
        input("oil", "油の温度", "°C", 172.0, 110.0, 200.0),
        input("chips", "ポテトの数", "1", 13.0, 1.0, 24.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(300.0),
    view: View::new(
        [0.000, 0.220, 0.135],
        [0.000, 0.070, 0.006],
        38.0,
        super::CLOUDY,
    ),
    build: deep_fry,
};

// ---------------------------------------------------------------- mould

/// Speed (m/s) of the rim of a colony at a temperature. Tips grow by about 90 µm an hour at the best
/// temperature of common moulds, 28 °C (unverified); cardinal temperatures 5 and 37 °C with the shape of
/// Ratkowsky et al. (1983).
///
/// Terms: PH-14-066
fn creep(celsius: f64) -> f64 {
    let (lo, hi) = (5.0, 37.0);
    if celsius <= lo || celsius >= hi {
        return 0.0;
    }
    let f = |t: f64| (t - lo) * (1.0 - (0.18 * (t - hi)).exp());
    90.0e-6 / 3600.0 * (f(celsius) / f(28.0)).powi(2)
}

fn moldy_bread(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x301D);
    let speed = creep(cx.get("warmth"));
    let day = 86_400.0;
    // Spores wake up after a day or two; the damper the bread, the sooner.
    let damp = cx.get("damp") * 1e-2;
    let lag = 1.2 * day / smooth(0.70, 0.97, damp).max(1e-3);
    let spots: Vec<(f64, f64, f64)> = (0..cx.count("spores") as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 4, k);
            let a = 2.0 * PI * u(0);
            let r = 0.95 * loaf(a) * u(1).sqrt();
            (r * a.cos(), -r * a.sin(), lag * (1.0 + 1.1 * u(2)))
        })
        .collect();
    // Time since the rim passed a point.
    let age = |x: f64, z: f64| {
        let q = v(x, 0.0, z);
        let bump =
            1.0 + 0.30 * noise(seed + 90, q * 260.0, 3) + 0.22 * noise(seed + 91, q * 1100.0, 2);
        spots
            .iter()
            .map(|(a, b, t)| cx.time - t - (x - a).hypot(z - b) * bump / speed.max(1e-12))
            .fold(f64::NEG_INFINITY, f64::max)
            / day
    };
    // Threads first, white; after about a day and a half they carry spores, blue-green, later grey.
    let place = |t: f64| (t / 6.0).clamp(0.0, 1.0);
    let chart = |a: f64, b: f64| {
        let t = 6.0 * b;
        let bread = crumb(a);
        let c = mix(bread, [0.80, 0.80, 0.75], 0.88 * smooth(0.0, 0.6, t));
        let c = mix(c, [0.19, 0.31, 0.25], smooth(1.1, 2.2, t));
        mix(c, [0.17, 0.21, 0.165], smooth(3.0, 5.5, t))
    };
    let thick = 0.014;
    let paint = |x: f64, z: f64| (0.0, place(age(x, z)));
    let mut parts = slice(&rng, seed, (0.0005, 0.5), thick, paint, chart)?;
    let holes_top = |x: f64, z: f64| thick + 1.0e-4 * noise(seed + 41, v(x, 0.0, z) * 900.0, 2);
    // Threads that stand off the crumb.
    let hairs = (0..6u64)
        .map(|k| {
            let path: Vec<V> = (0..=6)
                .map(|i| {
                    let q = f64::from(i) / 6.0;
                    v(
                        0.45 * noise(700 + k, v(2.0 * q, 0.0, 0.0), 2) * q,
                        q * (1.0 - 0.25 * q),
                        0.45 * noise(720 + k, v(2.0 * q, 0.0, 0.0), 2) * q,
                    )
                })
                .collect();
            shared(Surf::tube(&path, 4, |_| 0.011), false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let head = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 0.9, 1.0), 6), true)?;
    let (mut white, mut green) = (Vec::new(), Vec::new());
    for i in 0..240_000u32 {
        let u = |k| rng.uniform_f64(i, 8, k);
        let (x, z) = (0.056 * (2.0 * u(0) - 1.0), 0.050 * (2.0 * u(1) - 1.0));
        if x.hypot(z) > 0.985 * loaf((-z).atan2(x)) {
            continue;
        }
        let t = age(x, z);
        if t < 0.05 {
            continue;
        }
        let tall =
            0.0010 * smooth(0.0, 1.0, t) * (0.5 + 0.8 * u(2)) * (1.0 - 0.35 * smooth(1.5, 4.0, t));
        let foot = v(x, holes_top(x, z) - 1e-4, z);
        let lean = v(u(3) - 0.5, 0.8, u(4) - 0.5);
        if u(5) > 0.45 * smooth(1.0, 2.0, t) {
            white.push(HerdCopy {
                mesh: i % 6,
                rotation: upright(lean, 2.0 * PI * u(6)),
                scale: tall,
                position: foot,
            });
        }
        if t > 1.2 && u(7) < smooth(1.1, 2.4, t) {
            green.push(HerdCopy {
                mesh: 0,
                rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                scale: 4.5e-5 * (0.6 + 0.8 * u(8)),
                position: foot + v(0.0, tall * (0.5 + 0.45 * u(9)), 0.0),
            });
        }
    }
    if !white.is_empty() {
        parts.push(herd(
            hairs,
            white,
            stuff::leaf(&[[0.72, 0.74, 0.70], [0.88, 0.88, 0.84]], 501)?,
        ));
    }
    if !green.is_empty() {
        parts.push(herd(
            vec![head],
            green,
            stuff::leaf(&[[0.15, 0.25, 0.20], [0.28, 0.40, 0.33]], 502)?,
        ));
    }
    let plate = plate(0.095);
    for p in &mut parts {
        let up = crate::Placement {
            position: v(0.0, 0.0062, 0.0),
            rotation: upright(v(0.03, 1.0, 0.02), 0.3),
            scale: 1.0,
        };
        let one = Parts::from(vec![p.clone()]).placed(&up)?;
        *p = one.primitives.into_iter().next().ok_or("empty")?;
    }
    parts.push(plate.round(stuff::glaze([0.80, 0.80, 0.78], 0.07, 503)?)?);
    Ok(parts.into())
}

/// Dinner plate of the radius `r`; its middle lies at 5 mm.
pub(super) fn plate(r: f64) -> Surf {
    let q = r / 0.095;
    let p = |x: f64, y: f64| (x * q, y);
    Surf::lathe(
        &[
            p(0.0, 0.002),
            p(0.050, 0.002),
            p(0.052, 0.0),
            p(0.055, 0.0),
            p(0.057, 0.003),
            p(0.075, 0.009),
            p(0.0945, 0.0165),
            p(0.0955, 0.0178),
            p(0.0945, 0.0190),
            p(0.090, 0.0180),
            p(0.078, 0.0135),
            p(0.070, 0.0105),
            p(0.064, 0.0065),
            p(0.059, 0.0052),
            p(0.052, 0.005),
            p(0.0, 0.005),
        ],
        200,
    )
}

pub(super) const MOLDY_BREAD: Phenomenon = Phenomenon {
    id: "moldy_bread",
    label: "カビの生えた食パン",
    group: Group::Life,
    terms: &["PH-27-020", "PH-14-066"],
    about: "落ちた胞子が湿り気で目を覚まし、菌糸の先が一定の速さで伸びて丸い群れになる。広がった直後は白く、一日半ほどで青緑の胞子を付ける。速さは温度で決まる（代表値）。胞子の落ちた場所は乱数",
    inputs: &[
        input("warmth", "部屋の温度", "°C", 24.0, 0.0, 40.0),
        input("damp", "袋の中の湿度", "%", 95.0, 60.0, 100.0),
        input("spores", "落ちた胞子の数", "1", 9.0, 0.0, 60.0),
        SEED,
    ],
    duration: Some(16.0 * 86_400.0),
    view: View::new([0.02, 0.17, 0.15], [0.0, 0.014, 0.004], 38.0, ROOM),
    build: moldy_bread,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The dough gains the volume of the free gas: 88 % of what the yeast makes (ideal gas by hand).
    #[test]
    fn dough_grows_by_its_gas() {
        let (start, ..) = proof(0.0, 30.0, 1.0).unwrap();
        let (whole, share, bubble) = proof(3600.0, 30.0, 1.0).unwrap();
        // 1.2 ml per g and hour, 370 g. Tension squeezes the small bubbles by well below 1 %.
        let more = 0.88 * 1.2e-6 * 370.0;
        assert!(
            ((whole - start) / more - 1.0).abs() < 0.02,
            "{}",
            (whole - start) / more
        );
        assert!((0.4..0.8).contains(&share) && (1e-4..2e-3).contains(&bubble));
        assert!(proof(3600.0, 50.0, 1.0).unwrap().0 < 1.01 * start);
    }

    /// The crust grows with the root of the time, so that steam falls to a half in four times the time.
    #[test]
    fn frying_slows_down() {
        let (a, b) = (crust(175.0, 60.0).unwrap(), crust(175.0, 240.0).unwrap());
        assert!((b.0 / a.0 - 2.0).abs() < 0.01 && (a.1 / b.1 - 2.0).abs() < 0.01);
        // s² = 2 k ΔT t / (φ L).
        let s = (2.0f64 * 0.12 * 75.0 * 60.0 / (750.0 * 2.26e6)).sqrt();
        assert!((a.0 / s - 1.0).abs() < 0.03, "{} {s}", a.0);
    }

    /// Bubbles thrown at random leave the share `1 − open` untouched.
    #[test]
    fn a_cut_shows_the_share_of_the_gas() {
        let h = cut_bubbles(&Rng::new(1, 1), (0.05, 0.05), 6e-4, 0.6, 0.5);
        let n = 300;
        let hit = (0..n * n)
            .filter(|i| {
                let q = |i: usize| (i as f64 + 0.5) / n as f64 * 0.09 - 0.045;
                h.depth(q(i % n), q(i / n)) > 0.0
            })
            .count();
        let share = hit as f64 / (n * n) as f64;
        assert!((share - 0.6).abs() < 0.03, "{share}");
    }

    #[test]
    fn mould_rests_in_the_cold() {
        assert_eq!(creep(4.0), 0.0);
        assert!((creep(28.0) * 86_400.0 - 2.16e-3).abs() < 1e-9);
        assert!(creep(15.0) < 0.5 * creep(25.0));
    }
}
