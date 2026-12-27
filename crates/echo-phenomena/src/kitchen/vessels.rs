//! Chemistry in glasses: crystals, plating, precipitates, indicators, sugar, acid on chalk, colours that
//! follow the temperature, and oil in water.

use std::f64::consts::PI;

use echo_chem::electro_surface::plating_thickness;
use echo_chem::kinetics::equilibrium::{ProtolyteSystem, solve_ph};
use echo_chem::solutions::{precipitate_equilibrium, vant_hoff_fraction};
use echo_core::rng::Rng;
use echo_core::units::{Density, Quantity, Temperature};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::surface::{Backing, Extended, Film, FilmLayer};
use echo_light::integrator::extended::{Phase, ScalarField, ToLocal};
use echo_light::volume::HenyeyGreenstein;

use super::bread::plate;
use super::{liquid, medium, plain, put, smooth, text, tumbler};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::places::upright;
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::surfaces::{metal, special};
use crate::{Cx, Group, Parts, Phenomenon, input, library, rgb};

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
const ROOM: Light = Light::Bare(28.0, 190.0);
const R: f64 = 8.314_462_618;

fn moved(parts: Vec<Primitive>, to: V) -> Result<Vec<Primitive>, String> {
    Ok(Parts::from(parts)
        .placed(&crate::Placement {
            position: to,
            ..crate::Placement::default()
        })?
        .primitives)
}

// ---------------------------------------------------------------- crystals

/// Convex body bounded by planes `n · x = h` with unit normals.
///
/// Terms: PH-11-020
fn crystal(planes: &[(V, f64)]) -> Surf {
    let mut s = Surf::default();
    for (i, (n, h)) in planes.iter().enumerate() {
        // Corners of the face: points where two other planes meet it inside of all the others.
        let mut corners: Vec<V> = Vec::new();
        for (j, (a, p)) in planes.iter().enumerate() {
            for (b, q) in &planes[j + 1..] {
                let d = n.dot(a.cross(*b));
                if j == i || d.abs() < 1e-9 {
                    continue;
                }
                let x = (a.cross(*b) * *h + b.cross(*n) * *p + n.cross(*a) * *q) * (1.0 / d);
                if (x.dot(*n) - h).abs() < 1e-9
                    && planes.iter().all(|(m, k)| x.dot(*m) <= k + 1e-9)
                    && corners.iter().all(|c| (*c - x).norm() > 1e-7)
                {
                    corners.push(x);
                }
            }
        }
        if corners.len() < 3 {
            continue;
        }
        let mid =
            corners.iter().fold(v(0.0, 0.0, 0.0), |a, b| a + *b) * (1.0 / corners.len() as f64);
        let e = crate::shapes::perpendicular(*n);
        let f = n.cross(e);
        let turn = |x: &V| (*x - mid).dot(f).atan2((*x - mid).dot(e));
        corners.sort_by(|a, b| turn(a).total_cmp(&turn(b)));
        let first = s.v.len() as u32;
        s.v.extend(&corners);
        for k in 1..corners.len() as u32 - 1 {
            s.push(first, first + k, first + k + 1);
        }
    }
    s
}

/// Habit with cube and octahedron faces at the distances `cube` and `octa`, each a little off.
fn habit(cube: f64, octa: f64, off: impl Fn(u32) -> f64) -> Surf {
    let mut planes = Vec::new();
    let mut k = 0;
    for a in [-1.0, 1.0] {
        for n in [v(a, 0.0, 0.0), v(0.0, a, 0.0), v(0.0, 0.0, a)] {
            planes.push((n, cube * off(k)));
            k += 1;
        }
        for b in [-1.0, 1.0] {
            for c in [-1.0, 1.0] {
                planes.push((v(a, b, c).normalized(), octa * off(k)));
                k += 1;
            }
        }
    }
    crystal(&planes)
}

/// Grams of a salt in 100 g of water at a temperature: `(at 25 °C, heat of solution, molar mass)`.
///
/// Terms: PH-11-062
fn soluble((at25, heat, molar): (f64, f64, f64), celsius: f64) -> Result<f64, String> {
    let water = 100.0 / 18.015;
    let x0 = at25 / molar / (at25 / molar + water);
    let x = vant_hoff_fraction(
        x0,
        Quantity::new(heat),
        R,
        Temperature::new(298.15),
        Temperature::new(celsius + 273.15),
    )
    .map_err(text)?;
    Ok(x / (1.0 - x) * water * molar)
}

/// Table salt and alum KAl(SO₄)₂·12H₂O. Values at 25 °C from common tables; the heats are fitted to the
/// solubility at 60 °C (unverified).
const SALT: (f64, f64, f64) = (36.0, 0.9e3, 58.44);
const ALUM: (f64, f64, f64) = (14.0, 34.0e3, 474.4);

fn salt_crystals(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC7A);
    let (hot, room) = (cx.get("hot"), 20.0);
    // The solution cools to the room in about an hour and a half.
    let now = room + (hot - room) * (-cx.time / 5400.0).exp();
    let water = cx.get("water") / 100.0;
    let mut parts: Vec<Primitive> = Vec::new();
    for (k, salt, density, index, x) in [
        (0u32, SALT, 2165.0, 1.544, -0.073),
        (1, ALUM, 1757.0, 1.456, 0.073),
    ] {
        let grams = (soluble(salt, hot)? - soluble(salt, now)?).max(0.0) * water;
        let at = v(x, 0.0, 0.0);
        let mut body = Surf::default();
        // One seed for every crystal; big ones took more than their share.
        let count = if k == 0 { 130 } else { 46 };
        let weight = |i: u32| (1.5 * rng.uniform_f64(i, 1 + k, 0)).exp().powi(2);
        let all: f64 = (0..count).map(weight).sum();
        let mut placed: Vec<(V, f64)> = Vec::new();
        for i in 0..count {
            let u = |q| rng.uniform_f64(i, 1 + k, q);
            let volume = grams * 1e-3 / density * weight(i) / all;
            if volume < 1e-13 {
                continue;
            }
            let off = |q: u32| 1.0 + 0.16 * (rng.uniform_f64(i, 11 + k, q) - 0.5);
            // Cubes of salt; alum grows octahedra whose corners the cube faces cut a little.
            let mut s = if k == 0 {
                let a = 0.5 * volume.cbrt();
                habit(a, 3.0 * a, off)
            } else {
                // Volume of an octahedron with faces at the distance h: 4√3 h³.
                let h = (volume / (4.0 * 3f64.sqrt())).cbrt();
                habit(1.5 * h, h, off)
            };
            let up = if k == 0 {
                v(0.05 * (u(3) - 0.5), 1.0, 0.05 * (u(4) - 0.5))
            } else {
                // Lying on a face.
                v(1.0, 1.0, 1.0).normalized()
            };
            let lie = upright(v(0.0, 1.0, 0.0), 2.0 * PI * u(5));
            if k == 0 {
                s.map(|p| lie.mul_vec(p + v(up.x * p.y, 0.0, up.z * p.y)));
            } else {
                let turn = upright(up, 0.0).transpose();
                s.map(|p| lie.mul_vec(turn.mul_vec(p)));
            }
            let low = s.v.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
            let wide = s.v.iter().map(|p| p.x.hypot(p.z)).fold(0.0, f64::max);
            for t in 0..40u32 {
                let w = |q| rng.uniform_f64(i, 100 + 40 * k + t, q);
                let q = 0.037 * w(0).sqrt();
                let b = 2.0 * PI * w(1);
                let c = v(q * b.cos(), 0.0, q * b.sin());
                if placed
                    .iter()
                    .all(|(o, r)| (c - *o).norm() > 0.80 * (r + wide))
                {
                    placed.push((c, wide));
                    s.map(|p| p + c + v(0.0, 0.0052 - low, 0.0));
                    body.add(s);
                    break;
                }
            }
        }
        if !body.t.is_empty() {
            let inside = medium(|_| 0.0, |_| if k == 0 { 45.0 } else { 6.0 }, 0.6)?;
            let mut b = body;
            b.map(|p| p + at);
            parts.push(b.with(liquid(plain("crystal", index), None, Some(inside)))?);
        }
        parts.push(put(plate(0.066), 0.0, 0.0, at).round(stuff::glaze(
            [0.022, 0.026, 0.034],
            0.09,
            621,
        )?)?);
    }
    Ok(parts.into())
}

pub(super) const SALT_CRYSTALS: Phenomenon = Phenomenon {
    id: "salt_crystals",
    label: "食塩とミョウバンの結晶",
    group: Group::Matter,
    terms: &["PH-11-020", "PH-11-062"],
    about: "熱い飽和溶液を冷ますと、溶けきれない分が結晶になる。溶ける量が温度でほとんど変わらない食塩（左、立方体）は少し、大きく変わるミョウバン（右、八面体）はたくさん出る。水を捨てた後の皿。結晶の数、向き、場所は乱数",
    inputs: &[
        input("hot", "始めの温度", "°C", 60.0, 21.0, 75.0),
        input("water", "水", "g", 60.0, 5.0, 200.0),
        SEED,
    ],
    duration: Some(6.0 * 3600.0),
    view: View::new([0.01, 0.135, 0.145], [0.0, 0.006, 0.004], 40.0, ROOM),
    build: salt_crystals,
};

// ---------------------------------------------------------------- plating

/// Thickness (m) of copper after `seconds` at `current` A/m².
///
/// Terms: PH-11-053, PH-11-013
fn plated(current: f64, seconds: f64) -> Result<f64, String> {
    if current * seconds <= 0.0 {
        return Ok(0.0);
    }
    // Cu²⁺ + 2e⁻ → Cu.
    Ok(plating_thickness(
        Quantity::new(current * seconds),
        1.0,
        0.063_546,
        2.0,
        96_485.332,
        Density::new(8960.0),
        Quantity::new(1.0),
    )
    .map_err(text)?
    .value())
}

fn copper_plating(cx: &Cx) -> Result<Parts, String> {
    let (r, high, wall, level) = (0.036, 0.095, 0.002, 0.066);
    let strong = cx.get("salt");
    // Copper sulphate: molar decadic absorption 12 L/mol/cm at 810 nm with a band 100 nm wide; the tail
    // reaches into the red (unverified).
    let blue = move |l: f64| {
        230.0 * 12.0 * strong * (-0.5 * ((l - 810.0) / 95.0).powi(2)).exp()
            + 40.0 * strong * (-((l - 380.0) / 28.0).max(0.0)).exp()
    };
    let mut parts = tumbler(r, high, wall, level, Some(medium(blue, |_| 0.0, 0.0)?))?;
    // Steel key that hangs from a wire, half in the bath.
    let x0 = 0.010;
    let mut key = Surf::default();
    let bow: Vec<V> = (0..=48)
        .map(|i| {
            let a = 2.0 * PI * f64::from(i) / 48.0;
            v(x0 + 0.0088 * a.cos(), 0.080 + 0.0075 * a.sin(), 0.014)
        })
        .collect();
    key.add(Surf::tube(&bow, 18, |_| 0.0021));
    let shank: Vec<V> = (0..=40)
        .map(|i| v(x0, 0.0715 - 0.0013 * f64::from(i), 0.014))
        .collect();
    key.add(Surf::tube(&shank, 24, |i| {
        0.0025 + if i % 40 < 3 { 0.0009 } else { 0.0 }
    }));
    for (y, long) in [(0.0225, 0.0105), (0.0285, 0.0075)] {
        key.add(Surf::block(
            v(x0 + 0.001, y, 0.0129),
            v(x0 + long, y + 0.0042, 0.0151),
            0.0004,
        ));
    }
    // Under water only: thickness along the height. The current prefers the end of the key, by a third.
    let mean = plated(cx.get("current") * 10.0, cx.time)?;
    let step = 0.0005;
    let values: Vec<f64> = (0..=200)
        .map(|i| {
            let y = step * f64::from(i);
            mean * smooth(level + 0.0012, level - 0.0008, y) * (1.33 - 0.5 * (y - 0.018) / level)
        })
        .map(|t| t.max(0.0))
        .collect();
    let ((n, k), (sn, sk)) = (library::metal("Cu")?, library::metal("Fe")?);
    let skin = special(Extended::Film(Film {
        layers: vec![FilmLayer {
            n,
            k,
            thickness: ScalarField::Axial {
                origin: v(0.0, 0.0, 0.0),
                axis: v(0.0, 1.0, 0.0),
                step,
                values: values.into(),
            },
        }],
        backing: Backing::Metal { n: sn, k: sk },
        alpha: 0.18,
        to_local: ToLocal::identity(),
    }));
    parts.push(key.round(skin)?);
    // Anode: a strip of copper that goes into solution as fast as the key is covered.
    let mut anode = Surf::block(v(-0.0285, 0.012, -0.009), v(-0.0272, 0.112, 0.009), 0.0003);
    anode.map(|p| v(p.x - 0.012 * smooth(0.094, 0.112, p.y), p.y, p.z));
    parts.push(anode.with(metal("Cu", 0.22)?)?);
    // Glass rod across the rim, wires and clips.
    let y = high + wall * 0.5 + 0.003;
    let rod = Surf::tube(
        &[v(-0.004, y, 0.052), v(0.0, y, 0.0), v(0.004, y, -0.052)],
        20,
        |_| 0.003,
    );
    parts.push(rod.round(stuff::pine(0.2, 632)?)?);
    let wire = |list: &[[f64; 3]]| {
        let p: Vec<V> = list.iter().map(|a| v(a[0], a[1], a[2])).collect();
        // Smooth curve through the points.
        let mut fine = Vec::new();
        for w in 0..p.len() - 1 {
            let a = p[w.saturating_sub(1)];
            let (b, c) = (p[w], p[w + 1]);
            let d = p[(w + 2).min(p.len() - 1)];
            for i in 0..12 {
                let t = f64::from(i) / 12.0;
                fine.push(
                    (b * 2.0
                        + (c - a) * t
                        + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                        + (b * 3.0 - a - c * 3.0 + d) * (t * t * t))
                        * 0.5,
                );
            }
        }
        fine.push(p[p.len() - 1]);
        fine
    };
    let hook = Surf::tube(
        &wire(&[
            [x0, 0.0885, 0.014],
            [x0 - 0.001, 0.096, 0.010],
            [0.0035, y + 0.0038, 0.002],
            [-0.0035, y, 0.001],
            [0.001, y - 0.004, 0.0],
        ]),
        10,
        |_| 0.00055,
    );
    parts.push(hook.round(metal("Cu", 0.15)?)?);
    let (mut black, mut red) = (Surf::default(), Surf::default());
    black.add(Surf::tube(
        &wire(&[
            [x0, 0.097, 0.009],
            [0.030, 0.112, 0.012],
            [0.062, 0.060, 0.030],
            [0.085, 0.0016, 0.010],
            [0.14, 0.0016, -0.03],
            [0.24, 0.0016, -0.02],
        ]),
        12,
        |_| 0.0015,
    ));
    red.add(Surf::tube(
        &wire(&[
            [-0.0405, 0.108, 0.0],
            [-0.060, 0.115, 0.006],
            [-0.078, 0.060, 0.018],
            [-0.095, 0.0016, 0.0],
            [-0.14, 0.0016, -0.04],
            [-0.24, 0.0016, -0.03],
        ]),
        12,
        |_| 0.0015,
    ));
    red.add(Surf::block(
        v(-0.0455, 0.1005, -0.004),
        v(-0.0345, 0.110, 0.014),
        0.001,
    ));
    parts.push(black.round(stuff::glaze([0.018, 0.018, 0.02], 0.3, 633)?)?);
    parts.push(red.round(stuff::glaze([0.42, 0.025, 0.02], 0.3, 634)?)?);
    super::nook(cx, parts.into())
}

pub(super) const COPPER_PLATING: Phenomenon = Phenomenon {
    id: "copper_plating",
    label: "鉄の鍵の銅めっき",
    group: Group::Electric,
    terms: &["PH-11-053", "PH-11-013"],
    about: "硫酸銅の青い液の中で、銅イオンが電子を受け取って鍵の表面に付く。流した電気の量から膜の厚さを求め、膜の干渉と吸収で鉄の灰色が銅の色へ変わる。先の方が厚いという分布は決まった形。電源は写っていない",
    inputs: &[
        input("current", "電流密度", "mA/cm²", 10.0, 0.0, 50.0),
        input("salt", "硫酸銅の濃さ", "mol/L", 0.03, 0.005, 1.2),
        super::BACKDROP,
    ],
    duration: Some(40.0),
    view: View::new(
        [0.020, 0.165, 0.255],
        [-0.002, 0.086, 0.000],
        33.0,
        super::CLOUDY,
    ),
    build: copper_plating,
};

// ---------------------------------------------------------------- precipitate

/// Scattering (1/m) of the silver chloride that forms where `silver` and `chloride` (mol/m³) have met.
///
/// Terms: PH-11-019
fn milk(silver: f64, chloride: f64) -> Result<f64, String> {
    if silver <= 0.0 || chloride <= 0.0 {
        return Ok(0.0);
    }
    // Solubility product 1.8·10⁻¹⁰ (mol/L)²; 25.8 cm³/mol; grains of 0.25 µm with a scattering efficiency
    // of 2.5 (sizes unverified).
    let s = precipitate_equilibrium(Quantity::new(silver), Quantity::new(chloride), 1.8e-4)
        .map_err(text)?;
    Ok(3.0 * s.precipitate.value() * 25.8e-6 * 2.5 / (4.0 * 0.25e-6))
}

fn precipitate(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (r, high, wall, level) = (0.034, 0.100, 0.002, 0.075);
    let parts = tumbler(r, high, wall, level, None)?;
    let (silver, chloride) = (cx.get("silver") * 1e3, cx.get("chloride") * 1e3);
    // Four drops of 50 µl from a pipette, one every 1.6 s. Each sinks as a cloud that takes in the water
    // around it: its size grows by a quarter of the way (Morton, Taylor & Turner 1956) and its buoyancy
    // stays the same, so `z² ∝ t`.
    let drop: f64 = 50.0e-9;
    let excess = 170.0 * silver * 1e-3 * 0.8 / 1000.0;
    let sink = (9.81 * excess * drop).sqrt();
    let foot = 0.006;
    let deep = level - foot;
    let table: Vec<f64> = (0..=200)
        .map(|i| {
            // Share of the drop's liquid in the mixture, on a scale of squares.
            let q = (f64::from(i) / 200.0).powi(2);
            milk(silver * q, chloride * (1.0 - q))
        })
        .collect::<Result<_, _>>()?;
    let clouds: Vec<(f64, f64, f64, V)> = (0..cx.count("drops") as u32)
        .filter_map(|i| {
            let age = cx.time - 1.6 * f64::from(i);
            (age > 0.0).then(|| {
                let z = ((0.8 * sink * age / 0.25).sqrt() + 0.004).min(3.0 * deep);
                (
                    z,
                    age,
                    f64::from(i),
                    v(
                        0.004 * f64::from(i % 3) - 0.004,
                        0.0,
                        0.003 * f64::from(i % 2),
                    ),
                )
            })
        })
        .collect();
    let share = |p: V| {
        let mut sum = 0.0;
        for (z, age, i, off) in &clouds {
            let warp = |s: u64, f: f64, a: f64| {
                a * noise(
                    seed + s + *i as u64 * 10,
                    p * f + v(0.0, 0.10 * age, 0.0),
                    4,
                )
            };
            let q = p + v(
                warp(1, 90.0, 0.011),
                warp(2, 90.0, 0.008),
                warp(3, 90.0, 0.011),
            ) * (z / deep).min(1.4);
            let y = level - q.y;
            let d = (q.x - off.x).hypot(q.z - off.z);
            // Ring that rolls up, and the thread it leaves behind.
            let stop = z.min(deep - 0.004);
            let late = (z - stop).max(0.0);
            let size = 0.0025 + 0.25 * stop;
            let wide = size + 0.9 * late;
            let flat = (size * size * size / (wide * wide)).max(0.0035);
            let e = ((d - 0.55 * wide) / (0.5 * wide)).powi(2)
                + ((y - stop + 0.3 * flat) / (0.75 * flat)).powi(2);
            let ring = (-1.4 * e).exp();
            let stem = (-(d / (0.0016 + 0.05 * y.max(0.0))).powi(2)).exp()
                * smooth(-0.001, 0.002, y)
                * smooth(stop, 0.75 * stop, y);
            let volume = PI * PI * 0.55 * wide * 0.5 * wide * 0.75 * flat;
            let fine = 0.35 + 1.3 * (0.5 + 0.5 * noise(seed + 7, q * 420.0, 3)).powi(2);
            sum += (drop / volume) * (ring + 0.30 * stem) * fine;
        }
        sum
    };
    if !clouds.is_empty() {
        let pad = 0.0006;
        let lattice = tabulate(v(-r, foot, -r), v(r, level, r), 130, |p| {
            if p.x.hypot(p.z) > r - pad || p.y < foot + pad || p.y > level - pad {
                return 0.0;
            }
            let q = share(p).clamp(0.0, 1.0).sqrt() * 200.0;
            let i = (q as usize).min(199);
            (table[i] + (table[i + 1] - table[i]) * (q - i as f64)) * 1e-3
        })?;
        let mut volume = Parts::default();
        volume.volumes.push(cloud(
            lattice,
            crate::flat(0.05),
            // Forward scattering with g = 0.6, as the even scattering of the same strength.
            rgb::sampled(|l| 400.0 * (0.55e-6 / l.value()).powf(0.8)),
            Phase::HenyeyGreenstein(HenyeyGreenstein::new(0.0).map_err(text)?),
        )?);
        volume.primitives = parts;
        // Pipette above the surface.
        let glass = Surf::tube(
            &[
                v(0.0, 0.088, 0.0),
                v(0.0035, 0.100, 0.001),
                v(0.018, 0.150, 0.005),
                v(0.038, 0.216, 0.010),
            ],
            28,
            |i| [0.0011, 0.0020, 0.0036, 0.0036][i],
        );
        volume.primitives.push(glass.round(super::pane(8.0e-4)?)?);
        return super::nook(cx, volume);
    }
    super::nook(cx, parts.into())
}

pub(super) const PRECIPITATE: Phenomenon = Phenomenon {
    id: "precipitate",
    label: "白くにごる沈殿（塩化銀）",
    group: Group::Matter,
    terms: &["PH-11-019"],
    about: "食塩水に硝酸銀の液を落とすと、溶解度積を超えた分が塩化銀の細かい粒になって白くにごる。粒の量は場所ごとの混ざり方から計算し、雲は周りの水を取り込みながら沈む（相似則）。雲の細かい乱れは乱数",
    inputs: &[
        input("silver", "落とす硝酸銀の濃さ", "mol/L", 0.02, 0.0, 0.2),
        input("chloride", "食塩水の濃さ", "mol/L", 0.05, 0.0, 1.0),
        input("drops", "しずくの数", "1", 4.0, 0.0, 8.0),
        SEED,
        super::BACKDROP,
    ],
    duration: Some(12.0),
    view: View::new(
        [0.015, 0.135, 0.270],
        [0.000, 0.084, 0.000],
        28.0,
        super::CLOUDY,
    ),
    build: precipitate,
};

// ---------------------------------------------------------------- indicator

/// pH of 10 ml of a solution after `base` mmol/L of strong base (negative: acid) was added; `buffer` is the
/// concentration (mol/m³) of phosphate, half of it already neutralised.
///
/// Terms: PH-11-014, PH-11-015, PH-11-041
fn ph(buffer: f64, base: f64) -> Result<f64, String> {
    let (acid, start) = if buffer > 0.0 {
        // Second step of phosphoric acid, pKₐ 7.2.
        (
            ProtolyteSystem::new(&[Quantity::new(7.2)], Quantity::new(buffer)),
            0.5 * buffer,
        )
    } else {
        // Carbon dioxide of the air would only blur the jump of pure water; it is left out.
        (
            ProtolyteSystem::new(&[Quantity::new(7.2)], Quantity::new(1e-6)),
            0.0,
        )
    };
    Ok(solve_ph(
        &acid.map_err(text)?,
        Quantity::new(start + base),
        Quantity::new(14.0),
    )
    .map_err(text)?
    .ph
    .value())
}

/// Absorption (1/m) of bromothymol blue, pKₐ 7.1: yellow with its proton, blue without (band positions 433
/// and 617 nm; strengths unverified).
fn thymol(ph: f64) -> impl Fn(f64) -> f64 {
    let open = 1.0 / (1.0 + 10f64.powf(7.1 - ph));
    let band = |l: f64, c: f64, w: f64| (-0.5 * ((l - c) / w).powi(2)).exp();
    move |l| {
        85.0 * ((1.0 - open) * 0.62 * band(l, 433.0, 38.0)
            + open * (1.15 * band(l, 617.0, 40.0) + 0.16 * band(l, 400.0, 28.0)))
    }
}

fn indicator(cx: &Cx) -> Result<Parts, String> {
    let n = 7;
    let (r, high, wall) = (0.0078, 0.105, 0.0009);
    let step = cx.get("step");
    let mut parts: Vec<Primitive> = Vec::new();
    let gap = 0.0235;
    let rows = [(0.0, 0.021), (cx.get("buffer"), -0.021)];
    for (row, (buffer, z)) in rows.into_iter().enumerate() {
        for i in 0..n {
            let base = step * f64::from(i - n / 2) / f64::from(n / 2);
            let p = ph(buffer, base)?;
            let level = 0.068 + 0.0016 * f64::from((i * 5 + row as i32 * 3) % 4);
            let tube = tumbler(r, high, wall, level, Some(medium(thymol(p), |_| 0.0, 0.0)?))?;
            let y = if row == 0 { 0.0095 } else { 0.0265 };
            parts.extend(moved(tube, v(gap * f64::from(i - n / 2), y, z))?);
        }
    }
    // Rack of two steps with a board that holds the tubes.
    let wide = 0.5 * gap * f64::from(n) + 0.008;
    let mut rack = Surf::default();
    rack.add(Surf::block(
        v(-wide, 0.0, 0.001),
        v(wide, 0.0093, 0.041),
        0.0015,
    ));
    rack.add(Surf::block(
        v(-wide, 0.0, -0.041),
        v(wide, 0.0263, -0.001),
        0.0015,
    ));
    for (y, z) in [(0.043, 0.021), (0.060, -0.021)] {
        // Bars before and behind the tubes.
        for s in [-1.0, 1.0] {
            let c = z + s * (r + wall + 0.0030);
            rack.add(Surf::block(
                v(-wide, y, c - 0.0024),
                v(wide, y + 0.006, c + 0.0024),
                0.001,
            ));
        }
    }
    for s in [-1.0, 1.0] {
        let (a, b) = (s * (wide + 0.003) - 0.003, s * (wide + 0.003) + 0.003);
        rack.add(Surf::block(v(a, 0.0, 0.0), v(b, 0.054, 0.041), 0.001));
        rack.add(Surf::block(v(a, 0.0, -0.041), v(b, 0.071, 0.0), 0.001));
    }
    parts.push(rack.with(stuff::pine(0.25, 641)?)?);
    super::nook(cx, parts.into())
}

pub(super) const INDICATOR: Phenomenon = Phenomenon {
    id: "indicator",
    label: "指示薬の色と中和（BTB 液）",
    group: Group::Matter,
    terms: &["PH-11-014", "PH-11-015", "PH-11-041"],
    about: "左の酸から右の塩基へ、同じ量ずつ変えた試験管。前の段は水だけで、中和の所で黄から青へ急に飛ぶ。奥の段はリン酸の緩衝液で、緑の間を少しずつ動く。pH は陽子の釣り合いから、色は指示薬の二つの形の割合から計算する",
    inputs: &[
        input(
            "step",
            "両端の試験管に加えた酸・塩基",
            "mmol/L",
            9.0,
            0.0,
            100.0,
        ),
        input("buffer", "奥の段の緩衝液", "mmol/L", 25.0, 1.0, 200.0),
        super::BACKDROP,
    ],
    duration: None,
    view: View::new(
        [-0.020, 0.170, 0.330],
        [0.000, 0.090, 0.000],
        33.0,
        super::CLOUDY,
    ),
    build: indicator,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crystals_are_whole() {
        let volume = |s: Surf| {
            let mut sum = 0.0;
            for t in &s.t {
                let [a, b, c] = t.map(|i| s.v[i as usize]);
                sum += a.dot(b.cross(c)) / 6.0;
            }
            sum
        };
        assert!((volume(habit(0.5, 9.0, |_| 1.0)) - 1.0).abs() < 1e-9);
        // Octahedron with faces at the distance 1.
        assert!((volume(habit(9.0, 1.0, |_| 1.0)) - 4.0 * 3f64.sqrt()).abs() < 1e-9);
    }

    /// Common tables: alum 57 g and salt 37 g in 100 g of water at 60 °C (alum as the hydrate; unverified).
    #[test]
    fn alum_dissolves_better_when_hot() {
        let (salt, alum) = (soluble(SALT, 60.0).unwrap(), soluble(ALUM, 60.0).unwrap());
        assert!((salt - 37.0).abs() < 1.5, "{salt}");
        assert!((alum - 57.0).abs() < 8.0, "{alum}");
        assert!((soluble(ALUM, 25.0).unwrap() - 14.0).abs() < 1e-9);
    }

    /// 10 mA/cm² lay down 2.2 µm in ten minutes (Faraday).
    #[test]
    fn copper_follows_faraday() {
        assert!((plated(100.0, 600.0).unwrap() / 2.205e-6 - 1.0).abs() < 2e-3);
    }

    #[test]
    fn silver_chloride_needs_both() {
        assert_eq!(milk(0.0, 50.0).unwrap(), 0.0);
        // Below the solubility product nothing falls out: 0.005 · 0.005 < 1.8·10⁻⁴ (mol/m³)².
        assert!(milk(0.005, 0.005).unwrap() < 1e-6);
        assert!((milk(10.0, 50.0).unwrap() / (7.5e6 * 10.0 * 25.8e-6) - 1.0).abs() < 1e-3);
    }

    /// Water jumps from acid to base; the buffer follows Henderson and Hasselbalch.
    #[test]
    fn a_buffer_holds() {
        assert!((ph(0.0, -3.0).unwrap() - 2.523).abs() < 0.01);
        assert!((ph(0.0, 3.0).unwrap() - 11.477).abs() < 0.01);
        let p = ph(25.0, 3.0).unwrap();
        assert!((p - (7.2 + (15.5f64 / 9.5).log10())).abs() < 0.01, "{p}");
    }
}
