//! Standing waves of sound in a tube: Rubens' row of flames and Kundt's figures of dust.
//!
//! Terms: PH-17-011, PH-17-012, PH-17-003, PH-17-006

use std::f64::consts::PI;
use std::sync::Arc;

use echo_acoustics::instruments::tube::open_open_frequency;
use echo_atmos::thunderstorm::thunder::sound_speed;
use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Velocity};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::{ScalarField, VolumeEmission};
use rayon::prelude::*;

use super::{table, text};
use crate::fields::{cloud, tabulate};
use crate::fire::sooty;
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{band, bare, clear, layer, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, library, phases, stuff};

/// Speed of sound in a gas of the ratio `gamma` of heats and the molar mass (kg/mol).
fn speed(cx: &Cx, gamma: f64, molar: f64, celsius: f64) -> Result<f64, String> {
    Ok(sound_speed(
        gamma,
        Quantity::new(molar),
        Quantity::new(cx.gas_constant()?),
        Quantity::new(celsius + 273.15),
    )
    .map_err(text)?
    .value())
}

/// Propane at room temperature: ratio of heats, molar mass (kg/mol), density (kg/m³). Usual values of
/// tables, unverified.
const PROPANE: (f64, f64, f64) = (1.13, 0.044_10, 1.83);

/// Mean of `sqrt(max(rest + swing·cos, 0))` over a period: the flow through a hole goes with the root of
/// the pressure difference (Bernoulli), and no gas leaves while the pressure is below that of the air.
fn mean_root(rest: f64, swing: f64) -> f64 {
    let n = 720;
    (0..n)
        .map(|i| {
            let c = (2.0 * PI * (f64::from(i) + 0.5) / f64::from(n)).cos();
            (rest + swing * c).max(0.0).sqrt()
        })
        .sum::<f64>()
        / f64::from(n)
}

/// Height (m) of the laminar flame of propane from a round hole that gives `flow` (m³/s): Roper (1977),
/// `L = 1330 Q / ln(1 + 1/S)`, with 23.8 parts of air to one of propane. The constant is the measured
/// one as textbooks quote it, unverified.
///
/// Terms: PH-12-004
fn flame_height(flow: f64) -> f64 {
    1330.0 * flow / (1.0 + 1.0 / 23.8f64).ln()
}

/// Flames above the holes: place along the tube and height, m.
fn flames(cx: &Cx) -> Result<(f64, f64, Vec<[f64; 2]>), String> {
    let long = cx.get("length");
    let mode = cx.count("mode").max(1) as u32;
    let c = speed(cx, PROPANE.0, PROPANE.1, 20.0)?;
    // Both ends are closed, one by the skin of the loudspeaker. A tube open at both ends has the same
    // resonances, with the places of rest and of motion exchanged.
    let tone = open_open_frequency(Velocity::new(c), Length::new(long), mode)
        .map_err(text)?
        .value();
    let r = 0.5e-3 * cx.get("hole");
    // Contraction of the jet behind a sharp-edged hole.
    let area = 0.61 * PI * r * r;
    let count = ((long - 0.08) / (cx.get("pitch") * 1e-3)) as u32;
    let k = 2.0 * PI * tone / c;
    let list = (0..=count)
        .map(|i| {
            let x = (f64::from(i) - 0.5 * f64::from(count)) * cx.get("pitch") * 1e-3;
            let swing = cx.get("sound") * (k * (x + 0.5 * long)).cos();
            let flow = area * (2.0 / PROPANE.2).sqrt() * mean_root(cx.get("supply"), swing);
            [x, flame_height(flow)]
        })
        .collect();
    Ok((tone, c, list))
}

fn rubens_tube(cx: &Cx) -> Result<Parts, String> {
    let long = cx.get("length");
    let (_, _, flames) = flames(cx)?;
    let radius = 0.030;
    let axis = 0.115;
    let top = axis + radius;
    let zs = 0.04;
    // Thin column of gas that hot air pulls up (a = 25 m/s², Roper's 0.6 g (T/T₀ − 1)) while it spreads
    // (2.5·10⁻⁴ m²/s for the hot gas): width² = 4 D sqrt(y / 2a). The fuel left in its middle falls as
    // 1/y and reaches the mixture that burns at the height of the flame. Neighbours add up.
    let pull = 25.0;
    let high = flames.iter().fold(0.0f64, |a, f| a.max(f[1]));
    let pitch = cx.get("pitch") * 1e-3;
    let reach = (0.02 / pitch).ceil() as i64;
    let mix = |p: V| {
        let y = (p.y - top).max(4e-4);
        let wide2 = 4.0 * 2.5e-4 * (y / (2.0 * pull)).sqrt();
        let near = ((p.x - flames[0][0]) / pitch).round() as i64;
        (near - reach..=near + reach)
            .filter_map(|i| usize::try_from(i).ok().and_then(|i| flames.get(i)))
            .map(|f| {
                let (dx, dz) = (p.x - f[0], p.z);
                zs * f[1] / y * (-(dx * dx + dz * dz) / wide2).exp()
            })
            .sum::<f64>()
            .min(1.0)
    };
    let peak = cx.get("temperature");
    let heat = |z: f64| {
        let up = (z / zs).min((1.0 - z) / (1.0 - zs)).clamp(0.0, 1.0);
        300.0 + (peak - 300.0) * up
    };
    let soot = cx.get("soot") * 1e-6;
    let half = 0.5 * long;
    let (lo, hi) = (
        v(-half, top + 2e-4, -0.013),
        v(half, top + 1.9 * high + 0.01, 0.013),
    );
    let nodes = (long / 1.1e-3) as usize;
    let share = tabulate(lo, hi, nodes, |p| {
        let x = mix(p) / zs - 1.0;
        if x <= 0.0 {
            return 0.0;
        }
        // Soot grows on the rich side of the sheet, on the way up.
        soot * 4.0 * (x * (1.0 - x)).max(0.0) * ((p.y - top) / 0.03).min(1.0)
    })?;
    let kelvin = tabulate(lo, hi, nodes, |p| heat(mix(p)))?;
    // The foot of the flame shines blue with the radicals of the sheet.
    let foot = v(hi.x, top + 0.02, hi.z);
    let blue = tabulate(lo, foot, nodes, |p| {
        let x = (mix(p) / zs - 1.0) / 0.3;
        (-0.5 * x * x).exp() * (1.0 - (p.y - top) / 0.02).max(0.0)
    })?;
    let blue = Arc::new(blue);
    let swan = {
        let (a, b, c) = (band(431.4, 5.0), band(473.7, 6.0), band(516.5, 6.0));
        crate::rgb::sampled(|l| 6.0e8 * (a.eval(l) + 0.25 * b.eval(l) + 0.6 * c.eval(l)))
    };
    let glow = cloud((*blue).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(blue, swan));
    // The tube with its holes, the end cap with the gas pipe, and the loudspeaker.
    let turn = |mut s: Surf, x: f64| {
        s.map(|p| v(p.y + x, axis + p.z, p.x));
        s
    };
    let tube = turn(
        Surf::lathe(
            &[
                (0.0, -half),
                (radius - 0.0015, -half),
                (radius, -half + 0.0015),
                (radius, half - 0.0015),
                (radius - 0.0015, half),
                (0.0, half),
            ],
            96,
        ),
        0.0,
    );
    let mut holes = Surf::default();
    let r = 0.5e-3 * cx.get("hole");
    for f in &flames {
        let mut h = Surf::lathe(&[(r, 0.0), (0.0, 0.0)], 12);
        h.map(|p| p + v(f[0], top + 6e-5, 0.0));
        holes.add(h);
    }
    let mut bands = Surf::default();
    for x in [-half + 0.012, half - 0.012] {
        bands.add(turn(
            Surf::lathe(
                &[
                    (radius, -0.012),
                    (radius + 0.003, -0.011),
                    (radius + 0.003, 0.011),
                    (radius, 0.012),
                ],
                96,
            ),
            x,
        ));
    }
    let pipe = Surf::tube(
        &[
            v(half - 0.001, axis, 0.0),
            v(half + 0.02, axis, 0.0),
            v(half + 0.05, axis - 0.012, 0.004),
            v(half + 0.075, axis - 0.045, 0.012),
            v(half + 0.085, axis - 0.08, 0.02),
            v(half + 0.09, 0.012, 0.035),
            v(half + 0.10, 0.006, 0.08),
            v(half + 0.10, 0.006, 0.40),
        ],
        24,
        |_| 0.006,
    );
    let mut feet = Surf::default();
    for x in [-0.55 * half, 0.55 * half] {
        feet.add(Surf::block(
            v(x - 0.012, 0.0, -0.055),
            v(x + 0.012, 0.02, 0.055),
            0.002,
        ));
        for s in [-1.0, 1.0] {
            let mut arm = Surf::block(v(-0.010, 0.0, -0.007), v(0.010, 0.098, 0.007), 0.0015);
            let (sin, cos) = (0.42f64 * -s).sin_cos();
            arm.map(|p| {
                v(
                    x + p.x,
                    0.014 + p.y * cos - p.z * sin * s * s,
                    s * 0.049 + p.z * cos + p.y * sin,
                )
            });
            feet.add(arm);
        }
    }
    let speaker = Surf::block(
        v(-half - 0.13, 0.0, -0.075),
        v(-half - 0.001, 0.20, 0.075),
        0.004,
    );
    Ok(Parts {
        primitives: vec![
            tube.round(metal("Cu", 0.16)?)?,
            bands.round(metal("Cr", 0.12)?)?,
            holes.with(stuff::glaze([0.01, 0.01, 0.01], 0.4, 501)?)?,
            pipe.round(stuff::glaze([0.42, 0.13, 0.03], 0.35, 502)?)?,
            feet.with(stuff::pine(0.4, 503)?)?,
            speaker.with(stuff::walnut(0.7, 504)?)?,
        ],
        volumes: vec![sooty(cx, share, kelvin)?, glow],
        ..Parts::default()
    })
}

pub(in crate::waves) const RUBENS_TUBE: Phenomenon = Phenomenon {
    id: "rubens_tube",
    label: "ルーベンスの炎の管",
    group: Group::Fire,
    terms: &["PH-17-011", "PH-17-012"],
    about: "プロパンを満たした管をスピーカーで共鳴させる。穴から出るガスは管の中の圧力の平方根で決まり、\
            負の間は出ない。その 1 周期の平均から各穴の炎の高さを計算する（ローパーの層流炎の式）。\
            強い音では圧力の腹で高く、弱い音では腹で低くなる。隣の炎とは燃料の割合を足し合わせる。\
            音は平均して扱い、炎のゆらぎと、穴の空気の慣性、吸い込んだ空気は入れていない",
    inputs: &[
        input("mode", "共鳴の次数（半波長の数）", "1", 4.0, 1.0, 12.0),
        input("sound", "音圧の振幅", "Pa", 250.0, 0.0, 2000.0),
        input("supply", "ガスの圧力（大気との差）", "Pa", 5.0, 0.5, 100.0),
        input("length", "管の長さ", "m", 1.2, 0.4, 2.0),
        input("hole", "穴の直径", "mm", 1.1, 0.3, 2.0),
        input("pitch", "穴の間隔", "mm", 15.0, 4.0, 40.0),
        input("temperature", "炎の温度", "K", 1900.0, 1200.0, 2300.0),
        input("soot", "すすの量", "ppm", 1.0, 0.0, 10.0),
    ],
    duration: None,
    view: View::new([0.28, 0.33, 1.42], [-0.01, 0.165, 0.0], 38.0, Light::Dark),
    build: rubens_tube,
};

/// Dust in the tube at `x` from the closed end: area of the heap (m²) without ripples.
struct Dust {
    /// Wave number of the sound, 1/m.
    k: f64,
    /// Amplitude of the velocity over the one that just moves the dust.
    drive: f64,
    /// Mean of the weights.
    mean: f64,
}

impl Dust {
    fn new(k: f64, drive: f64) -> Self {
        let mut d = Self {
            k,
            drive,
            mean: 1.0,
        };
        let n = 2000;
        d.mean = (0..n)
            .map(|i| d.share(PI / k * (f64::from(i) + 0.5) / f64::from(n)))
            .sum::<f64>()
            / f64::from(n);
        d
    }

    /// Dust at `x` over its mean. It wanders off where the air shakes it and stays where the air is at
    /// rest; a little is held back by the glass.
    fn share(&self, x: f64) -> f64 {
        let u = self.drive * (self.k * x).sin();
        ((-u * u).exp() + 0.10) / self.mean
    }
}

/// Height of a level heap of the cross section `area` in a tube of the radius `r`.
fn heap(area: f64, r: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, r);
    for _ in 0..40 {
        let h = 0.5 * (lo + hi);
        let full = r * r * (1.0 - h / r).acos() - (r - h) * (2.0 * r * h - h * h).sqrt();
        if full < area { lo = h } else { hi = h }
    }
    0.5 * (lo + hi)
}

fn kundt_tube(cx: &Cx) -> Result<Parts, String> {
    let c = speed(cx, 1.4, 0.028_96, cx.get("celsius"))?;
    let tone = cx.get("tone");
    let mode = cx.count("mode").max(1) as u32;
    // The piston stands where the tube resounds: a rod that hardly moves on the other side.
    let long = f64::from(mode) * c / (2.0 * tone);
    let (inner, outer) = (0.0165, 0.0185);
    let axis = 0.075;
    let k = 2.0 * PI * tone / c;
    let dust = Dust::new(k, cx.get("drive"));
    let seed = cx.count("seed") as u64;
    let area = cx.get("dust") * 1e-6;
    // Dust that starts evenly strewn drifts within about half a second (order of magnitude, unverified).
    let gone = 1.0 - (-cx.time / 0.5).exp();
    let ripple = cx.get("ripple") * 1e-3;
    let rate = |x: f64| {
        let still = 1.0 + 0.25 * noise(seed, v(x * 60.0, 0.0, 0.0), 3);
        still * (1.0 - gone) + dust.share(x) * gone
    };
    // Ribs across the tube where the air moves: they are as high as the dust allows and vanish in the
    // heaps at rest.
    let level = |x: f64, z: f64| {
        let bend = 0.35 * ripple * noise(seed + 1, v(x * 90.0, 0.0, z * 60.0), 2);
        let wave = (2.0 * PI * (x + bend) / ripple).cos();
        let moved = (k * x).sin().abs();
        let rib = 0.5 * (1.0 + wave);
        let rib = 8.0 / 3.0 * rib * rib;
        let depth = gone * ((moved - 0.35) / 0.25).clamp(0.0, 1.0);
        heap(area * rate(x) * (1.0 - depth + depth * rib), inner)
    };
    let (nx, nz) = ((long / 2.5e-4) as usize, 40usize);
    let floor = |z: f64| inner - (inner * inner - z * z).sqrt();
    let wide = 0.95 * inner;
    let heights: Vec<f64> = (0..=nx)
        .into_par_iter()
        .flat_map_iter(|i| {
            let x = long * i as f64 / nx as f64;
            (0..=nz).map(move |j| (x, wide * (2.0 * j as f64 / nz as f64 - 1.0)))
        })
        .map(|(x, z)| {
            let h = level(x, z) * (1.0 + 0.22 * noise(seed + 2, v(x, 0.0, z) * 900.0, 3));
            h - floor(z)
        })
        .collect();
    // Only where there is dust.
    let at = |i: usize, j: usize| heights[i * (nz + 1) + j];
    let bottom = axis - inner;
    let mut bed = Surf::default();
    for i in 0..=nx {
        for j in 0..=nz {
            let z = wide * (2.0 * j as f64 / nz as f64 - 1.0);
            bed.v.push(v(
                long * i as f64 / nx as f64 - 0.5 * long,
                bottom + floor(z) + at(i, j).max(-1e-4) + 5e-5,
                z,
            ));
        }
    }
    let id = |i: usize, j: usize| (i * (nz + 1) + j) as u32;
    for i in 0..nx {
        for j in 0..nz {
            let most = at(i, j)
                .max(at(i + 1, j))
                .max(at(i, j + 1))
                .max(at(i + 1, j + 1));
            if most > 0.0 {
                bed.push(id(i, j), id(i, j + 1), id(i + 1, j + 1));
                bed.push(id(i, j), id(i + 1, j + 1), id(i + 1, j));
            }
        }
    }
    // Loose grains on top and a few on the bare glass.
    let rng = Rng::new(seed, 0x4B55);
    let grains: Vec<HerdCopy> = (0..cx.count("grains") as u32)
        .into_par_iter()
        .filter_map(|n| {
            let u = |k| rng.uniform_f64(n, 0, k);
            let x = long * u(0);
            let z = wide * (2.0 * u(1) - 1.0) * 0.75;
            let (i, j) = (
                (x / long * nx as f64) as usize,
                ((z / wide + 1.0) * 0.5 * nz as f64) as usize,
            );
            let h = at(i.min(nx), j.min(nz));
            if h < 0.0 && u(2) > 0.05 {
                return None;
            }
            Some(HerdCopy {
                mesh: n % 4,
                rotation: upright(v(u(3) - 0.5, u(4), u(5) - 0.5), 6.0 * u(6)),
                scale: (0.08 + 0.16 * u(7) * u(7)) * 1e-3,
                position: v(x - 0.5 * long, bottom + floor(z) + h.max(0.0) + 1.2e-4, z),
            })
        })
        .collect();
    let stones = (0..4u64)
        .map(|q| {
            let mut s = Surf::lathe(
                &[(0.0, -1.0), (0.8, -0.6), (1.0, 0.1), (0.7, 0.7), (0.0, 1.0)],
                6,
            );
            s.map(|p| p * (1.0 + 0.35 * noise(900 + q, p * 1.5, 2)));
            shared(s, false)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let turn = |profile: &[(f64, f64)], sides: usize| {
        let mut s = Surf::lathe(profile, sides);
        s.map(|p| v(p.y, axis + p.z, p.x));
        s
    };
    // Open glass tube that is longer than the column of air in it.
    // The wall is one surface that reflects like its two faces, as for the light bulb: light goes
    // straight on.
    let end = 0.5 * long + 0.05;
    let glass = turn(&[(outer, -end), (outer, end)], 128);
    let mut rims = Surf::default();
    for x in [-end, end] {
        let r = 0.5 * (inner + outer);
        let ring: Vec<V> = (0..=96)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 96.0).sin_cos();
                v(x, axis + r * s, r * c)
            })
            .collect();
        rims.add(Surf::tube(&ring, 10, |_| 0.5 * (outer - inner)));
    }
    let pane = library::clear("N-BK7")?;
    let wall = layer(
        |l| pane.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(outer - inner),
    );
    let disc = |x: f64, rod: f64| {
        let r = inner - 0.0006;
        let (a, b) = (x.min(x + rod), x.max(x + rod));
        let mut s = turn(
            &[
                (0.0, x - 0.003),
                (r - 0.0005, x - 0.003),
                (r, x - 0.0025),
                (r, x + 0.0025),
                (r - 0.0005, x + 0.003),
                (0.0, x + 0.003),
            ],
            64,
        );
        s.add(turn(&[(0.0, a), (0.004, a), (0.004, b), (0.0, b)], 32));
        s
    };
    let mut pistons = disc(-0.5 * long - 0.003, -0.16);
    pistons.add(disc(0.5 * long + 0.003, 0.16));
    let mut stands = Surf::default();
    for x in [-0.36 * long, 0.36 * long] {
        for s in [-1.0, 1.0] {
            stands.add(Surf::block(
                v(x - 0.011, 0.0, s * 0.026 - 0.012),
                v(x + 0.011, axis - 0.004, s * 0.026 + 0.0075 * s + 0.0045),
                0.002,
            ));
        }
        stands.add(Surf::block(
            v(x - 0.011, 0.018, -0.03),
            v(x + 0.011, axis - outer, 0.03),
            0.001,
        ));
    }
    let cork = stuff::Kit {
        tones: [[0.27, 0.15, 0.07], [0.5, 0.32, 0.17], [0.66, 0.47, 0.29]]
            .iter()
            .map(|&c| crate::rgb::reflectance(c))
            .collect(),
        tone: stuff::grain(
            0.5,
            (0.0, 1.0),
            vec![stuff::fractal([0.0009; 3], 4, 0.55, 511)],
        ),
        index: 1.2,
        alpha: stuff::grain(0.85, (0.5, 0.95), Vec::new()),
        relief: Some(stuff::grain(
            0.0,
            (-1.0, 1.0),
            vec![stuff::fractal([0.0007; 3], 3, 1.4e-4, 512)],
        )),
        through: 0.0,
        lying: true,
    }
    .made()?;
    let mut primitives = table(2)?;
    primitives.extend([
        glass.round(bare(vec![wall]))?,
        rims.round(clear("N-BK7")?)?,
        bed.round(cork.clone())?,
        herd(stones, grains, cork),
        pistons.with(metal("Cu", 0.15)?)?,
        stands.with(stuff::walnut(0.5, 513)?)?,
    ]);
    Ok(primitives.into())
}

pub(in crate::waves) const KUNDT_TUBE: Phenomenon = Phenomenon {
    id: "kundt_tube",
    label: "クントの管の粉の縞",
    group: Group::Matter,
    terms: &["PH-17-011", "PH-17-003", "PH-17-006", "PH-17-012"],
    about: "空気の温度から音速を、音の高さから波長を計算し、両端を閉じた管が共鳴する長さにピストンを置く。\
            コルクの粉は空気が激しく動く所から去り、動かない節に半波長ごとの山を作る。粉の量は保存する。\
            腹に立つ細かい縞の間隔、粉が動く速さと寄る早さは代表値（未照合）で、縞の乱れと粒の散らばりは乱数。\
            ガラスの壁は反射だけを入れ、光の曲がりは省いた",
    inputs: &[
        input("tone", "音の高さ", "Hz", 2000.0, 500.0, 6000.0),
        input("mode", "半波長の数", "1", 5.0, 1.0, 10.0),
        input("celsius", "空気の温度", "°C", 20.0, -20.0, 60.0),
        input(
            "drive",
            "動く速さ（粉が動き出す速さの倍率）",
            "1",
            2.2,
            0.0,
            6.0,
        ),
        input("dust", "粉の量（管の断面で）", "mm²", 12.0, 1.0, 60.0),
        input("ripple", "縞の間隔", "mm", 5.0, 1.0, 20.0),
        input("grains", "上に見える粒の数", "1", 60000.0, 0.0, 200000.0),
        input("seed", "種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(3.0),
    view: View::new(
        [-0.05, 0.31, 0.24],
        [-0.115, 0.058, 0.0],
        32.0,
        Light::Studio,
    ),
    build: kundt_tube,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Without sound the holes give Bernoulli's flow. A weak sound lowers the mean of the root by
    /// `swing²/16 rest²`; a strong one gives `sqrt(swing)` times the mean of `sqrt(cos)` over its warm
    /// half, `Γ(3/4)/(√π Γ(5/4))/2 = 0.3814`.
    #[test]
    fn flow_through_a_hole_has_its_limits() {
        assert!((mean_root(9.0, 0.0) - 3.0).abs() < 1e-12);
        let weak = mean_root(1.0, 0.1);
        assert!((weak - (1.0 - 0.01 / 16.0)).abs() < 1e-5, "{weak}");
        let strong = mean_root(1e-9, 100.0) / 10.0;
        assert!((strong - 0.3814).abs() < 1e-3, "{strong}");
    }

    /// Flames of a strong sound stand high at the closed ends and every half wave, 0.3 m apart.
    #[test]
    fn flames_repeat_every_half_wave() {
        let cx = |given: &[(String, f64)]| {
            Cx::new(library::params(), RUBENS_TUBE.inputs, given, 0.0).unwrap()
        };
        let (tone, c, list) = flames(&cx(&[])).unwrap();
        // Ideal gas with the molar heat of propane, 73.6 J/(mol K) at 25 °C (usual value of tables,
        // unverified): γ = cp / (cp − R), about 249 m/s at 20 °C.
        let gamma = 73.6 / (73.6 - 8.314_46);
        let ideal = (gamma * 8.314_46 * 293.15 / 0.044_10f64).sqrt();
        assert!((c / ideal - 1.0).abs() < 0.005, "{c} {ideal}");
        assert!((tone * 0.6 / c - 1.0).abs() < 1e-9, "{tone}");
        let peaks: Vec<f64> = (1..list.len() - 1)
            .filter(|&i| list[i][1] > list[i - 1][1] && list[i][1] >= list[i + 1][1])
            .map(|i| list[i][0])
            .collect();
        assert_eq!(peaks.len(), 3, "{peaks:?}");
        assert!((peaks[1] - peaks[0] - 0.3).abs() < 0.011, "{peaks:?}");
        // The other way round when the sound is weak.
        let (_, _, soft) = flames(&cx(&[("sound".into(), 5.0)])).unwrap();
        let middle = soft.len() / 2;
        assert!(soft[middle][1] < soft[middle + 10][1]);
    }

    /// Heaps of dust lie half a wave apart: 85.8 mm at 2 kHz in air of 20 °C (343.2 m/s), and the dust
    /// that leaves the middle is found there.
    #[test]
    fn dust_gathers_at_rest() {
        let cx = Cx::new(library::params(), KUNDT_TUBE.inputs, &[], 0.0).unwrap();
        let c = speed(&cx, 1.4, 0.028_96, 20.0).unwrap();
        assert!((c - 343.2).abs() < 0.5, "{c}");
        let d = Dust::new(2.0 * PI * 2000.0 / c, 2.2);
        assert!(d.share(0.0) > 5.0 * d.share(0.0429));
        assert!((d.share(0.0858) / d.share(0.0) - 1.0).abs() < 1e-3);
        let mean = (0..1000)
            .map(|i| d.share(0.0858 * f64::from(i) / 1000.0))
            .sum::<f64>()
            / 1000.0;
        assert!((mean - 1.0).abs() < 1e-2, "{mean}");
    }

    /// A heap up to the axis fills half of the tube.
    #[test]
    fn heaps_have_their_area() {
        let r = 0.0165;
        assert!((heap(0.5 * PI * r * r, r) / r - 1.0).abs() < 1e-6);
    }
}
