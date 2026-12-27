//! A plucked string of a guitar as the shutter sees it.
//!
//! Terms: PH-17-035, PH-17-038, PH-17-011

use std::f64::consts::PI;

use echo_acoustics::instruments::string::{ideal_frequency, inharmonicity, stiff_frequency};
use echo_core::math::Mat3;
use echo_core::units::Quantity;
use echo_light::integrator::extended::ToLocal;
use rayon::prelude::*;

use super::{table, text};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, input, phases, rgb, stuff};

/// Length between nut and saddle of a steel-string guitar, m (25.5 inches).
const SCALE: f64 = 0.648;
/// Diameter (mm) and tension (N) of a light set in standard tuning, from the low E to the high e.
/// Representative values of makers' tables, unverified.
const SET: [(f64, f64); 6] = [
    (1.35, 115.0),
    (1.07, 133.0),
    (0.81, 134.0),
    (0.61, 132.0),
    (0.41, 103.0),
    (0.30, 104.0),
];
/// Fundamentals of the standard tuning, Hz (equal temperament on A = 440 Hz).
const PITCH: [f64; 6] = [82.407, 110.0, 146.832, 195.998, 246.942, 329.628];
/// Partials that are followed.
const PARTIALS: u32 = 40;

/// Partials of a plucked string: wave number (1/m), frequency (Hz), height (m) and loss (1/s).
struct Plucked(Vec<[f64; 4]>);

impl Plucked {
    /// String `k` of the set pulled aside by `high` at the share `at` of its length and let go. With
    /// `touch` above 1 a finger rests on the node at that share of the length and only the partials that
    /// are at rest there live on.
    fn new(k: usize, high: f64, at: f64, touch: u32, ring: f64) -> Result<Self, String> {
        let (d, tension) = (SET[k].0 * 1e-3, SET[k].1);
        let mu = tension / (2.0 * SCALE * PITCH[k]).powi(2);
        let first = ideal_frequency(
            Quantity::new(SCALE),
            Quantity::new(tension),
            Quantity::new(mu),
            1,
        )
        .map_err(text)?;
        // Only the steel core of a wound string is stiff: about 0.4 of the diameter (unverified).
        let core = if k < 4 { 0.4 * d } else { d };
        let b = inharmonicity(
            Quantity::new(2.0e11),
            Quantity::new(core),
            Quantity::new(tension),
            Quantity::new(SCALE),
        );
        (1..=PARTIALS)
            .filter(|n| touch < 2 || n % touch == 0)
            .map(|n| {
                let x = f64::from(n);
                let f = stiff_frequency(first, b, n).map_err(text)?.value();
                // Fourier series of the triangle; the losses grow with the number of the partial.
                let height = 2.0 * high / (x * x * PI * PI * at * (1.0 - at)) * (x * PI * at).sin();
                Ok([x * PI / SCALE, f, height, (1.0 + 0.12 * x * x) / ring])
            })
            .collect::<Result<_, String>>()
            .map(Self)
    }

    /// Deflection at `x` metres from the nut, `t` seconds after the release.
    fn at(&self, x: f64, t: f64) -> f64 {
        self.0
            .iter()
            .map(|[k, f, a, loss]| a * (-loss * t).exp() * (k * x).sin() * (2.0 * PI * f * t).cos())
            .sum()
    }
}

/// Half of the width of the body at the distance `x` from the saddle towards the tail (guitar of the
/// size "000"; drawn by eye).
fn outline(x: f64) -> f64 {
    // x, half width.
    const P: [(f64, f64); 11] = [
        (-0.290, 0.0),
        (-0.285, 0.055),
        (-0.265, 0.105),
        (-0.225, 0.137),
        (-0.185, 0.139),
        (-0.115, 0.121),
        (-0.050, 0.150),
        (0.030, 0.190),
        (0.110, 0.176),
        (0.165, 0.105),
        (0.180, 0.0),
    ];
    let i = P.partition_point(|p| p.0 <= x);
    if i == 0 || i == P.len() {
        return 0.0;
    }
    let slope = |i: usize| {
        let (a, b) = (P[i.saturating_sub(1)], P[(i + 1).min(P.len() - 1)]);
        if i == 0 || i == P.len() - 1 {
            0.0
        } else {
            (b.1 - a.1) / (b.0 - a.0)
        }
    };
    let (a, b) = (P[i - 1], P[i]);
    let h = b.0 - a.0;
    let t = (x - a.0) / h;
    let (t2, t3) = (t * t, t * t * t);
    // The ends are round: square root instead of the cubic.
    if i == 1 {
        return b.1 * t.sqrt();
    }
    if i == P.len() - 1 {
        return a.1 * (1.0 - t * t).sqrt();
    }
    a.1 * (2.0 * t3 - 3.0 * t2 + 1.0)
        + h * slope(i - 1) * (t3 - 2.0 * t2 + t)
        + b.1 * (3.0 * t2 - 2.0 * t3)
        + h * slope(i) * (t3 - t2)
}

/// Height of the top of the body above the table, and where the saddle is.
const TOP: f64 = 0.105;
const SADDLE: f64 = 0.5 * SCALE;
/// Middle and radius of the sound hole.
const HOLE: (f64, f64) = (SADDLE - 0.155, 0.05);

/// Height of the strings above the table at `x`.
fn action(x: f64) -> f64 {
    let s = (SADDLE - x) / SCALE;
    TOP + 0.0135 - s * 0.0055
}

/// Side of string `k`: 38 mm apart at the nut, 54 mm at the saddle.
fn lane(k: usize, x: f64) -> f64 {
    let s = (SADDLE - x) / SCALE;
    (k as f64 / 5.0 - 0.5) * (0.054 - 0.016 * s)
}

/// Body, neck and bridge.
fn guitar() -> Result<Vec<crate::Primitive>, String> {
    // Points of the outline seen from the sound hole.
    let n = 360;
    let rim: Vec<V> = (0..n)
        .map(|i| {
            let (s, c) = (2.0 * PI * f64::from(i) / f64::from(n)).sin_cos();
            let inside = |r: f64| (r * s).abs() < outline(HOLE.0 + r * c - SADDLE);
            let mut r = HOLE.1;
            while inside(r + 0.0005) {
                r += 0.0005;
            }
            v(HOLE.0 + r * c, 0.0, -r * s)
        })
        .collect();
    let on = |u: f64| rim[(u * f64::from(n)).round() as usize % n as usize];
    let hole = |u: f64| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        v(HOLE.0 + HOLE.1 * c, 0.0, -HOLE.1 * s)
    };
    let up = |y: f64| v(0.0, y, 0.0);
    // Top, with the edge of the hole 3 mm thick.
    let mut top = Surf::grid(n as usize, 24, true, |u, w| {
        on(u) * (1.0 - w) + hole(u) * w + up(TOP)
    });
    top.add(Surf::grid(n as usize, 1, true, |u, w| {
        hole(u) + up(TOP - 0.003 * w)
    }));
    let mut under = Surf::grid(n as usize, 1, true, |u, w| on(u) + up(TOP * w));
    under.add(Surf::grid(n as usize, 8, true, |u, w| {
        let c = v(HOLE.0, 0.0, 0.0);
        c * (1.0 - w) + on(u) * w + up(0.004)
    }));
    let ring = |r0: f64, r1: f64| {
        Surf::grid(180, 1, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let r = r1 + (r0 - r1) * w;
            v(HOLE.0 + r * c, TOP + 0.0001, -r * s)
        })
    };
    let mut dark = ring(0.0555, 0.0565);
    dark.add(ring(0.0635, 0.0645));
    dark.add(ring(0.0585, 0.0590));
    dark.add(ring(0.0610, 0.0615));
    let binding = Surf::grid(n as usize, 1, true, |u, w| {
        let p = on(u) - v(HOLE.0, 0.0, 0.0);
        v(HOLE.0, TOP + 0.0001, 0.0) + p * (1.0 - 0.018 * w)
    });
    // Fingerboard up to the edge of the hole, with the frets of equal temperament.
    let nut = -SADDLE;
    let end = HOLE.0 - HOLE.1 - 0.002;
    let deep = |x: f64| 0.0215 + 0.0065 * (x - nut) / 0.45;
    let board = |lo: f64, hi: f64| {
        let mut s = Surf::block(v(nut, lo, -1.0), v(end, hi, 1.0), 0.0006);
        s.map(|p| v(p.x, p.y, p.z * deep(p.x)));
        s
    };
    let face = TOP + 0.0060;
    let mut frets = Surf::default();
    for i in 1..=20 {
        let x = SADDLE - SCALE * 2f64.powf(-f64::from(i) / 12.0);
        if x < end - 0.004 {
            let w = deep(x) - 0.0004;
            frets.add(Surf::tube(
                &[v(x, face + 0.0002, -w), v(x, face + 0.0002, w)],
                14,
                |_| 0.0010,
            ));
        }
    }
    let mut dots = Surf::default();
    for i in [5, 7, 9, 12, 15] {
        let at = |i: i32| SADDLE - SCALE * 2f64.powf(-f64::from(i) / 12.0);
        let x = 0.5 * (at(i - 1) + at(i));
        let sides: &[f64] = if i == 12 { &[-0.012, 0.012] } else { &[0.0] };
        for z in sides {
            let mut d = Surf::lathe(&[(0.003, 0.0), (0.0, 0.0)], 32);
            d.map(|p| p + v(x, face + 0.00008, *z));
            dots.add(d);
        }
    }
    let mut neck = Surf::block(
        v(nut - 0.16, TOP - 0.02, -0.022),
        v(0.05, TOP, 0.022),
        0.008,
    );
    neck.add(Surf::block(
        v(0.036, 0.004, -0.022),
        v(0.05, TOP - 0.004, 0.022),
        0.004,
    ));
    let bridge = Surf::block(
        v(SADDLE - 0.012, TOP - 0.001, -0.078),
        v(SADDLE + 0.022, TOP + 0.0085, 0.078),
        0.003,
    );
    let mut bone = Surf::block(
        v(SADDLE - 0.0012, TOP + 0.007, -0.036),
        v(SADDLE + 0.0012, action(SADDLE) - 0.0006, 0.036),
        0.0005,
    );
    bone.add(Surf::block(
        v(nut - 0.005, TOP, -0.0212),
        v(nut, action(nut) - 0.0003, 0.0212),
        0.0005,
    ));
    for k in 0..6 {
        let pin: Vec<(f64, f64)> = (0..=10)
            .map(|i| {
                let (s, c) = (0.5 * PI * f64::from(i) / 10.0).sin_cos();
                (if i == 10 { 0.0 } else { 0.0036 * c }, 0.0030 * s)
            })
            .collect();
        let mut pin = Surf::lathe(&pin, 32);
        pin.map(|p| p + v(SADDLE + 0.0125, TOP + 0.0085, lane(k, SADDLE)));
        bone.add(pin);
    }
    Ok(vec![
        top.with(stuff::wood(
            [0.62, 0.41, 0.2],
            [0.47, 0.27, 0.11],
            0.85,
            481,
        )?)?,
        under.with(stuff::wood(
            [0.2, 0.09, 0.045],
            [0.09, 0.036, 0.02],
            0.9,
            482,
        )?)?,
        dark.with(stuff::glaze([0.02, 0.018, 0.016], 0.12, 483)?)?,
        binding.with(stuff::glaze([0.7, 0.63, 0.48], 0.12, 484)?)?,
        board(TOP, face).with(stuff::wood(
            [0.085, 0.05, 0.034],
            [0.035, 0.02, 0.014],
            0.35,
            485,
        )?)?,
        bridge.with(stuff::wood(
            [0.085, 0.05, 0.034],
            [0.035, 0.02, 0.014],
            0.35,
            486,
        )?)?,
        neck.with(stuff::wood(
            [0.27, 0.13, 0.07],
            [0.17, 0.07, 0.035],
            0.7,
            487,
        )?)?,
        frets.round(metal("Cr", 0.12)?)?,
        dots.with(stuff::glaze([0.78, 0.77, 0.72], 0.1, 488)?)?,
        bone.with(stuff::glaze([0.76, 0.72, 0.6], 0.15, 489)?)?,
    ])
}

/// Colour of string `k`: bronze winding or bare steel.
fn wire(k: usize) -> [f64; 3] {
    if k < 4 {
        [0.66, 0.44, 0.23]
    } else {
        [0.56, 0.55, 0.53]
    }
}

/// Resting string from `a` to `b`, with its winding of round wire.
fn still(k: usize, a: f64, b: f64) -> Surf {
    let r = 0.5e-3 * SET[k].0;
    let turn = if k < 4 { 0.5 * r } else { 0.0 };
    let steps = if k < 4 {
        ((b - a) / (0.2 * turn)) as usize
    } else {
        60
    };
    let path: Vec<V> = (0..=steps)
        .map(|i| {
            let x = a + (b - a) * i as f64 / steps as f64;
            v(x, action(x), lane(k, x))
        })
        .collect();
    Surf::tube(&path, 12, |i| {
        if turn > 0.0 {
            r - 0.12 * turn * (1.0 - (2.0 * PI * path[i].x / turn).cos())
        } else {
            r
        }
    })
}

fn guitar_string(cx: &Cx) -> Result<Parts, String> {
    let k = 6 - cx.count("string").clamp(1, 6);
    let string = Plucked::new(
        k,
        cx.get("pull") * 1e-3,
        cx.get("place"),
        cx.count("touch") as u32,
        cx.get("ring"),
    )?;
    let shutter = cx.get("shutter") * 1e-3;
    let r = 0.5e-3 * SET[k].0;
    // Share of the exposure for which the string covers the place (x, z), seen across the plane in which
    // it swings.
    let (nx, nz) = (260usize, 141usize);
    let clocks = 1600u32;
    let paths: Vec<Vec<f64>> = (0..nx)
        .into_par_iter()
        .map(|i| {
            let x = SCALE * i as f64 / (nx - 1) as f64;
            (0..clocks)
                .map(|j| {
                    let t = cx.time + shutter * (f64::from(j) + 0.5) / f64::from(clocks);
                    string.at(x, t)
                })
                .collect()
        })
        .collect();
    let most = paths.iter().flatten().fold(0.0f64, |a, y| a.max(y.abs()));
    let wide = most + 1.6 * r;
    let cover: Vec<f64> = paths
        .par_iter()
        .flat_map_iter(|path| {
            (0..nz).map(move |j| {
                let z = wide * (2.0 * j as f64 / (nz - 1) as f64 - 1.0);
                path.iter().filter(|y| (z - *y).abs() < r).count() as f64 / path.len() as f64
            })
        })
        .collect();
    // What covers a place for the share f of the time lets 1 − f of the light pass: a haze of the depth
    // −ln(1 − f) across the string.
    let haze = |p: V| {
        let i = ((p.x + SADDLE) / SCALE * (nx - 1) as f64).round() as usize;
        let j = ((p.z / wide + 1.0) * 0.5 * (nz - 1) as f64).round() as usize;
        let f = cover[i.min(nx - 1) * nz + j.min(nz - 1)].min(0.995);
        -(1.0 - f).ln() / (2.0 * r)
    };
    let colour = rgb::reflectance(wire(k));
    let lost = rgb::sampled(|l| 1.0 - colour.eval(l));
    let slope = (action(SADDLE) - action(-SADDLE)) / SCALE;
    let drift = (lane(k, SADDLE) - lane(k, -SADDLE)) / SCALE;
    let blur = stretched(
        (v(-SADDLE, -r, -wide), v(SADDLE, r, wide)),
        [nx, 2, nz],
        haze,
        lost,
        colour,
        phases::hg(0.0)?,
    )?
    .placed(&ToLocal {
        linear: Mat3::from_rows([[1.0, 0.0, 0.0], [-slope, 1.0, 0.0], [-drift, 0.0, 1.0]]),
        translation: v(0.0, -action(0.0), -lane(k, 0.0)),
    });
    let mut primitives = guitar()?;
    primitives.extend(table(1)?);
    for i in 0..6 {
        let bronze = |s: Surf| {
            s.round(if i < 4 {
                stuff::glaze(wire(i), 0.3, 490)?
            } else {
                metal("Fe", 0.12)?
            })
        };
        // Beyond the nut and the saddle every string is at rest.
        primitives.push(bronze(still(i, -SADDLE - 0.12, -SADDLE))?);
        primitives.push(bronze(still(i, SADDLE, SADDLE + 0.0095))?);
        if i != k {
            primitives.push(bronze(still(i, -SADDLE, SADDLE))?);
        }
    }
    Ok(Parts {
        primitives,
        volumes: vec![blur],
        ..Parts::default()
    })
}

pub(in crate::waves) const GUITAR_STRING: Phenomenon = Phenomenon {
    id: "guitar_string",
    label: "はじいたギターの弦",
    group: Group::Matter,
    terms: &["PH-17-035", "PH-17-038", "PH-17-011"],
    about: "はじいた形を 40 個の倍音に分け、それぞれを弦のこわさで少しずれた高さで振動・減衰させる。\
            露光の間に弦がいた割合だけ背景を隠すので、弦は両端の節の間でふくらんだ帯に見える。\
            シャッターを短くすると、角の走る折れ線になる。帯の光の散り方は等方で近似し、\
            弦の張力・減衰は代表値、胴の輪郭は目で決めた形",
    inputs: &[
        input("string", "はじく弦（1 が細い）", "1", 6.0, 1.0, 6.0),
        input("pull", "引いた幅", "mm", 4.0, 0.1, 8.0),
        input("place", "はじく所（端からの割合）", "1", 0.2, 0.05, 0.5),
        input(
            "touch",
            "触れる節（2 で 12 フレット、0 はなし）",
            "1",
            0.0,
            0.0,
            5.0,
        ),
        input("ring", "基音が 1/e になる時間", "s", 3.0, 0.1, 20.0),
        input("shutter", "シャッター", "ms", 33.0, 0.02, 200.0),
    ],
    duration: Some(3.0),
    view: View::new(
        [0.33, 0.27, -0.13],
        [0.09, 0.115, -0.012],
        22.0,
        Light::Day(42.0, 200.0),
    ),
    build: guitar_string,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// d'Alembert: an ideal plucked string is the mean of two triangles that run apart. Half a period
    /// after the release it is the triangle turned upside down and mirrored.
    #[test]
    fn plucked_string_runs_as_two_triangles() {
        let (h, p) = (0.004, 0.2);
        let mut s = Plucked::new(5, h, p, 0, 1e9).unwrap();
        let triangle = |x: f64| {
            let s = (x / SCALE).rem_euclid(2.0);
            let (s, sign) = if s > 1.0 { (2.0 - s, -1.0) } else { (s, 1.0) };
            sign * h * (s / p).min((1.0 - s) / (1.0 - p))
        };
        // Without stiffness the partials are whole multiples.
        let first = PITCH[5];
        for (n, m) in s.0.iter_mut().enumerate() {
            let whole = first * (n + 1) as f64;
            // The stiffness of the thin steel string moves the 40th partial by a few per cent at most.
            assert!((m[1] / whole - 1.0).abs() < 0.03, "{n}");
            m[1] = whole;
        }
        let c = 2.0 * SCALE * first;
        for t in [0.0, 0.13 / first, 0.5 / first, 0.81 / first] {
            for i in 0..=20 {
                let x = SCALE * f64::from(i) / 20.0;
                let exact = 0.5 * (triangle(x - c * t) + triangle(x + c * t));
                assert!((s.at(x, t) - exact).abs() < 0.02 * h, "{x} {t}");
            }
        }
    }

    /// The tensions of the set give the tuning only with believable weights: steel weighs 7850 kg/m³.
    #[test]
    fn plain_strings_weigh_like_steel() {
        for k in [4, 5] {
            let mu = SET[k].1 / (2.0 * SCALE * PITCH[k]).powi(2);
            let steel = 7850.0 * PI * (0.5e-3 * SET[k].0).powi(2);
            assert!((mu / steel - 1.0).abs() < 0.05, "{k}: {mu} {steel}");
        }
    }

    #[test]
    fn a_touched_node_stays_at_rest() {
        let s = Plucked::new(0, 0.004, 0.2, 2, 3.0).unwrap();
        let half = |x: f64| {
            (0..200)
                .map(|i| s.at(x, 1e-4 * f64::from(i)).abs())
                .fold(0.0, f64::max)
        };
        assert!(half(0.5 * SCALE) < 1e-9 && half(0.25 * SCALE) > 5e-4);
    }
}
